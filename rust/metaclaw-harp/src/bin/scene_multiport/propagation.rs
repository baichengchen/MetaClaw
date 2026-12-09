//! Shared scene propagation and column collection; no device creation or file I/O.
use super::scene_cuda::SceneCudaOwner;
use metaclaw_harp::scene::{
    ScenePlan,
    multiport_execution::{ColumnCollector, PreparedMultiportScene},
};
use serde_json::{Value, json};
use std::time::Instant;
type Result<T> = std::result::Result<T, String>;

/// The compressed operator omits the exterior planes and freezes its loss
/// coefficients for the entire request. The CUDA owner additionally checks
/// the prepared staggered mesh, material coefficients and terminal supports.
pub fn allows_tiled_operator(plan: &ScenePlan) -> bool {
    !plan.is_frequency_specific_loss()
        && metaclaw_harp::cpml_admission::BOUNDARY_FACES
            .iter()
            .all(|&face| plan.scene["boundary"]["faces"][face] == "pec")
}

pub struct Control<'a> {
    pub run_id: &'a str,
    pub deadline: Instant,
    pub cancelled: &'a dyn Fn() -> bool,
    pub progress: &'a mut dyn FnMut(usize, usize),
}
impl Control<'_> {
    pub fn check(&self) -> Result<()> {
        if (self.cancelled)() {
            return Err("owner_cancel".into());
        }
        if Instant::now() >= self.deadline {
            return Err("aggregate_deadline".into());
        }
        Ok(())
    }
}
pub fn run(
    plan: &ScenePlan,
    prepared: &mut PreparedMultiportScene,
    owner: &mut SceneCudaOwner,
    control: &mut Control<'_>,
    forwards: &mut Vec<Value>,
    total_steps: &mut usize,
    phases: &mut super::request_timing::Phases,
) -> Result<Value> {
    let run_id = control.run_id;
    let mut collector = ColumnCollector::new(plan);
    phases.mark("collector_preparation");
    for material in 0..plan.material_forward_count() {
        control.check()?;
        let changed = Instant::now();
        if material > 0 {
            prepared.select_material(material)?;
            owner
                .update_conduction(&prepared.base.ca, &prepared.base.cb)
                .map_err(|e| e.to_string())?;
        }
        let material_update_s = changed.elapsed().as_secs_f64();
        phases.mark(format!("material_{material}_update"));
        for (column, &driven) in plan.excitation_columns().iter().enumerate() {
            control.check()?;
            let before_reset = owner.fence_totals();
            let reset = Instant::now();
            owner.reset_and_drive(driven).map_err(|e| e.to_string())?;
            let reset_s = reset.elapsed().as_secs_f64();
            let after_reset = owner.fence_totals();
            phases.mark(format!("m{material}_p{driven}_reset"));
            let propagation = Instant::now();
            while owner.completed_steps() < plan.steps_per_forward() {
                control.check()?;
                let previous_steps = owner.completed_steps();
                owner
                    .advance((plan.steps_per_forward() - owner.completed_steps()).min(4096))
                    .map_err(|e| e.to_string())?;
                let completed = owner.completed_steps();
                *total_steps += completed - previous_steps;
                (control.progress)(forwards.len(), completed);
            }
            owner.fence().map_err(|e| e.to_string())?;
            let propagation_s = propagation.elapsed().as_secs_f64();
            let after_propagation = owner.fence_totals();
            phases.mark(format!("m{material}_p{driven}_propagation"));
            control.check()?;
            let readback = Instant::now();
            owner.finish().map_err(|e| e.to_string())?;
            let readback_s = readback.elapsed().as_secs_f64();
            let after_readback = owner.fence_totals();
            phases.mark(format!("m{material}_p{driven}_endpoint_readback"));
            let states_valid = owner.states().iter().all(|s| {
                s.iter().all(|v| v.is_finite()) && s[4] == plan.steps_per_forward() as f64
            });
            let passive_sources_zero = owner.history().iter().all(|row| {
                row.iter()
                    .enumerate()
                    .all(|(p, s)| p == driven || s[2] == 0.)
            });
            if !states_valid || !passive_sources_zero {
                return Err(
                    "Scene multiport native terminal counters or passive sources are invalid"
                        .into(),
                );
            }
            phases.mark(format!("m{material}_p{driven}_endpoint_validation"));
            let extraction = Instant::now();
            collector.collect(plan, material, column, owner.history())?;
            let extraction_s = extraction.elapsed().as_secs_f64();
            phases.mark(format!("m{material}_p{driven}_spectra"));
            let (electric_energy, magnetic_energy) =
                owner.field_energy().map_err(|e| e.to_string())?;
            let frequencies = if plan.is_frequency_specific_loss() {
                vec![plan.frequencies()[material]]
            } else {
                plan.frequencies().to_vec()
            };
            forwards.push(json!({"index":forwards.len(),"native_run_id":format!("{run_id}-m{material:04}-p{driven:04}"),"material_index":material,"column_index":column,"driven_port":driven,
                "port_id":plan.port_ids()[driven],"frequencies_hz":frequencies,"execution":"completed","actual_mode":"direct",
                "fresh_solve_counter_before":0,"fresh_solve_counter":1,"dynamic_state_reset":true,"completed_steps":owner.completed_steps(),
                "dt_seconds":plan.dt(),"gpu_fence_verified":true,"material_update_s":if column==0 {material_update_s} else {0.},
                "reset_s":reset_s,"propagation_wall_s":propagation_s,"readback_s":readback_s,"extraction_s":extraction_s,
                "fence_waits":{"reset":{"count":after_reset.0-before_reset.0,"seconds":after_reset.1-before_reset.1},
                    "propagation":{"count":after_propagation.0-after_reset.0,"seconds":after_propagation.1-after_reset.1},
                    "endpoint":{"count":after_readback.0-after_propagation.0,"seconds":after_readback.1-after_propagation.1}},
                "terminal_state":owner.states(),"electric_energy_j":electric_energy,"magnetic_energy_j":magnetic_energy,
                "checks":{"finite_native_state":true,"all_port_counters_complete":states_valid,"passive_sources_zero":passive_sources_zero,
                    "resistive_terminations_present":true,"fixed_horizon_complete":true,"convergence_qualified":false}}));
            control.check()?;
            phases.mark(format!("m{material}_p{driven}_metadata"));
        }
    }
    let extraction = Instant::now();
    let response = collector.finish(plan)?;
    let mut result = response.to_json();
    result["matrix_extraction_s"] = json!(extraction.elapsed().as_secs_f64());
    phases.mark("matrix_extraction");
    control.check()?;
    Ok(result)
}
