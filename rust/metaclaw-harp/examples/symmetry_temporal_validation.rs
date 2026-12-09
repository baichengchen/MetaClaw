//! Frozen temporal control runner. Default is admission-only, zero propagation.
//! --run-reviewed is reserved for the separately reviewed single bounded run.
use metaclaw_harp::{
    physical::{CpmlSettings, EPS0, HeightField, Material, boundary64::exterior_cpml},
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_storage64::{SymmetryInput, SymmetryPlan64},
    symmetry_temporal64::{
        MAX_BYTES, MAX_STEPS, PROTOCOL, TemporalValidation64, TemporalWindow64, WINDOW,
    },
};
use serde_json::json;
fn record(r: TemporalWindow64) -> serde_json::Value {
    let surfaces=r.surfaces.map(|s|json!({"raw_parts":s.raw_parts.map(|z|[z.re,z.im]),"incident_parts":s.incident_parts.map(|z|[z.re,z.im]),"direct_feed":[s.direct_feed.re,s.direct_feed.im],"enclosed":[s.enclosed.re,s.enclosed.im],"total":[s.total.re,s.total.im],"raw_outward_power_w":s.raw_outward_power_w,"corrected_outward_power_w":s.corrected_outward_power_w,"quadrature_points":s.quadrature_points}));
    json!({"kind":"window","window":r.window,"first_step":r.first_step,"last_step":r.last_step,"surfaces":surfaces,"surface_e_h_drift":r.surface_e_h_drift,"target_drift":r.target_drift,"flux_drift":r.flux_drift,"continuum_pla_loss_w":r.continuum_pla_loss_w,"loss_drift":r.loss_drift,"source_relative_residual":r.source_relative_residual,"magnetic_mismatch":r.magnetic_mismatch,"balance_error":r.balance_error,"surface_target_difference":r.surface_target_difference,"surface_power_difference":r.surface_power_difference,"resolved_target":r.resolved_target,"resolved_power":r.resolved_power,"drift_pass":r.drift_pass,"drift_consecutive_passes":r.drift_consecutive_passes,"drift_settled":r.drift_settled,"adjacent_all_gate_pass":r.adjacent_pass,"all_gate_consecutive_passes":r.consecutive_passes,"all_gates_admitted":r.all_gates_admitted,"physical_qualification":false})
}
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let propagate = match args.as_slice() {
        [] => false,
        [a] if a == "--preflight" => false,
        [a] if a == "--run-reviewed" => true,
        _ => {
            eprintln!("Use --preflight (default) or separately authorized --run-reviewed");
            std::process::exit(64)
        }
    };
    let started = std::time::Instant::now();
    let n = 24usize;
    let dx = 5. * 2f64.powi(-13);
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - 12.) * dx).collect());
    let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let materials = [Material {
        id: "assumed PLA control only".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "small mirrored dielectric".into(),
        material: 0,
        origin_m: [-dx, -dx, 0.],
        pitch_m: [dx / 2.; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                dx * [0.25, 0.5, 0.75, 1.][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][19]]);
    let plan = SymmetryPlan64::new_exact_node_source(SymmetryInput {
        axes: &axes,
        profiles: &profiles,
        material: &materials[0],
        height: &heights[0],
        source_position_m: [0., 0., -5.],
        moment_x_re_im: [1e-15, 0.3e-15],
        frequency_hz: 60e9,
        mask_bounds: bounds,
    })
    .unwrap();

    let run = RawSampledSymmetryRun::new_temporal_validation(&plan, dt, MAX_STEPS, 127, 64 << 20)
        .expect("fixed cached source preparation");
    let mut control =
        TemporalValidation64::prepare(run, MAX_BYTES).expect("fixed temporal preflight");
    let m = control.memory();
    println!(
        "{}",
        json!({"kind":"preflight","protocol":PROTOCOL,"propagation_requested":propagate,"steps_completed":control.completed_steps(),"source_m":[0.,0.,-5.],"target_m":[0.,0.,3000.],"frequency_hz":60e9,"grid_cells":[24,24,24],"window_steps":WINDOW,"max_steps":MAX_STEPS,"max_seconds":600,"max_bytes":MAX_BYTES,"accounted_peak_bytes":m.accounted_peak_bytes,"raw_run_bytes":m.raw_run_bytes,"raw_preparation_peak_bytes":m.raw_preparation_peak_bytes,"full_field_samples":m.full_field_samples,"fit_capacity_bytes":m.fit_capacity_bytes,"rolling_capacity_bytes":m.rolling_capacity_bytes,"forcing_capacity_bytes":m.forcing_capacity_bytes,"residual_capacity_bytes":m.residual_capacity_bytes,"metric_capacity_bytes":m.metric_capacity_bytes,"workspace_bytes":m.workspace_bytes,"source_forcing_entries":control.source_forcing_entries(),"preparation_seconds":started.elapsed().as_secs_f64(),"physical_qualification":false,"production_certificate":false})
    );
    if !propagate {
        return;
    }
    while control.completed_steps() < MAX_STEPS && !control.all_gates_admitted() {
        match control.advance_capture() {
            Ok(Some(r)) => println!("{}", record(r)),
            Ok(None) => {}
            Err(e) => {
                eprintln!(
                    "{}",
                    json!({"kind":"terminal","status":"poisoned_failure","error":format!("{e:?}"),"steps_completed":control.completed_steps(),"poisoned":control.poisoned(),"elapsed_seconds":started.elapsed().as_secs_f64(),"physical_qualification":false})
                );
                std::process::exit(1);
            }
        }
    }
    let passed = control.all_gates_admitted();
    println!(
        "{}",
        json!({"kind":"terminal","status":if passed{"fixed_control_all_gates_passed"}else{"cap_exhausted_unadmitted"},"steps_completed":control.completed_steps(),"drift_settled":control.drift_settled(),"all_gates_admitted":passed,"elapsed_seconds":started.elapsed().as_secs_f64(),"physical_qualification":false,"mesh_qualification":false,"full_array_admission":false,"production_certificate":false})
    );
    if !passed {
        std::process::exit(2);
    }
}
