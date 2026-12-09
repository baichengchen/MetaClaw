//! Frozen temporal control runner. Default is admission-only, zero propagation.
//! --run-reviewed is reserved for the separately reviewed single bounded run.
use metaclaw_harp::{
    physical::{CpmlSettings, HeightField, Material, boundary64::exterior_cpml},
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_storage64::{SymmetryInput, SymmetryPlan64},
    symmetry_vacuum48::{
        MAX_BYTES, MAX_STEPS, PROTOCOL, VacuumRefinement48, VacuumWindow48, WINDOW,
    },
};
use serde_json::json;
fn pair(z: metaclaw_harp::copper_edit::C64) -> [f64; 2] {
    [z.re, z.im]
}
fn record(r: VacuumWindow48) -> serde_json::Value {
    let (eh_reduction, target_reduction, power_reduction) =
        metaclaw_harp::symmetry_vacuum48::reduction_ratios(&r)
            .expect("finite prepublication reduction ratios");
    let surfaces=r.surfaces.map(|s|json!({"raw_parts":s.raw_parts.map(pair),"incident_parts":s.incident_parts.map(pair),"direct_feed":pair(s.direct_feed),"enclosed":pair(s.enclosed),"total":pair(s.total),"raw_outward_power_w":s.raw_outward_power_w,"corrected_outward_power_w":s.corrected_outward_power_w,"enclosed_source_relative":s.enclosed.norm()/r.target_scale,"power_source_relative":s.corrected_outward_power_w/r.power_scale_w}));
    let faces=r.faces.map(|s|s.map(|v|v.map(|f|json!({"reciprocal":f.reciprocal.map(pair),"raw_flux_w":f.raw_flux_w,"scattered_flux_w":f.scattered_flux_w,"interference_flux_w":f.interference_flux_w}))));
    json!({"kind":"window","baseline_control":"vacuum-diagnostic-20261107T012500Z-final-window8","hypothesis_max_ratio":0.5,"E_H_reduction_ratios":eh_reduction,"target_reduction_ratios":target_reduction,"power_reduction_ratios":power_reduction,"E_H_hypothesis":eh_reduction.map(|x|x.map(|v|v<=0.5)),"target_hypothesis":target_reduction.map(|v|v<=0.5),"power_hypothesis":power_reduction.map(|v|v<=0.5),"operator_residual_pass":r.source_relative_residual<=1e-4,"H_mismatch_pass":r.magnetic_mismatch<=1e-3,"window":r.window,"first_step":r.first_step,"last_step":r.last_step,"surfaces":surfaces,"faces":faces,"variant_order":["analytic_native_interpolated","analytic_quadrature_exact","evolved_vacuum"],"flux_baseline":"delta=variant-analytic-native; interference uses analytic-quadrature","native_field_error":r.native_field_error,"native_field_error_source_relative":core::array::from_fn::<_,2,_>(|s|core::array::from_fn::<_,2,_>(|f|r.native_field_error[s][f]/r.field_scale[s][f])),"collocation_error_source_relative":core::array::from_fn::<_,2,_>(|s|core::array::from_fn::<_,2,_>(|f|r.collocation_error[s][f]/r.field_scale[s][f])),"surface_target_absolute_difference":(r.surfaces[0].enclosed-r.surfaces[1].enclosed).norm(),"surface_target_source_relative_difference":(r.surfaces[0].enclosed-r.surfaces[1].enclosed).norm()/r.target_scale,"surface_power_absolute_difference_w":(r.surfaces[0].corrected_outward_power_w-r.surfaces[1].corrected_outward_power_w).abs(),"surface_power_source_relative_difference":(r.surfaces[0].corrected_outward_power_w-r.surfaces[1].corrected_outward_power_w).abs()/r.power_scale_w,"collocation_error":r.collocation_error,"field_scale":r.field_scale,"target_scale":r.target_scale,"power_scale_w":r.power_scale_w,"source_relative_residual":r.source_relative_residual,"magnetic_mismatch":r.magnetic_mismatch,"field_drift":r.field_drift,"target_drift":r.target_drift,"flux_drift":r.flux_drift,"drift_pass":r.drift_pass,"drift_consecutive_passes":r.drift_consecutive_passes,"drift_settled":r.drift_settled,"physical_qualification":false,"analytic_native_corrected_zero_is_algebraic":true})
}
struct BoundedOutput {
    bytes: usize,
}
impl std::io::Write for BoundedOutput {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.len() > metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT - self.bytes {
            return Err(std::io::Error::other(
                "diagnostic output exceeds predeclared16MiB",
            ));
        }
        let n = std::io::stdout().write(b)?;
        self.bytes += n;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        std::io::stdout().flush()
    }
}
struct CountOutput {
    bytes: usize,
    limit: usize,
}
impl std::io::Write for CountOutput {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.len() > self.limit - self.bytes {
            return Err(std::io::Error::other("record exceeds preflight bound"));
        }
        self.bytes += b.len();
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn emit(out: &mut BoundedOutput, v: serde_json::Value) -> Result<(), metaclaw_harp::Error> {
    use std::io::Write;
    let limit = match v["kind"].as_str() {
        Some("final_phasor") => 1280,
        Some("final_native") => 384,
        Some("window") => 32768,
        _ => 8192,
    };
    let mut count = CountOutput { bytes: 1, limit };
    serde_json::to_writer(&mut count, &v).map_err(|_| metaclaw_harp::Error::Shape)?;
    if count.bytes > metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT - out.bytes {
        return Err(metaclaw_harp::Error::Shape);
    }
    serde_json::to_writer(&mut *out, &v).map_err(|_| metaclaw_harp::Error::Shape)?;
    out.write_all(b"\n")
        .map_err(|_| metaclaw_harp::Error::Shape)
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
    let mut out = BoundedOutput { bytes: 0 };
    let started = std::time::Instant::now();
    let n = 48usize;
    let dx = 5. * 2f64.powi(-14);
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - 24.) * dx).collect());
    let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[4; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let materials = [Material {
        id: "separate vacuum contrast-removal control".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.,
    }];
    let heights = [HeightField {
        id: "small mirrored dielectric".into(),
        material: 0,
        origin_m: [-2. * dx, -2. * dx, 0.],
        pitch_m: [dx; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                2. * dx * [0.25, 0.5, 0.75, 1.][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][10], axes[a][38]]);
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

    let run = RawSampledSymmetryRun::new_vacuum48_validation(&plan, dt, MAX_STEPS, 127, 128 << 20)
        .expect("fixed cached source preparation");
    let mut control =
        VacuumRefinement48::prepare(run, MAX_BYTES).expect("fixed temporal preflight");
    let m = control.memory();
    emit(&mut out, json!({"kind":"preflight","dt_s":dt,"physical_window_interval_s":WINDOW as f64*dt,"sample_clocks":"E=n*dt,H=(n-0.5)*dt; same physical intervals as24,not identical sample sets","baseline_e_h":metaclaw_harp::symmetry_vacuum48::BASELINE_E_H,"baseline_target":metaclaw_harp::symmetry_vacuum48::BASELINE_TARGET,"baseline_power":metaclaw_harp::symmetry_vacuum48::BASELINE_POWER,"protocol":PROTOCOL,"propagation_requested":propagate,"steps_completed":control.completed_steps(),"source_m":[0.,0.,-5.],"target_m":[0.,0.,3000.],"frequency_hz":60e9,"grid_cells":[48,48,48],"window_steps":WINDOW,"max_steps":MAX_STEPS,"max_seconds":600,"max_bytes":MAX_BYTES,"accounted_peak_bytes":m.accounted_peak_bytes,"raw_run_bytes":m.raw_run_bytes,"raw_preparation_peak_bytes":m.raw_preparation_peak_bytes,"full_field_samples":m.full_field_samples,"fit_capacity_bytes":m.fit_capacity_bytes,"rolling_capacity_bytes":m.rolling_capacity_bytes,"forcing_capacity_bytes":m.forcing_capacity_bytes,"residual_capacity_bytes":m.residual_capacity_bytes,"metric_capacity_bytes":m.metric_capacity_bytes,"workspace_bytes":m.workspace_bytes,"source_forcing_entries":control.source_forcing_entries(),"preparation_seconds":started.elapsed().as_secs_f64(),"output_limit":metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT,"output_preflight_bound":8*32768+3936*1280+24912*384+16384,"physical_qualification":false,"production_certificate":false})).expect("bounded preflight output");
    if !propagate {
        return;
    }
    while control.completed_steps() < MAX_STEPS {
        match control.advance_capture() {
            Ok(Some(r)) => emit(&mut out, record(r)).expect("bounded window output"),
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
    control.visit_final_phasors(|surface,face,position,fields| {
        emit(&mut out,json!({"kind":"final_phasor","surface":surface,"face":face,"position_m":position,"fields":fields.map(|f|json!({"e":f.e.map(pair),"h":f.h.map(pair)}))}))
    }).expect("bounded final phasor output");
    control.visit_final_native(|surface,block,field,c,q,position,evolved,analytic| {
        emit(&mut out,json!({"kind":"final_native","surface":surface,"block":block,"face":block/4,"field":if field==metaclaw_harp::tiled_grid::Field::Electric{"E"}else{"H"},"component":c,"q":q,"position_m":position,"evolved":pair(evolved),"analytic":pair(analytic)}))
    }).expect("bounded native phasor output");
    let bytes = out.bytes;
    emit(&mut out,json!({"kind":"terminal","status":"vacuum48_diagnostic_completed_not_qualified","steps_completed":control.completed_steps(),"drift_settled":control.drift_settled(),"elapsed_seconds":started.elapsed().as_secs_f64(),"bytes_before_terminal":bytes,"output_limit":metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT,"physical_qualification":false,"production_certificate":false})).expect("bounded terminal output");
}

#[cfg(test)]
mod output_tests {
    use super::*;
    #[test]
    fn output_limit_refuses_before_write() {
        use std::io::Write;
        let mut output = BoundedOutput {
            bytes: metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT,
        };
        assert!(output.write(b"x").is_err());
        let mut count = CountOutput {
            bytes: 383,
            limit: 384,
        };
        assert!(count.write(b"xx").is_err());
        assert_eq!(count.bytes, 383);

        assert_eq!(output.bytes, metaclaw_harp::symmetry_vacuum48::OUTPUT_LIMIT);
    }
}
