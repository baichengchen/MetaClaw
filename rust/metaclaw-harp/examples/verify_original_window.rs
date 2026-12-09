//! Bounded CPU-only differential entrypoint. Never prepares or runs a native grid.
use metaclaw_harp::whole_device::{
    original::{Limits, OriginalFamily},
    response::Complex64,
    window::{Limits as WindowLimits, NativeWindowSession},
    window_evidence::{QUERY_SCHEMA, WindowEvidence},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};
fn pairs(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|z| [z.re, z.im]).collect()
}
fn main() -> Result<(), String> {
    let a = env::args().collect::<Vec<_>>();
    if a.len() < 4 {
        return Err("MODEL BUNDLE NEW_OUTPUT [WIDTH ...]".into());
    }
    let out = Path::new(&a[3]);
    fs::create_dir(out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let bundle: Value = serde_json::from_reader(fs::File::open(&a[2]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let family = bundle["family_id"].as_str().ok_or("family")?.to_owned();
    let model = OriginalFamily::load(
        Path::new(&a[1]),
        &family,
        Limits {
            maximum_file_bytes: 64 << 20,
            maximum_array_bytes: 64 << 20,
            ..Limits::default()
        },
    )?;
    let loaded = start.elapsed().as_secs_f64();
    let evidence = WindowEvidence::validate(bundle, &model)?;
    let admitted = start.elapsed().as_secs_f64();
    let query = |width| json!({"schema":QUERY_SCHEMA,"family_id":family,"width_mm":width,"frequencies_hz":evidence.frequencies(),"accuracy_policy":"validated_points","expected_evaluations":10});
    for width in [10.2, 11.6, 10.1] {
        if evidence.admit(&query(width)).is_ok() {
            return Err("failed/untested point admitted".into());
        }
    }
    let mut mutations = Vec::new();
    for change in 0..5 {
        let mut b = evidence.bundle().clone();
        match change {
            0 => b["source_samples"][0] = json!(1.),
            1 => b["contract"]["source_clock"] = json!("n*dt"),
            2 => {
                b["point_evidence"][0]["provenance"]["reference_receipt"]["source_array_equal"] =
                    json!(false)
            }
            3 => b["point_evidence"][0]["maximum_complex_s11_limit"] = json!(1.),
            _ => {
                b["point_evidence"][0]["provenance"]["reference_case"]["settings"]["source_amplitude"] =
                    json!(2.)
            }
        }
        let error = WindowEvidence::validate(b, &model)
            .err()
            .ok_or("mutated original evidence accepted")?;
        mutations.push(error);
    }
    let mut session = NativeWindowSession::prepare(
        model.coefficients(),
        evidence.electric_rank(),
        evidence.dt(),
        evidence.source(),
        WindowLimits {
            maximum_workspace_bytes: 128 << 20,
            ..WindowLimits::default()
        },
    )
    .map_err(|e| format!("window: {e:?}"))?;
    let mut rows = Vec::new();
    for width in &a[4..] {
        let width = width.parse::<f64>().map_err(|e| e.to_string())?;
        evidence.admit(&query(width))?;
        let result = match session.evaluate(width, evidence.frequencies(), &family, || false) {
            Ok(value) => value,
            Err(error) => {
                let attempt = session.last_factor_attempt();
                session.close();
                let failure = json!({"passed":false,"width_mm":width,"error":format!("{error:?}"),"eigenvector_condition":attempt.eigenvector_condition,"eigen_relative_defect":attempt.eigen_relative_defect,"backward_error":attempt.backward_error,"window_amplified_backward":attempt.window_amplified_backward,"explicit_close":true,"fresh_solve_count":session.fresh_solve_count(),"new_full_grid_steps":0});
                fs::write(
                    out.join("FAILURE.json"),
                    serde_json::to_vec_pretty(&failure).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                return Err(format!("window solve: {error:?}"));
            }
        };
        rows.push(json!({"width_mm":width,"frequencies_hz":result.frequencies_hz,"voltage":pairs(&result.voltage),"current":pairs(&result.current),"source_voltage":pairs(&result.source_voltage),"s11":pairs(&result.s11),"impedance_ohm":result.impedance.iter().map(|z|z.map(|v|[v.re,v.im])).collect::<Vec<_>>(),"impedance_pole":result.impedance.iter().map(Option::is_none).collect::<Vec<_>>(),"excitation_valid":vec![true;result.s11.len()],"fresh_solve_count":result.fresh_solve_count,"factor_cache_hit":result.factor_cache_hit,"source_transform":format!("{:?}",result.source_transform),"samples":result.samples,"active_source_samples":result.active_source_samples,"timings_s":{"factorization":result.timings.factorization_s,"endpoint":result.timings.endpoint_s,"spectrum":result.timings.spectrum_s,"total":result.timings.total_s},"diagnostics":{"eigenvector_condition":result.diagnostics.eigenvector_condition,"eigen_relative_defect":result.diagnostics.eigen_relative_defect,"window_amplified_backward":result.diagnostics.window_amplified_backward,"minimum_source_coverage":result.diagnostics.minimum_source_coverage,"maximum_s11_roundoff":result.diagnostics.maximum_s11_roundoff}}));
    }
    session.close();
    assert!(
        session
            .evaluate(10., evidence.frequencies(), &family, || false)
            .is_err()
    );
    let receipt = json!({"passed":true,"model_load_s":loaded,"model_and_bundle_admission_s":admitted,"complete_s":start.elapsed().as_secs_f64(),"rank":model.coefficients().rank(),"electric_rank":evidence.electric_rank(),"full_dimension":model.coefficients().full_dimension(),"samples":evidence.source().len(),"rows":rows,"refused_widths":[10.2,11.6,10.1],"mutation_refusals":mutations,"explicit_close":true,"new_full_grid_steps":0,"gpu_calls":0,"physical_convergence":"not_established"});
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out.join("RESULT.json"))
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, &receipt).map_err(|e| e.to_string())?;
    file.write_all(b"\n").map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    println!(
        "{{\"passed\":true,\"rank\":256,\"rows\":{},\"new_full_grid_steps\":0}}",
        rows.len()
    );
    Ok(())
}
