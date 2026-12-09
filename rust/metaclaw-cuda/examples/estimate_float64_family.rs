//! CPU-only exact allocation preparation for the retained original family.
//! Creates no CUDA context and never propagates or retrains the offline basis.
use metaclaw_cuda::float64::Mode;
use metaclaw_harp::{
    scene::{float64::modes::PreparedModes, modes::Policy},
    whole_device::{
        original::{Limits, OriginalFamily},
        window_evidence::{QUERY_SCHEMA, WindowEvidence},
        window_native::Prepared,
    },
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 5 {
        return Err("usage: estimate_float64_family MODEL BUNDLE WIDTH_MM NEW_OUT".into());
    }
    let out = Path::new(&a[4]);
    std::fs::create_dir(out)?;
    let start = Instant::now();
    let work = (|| -> Result<Value, String> {
        let bundle: Value =
            serde_json::from_slice(&std::fs::read(&a[2]).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let model = OriginalFamily::load(
            Path::new(&a[1]),
            bundle["family_id"].as_str().ok_or("family")?,
            Limits::default(),
        )?;
        let e = WindowEvidence::validate(bundle, &model)?;
        let query = json!({"schema":QUERY_SCHEMA,"family_id":model.coefficients().family_id(),"width_mm":a[3].parse::<f64>().map_err(|e|e.to_string())?,"frequencies_hz":e.frequencies(),"accuracy_policy":"validated_points","expected_evaluations":1});
        let prepared = Prepared::new(&model, &e, &query, 768 << 20)?;
        let mut p = json!({"harp_mode":"adaptive"});
        if let Some(nodes) = e.bundle().get("native_response") {
            p["native_response"] = nodes.clone();
        }
        let policy = Policy::parse(&p)?;
        let local = PreparedModes::prepare(&prepared.physical, &policy, None)?;
        let plan = local.plan()?;
        let maps = plan
            .project(local.basis(), local.rank())
            .map_err(|e| format!("{e:?}"))?;
        let rows = [
            (
                "direct",
                Mode::Direct(&prepared.physical.config()).allocation_bytes(),
            ),
            ("hybrid", Mode::Hybrid(&plan).allocation_bytes()),
            (
                "hybrid_response",
                Mode::LocalResponse(&plan, &maps).allocation_bytes(),
            ),
        ];
        let mut allocations = serde_json::Map::new();
        for (name, value) in rows {
            allocations.insert(name.into(), json!(value.map_err(|e| format!("{e:?}"))?));
        }
        Ok(
            json!({"passed":true,"width_mm":query["width_mm"],"grid_cells":prepared.receipt["grid_cells"],
            "electric_unknowns":prepared.receipt["electric_unknowns"],"magnetic_unknowns":prepared.receipt["magnetic_unknowns"],
            "dt_s":e.dt(),"steps":e.source().len(),"frequencies":e.frequencies().len(),
            "local":local.receipt(),"response_executable":local.response_executable(),
            "exact_explicit_device_allocation_bytes":allocations,"host_preparation_s":start.elapsed().as_secs_f64(),
            "cpu_native_workspace_bytes":prepared.physical.config().workspace_bytes().map_err(|e|format!("{e:?}"))?,
            "gpu_calls":0,"full_grid_steps":0,"offline_basis_retraining":false,
            "scope":"exact allocation roster excludes driver context/module/graph overhead; local factor/basis preparation uses original policy; no performance or physical admission"}),
        )
    })();
    let result = work
        .unwrap_or_else(|e| json!({"passed":false,"error":e,"gpu_calls":0,"full_grid_steps":0}));
    std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"passed":result["passed"],"error":result.get("error"),"device_bytes":result.get("exact_explicit_device_allocation_bytes")})
    );
    if result["passed"] != true {
        return Err("CPU preparation failed; receipt retained".into());
    }
    Ok(())
}
