//! CPU preparation only; no FDTD steps, CUDA context, or solver dispatch.
use metaclaw_harp::scene::{ScenePlan, modes::PreparedModes};
use serde_json::{Value, json};
use std::{fs, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 2 {
        return Err("Expected exact application REQUEST_JSON".into());
    }
    let request: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let mut rows = vec![];
    for mode in ["direct", "hybrid", "hybrid_response", "adaptive"] {
        let mut settings = request["settings"].clone();
        settings["harp_mode"] = json!(mode);
        let start = Instant::now();
        let result = (|| -> Result<Value, String> {
            let (plan, policy) = ScenePlan::from_mode_request(
                &request["scene"],
                request.get("candidate"),
                &settings,
            )?;
            if mode == "direct" {
                return Ok(json!({"compiler_admitted":true,"resources":plan.resource()}));
            }
            // Mode tokens share the same physical factor/basis preparation.
            // Reuse its exact report within this inspection, not solve outputs.
            if let Some(first) = rows.iter().find(|v: &&Value| {
                v["mode"] == "hybrid" && v["preparation"]["compiler_admitted"] == true
            }) {
                return Ok(first["preparation"].clone());
            }
            let mut forwards = vec![];
            for index in 0..plan.forward_count() {
                let prepared = plan.prepare_forward(index)?;
                let local = PreparedModes::prepare(&prepared, &policy, None)?;
                local.plan()?;
                forwards.push(json!({"index":index,"frequencies_hz":prepared.frequencies,"local":local.receipt(),"smaller_representation":local.is_reduction()}));
            }
            Ok(
                json!({"compiler_admitted":true,"resources":plan.resource(),"forwards":forwards,"basis_and_partition_only":true,"trajectory_qualified":false}),
            )
        })();
        rows.push(match result {Ok(p)=>json!({"mode":mode,"preparation":p,"elapsed_s":start.elapsed().as_secs_f64()}),Err(e)=>json!({"mode":mode,"compiler_admitted":false,"reason":e,"elapsed_s":start.elapsed().as_secs_f64()})});
    }
    println!(
        "{}",
        json!({"schema":"metaclaw.scene-mode-preparation-inspection/1","input":args[1],"scene_ref":{"id":request["scene"]["id"],"revision":request["scene"]["revision"]},"physical_scene_outputs_clock_unchanged":true,"only_setting_changed":"harp_mode","new_solves":0,"propagation_steps":0,"rows":rows})
    );
    Ok(())
}
