//! Actual retained reduced-family branch through the new scoped dispatcher.
//! No full-grid preparation/propagation, SVD, GPU, or native alternatives run.
use metaclaw_harp::whole_device::{
    original::{Limits, OriginalFamily},
    window,
    window_dispatcher::{self, Settings},
    window_evidence::{QUERY_SCHEMA, WindowEvidence},
    window_payload,
};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Instant,
};
fn write(path: &Path, value: &Value) -> Result<(), String> {
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut f, value).map_err(|e| e.to_string())?;
    f.write_all(b"\n")
        .and_then(|()| f.sync_all())
        .map_err(|e| e.to_string())?;
    if serde_json::from_slice::<Value>(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?
        != *value
    {
        return Err("result readback".into());
    }
    Ok(())
}
fn main() -> Result<(), String> {
    let a = std::env::args().collect::<Vec<_>>();
    if a.len() != 5 {
        return Err("MODEL BUNDLE RETAINED_RUST_RESULT NEW_OUT".into());
    }
    let out = Path::new(&a[4]);
    fs::create_dir(out).map_err(|e| e.to_string())?;
    let start = Instant::now();
    let operation = (|| -> Result<Value, String> {
        let bundle: Value = serde_json::from_slice(&fs::read(&a[2]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let model = OriginalFamily::load(
            Path::new(&a[1]),
            bundle["family_id"].as_str().ok_or("family")?,
            Limits::default(),
        )?;
        let evidence = WindowEvidence::validate(bundle, &model)?;
        let load_s = start.elapsed().as_secs_f64();
        let previous: Value = serde_json::from_slice(&fs::read(&a[3]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let reference = previous["rows"]
            .as_array()
            .ok_or("reference rows")?
            .iter()
            .find(|r| r["width_mm"].as_f64() == Some(10.))
            .ok_or("width10 reference")?;
        let query = json!({"schema":QUERY_SCHEMA,"family_id":model.coefficients().family_id(),"width_mm":10.,"frequencies_hz":evidence.frequencies(),"accuracy_policy":"validated_points","expected_evaluations":3});
        let identity = json!({"package":"source-dispatcher-01","device":"cpu","precision":"float64","threads":1});
        let settings = Settings {
            logical_mode: "reduced",
            reduction_implementation: "auto",
            runtime_identity: &identity,
            maximum_host_bytes: 128 << 20,
            maximum_native_workspace_bytes: 128 << 20,
            window: window::Limits {
                maximum_workspace_bytes: 128 << 20,
                ..window::Limits::default()
            },
        };
        let mut remaining = 8 << 20;
        let mut rows = vec![];
        let mut closed = Value::Null;
        window_dispatcher::with_family(
            &model,
            &evidence,
            &query,
            &settings,
            |_, _| Err("explicit reduced route must not calibrate native candidates".into()),
            |_| Err("explicit route must not invent measured selection".into()),
            || false,
            |selected| {
                if selected.implementation() != "whole_device_window" {
                    return Err("explicit reduced selected wrong owner".into());
                }
                for name in ["first", "resident", "recovery"] {
                    if name == "recovery" {
                        let mut calls = 0;
                        if selected
                            .evaluate(
                                &query,
                                |_| Err("cancelled solve must not publish".into()),
                                || {
                                    calls += 1;
                                    calls >= 3
                                },
                            )
                            .is_ok()
                        {
                            return Err("cancel did not refuse".into());
                        }
                    }
                    let path = out.join(format!("{name}.npz"));
                    let output=selected.evaluate(&query,|v|Ok(json!({"payload":format!("{name}.npz"),"bytes":window_payload::save_arrays(&path,v,&mut remaining)?,"durable_readback":true})),||false)?;
                    for key in [
                        "frequencies_hz",
                        "voltage",
                        "current",
                        "source_voltage",
                        "s11",
                        "impedance_ohm",
                        "impedance_pole",
                        "excitation_valid",
                    ] {
                        if output[key] != reference[key] {
                            return Err(format!("retained array differs: {key}"));
                        }
                    }
                    if output["evidence"]["full_grid_update_calls_this_evaluation"] != 0
                        || output["evidence"]["planning_solve_count"] != 0
                    {
                        return Err("unexpected full-grid/planning work".into());
                    }
                    write(&out.join(format!("{name}.json")), &output)?;
                    rows.push(json!({"name":name,"all_eight_arrays_equal":true,"evidence":output["evidence"],"complete_evaluation_wall_s":output["complete_evaluation_wall_s"],"preparation_wall_s":output["preparation_wall_s"]}));
                }
                let mut wrong = query.clone();
                wrong["width_mm"] = json!(10.5);
                if selected
                    .evaluate(&wrong, |_| Err("changed query".into()), || false)
                    .is_ok()
                {
                    return Err("changed query accepted".into());
                }
                closed = selected.close();
                Ok(())
            },
        )?;
        drop(evidence);
        drop(model);
        Ok(
            json!({"passed":true,"load_and_admission_s":load_s,"complete_s":start.elapsed().as_secs_f64(),"rows":rows,"close":closed,"all_immutable_owners_dropped":true,"new_full_grid_steps":0,"svd_calls":0,"gpu_calls":0,"native_candidates_executed":false,"physical_convergence":"not_established"}),
        )
    })();
    let result = match operation {
        Ok(v) => v,
        Err(e) => {
            json!({"passed":false,"error":e,"complete_s":start.elapsed().as_secs_f64(),"new_full_grid_steps":0,"gpu_calls":0})
        }
    };
    write(&out.join("RESULT.json"), &result)?;
    println!(
        "{}",
        json!({"passed":result["passed"],"error":result.get("error"),"new_full_grid_steps":0,"gpu_calls":0})
    );
    if result["passed"] != true {
        return Err("dispatcher retained RESULT failure".into());
    }
    Ok(())
}
