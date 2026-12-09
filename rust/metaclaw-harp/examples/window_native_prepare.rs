//! Actual retained-family compiler admission, with no propagation or basis SVD.
use metaclaw_harp::whole_device::{
    original::{Limits, OriginalFamily},
    window_evidence::{QUERY_SCHEMA, WindowEvidence},
    window_native::Prepared,
};
use serde_json::json;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: window_native_prepare MODEL BUNDLE WIDTH_MM NEW_OUT".into());
    }
    let out = Path::new(&args[4]);
    std::fs::create_dir(out)?;
    let operation = (|| -> Result<_, String> {
        let bundle: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&args[2]).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let family = bundle["family_id"].as_str().ok_or("family id required")?;
        let model = OriginalFamily::load(Path::new(&args[1]), family, Limits::default())?;
        let evidence = WindowEvidence::validate(bundle, &model)?;
        let query = json!({"schema":QUERY_SCHEMA,"family_id":model.coefficients().family_id(),"width_mm":args[3].parse::<f64>().map_err(|e|e.to_string())?,"frequencies_hz":evidence.frequencies(),"accuracy_policy":"validated_points","expected_evaluations":1});
        let prepared = Prepared::new(&model, &evidence, &query, 768 << 20)?;
        let receipt = prepared.receipt.clone();
        drop(prepared);
        drop(evidence);
        drop(model);
        Ok(receipt)
    })();
    let result = match operation {
        Ok(v) => {
            json!({"passed":true,"preparation":v,"numerical_owners_dropped":true,"full_grid_steps":0,"svd_calls":0,"gpu_calls":0})
        }
        Err(error) => {
            json!({"passed":false,"error":error,"full_grid_steps":0,"svd_calls":0,"gpu_calls":0})
        }
    };
    std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&result)?)?;
    println!(
        "{}",
        json!({"passed":result["passed"],"error":result.get("error"),"full_grid_steps":0,"svd_calls":0,"gpu_calls":0})
    );
    if result["passed"] != true {
        return Err("physical binding refused; retained RESULT.json".into());
    }
    Ok(())
}
