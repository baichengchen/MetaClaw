//! Bounded CPU differential driver. No native worker or model is constructed.
use metaclaw_runtime::ado_service::catalogue::{Catalogue, Limits, experiments};
use serde_json::{Value, json};
use std::io::{self, Read};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut raw = String::new();
    io::stdin()
        .take(8 * 1024 * 1024 + 1)
        .read_to_string(&mut raw)?;
    if raw.len() > 8 * 1024 * 1024 {
        return Err("input bound".into());
    }
    let request: Value = serde_json::from_str(&raw)?;
    let catalogue = Catalogue::from_input(&request["input"])?;
    let mut results = vec![];
    for case in request["cases"].as_array().ok_or("cases")? {
        let one = (|| -> Result<Value, String> {
            let parent: Vec<String> =
                serde_json::from_value(case["parent"].clone()).map_err(|e| e.to_string())?;
            let limits: Limits = if case["limits"].is_null() {
                Limits::default()
            } else {
                serde_json::from_value(case["limits"].clone()).map_err(|e| e.to_string())?
            };
            let value = catalogue.build(&parent, &limits)?;
            Ok(json!({"experiments":experiments(&value)?,"catalogue":value}))
        })();
        results.push(match one {
            Ok(v) => json!({"ok":v}),
            Err(e) => json!({"error":e}),
        });
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
