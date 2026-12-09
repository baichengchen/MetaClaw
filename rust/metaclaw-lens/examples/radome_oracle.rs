//! Bounded original-contract differential oracle. No runtime or vendor dependency.
use metaclaw_contracts::ApiError;
use metaclaw_lens::radome_contract as contract;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
fn dispatch(v: &Value) -> Result<Value, ApiError> {
    match v["operation"].as_str() {
        Some("default") => Ok(contract::default_scene()),
        Some("validate") => contract::validate_scene(&v["scene"]),
        Some("evaluate") => metaclaw_lens::radome::evaluate(
            &v["scene"],
            v.get("candidate"),
            "oracle",
            v["final_probes"].as_bool().unwrap_or(true),
            &mut || Ok(()),
            &mut |_| {},
        ),
        Some("preview") => metaclaw_lens::radome::geometry_preview(&v["scene"], &v["candidate"]),
        Some("geometry") => {
            let indices: Vec<usize> = serde_json::from_value(v["indices"].clone())
                .map_err(|e| ApiError::invalid(e.to_string()))?;
            Ok(json!(metaclaw_lens::radome::cell_geometry(
                &v["scene"],
                &indices
            )?))
        }
        Some("heights") => {
            let points: Vec<[f64; 3]> = serde_json::from_value(v["points_m"].clone())
                .map_err(|e| ApiError::invalid(e.to_string()))?;
            Ok(json!(metaclaw_lens::radome::heights(
                &v["scene"],
                &v["candidate"],
                &points
            )?))
        }
        _ => Err(ApiError::invalid("Unsupported oracle operation")),
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let result = if line.len() <= 2 * 1024 * 1024 {
            serde_json::from_str::<Value>(&line)
                .map_err(|e| ApiError::invalid(e.to_string()))
                .and_then(|v| dispatch(&v))
        } else {
            Err(ApiError::invalid("Oracle input exceeds 2 MiB"))
        };
        let value = match result {
            Ok(value) => json!({"ok":true,"value":value}),
            Err(error) => json!({"ok":false,"error":error}),
        };
        writeln!(output, "{}", serde_json::to_string(&value)?)?;
        output.flush()?;
    }
    Ok(())
}
