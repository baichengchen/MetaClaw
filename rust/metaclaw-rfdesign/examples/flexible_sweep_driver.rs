//! CPU-only original frequency-port differential adapter.
use metaclaw_rfdesign::flexible_wire::sweep;
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let result = (|| -> Result<Value, String> {
            let line = line.map_err(|e| e.to_string())?;
            if line.len() > 4096 {
                return Err("Request too large".into());
            }
            let v: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            sweep::solve_port(
                v["curvature_m_inv"].as_f64().ok_or("Curvature absent")?,
                v["frequency_hz"].as_f64().ok_or("Frequency absent")?,
                &|| v["cancel"] == true,
            )
            .map_err(|e| e.to_string())
        })();
        println!(
            "{}",
            match result {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
