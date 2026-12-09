use metaclaw_rfdesign::flexible_wire::{self as wire, Config};
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn run(v: Value) -> std::result::Result<Value, Box<dyn std::error::Error>> {
    let config: Config = serde_json::from_value(v["config"].clone())?;
    let cancelled = v["cancel"].as_bool().unwrap_or(false);
    Ok(match v["action"].as_str().unwrap_or("solve") {
        "mesh" => serde_json::to_value(wire::mesh::build(
            config.curvature_m_inv,
            config.max_step_m,
            config.radius_m,
        )?)?,
        "operator" => {
            let mesh =
                wire::mesh::build(config.curvature_m_inv, config.max_step_m, config.radius_m)?;
            let op = wire::operator::assemble(
                &mesh,
                config.frequency_hz,
                config.quadrature_rtol,
                1e-8,
                &|| cancelled,
            )?;
            json!({"operator":op.values,"quadrature":op.quadrature})
        }
        "solve" => {
            let points: Vec<[f64; 3]> =
                serde_json::from_value(v.get("points").cloned().unwrap_or(json!([])))?;
            wire::solve(&config, &points, &|| cancelled)?
        }
        _ => return Err("Unknown operation".into()),
    })
}
fn main() {
    for line in io::stdin().lock().lines() {
        let output = match line {
            Ok(line) => match serde_json::from_str(&line)
                .map_err(|e| e.to_string())
                .and_then(|v| run(v).map_err(|e| e.to_string()))
            {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            },
            Err(e) => json!({"ok":false,"error":e.to_string()}),
        };
        println!("{output}");
    }
}
