//! Bounded pure paired-comparison oracle. No file, process, model or ledger work.
use metaclaw_amplifier::{Result, t1::comparison};
use serde_json::{Value, json};
use std::io::{Read, Write};
const BYTES: usize = 64 * 1024 * 1024;
const OPERATIONS: usize = 64;
fn apply(v: &Value) -> Result<Value> {
    match v["op"].as_str().ok_or("Operation required")? {
        "arm_status" => comparison::arm_status(&v["view"]),
        "compare" => comparison::compare(&v["input"]),
        "public_report" => comparison::public_report(&v["document"], &v["ado"], &v["control"]),
        _ => Err("Unsupported comparison operation".into()),
    }
}
fn main() -> Result<()> {
    let mut bytes = vec![];
    std::io::stdin()
        .take(BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > BYTES {
        return Err("Oracle request exceeds 64 MiB".into());
    }
    let input: Vec<Value> = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    if input.len() > OPERATIONS {
        return Err("Oracle operation bound exceeded".into());
    }
    let out = input
        .iter()
        .map(|v| match apply(v) {
            Ok(v) => json!({"ok": v}),
            Err(e) => json!({"error": e}),
        })
        .collect::<Vec<_>>();
    std::io::stdout()
        .write_all(&serde_json::to_vec(&out).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}
