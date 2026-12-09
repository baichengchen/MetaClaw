//! Bounded software differential driver; it does not execute a numerical solve.
use metaclaw_contracts::hemisphere;
use serde_json::{Value, json};
use std::io::Read;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(8 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * 1024 * 1024 {
        return Err("Contract diagnostic input exceeds 8 MiB".into());
    }
    let requests: Vec<Value> = serde_json::from_slice(&bytes)?;
    if requests.len() > 128 {
        return Err("Too many contract diagnostic cases".into());
    }
    let results:Vec<Value>=requests.iter().map(|r| {
        let result=match r["op"].as_str() {
            Some("result") => hemisphere::validate_result(&r["value"],r["run"].as_str(),r.get("scene")).map(|()|Value::Null),
            _ => hemisphere::validate_scene(&r["value"]).and_then(|()| {
                Ok(json!({"layout":hemisphere::layout(&r["value"] )?,"preview":hemisphere::geometry_preview(&r["value"],17,32)?}))
            }),
        };
        match result { Ok(value)=>json!({"ok":true,"value":value}),Err(e)=>json!({"ok":false,"error":e.to_string()}) }
    }).collect();
    println!(
        "{}",
        serde_json::to_string(&json!({"default":hemisphere::default_scene(),"results":results}))?
    );
    Ok(())
}
