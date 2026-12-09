//! Explicit bounded local journal interoperability fixture, no native/model worker.
use metaclaw_runtime::t1_service::{Result, journal::Journal, ledger, store::Store};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::Path,
};
fn main() -> Result<()> {
    let mut b = vec![];
    std::io::stdin()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut b)
        .map_err(|e| e.to_string())?;
    if b.len() > 16 * 1024 * 1024 {
        return Err("Fixture input bound exceeded".into());
    }
    let v: Value = serde_json::from_slice(&b).map_err(|e| e.to_string())?;
    let mut s = Store::open(
        Path::new(v["root"].as_str().ok_or("Root required")?),
        v["create"] == true,
        v["read_only"] == true,
    )?;
    let ops = v["operations"]
        .as_array()
        .filter(|a| a.len() <= 200)
        .ok_or("Bounded operations required")?;
    let mut out = vec![];
    for op in ops {
        let r = (|| -> Result<Value> {
            let id = op["id"].as_str().unwrap_or("");
            match op["op"].as_str().ok_or("Operation required")? {
                "trials" => Journal::new(
                    &mut s,
                    op["campaign"].as_str().ok_or("Campaign required")?,
                    op["arm"].as_str().ok_or("Arm required")?,
                )
                .and_then(|j| j.trials())
                .map(|v| json!(v)),
                "ledger" => ledger::snapshot(&s),
                "prompt_yaml" => metaclaw_runtime::t1_service::prompt_yaml::encode(&op["value"])
                    .map(Value::String),
                "get" => Ok(s.get(id, op["revision"].as_u64())?.unwrap_or(Value::Null)),
                "replay" => s.replay(id),
                "list" => s
                    .list(op["kind"].as_str().ok_or("Kind required")?)
                    .map(|v| json!(v)),
                "save" => s.save(
                    op["kind"].as_str().ok_or("Kind required")?,
                    &op["document"],
                    op["expected"].as_u64(),
                    op["operation"].as_str().ok_or("Operation name required")?,
                    op["at"].as_str().ok_or("Time required")?,
                    &serde_json::from_value::<BTreeMap<String, Value>>(op["artifacts"].clone())
                        .map_err(|e| e.to_string())?,
                ),
                _ => Err("Unsupported journal fixture operation".into()),
            }
        })();
        out.push(match r {
            Ok(v) => json!({"ok":v}),
            Err(e) => json!({"error":e}),
        });
    }
    s.close()?;
    std::io::stdout()
        .write_all(
            &serde_json::to_vec(&json!({"results":out,"closed":true}))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
}
