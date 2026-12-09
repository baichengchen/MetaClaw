//! Numerical differential driver; service ownership/durability are separate.
use metaclaw_lens::hemisphere;
use serde_json::{Value, json};
use std::io::Read;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 4 * 1024 * 1024 {
        return Err("Input exceeds4MiB".into());
    }
    let requests: Vec<Value> = serde_json::from_slice(&bytes)?;
    if requests.len() > 32 {
        return Err("Too many cases".into());
    }
    let mut results = Vec::new();
    let output = std::env::args().nth(1).map(std::path::PathBuf::from);
    if let Some(root) = &output {
        std::fs::create_dir(root)?;
    }
    for (index, r) in requests.into_iter().enumerate() {
        let mut checks = 0u64;
        let cancel_after = r["cancel_after"].as_u64();
        let result = hemisphere::evaluate(
            &r["scene"],
            &r["candidate"],
            r["use_symmetry"].as_bool().unwrap_or(true),
            || {
                checks += 1;
                cancel_after.is_some_and(|n| checks >= n)
            },
            |_| {},
        );
        results.push(match result {
            Ok(mut v) => {
                if let Some(root) = &output
                    && v["candidate"]["control"] == "design"
                {
                    v["run_id"] = json!(format!("lens-rust-{index}"));
                    v["requested_solver"] = json!("analytical");
                    v["action"] = json!("evaluate");
                    v["search_mode"] = json!("ado");
                    metaclaw_lens::outputs::save(&root.join(index.to_string()), &mut v)?;
                }
                json!({"ok":true,"result":v})
            }
            Err(e) => json!({"ok":false,"error":e}),
        });
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
