//! Development-only original-adapter differential. No vendor process or RPC.
use metaclaw_hfss::native::{resident_state, reuse, unit_sources};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    path::PathBuf,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let input = PathBuf::from(args.next().ok_or("input required")?);
    let output = PathBuf::from(args.next().ok_or("output required")?);
    if args.next().is_some() {
        return Err("only input and output accepted".into());
    }
    let mut bytes = Vec::new();
    std::fs::File::open(input)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("input exceeds 1MiB".into());
    }
    let cases: Vec<Value> = serde_json::from_slice(&bytes)?;
    if cases.len() > 1024 {
        return Err("case bound exceeded".into());
    }
    let mut results = vec![];
    for case in cases {
        let result = (|| -> Result<Value, String> {
            match case["kind"].as_str() {
                Some("reuse") => serde_json::from_value::<reuse::Request>(case["request"].clone())
                    .map_err(|e| e.to_string())?
                    .classify(),
                Some("unit") => {
                    let map: BTreeMap<String, String> =
                        serde_json::from_value(case["names"].clone()).map_err(|e| e.to_string())?;
                    let plan = unit_sources::Plan::from_simir(
                        &case["simir"],
                        case["selected"].as_str().ok_or("selected absent")?,
                        &map,
                    )?;
                    let observed =
                        unit_sources::assess(&plan.assignment, &case["types"], &case["source"])?;
                    Ok(
                        json!({"plan":plan.original_projection()?,"source_verified":observed["native_tuple_verified"]}),
                    )
                }
                Some("resident") => resident_state::assess_reset(
                    "Setup1",
                    serde_json::from_value(case["policy"].clone()).map_err(|e| e.to_string())?,
                    &serde_json::from_value(case["before"].clone()).map_err(|e| e.to_string())?,
                    &case["returned"],
                    &serde_json::from_value(case["after"].clone()).map_err(|e| e.to_string())?,
                ),
                _ => Err("unknown case".into()),
            }
        })();
        results.push(match result {
            Ok(v) => json!({"label":case["label"],"accepted":true,"result":v}),
            Err(e) => json!({"label":case["label"],"accepted":false,"error":e}),
        });
    }
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    file.write_all(&serde_json::to_vec_pretty(&results)?)?;
    file.sync_all()?;
    Ok(())
}
