//! Development oracle entrypoint. No vendor or child process is launched.
use metaclaw_hfss::native::generic_geometry::Plan;
use serde_json::{Value, json};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("expected input/output paths".into());
    }
    let cases: Vec<Value> = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let mut rows = vec![];
    for case in cases {
        rows.push(match Plan::from_simir(&case["simir"]){Ok(plan)=>json!({"label":case["label"],"passed":true,"projection":plan.original_projection(),"plan":plan}),Err(e)=>json!({"label":case["label"],"passed":false,"error":e})});
    }
    use std::io::Write;
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[2])?;
    out.write_all(&serde_json::to_vec_pretty(&rows)?)?;
    out.sync_all()?;
    Ok(())
}
