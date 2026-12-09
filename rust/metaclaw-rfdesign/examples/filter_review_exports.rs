//! Export one exact Filter Studio spec/candidate document for offline review.
//! Input JSON: {"spec": ..., "candidate": ...}; output is a distinct review directory.
mod filter_demo_support;
use metaclaw_rfdesign::filter;
use serde_json::{Value, json};
use std::{fs, path::Path};

fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err("usage: filter_review_exports <spec-candidate.json> <output-directory>".into());
    }
    let doc: Value = serde_json::from_slice(&fs::read(&args[0]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let spec = filter::normalize_spec(&doc["spec"])?;
    let supplied = &doc["candidate"];
    let mut candidate = filter::evaluate(&spec, Some(&supplied["design"]))?;
    let id = supplied["id"].as_str().ok_or("candidate.id is required")?;
    candidate["id"] = json!(id);
    candidate["label"] = supplied["label"].clone();
    candidate["source"] = json!("fresh_rust_export_replay");
    let out = Path::new(&args[1]);
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut inventory = Vec::new();
    for format in ["svg", "dxf", "yaml", "s2p"] {
        let (bytes, media_type, _) =
            filter::operations::export_candidate(&spec, &candidate, format)?;
        let name = format!("selected.{format}");
        fs::write(out.join(&name), &bytes).map_err(|e| e.to_string())?;
        inventory.push(json!({"path":name,"bytes":bytes.len(),"media_type":media_type}));
    }
    fs::write(
        out.join("schematic.svg"),
        filter_demo_support::schematic(&spec, &candidate, id),
    )
    .map_err(|e| e.to_string())?;
    fs::write(out.join("selected.canonical.json"),serde_json::to_vec_pretty(&json!({"schema":"metaclaw.filter-review-design/1","design_id":id,"spec":spec,"candidate":candidate})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    fs::write(out.join("EXPORTS.json"),serde_json::to_vec_pretty(&json!({"schema":"metaclaw.filter-review-exports/1","design_id":id,"exports":inventory,"schematic":"schematic.svg","canonical":"selected.canonical.json","unsupported":["Gerber","Excellon"],"qualification":"quasi-static circuit model; no full-wave or fabrication qualification"})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    println!(
        "Exported schematic, copper, canonical design and Touchstone for {id} to {}",
        out.display()
    );
    Ok(())
}
