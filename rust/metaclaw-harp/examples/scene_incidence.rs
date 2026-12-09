//! CPU-only readback of exact scene catalogue support; no propagation.
use metaclaw_harp::scene::ScenePlan;
use serde_json::{Value, json};
use std::{fs, path::Path};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: scene_incidence REQUEST.json NEW_OUTPUT".into());
    }
    let request: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let support = plan.catalogue_support()?;
    let ids: Vec<_> = support.elements().keys().cloned().collect();
    let mut candidates = vec![Vec::<String>::new()];
    for i in [0, ids.len() / 2, ids.len().saturating_sub(1)] {
        if let Some(id) = ids.get(i) {
            candidates.push(vec![id.clone()]);
        }
    }
    candidates.push(ids.clone());
    for id in support.protected_conductor_ids() {
        candidates.push(vec![id.clone()]);
    }
    let masks: Vec<_> = candidates
        .iter()
        .map(|ids| match support.candidate_mask(ids) {
            Ok(mask) => json!({"conductor_ids":ids,"admitted":true,"mask":mask}),
            Err(error) => json!({"conductor_ids":ids,"admitted":false,"error":error}),
        })
        .collect();
    let result = json!({"scope":"CPU incidence only; no native dispatch","design_edges":support.design_edges(),"fixed_pec_edges":support.fixed_pec_edges(),
        "elements":support.elements(),"conductor_edges":support.conductor_edges(),"terminal_edges":support.terminal_edges(),"terminal_nodes":support.terminal_nodes(),
        "source_edges":support.source_edges(),"protected_conductor_ids":support.protected_conductor_ids(),"masks":masks});
    let output = Path::new(&args[2]);
    fs::create_dir(output)?;
    fs::write(
        output.join("RESULT.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!(
        "{}",
        json!({"design_edges":support.design_edges().len(),"fixed_edges":support.fixed_pec_edges().len(),"conductors":support.conductor_edges().len(),"output":output})
    );
    Ok(())
}
