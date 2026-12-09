//! Exact antenna family preparation/reuse receipt. No propagation or GPU work.
use metaclaw_harp::scene::metamaterial_family::Family;
use serde_json::{Value, json};
use std::{fs, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("expected MANIFEST.json CANDIDATES.json NEW_OUTPUT_DIRECTORY".into());
    }
    let manifest: Value = serde_json::from_slice(&fs::read(&args[1])?)?;
    let candidates: Vec<Value> = serde_json::from_slice(&fs::read(&args[2])?)?;
    let out = std::path::Path::new(&args[3]);
    fs::create_dir(out)?;
    let mut family = Family::from_manifest(&manifest)?;
    let mut rows = vec![];
    let mut previous_factors: Vec<Option<metaclaw_harp::scene::modes::ReusableModes>> = vec![];
    for (number, candidate) in candidates.iter().enumerate() {
        let start = Instant::now();
        let request = family.request(candidate)?;
        fs::write(
            out.join(format!("REQUEST-{number:02}.json")),
            serde_json::to_vec_pretty(&request)?,
        )?;
        let plan = family.plan(candidate)?;
        let mut forwards = vec![];
        for index in 0..plan.forward_count() {
            let prepared = plan.prepare_forward(index)?;
            let local = family.prepare_local(&plan, &prepared)?;
            let reusable = local.reusable();
            let reused = previous_factors
                .get(index)
                .and_then(Option::as_ref)
                .is_some_and(|prior| prior.shares_factor_storage(&reusable));
            if previous_factors.len() <= index {
                previous_factors.push(None);
            }
            previous_factors[index] = Some(reusable);
            forwards.push(json!({"forward_index":index,"frequencies_hz":prepared.frequencies,"receipt":local.receipt(),"actual_reduction":local.is_reduction(),"factor_storage_reused_from_previous_design":reused}));
        }
        rows.push(json!({"candidate":candidate,"forwards":forwards,"preparation_seconds":start.elapsed().as_secs_f64(),"native_steps":0}));
    }
    fs::write(
        out.join("PREPARATION.json"),
        serde_json::to_vec_pretty(
            &json!({"description":family.description(),"rows":rows,"native_steps":0,"scientific_qualification":false}),
        )?,
    )?;
    println!(
        "{}",
        json!({"output":out,"candidates":candidates.len(),"native_steps":0})
    );
    Ok(())
}
