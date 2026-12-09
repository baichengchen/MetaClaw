//! Bounded software-only differential driver. No runtime or model is linked.
use metaclaw_ado::{reply, scoring, selection};
use serde_json::{Value, json};
use std::io::{self, Read};
fn evaluate(v: &Value) -> Result<Value, String> {
    let op = v["op"].as_str().ok_or("op absent")?;
    let parse = |key: &str| v.get(key).cloned().ok_or_else(|| format!("{key} absent"));
    match op {
        "selection" => {
            let experiments: Vec<selection::Experiment> =
                serde_json::from_value(parse("experiments")?).map_err(|e| e.to_string())?;
            selection::validate(&experiments, 4096, None)?;
            let effects = serde_json::from_value(parse("effects")?).map_err(|e| e.to_string())?;
            let evaluated =
                serde_json::from_value(parse("evaluated")?).map_err(|e| e.to_string())?;
            let parent = v["parent_id"].as_str().ok_or("parent absent")?;
            let (legal, excluded) = selection::exclude_duplicates(
                &experiments,
                parent,
                v["parent_mask"].as_str().ok_or("mask absent")?,
                &evaluated,
                &effects,
            );
            let (shown, omitted) = selection::shortlist(
                &legal,
                v["maximum"].as_u64().ok_or("maximum absent")? as usize,
            );
            Ok(
                json!({"legal":legal,"excluded":excluded,"shown":shown,"omitted":omitted,"choice":if legal.is_empty(){None}else{Some(selection::deterministic_choice(parent,&legal,&effects)?)}}),
            )
        }
        "score" => {
            let samples: Vec<(u64, f64)> =
                serde_json::from_value(parse("samples")?).map_err(|e| e.to_string())?;
            let objective =
                serde_json::from_value(parse("objective")?).map_err(|e| e.to_string())?;
            serde_json::to_value(scoring::score(&samples, &objective)?).map_err(|e| e.to_string())
        }
        "seed" => Ok(json!(selection::attempt_seed(
            v["master"].as_u64().unwrap() as u32,
            v["round"].as_u64().unwrap() as u32,
            v["attempt"].as_u64().unwrap() as u32
        ))),
        "beam" => {
            let candidates: Vec<selection::CandidateScore> =
                serde_json::from_value(parse("candidates")?).map_err(|e| e.to_string())?;
            Ok(json!(selection::beam(
                &candidates,
                v["width"].as_u64().ok_or("width absent")? as usize
            )?))
        }
        "reply" => {
            let ctx = serde_json::from_value(parse("context")?).map_err(|e| e.to_string())?;
            match reply::validate(
                v["content"].as_str().ok_or("content absent")?,
                v["done_reason"].as_str().ok_or("done reason absent")?,
                &ctx,
            ) {
                Ok(valid) => Ok(json!({"accepted":valid})),
                Err(e) => Ok(json!({"rejected":e.code})),
            }
        }
        _ => Err("unknown operation".into()),
    }
}
fn main() {
    let mut raw = String::new();
    io::stdin()
        .take(16 * 1024 * 1024)
        .read_to_string(&mut raw)
        .unwrap();
    let inputs: Vec<Value> = serde_json::from_str(&raw).unwrap();
    let outputs: Vec<_> = inputs
        .iter()
        .map(|v| match evaluate(v) {
            Ok(o) => json!({"ok":o}),
            Err(e) => json!({"error":e}),
        })
        .collect();
    println!("{}", serde_json::to_string(&outputs).unwrap());
}
