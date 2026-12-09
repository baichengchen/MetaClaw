//! Original independently budgeted final checks. No dispatch or search feedback.
use super::{protocol::*, records};
use crate::{Result, coupling, study60};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub fn point_label(indices: &Value) -> Result<String> {
    let p: metaclaw_ado::lattice::Point =
        serde_json::from_value(indices.clone()).map_err(|e| e.to_string())?;
    let u = space().units(&p)?;
    Ok(format!(
        "p{}-{}-{}-{}",
        u["cq_ff"], u["lq_ph"], u["vcc_v"], u["vbias_v"]
    ))
}
/// Exact point grouping deduplicates equal best points across the two arms.
pub fn groups(members: &[Value]) -> Result<Vec<Value>> {
    if members.len() > 2 {
        return Err("At most one best point per original arm".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut out: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for member in members {
        closed(member, &["arm", "trial"])?;
        let arm = text(&member["arm"])?;
        if !["ado", "control"].contains(&arm) || !seen.insert(arm) {
            return Err("Independent unique original arms required".into());
        }
        let t = &member["trial"];
        records::checked_trial(t)?;
        if t["arm"] != arm || t["status"] != "completed" || t["eligible"] != true {
            return Err(
                "Final verification requires the arm's completed eligible best trial".into(),
            );
        }
        out.entry(point_key(&t["indices"])?)
            .or_default()
            .push(member.clone());
    }
    Ok(out
        .into_iter()
        .map(|(key, mut members)| {
            members.sort_by_key(|m| if m["arm"] == "ado" { 0 } else { 1 });
            json!({"point_key":key,"members":members})
        })
        .collect())
}
pub fn relative_s(a: &Value, b: &Value) -> Result<f64> {
    let decode = |v: &Value| -> Result<Vec<_>> {
        v.as_array()
            .filter(|a| a.len() == 14)
            .ok_or("Complete original fourteen-frequency S roster required")?
            .iter()
            .map(|m| coupling::decode_matrix(m, 2, 2))
            .collect()
    };
    let (a, b) = (decode(a)?, decode(b)?);
    let numerator = a
        .iter()
        .zip(&b)
        .map(|(a, b)| (a - b).norm_squared())
        .sum::<f64>()
        .sqrt();
    let denominator = b
        .iter()
        .map(|b| b.norm_squared())
        .sum::<f64>()
        .sqrt()
        .max(1e-15);
    let v = numerator / denominator;
    if !v.is_finite() {
        return Err("Nonfinite fresh full-network difference".into());
    }
    Ok(v)
}
pub fn fresh(members: &[Value], outcome: &Value, receipt: &Value, snapshot: &str) -> Result<Value> {
    let grouped = groups(members)?;
    if grouped.len() != 1
        || snapshot.is_empty()
        || receipt["family"] != "t1_verify"
        || receipt["status"] != "process_completed"
    {
        return Err("One exact completed fresh point and its independent receipt required".into());
    }
    let members = grouped[0]["members"].as_array().unwrap();
    let trial = &members[0]["trial"];
    let mut differences = json!({});
    let mut ranks = json!({});
    let mut same_all = true;
    for m in members {
        let arm = text(&m["arm"])?;
        let t = &m["trial"];
        differences[arm] = json!(relative_s(&outcome["S"], &t["S"])?);
        let mut same = outcome["status"] == t["status"]
            && outcome["eligible"] == t["eligible"]
            && outcome["feasible"] == t["feasible"];
        if same && !outcome["rank"].is_null() {
            let a = outcome["rank"].as_array().ok_or("Fresh rank missing")?;
            let b = t["rank"].as_array().ok_or("Original rank missing")?;
            if a.is_empty() || a.len() != b.len() {
                return Err("Fresh rank dimensions changed".into());
            }
            let maximum = a
                .iter()
                .zip(b)
                .map(|(a, b)| Ok((finite(a)? - finite(b)?).abs() / finite(b)?.abs().max(1.)))
                .collect::<Result<Vec<f64>>>()?
                .into_iter()
                .fold(0., f64::max);
            ranks[arm] = json!(maximum);
            same = a[0] == b[0] && maximum <= 1e-6;
        }
        let dc = study60::dc_agreement(
            &t["dc"]["terminal_voltages_V"],
            &outcome["dc"]["terminal_voltages_V"],
        )?;
        same_all &= same && dc["passed"] == true;
    }
    let passed = same_all
        && differences
            .as_object()
            .unwrap()
            .values()
            .all(|v| v.as_f64().is_some_and(|v| v <= 1e-6));
    Ok(
        json!({"kind":"fresh_best_point","arms":members.iter().map(|m|m["arm"].clone()).collect::<Vec<_>>(),"trial_ids":members.iter().map(|m|m["trial"]["id"].clone()).collect::<Vec<_>>(),"point":trial["point"],"point_key":trial["point_key"],"source_snapshot":snapshot,"case":receipt["case"],"execution_id":receipt["id"],"elapsed_seconds":receipt["elapsed_seconds"],"status":outcome["status"],"relative_S_difference":differences,"tolerance_relative":1e-6,"rank_relative_difference":ranks,"rank_tolerance_relative":1e-6,"metrics_status_equal":same_all,"dc_agreement_required":true,"passed":passed}),
    )
}
