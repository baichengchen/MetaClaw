//! Original three-point pilot decisions and scientific report. External work is
//! supplied by the runtime's separately charged stage owner.
use super::{campaign, circuit, metrics, protocol::*, records, search};
use crate::{Result, same_data};
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub const REFERENCE_PATH: &str =
    "python/metaclaw_solvers/rfic_amplifier/assets/circuit-t1-retained-s1.yaml";
/// Exact original packaged reference. This is retained evidence, not a fresh result.
pub const REFERENCE_BYTES: &[u8] = include_bytes!("assets/retained-s1.yaml");
pub fn points() -> Result<Vec<(&'static str, &'static str, Value)>> {
    let c = frozen("control", 120)?;
    Ok(vec![
        ("s01", "baseline", c["baseline_indices"].clone()),
        ("s02", "perturbation", c["perturbation_indices"].clone()),
        (
            "s03",
            "retained_s1",
            indices(&json!({"cq_ff":40.0,"lq_ph":100.0,"vcc_v":1.4,"vbias_v":1.1}))?,
        ),
    ])
}
pub fn reference(v: &Value) -> Result<()> {
    if v["schema"] != "metahz.rfic-circuit-t1-retained-reference/1" {
        return Err("Unsupported retained S1 reference".into());
    }
    let cases = v["cases"]
        .as_array()
        .filter(|a| a.len() == 1)
        .ok_or("Exactly one retained S1 case required")?;
    let c = &cases[0];
    if c["case_id"] != "s1" || !same_data(&c["fixture"], &circuit::fixture(&points()?[2].2)?) {
        return Err("Retained S1 fixture differs from the fixed pilot point".into());
    }
    let fs = v["frequencies_Hz"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 14)
        .ok_or("Retained band frequencies missing")?;
    for f in fs {
        if !BAND.iter().any(|b| finite(f).is_ok_and(|f| f == *b as f64)) {
            return Err("Retained S1 frequency is outside original band".into());
        }
    }
    let m = c["s_matrix"]
        .as_array()
        .filter(|a| a.len() == fs.len())
        .ok_or("Retained network roster differs")?;
    let mut nonzero = false;
    for matrix in m {
        let rows = matrix
            .as_array()
            .filter(|a| a.len() == 2)
            .ok_or("Retained network requires 2x2 matrices")?;
        for row in rows {
            for z in row
                .as_array()
                .filter(|a| a.len() == 2)
                .ok_or("Retained network row invalid")?
            {
                closed(z, &["re", "im"])?;
                nonzero |= finite(&z["re"])? != 0. || finite(&z["im"])? != 0.;
            }
        }
    }
    if !nonzero {
        return Err("Retained S1 reference is entirely zero".into());
    }
    closed(
        &c["dc_agreement"]["direct_terminal_voltages_V"],
        &["c", "b", "e", "bn"],
    )?;
    for key in ["c", "b", "e", "bn"] {
        finite(&c["dc_agreement"]["direct_terminal_voltages_V"][key])?;
    }
    if !c["Pdc_total_W"].is_f64() || finite(&c["Pdc_total_W"])? <= 0. {
        return Err("Retained S1 DC power must be a positive float".into());
    }
    Ok(())
}
pub fn validate_plan(v: &Value) -> Result<()> {
    closed(
        v,
        &[
            "schema",
            "smoke_id",
            "allocation",
            "points",
            "ngspice_executable",
            "ngspice_version",
            "reference",
        ],
    )?;
    let id = text(&v["smoke_id"])?;
    if v["schema"] != "metahz.rfic-circuit-t1-smoke/1"
        || !identifier(id)
        || !id.starts_with("t1smk_")
        || !campaign::absolute(text(&v["ngspice_executable"])?)
        || !text(&v["ngspice_version"])?.starts_with("ngspice-")
        || v["reference"] != REFERENCE_PATH
    {
        return Err("Pilot plan requires its exact stage and native identity".into());
    }
    let expected = stage_allocation("smoke", id, text(&v["allocation"]["created_at"])?)?;
    campaign::timestamp(text(&expected["created_at"])?)?;
    if v["allocation"] != expected || v["points"] != json!(points()?) {
        return Err(
            "Pilot plan must retain its three fixed points and independent allocation".into(),
        );
    }
    Ok(())
}
fn owned(plan: &Value, trials: &[Value], usage: &Value) -> Result<()> {
    validate_plan(plan)?;
    if usage["campaign_id"] != plan["smoke_id"] || usage["allocation"] != plan["allocation"] {
        return Err("Pilot usage belongs to a different stage".into());
    }
    let executions = usage["executions"]
        .as_array()
        .ok_or("Pilot execution roster missing")?;
    if executions.len() > 3 || executions.iter().any(|e| e["family"] != "t1_trial") {
        return Err("Pilot exceeds its separate three-attempt budget".into());
    }
    let mut ids = std::collections::BTreeSet::new();
    for t in trials {
        records::checked_trial(t)?;
        if t["campaign_id"] != plan["smoke_id"]
            || t["arm"] != "smoke"
            || !ids.insert(text(&t["id"])?)
        {
            return Err("Foreign or duplicate pilot trial".into());
        }
        let point = points()?
            .into_iter()
            .find(|(label, _, _)| t["candidate_id"] == format!("t1smk_{label}"))
            .ok_or("Unknown pilot point")?;
        if t["indices"] != point.2 || t["purpose"] != "smoke" || t["sequence"] != 1 {
            return Err("Pilot trial differs from fixed point".into());
        }
        let matches = executions.iter().filter(|e| e["case"] == t["id"]).count();
        if matches > 1 || t["status"] != "reserved" && (t["charged"] == true) != (matches == 1) {
            return Err("Pilot charge differs from trial closure".into());
        }
    }
    if executions
        .iter()
        .any(|e| !trials.iter().any(|t| t["id"] == e["case"]))
    {
        return Err("Unjournaled pilot execution".into());
    }
    Ok(())
}
pub fn next(
    plan: &Value,
    trials: &[Value],
    usage: &Value,
    stopped: Option<&str>,
    at: &str,
) -> Result<Value> {
    owned(plan, trials, usage)?;
    campaign::timestamp(at)?;
    if usage["executions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| ["running", "completion_unknown"].contains(&e["status"].as_str().unwrap_or("")))
    {
        return Err("Pilot has an unclosed charged execution".into());
    }
    for t in trials {
        if t["status"] == "reserved" {
            return Ok(json!({"kind":"resolve","trial_id":t["id"]}));
        }
    }
    if trials.iter().any(|t| t["status"] == "interrupted") {
        return Ok(json!({"kind":"report","status":"blocked_interrupted"}));
    }
    for (label, _, point) in points()? {
        let cid = format!("t1smk_{label}");
        let prior = trials
            .iter()
            .filter(|t| t["candidate_id"] == cid)
            .collect::<Vec<_>>();
        if prior.iter().any(|t| {
            [
                "completed",
                "model_limit_violation",
                "stability_undefined",
                "native_nonconvergence",
                "fatal",
            ]
            .contains(&t["status"].as_str().unwrap_or(""))
        }) {
            continue;
        }
        if let Some(stopped) = stopped {
            return Ok(json!({"kind":"report","status":"interrupted","stopped":stopped}));
        }
        if usage["executions"].as_array().unwrap().len() >= 3 {
            continue;
        }
        let c = json!({"id":plan["smoke_id"],"arm":"smoke"});
        let candidate = json!({"id":cid,"parameters":{"kind":"fixed_point"},"attribution":"fixed_protocol","model_execution_id":null});
        let mut trial =
            search::reserve(&c, &candidate, &point, 1, prior.len() as u64 + 1, None, at)?;
        trial["purpose"] = json!("smoke");
        records::trial(&trial)?;
        return Ok(json!({"kind":"launch","trial":trial}));
    }
    Ok(json!({"kind":"report","status":"final"}))
}
pub fn report(
    plan: &Value,
    trials: &[Value],
    usage: &Value,
    reference_data: &Value,
    stopped: Option<&str>,
    at: &str,
) -> Result<Value> {
    owned(plan, trials, usage)?;
    reference(reference_data)?;
    campaign::timestamp(at)?;
    let decision = next(plan, trials, usage, stopped, at)?;
    if decision["kind"] != "report" {
        return Err("Pilot still requires a bounded operation".into());
    }
    let blocked = trials
        .iter()
        .filter(|t| t["status"] == "interrupted")
        .collect::<Vec<_>>();
    let mut results = BTreeMap::new();
    for (label, name, _) in points()? {
        let candidates = trials
            .iter()
            .filter(|t| t["candidate_id"] == format!("t1smk_{label}"))
            .collect::<Vec<_>>();
        if let Some(t) = candidates
            .iter()
            .find(|t| {
                [
                    "completed",
                    "model_limit_violation",
                    "stability_undefined",
                    "native_nonconvergence",
                ]
                .contains(&t["status"].as_str().unwrap_or(""))
            })
            .or(candidates.last())
        {
            results.insert(name, *t);
        }
    }
    let executions = usage["executions"].as_array().unwrap();
    let durations = executions
        .iter()
        .filter(|e| e["status"] == "process_completed")
        .filter_map(|e| e["elapsed_seconds"].as_f64())
        .collect::<Vec<_>>();
    let maximum = durations.iter().copied().reduce(f64::max);
    let mut v = json!({"schema":"metahz.rfic-circuit-t1-smoke/1","smoke_id":plan["smoke_id"],"recorded_at":at,"status":decision["status"],"stopped":stopped,"blocked_interruptions":blocked.iter().map(|t|json!({"trial_id":t["id"],"error":t["error"],"execution_id":t["native"]["execution_id"]})).collect::<Vec<_>>(),"charged_native_attempts":executions.len(),"native_limit":3,"trials":{},"timing":{"durations_seconds":durations,"maximum_seconds":maximum,"timeout_seconds":120,"timeout_adequate":maximum.is_some_and(|m|4.*m<=120.),"rule":"Freeze 120 s only if 4 x maximum observed duration <= 120 s; three samples bound nothing statistically"},"perturbation_causality":null,"retained_reproduction":null});
    for (name, t) in &results {
        v["trials"][name] = json!({"trial_id":t["id"],"status":t["status"],"charged":t["charged"],"execution_id":t["native"]["execution_id"],"elapsed_seconds":t["native"]["elapsed_seconds"],"peak_rss_bytes":t["native"]["peak_rss_bytes"],"error":t["error"],"summary":if t["status"]=="completed"{search::summary(t)?}else{Value::Null}});
    }
    if blocked.is_empty() {
        if let (Some(a), Some(b)) = (results.get("baseline"), results.get("perturbation"))
            && a["status"] == "completed"
            && b["status"] == "completed"
        {
            let maximum = dc_difference(
                &a["dc"]["terminal_voltages_V"],
                &b["dc"]["terminal_voltages_V"],
            )?;
            let a = metrics::network(&a["S"])?;
            let b = metrics::network(&b["S"])?;
            let change = b
                .iter()
                .zip(&a)
                .map(|(b, a)| (b - a).norm_squared())
                .sum::<f64>()
                .sqrt()
                / a.iter()
                    .map(|m| m.norm_squared())
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-15);
            v["perturbation_causality"] = json!({"dc_agreement_passed":maximum<=1e-12,"maximum_dc_difference_V":maximum,"complete_S_relative_change":change,"passed":maximum<=1e-12&&change>1e-6});
        }
        if let Some(s) = results.get("retained_s1")
            && records::MEASURED.contains(&text(&s["status"])?)
        {
            let c = &reference_data["cases"][0];
            let native = metrics::network(&s["S"])?;
            let mut delta = 0.;
            let mut norm = 0.;
            for (f, m) in reference_data["frequencies_Hz"]
                .as_array()
                .unwrap()
                .iter()
                .zip(c["s_matrix"].as_array().unwrap())
            {
                let k = FREQUENCIES
                    .iter()
                    .position(|n| *n as f64 == f.as_f64().unwrap())
                    .unwrap();
                for r in 0..2 {
                    for col in 0..2 {
                        let re = finite(&m[r][col]["re"])?;
                        let im = finite(&m[r][col]["im"])?;
                        delta += (native[k][(r, col)].re - re).powi(2)
                            + (native[k][(r, col)].im - im).powi(2);
                        norm += re * re + im * im;
                    }
                }
            }
            let relative = delta.sqrt() / norm.sqrt().max(1e-15);
            let maximum = dc_difference(
                &c["dc_agreement"]["direct_terminal_voltages_V"],
                &s["dc"]["terminal_voltages_V"],
            )?;
            let pdc = (finite(&s["dc"]["Pdc_total_W"])? - finite(&c["Pdc_total_W"])?).abs()
                / finite(&c["Pdc_total_W"])?;
            v["retained_reproduction"] = json!({"source":reference_data["provenance"]["source_path"],"frozen_reference":REFERENCE_PATH,"retained_campaign_id":reference_data["campaign_id"],"fixture_identical":true,"frequencies_Hz":reference_data["frequencies_Hz"],"complete_S_relative_difference":relative,"tolerance_relative":1e-6,"dc_agreement_passed":maximum<=1e-12,"maximum_dc_difference_V":maximum,"Pdc_relative_difference":pdc,"passed":relative<=1e-6&&maximum<=1e-12});
        }
    }
    v["passed"] = json!(
        v["status"] == "final"
            && results.len() == 3
            && results.values().all(|t| t["status"] == "completed")
            && v["perturbation_causality"]["passed"] == true
            && v["retained_reproduction"]["passed"] == true
    );
    v["evaluation"] = json!(match text(&v["status"])? {
        "final" => "evaluated",
        "interrupted" => "resumable_uncharged_stop",
        _ => "not_evaluated_charged_interruption",
    });
    v["claims"] = json!({"native_executed":executions.iter().any(|e|e["status"]=="process_completed"),"physical_rf_validation":false,"scope":"Native T1 execution pilot and retained-point reproduction only"});
    Ok(v)
}
fn dc_difference(a: &Value, b: &Value) -> Result<f64> {
    closed(a, &["c", "b", "e", "bn"])?;
    closed(b, &["c", "b", "e", "bn"])?;
    let mut m = 0f64;
    for k in ["c", "b", "e", "bn"] {
        m = m.max((finite(&a[k])? - finite(&b[k])?).abs())
    }
    Ok(m)
}

/// Original public job outcome. Process completion alone is never a passed pilot.
pub fn outcome(document: &Value) -> Result<(&'static str, String)> {
    Ok(match text(&document["status"])? {
        "blocked_interrupted" => {
            let ids = document["blocked_interruptions"].as_array().ok_or("Pilot interruption inventory missing")?.iter().map(|t| text(&t["trial_id"])).collect::<Result<Vec<_>>>()?.join(", ");
            ("blocked", format!("A charged pilot attempt was interrupted ({}). The reviewed budget has no retry, so this pair's pilot is blocked and never relaunches; its checks were not evaluated.", if ids.is_empty(){"an attempt"}else{&ids}))
        },
        "interrupted" => ("paused",format!("Pilot stopped before its next launch ({}). No attempt was interrupted, so running the pilot again continues within its three-attempt ledger.",text(&document["stopped"])?)),
        "final" if document["passed"] == true => ("completed","Pilot passed: baseline and perturbation completed, CQ changed S with an unchanged DC point, and the retained reference point reproduced.".into()),
        "final" => {
            let unmeasured = ["baseline","perturbation","retained_s1"].into_iter().filter(|name|document["trials"][name]["status"]!="completed").collect::<Vec<_>>();
            if !unmeasured.is_empty() { ("partial",format!("Pilot ended without a completed native result for: {}. Its checks are not evaluated and it is not a passed pilot.",unmeasured.join(", "))) }
            else {
                let failed = [("perturbation causality","perturbation_causality"),("retained-point reproduction","retained_reproduction")].into_iter().filter(|(_,key)|document[*key]["passed"]!=true).map(|(label,_)|label).collect::<Vec<_>>();
                ("failed",format!("Pilot measured all three points but did not pass: {}.",failed.join(", ")))
            }
        },
        _ => return Err("Unsupported pilot document status".into()),
    })
}

pub fn public_report(
    document: &Value,
    trials: &[Value],
    usage: &Value,
    pair_id: &str,
) -> Result<Value> {
    if !identifier(pair_id) || !pair_id.starts_with("t1pair_") {
        return Err("Pilot public report requires its paired owner".into());
    }
    let executions = usage["executions"]
        .as_array()
        .ok_or("Pilot execution roster missing")?;
    let mut views = vec![];
    // Preserve Python's fixed protocol order, independent of JSON map ordering.
    for (_, name, _) in points()? {
        if let Some(item) = document["trials"].get(name) {
            let t = trials
                .iter()
                .find(|t| t["id"] == item["trial_id"])
                .ok_or("Pilot document trial missing")?;
            let index = executions
                .iter()
                .filter(|e| e["family"] == "t1_trial")
                .position(|e| e["case"] == t["id"])
                .map(|i| i + 1);
            views.push(super::reports::trial(t, index, None)?);
        }
    }
    let (outcome, detail) = outcome(document)?;
    let status = match outcome {
        "completed" => "passed",
        "paused" => "interrupted",
        "blocked" => "blocked",
        "failed" => "not_passed",
        _ => "incomplete",
    };
    Ok(
        json!({"schema":"metahz.rfic-circuit-t1-smoke-report/1","pair_id":pair_id,"status":status,"recorded_at":document["recorded_at"],"trials":views,"max_duration_seconds":document["timing"]["maximum_seconds"],"timeout_adequate":if document["timing"]["maximum_seconds"].is_null(){Value::Null}else{document["timing"]["timeout_adequate"].clone()},"detail":detail}),
    )
}
