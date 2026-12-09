//! Original paired endpoint, computed from independent owned journals. The
//! separate final stage never contributes evaluations to either search arm.
use super::{Result, application::Config, native, operations::Finished, pairs, verification_stage};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{comparison as core, protocol::*, records, verification};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path, sync::atomic::AtomicBool};

fn optional(root: &Path, name: &str) -> Result<Value> {
    let p = root.join(name);
    if p.exists() {
        files::yaml(&p, 64 << 10)
    } else {
        Ok(Value::Null)
    }
}
fn check_trials(root: &Path, trials: &[Value], usage: &Value) -> Result<Vec<Value>> {
    let mut diagnostics = vec![];
    for t in trials {
        records::checked_trial(t)?;
        if records::MEASURED.contains(&text(&t["status"])?) {
            let relative = text(&t["run_directory"])?;
            super::store::artifact_name(relative)?;
            let o = native::readback(&root.join(relative), &root.join("snapshot/models"), t)?;
            let receipt = files::yaml(&root.join(relative).join("native-receipt.yaml"), 1 << 20)?;
            let mut summary = super::journal::native_summary(&receipt);
            // Original measured trials include a physical model-file binding
            // alongside the deliberately smaller receipt projection.
            if t["native"].get("model_binding").is_some() {
                let mut names = native::model_files(&root.join("snapshot/models"))?
                    .into_iter()
                    .filter_map(|(_, name)| name.strip_prefix("models/").map(str::to_owned))
                    .collect::<Vec<_>>();
                names.sort();
                summary["model_binding"] = json!({"comparison":"direct_byte_equality","deck_includes":["models/cornerHBT.lib"],"model_files":names});
            }
            if summary != t["native"]
                || !usage["executions"]
                    .as_array()
                    .is_some_and(|a| a.contains(&receipt))
            {
                return Err(
                    "Trial raw receipt differs from its immutable journal and ledger".into(),
                );
            }
            let legacy = receipt.get("owned_process_close").is_none()
                && receipt.get("cleanup_verified").is_none();
            if legacy {
                if ["worker-request.json", "worker-close.json", "outcome.json"]
                    .iter()
                    .any(|n| root.join(relative).join(n).exists())
                    || receipt["status"] != "process_completed"
                    || receipt["exit_code"] != 0
                    || receipt["engine"] != "ngspice"
                    || receipt["case"] != t["id"]
                    || receipt["campaign_id"] != t["campaign_id"]
                {
                    return Err(
                        "Legacy trial has a conflicting modern owner or incomplete receipt".into(),
                    );
                }
                for key in ["status", "dc", "eligible", "feasible", "frequencies_Hz"] {
                    if o[key] != t[key] {
                        return Err(format!("Legacy raw replay {key} differs"));
                    }
                }
                let s = verification::relative_s(&o["S"], &t["S"])?;
                let rank = if t["rank"].is_null() && o["rank"].is_null() {
                    0.
                } else {
                    let a = t["rank"]
                        .as_array()
                        .filter(|a| a.len() == 5)
                        .ok_or("Original rank missing")?;
                    let b = o["rank"]
                        .as_array()
                        .filter(|a| a.len() == 5)
                        .ok_or("Replayed rank missing")?;
                    if a[0] != b[0] {
                        return Err("Legacy rank category differs".into());
                    }
                    let mut norm = 0.;
                    let mut delta = 0.;
                    for (a, b) in a.iter().zip(b) {
                        let a = finite(a)?;
                        let b = finite(b)?;
                        norm += a * a;
                        delta += (a - b) * (a - b);
                    }
                    f64::sqrt(delta) / f64::sqrt(norm).max(1e-15)
                };
                if s > 1e-6 || rank > 1e-6 {
                    return Err("Legacy raw replay exceeds original complete-S/rank gates".into());
                }
                diagnostics.push(json!({"trial_id":t["id"],"mode":"legacy_cross_language_readback","exact_replay":false,"complete_S_relative":s,"rank_relative":rank,"relative_limit":1e-6,"dc_and_flags_exact":true,"metrics_exact":o["metrics"]==t["metrics"],"stored_values_preserved":true}));
                continue;
            }
            for key in [
                "status",
                "dc",
                "metrics",
                "S",
                "rank",
                "eligible",
                "feasible",
                "frequencies_Hz",
            ] {
                if o[key] != t[key] {
                    return Err(format!(
                        "Paired trial {key} differs from exact native replay"
                    ));
                }
            }
            diagnostics.push(
                json!({"trial_id":t["id"],"mode":"exact_owned_raw_replay","exact_replay":true}),
            );
        }
    }
    Ok(diagnostics)
}
fn readback_summary(evidence: &Value) -> Result<Value> {
    let mut rows = 0;
    let mut legacy = 0;
    for arm in ["ado", "control"] {
        for row in evidence["raw_replay"][arm]
            .as_array()
            .ok_or("Raw readback inventory missing")?
        {
            rows += 1;
            if row["exact_replay"] != true {
                legacy += 1;
            }
        }
    }
    Ok(
        json!({"mode":if legacy==0{"exact_owned_raw_replay"}else{"legacy_cross_language_readback"},"exact_replay":legacy==0,"trials":rows,"legacy_trials":legacy,"legacy_relative_limit":if legacy==0{Value::Null}else{json!(1e-6)},"stored_values_preserved":true,"scope":"Retained raw readback only; fresh independent verification and physical qualification remain separate"}),
    )
}
fn differences(pair: &Path, snapshot: &Value) -> Result<Vec<String>> {
    let mut result = vec![];
    let mut total = 0usize;
    for (group, folder) in [("sources", "source"), ("models", "models")] {
        for n in snapshot[group]
            .as_array()
            .ok_or("Paired snapshot roster missing")?
        {
            let n = text(n)?;
            super::store::artifact_name(n)?;
            let a = pair.join("ado/snapshot").join(folder).join(n);
            let b = pair.join("control/snapshot").join(folder).join(n);
            if !a.exists() || !b.exists() {
                result.push(format!("{group}:{n}"));
                continue;
            }
            let a = files::bytes(&a, 64 << 20)?;
            let b = files::bytes(&b, 64 << 20)?;
            total = total
                .checked_add(a.len())
                .and_then(|n| n.checked_add(b.len()))
                .ok_or("Snapshot byte count overflow")?;
            if total > 128 << 20 {
                return Err("Paired snapshot exceeds bounded original roster".into());
            }
            if a != b {
                result.push(format!("{group}:{n}"));
            }
        }
    }
    Ok(result)
}
fn leakage(pair: &Path, input: &Value) -> Result<Vec<String>> {
    let ids = |arm: &str| -> Result<BTreeSet<&str>> {
        input[arm]["trials"]
            .as_array()
            .ok_or("Paired trial inventory missing")?
            .iter()
            .map(|t| text(&t["id"]))
            .collect()
    };
    let ado = ids("ado")?;
    let control = ids("control")?;
    let root = pair.join("ado/model-requests");
    let mut result = vec![];
    if !root.exists() {
        return Ok(result);
    }
    files::safe(&root)?;
    let mut paths = vec![];
    for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        files::safe(&p)?;
        if p.extension().is_some_and(|s| s == "yaml") {
            paths.push(p);
        }
        if paths.len() > 18 {
            return Err("Paired model-request roster exceeds original allocation".into());
        }
    }
    paths.sort();
    for p in paths {
        let raw = files::bytes(&p, 2 << 20)?;
        let text = std::str::from_utf8(&raw).map_err(|e| e.to_string())?;
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("Model request filename is not UTF8")?;
        if text.contains("t1ctl_") || control.iter().any(|id| text.contains(id)) {
            result.push(name.to_owned());
        }
        let v: Value = serde_yaml_ng::from_slice(&raw).map_err(|e| e.to_string())?;
        if v.get("offered_trial_ids")
            .filter(|v| !v.is_null())
            .map(|v| v.as_array().ok_or("Invalid offered trial roster"))
            .transpose()?
            .is_some_and(|ids| {
                ids.iter()
                    .any(|id| id.as_str().is_none_or(|s| !ado.contains(s)))
            })
        {
            result.push(format!("{name}:offered_foreign_trial"));
        }
    }
    Ok(result)
}
fn selected(input: &Value, document: &Value) -> Result<Vec<Value>> {
    let mut members = vec![];
    for arm in ["ado", "control"] {
        let id = &document["diagnostics"][arm]["best_trial_id"];
        if !id.is_null() {
            let trial = input[arm]["trials"]
                .as_array()
                .ok_or("Paired trials missing")?
                .iter()
                .find(|t| t["id"] == *id)
                .ok_or("Selected incumbent is not an owning arm trial")?;
            members.push(json!({"arm":arm,"trial":trial}));
        }
    }
    Ok(members)
}
pub(super) fn run(config: &Config, record: &Value, cancel: &AtomicBool) -> Result<Finished> {
    let mut cleanup = json!({"cleanup_verified":true,"controller_joined":true,"native_or_model_dispatched":false});
    let mut usage = None;
    match run_owned(config, record, cancel, &mut cleanup, &mut usage) {
        Ok(done) => Ok(done),
        Err(error) => Ok(Finished {
            report: Value::Null,
            usage,
            evidence: None,
            outcome: "blocked".into(),
            error: Some(error),
            cleanup,
        }),
    }
}
fn run_owned(
    config: &Config,
    record: &Value,
    cancel: &AtomicBool,
    cleanup: &mut Value,
    usage: &mut Option<Value>,
) -> Result<Finished> {
    let pair = pairs::directory(&config.root, text(&record["pair_id"])?)?;
    let mut evidence = json!({"schema":"metaclaw.rfic-t1-comparison-source/1","arms":{},"public":{},"input":{"final_verification":{"status":"not_run","ledger":null,"checks":[]},"created_at":files::now()?}});
    for arm in ["ado", "control"] {
        let root = pair.join(arm);
        let (public, e) = pairs::arm_evidence(&root, false)?;
        if e["campaign"]["id"] != record["arms"][arm]
            || e["campaign"]["pair_id"] != record["pair_id"]
        {
            return Err("Paired journal differs from catalog owner".into());
        }
        evidence["raw_replay"][arm] = json!(check_trials(
            &root,
            e["trials"].as_array().ok_or("Trial inventory missing")?,
            &e["usage"],
        )?);
        evidence["input"][arm] = json!({"root":root,"campaign":e["campaign"],"state":e["state"],"trials":e["trials"],"usage":e["usage"],"terminal":e["terminal"],"deadline":e["deadline"],"cancel":e["cancel"],"start":optional(&root,"arm-start.yaml")?,"live_owners":false});
        evidence["arms"][arm] = e;
        evidence["public"][arm] = public;
    }
    evidence["input"]["snapshot_differences"] = json!(differences(
        &pair,
        &evidence["input"]["ado"]["campaign"]["snapshot"]
    )?);
    evidence["input"]["cross_arm_leakage"] = json!(leakage(&pair, &evidence["input"])?);
    let before = core::compare(&evidence["input"])?;
    let members = selected(&evidence["input"], &before)?;
    let failed = before["primary_endpoint"]["failed_gates"]
        .as_array()
        .ok_or("Comparison gates missing")?
        .iter()
        .filter(|g| **g != "final_verification")
        .filter_map(Value::as_str)
        .collect::<Vec<_>>();
    let final_stage = if !failed.is_empty() {
        json!({"status":"refused","ledger":null,"checks":[],"blocker":format!("failed gates: {}",failed.join(", "))})
    } else {
        *cleanup = json!({"cleanup_verified":false,"controller_joined":true,"reason":"Final stage has not returned an explicit ownership receipt"});
        let stage = verification_stage::run(config, record, &before, &members, cancel, 1800)?;
        *cleanup = stage.cleanup;
        *usage = Some(
            json!({"charged_native_attempts":stage.usage["executions"].as_array().ok_or("Verification executions missing")?.len(),"native_attempt_limit":10,"live_model_rounds":0,"model_requests":0,"model_request_limit":0}),
        );
        evidence["verification_usage"] = stage.usage;
        match stage.result {
            Ok(value) => value,
            Err(error) => {
                return Ok(Finished {
                    report: Value::Null,
                    usage: usage.clone(),
                    evidence: None,
                    outcome: "blocked".into(),
                    error: Some(error),
                    cleanup: cleanup.clone(),
                });
            }
        }
    };
    evidence["input"]["final_verification"] = final_stage;
    let document = core::compare(&evidence["input"])?;
    let mut report = core::public_report(
        &document,
        &evidence["public"]["ado"],
        &evidence["public"]["control"],
    )?;
    report["readback"] = readback_summary(&evidence)?;
    evidence["document"] = document.clone();
    let outcome = match document["final_verification"]["status"].as_str() {
        Some("interrupted") => "paused",
        Some("blocked" | "blocked_interrupted") => "blocked",
        _ if document["primary_endpoint"]["evaluable"] == true => "completed",
        _ => "partial",
    };
    let error = if outcome == "completed" {
        None
    } else {
        Some("The original paired comparison gates did not all pass; no verdict is admitted".into())
    };
    Ok(Finished {
        report,
        usage: usage.clone(),
        evidence: Some(evidence),
        outcome: outcome.into(),
        error,
        cleanup: cleanup.clone(),
    })
}

/// Historical reads replay saved journal revisions and raw evidence only.
pub(super) fn verify(
    config: &Config,
    record: &Value,
    evidence: &Value,
    report: &Value,
) -> Result<()> {
    if evidence["schema"] != "metaclaw.rfic-t1-comparison-source/1" {
        return Err("Paired comparison source missing".into());
    }
    let pair = pairs::directory(&config.root, text(&record["pair_id"])?)?;
    for arm in ["ado", "control"] {
        let root = pair.join(arm);
        let e = &evidence["arms"][arm];
        pairs::verify_arm_evidence(&root, e, &evidence["public"][arm])?;
        let expected = json!({"root":root,"campaign":e["campaign"],"state":e["state"],"trials":e["trials"],"usage":e["usage"],"terminal":e["terminal"],"deadline":e["deadline"],"cancel":e["cancel"],"start":optional(&root,"arm-start.yaml")?,"live_owners":false});
        if expected != evidence["input"][arm] || e["campaign"]["id"] != record["arms"][arm] {
            return Err("Historical comparison differs from its owning journal projection".into());
        }
        if json!(check_trials(
            &root,
            e["trials"].as_array().ok_or("Trial inventory missing")?,
            &e["usage"],
        )?) != evidence["raw_replay"][arm]
        {
            return Err("Saved raw replay diagnostic differs".into());
        }
    }
    if json!(differences(
        &pair,
        &evidence["input"]["ado"]["campaign"]["snapshot"]
    )?) != evidence["input"]["snapshot_differences"]
        || json!(leakage(&pair, &evidence["input"])?) != evidence["input"]["cross_arm_leakage"]
    {
        return Err("Historical comparison source or feedback differs".into());
    }
    let document = core::compare(&evidence["input"])?;
    let mut public = core::public_report(
        &document,
        &evidence["public"]["ado"],
        &evidence["public"]["control"],
    )?;
    public["readback"] = readback_summary(evidence)?;
    if document != evidence["document"] || public != *report {
        return Err("Comparison differs from exact original projection".into());
    }
    if let Some(usage) = evidence.get("verification_usage") {
        verification_stage::verify_saved(
            &pair,
            &selected(&evidence["input"], &document)?,
            usage,
            &document["final_verification"],
        )?;
    } else if document["final_verification"]["status"] != "refused" {
        return Err("Comparison lacks its independent verification ledger evidence".into());
    }
    Ok(())
}
