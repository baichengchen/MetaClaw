//! Work runs on the service's owned thread, never on the HTTP event loop.
use super::{
    Result, application::Config, domain, guard::Guard, ledger, native, pairs, pilot, recovery,
    runtime_boundary::RuntimeBoundary, store::Store,
};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{campaign, protocol::*, reports};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};
pub struct Finished {
    pub report: Value,
    pub usage: Option<Value>,
    pub evidence: Option<Value>,
    pub outcome: String,
    pub error: Option<String>,
    pub cleanup: Value,
}
pub fn readiness(config: &Config, dir: &Path, cancel: &AtomicBool) -> Result<(Value, bool)> {
    let mut blockers = vec![];
    let mut cleanup = true;
    #[cfg(windows)]
    let probe = native::probe(&config.native, dir);
    #[cfg(not(windows))]
    let probe: Result<Value> = Err("T1 process ownership requires Windows".into());
    let native_ok = match probe {
        Ok(_) => true,
        Err(e) => {
            blockers.push(e);
            cleanup = files::json(&dir.join("probe-close.json"), 1 << 20)
                .is_ok_and(|v| v["child_exited"] == true && v["active_job_processes"] == 0);
            false
        }
    };
    let mut check = || {
        if cancel.load(Ordering::SeqCst) {
            Err(metaclaw_contracts::ApiError::invalid("Readiness cancelled"))
        } else {
            Ok(())
        }
    };
    let mut installed = vec![];
    match crate::lens_model::request(&config.model_endpoint, "/api/tags", None, 5., &mut check) {
        Ok(v) => {
            if let Some(names) = v["models"].as_array().filter(|a| a.len() <= 256) {
                for model in names {
                    if let Some(name) = model["name"].as_str().filter(|s| pairs::model_name(s)) {
                        installed.push(name.to_owned())
                    }
                }
            } else {
                blockers.push("Invalid installed model catalogue".into())
            }
        }
        Err(e) => blockers.push(format!("Model catalogue unavailable: {e}")),
    }
    let model_ok = installed.iter().any(|s| s == &config.default_model);
    if !model_ok {
        blockers.push(
            "Configured default model is not installed; no download or replacement is performed"
                .into(),
        )
    }
    Ok((
        json!({"schema":"metahz.rfic-circuit-t1-runtime-readiness/1","ready":native_ok&&model_ok&&blockers.is_empty(),"checked_at":files::now()?,"worker":{"available":true,"detail":"Circuit T1 controller with an owned Windows Job worker"},"native":{"ready":native_ok,"version":if native_ok{Some(&config.native.expected_version)}else{None},"detail":"External ngspice identity is checked with a bounded version-only process; no circuit calculation"},"model":{"ready":model_ok,"default":config.default_model,"installed":installed,"detail":"External local Ollama catalogue; no model inference or download"},"study":reports::catalog()?,"blockers":blockers}),
        cleanup,
    ))
}
pub fn perform(config: &Config, request: &Value, cancel: Arc<AtomicBool>) -> Result<Finished> {
    let pair_id = text(&request["pair_id"])?;
    let record = pairs::load(&config.root, pair_id)?;
    let operation = text(&request["operation"])?;
    let empty_close = json!({"cleanup_verified":true,"controller_joined":true,"native_or_model_dispatched":false});
    if operation == "compare" {
        return super::comparison::run(config, &record, &cancel);
    }
    if operation == "init" {
        if cancel.load(Ordering::SeqCst) {
            return Err("Initialization cancelled before source capture".into());
        }
        let inputs = pairs::initialize(config, &record)?;
        return Ok(Finished {
            report: json!({"schema":"metahz.rfic-circuit-t1-pair-init/1","pair_id":pair_id,"arms":{"control":{"campaign_id":record["arms"]["control"],"campaign":inputs["control"]},"ado":{"campaign_id":record["arms"]["ado"],"campaign":inputs["ado"]}}}),
            evidence: None,
            usage: None,
            outcome: "completed".into(),
            error: None,
            cleanup: empty_close,
        });
    }
    if operation == "smoke" {
        let root = pairs::directory(&config.root, pair_id)?.join("smoke");
        let id = format!(
            "t1smk_{}",
            pair_id
                .strip_prefix("t1pair_")
                .ok_or("Exact pair required")?
        );
        let plan = pilot::initialize(config, &root, &id)?;
        let r = pilot::run(config, &root, &plan, &cancel, 1200)?;
        let usage = json!({"charged_native_attempts":r.usage["counts"]["t1_trial"],"native_attempt_limit":3,"live_model_rounds":0,"model_requests":0,"model_request_limit":0});
        let (report, outcome, error) = match r.result {
            Ok(d) => {
                let e = r.evidence.as_ref().ok_or("Pilot report evidence missing")?;
                let (outcome, detail) = metaclaw_amplifier::t1::pilot::outcome(&d)?;
                let report = metaclaw_amplifier::t1::pilot::public_report(
                    &d,
                    e["trials"].as_array().ok_or("Pilot trials missing")?,
                    &r.usage,
                    pair_id,
                )?;
                (
                    report,
                    outcome.to_owned(),
                    if outcome == "completed" {
                        None
                    } else {
                        Some(detail)
                    },
                )
            }
            Err(e) => (Value::Null, "blocked".into(), Some(e)),
        };
        return Ok(Finished {
            report,
            usage: Some(usage),
            evidence: r.evidence,
            outcome,
            error,
            cleanup: r.cleanup,
        });
    }
    let arm = text(&request["arm"])?;
    if !["control", "ado"].contains(&arm) {
        return Err("Exact paired arm required".into());
    }
    let root = pairs::directory(&config.root, pair_id)?.join(arm);
    let c = files::yaml(&root.join("campaign.yaml"), 1 << 20)?;
    campaign::validate(&c)?;
    if c["id"] != record["arms"][arm] || c["pair_id"] != pair_id {
        return Err("Recorded campaign differs from pair owner".into());
    }
    if operation == "status" {
        let (report, evidence) = pairs::arm_evidence(&root, false)?;
        return Ok(Finished {
            outcome: if report["status"] == "not_started" {
                "completed".into()
            } else {
                text(&report["status"])?.into()
            },
            report,
            evidence: Some(evidence),
            usage: None,
            error: None,
            cleanup: empty_close,
        });
    }
    if !["run", "reconcile"].contains(&operation) {
        return Err("Operation has no admitted T1 controller".into());
    }
    // Only the prior runtime's exact cancellation marker may be consumed by a
    // fresh explicit operation. Unrecognized user or deadline markers remain.
    let marker = root.join("cancel.requested");
    if marker.exists() {
        let v = files::json(&marker, 16 << 10)?;
        if v["schema"] != "metahz.rfic-circuit-t1-runtime-cancel/1" || v["campaign_id"] != c["id"] {
            return Err("Existing cancellation owner is not this T1 runtime".into());
        }
        fs::rename(
            &marker,
            root.join(format!(
                "cancel-consumed-{}.json",
                text(&request["run_id"])?
            )),
        )
        .map_err(|e| e.to_string())?;
    }
    let open_guard = if operation == "run" {
        Guard::open
    } else {
        Guard::for_reconciliation
    };
    let guard = open_guard(
        root.clone(),
        c.clone(),
        config.source_root.clone(),
        config.model_root.clone(),
        cancel,
    )?;
    let boundary = RuntimeBoundary::new(guard, config.native.clone())?;
    let store = Store::open(&root, false, false)?;
    if ledger::snapshot(&store)?["allocation"] != c["allocation"] {
        return Err("Paired allocation changed".into());
    }
    if operation == "run" {
        let (mut store, boundary, result) = domain::run(store, &c, boundary)?;
        let cleanup = boundary.close_receipt(&store)?;
        store.close()?;
        let (report, evidence) = pairs::arm_evidence(&root, false)?;
        let error = result.err();
        let outcome = text(&report["status"])?.to_owned();
        return Ok(Finished {
            report,
            evidence: Some(evidence),
            usage: None,
            outcome,
            error,
            cleanup,
        });
    }
    let mut store = store;
    let mut boundary = boundary;
    let reason = text(&request["reason"])?;
    let reconciled = recovery::reconcile(&root, &c, &mut store, &mut boundary, reason, None);
    let cleanup = boundary.close_receipt(&store)?;
    store.close()?;
    let status = pairs::arm_report(&root, false)?;
    let (outcome, error, detail, resolutions) = match reconciled {
        Ok(v) => (
            "completed",
            None,
            v["message"]
                .as_str()
                .unwrap_or(if v["retry_operation"].is_null() {
                    "Reconciled; no unfinished operation required a retry."
                } else {
                    "Reconciled; the unfinished operation will be retried by the next run."
                })
                .to_owned(),
            v["resolved_trials"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|t| json!({"trial_id":t["trial_id"],"resolution":t["status"]}))
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
        ),
        Err(e) => ("blocked", Some(e.clone()), e, vec![]),
    };
    Ok(Finished {
        report: json!({"schema":"metahz.rfic-circuit-t1-reconcile-report/1","pair_id":pair_id,"campaign_id":c["id"],"arm":arm,"reason":reason,"arm_status":status["status"],"detail":detail,"resolutions":resolutions}),
        evidence: None,
        usage: None,
        outcome: outcome.into(),
        error,
        cleanup,
    })
}
