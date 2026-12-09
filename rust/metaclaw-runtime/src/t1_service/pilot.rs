//! Independently budgeted original three-point pilot. A charged interruption
//! blocks this stage permanently; only an uncharged stop can resume.
use super::{
    Result,
    application::Config,
    guard,
    journal::{Journal, Outcome},
    ledger, native, pairs,
    store::Store,
};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{circuit, pilot, protocol::*, records};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
pub struct Run {
    pub result: Result<Value>,
    pub evidence: Option<Value>,
    pub usage: Value,
    pub cleanup: Value,
}
pub fn initialize(config: &Config, root: &Path, id: &str) -> Result<Value> {
    if !identifier(id) || !id.starts_with("t1smk_") {
        return Err("Exact pilot identity required".into());
    }
    let reference: Value =
        serde_yaml_ng::from_slice(pilot::REFERENCE_BYTES).map_err(|e| e.to_string())?;
    pilot::reference(&reference)?;
    if root.exists() {
        files::safe(root)?;
        if !root.join("ado.sqlite3").is_file() {
            return Err("Partial pilot initialization is retained and cannot be replaced".into());
        }
        let plan = files::yaml(&root.join("smoke-plan.yaml"), 1 << 20)?;
        pilot::validate_plan(&plan)?;
        if plan["smoke_id"] != id {
            return Err("Pilot directory belongs to another stage".into());
        }
        return Ok(plan);
    }
    files::safe(root.parent().ok_or("Pilot parent missing")?)?;
    fs::create_dir(root).map_err(|e| e.to_string())?;
    let bytes = pairs::capture(config, root)?;
    let reference_path = root.join("snapshot/source").join(pilot::REFERENCE_PATH);
    if reference_path.exists() {
        if files::bytes(&reference_path, 256 << 10)? != pilot::REFERENCE_BYTES {
            return Err("Live pilot reference differs from exact original package asset".into());
        }
    } else {
        if bytes
            .checked_add(pilot::REFERENCE_BYTES.len())
            .is_none_or(|b| b > 64 << 20)
        {
            return Err("Pilot snapshot with retained reference exceeds 64 MiB".into());
        }
        files::directory(reference_path.parent().unwrap())?;
        files::save(&reference_path, pilot::REFERENCE_BYTES, false)?;
    }
    let plan = json!({"schema":"metahz.rfic-circuit-t1-smoke/1","smoke_id":id,"allocation":stage_allocation("smoke",id,&files::now()?)?,"points":pilot::points()?,"ngspice_executable":config.native.ngspice_executable,"ngspice_version":config.native.expected_version,"reference":pilot::REFERENCE_PATH});
    pilot::validate_plan(&plan)?;
    files::new(
        &root.join("stage-source.json"),
        &json!({"source_files":config.source_files,"model_files":pairs::MODELS,"reference":pilot::REFERENCE_PATH}),
    )?;
    files::save_yaml(&root.join("smoke-plan.yaml"), &plan, false)?;
    let mut store = Store::open(root, true, false)?;
    let initialized = ledger::initialize(&mut store, &plan["allocation"]);
    let closed = store.close();
    initialized?;
    closed?;
    Ok(plan)
}
fn source(config: &Config, root: &Path, plan: &Value) -> Result<Value> {
    if plan["ngspice_executable"] != json!(config.native.ngspice_executable)
        || plan["ngspice_version"] != config.native.expected_version
    {
        return Err("Pilot native identity changed".into());
    }
    let expected = json!({"source_files":config.source_files,"model_files":pairs::MODELS,"reference":pilot::REFERENCE_PATH});
    if files::json(&root.join("stage-source.json"), 64 << 10)? != expected {
        return Err("Pilot source roster changed".into());
    }
    for (live, group, names) in [
        (
            &config.source_root,
            "source",
            config
                .source_files
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        ),
        (&config.model_root, "models", pairs::MODELS.to_vec()),
    ] {
        for name in names {
            if files::bytes(&live.join(name), 64 << 20)?
                != files::bytes(&root.join("snapshot").join(group).join(name), 64 << 20)?
            {
                return Err("Pilot source/model snapshot drift; create a new paired study".into());
            }
        }
    }
    let raw = files::bytes(
        &root.join("snapshot/source").join(pilot::REFERENCE_PATH),
        256 << 10,
    )?;
    if raw != pilot::REFERENCE_BYTES {
        return Err("Frozen pilot reference changed".into());
    }
    let v = serde_yaml_ng::from_slice(&raw).map_err(|e| e.to_string())?;
    pilot::reference(&v)?;
    Ok(v)
}
fn log(root: &Path, t: &Value) -> Result<String> {
    let dir = root.join(text(&t["run_directory"])?);
    let mut out = String::new();
    for name in ["native.log", "native.stdout", "native.stderr"] {
        let p = dir.join(name);
        if p.exists() {
            out.push_str(&String::from_utf8_lossy(&files::bytes(&p, 8 << 20)?));
            out.push('\n')
        }
    }
    Ok(out)
}
fn finish(
    store: &mut Store,
    plan: &Value,
    t: &Value,
    status: &str,
    outcome: Option<&Value>,
    error: Option<&Value>,
    recovered: bool,
) -> Result<Value> {
    Journal::new(store, text(&plan["smoke_id"])?, "smoke")?.finish(
        t,
        "t1_trial",
        Outcome {
            status,
            measurements: outcome,
            error,
            recovered,
            at: &files::now()?,
        },
    )
}
fn resolve(store: &mut Store, root: &Path, plan: &Value, t: &Value) -> Result<Value> {
    let decision =
        Journal::new(store, text(&plan["smoke_id"])?, "smoke")?.resolution(t, "t1_trial")?;
    let error = json!({"type":"RecoveredExecution","message":decision["receipt"]["error"].as_str().unwrap_or("Retained execution receipt")});
    match text(&decision["kind"])? {
        "not_launched" => finish(
            store,
            plan,
            t,
            "not_launched",
            None,
            Some(
                &json!({"type":"NotLaunched","message":"No ledger receipt; no native process was started"}),
            ),
            true,
        ),
        "replay" => {
            let o = native::readback(
                &root.join(text(&t["run_directory"])?),
                &root.join("snapshot/models"),
                t,
            )?;
            finish(store, plan, t, text(&o["status"])?, Some(&o), None, true)
        }
        "inspect_failure" => {
            let marker = root
                .join(text(&t["run_directory"])?)
                .join("cancel.observed");
            if marker.exists() {
                files::bytes(&marker, 16 << 10)?;
                finish(store, plan, t, "interrupted", None, Some(&error), true)
            } else if circuit::log_outcome(&log(root, t)?) == "native_nonconvergence" {
                finish(
                    store,
                    plan,
                    t,
                    "native_nonconvergence",
                    None,
                    Some(&error),
                    true,
                )
            } else {
                Err(
                    "Pilot failed receipt has no admitted cancellation or convergence evidence"
                        .into(),
                )
            }
        }
        _ => Err("Pilot native_running_unclosed: no retry or new dispatch".into()),
    }
}
pub fn run(
    config: &Config,
    root: &Path,
    plan: &Value,
    cancel: &AtomicBool,
    seconds: u64,
) -> Result<Run> {
    pilot::validate_plan(plan)?;
    if seconds == 0 || seconds > 1200 {
        return Err("Pilot stage requires its bounded 1..1200 second request ceiling".into());
    }
    let reference = source(config, root, plan)?;
    let mut store = Store::open(root, false, false)?;
    if ledger::snapshot(&store)?["allocation"] != plan["allocation"] {
        return Err("Pilot allocation differs from its plan".into());
    }
    let mut clean = true;
    let started = Instant::now();
    let deadline = Duration::from_secs(seconds);
    let result = (|| -> Result<Value> {
        let mut stopped = None;
        loop {
            source(config, root, plan)?;
            let trials = Journal::new(&mut store, text(&plan["smoke_id"])?, "smoke")?.trials()?;
            let usage = ledger::snapshot(&store)?;
            if !usage["unresolved_execution_ids"]
                .as_array()
                .ok_or("Pilot execution inventory missing")?
                .is_empty()
            {
                clean = false;
                return Err("Pilot has unresolved native completion; no stage retry".into());
            }
            if stopped.is_none() && !trials.iter().any(|t| t["status"] == "interrupted") {
                stopped = if cancel.load(Ordering::SeqCst) {
                    Some("Stage stopped before a native launch: caller_cancel".to_string())
                } else if root.join("cancel.requested").exists() {
                    files::safe(&root.join("cancel.requested"))?;
                    Some("Stage stopped before a native launch: user_cancel".into())
                } else if deadline.saturating_sub(started.elapsed()) < Duration::from_secs(120) {
                    Some("Stage stopped before a native launch: deadline".into())
                } else {
                    None
                };
            }
            let decision = pilot::next(plan, &trials, &usage, stopped.as_deref(), &files::now()?)?;
            match text(&decision["kind"])? {
                "resolve" => {
                    let t = trials
                        .iter()
                        .find(|t| t["id"] == decision["trial_id"])
                        .ok_or("Pilot reservation missing")?;
                    resolve(&mut store, root, plan, t)?;
                }
                "report" => {
                    // Replay every retained measured point before presenting it.
                    for t in &trials {
                        if records::MEASURED.contains(&text(&t["status"])?) {
                            let o = native::readback(
                                &root.join(text(&t["run_directory"])?),
                                &root.join("snapshot/models"),
                                t,
                            )?;
                            for k in [
                                "status",
                                "dc",
                                "metrics",
                                "S",
                                "rank",
                                "eligible",
                                "feasible",
                                "frequencies_Hz",
                            ] {
                                if o[k] != t[k] {
                                    return Err(format!(
                                        "Pilot retained {k} differs from committed native readback"
                                    ));
                                }
                            }
                        }
                    }
                    let document = pilot::report(
                        plan,
                        &trials,
                        &usage,
                        &reference,
                        stopped.as_deref(),
                        &files::now()?,
                    )?;
                    if document["status"] == "final" {
                        let p = root.join("smoke-report.yaml");
                        if p.exists() {
                            let old = files::yaml(&p, 4 << 20)?;
                            let mut comparable = document.clone();
                            comparable["recorded_at"] = old["recorded_at"].clone();
                            if comparable != old {
                                return Err(
                                    "Retained final pilot report differs from exact journal replay"
                                        .into(),
                                );
                            }
                            return Ok(old);
                        }
                        files::save_yaml(&p, &document, false)?;
                    }
                    return Ok(document);
                }
                "launch" => {
                    if !launch_storage_admissible(guard::tree_bytes(root)?) {
                        return Err("Pilot storage cannot admit a complete native attempt".into());
                    }
                    let t = Journal::new(&mut store, text(&plan["smoke_id"])?, "smoke")?
                        .reserve(&decision["trial"], text(&decision["trial"]["reserved_at"])?)?;
                    #[cfg(windows)]
                    let execution =
                        native::execute_pilot(&mut store, root, plan, &t, &config.native, cancel);
                    #[cfg(not(windows))]
                    let execution: Result<native::Execution> =
                        Err("Pilot native ownership requires Windows".into());
                    match execution {
                        Ok(e) => {
                            clean &= e.cleanup_verified;
                            if !e.cleanup_verified {
                                return Err("Pilot native cleanup is unverified".into());
                            }
                            if let Some(o) = e.outcome {
                                finish(
                                    &mut store,
                                    plan,
                                    &t,
                                    text(&o["status"])?,
                                    Some(&o),
                                    None,
                                    false,
                                )?;
                            } else {
                                let message = e
                                    .error
                                    .unwrap_or_else(|| "Pilot native operation failed".into());
                                let status = if e.cancelled {
                                    "interrupted"
                                } else if message.starts_with("T1 worker failed")
                                    && circuit::log_outcome(&log(root, &t)?)
                                        == "native_nonconvergence"
                                {
                                    "native_nonconvergence"
                                } else {
                                    "fatal"
                                };
                                if e.cancelled {
                                    let p = root
                                        .join(text(&t["run_directory"])?)
                                        .join("cancel.observed");
                                    if !p.exists() {
                                        files::save(&p,b"Pilot cancellation observed by its owning controller before explicit reaping\n",false)?;
                                    }
                                }
                                finish(
                                    &mut store,
                                    plan,
                                    &t,
                                    status,
                                    None,
                                    Some(&json!({"type":"NativeBoundaryError","message":message})),
                                    false,
                                )?;
                            }
                        }
                        Err(e) => {
                            let d = Journal::new(&mut store, text(&plan["smoke_id"])?, "smoke")?
                                .resolution(&t, "t1_trial")?;
                            if d["kind"] == "blocked" {
                                clean = false;
                                return Err(e);
                            }
                            if d["kind"] == "not_launched" {
                                finish(
                                    &mut store,
                                    plan,
                                    &t,
                                    "not_launched",
                                    None,
                                    Some(&json!({"type":"NativeBoundaryError","message":e})),
                                    false,
                                )?;
                                stopped=Some("Stage stopped before a native launch: boundary refused without charge".into());
                            } else {
                                return Err(e);
                            }
                        }
                    }
                }
                _ => return Err("Invalid pilot controller decision".into()),
            }
        }
    })();
    let usage = ledger::snapshot(&store)?;
    let trials = Journal::new(&mut store, text(&plan["smoke_id"])?, "smoke")?.trials()?;
    let evidence = result
        .as_ref()
        .ok()
        .map(|document| json!({"plan":plan,"trials":trials,"usage":usage,"document":document}));
    clean &= usage["unresolved_execution_ids"]
        .as_array()
        .is_some_and(|a| a.is_empty());
    store.close()?;
    let cleanup = json!({"cleanup_verified":clean,"store_closed":true,"unresolved_execution_ids":usage["unresolved_execution_ids"],"native_attempt_limit":3,"model_requests":0});
    Ok(Run {
        result,
        evidence,
        usage,
        cleanup,
    })
}

/// Verify a historical pilot projection without changing or resuming its ledger.
pub fn verify_evidence(root: &Path, evidence: &Value, pair_id: &str, report: &Value) -> Result<()> {
    let plan = files::yaml(&root.join("smoke-plan.yaml"), 1 << 20)?;
    if plan != evidence["plan"] {
        return Err("Pilot report plan differs from its immutable owner".into());
    }
    let raw = files::bytes(
        &root.join("snapshot/source").join(pilot::REFERENCE_PATH),
        256 << 10,
    )?;
    if raw != pilot::REFERENCE_BYTES {
        return Err("Pilot reference differs from its retained original".into());
    }
    let reference: Value = serde_yaml_ng::from_slice(&raw).map_err(|e| e.to_string())?;
    let mut store = Store::open(root, false, true)?;
    let result = (|| -> Result<()> {
        let trials = evidence["trials"]
            .as_array()
            .ok_or("Pilot report trial source missing")?;
        for t in trials {
            if store
                .get(text(&t["id"])?, Some(positive(&t["revision"], u64::MAX)?))?
                .as_ref()
                != Some(t)
            {
                return Err("Pilot report trial differs from its retained journal revision".into());
            }
            if records::MEASURED.contains(&text(&t["status"])?) {
                let o = native::readback(
                    &root.join(text(&t["run_directory"])?),
                    &root.join("snapshot/models"),
                    t,
                )?;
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
                            "Pilot retained {key} differs from its native output"
                        ));
                    }
                }
            }
        }
        let usage = ledger::snapshot(&store)?;
        let old = evidence["usage"]["executions"]
            .as_array()
            .ok_or("Pilot execution prefix missing")?;
        if usage["allocation"] != evidence["usage"]["allocation"]
            || usage["executions"]
                .as_array()
                .ok_or("Pilot execution inventory missing")?
                .get(..old.len())
                != Some(old.as_slice())
        {
            return Err("Pilot execution prefix differs from its retained ledger".into());
        }
        let d = &evidence["document"];
        let rebuilt = pilot::report(
            &plan,
            trials,
            &evidence["usage"],
            &reference,
            d["stopped"].as_str(),
            text(&d["recorded_at"])?,
        )?;
        if rebuilt != *d || pilot::public_report(d, trials, &evidence["usage"], pair_id)? != *report
        {
            return Err("Pilot report differs from exact recorded projection".into());
        }
        Ok(())
    })();
    let closed = store.close();
    result?;
    closed
}
