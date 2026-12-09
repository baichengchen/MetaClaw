//! One immutable final-verification owner per pair. Only a previously admitted
//! comparison may charge this independent stage; its outputs never feed search.
use super::{
    Result,
    application::Config,
    guard, ledger, pairs,
    qualification::{self, Definition, Invocation},
    store::Store,
    study_artifacts,
};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::{
    study60,
    t1::{campaign, protocol::*, verification},
};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

const BINDING: &str = "final-verification.yaml";
pub struct Run {
    pub result: Result<Value>,
    pub usage: Value,
    pub cleanup: Value,
}
fn source(config: &Config, root: &Path, c: &Value) -> Result<()> {
    if c["source_identity"]["ngspice_executable"] != json!(config.native.ngspice_executable)
        || c["source_identity"]["ngspice_version"] != config.native.expected_version
    {
        return Err("Final verification native identity differs from frozen arm".into());
    }
    for (group, live, captured) in [
        ("sources", &config.source_root, "source"),
        ("models", &config.model_root, "models"),
    ] {
        for item in c["snapshot"][group]
            .as_array()
            .ok_or("Source roster missing")?
        {
            let name = text(item)?;
            super::store::artifact_name(name)?;
            if files::bytes(&live.join(name), 64 << 20)?
                != files::bytes(&root.join("snapshot").join(captured).join(name), 64 << 20)?
            {
                return Err(format!("source_or_model_drift:{group}:{name}"));
            }
        }
    }
    Ok(())
}
fn bound_pair(
    config: &Config,
    record: &Value,
    pre: &Value,
    members: &[Value],
) -> Result<(PathBuf, Value, Value)> {
    let pair_id = text(&record["pair_id"])?;
    let pair = pairs::directory(&config.root, pair_id)?;
    if pre["schema"] != "metahz.rfic-circuit-t1-comparison/1" || pre["pair_id"] != pair_id {
        return Err("Original owning pair comparison required".into());
    }
    let gate_names = [
        "arms_completed",
        "protocol_identical",
        "snapshots_identical",
        "no_cross_arm_leakage",
        "determinism_baseline",
        "determinism_perturbation",
        "frozen_before_control_start",
        "control_before_ado",
        "replay_verification_ado",
        "replay_verification_control",
        "final_verification",
    ];
    closed(&pre["primary_endpoint"]["gates"], &gate_names)?;
    if gate_names[..10]
        .iter()
        .any(|k| pre["primary_endpoint"]["gates"][*k] != true)
    {
        return Err("Original prerequisites failed; no final verification may be charged".into());
    }
    verification::groups(members)?;
    let mut campaigns = json!({});
    for arm in ["ado", "control"] {
        let root = pair.join(arm);
        let c = files::yaml(&root.join("campaign.yaml"), 1 << 20)?;
        campaign::validate(&c)?;
        if c["id"] != record["arms"][arm]
            || c["pair_id"] != pair_id
            || c["arm"] != arm
            || pre["arms"][arm]["campaign_id"] != c["id"]
            || pre["arms"][arm]["root"] != json!(root)
        {
            return Err("Verification comparison differs from its immutable paired roots".into());
        }
        source(config, &root, &c)?;
        let selected = members
            .iter()
            .find(|m| m["arm"] == arm)
            .map(|m| &m["trial"]);
        if selected.map(|t| t["id"].clone()).unwrap_or(Value::Null)
            != pre["diagnostics"][arm]["best_trial_id"]
        {
            return Err("Verification member differs from the arm's selected incumbent".into());
        }
        if let Some(t) = selected {
            let mut store = Store::open(&root, false, true)?;
            let same = store
                .get(text(&t["id"])?, Some(positive(&t["revision"], u64::MAX)?))?
                .as_ref()
                == Some(t);
            store.close()?;
            if !same || t["campaign_id"] != c["id"] {
                return Err("Final point differs from exact owning journal revision".into());
            }
        }
        campaigns[arm] = c;
    }
    let paths = [
        pair.join("ado").join(BINDING),
        pair.join("control").join(BINDING),
    ];
    let mut existing = vec![];
    for p in &paths {
        if p.exists() {
            existing.push(files::yaml(p, 64 << 10)?);
        }
    }
    let binding = if let Some(first) = existing.first() {
        first.clone()
    } else {
        json!({"schema":"metahz.rfic-circuit-t1-verification-binding/1","pair_id":pair_id,"verification_root":pair.join("compare/verification"),"verify_campaign_id":format!("t1ver_{pair_id}"),"created_at":files::now()?,"ado_campaign_id":campaigns["ado"]["id"],"control_campaign_id":campaigns["control"]["id"]})
    };
    closed(
        &binding,
        &[
            "schema",
            "pair_id",
            "verification_root",
            "verify_campaign_id",
            "created_at",
            "ado_campaign_id",
            "control_campaign_id",
        ],
    )?;
    campaign::timestamp(text(&binding["created_at"])?)?;
    if existing.iter().any(|v| *v != binding)
        || binding["schema"] != "metahz.rfic-circuit-t1-verification-binding/1"
        || binding["pair_id"] != pair_id
        || binding["verification_root"] != json!(pair.join("compare/verification"))
        || binding["verify_campaign_id"] != format!("t1ver_{pair_id}")
        || binding["ado_campaign_id"] != campaigns["ado"]["id"]
        || binding["control_campaign_id"] != campaigns["control"]["id"]
    {
        return Err("Conflicting immutable final-verification binding".into());
    }
    // A crash between these two new-only writes may complete the same binding,
    // but can never create a second allocation at another path.
    for p in paths {
        if !p.exists() {
            files::save_yaml(&p, &binding, false)?;
        }
    }
    Ok((pair, binding, campaigns))
}
fn retain(path: &Path, value: &Value) -> Result<()> {
    if path.exists() {
        if files::yaml(path, 4 << 20)? != *value {
            return Err("Retained verification projection differs from exact replay".into());
        }
        Ok(())
    } else {
        files::save_yaml(path, value, false)
    }
}
struct Stage<'a> {
    config: &'a Config,
    pair: PathBuf,
    root: PathBuf,
    models: PathBuf,
    campaigns: Value,
    cancel: &'a AtomicBool,
    clock: Instant,
    seconds: u64,
    interrupted: Option<String>,
    cleanup: bool,
}
impl Stage<'_> {
    fn before(&mut self, seconds: u64) -> Result<()> {
        if self.cancel.load(Ordering::SeqCst) {
            self.interrupted = Some("caller_cancel".into());
            return Err("caller_cancel".into());
        }
        if self.clock.elapsed() + Duration::from_secs(seconds) > Duration::from_secs(self.seconds) {
            self.interrupted = Some("stage_deadline".into());
            return Err("stage_deadline".into());
        }
        for arm in ["ado", "control"] {
            source(self.config, &self.pair.join(arm), &self.campaigns[arm])?;
        }
        if !launch_storage_admissible(guard::tree_bytes(&self.root)?) {
            return Err("Final verification storage cannot admit a complete attempt".into());
        }
        if self.cancel.load(Ordering::SeqCst)
            || self.clock.elapsed() + Duration::from_secs(seconds)
                > Duration::from_secs(self.seconds)
        {
            self.interrupted = Some("caller_cancel_or_stage_deadline".into());
            return Err("Stage was cancelled or exhausted during input validation".into());
        }
        Ok(())
    }
    fn invoke(&mut self, store: &mut Store, input: Invocation) -> Result<(Value, Value)> {
        let dir = self.root.join(&input.run_directory);
        let usage = ledger::snapshot(store)?;
        let rows = usage["executions"]
            .as_array()
            .ok_or("Stage executions missing")?;
        let matching = rows
            .iter()
            .filter(|r| r["case"] == input.case && r["run_directory"] == json!(dir))
            .collect::<Vec<_>>();
        if matching.len() > 1 {
            return Err("Duplicate verification invocation ownership".into());
        }
        if let Some(r) = matching.first() {
            if r["status"] != "process_completed" {
                return Err("Charged verification attempt cannot be retried".into());
            }
            let saved = files::json(&dir.join("invocation.json"), 128 << 10)?;
            if saved != serde_json::to_value(&input).map_err(|e| e.to_string())? {
                return Err("Retained verification invocation differs".into());
            }
            let result = qualification::reopen(&self.root, &input.run_directory)?;
            if files::yaml(&dir.join("native-receipt.yaml"), 1 << 20)? != **r {
                return Err("Native receipt differs from its durable stage ledger".into());
            }
            return Ok((result, (*r).clone()));
        }
        if dir.exists() {
            return Err("Uncharged partial invocation retained; do not silently replace it".into());
        }
        self.before(if matches!(input.definition, Definition::Fresh { .. }) {
            120
        } else {
            180
        })?;
        let e = qualification::execute(
            store,
            &self.root,
            &self.models,
            &input,
            &self.config.native,
            self.cancel,
        )?;
        self.cleanup &= e.cleanup_verified;
        if e.cancelled {
            self.interrupted = Some("caller_cancel".into());
            files::new(
                &dir.join("cancel.observed"),
                &json!({"execution_id":e.receipt["id"],"reason":"caller_cancel","charged":true}),
            )?;
        }
        match e.outcome {
            Some(v) => Ok((v, e.receipt)),
            None => Err(e
                .error
                .unwrap_or_else(|| "Verification invocation failed".into())),
        }
    }
    fn study(
        &mut self,
        store: &mut Store,
        label: &str,
        proposal: &Value,
        id: &str,
    ) -> Result<Value> {
        let relative = format!("comp/{label}/a1");
        let root = self.root.join(&relative);
        let report_path = root.join("study-report.yaml");
        if root.exists() && (!root.join("study-plan.yaml").is_file() || !report_path.is_file()) {
            return Err(
                "Partial composition initialization or missing report retained; no retry".into(),
            );
        }
        if !root.exists() {
            self.before(720)?;
            files::directory(&root)?;
            files::save_yaml(
                &root.join("study-plan.yaml"),
                &study60::plan(proposal, id, &files::now()?)?,
                false,
            )?;
        }
        let plan = files::yaml(&root.join("study-plan.yaml"), 1 << 20)?;
        if plan != study60::plan(proposal, id, text(&plan["created_at"])?)? {
            return Err("Retained composition belongs to another proposal".into());
        }
        if report_path.exists() {
            let prior = files::yaml(&report_path, 4 << 20)?;
            if prior["status"] != "completed" {
                return Err("Prior failed composition retained; no retry".into());
            }
            let usage = ledger::snapshot(store)?;
            for part in ["baseline", "s1"] {
                for child in ["direct", "active"] {
                    // Keep the exact admitted relative-path serialization used
                    // by Invocation; Windows joins may mix slash separators.
                    let path = self.root.join(format!("{relative}/{part}/{child}"));
                    if usage["executions"]
                        .as_array()
                        .ok_or("Stage execution inventory missing")?
                        .iter()
                        .filter(|e| {
                            e["run_directory"] == json!(path) && e["status"] == "process_completed"
                        })
                        .count()
                        != 1
                    {
                        return Err("Completed composition lacks all four exact owned executions; no recovery dispatch".into());
                    }
                }
            }
        }
        let mut cases = vec![];
        let attempt = (|| -> Result<Value> {
            for part in ["baseline", "s1"] {
                let case = root.join(part);
                files::directory(&case)?;
                let fixture = if part == "baseline" {
                    study60::baseline()?
                } else {
                    study60::proposal(proposal)?
                };
                retain(&case.join("fixture.yaml"), &fixture)?;
                let direct_rel = format!("{relative}/{part}/direct");
                let (direct, _) = self.invoke(
                    store,
                    Invocation {
                        run_directory: direct_rel.clone(),
                        case: "direct_native_vbic_RLC_fixture".into(),
                        definition: Definition::Reference {
                            proposal: if part == "baseline" {
                                None
                            } else {
                                Some(proposal.clone())
                            },
                        },
                    },
                )?;
                retain(&case.join("direct-response.yaml"), &direct)?;
                let (active, _) = self.invoke(
                    store,
                    Invocation {
                        run_directory: format!("{relative}/{part}/active"),
                        case: "four_terminal_vbic_linearization".into(),
                        definition: Definition::Terminal {
                            direct_directory: direct_rel,
                        },
                    },
                )?;
                retain(&case.join("active-response.yaml"), &active)?;
                let final_case = study60::finish_case(
                    &fixture,
                    &direct,
                    &active,
                    part,
                    if part == "baseline" { 50e9 } else { 60e9 },
                )?;
                retain(
                    &case.join("composition-response.yaml"),
                    &final_case["composition"],
                )?;
                retain(&case.join("dc-agreement.yaml"), &final_case["dc_agreement"])?;
                let arrays = study_artifacts::arrays(&final_case["arrays"])?;
                let path = case.join("network-arrays.npz");
                if path.exists() {
                    if files::bytes(&path, 1 << 20)? != arrays {
                        return Err(
                            "Retained complete network archive differs from exact arrays".into(),
                        );
                    }
                } else {
                    files::save(&path, &arrays, false)?;
                }
                retain(&case.join("case-report.yaml"), &final_case["report"])?;
                if final_case["report"]["composition"]["passed"] != true {
                    return Err(
                        "Independent native/composed full S exceeds unchanged 1e-6 gate".into(),
                    );
                }
                cases.push(final_case["report"].clone());
            }
            study60::finish_study(&plan, &cases)
        })();
        match attempt {
            Ok(report) => {
                retain(&report_path, &report)?;
                Ok(report)
            }
            Err(error) => {
                if !report_path.exists() {
                    let mut failed = plan;
                    failed["cases"] = json!(cases);
                    failed["status"] = json!("failed");
                    failed["error"] = json!({"type":if self.interrupted.is_some(){"InterruptedError"}else{"RuntimeError"},"message":error});
                    files::save_yaml(&report_path, &failed, false)?;
                }
                Err(error)
            }
        }
    }
}

/// Read-only native replay of a saved stage. Missing artifacts cannot cause a
/// new reservation, directory creation, model request or process launch.
pub(super) fn verify_saved(
    pair: &Path,
    members: &[Value],
    usage: &Value,
    summary: &Value,
) -> Result<()> {
    let root = pair.join("compare/verification");
    let input = files::yaml(&root.join("stage-input.yaml"), 4 << 20)?;
    if input["schema"] != "metaclaw.rfic-t1-final-verification-input/1"
        || input["members"] != json!(members)
        || input["binding"] != summary["binding"]
        || summary["ledger"] != json!(root.join("ledger"))
    {
        return Err("Verification summary differs from immutable stage input".into());
    }
    for arm in ["ado", "control"] {
        if files::yaml(&pair.join(arm).join(BINDING), 64 << 10)? != input["binding"]
            || files::yaml(&pair.join(arm).join("campaign.yaml"), 1 << 20)?
                != input["campaigns"][arm]
        {
            return Err("Verification stage no longer matches its paired input".into());
        }
    }
    let mut store = Store::open(&root.join("ledger"), false, true)?;
    let current = ledger::snapshot(&store);
    let closed = store.close();
    let current = current?;
    closed?;
    let old = usage["executions"]
        .as_array()
        .ok_or("Saved stage executions missing")?;
    if current["allocation"] != usage["allocation"]
        || current["executions"]
            .as_array()
            .and_then(|a| a.get(..old.len()))
            != Some(old.as_slice())
        || !usage["unresolved_execution_ids"]
            .as_array()
            .is_some_and(|a| a.is_empty())
    {
        return Err("Saved verification ledger prefix differs or remains unresolved".into());
    }
    let mut outputs = std::collections::BTreeMap::new();
    for row in old {
        let dir = Path::new(text(&row["run_directory"])?);
        let relative = dir
            .strip_prefix(&root)
            .map_err(|_| "Verification receipt escaped stage")?;
        let relative = relative.to_str().ok_or("Verification path is not UTF8")?;
        if files::yaml(&dir.join("native-receipt.yaml"), 1 << 20)? != *row {
            return Err("Saved stage receipt differs from ledger".into());
        }
        if row["status"] == "process_completed" {
            let outcome = qualification::reopen(&root, &relative.replace('\\', "/"))?;
            if outputs
                .insert(relative.replace('\\', "/"), (outcome, row.clone()))
                .is_some()
            {
                return Err("Duplicate final verification ownership".into());
            }
        }
    }
    let checks = summary["checks"].as_array().ok_or("Stage checks missing")?;
    let groups = verification::groups(members)?;
    if summary["status"] == "completed"
        && (checks.len() != 2 * groups.len()
            || groups.is_empty()
            || checks.iter().any(|c| c["passed"] != true))
    {
        return Err("Completed stage lacks the full grouped verification roster".into());
    }
    let mut seen_checks = std::collections::BTreeSet::new();
    for c in checks {
        let key = (text(&c["point_key"])?, text(&c["kind"])?);
        if !["fresh_best_point", "independent_direct_vs_composed"].contains(&key.1)
            || !seen_checks.insert(key)
        {
            return Err("Duplicate or foreign verification check".into());
        }
    }
    if !summary["counts"].is_null() && summary["counts"] != usage["counts"] {
        return Err("Verification charge counts differ".into());
    }
    let get = |relative: &str| {
        outputs
            .get(relative)
            .ok_or_else(|| format!("No complete owned verification at {relative}"))
    };
    for check in checks.iter().filter(|c| c["passed"] == true) {
        let group = groups
            .iter()
            .find(|g| g["point_key"] == check["point_key"])
            .ok_or("Check has no original point group")?;
        let group_members = group["members"].as_array().unwrap();
        let trial = &group_members[0]["trial"];
        let label = verification::point_label(&trial["indices"])?;
        let rebuilt = if check["kind"] == "fresh_best_point" {
            let (v, r) = get(&format!("fresh/{label}/a1"))?;
            verification::fresh(
                group_members,
                v,
                r,
                pair.join("ado/snapshot")
                    .to_str()
                    .ok_or("Snapshot path not UTF8")?,
            )?
        } else if check["kind"] == "independent_direct_vs_composed" {
            let relative = format!("comp/{label}/a1");
            let study_root = root.join(&relative);
            let plan = files::yaml(&study_root.join("study-plan.yaml"), 1 << 20)?;
            if plan
                != study60::plan(
                    &trial["point"],
                    text(&input["binding"]["verify_campaign_id"])?,
                    text(&plan["created_at"])?,
                )?
            {
                return Err("Saved study plan differs".into());
            }
            let mut cases = vec![];
            for part in ["baseline", "s1"] {
                let fixture = if part == "baseline" {
                    study60::baseline()?
                } else {
                    study60::proposal(&trial["point"])?
                };
                let v = study60::finish_case(
                    &fixture,
                    &get(&format!("{relative}/{part}/direct"))?.0,
                    &get(&format!("{relative}/{part}/active"))?.0,
                    part,
                    if part == "baseline" { 50e9 } else { 60e9 },
                )?;
                let dir = study_root.join(part);
                for (name, expected) in [
                    ("fixture.yaml", &fixture),
                    ("case-report.yaml", &v["report"]),
                    ("composition-response.yaml", &v["composition"]),
                    ("dc-agreement.yaml", &v["dc_agreement"]),
                ] {
                    if files::yaml(&dir.join(name), 4 << 20)? != *expected {
                        return Err("Saved independent study projection differs".into());
                    }
                }
                if files::bytes(&dir.join("network-arrays.npz"), 1 << 20)?
                    != study_artifacts::arrays(&v["arrays"])?
                {
                    return Err("Saved study archive differs from native replay".into());
                }
                cases.push(v["report"].clone());
            }
            let r = study60::finish_study(&plan, &cases)?;
            if files::yaml(&study_root.join("study-report.yaml"), 4 << 20)? != r {
                return Err("Saved study report differs from native replay".into());
            }
            json!({"kind":"independent_direct_vs_composed","arms":group_members.iter().map(|m|m["arm"].clone()).collect::<Vec<_>>(),"point":trial["point"],"point_key":group["point_key"],"study_root":study_root,"status":r["status"],"proposal_bound":r["proposal"]==trial["point"],"complete_S_relative_error":r["cases"][1]["composition"]["complete_S_relative_error"],"tolerance_relative":1e-6,"receipt_ids":r["cases"].as_array().unwrap().iter().map(|c|c["native_solvers"].clone()).collect::<Vec<_>>(),"passed":r["status"]=="completed"&&r["proposal"]==trial["point"]&&r["cases"][1]["composition"]["passed"]==true})
        } else {
            return Err("Unknown passed final verification kind".into());
        };
        if rebuilt != *check {
            return Err("Saved verification claim differs from exact native replay".into());
        }
    }
    Ok(())
}
fn interrupted(root: &Path, usage: &Value) -> Result<Vec<Value>> {
    let mut out = vec![];
    for e in usage["executions"]
        .as_array()
        .ok_or("Stage executions missing")?
    {
        let dir = Path::new(text(&e["run_directory"])?);
        if !dir.starts_with(root) {
            return Err("Verification receipt escaped its owning stage".into());
        }
        if dir.join("cancel.observed").exists() {
            let marker = files::json(&dir.join("cancel.observed"), 16 << 10)?;
            if marker["execution_id"] != e["id"] || e["status"] != "failed_or_interrupted" {
                return Err("Interruption marker differs from its charged attempt".into());
            }
            out.push(json!({"kind":if e["family"]=="t1_verify"{"fresh_best_point"}else{"independent_direct_vs_composed"},"attempt":dir,"execution_id":e["id"],"error":e["error"]}));
        }
    }
    Ok(out)
}
pub(super) fn run(
    config: &Config,
    record: &Value,
    pre: &Value,
    members: &[Value],
    cancel: &AtomicBool,
    seconds: u64,
) -> Result<Run> {
    if !(1..=1800).contains(&seconds) {
        return Err("Bounded final verification stage duration required".into());
    }
    let (pair, binding, campaigns) = bound_pair(config, record, pre, members)?;
    let root = pair.join("compare/verification");
    let ledger_root = root.join("ledger");
    let allocation = stage_allocation(
        "verify",
        text(&binding["verify_campaign_id"])?,
        text(&binding["created_at"])?,
    )?;
    let input = json!({"schema":"metaclaw.rfic-t1-final-verification-input/1","binding":binding,"campaigns":campaigns,"members":members,"native":config.native});
    if root.exists() {
        if !root.join("stage-input.yaml").is_file() || !ledger_root.join("ado.sqlite3").is_file() {
            return Err("Partial verification initialization retained; no allocation reset".into());
        }
        if files::yaml(&root.join("stage-input.yaml"), 4 << 20)? != input {
            return Err("Final verification input differs from its immutable owner".into());
        }
    } else {
        files::directory(&ledger_root)?;
        files::save_yaml(&root.join("stage-input.yaml"), &input, false)?;
        let mut store = Store::open(&ledger_root, true, false)?;
        let init = ledger::initialize(&mut store, &allocation);
        let close = store.close();
        init?;
        close?;
    }
    let mut store = Store::open(&ledger_root, false, false)?;
    let initial_count = ledger::snapshot(&store)?["executions"]
        .as_array()
        .ok_or("Stage executions missing")?
        .len();
    let mut stage = Stage {
        config,
        pair: pair.clone(),
        root: root.clone(),
        models: pair.join("ado/snapshot/models"),
        campaigns,
        cancel,
        clock: Instant::now(),
        seconds,
        interrupted: None,
        cleanup: true,
    };
    let result = (|| -> Result<Value> {
        let before = ledger::snapshot(&store)?;
        if before["allocation"] != allocation {
            return Err("Verification allocation differs from its pair binding".into());
        }
        let mut base = json!({"ledger":ledger_root,"binding":binding});
        if !before["unresolved_execution_ids"]
            .as_array()
            .ok_or("Missing unresolved execution inventory")?
            .is_empty()
        {
            stage.cleanup = false;
            base["status"] = json!("blocked");
            base["checks"] = json!([]);
            base["blocker"] = json!("a verification receipt remains unclosed");
            return Ok(base);
        }
        let blocked = interrupted(&root, &before)?;
        if !blocked.is_empty() {
            base["status"] = json!("blocked_interrupted");
            base["checks"] = json!([]);
            base["interrupted_attempts"] = json!(blocked);
            base["blocker"] =
                json!("a charged verification attempt was interrupted; the stage never relaunches");
            base["allocation"] = allocation.clone();
            base["counts"] = before["counts"].clone();
            base["feeds_back_into_search"] = json!(false);
            return Ok(base);
        }
        let mut checks = vec![];
        for group in verification::groups(members)? {
            let group_members = group["members"].as_array().unwrap();
            let trial = &group_members[0]["trial"];
            let label = verification::point_label(&trial["indices"])?;
            let fresh = stage
                .invoke(
                    &mut store,
                    Invocation {
                        run_directory: format!("fresh/{label}/a1"),
                        case: format!("{}_fresh_{label}_a1", text(&binding["verify_campaign_id"])?),
                        definition: Definition::Fresh {
                            indices: trial["indices"].clone(),
                        },
                    },
                )
                .and_then(|(v, r)| {
                    verification::fresh(
                        group_members,
                        &v,
                        &r,
                        stage
                            .models
                            .parent()
                            .unwrap()
                            .to_str()
                            .ok_or("Snapshot path is not UTF8")?,
                    )
                });
            if stage.interrupted.is_some() {
                break;
            }
            checks.push(fresh.unwrap_or_else(|error|json!({"kind":"fresh_best_point","arms":group_members.iter().map(|m|m["arm"].clone()).collect::<Vec<_>>(),"point_key":group["point_key"],"passed":false,"status_detail":"blocked","error":{"type":"RuntimeError","message":error}})));
            let study = stage.study(
                &mut store,
                &label,
                &trial["point"],
                text(&binding["verify_campaign_id"])?,
            );
            if stage.interrupted.is_some() {
                break;
            }
            let common = json!({"kind":"independent_direct_vs_composed","arms":group_members.iter().map(|m|m["arm"].clone()).collect::<Vec<_>>(),"point":trial["point"],"point_key":group["point_key"],"study_root":root.join(format!("comp/{label}/a1"))});
            let mut check = common;
            match study {
                Ok(r) => {
                    check["status"] = r["status"].clone();
                    check["proposal_bound"] = json!(r["proposal"] == trial["point"]);
                    check["complete_S_relative_error"] =
                        r["cases"][1]["composition"]["complete_S_relative_error"].clone();
                    check["tolerance_relative"] = json!(1e-6);
                    check["receipt_ids"] = json!(
                        r["cases"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|c| c["native_solvers"].clone())
                            .collect::<Vec<_>>()
                    );
                    check["passed"] = json!(
                        r["status"] == "completed"
                            && r["proposal"] == trial["point"]
                            && r["cases"][1]["composition"]["passed"] == true
                    );
                }
                Err(error) => {
                    check["passed"] = json!(false);
                    check["error"] = json!({"type":"RuntimeError","message":error});
                }
            }
            checks.push(check);
        }
        let usage = ledger::snapshot(&store)?;
        let blocked = interrupted(&root, &usage)?;
        let status = if !blocked.is_empty() {
            "blocked_interrupted"
        } else if stage.interrupted.is_some() {
            "interrupted"
        } else if checks.is_empty() {
            "not_applicable"
        } else if checks.iter().all(|c| c["passed"] == true) {
            "completed"
        } else {
            "failed"
        };
        base["status"] = json!(status);
        base["interrupted"] = json!(stage.interrupted);
        base["interrupted_attempts"] = json!(blocked);
        base["allocation"] = usage["allocation"].clone();
        base["counts"] = usage["counts"].clone();
        base["receipts"]=json!(usage["executions"].as_array().unwrap().iter().map(|e|json!({"id":e["id"],"family":e["family"],"case":e["case"],"status":e["status"],"elapsed_seconds":e["elapsed_seconds"]})).collect::<Vec<_>>());
        base["checks"] = json!(checks);
        base["feeds_back_into_search"] = json!(false);
        base["unused_budget"] = json!({"t1_verify":2-usage["counts"]["t1_verify"].as_u64().ok_or("Fresh count missing")?,"qualification":8-usage["counts"]["qualification"].as_u64().ok_or("Qualification count missing")?});
        Ok(base)
    })();
    let usage = ledger::snapshot(&store);
    let closed = store.close();
    let usage = usage?;
    closed?;
    let cleanup = stage.cleanup
        && usage["unresolved_execution_ids"]
            .as_array()
            .is_some_and(|a| a.is_empty());
    let dispatched = usage["executions"]
        .as_array()
        .ok_or("Stage executions missing")?
        .len()
        > initial_count;
    Ok(Run {
        result,
        usage,
        cleanup: json!({"cleanup_verified":cleanup,"controller_joined":true,"store_closed":true,"native_or_model_dispatched":dispatched}),
    })
}
