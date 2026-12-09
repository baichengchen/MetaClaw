//! Original paired compact-circuit comparison over two owning arm views.
//! Snapshot bytes, model-request leakage and the separately budgeted final
//! verification are measured by their owners. Nothing here reads files,
//! dispatches, mutates a journal or produces verification evidence.
use super::protocol::{STABILITY_SCOPE, closed, finite, text};
use super::{campaign, metrics, records, verification};
use crate::{Result, same_data};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const STATUS_SCHEMA: &str = "metahz.rfic-circuit-t1-arm-status/1";
pub const REPORT_SCHEMA: &str = "metahz.rfic-circuit-t1-comparison-report/1";
pub const PROTOCOL_KEYS: &[&str] = &[
    "schema",
    "contract_revision",
    "fidelity_tier",
    "pair_id",
    "study",
    "model_boundary",
    "frequencies",
    "controls",
    "targets",
    "baseline_indices",
    "perturbation_indices",
    "search",
    "native",
    "limits",
    "tolerances",
    "snapshot",
];
const VIEW_KEYS: &[&str] = &[
    "root",
    "campaign",
    "state",
    "trials",
    "usage",
    "terminal",
    "deadline",
    "cancel",
    "start",
    "live_owners",
];
const INPUT_KEYS: &[&str] = &[
    "ado",
    "control",
    "snapshot_differences",
    "cross_arm_leakage",
    "final_verification",
    "created_at",
];
const SOURCE_KEYS: &[&str] = &[
    "ngspice_version",
    "ngspice_executable",
    "contract_revision",
    "model_revision",
];
const FAIRNESS: &[&str] = &[
    "protocol_identical",
    "snapshots_identical",
    "no_cross_arm_leakage",
    "determinism_baseline",
    "determinism_perturbation",
    "frozen_before_control_start",
    "control_before_ado",
];
const KNOWN_OUTCOMES: &[&str] = &[
    "completed",
    "model_limit_violation",
    "stability_undefined",
    "native_nonconvergence",
];
const STAGE_STATUSES: &[&str] = &[
    "completed",
    "failed",
    "blocked",
    "interrupted",
    "blocked_interrupted",
    "not_applicable",
];
const GATE_LABELS: &[(&str, &str)] = &[
    ("arms_completed", "Both arms completed"),
    ("protocol_identical", "Identical frozen protocol"),
    ("snapshots_identical", "Identical source and model snapshots"),
    ("no_cross_arm_leakage", "No cross-arm data in model requests"),
    ("determinism_baseline", "Baseline reproduced identically in both arms"),
    ("determinism_perturbation", "Perturbation reproduced identically in both arms"),
    ("frozen_before_control_start", "Both campaigns frozen before the control arm started"),
    ("control_before_ado", "Control arm started before the ADO arm"),
    ("replay_verification_ado", "ADO arm retained-record replay"),
    ("replay_verification_control", "Control arm retained-record replay"),
    ("final_verification", "Separately budgeted final verification"),
];
const ATTEMPTS: usize = 38;
const DETERMINISM_RELATIVE_S: f64 = 1e-12;
const STATUS_SCOPE: &str = "T1 conditional compact-circuit screen; not physical RF performance or broadband stability evidence";
const SCOPE: &str = "Single paired T1 campaign under ideal fixtures and a Q=13 assumption; demonstrates execution and a conditional circuit comparison, not statistical superiority, broadband stability or physical RF.";

/// One arm's complete records, already read from its own exact journal and ledger.
struct View<'a> {
    root: &'a str,
    campaign: &'a Value,
    state: Option<&'a Value>,
    trials: Vec<&'a Value>,
    by_id: BTreeMap<&'a str, &'a Value>,
    executions: &'a [Value],
    terminal: Option<&'a Value>,
    deadline: bool,
    cancel: bool,
    start: Option<&'a Value>,
    live_owners: bool,
}
fn key<'a>(v: &'a Value, k: &str) -> Result<&'a Value> {
    v.get(k).ok_or_else(|| format!("Original record lacks {k}"))
}
fn flag(v: &Value, k: &str) -> Result<bool> {
    v[k].as_bool().ok_or_else(|| format!("{k} requires a boolean"))
}
fn record<'a>(v: &'a Value, k: &str) -> Result<Option<&'a Value>> {
    let x = &v[k];
    match x {
        Value::Null => Ok(None),
        Value::Object(_) => Ok(Some(x)),
        _ => Err(format!("{k} must be null or its original record")),
    }
}
/// Python truthiness of a decoded original value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}
/// Python `value == 0`, where False and 0.0 also compare equal.
fn zero(v: &Value) -> bool {
    match v {
        Value::Bool(b) => !*b,
        Value::Number(n) => n.as_f64() == Some(0.),
        _ => false,
    }
}
fn rank(v: &Value) -> Result<[f64; 5]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 5)
        .ok_or("Five-element rank required")?;
    let mut r = [0.; 5];
    for (x, n) in r.iter_mut().zip(a) {
        *x = finite(n)?;
    }
    Ok(r)
}
/// Python tuple order; equal ranks keep the earlier entry.
fn less(a: &[f64; 5], b: &[f64; 5]) -> bool {
    for (x, y) in a.iter().zip(b) {
        if x != y {
            return x < y;
        }
    }
    false
}
/// `sum(e.get('elapsed_seconds') or 0 ...)`, keeping Python's int/float result.
fn seconds(executions: &[&Value]) -> Result<Value> {
    let (mut whole, mut real): (i64, Option<f64>) = (0, None);
    for e in executions {
        let x = e.get("elapsed_seconds").unwrap_or(&Value::Null);
        if !truthy(x) {
            continue;
        }
        let Value::Number(n) = x else {
            return Err("Elapsed seconds must be numeric".into());
        };
        match (n.as_i64(), real) {
            (Some(i), None) => whole = whole.checked_add(i).ok_or("Elapsed seconds overflow")?,
            (Some(i), Some(f)) => real = Some(f + i as f64),
            (None, r) => {
                let f = n.as_f64().ok_or("Elapsed seconds must be finite")?;
                real = Some(r.unwrap_or(whole as f64) + f);
            }
        }
    }
    Ok(real.map_or(json!(whole), |f| json!(f)))
}
/// UTC milliseconds of an original ISO timestamp with an explicit timezone.
fn instant(s: &str) -> Result<i64> {
    campaign::timestamp(s)?;
    let n = |a: usize, b: usize| -> Result<i64> {
        s[a..b].parse().map_err(|_| "Invalid timestamp digits".to_string())
    };
    let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?);
    let offset = if s.len() == 24 {
        0
    } else {
        let sign = if &s[23..24] == "-" { -1 } else { 1 };
        sign * (n(24, 26)? * 60 + n(27, 29)?)
    };
    let year = if m <= 2 { y - 1 } else { y };
    let era = year.div_euclid(400);
    let yoe = year - era * 400;
    let doy = (153 * ((m + 9) % 12) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468;
    Ok(((days * 24 + n(11, 13)?) * 60 + n(14, 16)? - offset) * 60_000
        + n(17, 19)? * 1000
        + n(20, 23)?)
}
/// Conservative path identity; a false match only refuses the pair.
fn same_root(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.replace('\\', "/")
            .trim_end_matches('/')
            .to_ascii_lowercase()
    };
    norm(a) == norm(b)
}

fn parse_view(v: &Value) -> Result<View<'_>> {
    closed(v, VIEW_KEYS)?;
    let root = text(&v["root"])?;
    if root.is_empty() || root.chars().count() > 4096 {
        return Err("Arm root must be a bounded nonempty path".into());
    }
    let c = &v["campaign"];
    campaign::validate(c)?;
    let prefix = if c["arm"] == "ado" { "t1ado_" } else { "t1ctl_" };
    let usage = &v["usage"];
    if !usage.is_object()
        || usage["campaign_id"] != c["id"]
        || !same_data(&usage["allocation"], &c["allocation"])
    {
        return Err("Usage snapshot belongs to another campaign or allocation".into());
    }
    let executions = usage["executions"]
        .as_array()
        .ok_or("Usage snapshot lacks executions")?;
    let families = c["allocation"]["families"]
        .as_object()
        .ok_or("Allocation families required")?;
    let mut used: BTreeMap<&str, u64> = BTreeMap::new();
    let mut cases = BTreeSet::new();
    for e in executions {
        let family = text(&e["family"])?;
        let case = text(&e["case"])?;
        text(&e["status"])?;
        if e.get("campaign_id").is_some_and(|x| *x != c["id"]) {
            return Err("Execution receipt belongs to another campaign".into());
        }
        let limit = families
            .get(family)
            .and_then(Value::as_u64)
            .ok_or("Execution family is outside the frozen allocation")?;
        let count = used.entry(family).or_insert(0);
        *count += 1;
        if *count > limit {
            return Err("Recorded executions exceed the frozen allocation".into());
        }
        if family == "t1_trial" && (!case.starts_with(prefix) || !cases.insert(case)) {
            return Err("Trial execution is foreign to this arm or duplicated".into());
        }
    }
    let state = record(v, "state")?;
    let mut candidates: Vec<&str> = vec![];
    if let Some(s) = state {
        if s["id"] != c["id"] || !same_data(&s["campaign"], c) {
            return Err("Controller state belongs to another campaign".into());
        }
        for x in key(s, "candidates")?
            .as_array()
            .ok_or("Controller candidates required")?
        {
            let id = text(&x["id"])?;
            if !id.starts_with(prefix) || candidates.contains(&id) {
                return Err("Controller candidate is foreign or duplicated".into());
            }
            candidates.push(id);
        }
    }
    let list = v["trials"].as_array().ok_or("Ordered trial list required")?;
    if state.is_none() && !list.is_empty() {
        return Err("Trials require their owning controller state".into());
    }
    let mut trials = Vec::with_capacity(list.len());
    let mut by_id = BTreeMap::new();
    let mut last: Option<(usize, u64, u64)> = None;
    for t in list {
        records::checked_trial(t)?;
        if t["campaign_id"] != c["id"] || t["arm"] != c["arm"] {
            return Err("Trial belongs to another campaign or arm".into());
        }
        let cid = text(&t["candidate_id"])?;
        let index = candidates
            .iter()
            .position(|x| *x == cid)
            .ok_or("Trial candidate is absent from the owning controller state")?;
        let order = (
            index,
            t["sequence"].as_u64().unwrap_or(0),
            t["attempt"].as_u64().unwrap_or(0),
        );
        if last.is_some_and(|l| l >= order) || by_id.insert(text(&t["id"])?, t).is_some() {
            return Err(
                "Trials must be unique and in original candidate, sequence and attempt order"
                    .into(),
            );
        }
        last = Some(order);
        trials.push(t);
    }
    let terminal = record(v, "terminal")?;
    if let Some(t) = terminal {
        text(&t["status"])?;
    }
    let start = record(v, "start")?;
    if let Some(s) = start
        && (s["schema"] != "metahz.rfic-circuit-t1-arm-start/1" || s["campaign_id"] != c["id"])
    {
        return Err("Arm start record belongs to another campaign".into());
    }
    Ok(View {
        root,
        campaign: c,
        state,
        trials,
        by_id,
        executions: executions.as_slice(),
        terminal,
        deadline: flag(v, "deadline")?,
        cancel: flag(v, "cancel")?,
        start,
        live_owners: flag(v, "live_owners")?,
    })
}

fn status(v: &View<'_>) -> Result<Value> {
    let c = v.campaign;
    let s = v.state;
    let unclosed = v.executions.iter().any(|e| {
        matches!(
            e["status"].as_str(),
            Some("running" | "completion_unknown")
        )
    });
    let derived = if let Some(t) = v.terminal {
        text(&t["status"])?
    } else if v.deadline {
        "deadline_reached"
    } else if unclosed {
        // Display fact only: an unclosed charged receipt never admits a result.
        if v.live_owners {
            "running"
        } else {
            "blocked_running_unclosed"
        }
    } else if let Some(s) = s {
        let current = text(key(s, "status")?)?;
        let pending = truthy(&s["pending"]);
        if current == "completed" {
            "completed"
        } else if current == "cancelled" || pending && v.cancel {
            "paused"
        } else if pending {
            "interrupted"
        } else {
            current
        }
    } else {
        "initialized"
    };
    if derived == "completed" && unclosed {
        return Err("An unclosed charged receipt cannot complete an arm".into());
    }
    let mut best: Option<(&Value, [f64; 5])> = None;
    for t in &v.trials {
        if t["status"] == "completed" {
            let r = rank(&t["rank"])?;
            if best.is_none_or(|(_, b)| less(&r, &b)) {
                best = Some((*t, r));
            }
        }
    }
    let best = best.map(|(t, _)| t);
    let native = v
        .executions
        .iter()
        .filter(|e| e["family"] == "t1_trial")
        .count();
    let model = v
        .executions
        .iter()
        .filter(|e| e["family"] == "model")
        .collect::<Vec<_>>();
    let families = &c["allocation"]["families"];
    let limit = families["t1_trial"]
        .as_u64()
        .ok_or("Native allocation required")?;
    let mut counts = Map::new();
    for t in &v.trials {
        let k = text(&t["status"])?;
        let n = counts.get(k).and_then(Value::as_u64).unwrap_or(0);
        counts.insert(k.to_string(), json!(n + 1));
    }
    let complete = derived == "completed";
    let field = |k: &str| -> Result<Value> {
        match s {
            Some(s) => key(s, k).cloned(),
            None => Ok(Value::Null),
        }
    };
    let (feedback, rounds) = match s {
        Some(s) => (
            key(s, "live_feedback_rounds")?.clone(),
            key(s, "rounds")?
                .as_array()
                .ok_or("Controller rounds required")?
                .len(),
        ),
        None => (json!(0), 0),
    };
    let unspent = if complete {
        json!(
            limit
                .checked_sub(native as u64)
                .ok_or("Native usage exceeds allowance")?
        )
    } else {
        Value::Null
    };
    Ok(json!({
        "schema": STATUS_SCHEMA,
        "campaign_id": c["id"],
        "arm": c["arm"],
        "pair_id": c["pair_id"],
        "derived_status": derived,
        "controller_status": field("status")?,
        "phase": field("phase")?,
        "error": field("error")?,
        "pending": field("pending")?,
        "retry_operation": s.map_or(Value::Null, |s| s["retry_operation"].clone()),
        "live_feedback_rounds": feedback,
        "rounds_started": rounds,
        "exhaustion": s.map_or(Value::Null, |s| s["exhaustion"].clone()),
        "charged_native_attempts": native,
        "native_limit": limit,
        "model_requests": model.len(),
        "model_limit": families.get("model").cloned().unwrap_or(json!(0)),
        "model_seconds": seconds(&model)?,
        "declared_unspent_attempts": unspent,
        "trials_by_status": counts,
        "best_trial_id": best.map(|t| &t["id"]),
        "best_rank": best.map(|t| &t["rank"]),
        "best_point": best.map(|t| &t["point"]),
        "best_feasible": best.is_some_and(|t| truthy(&t["feasible"])),
        "terminal": v.terminal,
        "deadline_reached": v.deadline,
        "partial": !complete,
        "scope": STATUS_SCOPE,
    }))
}

/// Original derived arm status from one exact owning view.
pub fn arm_status(view: &Value) -> Result<Value> {
    status(&parse_view(view)?)
}

/// Best completed incumbent against the charged-attempt index; failures carry it forward.
fn curve(v: &View<'_>) -> Result<Vec<Value>> {
    let mut best: Option<(&Value, [f64; 5])> = None;
    let mut rows = vec![];
    for (i, e) in v
        .executions
        .iter()
        .filter(|e| e["family"] == "t1_trial")
        .enumerate()
    {
        let case = text(&e["case"])?;
        let trial = v.by_id.get(case).copied();
        if let Some(t) = trial
            && t["status"] == "completed"
        {
            let r = rank(&t["rank"])?;
            if best.is_none_or(|(_, b)| less(&r, &b)) {
                best = Some((t, r));
            }
        }
        rows.push(json!({
            "k": i + 1,
            "trial_id": case,
            "status": trial.map_or(json!("unjournaled"), |t| t["status"].clone()),
            "incumbent_trial_id": best.map(|(t, _)| &t["id"]),
            "incumbent_rank": best.map(|(t, _)| &t["rank"]),
            "incumbent_feasible": best.is_some_and(|(t, _)| truthy(&t["feasible"])),
        }));
    }
    Ok(rows)
}
fn started<'a>(v: &View<'a>) -> Result<Option<&'a str>> {
    v.start.map(|s| text(&s["started_at"])).transpose()
}
fn fixed<'a>(v: &View<'a>, candidate: &str) -> Option<&'a Value> {
    v.trials
        .iter()
        .copied()
        .find(|t| t["candidate_id"] == candidate && t["status"] == "completed")
}
/// `bool((replay or {}).get('passed') and replay['native_launches'] == 0)`.
fn replay_gate(r: &Value) -> Result<bool> {
    if !truthy(r) {
        return Ok(false);
    }
    let m = r
        .as_object()
        .ok_or("Replay verification must be its original record")?;
    if !m.get("passed").is_some_and(truthy) {
        return Ok(false);
    }
    Ok(zero(
        m.get("native_launches")
            .ok_or("Replay verification lacks native launches")?,
    ))
}
/// Measured snapshot differences name declared paths once, in declared order.
fn snapshot_differences(v: &Value, snapshot: &Value) -> Result<Vec<String>> {
    let mut roster = vec![];
    for group in ["sources", "models"] {
        for p in snapshot[group]
            .as_array()
            .ok_or("Snapshot roster required")?
        {
            roster.push(format!("{group}:{}", text(p)?));
        }
    }
    let mut out = vec![];
    let mut next = 0;
    for x in v
        .as_array()
        .ok_or("Measured snapshot differences required")?
    {
        let s = text(x)?;
        let at = roster
            .get(next..)
            .and_then(|r| r.iter().position(|p| p.as_str() == s))
            .ok_or("Snapshot differences must name declared paths once, in declared order")?;
        next += at + 1;
        out.push(s.to_string());
    }
    Ok(out)
}
/// Measured leakage entries are bare model-request file names, never paths.
fn leakage(v: &Value) -> Result<Vec<String>> {
    let a = v
        .as_array()
        .filter(|a| a.len() <= 512)
        .ok_or("Measured cross-arm leakage must be a bounded list")?;
    a.iter()
        .map(|x| -> Result<String> {
            let s = text(x)?;
            let name = s.strip_suffix(":offered_foreign_trial").unwrap_or(s);
            if !name.ends_with(".yaml")
                || name.len() > 255
                || name.starts_with('.')
                || name.contains(['/', '\\', ':'])
            {
                return Err("Leakage entries must be bare model-request file names".into());
            }
            Ok(s.to_string())
        })
        .collect()
}
/// The separately owned stage document: exact pair binding and exact best-point roster.
fn stage(f: &Value, arms: [(&str, &View<'_>, &Value); 2]) -> Result<()> {
    let status = text(&f["status"])?;
    if !f.is_object() || !STAGE_STATUSES.contains(&status) {
        return Err("Final verification must be the separately owned stage document".into());
    }
    let (ado, control) = (arms[0].1.campaign, arms[1].1.campaign);
    let b = &f["binding"];
    if b["schema"] != "metahz.rfic-circuit-t1-verification-binding/1"
        || b["pair_id"] != ado["pair_id"]
        || b["verify_campaign_id"] != format!("t1ver_{}", text(&ado["pair_id"])?)
        || b["ado_campaign_id"] != ado["id"]
        || b["control_campaign_id"] != control["id"]
        || f.get("feeds_back_into_search").is_some_and(|x| *x != false)
    {
        return Err("Final verification is bound to another pair, campaign or search".into());
    }
    let checks = f["checks"]
        .as_array()
        .filter(|c| c.len() <= 32)
        .ok_or("Final verification checks must be a bounded list")?;
    for c in checks {
        let named = c["arms"].as_array().ok_or("Verification check arms required")?;
        if !c["kind"]
            .as_str()
            .is_some_and(|k| ["fresh_best_point", "independent_direct_vs_composed"].contains(&k))
            || named.is_empty()
            || named.len() > 2
            || named.iter().any(|a| a != "ado" && a != "control")
            || named.len() == 2 && named[0] == named[1]
        {
            return Err("Verification checks must name their kind and original arms".into());
        }
    }
    if ["completed", "failed", "not_applicable"].contains(&status) {
        let mut groups: BTreeMap<&str, Vec<(&str, &Value)>> = BTreeMap::new();
        for (name, v, s) in arms {
            if let Some(id) = s["best_trial_id"].as_str() {
                let t = v
                    .by_id
                    .get(id)
                    .copied()
                    .ok_or("Best trial is absent from its arm")?;
                groups
                    .entry(text(&t["point_key"])?)
                    .or_default()
                    .push((name, t));
            }
        }
        if checks.len() != 2 * groups.len() || (status == "not_applicable") != groups.is_empty() {
            return Err("Final verification must check exactly each arm's best point".into());
        }
        for (i, (point, members)) in groups.iter().enumerate() {
            let names = members.iter().map(|m| m.0).collect::<Vec<_>>();
            let ids = members.iter().map(|m| &m.1["id"]).collect::<Vec<_>>();
            for (j, kind) in ["fresh_best_point", "independent_direct_vs_composed"]
                .into_iter()
                .enumerate()
            {
                let c = &checks[2 * i + j];
                if c["kind"] != kind
                    || c["arms"] != json!(names)
                    || c.get("point_key").is_some_and(|p| p.as_str() != Some(*point))
                    || kind == "fresh_best_point"
                        && c.get("trial_ids").is_some_and(|x| *x != json!(ids))
                {
                    return Err(
                        "Final verification checks a substituted point or reduced roster".into(),
                    );
                }
            }
        }
        let passed = !checks.is_empty() && checks.iter().all(|c| truthy(&c["passed"]));
        if (status == "completed") != passed
            || truthy(&f["interrupted"])
            || truthy(&f["interrupted_attempts"])
        {
            return Err("Final verification status differs from its recorded checks".into());
        }
    }
    Ok(())
}
fn diagnostics(v: &View<'_>, st: &Value, rows: &[Value]) -> Result<Value> {
    let first = rows
        .iter()
        .find(|r| r["incumbent_feasible"] == true)
        .map(|r| r["k"].clone());
    let mut successful = vec![];
    for r in rows {
        if let Some(t) = r["trial_id"].as_str().and_then(|id| v.by_id.get(id))
            && KNOWN_OUTCOMES.contains(&text(&r["status"])?)
        {
            successful.push(*t);
        }
    }
    let empty = json!({});
    let s = v.state.unwrap_or(&empty);
    let mut rejections = 0usize;
    if let Some(rounds) = s.get("rounds") {
        for row in rounds.as_array().ok_or("Controller rounds must be a list")? {
            if !row.is_object() {
                return Err("Controller round must be its original record".into());
            }
            if let Some(proposals) = row.get("proposals") {
                for p in proposals.as_array().ok_or("Round proposals must be a list")? {
                    if !p.is_object() {
                        return Err("Round proposal must be its original record".into());
                    }
                    rejections += usize::from(truthy(&p["rejection"]));
                }
            }
        }
    }
    let model = v
        .executions
        .iter()
        .filter(|e| e["family"] == "model")
        .collect::<Vec<_>>();
    Ok(json!({
        "charged_attempts": rows.len(),
        "successful_results": successful.len(),
        "first_feasible_charged_index": first,
        "first_feasible_result_index": successful.iter().position(|t| truthy(&t["feasible"])).map(|i| i + 1),
        "live_feedback_rounds": s.get("live_feedback_rounds").cloned().unwrap_or(json!(0)),
        "exhaustion": s.get("exhaustion"),
        "model_requests": model.len(),
        "model_rejections": rejections,
        "model_seconds": seconds(&model)?,
        "best_trial_id": st["best_trial_id"],
        "best_rank": st["best_rank"],
        "derived_status": st["derived_status"],
    }))
}

/// Original gated paired report. Run first with the exact `not_run` document; a
/// stage document is admitted only after every other gate passed. The exact
/// original `refused` document is accepted only when it names the failed gates.
pub fn compare(input: &Value) -> Result<Value> {
    closed(input, INPUT_KEYS)?;
    let created = text(&input["created_at"])?;
    campaign::timestamp(created)?;
    let ado = parse_view(&input["ado"])?;
    let control = parse_view(&input["control"])?;
    if ado.campaign["arm"] != "ado" || control.campaign["arm"] != "control" {
        return Err("compare requires one ADO arm and one deterministic control arm".into());
    }
    if same_root(ado.root, control.root) {
        return Err("Paired arms require separate roots, ledgers and stores".into());
    }
    let (sa, sc) = (status(&ado)?, status(&control)?);
    let mut differences = PROTOCOL_KEYS
        .iter()
        .filter(|k| !same_data(&ado.campaign[**k], &control.campaign[**k]))
        .map(|k| k.to_string())
        .collect::<Vec<_>>();
    for k in SOURCE_KEYS {
        if !same_data(
            &ado.campaign["source_identity"][*k],
            &control.campaign["source_identity"][*k],
        ) {
            differences.push(format!("source_identity.{k}"));
        }
    }
    let snapshot = snapshot_differences(&input["snapshot_differences"], &ado.campaign["snapshot"])?;
    let leakage = leakage(&input["cross_arm_leakage"])?;
    let (control_started, ado_started) = (started(&control)?, started(&ado)?);
    let ado_created = text(&ado.campaign["created_at"])?;
    let control_created = text(&control.campaign["created_at"])?;
    let frozen = match control_started {
        Some(s) => {
            let t = instant(s)?;
            instant(ado_created)? < t && instant(control_created)? < t
        }
        None => false,
    };
    let control_first = match (control_started, ado_started) {
        (Some(c), Some(a)) => instant(c)? <= instant(a)?,
        _ => false,
    };
    let order = json!({
        "ado_created_at": ado_created,
        "control_created_at": control_created,
        "control_started_at": control_started,
        "ado_started_at": ado_started,
        "both_frozen_before_control_start": frozen,
        "control_started_before_ado": control_first,
    });
    let mut determinism = Map::new();
    for candidate in ["b00", "p00"] {
        if let (Some(a), Some(b)) = (
            fixed(&ado, &format!("t1ado_{candidate}")),
            fixed(&control, &format!("t1ctl_{candidate}")),
        ) {
            let difference = verification::relative_s(&a["S"], &b["S"])?;
            let rank_equal = same_data(&a["rank"], &b["rank"]);
            determinism.insert(
                candidate.into(),
                json!({
                    "relative_S_difference": difference,
                    "status_equal": a["status"] == b["status"],
                    "rank_equal": rank_equal,
                    "passed": difference <= DETERMINISM_RELATIVE_S && rank_equal,
                }),
            );
        }
    }
    let determined = |k: &str| determinism.get(k).is_some_and(|d| d["passed"] == true);
    let (ca, cc) = (curve(&ado)?, curve(&control)?);
    let replay = |v: &View<'_>| {
        v.state
            .and_then(|s| s.get("verification"))
            .cloned()
            .unwrap_or(Value::Null)
    };
    let (ra, rc) = (replay(&ado), replay(&control));
    let mut gates = vec![
        (
            "arms_completed",
            sa["derived_status"] == "completed" && sc["derived_status"] == "completed",
        ),
        ("protocol_identical", differences.is_empty()),
        ("snapshots_identical", snapshot.is_empty()),
        ("no_cross_arm_leakage", leakage.is_empty()),
        ("determinism_baseline", determined("b00")),
        ("determinism_perturbation", determined("p00")),
        ("frozen_before_control_start", frozen),
        ("control_before_ado", control_first),
        ("replay_verification_ado", replay_gate(&ra)?),
        ("replay_verification_control", replay_gate(&rc)?),
    ];
    let prerequisites = gates
        .iter()
        .filter(|g| !g.1)
        .map(|g| g.0)
        .collect::<Vec<_>>();
    let final_doc = &input["final_verification"];
    let not_run = json!({"status": "not_run", "ledger": null, "checks": []});
    if final_doc["status"] == "refused" {
        let refused = json!({"status": "refused", "ledger": null, "checks": [], "blocker": format!("failed gates: {}", prerequisites.join(", "))});
        if prerequisites.is_empty() || *final_doc != refused {
            return Err(
                "A refused final verification must name exactly the failed prerequisite gates"
                    .into(),
            );
        }
    } else if *final_doc != not_run {
        if !prerequisites.is_empty() {
            return Err(format!(
                "Final verification is admitted only after every other gate passed; failed: {}",
                prerequisites.join(", ")
            ));
        }
        stage(final_doc, [("ado", &ado, &sa), ("control", &control, &sc)])?;
    }
    gates.push(("final_verification", final_doc["status"] == "completed"));
    let evaluable = gates.iter().all(|g| g.1);
    let failed = gates
        .iter()
        .filter(|g| !g.1)
        .map(|g| g.0)
        .collect::<Vec<_>>();
    let gate_map: Map<String, Value> = gates
        .iter()
        .map(|(k, v)| (k.to_string(), Value::Bool(*v)))
        .collect();
    let carried = |rows: &[Value]| rows.last().map_or(Value::Null, |r| r["incumbent_rank"].clone());
    let (rank_ado, rank_control) = (carried(&ca), carried(&cc));
    let mut endpoint = json!({
        "axis": "charged_attempt_index",
        "k": ATTEMPTS,
        "evaluable": evaluable,
        "gates": gate_map,
        "failed_gates": failed,
        "common_prefix": ca.len().min(cc.len()),
        "ado_rank": rank_ado,
        "control_rank": rank_control,
    });
    for (name, st, rows) in [("ado", &sa, &ca), ("control", &sc, &cc)] {
        if st["derived_status"] == "completed" && rows.len() < ATTEMPTS {
            endpoint[format!("{name}_unspent_attempts")] = json!(ATTEMPTS - rows.len());
        }
    }
    let verdict = if evaluable {
        let t = &ado.campaign["tolerances"];
        if t["feasible_gain_tie_dB"].as_f64() != Some(0.05)
            || t["violation_tie"].as_f64() != Some(0.02)
            || t["pdc_tie_W"].as_f64() != Some(1e-4)
        {
            return Err("Comparison requires the frozen tie tolerances".into());
        }
        let carried = |v: &Value| -> Result<Option<[f64; 5]>> {
            if v.is_null() { Ok(None) } else { rank(v).map(Some) }
        };
        let (a, b) = (carried(&rank_ado)?, carried(&rank_control)?);
        match metrics::verdict(a.as_ref(), b.as_ref())? {
            "first_better" => "ado_better",
            "second_better" => "control_better",
            _ => "tie",
        }
    } else {
        endpoint["common_prefix_note"] =
            json!("Descriptive only; an unscored pair has no verdict at k=38");
        "not_evaluable"
    };
    endpoint["verdict"] = json!(verdict);
    let (da, dc) = (diagnostics(&ado, &sa, &ca)?, diagnostics(&control, &sc, &cc)?);
    let native_executed = [&ado, &control].iter().any(|v| {
        v.executions
            .iter()
            .any(|e| e["family"] == "t1_trial" && e["status"] == "process_completed")
    });
    let protocol = json!({
        "differences": differences,
        "snapshot_differences": snapshot,
        "order": order,
        "cross_arm_leakage": leakage,
        "determinism": determinism,
        "fairness_passed": gates.iter().filter(|g| FAIRNESS.contains(&g.0)).all(|g| g.1),
        "equal_budget": {"native_attempts_per_arm": ATTEMPTS, "model_requests_ado": 18, "rounds": 6, "attempts_per_round": 6},
    });
    let claims = json!({
        "software_verified": "reported separately by the automated test suite",
        "native_executed": native_executed,
        "model_rounds_completed": da["live_feedback_rounds"],
        "deterministic_rounds_completed": dc["live_feedback_rounds"],
        "t1_conditional_result": verdict,
        "physical_qualification": "not_started",
        "agent_benefit": "not_claimed_single_pair",
    });
    let report = json!({
        "schema": "metahz.rfic-circuit-t1-comparison/1",
        "status": if evaluable { "completed" } else { "partial" },
        "pair_id": ado.campaign["pair_id"],
        "created_at": created,
        "arms": {
            "ado": {"campaign_id": ado.campaign["id"], "root": ado.root, "status": sa},
            "control": {"campaign_id": control.campaign["id"], "root": control.root, "status": sc},
        },
        "protocol": protocol,
        "curve": {"ado": ca, "control": cc},
        "primary_endpoint": endpoint,
        "diagnostics": {"ado": da, "control": dc},
        "tolerances": ado.campaign["tolerances"],
        "replays": {"ado": ra, "control": rc},
        "final_verification": final_doc,
        "claims": claims,
        "scope": SCOPE,
    });
    records::comparison(&report)?;
    Ok(report)
}

fn label(name: &str) -> &str {
    GATE_LABELS
        .iter()
        .find(|(k, _)| *k == name)
        .map_or(name, |(_, l)| *l)
}
fn truncate(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}
/// Python `repr(float)`: shortest round-trip digits, exponent outside 1e-4..1e16.
fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return String::from(if x > 0. { "inf" } else { "-inf" });
    }
    if x == 0. {
        return String::from(if x.is_sign_negative() { "-0.0" } else { "0.0" });
    }
    let s = format!("{x:e}");
    let (mantissa, exp) = s.split_once('e').unwrap_or((s.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let digits = mantissa.replace('.', "");
    if !(-4..16).contains(&exp) {
        let mut m = digits[..1].to_string();
        if digits.len() > 1 {
            m.push('.');
            m.push_str(&digits[1..]);
        }
        format!("{sign}{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if exp < 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
    } else {
        let point = exp as usize + 1;
        if digits.len() > point {
            format!("{sign}{}.{}", &digits[..point], &digits[point..])
        } else {
            format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()))
        }
    }
}
fn strip_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}
/// Python `format(x, '.3g')`.
fn py_g3(x: f64) -> String {
    if !x.is_finite() {
        return py_float(x);
    }
    if x == 0. {
        return String::from(if x.is_sign_negative() { "-0" } else { "0" });
    }
    let s = format!("{x:.2e}");
    let (mantissa, exp) = s.split_once('e').unwrap_or((s.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if !(-4..3).contains(&exp) {
        format!(
            "{}e{}{:02}",
            strip_zeros(mantissa),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    } else {
        strip_zeros(&format!("{:.*}", (2 - exp) as usize, x))
    }
}
/// Python `str()` of an original scalar.
fn py_str(v: &Value) -> Result<String> {
    Ok(match v {
        Value::Null => "None".into(),
        Value::Bool(b) => String::from(if *b { "True" } else { "False" }),
        Value::String(s) => s.clone(),
        Value::Number(n) if !n.is_f64() => n.to_string(),
        Value::Number(n) => py_float(n.as_f64().ok_or("Finite number required")?),
        _ => return Err("Unsupported original display value".into()),
    })
}
fn error_text(e: &Value) -> Result<String> {
    Ok(match e {
        Value::Null => "None".into(),
        Value::Object(m) => {
            let part = |k: &str, default: &str| {
                m.get(k).map_or(Ok(default.to_string()), py_str)
            };
            truncate(&format!("{}: {}", part("type", "Error")?, part("message", "")?), 4000)
        }
        v => truncate(&py_str(v)?, 4000),
    })
}
fn verification_view(f: &Value) -> Result<Value> {
    if !f.is_object() {
        return Err("Final verification document required".into());
    }
    let items: &[Value] = match &f["checks"] {
        v if !truthy(v) => &[],
        Value::Array(a) => a.as_slice(),
        _ => return Err("Final verification checks must be a list".into()),
    };
    let mut checks = vec![];
    for item in items {
        if !item.is_object() {
            return Err("Final verification check must be its original record".into());
        }
        let arms = match &item["arms"] {
            v if !truthy(v) => String::new(),
            Value::Array(a) => a
                .iter()
                .map(|x| text(x).map(str::to_string))
                .collect::<Result<Vec<_>>>()?
                .join(" and "),
            _ => return Err("Verification check arms must be a list".into()),
        };
        let error = item.get("error");
        let (label, detail) = if item["kind"] == "fresh_best_point" {
            let detail = match error {
                Some(e) => error_text(e)?,
                None => {
                    let values = match &item["relative_S_difference"] {
                        v if !truthy(v) => String::new(),
                        Value::Object(m) => m
                            .iter()
                            .map(|(n, v)| -> Result<String> {
                                Ok(format!("{n} {}", py_g3(finite(v)?)))
                            })
                            .collect::<Result<Vec<_>>>()?
                            .join(", "),
                        _ => return Err("Relative S differences must be a mapping".into()),
                    };
                    format!(
                        "Relative complete-S difference {values} (tolerance {})",
                        py_str(&item["tolerance_relative"])?
                    )
                }
            };
            (format!("Fresh rerun of the {arms} best point"), detail)
        } else {
            let detail = match error {
                Some(e) => error_text(e)?,
                None => format!(
                    "Composition relative error {} (tolerance {})",
                    py_str(&item["complete_S_relative_error"])?,
                    py_str(&item["tolerance_relative"])?
                ),
            };
            (
                format!("Direct versus composed circuit check for the {arms} best point"),
                detail,
            )
        };
        checks.push(json!({"label": label, "passed": truthy(&item["passed"]), "detail": truncate(&detail, 4000)}));
    }
    checks.truncate(32);
    let status = py_str(&f["status"])?;
    let detail = match f["status"].as_str() {
        Some("not_run") => "Separately budgeted native verification was not run.".to_string(),
        Some("completed") => "Every separately budgeted verification check passed.".into(),
        Some("failed") => "At least one separately budgeted verification check failed.".into(),
        Some("blocked") => format!("Verification is blocked: {}", py_str(&f["blocker"])?),
        Some("refused") => format!(
            "Verification was not started, so its one-time budget is unspent: {}",
            py_str(&f["blocker"])?
        ),
        Some("interrupted") => format!(
            "Verification stopped before its next launch: {}. No attempt was interrupted, so running final verification again continues within the same ten-attempt budget.",
            py_str(&f["interrupted"])?
        ),
        Some("blocked_interrupted") => "A charged verification attempt was interrupted. The reviewed budget has no retry, so this pair's final verification is blocked, never relaunches and the comparison stays unscored.".into(),
        Some("not_applicable") => "No eligible best point was available to verify.".into(),
        _ => status.clone(),
    };
    Ok(json!({"status": status, "detail": detail, "checks": checks}))
}
fn curve_rows<'a>(document: &'a Value, name: &str) -> Result<&'a Vec<Value>> {
    document["curve"][name]
        .as_array()
        .ok_or_else(|| "Comparison curve required".to_string())
}
fn incumbent(rows: &[Value], k: usize) -> Result<Value> {
    match rows.get(k - 1) {
        Some(r) => key(r, "incumbent_trial_id").cloned(),
        None => Ok(Value::Null),
    }
}

/// Original public comparison report from the core document and both arms'
/// exact public reports. Private roots and ledgers are not projected.
pub fn public_report(document: &Value, ado_public: &Value, control_public: &Value) -> Result<Value> {
    records::comparison(document)?;
    campaign::timestamp(text(&document["created_at"])?)?;
    let mut arms = Map::new();
    for (name, view) in [("control", control_public), ("ado", ado_public)] {
        let owner = &document["arms"][name]["campaign_id"];
        if view["schema"] != "metahz.rfic-circuit-t1-arm-report/1"
            || view["arm"] != name
            || view["pair_id"] != document["pair_id"]
            || !owner.is_string()
            || view["campaign_id"] != *owner
        {
            return Err("Public arm report belongs to another arm, pair or campaign".into());
        }
        let trials = key(view, "trials")?
            .as_array()
            .ok_or("Public arm trials required")?;
        let best_id = key(view, "best_trial_id")?;
        let best = if best_id.is_null() {
            None
        } else {
            trials.iter().find(|t| t["id"] == *best_id)
        };
        arms.insert(
            name.into(),
            json!({
                "campaign_id": owner,
                "status": key(view, "status")?,
                "usage": key(view, "usage")?,
                "best": best,
                "feasible_found": key(view, "feasible_found")?,
                "first_feasible_attempt": key(view, "first_feasible_attempt")?,
            }),
        );
    }
    let e = &document["primary_endpoint"];
    let evaluable = e["evaluable"] == true;
    // Gate order is the core document's insertion order, the frozen gate roster.
    let gates = records::GATES
        .iter()
        .map(|g| json!({"label": label(g), "passed": e["gates"][*g] == true}))
        .collect::<Vec<_>>();
    let k = py_str(key(e, "k")?)?;
    let detail = if evaluable {
        format!(
            "All {} fairness, replay and verification gates passed; incumbents compared at charged attempt {k} with the frozen tie tolerances.",
            gates.len()
        )
    } else {
        let failed = e["failed_gates"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(|n| label(n).to_lowercase())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let failed = if failed.is_empty() { "unknown".to_string() } else { failed };
        let zero = json!(0);
        format!(
            "Not scored at charged attempt {k}. Failed gates: {failed}. The first {} charged attempts are descriptive only.",
            py_str(e.get("common_prefix").unwrap_or(&zero))?
        )
    };
    let (ac, cc) = (curve_rows(document, "ado")?, curve_rows(document, "control")?);
    let mut curve = vec![];
    for k in 1..=ac.len().max(cc.len()) {
        curve.push(json!({"attempt": k, "ado_trial_id": incumbent(ac, k)?, "control_trial_id": incumbent(cc, k)?}));
    }
    let p = &document["protocol"];
    let count = |v: &Value| -> Result<usize> {
        if !truthy(v) {
            Ok(0)
        } else {
            v.as_array()
                .map(Vec::len)
                .ok_or_else(|| "Protocol list required".to_string())
        }
    };
    let claims = vec![
        format!(
            "Protocol fairness checks {} (differences: {}, cross-arm leakage: {}).",
            if truthy(&p["fairness_passed"]) { "passed" } else { "did not pass" },
            count(&p["differences"])?,
            count(&p["cross_arm_leakage"])?
        ),
        format!(
            "Live model rounds completed: {}.",
            py_str(&document["claims"]["model_rounds_completed"])?
        ),
        "Agent benefit is not claimed from a single pair.".to_string(),
        "Physical RF qualification has not started.".to_string(),
    ];
    Ok(json!({
        "schema": REPORT_SCHEMA,
        "pair_id": document["pair_id"],
        "status": document["status"],
        "recorded_at": document["created_at"],
        "arms": arms,
        "budget_attempts": e["k"],
        "primary_endpoint": {
            "evaluable": evaluable,
            "verdict": if evaluable { e["verdict"].clone() } else { json!("not_evaluable") },
            "detail": detail,
            "gates": gates,
        },
        "curve": curve,
        "verification": verification_view(&document["final_verification"])?,
        "claims": claims,
        "scope": [py_str(&document["scope"])?, STABILITY_SCOPE],
    }))
}
