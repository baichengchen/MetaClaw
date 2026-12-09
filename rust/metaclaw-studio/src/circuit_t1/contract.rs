//! Admission of the original T1 public documents, including cross-record owners.
use super::{OPERATIONS, hex, model, pair_id, text};
use crate::model::{Result, same_data};
use metaclaw_amplifier::t1::{
    protocol::{NAMES, closed, finite, identifier},
    reports,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const STATUSES: [&str; 12] = [
    "queued",
    "running",
    "cancelling",
    "completed",
    "partial",
    "paused",
    "blocked",
    "deadline_reached",
    "failed",
    "cancelled",
    "interrupted",
    "unverifiable",
];
const ARM_STATUSES: [&str; 9] = [
    "not_started",
    "running",
    "paused",
    "completed",
    "partial",
    "failed",
    "blocked",
    "deadline_reached",
    "interrupted",
];
fn require(ok: bool, why: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(why.into()) }
}
fn member(v: &Value, allowed: &[&str]) -> bool {
    allowed.contains(&text(v))
}
fn count(v: &Value) -> bool {
    v.as_u64().is_some_and(|n| n <= 9_007_199_254_740_991)
}
fn bounded(v: &Value, n: usize) -> bool {
    v.as_str().is_some_and(|s| s.chars().count() <= n)
}
fn nullable_text(v: &Value, n: usize) -> bool {
    v.is_null() || bounded(v, n)
}
fn null_num(v: &Value) -> bool {
    v.is_null() || v.as_f64().is_some_and(f64::is_finite)
}
fn stamp(v: &Value) -> bool {
    let s = text(v);
    let b = s.as_bytes();
    b.len() >= 20
        && b.len() <= 64
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b'T'
        && b[13] == b':'
        && b[16] == b':'
        && b[..4]
            .iter()
            .chain(&b[5..7])
            .chain(&b[8..10])
            .chain(&b[11..13])
            .chain(&b[14..16])
            .chain(&b[17..19])
            .all(u8::is_ascii_digit)
        && s[19..]
            .bytes()
            .all(|c| c.is_ascii_digit() || b".Z:+-".contains(&c))
}
pub fn array(v: &Value, max: usize) -> Result<&Vec<Value>> {
    v.as_array()
        .filter(|a| a.len() <= max)
        .ok_or("Array absent or exceeds circuit contract bound".into())
}
fn strings(v: &Value) -> Result<()> {
    require(
        array(v, 64)?.iter().all(|v| bounded(v, 4000)),
        "Invalid circuit text roster",
    )
}
fn campaign(v: &Value, arm: &str, pair: &str) -> bool {
    *v == format!(
        "{}_{}",
        if arm == "ado" { "t1ado" } else { "t1ctl" },
        &pair[7..]
    )
}
pub fn capabilities(v: &Value) -> Result<()> {
    require(
        v["schema"] == "metaclaw.rfic-t1-capabilities/1"
            && v["available"] == true
            && hex(text(&v["namespace_id"]), 12)
            && v["supports_client_request_id"] == true
            && v["native_execution"] == "owned_windows_job_process"
            && v["hard_process_memory_limit"] == true
            && v["external_native"] == "ngspice",
        "Runtime does not admit the owned circuit study contract",
    )?;
    require(
        array(&v["operations"], 6)?
            .iter()
            .all(|o| member(o, &OPERATIONS)),
        "Invalid circuit operation roster",
    )
}
pub fn usage(v: &Value) -> Result<()> {
    closed(
        v,
        &[
            "charged_native_attempts",
            "native_attempt_limit",
            "live_model_rounds",
            "model_requests",
            "model_request_limit",
        ],
    )?;
    require(
        v.as_object().unwrap().values().all(count)
            && v["charged_native_attempts"].as_u64() <= v["native_attempt_limit"].as_u64()
            && v["model_requests"].as_u64() <= v["model_request_limit"].as_u64()
            && v["live_model_rounds"].as_u64() <= v["model_requests"].as_u64(),
        "Invalid circuit charged-attempt accounting",
    )
}
fn fixture(v: &Value) -> Result<()> {
    let expected = reports::catalog()?;
    for k in [
        "contract_revision",
        "topology_id",
        "device",
        "passive_q",
        "fixtures",
        "band_Hz",
        "guard_Hz",
        "controls",
        "targets",
        "stability_scope",
    ] {
        require(
            same_data(&v[k], &expected[k]),
            &format!("Recorded circuit {k} differs from the admitted physical contract"),
        )?;
    }
    Ok(())
}
pub fn readiness(v: &Value) -> Result<()> {
    require(
        v["schema"] == "metahz.rfic-circuit-t1-runtime-readiness/1"
            && v["ready"].is_boolean()
            && stamp(&v["checked_at"])
            && v["worker"]["available"].is_boolean()
            && v["native"]["ready"].is_boolean()
            && v["model"]["ready"].is_boolean()
            && nullable_text(&v["native"]["version"], 200),
        "Invalid circuit readiness",
    )?;
    strings(&v["blockers"])?;
    require(
        array(&v["model"]["installed"], 256)?
            .iter()
            .all(|m| model(text(m))),
        "Invalid installed model catalogue",
    )?;
    if !v["study"].is_null() {
        fixture(&v["study"])?;
        let c = reports::catalog()?;
        require(
            same_data(&v["study"]["budget"], &c["budget"]),
            "Circuit stage budgets differ",
        )?;
    } else {
        require(v["ready"] != true, "Ready service lacks its frozen study")?
    }
    if v["ready"] == true {
        require(
            v["worker"]["available"] == true
                && v["native"]["ready"] == true
                && v["model"]["ready"] == true
                && array(&v["blockers"], 64)?.is_empty(),
            "Ready circuit service has unresolved blockers",
        )?
    }
    Ok(())
}
pub fn job(v: &Value) -> Result<()> {
    let pair = text(&v["pair_id"]);
    let arm = text(&v["arm"]);
    let arm_op = member(&v["operation"], &["status", "run", "reconcile"]);
    require(
        v["schema"] == "metahz.rfic-circuit-t1-job/1"
            && hex(text(&v["run_id"]), 12)
            && pair_id(pair)
            && member(&v["operation"], &OPERATIONS)
            && member(&v["status"], &STATUSES)
            && bounded(&v["phase"], 200)
            && stamp(&v["created_at"])
            && stamp(&v["updated_at"])
            && v["cancel_requested"].is_boolean()
            && nullable_text(&v["error"], 4000),
        "Invalid recorded circuit job",
    )?;
    require(
        if arm_op {
            ["ado", "control"].contains(&arm) && campaign(&v["campaign_id"], arm, pair)
        } else {
            v["arm"].is_null() && v["campaign_id"].is_null()
        },
        "Circuit operation and campaign arm differ",
    )?;
    if !v["usage"].is_null() {
        usage(&v["usage"])?
    }
    Ok(())
}
fn inputs(v: &Value, arm: &str, pair: &str) -> Result<()> {
    require(
        v["arm"] == arm
            && v["pair_id"] == pair
            && campaign(&v["id"], arm, pair)
            && stamp(&v["created_at"])
            && v["planner"]["kind"]
                == if arm == "ado" {
                    "model"
                } else {
                    "deterministic_control"
                },
        "Frozen campaign identity differs",
    )?;
    require(
        if arm == "ado" {
            model(text(&v["planner"]["model"]))
        } else {
            v["planner"]["model"].is_null()
        },
        "Planner model differs from campaign arm",
    )?;
    fixture(v)?;
    closed(
        &v["budget"],
        &[
            "native_attempts",
            "model_requests",
            "rounds",
            "attempts_per_round",
            "per_trial_timeout_seconds",
            "model_timeout_seconds",
            "wall_clock_seconds",
        ],
    )?;
    let c = reports::catalog()?;
    for k in [
        "native_attempts",
        "rounds",
        "attempts_per_round",
        "per_trial_timeout_seconds",
        "wall_clock_seconds",
    ] {
        require(
            v["budget"][k] == c["budget"][k],
            "Frozen arm budget differs",
        )?
    }
    require(
        v["budget"]["model_requests"]
            == if arm == "ado" {
                c["budget"]["model_requests"].clone()
            } else {
                json!(0)
            },
        "Frozen model request budget differs",
    )?;
    Ok(())
}
pub fn pair(v: &Value) -> Result<()> {
    let id = text(&v["pair_id"]);
    require(
        v["schema"] == "metahz.rfic-circuit-t1-pair/1"
            && pair_id(id)
            && stamp(&v["created_at"])
            && stamp(&v["updated_at"])
            && member(&v["state"], &["initializing", "ready", "init_failed"])
            && model(text(&v["model"]))
            && hex(text(&v["init_run_id"]), 12)
            && nullable_text(&v["error"], 4000),
        "Invalid paired circuit study",
    )?;
    closed(&v["arms"], &["ado", "control"])?;
    closed(&v["campaigns"], &["ado", "control"])?;
    for a in ["ado", "control"] {
        require(
            campaign(&v["arms"][a]["campaign_id"], a, id),
            "Pair campaign identity differs",
        )?;
        if !v["campaigns"][a].is_null() {
            inputs(&v["campaigns"][a], a, id)?
        } else {
            require(v["state"] != "ready", "Ready pair lacks a frozen campaign")?
        }
    }
    for k in ["comparison_run_id", "latest_comparison_run_id"] {
        if let Some(r) = v.get(k) {
            require(
                r.is_null() || hex(text(r), 12),
                "Invalid saved comparison identity",
            )?
        }
    }
    if let Some(f) = v.get("searches_frozen") {
        require(
            f == &json!(!v["comparison_run_id"].is_null()),
            "Search freeze disagrees with completed comparison",
        )?
    }
    if let Some(jobs) = v.get("jobs") {
        for j in array(jobs, 100)? {
            job(j)?;
            require(
                j["pair_id"] == id,
                "Pair history contains a different study",
            )?
        }
    }
    Ok(())
}
pub fn submission(v: &Value, create: bool) -> Result<()> {
    let mut keys = vec!["schema", "client_request_id"];
    require(
        hex(text(&v["client_request_id"]), 32),
        "Saved request requires a 32-character client identity",
    )?;
    if create {
        keys.push("model");
        require(
            v["schema"] == "metahz.rfic-circuit-t1-create/1" && model(text(&v["model"])),
            "Invalid paired study creation",
        )?;
    } else {
        keys.extend(["pair_id", "operation"]);
        let op = text(&v["operation"]);
        require(
            v["schema"] == "metahz.rfic-circuit-t1-submit/1"
                && pair_id(text(&v["pair_id"]))
                && ["status", "run", "reconcile", "smoke", "compare"].contains(&op),
            "Invalid circuit operation",
        )?;
        if ["status", "run", "reconcile"].contains(&op) {
            keys.push("arm");
            require(
                member(&v["arm"], &["ado", "control"]),
                "Exact circuit arm required",
            )?
        }
        if op == "reconcile" {
            keys.push("reason");
            require(
                bounded(&v["reason"], 500) && !text(&v["reason"]).trim().is_empty(),
                "Record a reconciliation reason",
            )?
        }
    }
    closed(v, &keys)?;
    Ok(())
}
pub fn bind_input(j: &Value, i: &Value) -> Result<()> {
    job(j)?;
    let create = j["operation"] == "init";
    // Old saved jobs predate client request IDs. Their exact input may be read,
    // but only new durably identified submissions can be sent by this UI.
    let mut copy = i.clone();
    if copy.get("client_request_id").is_none() {
        copy["client_request_id"] = json!("0".repeat(32));
    }
    submission(&copy, create)?;
    if !create {
        require(
            j["pair_id"] == i["pair_id"]
                && j["operation"] == i["operation"]
                && j["arm"] == i["arm"],
            "Circuit job differs from exact submitted operation",
        )?
    }
    Ok(())
}
fn trial(t: &Value) -> Result<()> {
    require(
        identifier(text(&t["id"]))
            && identifier(text(&t["candidate_id"]))
            && count(&t["sequence"])
            && count(&t["attempt"])
            && member(
                &t["status"],
                &[
                    "reserved",
                    "not_launched",
                    "completed",
                    "model_limit_violation",
                    "stability_undefined",
                    "native_nonconvergence",
                    "interrupted",
                    "fatal",
                ],
            )
            && t["charged"].is_boolean()
            && t["eligible"].is_boolean()
            && t["feasible"].is_boolean(),
        "Invalid recorded circuit trial",
    )?;
    closed(&t["point"], &NAMES)?;
    for n in NAMES {
        finite(&t["point"][n])?;
    }
    require(
        (t["charged"] == true) == !t["charged_index"].is_null()
            && (t["charged_index"].is_null() || count(&t["charged_index"]))
            && (t["eligible"] == true) == (t["status"] == "completed")
            && (t["feasible"] != true || t["eligible"] == true),
        "Trial eligibility or charge disagrees",
    )?;
    let m = &t["metrics"];
    if !m.is_null() {
        for n in [
            "min_band_gain_dB",
            "worst_s11_dB",
            "worst_s22_dB",
            "Pdc_W",
            "worst_normalized_violation",
        ] {
            finite(&m[n])?;
        }
        for n in [
            "min_mu_band",
            "min_mu_prime_band",
            "min_mu_guard",
            "min_mu_prime_guard",
        ] {
            require(
                null_num(&m[n]),
                "Undefined stability metric must remain null",
            )?
        }
        require(
            m["stability_defined"].is_boolean()
                && finite(&m["Pdc_W"])? >= 0.
                && finite(&m["worst_normalized_violation"])? >= 0.,
            "Invalid metrics",
        )?;
    }
    if t["eligible"] == true {
        require(
            !m.is_null() && m["stability_defined"] == true,
            "Eligible trial lacks defined metrics",
        )?
    }
    if t["feasible"] == true {
        require(
            finite(&m["worst_normalized_violation"])? == 0.,
            "Feasibility differs from measured violations",
        )?
    }
    if member(
        &t["status"],
        &[
            "reserved",
            "not_launched",
            "native_nonconvergence",
            "interrupted",
            "fatal",
        ],
    ) {
        require(m.is_null(), "Incomplete attempt cannot publish metrics")?
    }
    Ok(())
}
fn arm_report(r: &Value, j: &Value) -> Result<()> {
    require(
        r["schema"] == "metahz.rfic-circuit-t1-arm-report/1"
            && r["pair_id"] == j["pair_id"]
            && r["campaign_id"] == j["campaign_id"]
            && r["arm"] == j["arm"]
            && member(&r["status"], &ARM_STATUSES),
        "Arm report owner differs",
    )?;
    inputs(&r["inputs"], text(&j["arm"]), text(&j["pair_id"]))?;
    usage(&r["usage"])?;
    let trials = array(&r["trials"], 200)?;
    let mut ids = BTreeSet::new();
    let mut charged = 0;
    for t in trials {
        trial(t)?;
        require(ids.insert(text(&t["id"])), "Duplicate trial identity")?;
        if let Some(i) = t["charged_index"].as_u64() {
            require(
                i > charged && Some(i) <= r["usage"]["charged_native_attempts"].as_u64(),
                "Charged trial order differs",
            )?;
            charged = i;
        }
    }
    for k in ["best_trial_id", "baseline_trial_id"] {
        require(
            r[k].is_null() || ids.contains(text(&r[k])),
            "Report references missing trial",
        )?
    }
    if let Some(best) = trials.iter().find(|t| t["id"] == r["best_trial_id"]) {
        require(best["eligible"] == true, "Best trial is ineligible")?
    }
    require(
        r["feasible_found"] == json!(trials.iter().any(|t| t["feasible"] == true)),
        "Feasibility summary differs",
    )?;
    for round in array(&r["rounds"], 16)? {
        for id in array(&round["trial_ids"], 64)? {
            require(ids.contains(text(id)), "Round references another arm trial")?
        }
        for proposal in array(&round["proposals"], 3)? {
            require(
                member(&proposal["source"], &["model", "deterministic"])
                    && (proposal["start_trial_id"].is_null()
                        || ids.contains(text(&proposal["start_trial_id"]))),
                "Plan source differs",
            )?;
            if j["arm"] == "control" {
                require(
                    proposal["source"] == "deterministic" && proposal["model_request"].is_null(),
                    "Control arm cannot have a model request",
                )?
            }
        }
    }
    if j["arm"] == "control" {
        require(
            r["usage"]["model_requests"] == 0 && r["usage"]["live_model_rounds"] == 0,
            "Control model accounting differs",
        )?
    }
    for (i, row) in array(&r["curve"], 64)?.iter().enumerate() {
        require(
            row["attempt"] == i + 1
                && (row["incumbent_trial_id"].is_null()
                    || ids.contains(text(&row["incumbent_trial_id"]))),
            "Invalid incumbent curve",
        )?
    }
    strings(&r["scope"])?;
    strings(&r["blockers"])
}
fn comparison(r: &Value, pair: &Value) -> Result<()> {
    require(
        r["schema"] == "metahz.rfic-circuit-t1-comparison-report/1"
            && r["pair_id"] == *pair
            && member(&r["status"], &["completed", "partial"]),
        "Comparison identity differs",
    )?;
    let end = &r["primary_endpoint"];
    require(
        end["evaluable"].is_boolean()
            && member(
                &end["verdict"],
                &["ado_better", "control_better", "tie", "not_evaluable"],
            )
            && (end["evaluable"] == true) == (end["verdict"] != "not_evaluable"),
        "Comparison verdict is not admitted",
    )?;
    let gates = array(&end["gates"], 32)?;
    for g in gates {
        require(
            bounded(&g["label"], 200) && g["passed"].is_boolean(),
            "Invalid comparison gate",
        )?
    }
    if end["evaluable"] == true {
        require(
            r["status"] == "completed"
                && gates.len() == 11
                && gates.iter().all(|g| g["passed"] == true)
                && r["verification"]["status"] == "completed",
            "All original gates and independent verification required for a verdict",
        )?
    }
    closed(&r["arms"], &["ado", "control"])?;
    for arm in ["ado", "control"] {
        let a = &r["arms"][arm];
        require(
            campaign(&a["campaign_id"], arm, text(pair)) && member(&a["status"], &ARM_STATUSES),
            "Comparison arm differs",
        )?;
        usage(&a["usage"])?;
        if !a["best"].is_null() {
            trial(&a["best"])?;
            require(
                a["best"]["eligible"] == true,
                "Comparison best point is ineligible",
            )?
        }
    }
    for c in array(&r["verification"]["checks"], 32)? {
        require(
            bounded(&c["label"], 200)
                && bounded(&c["detail"], 4000)
                && (c["passed"].is_null() || c["passed"].is_boolean()),
            "Invalid independent verification check",
        )?
    }
    strings(&r["scope"])?;
    strings(&r["claims"])
}
pub fn record(v: &Value) -> Result<()> {
    let j = &v["job"];
    job(j)?;
    require(
        v["schema"] == "metahz.rfic-circuit-t1-job-record/1"
            && v["final"] == true
            && v["outcome"] == j["status"]
            && !super::active(j)
            && stamp(&v["reported_at"]),
        "Circuit record is not bound to its terminal job",
    )?;
    let r = &v["report"];
    require(r["pair_id"] == j["pair_id"], "Circuit report pair differs")?;
    match text(&j["operation"]) {
        "run" | "status" => arm_report(r, j),
        "compare" => comparison(r, &j["pair_id"]),
        "smoke" => {
            require(
                r["schema"] == "metahz.rfic-circuit-t1-smoke-report/1",
                "Invalid pilot report",
            )?;
            for t in array(&r["trials"], 3)? {
                trial(t)?
            }
            Ok(())
        }
        "reconcile" => {
            require(
                r["schema"] == "metahz.rfic-circuit-t1-reconcile-report/1"
                    && r["campaign_id"] == j["campaign_id"]
                    && r["arm"] == j["arm"]
                    && bounded(&r["reason"], 500),
                "Reconciliation owner differs",
            )?;
            for row in array(&r["resolutions"], 64)? {
                require(
                    identifier(text(&row["trial_id"])) && bounded(&row["resolution"], 64),
                    "Invalid reconciliation receipt",
                )?
            }
            Ok(())
        }
        "init" => {
            require(
                r["schema"] == "metahz.rfic-circuit-t1-pair-init/1",
                "Invalid pair initialization report",
            )?;
            for arm in ["ado", "control"] {
                inputs(&r["arms"][arm]["campaign"], arm, text(&j["pair_id"]))?
            }
            Ok(())
        }
        _ => Err("Unknown circuit report".into()),
    }
}
