//! Original closed trial, batch and paired-endpoint records; no file or process work.
use super::{metrics, protocol::*};
use crate::Result;
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const FIDELITY: &str = "T1_compact_circuit";
pub const MEASURED: &[&str] = &["completed", "model_limit_violation", "stability_undefined"];
const PLANS: &[&str] = &["model_proposal", "deterministic_control", "fixed_protocol"];
const BASE: &[&str] = &[
    "schema",
    "id",
    "campaign_id",
    "arm",
    "candidate_id",
    "sequence",
    "attempt",
    "status",
    "indices",
    "point",
    "point_key",
    "run_directory",
    "attribution",
    "fidelity_tier",
    "reserved_at",
    "search_incumbent_trial_id",
    "purpose",
];
const TERMINAL: &[&str] = &[
    "finished_at",
    "charged",
    "native",
    "dc",
    "metrics",
    "S",
    "frequencies_Hz",
    "eligible",
    "feasible",
    "rank",
    "error",
    "recovered_from_retained",
];
fn member(v: &Value, values: &[&str]) -> bool {
    v.as_str().is_some_and(|v| values.contains(&v))
}
fn prefix(v: &Value, smoke: bool) -> Result<&'static str> {
    match text(v)? {
        "ado" => Ok("t1ado_"),
        "control" => Ok("t1ctl_"),
        "smoke" if smoke => Ok("t1smk_"),
        _ => Err("Unsupported journal arm".into()),
    }
}
fn own_id(v: &Value, prefix: &str) -> Result<()> {
    let s = text(v)?;
    if !identifier(s) || !s.starts_with(prefix) {
        return Err("Identity belongs to a different journal arm".into());
    }
    Ok(())
}
/// JSON equality with Python's numeric int/float comparison, never bool substitution.
fn numeric_equal(a: &Value, b: &Value) -> bool {
    crate::same_data(a, b)
}
pub fn trial(v: &Value) -> Result<()> {
    let status = text(&v["status"])?;
    if ![
        "reserved",
        "not_launched",
        "completed",
        "model_limit_violation",
        "stability_undefined",
        "native_nonconvergence",
        "interrupted",
        "fatal",
    ]
    .contains(&status)
    {
        return Err("Unsupported trial status".into());
    }
    let mut keys = BASE.to_vec();
    if status != "reserved" {
        keys.extend_from_slice(TERMINAL);
    }
    for k in ["revision", "updated_at"] {
        if v.get(k).is_some() {
            keys.push(k);
        }
    }
    closed(v, &keys)?;
    if v["schema"] != "metahz.rfic-circuit-t1-trial/1" || v["fidelity_tier"] != FIDELITY {
        return Err("Trial schema or fidelity differs".into());
    }
    let p = prefix(&v["arm"], true)?;
    for k in ["campaign_id", "candidate_id"] {
        own_id(&v[k], p)?;
    }
    let id = trial_id(
        text(&v["candidate_id"])?,
        positive(&v["sequence"], 99)?,
        positive(&v["attempt"], 99)?,
    )?;
    if v["id"] != id
        || v["run_directory"] != format!("trials/{id}")
        || v["point_key"] != point_key(&v["indices"])?
        || !numeric_equal(&v["point"], &point(&v["indices"])?)
    {
        return Err("Trial identity, directory or lattice point binding differs".into());
    }
    let a = &v["attribution"];
    closed(a, &["plan", "point", "model_execution_id"])?;
    if !member(&a["plan"], PLANS)
        || !member(&a["point"], &["optimizer_refinement", "fixed_protocol"])
        || (!a["model_execution_id"].is_null()) != (a["plan"] == "model_proposal")
        || !a["model_execution_id"].is_null() && !a["model_execution_id"].is_string()
    {
        return Err(
            "Trial attribution must retain plan, point and model execution ownership".into(),
        );
    }
    if !member(&v["purpose"], &["fixed_point", "search", "smoke"])
        || !v["reserved_at"].is_string()
        || !v["search_incumbent_trial_id"].is_null()
            && !text(&v["search_incumbent_trial_id"])?.starts_with(p)
    {
        return Err("Trial purpose, time or same-arm incumbent is invalid".into());
    }
    if status == "reserved" {
        return Ok(());
    }
    for k in ["charged", "eligible", "feasible", "recovered_from_retained"] {
        if !v[k].is_boolean() {
            return Err(format!("Trial {k} requires a boolean"));
        }
    }
    let eligible = v["eligible"] == true;
    let charged = v["charged"] == true;
    if !v["finished_at"].is_string()
        || eligible != (status == "completed")
        || v["feasible"] == true && !eligible
        || v["rank"].is_null() == eligible
    {
        return Err("Only completed eligible trials carry ranks and feasibility".into());
    }
    if MEASURED.contains(&status) {
        if !charged || !v["dc"].is_object() || !v["native"].is_object() || !v["error"].is_null() {
            return Err(
                "Measured trial requires charge, DC point, native receipt and no error".into(),
            );
        }
        metrics::network(&v["S"])?;
        if !numeric_equal(&v["frequencies_Hz"], &json!(FREQUENCIES)) {
            return Err("Trial frequency roster differs".into());
        }
        let m = metrics::recheck(&v["metrics"])?;
        if !metrics::close(finite(&v["dc"]["Pdc_total_W"])?, finite(&m["Pdc_W"])?)
            || metrics::classify(&v["dc"]["model_limit_violations"], &m)? != status
        {
            return Err("Trial status or DC power differs from its measurements".into());
        }
        if eligible
            && (!numeric_equal(&v["rank"], &metrics::rank(&m)?) || v["feasible"] != m["feasible"])
        {
            return Err("Trial rank or feasibility differs from its metrics".into());
        }
    } else {
        if ["dc", "metrics", "S", "frequencies_Hz", "rank"]
            .iter()
            .any(|k| !v[*k].is_null())
        {
            return Err("Unmeasured attempt cannot carry measurements or a rank".into());
        }
        closed(&v["error"], &["type", "message"])?;
        if status == "not_launched" && charged
            || ["interrupted", "native_nonconvergence"].contains(&status) && !charged
            || charged != v["native"].is_object()
            || !charged && !v["native"].is_null()
        {
            return Err("Trial status and native charge differ".into());
        }
    }
    Ok(())
}
/// The worker additionally recomputes all metrics from its complete stored network.
pub fn checked_trial(v: &Value) -> Result<()> {
    trial(v)?;
    if MEASURED.contains(&text(&v["status"])?) {
        let actual = metrics::from_network(
            &metrics::network(&v["S"])?,
            finite(&v["dc"]["Pdc_total_W"])?,
        )?;
        if actual != v["metrics"] {
            return Err("Stored metrics differ from exact native-network replay".into());
        }
    }
    Ok(())
}
pub const BATCH_KEYS: &[&str] = &[
    "schema",
    "id",
    "candidate_id",
    "campaign_id",
    "arm",
    "status",
    "eligible",
    "metrics",
    "trial_ids",
    "charged_attempts",
    "result_trials",
    "cache_hits",
    "skip_bounds",
    "interrupted_attempts",
    "not_launched_attempts",
    "nonconvergent_attempts",
    "attempt_cap",
    "unspent_attempts",
    "incumbent_before",
    "incumbent_after",
    "compass",
    "attribution",
    "fidelity_tier",
];
pub fn batch(v: &Value) -> Result<()> {
    closed(v, BATCH_KEYS)?;
    if v["schema"] != "metahz.rfic-circuit-t1-batch-evaluation/1"
        || !member(
            &v["status"],
            &[
                "completed_feasible",
                "completed_infeasible",
                "no_eligible_trial",
            ],
        )
        || v["fidelity_tier"] != FIDELITY
    {
        return Err("Batch schema, status or fidelity differs".into());
    }
    let p = prefix(&v["arm"], false)?;
    own_id(&v["candidate_id"], p)?;
    own_id(&v["campaign_id"], p)?;
    let candidate = text(&v["candidate_id"])?;
    if v["id"] != format!("{candidate}_batch") {
        return Err("Batch does not bind its candidate".into());
    }
    let trials = v["trial_ids"].as_array().ok_or("Trial list required")?;
    let unique = trials.iter().map(text).collect::<Result<BTreeSet<_>>>()?;
    if unique.len() != trials.len()
        || unique
            .iter()
            .any(|id| !id.starts_with(&format!("{candidate}_t")))
    {
        return Err("Batch trials must be unique and belong to this candidate".into());
    }
    let count = |k: &str| {
        v[k].as_u64()
            .ok_or_else(|| format!("Batch {k} requires a nonnegative integer"))
    };
    for k in [
        "charged_attempts",
        "result_trials",
        "cache_hits",
        "skip_bounds",
        "interrupted_attempts",
        "not_launched_attempts",
        "nonconvergent_attempts",
        "attempt_cap",
        "unspent_attempts",
    ] {
        count(k)?;
    }
    let m = &v["metrics"];
    closed(m, &["feasible", "best_trial_id", "rank", "summary"])?;
    let eligible = v["status"] != "no_eligible_trial";
    if v["eligible"] != json!(eligible)
        || eligible == m["best_trial_id"].is_null()
        || m["feasible"] != json!(v["status"] == "completed_feasible")
    {
        return Err("Batch eligibility and status must follow its bound best trial".into());
    }
    if eligible {
        if !trials.contains(&m["best_trial_id"]) {
            return Err("Batch best trial belongs elsewhere".into());
        }
        let r = m["rank"]
            .as_array()
            .filter(|r| r.len() == 5)
            .ok_or("Five-element finite rank required")?;
        for n in r {
            finite(n)?;
        }
        if finite(&r[0])? != if m["feasible"] == true { 0. } else { 1. } {
            return Err("Rank feasibility differs".into());
        }
    } else if !m["rank"].is_null() || !m["summary"].is_null() {
        return Err("Ineligible batch carries no rank or summary".into());
    }
    let (charged, cap, unspent) = (
        count("charged_attempts")?,
        count("attempt_cap")?,
        count("unspent_attempts")?,
    );
    if count("nonconvergent_attempts")? > count("result_trials")?
        || count("result_trials")?.checked_add(count("interrupted_attempts")?) != Some(charged)
        || charged.checked_add(count("not_launched_attempts")?) != Some(trials.len() as u64)
    {
        return Err("Batch charge and result accounting differs".into());
    }
    let c = &v["compass"];
    if c.is_null() {
        if cap != charged || unspent != 0 || charged < 1 || !v["incumbent_before"].is_null() {
            return Err("Fixed batch must spend exactly its charged attempts".into());
        }
    } else {
        let termination = text(&c["termination"])?;
        if !(1..=6).contains(&cap)
            || !["budget", "converged", "exhausted"].contains(&termination)
            || termination == "budget" && (charged != cap || unspent != 0)
            || termination != "budget" && charged.checked_add(unspent) != Some(cap)
        {
            return Err("Search cap, termination and unspent attempts differ".into());
        }
    }
    if !member(&v["attribution"]["plan"], PLANS)
        || v["attribution"]["point"]
            != if c.is_null() {
                "fixed_protocol"
            } else {
                "optimizer_refinement"
            }
    {
        return Err("Batch plan or point attribution differs".into());
    }
    Ok(())
}
pub const GATES: &[&str] = &[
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
pub fn comparison(v: &Value) -> Result<()> {
    closed(
        v,
        &[
            "schema",
            "status",
            "pair_id",
            "created_at",
            "arms",
            "protocol",
            "curve",
            "primary_endpoint",
            "diagnostics",
            "tolerances",
            "replays",
            "final_verification",
            "claims",
            "scope",
        ],
    )?;
    if v["schema"] != "metahz.rfic-circuit-t1-comparison/1"
        || !member(&v["status"], &["completed", "partial"])
        || v["claims"]["physical_qualification"] != "not_started"
        || v["claims"]["agent_benefit"] != "not_claimed_single_pair"
    {
        return Err(
            "Comparison cannot claim physical qualification or general agent benefit".into(),
        );
    }
    let e = &v["primary_endpoint"];
    let g = &e["gates"];
    closed(g, GATES)?;
    if GATES.iter().any(|k| !g[*k].is_boolean()) {
        return Err("Every comparison gate requires a boolean".into());
    }
    let failed = GATES.iter().filter(|k| g[**k] != true).collect::<Vec<_>>();
    let okay = failed.is_empty();
    if e["evaluable"] != json!(okay)
        || e["failed_gates"] != json!(failed)
        || (e["verdict"] == "not_evaluable") == okay
        || (v["status"] == "completed") != okay
        || v["claims"]["t1_conditional_result"] != e["verdict"]
    {
        return Err(
            "Comparison verdict must follow all fairness, replay and final-verification gates"
                .into(),
        );
    }
    Ok(())
}
