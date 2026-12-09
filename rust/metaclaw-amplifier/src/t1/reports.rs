//! Original path-free desktop projections. Counts and ranking are derived from
//! each arm's own complete trial/execution inventory, never another workspace.
use super::{campaign, protocol::*, records};
use crate::Result;
use metaclaw_ado::lattice;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub const SCOPE: &str = "Conditional compact-circuit screen: unchanged npn13G2 Nx=10 compact model with ideal bias tees, numerical return/substrate fixtures and fixed matching losses from Q=13 at 60 GHz. Not layout, extracted passives, fields, large-signal behavior or fabricated-device performance.";
const METRICS: &[&str] = &[
    "min_band_gain_dB",
    "worst_s11_dB",
    "worst_s22_dB",
    "min_mu_band",
    "min_mu_prime_band",
    "min_mu_guard",
    "min_mu_prime_guard",
    "Pdc_W",
    "worst_normalized_violation",
    "stability_defined",
];
const TARGETS: &[&str] = &[
    "gain_min_dB",
    "s11_max_dB",
    "s22_max_dB",
    "mu_min",
    "mu_prime_min",
    "dc_power_max_W",
];
fn object_fields(v: &Value, names: &[&str]) -> Value {
    Value::Object(names.iter().map(|k| ((*k).into(), v[k].clone())).collect())
}
fn fixture(c: &Value) -> Result<Value> {
    let mut controls = vec![];
    for x in c["controls"].as_array().ok_or("Missing controls")? {
        let mut v = object_fields(x, &["name", "unit"]);
        for key in ["minimum", "maximum", "step", "baseline"] {
            v[key] = json!(finite(&x[key])? / finite(&x["scale"])?);
        }
        controls.push(v);
    }
    Ok(
        json!({"contract_revision":c["contract_revision"],"topology_id":c["study"]["topology_id"],"device":object_fields(&c["study"]["device"],&["model","Nx","temperature_C","self_heating"]),"passive_q":object_fields(&c["model_boundary"]["passive_q"],&["value","reference_frequency_Hz"]),"fixtures":c["model_boundary"]["fixed_fixtures"],"band_Hz":c["frequencies"]["band_Hz"],"guard_Hz":c["frequencies"]["guard_Hz"],"controls":controls,"targets":object_fields(&c["targets"]["spec"],TARGETS),"stability_scope":STABILITY_SCOPE}),
    )
}
pub fn catalog() -> Result<Value> {
    let c = frozen("ado", 120)?;
    let mut v = fixture(&c)?;
    v["default_model"] = json!("gemma4:e4b");
    v["budget"] = json!({"native_attempts":38,"model_requests":18,"rounds":6,"attempts_per_round":6,"per_trial_timeout_seconds":120,"model_timeout_seconds":90,"wall_clock_seconds":10800,"smoke_attempts":3,"verification_attempts":10});
    Ok(v)
}
pub fn inputs(c: &Value) -> Result<Value> {
    campaign::validate(c)?;
    let mut v = fixture(c)?;
    for key in ["id", "arm", "pair_id", "created_at"] {
        v[key] = c[key].clone();
    }
    v["budget"] = json!({"native_attempts":c["native"]["attempt_limit"],"model_requests":c["allocation"]["families"].get("model").unwrap_or(&json!(0)),"rounds":c["search"]["maximum_rounds"],"attempts_per_round":c["search"]["attempts_per_round"],"per_trial_timeout_seconds":c["native"]["per_trial_timeout_seconds"],"model_timeout_seconds":c["planner"].get("timeout_seconds").unwrap_or(&json!(0)),"wall_clock_seconds":c["limits"]["wall_clock_seconds"]});
    v["planner"] = object_fields(&c["planner"], &["kind", "model", "schedule"]);
    Ok(v)
}
fn error_text(v: &Value) -> Value {
    if v.is_null() {
        Value::Null
    } else if v.is_object() {
        json!(
            format!(
                "{}: {}",
                v["type"].as_str().unwrap_or("Error"),
                v["message"].as_str().unwrap_or("")
            )
            .chars()
            .take(4000)
            .collect::<String>()
        )
    } else {
        json!(
            v.as_str()
                .unwrap_or("")
                .chars()
                .take(4000)
                .collect::<String>()
        )
    }
}
pub fn trial(t: &Value, charged_index: Option<usize>, round: Option<u64>) -> Result<Value> {
    records::checked_trial(t)?;
    let measured = records::MEASURED.contains(&text(&t["status"])?);
    let cid = text(&t["candidate_id"])?;
    let purpose = if cid.ends_with("_b00") {
        "baseline"
    } else if cid.ends_with("_p00") {
        "perturbation"
    } else if cid.rsplit('_').next().is_some_and(|s| {
        s.len() == 3 && s.starts_with('s') && s[1..].bytes().all(|b| b.is_ascii_digit())
    }) {
        "pilot"
    } else {
        "search"
    };
    let dc = &t["dc"];
    Ok(
        json!({"id":t["id"],"candidate_id":cid,"round":round.filter(|n|*n>0),"purpose":purpose,"sequence":t["sequence"],"attempt":t["attempt"],"status":t["status"],"charged":charged_index.is_some(),"charged_index":charged_index,"point":t["point"],"eligible":t["eligible"]==true,"feasible":t["feasible"]==true,"attribution":{"plan":t["attribution"]["plan"].as_str().unwrap_or("unknown"),"point":t["attribution"]["point"].as_str().unwrap_or("unknown")},"metrics":if measured{object_fields(&t["metrics"],METRICS)}else{Value::Null},"operating_point":if measured{json!({"collector_current_A":dc["collector_current_A"],"junction_temperature_C":dc["junction_temperature_C"],"dc_power_W":dc["Pdc_total_W"]})}else{Value::Null},"error":error_text(&t["error"]),"finished_at":t["finished_at"]}),
    )
}
fn proposal(entry: &Value, arm: &str) -> Value {
    let p = &entry["proposal"];
    let receipt = &entry["receipt"];
    let rejection = &entry["rejection"];
    let control = arm == "control";
    let start = if control { &p["start_state"] } else { p };
    let controls = ["cq_ff", "lq_ph", "vcc_v", "vbias_v"]
        .into_iter()
        .filter(|name| {
            start["controls"]
                .as_array()
                .is_some_and(|a| a.iter().any(|v| v == name))
        })
        .collect::<Vec<_>>();
    let step = if control {
        &start["step"]
    } else {
        &p["initial_step"]
    };
    let ref_id = if control {
        &start["incumbent_ref"]
    } else {
        &p["start_trial_id"]
    };
    json!({"source":if control{"deterministic"}else{"model"},"hypothesis":if control{None}else{p["hypothesis"].as_str().filter(|s|!s.is_empty()&&s.chars().count()<=300)},"controls":controls,"start_trial_id":ref_id.as_str().filter(|s|identifier(s)),"initial_step":step.as_u64().filter(|n|[1,2,4,8].contains(n)),"rejection":rejection.as_str().map(|s|s.chars().take(4000).collect::<String>()),"model_request":if control{Value::Null}else{json!({"execution_id":receipt["execution_id"],"status":receipt["outcome"].as_str().unwrap_or(if rejection.is_null(){"accepted"}else{"rejected"})})}})
}
pub struct Arm<'a> {
    pub campaign: &'a Value,
    pub state: Option<&'a Value>,
    pub trials: &'a [Value],
    pub usage: &'a Value,
    pub terminal: Option<&'a Value>,
    pub deadline: bool,
    pub cancel: bool,
    pub live: bool,
    pub blockers: &'a [String],
    pub at: &'a str,
}
pub fn arm(input: Arm<'_>) -> Result<Value> {
    let Arm {
        campaign: c,
        state,
        trials,
        usage,
        terminal,
        deadline,
        cancel,
        live,
        blockers,
        at,
    } = input;
    campaign::validate(c)?;
    campaign::timestamp(at)?;
    if usage["campaign_id"] != c["id"] || usage["allocation"] != c["allocation"] {
        return Err("Report usage differs from owning campaign".into());
    }
    let empty = json!({"candidates":[],"evaluations":[],"rounds":[],"live_feedback_rounds":0});
    let s = state.unwrap_or(&empty);
    if let Some(s) = state
        && (s["campaign"] != *c || s["id"] != c["id"])
    {
        return Err("Controller report belongs to another campaign".into());
    }
    let candidates = s["candidates"].as_array().ok_or("Missing candidates")?;
    let evaluations = s["evaluations"].as_array().ok_or("Missing evaluations")?;
    let mut by_id = BTreeMap::new();
    for t in trials {
        records::checked_trial(t)?;
        if t["campaign_id"] != c["id"]
            || t["arm"] != c["arm"]
            || by_id.insert(text(&t["id"])?, t).is_some()
        {
            return Err("Foreign or duplicate trial in report".into());
        }
    }
    let executions = usage["executions"].as_array().ok_or("Missing executions")?;
    let order = executions
        .iter()
        .filter(|e| e["family"] == "t1_trial")
        .map(|e| text(&e["case"]))
        .collect::<Result<Vec<_>>>()?;
    if order.iter().copied().collect::<BTreeSet<_>>().len() != order.len() {
        return Err("Duplicate trial execution in report".into());
    }
    let model_requests = executions.iter().filter(|e| e["family"] == "model").count();
    let unclosed = executions
        .iter()
        .filter(|e| ["running", "completion_unknown"].contains(&e["status"].as_str().unwrap_or("")))
        .map(|e| {
            format!(
                "{}:{}",
                e["family"].as_str().unwrap_or(""),
                e["case"].as_str().unwrap_or("")
            )
        })
        .collect::<Vec<_>>();
    let round_of = |cid: &Value| {
        candidates
            .iter()
            .find(|x| x["id"] == *cid)
            .and_then(|x| x["round_index"].as_u64())
            .filter(|n| *n > 0)
    };
    let mut views = vec![];
    let mut curve = vec![];
    let mut best: Option<&Value> = None;
    let mut first_feasible = None;
    for (i, id) in order.iter().enumerate() {
        let t = by_id
            .get(id)
            .copied()
            .ok_or("Execution lacks its reserved trial")?;
        views.push(trial(t, Some(i + 1), round_of(&t["candidate_id"]))?);
        if t["status"] == "completed"
            && (best.is_none()
                || lattice::improves(
                    &serde_json::from_value(t["rank"].clone()).map_err(|e| e.to_string())?,
                    &serde_json::from_value(best.unwrap()["rank"].clone())
                        .map_err(|e| e.to_string())?,
                )?)
        {
            best = Some(t);
        }
        if best.is_some_and(|b| b["feasible"] == true) && first_feasible.is_none() {
            first_feasible = Some(i + 1);
        }
        curve.push(json!({"attempt":i+1,"incumbent_trial_id":best.map(|t|&t["id"])}));
    }
    for t in trials
        .iter()
        .filter(|t| !order.contains(&t["id"].as_str().unwrap_or("")))
    {
        views.push(trial(t, None, round_of(&t["candidate_id"]))?);
    }
    let evaluation = |id: &Value| evaluations.iter().rev().find(|e| e["candidate_id"] == *id);
    let mut rounds = vec![];
    for row in s["rounds"].as_array().ok_or("Missing rounds")? {
        let e = evaluation(&row["candidate_id"]);
        let parent = evaluation(&row["parent_id"]);
        let batch=e.map(|e|json!({"status":e["status"],"best_trial_id":e["metrics"]["best_trial_id"],"charged_attempts":e["charged_attempts"],"cache_hits":e["cache_hits"],"unspent_attempts":e["unspent_attempts"]}));
        rounds.push(json!({"index":row["index"],"parent_trial_id":parent.map(|p|&p["metrics"]["best_trial_id"]),"started_at":row["started_at"],"completed_at":row["completed_at"],"proposals":row["proposals"].as_array().ok_or("Missing proposals")?.iter().map(|p|proposal(p,text(&c["arm"]).unwrap())).collect::<Vec<_>>(),"batch":batch,"trial_ids":e.map(|e|e["trial_ids"].clone()).unwrap_or_else(||json!(trials.iter().filter(|t|t["candidate_id"]==row["candidate_id"]).map(|t|&t["id"]).collect::<Vec<_>>()))}));
    }
    let pending = !s["pending"].is_null();
    let derived = if let Some(t) = terminal {
        text(&t["status"])?
    } else if deadline {
        "deadline_reached"
    } else if !unclosed.is_empty() {
        "blocked"
    } else if state.is_none() {
        "not_started"
    } else if s["status"] == "completed" {
        "completed"
    } else if s["status"] == "cancelled" || pending && cancel {
        "paused"
    } else if pending {
        "interrupted"
    } else {
        match s["status"].as_str().unwrap_or("") {
            "created" => "not_started",
            s => s,
        }
    };
    let status = if live {
        "running"
    } else if !unclosed.is_empty() {
        "blocked"
    } else if derived == "running" {
        "interrupted"
    } else {
        derived
    };
    if ![
        "not_started",
        "running",
        "paused",
        "completed",
        "partial",
        "failed",
        "blocked",
        "deadline_reached",
        "interrupted",
    ]
    .contains(&status)
    {
        return Err("Unsupported report arm status".into());
    }
    let mut details = vec![];
    if let Some(t) = terminal {
        let mut v = format!("{}: {}", text(&t["status"])?, text(&t["reason"])?);
        if let Some(d) = t["detail"].as_str().filter(|s| !s.is_empty()) {
            v.push_str(&format!(" ({d})"));
        }
        details.push(v);
    }
    if let Some(e) = s["error"].as_str().filter(|s| !s.is_empty()) {
        details.push(e.into());
    }
    if let Some(e) = s["exhaustion"]["reason"].as_str() {
        details.push(format!("Search ended normally: {e}"));
    }
    if pending {
        details.push(
            "An unfinished operation is recorded; reconcile explicitly before continuing.".into(),
        );
    }
    if !s["retry_operation"].is_null() {
        details.push(
            "Reconciled: the recorded unfinished operation will be retried by the next run.".into(),
        );
    }
    if !unclosed.is_empty() && !live {
        details.push(format!("Recorded as running without closure ({}); these attempts stay charged and block the arm until the owned process is confirmed stopped.",unclosed.join(", ")));
    }
    let count = s["live_feedback_rounds"]
        .as_u64()
        .ok_or("Missing feedback count")?;
    Ok(
        json!({"schema":"metahz.rfic-circuit-t1-arm-report/1","pair_id":c["pair_id"],"campaign_id":c["id"],"arm":c["arm"],"status":status,"status_detail":if details.is_empty(){None}else{Some(details.join(" · ").chars().take(4000).collect::<String>())},"recorded_at":at,"inputs":inputs(c)?,"usage":{"charged_native_attempts":order.len(),"native_attempt_limit":38,"live_model_rounds":if c["arm"]=="ado"{count}else{0},"model_requests":model_requests,"model_request_limit":c["allocation"]["families"].get("model").unwrap_or(&json!(0))},"completed_rounds":count,"unspent_native_attempts":if derived=="completed"{Some(38usize.checked_sub(order.len()).ok_or("Native usage exceeds allowance")?)}else{None},"baseline_trial_id":evaluation(&s["baseline_id"]).map(|e|&e["metrics"]["best_trial_id"]),"best_trial_id":best.map(|t|&t["id"]),"feasible_found":first_feasible.is_some(),"first_feasible_attempt":first_feasible,"rounds":rounds,"trials":views,"curve":curve,"blockers":blockers.iter().take(64).map(|s|s.chars().take(4000).collect::<String>()).collect::<Vec<_>>(),"scope":[SCOPE,STABILITY_SCOPE]}),
    )
}
