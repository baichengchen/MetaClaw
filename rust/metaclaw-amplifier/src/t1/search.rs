//! Pure original T1 batch driver. Each returned event/reservation must be
//! committed by the runtime before asking for another step or invoking a worker.
use super::{campaign, protocol::*, records};
use crate::{Result, same_data};
use metaclaw_ado::lattice::{self, Cache, Outcome, Point, Rank, State};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
pub const KNOWN: &[&str] = &[
    "completed",
    "model_limit_violation",
    "stability_undefined",
    "native_nonconvergence",
];
fn typed<T: serde::de::DeserializeOwned>(v: &Value) -> Result<T> {
    serde_json::from_value(v.clone()).map_err(|e| e.to_string())
}
fn known(v: &Value) -> bool {
    v["status"].as_str().is_some_and(|s| KNOWN.contains(&s))
}
fn rank(v: &Value) -> Result<Rank> {
    typed(&v["rank"])
}
pub fn candidate_ids(a: &str) -> Result<Vec<String>> {
    let mut out = vec![
        candidate_id(a, "baseline", None)?,
        candidate_id(a, "perturbation", None)?,
    ];
    for r in 1..=6 {
        out.push(candidate_id(a, "round", Some(r))?);
    }
    Ok(out)
}
pub fn fixed(a: &str, kind: &str) -> Result<Value> {
    let f = frozen(a, 120)?;
    let id = candidate_id(a, kind, None)?;
    let (indices, source, parent) = match kind {
        "baseline" => (
            f["baseline_indices"].clone(),
            "physical_baseline",
            Value::Null,
        ),
        "perturbation" => (
            f["perturbation_indices"].clone(),
            "deliberate_geometry_perturbation",
            json!(candidate_id(a, "baseline", None)?),
        ),
        _ => return Err("Fixed candidate must be baseline or perturbation".into()),
    };
    Ok(
        json!({"id":id,"parameters":{"kind":"fixed_point","indices":indices},"plan":null,"proposal_source":source,"attribution":"fixed_protocol","parent_id":parent,"model_execution_id":null,"fidelity_tier":records::FIDELITY,"round_index":0}),
    )
}
struct View<'a> {
    campaign: &'a Value,
    trials: Vec<&'a Value>,
    ids: BTreeMap<&'a str, &'a Value>,
    cache: Cache,
}
impl<'a> View<'a> {
    fn new(c: &'a Value, trials: &'a [Value]) -> Result<Self> {
        campaign::validate(c)?;
        if trials.len() > 10000 {
            return Err("Trial inventory exceeds bounded journal".into());
        }
        let candidates = candidate_ids(text(&c["arm"])?)?;
        let mut ordered = vec![];
        let mut ids = BTreeMap::new();
        for t in trials {
            records::trial(t)?;
            if t["campaign_id"] != c["id"] || t["arm"] != c["arm"] {
                return Err("Cross-arm or cross-campaign trial leakage".into());
            }
            let candidate = text(&t["candidate_id"])?;
            let index = candidates
                .iter()
                .position(|x| x == candidate)
                .ok_or("Unexpected candidate trial")?;
            let id = text(&t["id"])?;
            if ids.insert(id, t).is_some() {
                return Err("Duplicate trial record".into());
            }
            ordered.push((
                index,
                positive(&t["sequence"], 99)?,
                positive(&t["attempt"], 99)?,
                t,
            ));
        }
        ordered.sort_by_key(|(i, s, a, _)| (*i, *s, *a));
        let mut prior = None;
        let mut cache = Cache::new();
        for (i, s, a, t) in &ordered {
            let continuous = match prior {
                None => *s == 1 && *a == 1,
                Some((pi, _, _)) if pi != *i => *s == 1 && *a == 1,
                Some((_, ps, pa)) => *s == ps && *a == pa + 1 || *s == ps + 1 && *a == 1,
            };
            if !continuous {
                return Err("Gap in deterministic trial identity sequence".into());
            }
            prior = Some((*i, *s, *a));
            if known(t) {
                let key = text(&t["point_key"])?;
                if cache
                    .insert(
                        key.into(),
                        Outcome {
                            rank: rank(t)?,
                            reference: Some(text(&t["id"])?.into()),
                        },
                    )
                    .is_some()
                {
                    return Err("Two known outcomes exist for one lattice point".into());
                }
            }
        }
        Ok(Self {
            campaign: c,
            trials: ordered.into_iter().map(|(_, _, _, t)| t).collect(),
            ids,
            cache,
        })
    }
    fn eligible(&self) -> Result<Vec<&'a Value>> {
        let mut out: Vec<&Value> = vec![];
        for t in self
            .trials
            .iter()
            .copied()
            .filter(|t| t["status"] == "completed")
        {
            let mut at = out.len();
            for (i, prior) in out.iter().enumerate() {
                if lattice::improves(&rank(t)?, &rank(prior)?)? {
                    at = i;
                    break;
                }
            }
            out.insert(at, t);
        }
        Ok(out)
    }
    fn batch(&self, cid: &str) -> Vec<&'a Value> {
        self.trials
            .iter()
            .copied()
            .filter(|t| t["candidate_id"] == cid)
            .collect()
    }
    fn bind(&self, cid: &str, events: &[Value]) -> Result<()> {
        if events.len() > 9999 {
            return Err("Search history exceeds event identity bound".into());
        }
        for (i, e) in events.iter().enumerate() {
            if e["schema"] != "metahz.rfic-circuit-t1-search-event/1"
                || e["campaign_id"] != self.campaign["id"]
                || e["candidate_id"] != cid
                || e["id"] != event_id(cid, (i + 1) as u64)?
                || e["seq"] != json!(i + 1)
            {
                return Err("Search event owner, identity or sequence differs".into());
            }
            if !["observe", "cache_hit"].contains(&text(&e["kind"])?) {
                continue;
            }
            let t = self
                .ids
                .get(text(&e["outcome"]["ref"])?)
                .ok_or("Observation names missing own-arm trial")?;
            if !known(t)
                || !same_data(&t["indices"], &e["point"])
                || t["point_key"] != e["point_key"]
                || !same_data(&t["rank"], &e["outcome"]["rank"])
                || e["outcome_status"] != t["status"]
                || self
                    .cache
                    .get(text(&t["point_key"])?)
                    .and_then(|v| v.reference.as_deref())
                    != t["id"].as_str()
                || e["kind"] == "observe" && t["candidate_id"] != cid
            {
                return Err(
                    "Observation differs from its canonical trial, point, rank or owner".into(),
                );
            }
        }
        Ok(())
    }
}
pub fn offered(c: &Value, trials: &[Value]) -> Result<Vec<Value>> {
    Ok(View::new(c, trials)?
        .eligible()?
        .into_iter()
        .take(8)
        .cloned()
        .collect())
}
pub fn event(c: &Value, cid: &str, sequence: u64, e: &Value, state: &State) -> Result<Value> {
    state.validate(&space())?;
    let kind = text(&e["kind"])?;
    let p = e.get("point").cloned().unwrap_or(Value::Null);
    let key = typed::<Point>(&p)
        .ok()
        .filter(|p| space().contains(p))
        .map(|p| space().key(&p))
        .transpose()?;
    Ok(
        json!({"schema":"metahz.rfic-circuit-t1-search-event/1","id":event_id(cid,sequence)?,"campaign_id":c["id"],"candidate_id":cid,"seq":sequence,"kind":kind,"start_state":if kind=="start"{e["start_state"].clone()}else{Value::Null},"point":p,"point_key":key,"outcome":if ["observe","cache_hit"].contains(&kind){e["outcome"].clone()}else{Value::Null},"outcome_status":e["outcome_status"],"step":if kind=="restart"{e["step"].clone()}else{Value::Null},"state_after":state}),
    )
}
fn initial(t: &Value, controls: Vec<String>, step: u32) -> Result<State> {
    State::initial(
        &space(),
        controls,
        typed(&t["indices"])?,
        rank(t)?,
        step,
        Some(text(&t["id"])?.into()),
    )
}
pub fn control_proposal(
    c: &Value,
    trials: &[Value],
    round: u64,
    previous: &[Value],
) -> Result<Option<Value>> {
    let view = View::new(c, trials)?;
    if c["arm"] != "control" || !(1..=6).contains(&round) {
        return Err("Control round requires the control journal".into());
    }
    let start = control_state(&view, round, previous)?;
    Ok(lattice::dry_run(&space(),&start,&view.cache,Some(8))?.map(|key|json!({"schedule":"compass4d_persistent_restart8_v1","start_state":start,"first_new_point_key":key})))
}
fn control_state(view: &View<'_>, round: u64, previous: &[Value]) -> Result<State> {
    if round == 1 {
        if !previous.is_empty() {
            return Err("First control round cannot inherit a prior history".into());
        }
        let base = candidate_id("control", "baseline", None)?;
        let trial = view
            .batch(&base)
            .into_iter()
            .find(|t| t["status"] == "completed")
            .ok_or("Control requires an eligible native baseline")?;
        initial(trial, NAMES.map(String::from).to_vec(), 8)
    } else {
        view.bind(
            &candidate_id("control", "round", Some(round - 1))?,
            previous,
        )?;
        lattice::replay(&space(), previous)
    }
}
pub fn compile_control(
    c: &Value,
    trials: &[Value],
    parent: &str,
    round: u64,
    previous: &[Value],
    proposal: &Value,
) -> Result<Value> {
    let expected =
        control_proposal(c, trials, round, previous)?.ok_or("Control schedule exhausted")?;
    if !same_data(proposal, &expected) {
        return Err("Control proposal differs from persistent schedule".into());
    }
    Ok(
        json!({"id":candidate_id("control","round",Some(round))?,"parameters":expected,"plan":null,"proposal_source":"deterministic_control","attribution":"deterministic_control","parent_id":parent,"model_execution_id":null,"fidelity_tier":records::FIDELITY,"round_index":round}),
    )
}
/// The runtime additionally binds this exact reply to its charged model request.
pub fn compile_model(
    c: &Value,
    trials: &[Value],
    parent: &str,
    round: u64,
    execution: &str,
    proposal: &Value,
) -> Result<Value> {
    let view = View::new(c, trials)?;
    if c["arm"] != "ado"
        || !(1..=6).contains(&round)
        || execution.is_empty()
        || execution.len() > 128
    {
        return Err("Model plan owner or round is invalid".into());
    }
    let offered = view
        .eligible()?
        .into_iter()
        .take(8)
        .map(|t| text(&t["id"]).map(str::to_string))
        .collect::<Result<Vec<_>>>()?;
    let plan = parse_plan(proposal, parent, &offered)?;
    let t = view.ids[text(&plan["start_trial_id"])?];
    let start = initial(
        t,
        typed(&plan["controls"])?,
        positive(&plan["initial_step"], 8)? as u32,
    )?;
    let key = lattice::dry_run(&space(), &start, &view.cache, None)?
        .ok_or("Model plan exhausted: all reachable moves are already known")?;
    Ok(
        json!({"id":candidate_id("ado","round",Some(round))?,"parameters":{"controls":plan["controls"],"start_trial_id":plan["start_trial_id"],"initial_step":plan["initial_step"],"first_new_point_key":key},"plan":plan,"proposal_source":"live_ADO","attribution":"model_proposal","parent_id":parent,"model_execution_id":execution,"fidelity_tier":records::FIDELITY,"round_index":round}),
    )
}
fn start(view: &View<'_>, candidate: &Value, previous: &[Value]) -> Result<State> {
    let round = positive(&candidate["round_index"], 6)?;
    if candidate["id"] != candidate_id(text(&view.campaign["arm"])?, "round", Some(round))? {
        return Err("Candidate does not bind its round".into());
    }
    if view.campaign["arm"] == "control" {
        let expected = control_state(view, round, previous)?;
        // first_new_point_key was evaluated during this batch; only start state is persistent.
        let s = typed::<State>(&candidate["parameters"]["start_state"])?;
        if !same_data(&json!(s), &json!(expected)) {
            return Err("Control start differs from previous round final state".into());
        }
        Ok(s)
    } else {
        let plan = &candidate["plan"];
        let t = view
            .ids
            .get(text(&plan["start_trial_id"])?)
            .ok_or("Model plan start is missing")?;
        if t["status"] != "completed" {
            return Err("Plan start is not an eligible own-arm trial".into());
        }
        initial(
            t,
            typed(&plan["controls"])?,
            positive(&plan["initial_step"], 8)? as u32,
        )
    }
}
pub fn reserve(
    c: &Value,
    candidate: &Value,
    indices: &Value,
    sequence: u64,
    attempt: u64,
    incumbent: Option<&str>,
    at: &str,
) -> Result<Value> {
    let cid = text(&candidate["id"])?;
    let id = trial_id(cid, sequence, attempt)?;
    let fixed = candidate["parameters"]["kind"] == "fixed_point";
    let v = json!({"schema":"metahz.rfic-circuit-t1-trial/1","id":id,"campaign_id":c["id"],"arm":c["arm"],"candidate_id":cid,"sequence":sequence,"attempt":attempt,"status":"reserved","indices":indices,"point":point(indices)?,"point_key":point_key(indices)?,"run_directory":format!("trials/{id}"),"attribution":{"plan":candidate["attribution"],"point":if fixed{"fixed_protocol"}else{"optimizer_refinement"},"model_execution_id":candidate["model_execution_id"]},"fidelity_tier":records::FIDELITY,"reserved_at":at,"search_incumbent_trial_id":incumbent,"purpose":if fixed{"fixed_point"}else{"search"}});
    records::trial(&v)?;
    Ok(v)
}
/// `charged_*` are independently read from durable ledger executions, including
/// failed/interrupted invocations. Uncertain reservations return Resolve first.
pub fn next(
    c: &Value,
    candidate: &Value,
    trials: &[Value],
    events: &[Value],
    previous: &[Value],
    charged_arm: u64,
    charged_batch: u64,
) -> Result<Value> {
    let view = View::new(c, trials)?;
    let cid = text(&candidate["id"])?;
    let batch = view.batch(cid);
    if candidate["fidelity_tier"] != records::FIDELITY
        || !candidate_ids(text(&c["arm"])?)?.contains(&cid.into())
    {
        return Err("Unknown T1 candidate owner".into());
    }
    if let Some(t) = batch.iter().find(|t| t["status"] == "reserved") {
        return Ok(json!({"kind":"resolve","trial_id":t["id"]}));
    }
    if batch.iter().any(|t| t["status"] == "fatal") {
        return Err("Fatal attempt cannot be retried".into());
    }
    let counted_arm = view.trials.iter().filter(|t| t["charged"] == true).count() as u64;
    let counted_batch = batch.iter().filter(|t| t["charged"] == true).count() as u64;
    if charged_arm != counted_arm
        || charged_batch != counted_batch
        || charged_arm > 38
        || charged_batch > charged_arm
    {
        return Err("Native ledger and closed trial charges disagree".into());
    }
    let known_order = view.trials.iter().filter(|t| known(t)).collect::<Vec<_>>();
    if known_order.len() >= 3
        && known_order[known_order.len() - 3..]
            .iter()
            .all(|t| t["status"] == "native_nonconvergence")
    {
        return Err("Three consecutive nonconvergences: native setup treated as broken".into());
    }
    if candidate["parameters"]["kind"] == "fixed_point" {
        let kind = if cid == candidate_id(text(&c["arm"])?, "baseline", None)? {
            "baseline"
        } else {
            "perturbation"
        };
        if !same_data(candidate, &fixed(text(&c["arm"])?, kind)?) {
            return Err("Fixed candidate differs from frozen baseline/perturbation".into());
        }
        if !events.is_empty() {
            return Err("Fixed point cannot carry search events".into());
        }
        if batch.iter().any(|t| known(t)) {
            return Ok(
                json!({"kind":"finished","termination":"fixed_point","start_state":null,"state":null,"attempt_cap":charged_batch.max(1)}),
            );
        }
        if charged_arm >= 38 {
            return Err("Native allowance exhausted before fixed protocol".into());
        }
        return Ok(
            json!({"kind":"launch","indices":candidate["parameters"]["indices"],"sequence":1,"attempt":batch.len()+1,"incumbent_ref":null}),
        );
    }
    let derived = start(&view, candidate, previous)?;
    if events.is_empty() {
        return Ok(
            json!({"kind":"commit_event","event":event(c,cid,1,&json!({"kind":"start","start_state":derived}),&derived)?}),
        );
    }
    view.bind(cid, events)?;
    if !same_data(&events[0]["start_state"], &json!(derived)) {
        return Err("Search start differs from persisted candidate plan".into());
    }
    let state = lattice::replay(&space(), events)?;
    let observed = events
        .iter()
        .filter(|e| e["kind"] == "observe")
        .map(|e| text(&e["outcome"]["ref"]))
        .collect::<Result<BTreeSet<_>>>()?;
    let missing = batch
        .iter()
        .copied()
        .filter(|t| known(t) && !observed.contains(text(&t["id"]).unwrap_or("")))
        .collect::<Vec<_>>();
    if missing.len() > 1 {
        return Err("Several terminal trials lack search observations".into());
    }
    if let Some(t) = missing.first() {
        let e = json!({"kind":"observe","point":t["indices"],"outcome":{"rank":t["rank"],"ref":t["id"]},"outcome_status":t["status"]});
        let next = state.step(&space(), &e)?;
        return Ok(
            json!({"kind":"commit_event","event":event(c,cid,(events.len()+1)as u64,&e,&next)?}),
        );
    }
    let restarted = events
        .iter()
        .rev()
        .find(|e| ["observe", "start", "restart"].contains(&e["kind"].as_str().unwrap_or("")))
        .is_some_and(|e| e["kind"] == "restart");
    let advance = lattice::advance(
        &space(),
        &state,
        &view.cache,
        if c["arm"] == "control" { Some(8) } else { None },
        restarted,
        100_000,
    )?;
    if let Some(e) = advance.events.first() {
        let mut e = e.clone();
        if e["kind"] == "cache_hit" {
            e["outcome_status"] = view.ids[text(&e["outcome"]["ref"])?]["status"].clone();
        }
        let next = state.step(&space(), &e)?;
        return Ok(
            json!({"kind":"commit_event","event":event(c,cid,(events.len()+1)as u64,&e,&next)?}),
        );
    }
    let cap = 6.min(38 - (charged_arm - charged_batch));
    let termination = if advance.action.is_none() {
        Some(if c["arm"] == "control" {
            "exhausted"
        } else {
            "converged"
        })
    } else if charged_batch >= cap {
        Some("budget")
    } else {
        None
    };
    if let Some(termination) = termination {
        return Ok(
            json!({"kind":"finished","termination":termination,"start_state":derived,"state":state,"attempt_cap":cap}),
        );
    }
    let action = advance.action.ok_or("Missing deterministic next move")?;
    let (sequence, attempt) = if let Some(t) = batch.last() {
        if ["interrupted", "not_launched"].contains(&text(&t["status"])?) {
            if !same_data(&t["indices"], &action["point"]) {
                return Err("Unresolved attempt differs from deterministic next move".into());
            }
            (
                positive(&t["sequence"], 99)?,
                positive(&t["attempt"], 99)? + 1,
            )
        } else {
            (positive(&t["sequence"], 99)? + 1, 1)
        }
    } else {
        (1, 1)
    };
    if sequence > 99 || attempt > 99 {
        return Err("Trial identity sequence exhausted".into());
    }
    Ok(
        json!({"kind":"launch","indices":action["point"],"sequence":sequence,"attempt":attempt,"incumbent_ref":state.incumbent_ref}),
    )
}
pub fn summary(trial: &Value) -> Result<Value> {
    records::trial(trial)?;
    if trial["status"] != "completed" {
        return Err("Only an eligible measured trial has a planner summary".into());
    }
    let m = &trial["metrics"];
    let rounded = |v: &Value, scale: f64| -> Result<Value> {
        if v.is_null() {
            return Ok(Value::Null);
        }
        let n = finite(v)? * scale;
        let n = format!("{n:.4}")
            .parse::<f64>()
            .map_err(|_| "Summary rounding failed")?;
        Ok(json!(n))
    };
    Ok(
        json!({"trial_id":trial["id"],"point":trial["point"],"status":trial["status"],"feasible":trial["feasible"],"worst_normalized_violation":rounded(&m["worst_normalized_violation"],1.)?,"min_band_gain_dB":rounded(&m["min_band_gain_dB"],1.)?,"worst_s11_dB":rounded(&m["worst_s11_dB"],1.)?,"worst_s22_dB":rounded(&m["worst_s22_dB"],1.)?,"min_mu_band":rounded(&m["min_mu_band"],1.)?,"min_mu_prime_band":rounded(&m["min_mu_prime_band"],1.)?,"min_mu_guard":rounded(&m["min_mu_guard"],1.)?,"min_mu_prime_guard":rounded(&m["min_mu_prime_guard"],1.)?,"Pdc_mW":rounded(&m["Pdc_W"],1000.)?}),
    )
}
pub fn finish_batch(
    c: &Value,
    candidate: &Value,
    trials: &[Value],
    events: &[Value],
    previous: &[Value],
    charged_arm: u64,
    charged_batch: u64,
) -> Result<Value> {
    let finished = next(
        c,
        candidate,
        trials,
        events,
        previous,
        charged_arm,
        charged_batch,
    )?;
    if finished["kind"] != "finished" {
        return Err("Batch still requires a durable event, reservation or owned result".into());
    }
    let view = View::new(c, trials)?;
    let cid = text(&candidate["id"])?;
    let batch = view.batch(cid);
    let best = view
        .eligible()?
        .into_iter()
        .find(|t| t["candidate_id"] == cid);
    let cap = finished["attempt_cap"]
        .as_u64()
        .ok_or("Missing batch cap")?;
    let start = &finished["start_state"];
    let state = &finished["state"];
    let search = !start.is_null();
    let termination = text(&finished["termination"])?;
    let compass = if search {
        json!({"controls":start["controls"],"initial_step":start["step"],"final_step":state["step"],"converged":state["converged"],"restarts":state["restarts"].as_u64().ok_or("Missing restart count")?.checked_sub(start["restarts"].as_u64().ok_or("Missing restart count")?).ok_or("Restart count decreased")?,"termination":termination,"event_count":events.len()})
    } else {
        Value::Null
    };
    let count = |s: &str| batch.iter().filter(|t| t["status"] == s).count();
    let v = json!({"schema":"metahz.rfic-circuit-t1-batch-evaluation/1","id":format!("{cid}_batch"),"candidate_id":cid,"campaign_id":c["id"],"arm":c["arm"],"status":match best{None=>"no_eligible_trial",Some(t)if t["feasible"]==true=>"completed_feasible",_=>"completed_infeasible"},"eligible":best.is_some(),"metrics":{"feasible":best.is_some_and(|t|t["feasible"]==true),"best_trial_id":best.map(|t|&t["id"]),"rank":best.map(|t|&t["rank"]),"summary":best.map(summary).transpose()?},"trial_ids":batch.iter().map(|t|&t["id"]).collect::<Vec<_>>(),"charged_attempts":charged_batch,"result_trials":batch.iter().filter(|t|known(t)).count(),"cache_hits":events.iter().filter(|e|e["kind"]=="cache_hit").count(),"skip_bounds":events.iter().filter(|e|e["kind"]=="skip_bound").count(),"interrupted_attempts":count("interrupted"),"not_launched_attempts":count("not_launched"),"nonconvergent_attempts":count("native_nonconvergence"),"attempt_cap":cap,"unspent_attempts":if ["converged","exhausted"].contains(&termination){cap.saturating_sub(charged_batch)}else{0},"incumbent_before":start["incumbent_ref"],"incumbent_after":if search{state["incumbent_ref"].clone()}else{best.map_or(Value::Null,|t|t["id"].clone())},"compass":compass,"attribution":{"plan":candidate["attribution"],"point":if search{"optimizer_refinement"}else{"fixed_protocol"},"model_execution_id":candidate["model_execution_id"]},"fidelity_tier":records::FIDELITY});
    records::batch(&v)?;
    Ok(v)
}
