//! Original T1 domain bound to one SQLite journal. The boundary owns external
//! execution; every controller, search and trial reservation commits first.
use super::{Result, journal::Journal, ledger, store::Store};
use metaclaw_ado::feedback::{Controller, Domain, Persistence};
use metaclaw_amplifier::{
    same_data,
    t1::{campaign, protocol::*, records, search},
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

pub const EVENT_KIND: &str = "rfic_t1_search_event";
pub const CONTROLLER_KIND: &str = "domain_campaign";

/// Called only on the dedicated controller thread, under the service lease.
/// Native/model methods must charge this exact store before external dispatch.
/// Replay never dispatches; unknown completion must remain unresolved.
pub trait Boundary {
    fn now(&mut self) -> Result<String>;
    fn readiness(&mut self, store: &Store) -> Result<Value>;
    fn source_identity(&mut self) -> Result<()>;
    fn before_launch(&mut self) -> Result<()>;
    fn native(&mut self, store: &mut Store, trial: &Value) -> Result<()>;
    fn model(
        &mut self,
        store: &mut Store,
        state: &Value,
        parent: &str,
        round: u64,
        trials: &[Value],
        repair: Option<&str>,
    ) -> Result<(Value, Value)>;
    fn resolve(&mut self, store: &mut Store, reservation: &Value) -> Result<Value>;
    fn replay(&mut self, trial: &Value) -> Result<()>;
    fn cancelled(&mut self) -> Result<bool>;
    fn terminal(&mut self, status: &str, reason: &str, detail: &str) -> Result<()>;
}

struct Saved {
    store: Rc<RefCell<Store>>,
}
impl Persistence for Saved {
    fn load(&mut self, id: &str) -> Result<Option<Value>> {
        self.store.borrow().get(id, None)
    }
    fn save(&mut self, state: &Value, operation: &str) -> Result<Value> {
        self.store.borrow_mut().save(
            CONTROLLER_KIND,
            state,
            state
                .get("revision")
                .map(|v| positive(v, u64::MAX))
                .transpose()?,
            operation,
            &crate::amplifier_service::storage::now()?,
            &BTreeMap::new(),
        )
    }
}

pub struct T1Domain<B: Boundary> {
    store: Rc<RefCell<Store>>,
    campaign: Value,
    boundary: B,
    pending_model: Option<(String, Value, String, u64)>,
}

/// The returned store remains owned by the caller's lease. On failure the exact
/// pending operation remains durable; calling run again cannot redispatch it.
pub fn run<B: Boundary>(
    store: Store,
    campaign: &Value,
    boundary: B,
) -> Result<(Store, B, std::result::Result<Value, String>)> {
    campaign::validate(campaign)?;
    if ledger::snapshot(&store)?["allocation"] != campaign["allocation"] {
        return Err("Controller allocation differs from the immutable campaign".into());
    }
    let shared = Rc::new(RefCell::new(store));
    let mut saved = Saved {
        store: shared.clone(),
    };
    let mut domain = T1Domain {
        store: shared.clone(),
        campaign: campaign.clone(),
        boundary,
        pending_model: None,
    };
    let result = Controller::open(&mut saved, campaign, &domain)
        .and_then(|mut controller| controller.run(&mut saved, &mut domain));
    drop(saved);
    let T1Domain {
        store: domain_store,
        boundary,
        ..
    } = domain;
    drop(domain_store);
    let store = Rc::try_unwrap(shared)
        .map_err(|_| "Unexpected live T1 journal reference")?
        .into_inner();
    Ok((store, boundary, result))
}

impl<B: Boundary> T1Domain<B> {
    fn arm(&self) -> Result<&str> {
        text(&self.campaign["arm"])
    }
    fn id(&self) -> Result<&str> {
        text(&self.campaign["id"])
    }
    fn state(&self) -> Result<Value> {
        self.store
            .borrow()
            .get(self.id()?, None)?
            .ok_or_else(|| "Missing durable controller".into())
    }
    fn trials(&self) -> Result<Vec<Value>> {
        Journal::new(&mut self.store.borrow_mut(), self.id()?, self.arm()?)?.trials()
    }
    fn trial(&self, id: &str) -> Result<Value> {
        Journal::new(&mut self.store.borrow_mut(), self.id()?, self.arm()?)?
            .get(id)?
            .ok_or_else(|| "Missing bound own-arm trial".into())
    }
    fn events(&self, cid: &str) -> Result<Vec<Value>> {
        let mut result = vec![];
        // Inventory detects an event beyond a missing prefix; no silent replay
        // truncation at the first absent event or public recent-list boundary.
        for e in self.store.borrow().inventory(EVENT_KIND)? {
            if e["campaign_id"] != self.campaign["id"] {
                return Err("Search event belongs to a different campaign".into());
            }
            if !search::candidate_ids(self.arm()?)?
                .iter()
                .any(|id| e["candidate_id"] == *id)
            {
                return Err("Search event has an unknown candidate".into());
            }
            if e["candidate_id"] == cid {
                result.push(e);
            }
        }
        result.sort_by_key(|e| e["seq"].as_u64());
        for (i, e) in result.iter().enumerate() {
            if e["id"] != event_id(cid, (i + 1) as u64)? || e["seq"] != json!(i + 1) {
                return Err("Search event identity sequence has a gap".into());
            }
        }
        Ok(result)
    }
    fn previous(&self, round: u64) -> Result<Vec<Value>> {
        if round <= 1 {
            Ok(vec![])
        } else {
            self.events(&candidate_id(self.arm()?, "round", Some(round - 1))?)
        }
    }
    fn round(&self) -> Result<u64> {
        let state = self.state()?;
        state["rounds"]
            .as_array()
            .and_then(|r| r.last())
            .map(|r| positive(&r["index"], 6))
            .transpose()
            .map(|r| r.unwrap_or(1))
    }
    fn charges(&self, cid: &str) -> Result<(u64, u64)> {
        let usage = ledger::snapshot(&self.store.borrow())?;
        let executions = usage["executions"].as_array().ok_or("Missing executions")?;
        Ok((
            executions
                .iter()
                .filter(|e| e["family"] == "t1_trial")
                .count() as u64,
            executions
                .iter()
                .filter(|e| {
                    e["family"] == "t1_trial"
                        && e["case"]
                            .as_str()
                            .is_some_and(|s| s.starts_with(&format!("{cid}_t")))
                })
                .count() as u64,
        ))
    }
    fn control(&self, round: u64) -> Result<Option<Value>> {
        search::control_proposal(
            &self.campaign,
            &self.trials()?,
            round,
            &self.previous(round)?,
        )
    }
    fn best(&self) -> Result<Option<Value>> {
        Ok(search::offered(&self.campaign, &self.trials()?)?
            .into_iter()
            .next())
    }
    fn nonconvergence(&mut self) -> Result<()> {
        let trials = self.trials()?;
        let usage = ledger::snapshot(&self.store.borrow())?;
        let known = usage["executions"]
            .as_array()
            .ok_or("Missing executions")?
            .iter()
            .filter(|e| e["family"] == "t1_trial")
            .filter_map(|e| trials.iter().find(|t| t["id"] == e["case"]))
            .filter(|t| search::KNOWN.contains(&t["status"].as_str().unwrap_or("")))
            .collect::<Vec<_>>();
        if known.len() >= 3
            && known[known.len() - 3..]
                .iter()
                .all(|t| t["status"] == "native_nonconvergence")
        {
            self.boundary.terminal(
                "failed",
                "systematic_native_failure",
                "Three consecutive native nonconvergence results",
            )?;
            return Err("Three consecutive native nonconvergence results; native setup is treated as broken".into());
        }
        Ok(())
    }
    fn validate_batch(&self, candidate: &Value, evaluation: &Value) -> Result<()> {
        let cid = text(&candidate["id"])?;
        let ids = search::candidate_ids(self.arm()?)?;
        let index = ids
            .iter()
            .position(|id| id == cid)
            .ok_or("Unknown candidate")?;
        // Later rounds extend the point cache. Rebuild this batch against the
        // exact journal prefix it originally observed, not future knowledge.
        let trials = self
            .trials()?
            .into_iter()
            .filter(|t| ids[..=index].iter().any(|id| t["candidate_id"] == *id))
            .collect::<Vec<_>>();
        let arm = trials.iter().filter(|t| t["charged"] == true).count() as u64;
        let batch = trials
            .iter()
            .filter(|t| t["charged"] == true && t["candidate_id"] == cid)
            .count() as u64;
        let expected = search::finish_batch(
            &self.campaign,
            candidate,
            &trials,
            &self.events(cid)?,
            &self.previous(candidate["round_index"].as_u64().unwrap_or(0))?,
            arm,
            batch,
        )?;
        if !same_data(&expected, evaluation) {
            return Err("Stored batch differs from exact trial/search replay".into());
        }
        Ok(())
    }
}

impl<B: Boundary> Domain for T1Domain<B> {
    fn now(&mut self) -> Result<String> {
        self.boundary.now()
    }
    fn readiness(&mut self) -> Result<Value> {
        self.boundary.readiness(&self.store.borrow())
    }
    fn baseline(&mut self) -> Result<Value> {
        search::fixed(self.arm()?, "baseline")
    }
    fn perturbation(&mut self, baseline: &Value) -> Result<Value> {
        if *baseline != search::fixed(self.arm()?, "baseline")? {
            return Err("Unexpected baseline candidate".into());
        }
        search::fixed(self.arm()?, "perturbation")
    }
    fn propose(
        &mut self,
        parent: &Value,
        history: &[Value],
        round_index: u64,
        repair: Option<&str>,
    ) -> Result<(Value, Value)> {
        if round_index >= 6 || self.round()? != round_index + 1 {
            return Err("Proposal differs from active round".into());
        }
        let round = round_index + 1;
        let state = self.state()?;
        if state["pending"]["kind"] != "model"
            || state["pending"]["round"] != round
            || state["evaluations"] != json!(history)
        {
            return Err(
                "Proposal requires its exact durable controller reservation/history".into(),
            );
        }
        if self.arm()? == "control" {
            let proposal = self
                .control(round)?
                .ok_or("Deterministic control comparator exhausted")?;
            Ok((
                proposal,
                json!({"schema":"metahz.rfic-circuit-t1-control-decision/1","planner":"deterministic_control","schedule":"compass4d_persistent_restart8_v1","round":round,"model_calls":0,"feedback_evaluation_ids":history.iter().map(|e|&e["id"]).collect::<Vec<_>>()}),
            ))
        } else {
            let trials = self.trials()?;
            let (proposal, receipt) = self.boundary.model(
                &mut self.store.borrow_mut(),
                &state,
                text(&parent["id"])?,
                round,
                &trials,
                repair,
            )?;
            self.pending_model = if proposal.get("invalid_model_output").is_some() {
                None
            } else {
                Some((
                    text(&parent["id"])?.into(),
                    proposal.clone(),
                    text(&receipt["execution_id"])?.into(),
                    round,
                ))
            };
            Ok((proposal, receipt))
        }
    }
    fn compile(&mut self, parent: &Value, proposal: &Value) -> Result<Value> {
        let round = self.round()?;
        if self.arm()? == "control" {
            search::compile_control(
                &self.campaign,
                &self.trials()?,
                text(&parent["id"])?,
                round,
                &self.previous(round)?,
                proposal,
            )
        } else {
            if proposal.get("invalid_model_output").is_some() {
                return Err(format!(
                    "Model output rejected ({}): {}",
                    proposal["invalid_model_output"], proposal["message"]
                ));
            }
            let pending = self
                .pending_model
                .as_ref()
                .ok_or("Compilation requires the exact pending model reply")?;
            if pending.0 != text(&parent["id"])? || pending.1 != *proposal || pending.3 != round {
                return Err("Model reply owner, content or round differs".into());
            }
            let candidate = search::compile_model(
                &self.campaign,
                &self.trials()?,
                &pending.0,
                round,
                &pending.2,
                proposal,
            )?;
            self.pending_model = None;
            Ok(candidate)
        }
    }
    fn evaluate(&mut self, candidate: &Value, fresh: bool) -> Result<Value> {
        if fresh {
            return Err(
                "T1 search has no fresh mode; fresh verification requires its separate ledger"
                    .into(),
            );
        }
        self.boundary.source_identity()?;
        let cid = text(&candidate["id"])?;
        let state = self.state()?;
        if state["pending"]["kind"] != "evaluation"
            || state["pending"]["candidate_id"] != cid
            || !state["candidates"]
                .as_array()
                .ok_or("Missing candidates")?
                .contains(candidate)
        {
            return Err("Evaluation lacks exact durable candidate reservation".into());
        }
        let previous = self.previous(candidate["round_index"].as_u64().unwrap_or(0))?;
        for _ in 0..100_000 {
            if self.boundary.cancelled()? {
                return Err("Cancellation observed before trial/search advance".into());
            }
            self.nonconvergence()?;
            let trials = self.trials()?;
            let events = self.events(cid)?;
            let (arm, batch) = self.charges(cid)?;
            let step = search::next(
                &self.campaign,
                candidate,
                &trials,
                &events,
                &previous,
                arm,
                batch,
            )?;
            match text(&step["kind"])? {
                "commit_event" => {
                    self.store.borrow_mut().save(
                        EVENT_KIND,
                        &step["event"],
                        None,
                        &format!("search_{}", text(&step["event"]["kind"])?),
                        &self.boundary.now()?,
                        &BTreeMap::new(),
                    )?;
                }
                "resolve" => {
                    let trial = self.trial(text(&step["trial_id"])?)?;
                    self.boundary
                        .resolve(&mut self.store.borrow_mut(), &trial)?;
                }
                "launch" => {
                    self.boundary.before_launch()?;
                    let at = self.boundary.now()?;
                    let trial = search::reserve(
                        &self.campaign,
                        candidate,
                        &step["indices"],
                        positive(&step["sequence"], 99)?,
                        positive(&step["attempt"], 99)?,
                        step["incumbent_ref"].as_str(),
                        &at,
                    )?;
                    let trial =
                        Journal::new(&mut self.store.borrow_mut(), self.id()?, self.arm()?)?
                            .reserve(&trial, &at)?;
                    self.boundary.native(&mut self.store.borrow_mut(), &trial)?;
                    // Native callback cannot make an unchecked outcome authoritative.
                    let closed = self.trial(text(&trial["id"])?)?;
                    if closed["status"] == "reserved" {
                        return Err(
                            "Native callback did not close the exact trial reservation".into()
                        );
                    }
                    if !search::KNOWN.contains(&text(&closed["status"])?) {
                        return Err("Native attempt stopped without an admitted outcome".into());
                    }
                }
                "finished" => {
                    return search::finish_batch(
                        &self.campaign,
                        candidate,
                        &trials,
                        &events,
                        &previous,
                        arm,
                        batch,
                    );
                }
                _ => return Err("Unknown T1 search transition".into()),
            }
        }
        Err("T1 search exceeded bounded transition inventory".into())
    }
    fn rank(&mut self, evaluation: &Value) -> Result<Vec<f64>> {
        records::batch(evaluation)?;
        if evaluation["eligible"] != true || evaluation["campaign_id"] != self.campaign["id"] {
            return Err("Only eligible own-arm batches can be ranked".into());
        }
        let best = self.trial(text(&evaluation["metrics"]["best_trial_id"])?)?;
        if best["status"] != "completed"
            || best["candidate_id"] != evaluation["candidate_id"]
            || !same_data(&best["rank"], &evaluation["metrics"]["rank"])
            || best["feasible"] != evaluation["metrics"]["feasible"]
        {
            return Err("Batch rank differs from its bound best trial".into());
        }
        best["rank"]
            .as_array()
            .ok_or("Missing rank")?
            .iter()
            .map(finite)
            .collect()
    }
    fn verify_perturbation(
        &mut self,
        baseline: &Value,
        perturbed: &Value,
    ) -> Result<Option<Value>> {
        let first = self.trial(text(&baseline["metrics"]["best_trial_id"])?)?;
        let second = self.trial(text(&perturbed["metrics"]["best_trial_id"])?)?;
        let v = causality(&first, &second)?;
        if v["passed"] != true {
            return Err("Deliberate CQ perturbation did not show DC-blocked causality with a changed S matrix".into());
        }
        Ok(Some(v))
    }
    fn verification(&mut self, baseline: &Value, finalists: &[Value]) -> Result<Value> {
        self.boundary.source_identity()?;
        let trials = self.trials()?;
        let mut replayed = 0;
        for t in &trials {
            if search::KNOWN.contains(&text(&t["status"])?) {
                self.boundary.replay(t)?;
                replayed += 1;
            }
        }
        let state = self.state()?;
        let candidates = state["candidates"].as_array().ok_or("Missing candidates")?;
        let evaluations = state["evaluations"]
            .as_array()
            .ok_or("Missing evaluations")?;
        let mut histories = 0;
        for candidate in candidates {
            let evaluation = evaluations
                .iter()
                .rev()
                .find(|e| e["candidate_id"] == candidate["id"])
                .ok_or("Candidate missing batch evaluation")?;
            self.validate_batch(candidate, evaluation)?;
            if !self.events(text(&candidate["id"])?)?.is_empty() {
                histories += 1;
            }
        }
        let finalist_trials = finalists
            .iter()
            .map(|candidate| {
                evaluations
                    .iter()
                    .rev()
                    .find(|e| e["candidate_id"] == candidate["id"])
                    .map(|e| e["metrics"]["best_trial_id"].clone())
                    .ok_or_else(|| "Finalist missing exact retained evaluation".into())
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(
            json!({"schema":"metahz.rfic-circuit-t1-replay-verification/1","mode":"retained_raw_replay","native_launches":0,"model_calls":0,"replayed_trials":replayed,"replayed_search_histories":histories,"baseline_candidate_id":baseline["id"],"finalist_candidate_ids":finalists.iter().map(|c|&c["id"]).collect::<Vec<_>>(),"finalist_trial_ids":finalist_trials,"best_trial_id":self.best()?.map(|t| t["id"].clone()),"passed":true,"scope":"Exact re-parse of retained native raw files and exact search-event replay. Fresh native re-execution and independent composition are separate compare-stage checks."}),
        )
    }
    fn cancelled(&mut self) -> Result<bool> {
        self.boundary.cancelled()
    }
    fn exhausted(&mut self) -> Result<Option<Value>> {
        let charged = self.charges("")?.0;
        if charged >= 38 {
            return Ok(Some(
                json!({"reason":"native_budget_spent","charged_attempts":charged,"unspent_attempts":0}),
            ));
        }
        let state = self.state()?;
        let next = state["rounds"].as_array().ok_or("Missing rounds")?.len() as u64 + 1;
        if self.arm()? == "control" && self.control(next)?.is_none() {
            return Ok(Some(
                json!({"reason":"search_exhausted","schedule":"compass4d_persistent_restart8_v1","charged_attempts":charged,"unspent_attempts":38-charged}),
            ));
        }
        Ok(None)
    }
    fn feedback_failure_statuses(&self) -> Option<Vec<String>> {
        Some(vec!["no_eligible_trial".into()])
    }
}

pub fn causality(first: &Value, second: &Value) -> Result<Value> {
    for t in [first, second] {
        records::checked_trial(t)?;
    }
    let a = &first["dc"]["terminal_voltages_V"];
    let b = &second["dc"]["terminal_voltages_V"];
    let keys = ["c", "b", "e", "bn"];
    let mut errors = serde_json::Map::new();
    let mut maximum = 0f64;
    for v in [a, b] {
        if v.as_object()
            .ok_or("Missing DC readback")?
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
            != keys.into_iter().collect()
        {
            return Err("Both DC readbacks require exactly c, b, e and bn".into());
        }
    }
    for key in keys {
        let e = finite(&b[key])? - finite(&a[key])?;
        maximum = maximum.max(e.abs());
        errors.insert(key.into(), json!(e));
    }
    let a_s = first["S"].as_array().ok_or("Missing S")?;
    let b_s = second["S"].as_array().ok_or("Missing S")?;
    if a_s.len() != b_s.len() {
        return Err("Complete S matrix roster differs".into());
    }
    let (mut numerator, mut denominator) = (0., 0.);
    for (a, b) in a_s.iter().zip(b_s) {
        for r in 0..2 {
            for c in 0..2 {
                for k in ["re", "im"] {
                    let av = finite(&a[r][c][k])?;
                    let bv = finite(&b[r][c][k])?;
                    numerator += (bv - av) * (bv - av);
                    denominator += av * av;
                }
            }
        }
    }
    let change = numerator.sqrt() / denominator.sqrt().max(1e-15);
    let agreement = json!({"policy":"native_voltage_source_readback_vntol_v1","direct_terminal_voltages_V":a,"active_terminal_voltages_V":b,"active_minus_direct_V":errors,"maximum_absolute_error_V":maximum,"absolute_tolerance_V":1e-12,"relative_tolerance":0.,"tolerance_basis":"The original native decks specify vntol=1e-12 V; raw 17-digit values remain retained","passed":maximum<=1e-12});
    Ok(
        json!({"baseline_trial_id":first["id"],"perturbation_trial_id":second["id"],"changed_control":"cq_ff","dc_agreement":agreement,"complete_S_relative_change":change,"minimum_relative_change":1e-6,"passed":maximum<=1e-12 && change>1e-6,"scope":"CQ is DC-blocked: the native DC point must be unchanged while the complete S matrix changes"}),
    )
}
