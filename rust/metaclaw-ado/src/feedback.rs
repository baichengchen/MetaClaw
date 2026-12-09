//! Original domain-feedback orchestration. The persistence adapter must commit
//! before returning; domains own external execution and exact result admission.
use crate::Result;
use serde_json::{Value, json};
use std::cmp::Ordering;

pub trait Persistence {
    fn load(&mut self, id: &str) -> Result<Option<Value>>;
    /// Compare the input revision and atomically persist state plus event.
    fn save(&mut self, state: &Value, operation: &str) -> Result<Value>;
}
pub trait Domain {
    fn now(&mut self) -> Result<String>;
    fn readiness(&mut self) -> Result<Value>;
    fn baseline(&mut self) -> Result<Value>;
    fn perturbation(&mut self, baseline: &Value) -> Result<Value>;
    fn propose(
        &mut self,
        parent: &Value,
        history: &[Value],
        round_index: u64,
        repair: Option<&str>,
    ) -> Result<(Value, Value)>;
    fn compile(&mut self, parent: &Value, proposal: &Value) -> Result<Value>;
    fn evaluate(&mut self, candidate: &Value, fresh: bool) -> Result<Value>;
    fn rank(&mut self, evaluation: &Value) -> Result<Vec<f64>>;
    fn verification(&mut self, baseline: &Value, finalists: &[Value]) -> Result<Value>;
    fn cancelled(&mut self) -> Result<bool>;
    fn verify_perturbation(
        &mut self,
        _baseline: &Value,
        _perturbed: &Value,
    ) -> Result<Option<Value>> {
        Ok(None)
    }
    fn exhausted(&mut self) -> Result<Option<Value>> {
        Ok(None)
    }
    fn proposal_attempt_limit(&self) -> u64 {
        3
    }
    fn feedback_failure_statuses(&self) -> Option<Vec<String>> {
        None
    }
}
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "Expected text".into())
}
fn array(v: &Value) -> Result<&Vec<Value>> {
    v.as_array()
        .ok_or_else(|| "Expected ordered records".into())
}
fn count(v: &Value) -> Result<u64> {
    v.as_u64()
        .ok_or_else(|| "Expected nonnegative integer count".into())
}
fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn settings(campaign: &Value) -> Result<()> {
    let search = &campaign["search"];
    for key in [
        "maximum_rounds",
        "minimum_live_rounds",
        "stagnation_rounds",
        "maximum_finalists",
    ] {
        let n = count(&search[key])?;
        if n == 0 || n > 1000 {
            return Err("Finite positive feedback search settings required".into());
        }
    }
    if count(&search["minimum_live_rounds"])? > count(&search["maximum_rounds"])?
        || search["improvement_resolution"]
            .as_f64()
            .is_none_or(|n| !n.is_finite() || n < 0.)
    {
        return Err("Invalid feedback round or improvement bounds".into());
    }
    Ok(())
}
fn cmp(a: &[f64], b: &[f64]) -> Ordering {
    for (x, y) in a.iter().zip(b) {
        let c = x.partial_cmp(y).unwrap_or(Ordering::Equal);
        if c != Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}
pub struct Controller {
    state: Value,
    campaign: Value,
    attempts: u64,
    failures: Vec<String>,
}
impl Controller {
    pub fn open(
        store: &mut impl Persistence,
        campaign: &Value,
        domain: &impl Domain,
    ) -> Result<Self> {
        let id = text(&campaign["id"])?;
        if id.is_empty() || id.len() > 128 {
            return Err("Bounded campaign identity required".into());
        }
        let attempts = domain.proposal_attempt_limit();
        if !(1..=3).contains(&attempts) {
            return Err("Integer domain proposal attempt limit from 1 to 3 required".into());
        }
        let declared = domain.feedback_failure_statuses();
        let declared = declared.map(|mut f| {
            f.sort();
            f.dedup();
            f
        });
        if declared
            .as_ref()
            .is_some_and(|f| f.is_empty() || f.iter().any(|x| x.is_empty()))
        {
            return Err("Declared feedback failure statuses must be nonempty strings".into());
        }
        let failures = declared
            .clone()
            .unwrap_or_else(|| vec!["rejected_geometry".into(), "model_limit_violation".into()]);
        settings(campaign)?;
        let state = if let Some(existing) = store.load(id)? {
            if existing["campaign"] != *campaign
                || existing.get("proposal_attempt_limit").unwrap_or(&json!(3)) != &json!(attempts)
                || existing["feedback_failure_statuses"] != json!(declared)
            {
                return Err("Resume requires the exact frozen campaign, attempt limit and feedback statuses".into());
            }
            existing
        } else {
            let mut initial = json!({"id":id,"schema":"ado.domain-feedback/1","campaign":campaign,"proposal_attempt_limit":attempts,"status":"created","phase":"readiness","rounds":[],"candidates":[],"evaluations":[],"baseline_id":null,"selected_id":null,"best_feasible_id":null,"stagnant_rounds":0,"live_feedback_rounds":0,"pending":null,"verification":null,"error":null});
            if let Some(f) = declared {
                initial["feedback_failure_statuses"] = json!(f);
            }
            initial = store.save(&initial, "created")?;
            initial
        };
        // Owned protocols may impose smaller limits; the reusable orchestrator
        // refuses unbounded inventories and never silently drops old evidence.
        for key in ["rounds", "candidates", "evaluations"] {
            if array(&state[key])?.len() > 1000 {
                return Err("Feedback history exceeds bounded controller inventory".into());
            }
        }
        if state["id"] != id || state["schema"] != "ado.domain-feedback/1" {
            return Err("Controller identity or schema differs".into());
        }
        Ok(Self {
            state,
            campaign: campaign.clone(),
            attempts,
            failures,
        })
    }
    pub fn state(&self) -> &Value {
        &self.state
    }
    fn save(&mut self, store: &mut impl Persistence, operation: &str) -> Result<()> {
        self.state = store.save(&self.state, operation)?;
        Ok(())
    }
    fn candidate(&self, id: &Value) -> Result<Value> {
        array(&self.state["candidates"])?
            .iter()
            .find(|c| c["id"] == *id)
            .cloned()
            .ok_or_else(|| "Missing bound candidate".into())
    }
    fn evaluation(&self, id: &Value) -> Result<Value> {
        array(&self.state["evaluations"])?
            .iter()
            .rev()
            .find(|e| e["candidate_id"] == *id)
            .cloned()
            .ok_or_else(|| "Missing bound evaluation".into())
    }
    fn ranked(&self, domain: &mut impl Domain) -> Result<Vec<Value>> {
        let mut entries = vec![];
        for e in array(&self.state["evaluations"])?
            .iter()
            .filter(|e| e["eligible"] == true)
        {
            let rank = domain.rank(e)?;
            if rank.is_empty() || rank.iter().any(|n| !n.is_finite()) {
                return Err("Finite admitted rank required".into());
            }
            entries.push((e.clone(), rank));
        }
        entries.sort_by(|a, b| cmp(&a.1, &b.1));
        Ok(entries.into_iter().map(|e| e.0).collect())
    }
    fn select(&mut self, domain: &mut impl Domain) -> Result<()> {
        let ranked = self.ranked(domain)?;
        self.state["selected_id"] = ranked
            .first()
            .map(|e| e["candidate_id"].clone())
            .unwrap_or(Value::Null);
        self.state["best_feasible_id"] = ranked
            .iter()
            .find(|e| e["metrics"]["feasible"] == true)
            .map(|e| e["candidate_id"].clone())
            .unwrap_or(Value::Null);
        Ok(())
    }
    fn evaluate(
        &mut self,
        store: &mut impl Persistence,
        domain: &mut impl Domain,
        candidate: &Value,
    ) -> Result<Value> {
        let mut fresh = false;
        let retry = self.state["retry_operation"].clone();
        if truth(&retry) {
            if retry["kind"] != "evaluation" || retry["candidate_id"] != candidate["id"] {
                return Err("Explicit retry does not match this physical candidate".into());
            }
            fresh = retry["fresh"] == true;
            self.state["retry_operation"] = Value::Null;
        }
        if !array(&self.state["candidates"])?
            .iter()
            .any(|c| c["id"] == candidate["id"])
        {
            self.state["candidates"]
                .as_array_mut()
                .unwrap()
                .push(candidate.clone());
        }
        self.state["pending"] =
            json!({"kind":"evaluation","candidate_id":candidate["id"],"fresh":fresh});
        self.save(store, "evaluation_reserved")?;
        let result = domain.evaluate(candidate, fresh)?;
        if result["candidate_id"] != candidate["id"] {
            return Err("Evaluation belongs to another physical candidate".into());
        }
        self.state["evaluations"]
            .as_array_mut()
            .unwrap()
            .push(result.clone());
        self.state["pending"] = Value::Null;
        self.select(domain)?;
        self.save(store, "evaluation_recorded")?;
        Ok(result)
    }
    fn initial(
        &mut self,
        store: &mut impl Persistence,
        domain: &mut impl Domain,
        perturb: bool,
        baseline: Option<&Value>,
    ) -> Result<(Value, Value)> {
        let source = if perturb {
            "deliberate_geometry_perturbation"
        } else {
            "physical_baseline"
        };
        let existing = array(&self.state["candidates"])?
            .iter()
            .filter(|c| c["proposal_source"] == source)
            .cloned()
            .collect::<Vec<_>>();
        if existing.len() > 1 {
            return Err(
                "Ambiguous prior physical candidates require explicit reconciliation".into(),
            );
        }
        let candidate = if let Some(c) = existing.first() {
            c.clone()
        } else if perturb {
            domain.perturbation(baseline.ok_or("Baseline required")?)?
        } else {
            domain.baseline()?
        };
        let retry = &self.state["retry_operation"];
        let result = if retry["kind"] == "evaluation" && retry["candidate_id"] == candidate["id"] {
            self.evaluate(store, domain, &candidate)?
        } else if let Some(r) = array(&self.state["evaluations"])?
            .iter()
            .rev()
            .find(|e| e["candidate_id"] == candidate["id"])
        {
            r.clone()
        } else {
            if !existing.is_empty() {
                return Err(
                    "Unfinished physical evaluation requires an exact explicit retry".into(),
                );
            }
            self.evaluate(store, domain, &candidate)?
        };
        Ok((candidate, result))
    }
    /// Synchronous on the owner's controller thread. A pending external operation
    /// at reopen becomes interrupted; run never silently repeats it.
    pub fn run(&mut self, store: &mut impl Persistence, domain: &mut impl Domain) -> Result<Value> {
        if self.state["status"] == "completed" {
            return Ok(self.state.clone());
        }
        if truth(&self.state["pending"]) {
            self.state["status"] = json!("interrupted");
            self.state["error"] =
                json!("An unfinished external operation requires explicit reconciliation");
            self.save(store, "interrupted_operation_retained")?;
            return Ok(self.state.clone());
        }
        self.state["status"] = json!("running");
        self.state["error"] = Value::Null;
        self.save(store, "started_or_resumed")?;
        if let Err(error) = self.run_inner(store, domain) {
            self.state["status"] = json!("failed");
            self.state["error"] = json!(error);
            self.save(store, "campaign_failed")
                .map_err(|save| format!("{error}; failure persistence unverified: {save}"))?;
            return Err(error);
        }
        Ok(self.state.clone())
    }
    fn run_inner(&mut self, store: &mut impl Persistence, domain: &mut impl Domain) -> Result<()> {
        let ready = domain.readiness()?;
        if ready["ready"] != true {
            self.state["status"] = json!("blocked");
            self.state["error"] = json!(
                ready["blockers"]
                    .as_array()
                    .map(|a| a
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("; "))
                    .unwrap_or_else(|| "Domain qualification incomplete".into())
            );
            self.save(store, "readiness_blocked")?;
            return Ok(());
        }
        if !truth(&self.state["baseline_id"]) {
            self.state["phase"] = json!("baseline");
            let (candidate, result) = self.initial(store, domain, false, None)?;
            if result["eligible"] != true {
                return Err("Baseline is not physically/numerically eligible".into());
            }
            self.state["baseline_id"] = candidate["id"].clone();
            self.save(store, "baseline_completed")?;
        }
        let baseline = self.candidate(&self.state["baseline_id"])?;
        if self.state["perturbation_completed"] != true {
            let (_, result) = self.initial(store, domain, true, Some(&baseline))?;
            if result["eligible"] != true {
                return Err("Deliberate physical perturbation did not qualify".into());
            }
            if let Some(v) =
                domain.verify_perturbation(&self.evaluation(&baseline["id"])?, &result)?
            {
                self.state["geometry_causality"] = v;
            }
            self.state["perturbation_completed"] = json!(true);
            self.save(store, "geometry_causality_verified")?;
        }
        let settings = self.campaign["search"].clone();
        let complete = array(&self.state["rounds"])?
            .iter()
            .filter(|r| truth(&r["completed_at"]))
            .count() as u64;
        if complete != count(&self.state["live_feedback_rounds"])? {
            return Err("Completed physical rounds differ from the retained feedback count".into());
        }
        while count(&self.state["live_feedback_rounds"])? < count(&settings["maximum_rounds"])? {
            if truth(&self.state["exhaustion"]) {
                break;
            }
            if domain.cancelled()? {
                self.state["status"] = json!("cancelled");
                self.state["phase"] = json!("cancelled");
                self.save(store, "cancelled")?;
                return Ok(());
            }
            self.state["phase"] = json!("live_ado_feedback");
            let unfinished = array(&self.state["rounds"])?
                .iter()
                .enumerate()
                .filter(|(_, r)| !truth(&r["completed_at"]))
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            if unfinished.len() > 1
                || unfinished
                    .first()
                    .is_some_and(|i| *i + 1 != self.state["rounds"].as_array().unwrap().len())
            {
                return Err(
                    "Multiple or noncurrent unfinished rounds require explicit reconciliation"
                        .into(),
                );
            }
            if unfinished.is_empty() {
                if let Some(mut exhausted) = domain.exhausted()? {
                    if text(&exhausted["reason"])?.is_empty() {
                        return Err("Typed domain exhaustion requires an explicit reason".into());
                    }
                    exhausted["recorded_at"] = json!(domain.now()?);
                    exhausted["live_feedback_rounds"] = self.state["live_feedback_rounds"].clone();
                    exhausted["next_round_index"] = json!(array(&self.state["rounds"])?.len() + 1);
                    self.state["exhaustion"] = exhausted;
                    self.save(store, "search_exhausted")?;
                    break;
                }
                let row = json!({"index":array(&self.state["rounds"] )?.len()+1,"started_at":domain.now()?,"parent_id":self.state["selected_id"],"proposals":[],"evaluation_ids":[]});
                self.state["rounds"].as_array_mut().unwrap().push(row);
                self.save(store, "round_started")?;
            }
            let n = array(&self.state["rounds"])?.len() - 1;
            let parent = self.candidate(&self.state["rounds"][n]["parent_id"])?;
            let old = domain.rank(&self.evaluation(&parent["id"])?)?;
            let round = count(&self.state["rounds"][n]["index"])?;
            let retry = self.state["retry_operation"].clone();
            if retry["kind"] == "evaluation" {
                if self.state["rounds"][n]
                    .get("candidate_id")
                    .is_some_and(|v| *v != retry["candidate_id"])
                {
                    return Err("Retry candidate differs from unfinished round".into());
                }
                self.state["rounds"][n]["candidate_id"] = retry["candidate_id"].clone();
            }
            let mut result = None;
            if truth(&self.state["rounds"][n]["candidate_id"]) {
                let candidate = self.candidate(&self.state["rounds"][n]["candidate_id"])?;
                result = Some(if truth(&retry) {
                    self.evaluate(store, domain, &candidate)?
                } else {
                    self.evaluation(&candidate["id"]).map_err(
                        |_| "Unfinished round evaluation requires explicit reconciliation",
                    )?
                });
            }
            let mut repair = array(&self.state["rounds"][n]["proposals"])?
                .iter()
                .rev()
                .find_map(|p| p["rejection"].as_str())
                .map(str::to_owned);
            let attempts = self.state["rounds"][n]
                .get("model_attempts")
                .map(count)
                .transpose()?
                .unwrap_or(array(&self.state["rounds"][n]["proposals"])?.len() as u64);
            if attempts > self.attempts {
                return Err("Retained attempts exceed original proposal attempt limit".into());
            }
            if result.is_none() {
                for attempt in attempts..self.attempts {
                    let retry = &self.state["retry_operation"];
                    if truth(retry) {
                        if retry["kind"] != "model" || retry["round"] != round {
                            return Err("Explicit retry differs from unfinished model round".into());
                        }
                        self.state["retry_operation"] = Value::Null;
                    }
                    self.state["rounds"][n]["model_attempts"] = json!(attempt + 1);
                    self.state["pending"] =
                        json!({"kind":"model","round":round,"attempt":attempt+1});
                    self.save(store, "model_reserved")?;
                    let (proposal, receipt) = domain.propose(
                        &parent,
                        array(&self.state["evaluations"])?,
                        round - 1,
                        repair.as_deref(),
                    )?;
                    self.state["rounds"][n]["proposals"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!({"proposal":proposal,"receipt":receipt}));
                    self.state["pending"] = Value::Null;
                    let candidate = domain.compile(&parent, &proposal).and_then(|c| {
                        if array(&self.state["candidates"])?
                            .iter()
                            .any(|old| old["parameters"] == c["parameters"])
                        {
                            Err("Repeated physical candidate; propose a fresh legal edit".into())
                        } else {
                            Ok(c)
                        }
                    });
                    let candidate = match candidate {
                        Ok(c) => c,
                        Err(e) => {
                            repair = Some(e.clone());
                            let p = self.state["rounds"][n]["proposals"]
                                .as_array_mut()
                                .unwrap()
                                .last_mut()
                                .unwrap();
                            p["rejection"] = json!(e);
                            self.save(store, "proposal_rejected")?;
                            continue;
                        }
                    };
                    self.state["rounds"][n]["candidate_id"] = candidate["id"].clone();
                    result = Some(self.evaluate(store, domain, &candidate)?);
                    break;
                }
            }
            let result = result.ok_or_else(|| {
                format!(
                    "ado_model_or_contract_failed: {} bounded proposal attempts rejected",
                    self.attempts
                )
            })?;
            let ids = self.state["rounds"][n]["evaluation_ids"]
                .as_array_mut()
                .unwrap();
            if !ids.contains(&result["id"]) {
                ids.push(result["id"].clone());
            }
            if result["eligible"] != true && !self.failures.iter().any(|f| result["status"] == *f) {
                return Err("Native infrastructure or numerical qualification failed".into());
            }
            self.state["rounds"][n]["completed_at"] = json!(domain.now()?);
            let evaluations = array(&self.state["evaluations"])?;
            self.state["rounds"][n]["feedback_consumed_from"] = json!(
                evaluations[..evaluations.len() - 1]
                    .iter()
                    .map(|e| e["id"].clone())
                    .collect::<Vec<_>>()
            );
            self.state["live_feedback_rounds"] =
                json!(count(&self.state["live_feedback_rounds"])? + 1);
            let new = domain.rank(&self.evaluation(&self.state["selected_id"])?)?;
            let change = old
                .iter()
                .zip(new)
                .find_map(|(a, b)| (*a != b).then_some(*a - b))
                .unwrap_or(0.);
            self.state["stagnant_rounds"] = json!(if change
                > settings["improvement_resolution"].as_f64().unwrap()
            {
                0
            } else {
                count(&self.state["stagnant_rounds"])? + 1
            });
            self.save(store, "feedback_round_completed")?;
            if count(&self.state["live_feedback_rounds"])?
                >= count(&settings["minimum_live_rounds"])?
                && count(&self.state["stagnant_rounds"])? >= count(&settings["stagnation_rounds"])?
            {
                break;
            }
        }
        if count(&self.state["live_feedback_rounds"])? < count(&settings["minimum_live_rounds"])?
            && !truth(&self.state["exhaustion"])
        {
            return Err("Minimum completed physical feedback rounds have not been reached".into());
        }
        self.state["phase"] = json!("final_verification");
        self.save(store, "verification_started")?;
        let ranked = self.ranked(domain)?;
        let mut ids = vec![];
        for e in ranked {
            if e["candidate_id"] != baseline["id"] && !ids.contains(&e["candidate_id"]) {
                ids.push(e["candidate_id"].clone());
            }
        }
        ids.truncate(count(&settings["maximum_finalists"])? as usize);
        let finalists = ids
            .iter()
            .map(|id| self.candidate(id))
            .collect::<Result<Vec<_>>>()?;
        let operation =
            json!({"kind":"verification","baseline_id":baseline["id"],"finalist_ids":ids});
        if truth(&self.state["retry_operation"]) && self.state["retry_operation"] != operation {
            return Err("Explicit retry differs from bound final verification".into());
        }
        self.state["retry_operation"] = Value::Null;
        self.state["pending"] = operation;
        self.save(store, "verification_reserved")?;
        self.state["verification"] = domain.verification(&baseline, &finalists)?;
        self.state["status"] = json!("completed");
        self.state["phase"] = json!("completed");
        self.state["pending"] = Value::Null;
        self.save(store, "campaign_completed")?;
        Ok(())
    }
}
