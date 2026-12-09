//! Original four-coefficient ADO controller. The model proposes experiments;
//! only fresh scalar evaluations choose the winner. No stored answer is a solve.
use crate::{radome, radome_contract as contract};
use metaclaw_contracts::{ApiError, ErrorCode};
use serde_json::{Value, json};
use std::cell::RefCell;
type Result<T> = std::result::Result<T, ApiError>;

/// Runtime-owned effects. `check` must honor cancellation and the complete job
/// deadline; all sinks are fallible so missing durable evidence stops the search.
pub trait Hooks {
    fn elapsed_seconds(&self) -> f64;
    fn check(&mut self) -> Result<()>;
    fn progress(&mut self, value: &Value) -> Result<()>;
    fn retain(&mut self, value: &Value) -> Result<()>;
    fn checkpoint(&mut self, result: &Value, search: &Value) -> Result<()>;
    fn propose(&mut self, request: &Value) -> Result<(Value, Value)>;
}
struct Search<'a> {
    scene: Value,
    hooks: &'a mut dyn Hooks,
    prefix: &'a str,
    count: u64,
    maximum: u64,
    seconds: f64,
    trace: Vec<Value>,
    proposals: Vec<Value>,
    seen: Vec<Vec<f64>>,
    final_estimates: Vec<f64>,
    single_estimates: Vec<f64>,
    checkpoint: Option<Value>,
}
fn score(v: &Value) -> f64 {
    v["metrics"]["target_intensity"].as_f64().unwrap()
}
impl Search<'_> {
    fn snapshot(&self, status: &str) -> Value {
        json!({"mode":"ado","status":status,"evaluations":self.count,"maximum":self.maximum,
            "trace":self.trace,"proposals":self.proposals,"complete":false})
    }
    fn retain(&mut self, status: &str) -> Result<()> {
        let v = self.snapshot(status);
        self.hooks.retain(&v)
    }
    fn check(&mut self) -> Result<()> {
        self.hooks.check()?;
        if self.hooks.elapsed_seconds() >= self.seconds {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "ADO wall-time budget exhausted; completed candidate checkpoints remain available",
            ));
        }
        Ok(())
    }
    fn reserve(&self) -> f64 {
        self.final_estimates.iter().copied().fold(0., f64::max) * 1.25 + 2.
    }
    fn single(&self) -> f64 {
        self.single_estimates.iter().copied().fold(0., f64::max)
    }
    fn compute(&mut self, candidate: &Value, kind: &str, final_probes: bool) -> Result<Value> {
        self.check()?;
        if self.count >= self.maximum {
            return Err(ApiError::invalid("ADO evaluation allowance exhausted"));
        }
        self.count += 1;
        let hooks = RefCell::new(&mut self.hooks);
        let failure = RefCell::new(None);
        let count = self.count;
        let maximum = self.maximum;
        let result = radome::evaluate(
            &self.scene,
            Some(candidate),
            "unused",
            final_probes,
            &mut || {
                if let Some(e) = failure.borrow_mut().take() {
                    return Err(e);
                }
                hooks.borrow_mut().check()
            },
            &mut |mut v| {
                v["evaluation"] = json!(count);
                v["evaluations"] = json!(count);
                v["maximum"] = json!(maximum);
                if let Err(e) = hooks.borrow_mut().progress(&v) {
                    *failure.borrow_mut() = Some(e);
                }
            },
        )?;
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        self.check()?;
        if candidate["control"] != "bare" {
            let e = &result["evaluation"];
            let geometry = e["geometry_wall_seconds"].as_f64().unwrap();
            let probes = e["probe_wall_seconds"].as_f64().unwrap();
            let elapsed = e["elapsed_seconds"].as_f64().unwrap();
            self.final_estimates.push(
                geometry
                    + probes / e["probe_count"].as_u64().unwrap() as f64
                        * self.scene["observation"]["offsets_m"]
                            .as_array()
                            .unwrap()
                            .len() as f64
                    + (elapsed - geometry - probes).max(0.),
            );
            if e["probe_count"] == 1 {
                self.single_estimates.push(elapsed);
            }
        }
        self.trace.push(json!({"evaluation":self.count,"kind":kind,"candidate_id":candidate["id"],
            "coefficients_rad":candidate["coefficients_rad"],"metrics":result["metrics"],"score":score(&result),"evaluation_evidence":result["evaluation"]}));
        self.retain("running")?;
        if !final_probes
            && candidate["control"] == "design"
            && result["evaluation"]["full_grid_evaluated"] == true
        {
            if self
                .checkpoint
                .as_ref()
                .is_none_or(|v| score(&result) > score(v))
            {
                self.checkpoint = Some(result.clone());
            }
            self.hooks
                .checkpoint(self.checkpoint.as_ref().unwrap(), &self.snapshot("running"))?;
        }
        Ok(result)
    }
    fn candidate(&self, values: Option<&[f64]>, control: &str, index: u64) -> Result<Value> {
        radome::compile_candidate(
            &self.scene,
            values,
            control,
            &format!("{}-{index:06}", self.prefix),
        )
    }
    fn feedback(&self, best: &Value) -> Value {
        let rejected: Vec<_> = self
            .proposals
            .iter()
            .filter(|p| {
                p["status"]
                    .as_str()
                    .is_some_and(|s| s.ends_with("rejected"))
            })
            .map(|p| json!({"values":p["values"],"reason":p["reason"]}))
            .collect();
        json!({"operation":"Optimize four phase-basis coefficients of a fixed physical spherical-cap lens",
            "coefficient_names":contract::COEFFICIENT_NAMES,"bounds_rad":self.scene["design"]["bounds_rad"],
            "step_rad":self.scene["design"]["coefficient_step_rad"],
            "coefficient_meaning":["global phase offset before physical thickness quantization","radial quadratic phase","radial quartic phase","x/y astigmatic phase"],
            "best_values":best["candidate"]["coefficients_rad"],"best_metrics":best["metrics"],
            "objective":"maximize target_intensity at the exact fixed target with unchanged scalar point-source amplitude",
            "target_m":self.scene["target_m"],"evaluated_vectors":self.seen,
            "last_evaluations":self.trace[self.trace.len().saturating_sub(3)..],
            "required_change":"Change at least one coefficient by at least one declared step. The current best has already been evaluated and MUST NOT be returned.",
            "recent_rejections":rejected[rejected.len().saturating_sub(3)..],
            "forbidden":"Do not change source, material, frequency, grid, pitch, target, score, budget or geometry representation. Return one untested values vector only."})
    }
    fn schema(&self) -> Value {
        let items:Vec<_>=contract::COEFFICIENT_NAMES.iter().zip(self.scene["design"]["bounds_rad"].as_array().unwrap()).map(|(name,b)|
            json!({"type":"number","title":name,"minimum":b[0],"maximum":b[1],
                "description":format!("Allowed lattice: {} + integer * {} radians",b[0],self.scene["design"]["coefficient_step_rad"])})).collect();
        json!({"type":"object","additionalProperties":false,"required":["values"],"properties":{"values":{
            "type":"array","minItems":4,"maxItems":4,"description":"A new four-coefficient experiment; all listed evaluated vectors are forbidden",
            "prefixItems":items,"items":false,"not":{"enum":self.seen}}}})
    }
}
/// The original target-only search always ends with a new complete-probe solve.
pub fn optimize(scene: &Value, model: &str, prefix: &str, hooks: &mut dyn Hooks) -> Result<Value> {
    let scene = contract::validate_scene(scene)?;
    if model.trim().is_empty() || model.len() > 256 || prefix.is_empty() || prefix.len() > 150 {
        return Err(ApiError::invalid(
            "An explicit saved model and bounded new candidate prefix are required",
        ));
    }
    let mut s = Search {
        maximum: scene["optimization"]["max_evaluations"].as_u64().unwrap(),
        seconds: scene["optimization"]["max_seconds"].as_f64().unwrap(),
        scene,
        hooks,
        prefix,
        count: 0,
        trace: vec![],
        proposals: vec![],
        seen: vec![],
        final_estimates: vec![],
        single_estimates: vec![],
        checkpoint: None,
    };
    let bare = s.compute(&s.candidate(None, "bare", 0)?, "no_lens", false)?;
    let uniform = s.compute(&s.candidate(None, "uniform", 1)?, "uniform_control", false)?;
    let mut best = s.compute(&s.candidate(None, "design", 2)?, "initialization", false)?;
    let initial = best.clone();
    s.seen.push(contract::validate_coefficient_values(
        &s.scene,
        &best["candidate"]["coefficients_rad"],
    )?);
    let mut decision = 0;
    let mut stopped = "evaluation_limit";
    while s.count < s.maximum - 1 {
        s.check()?;
        if s.seconds - s.hooks.elapsed_seconds() <= s.reserve() + s.single() {
            stopped = "time_reserve_for_fresh_final";
            s.retain(stopped)?;
            break;
        }
        decision += 1;
        if decision > (s.maximum - 4) * 3 {
            s.retain("proposal_allowance_exhausted")?;
            return Err(ApiError::invalid(
                "ADO produced no new admissible vector within its bounded proposal allowance",
            ));
        }
        s.hooks.progress(&json!({"phase":"ado_proposal","evaluation":s.count,"evaluations":s.count,"maximum":s.maximum,"best_score":score(&best)}))?;
        let feedback = s.feedback(&best);
        let request = json!({"role":"geometry","model":model,"evidence":feedback,"schema":s.schema(),
            "master_seed":s.scene["optimization"]["seed"],"decision_index":decision,
            "timeout_seconds":(s.seconds-s.hooks.elapsed_seconds()-s.reserve()-s.single()).clamp(0.1,120.),
            "prompt_profile":"radome_phase_v1","response_envelope":"optional_yaml_fence"});
        let (proposal, receipt) = s.hooks.propose(&request)?;
        s.check()?;
        s.proposals.push(json!({"decision":decision,"proposal":proposal,"receipt":receipt,"feedback":feedback,"status":"received","values":proposal.get("values")}));
        s.retain("running")?;
        let i = s.proposals.len() - 1;
        if proposal
            .as_object()
            .is_none_or(|o| o.len() != 1 || !o.contains_key("values"))
        {
            s.proposals[i]["status"] = json!("schema_rejected");
            s.proposals[i]["reason"] = json!("Expected only the four-value vector");
            s.retain("invalid_proposal")?;
            return Err(ApiError::invalid(
                "ADO proposal must contain only the four bounded values",
            ));
        }
        let values = match contract::validate_coefficient_values(&s.scene, &proposal["values"]) {
            Ok(v) => v,
            Err(e) => {
                s.proposals[i]["status"] = json!("bounds_rejected");
                s.proposals[i]["reason"] = json!(e.message);
                s.retain("invalid_proposal")?;
                return Err(e);
            }
        };
        if s.seen.contains(&values) {
            s.proposals[i]["status"] = json!("duplicate_rejected");
            s.proposals[i]["reason"] = json!(
                "Exact coefficient vector was already evaluated; at least one coefficient must change by an allowed step"
            );
            s.retain("running")?;
            continue;
        }
        s.seen.push(values.clone());
        s.seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let result = s.compute(
            &s.candidate(Some(&values), "design", decision + 2)?,
            "ado_proposal",
            false,
        )?;
        s.proposals[i]["status"] = json!("evaluated");
        s.retain("running")?;
        if score(&result) > score(&best) {
            best = result;
        }
    }
    s.check()?;
    if !s.trace.iter().any(|v| v["kind"] == "ado_proposal") {
        s.retain("insufficient_time_for_required_proposal_and_final")?;
        return Err(ApiError::new(
            ErrorCode::Cancelled,
            "ADO budget cannot fit a design proposal and fresh final pass; checkpoint retained",
        ));
    }
    if s.seconds - s.hooks.elapsed_seconds() <= s.reserve() {
        s.retain("insufficient_time_for_fresh_final")?;
        return Err(ApiError::new(
            ErrorCode::Cancelled,
            "Insufficient time for fresh final evaluation; checkpoint retained",
        ));
    }
    let mut result = s.compute(&best["candidate"], "fresh_final", true)?;
    if (score(&result) - score(&best)).abs()
        > 1e-25_f64.max(1e-12 * score(&result).abs().max(score(&best).abs()))
    {
        return Err(ApiError::invalid(
            "Fresh final evaluation disagrees with retained candidate target field",
        ));
    }
    result["search"] = json!({"mode":"ado","evaluations":s.count,"maximum":s.maximum,"trace":s.trace,
        "baselines":{"no_lens":{"metrics":bare["metrics"],"candidate":bare["candidate"]},"uniform_control":{"metrics":uniform["metrics"],"candidate":uniform["candidate"]},"initialization":{"metrics":initial["metrics"],"candidate":initial["candidate"]}},
        "proposals":s.proposals,"stopped_reason":stopped,"best_score":score(&result),"final_fresh_evaluation":true,
        "optimization_scope":"four phase coefficients; every proposal evaluated over every logical cell"});
    Ok(result)
}
