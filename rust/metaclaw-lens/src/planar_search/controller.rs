//! Original bounded ADO orchestration. Hybrid searches analytical candidates,
//! then ranks two distinct finalists with fresh numerical PNGF evaluations.
use super::{candidate, metric, number, objectives, require, score, variables};
use crate::{planar_candidate, planar_contract, planar_geometry, planar_result};
use metaclaw_contracts::{ApiError, ErrorCode};
use serde_json::{Value, json};
use std::{cell::RefCell, collections::BTreeMap};
type Result<T> = std::result::Result<T, ApiError>;
fn sink_error(e: ApiError) -> ApiError {
    ApiError::new(
        ErrorCode::Io,
        format!("Required search evidence failed: {}", e.message),
    )
}

/// Fallible effects owned by the runtime. A failed evidence write is fatal.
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
    initial: Value,
    bounds: Vec<Value>,
    objectives: Vec<Value>,
    aggregation: String,
    selection: &'a Value,
    prefix: &'a str,
    created: &'a str,
    hooks: &'a mut dyn Hooks,
    count: u64,
    decisions: u64,
    maximum: u64,
    seconds: f64,
    scales: BTreeMap<String, f64>,
    measured: Vec<(String, f64)>,
    trace: Vec<Value>,
    baselines: Value,
    pool: Vec<(f64, Vec<f64>)>,
    seen: Vec<Vec<f64>>,
    best: Option<Value>,
    best_score: f64,
    fidelity: &'a str,
    finalists: Vec<(f64, Value)>,
}
impl Search<'_> {
    fn check(&mut self) -> Result<()> {
        self.hooks.check()?;
        require(
            self.hooks.elapsed_seconds().is_finite(),
            "Invalid owner clock",
        )?;
        if self.hooks.elapsed_seconds() >= self.seconds {
            return Err(ApiError::new(
                ErrorCode::Cancelled,
                "Search wall-time budget exhausted; checkpoint is incomplete",
            ));
        }
        Ok(())
    }
    fn remaining(&self) -> f64 {
        self.seconds - self.hooks.elapsed_seconds()
    }
    fn reserve(&self) -> f64 {
        let eligible: Vec<_> = self
            .measured
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "no_lens" | "uniform_control"))
            .collect();
        let maximum = if eligible.is_empty() {
            self.measured.iter().map(|(_, v)| *v).fold(0., f64::max)
        } else {
            eligible.iter().map(|(_, v)| *v).fold(0., f64::max)
        };
        maximum * 1.25 + 2.
    }
    fn snapshot(&self) -> Value {
        json!({"mode":"ado","requested_fidelity":self.fidelity,"seed":self.scene["optimization"]["seed"],"evaluations":self.count,"trace":self.trace,"complete":false})
    }
    fn retain(&mut self) -> Result<()> {
        self.hooks.retain(&self.snapshot()).map_err(sink_error)
    }
    fn evaluate(&mut self, scene: &Value, candidate: &Value) -> Result<Value> {
        self.evaluate_as(scene, candidate, if self.fidelity == "hybrid" { "analytical" } else { self.fidelity })
    }
    fn evaluate_as(&mut self, scene: &Value, candidate: &Value, fidelity: &str) -> Result<Value> {
        self.check()?;
        require(
            self.count < self.maximum,
            "No allowance remains for a fresh evaluation",
        )?;
        self.count += 1;
        let run_id = format!("{}-{:06}", self.prefix, self.count);
        let candidate_id = format!("{}-candidate-{:06}", self.prefix, self.count);
        let hooks = RefCell::new(&mut self.hooks);
        let failure = RefCell::new(None);
        let seconds = self.seconds;
        let count = self.count;
        let maximum = self.maximum;
        let evaluate = match fidelity {
            "analytical" => planar_result::evaluate,
            "pngf" => crate::pngf_result::evaluate,
            _ => return Err(ApiError::invalid("Unsupported physical search fidelity")),
        };
        let result = evaluate(
            scene,
            Some(candidate),
            planar_result::EvaluationIdentity {
                run_id: &run_id,
                new_candidate_id: &candidate_id,
                created_at: self.created,
            },
            &mut || {
                if let Some(e) = failure.borrow_mut().take() {
                    return Err(e);
                }
                let mut h = hooks.borrow_mut();
                h.check()?;
                if h.elapsed_seconds() >= seconds {
                    return Err(ApiError::new(
                        ErrorCode::Cancelled,
                        "Search deadline during evaluation",
                    ));
                }
                Ok(())
            },
            &mut |mut v| {
                v["evaluations"] = json!(count);
                v["maximum"] = json!(maximum);
                if let Err(e) = hooks.borrow_mut().progress(&v) {
                    *failure.borrow_mut() = Some(sink_error(e));
                }
            },
        )?;
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        self.check()?;
        Ok(result)
    }
    fn compute(
        &mut self,
        scene: &Value,
        candidate: &Value,
        kind: &str,
        vector: Option<&[f64]>,
    ) -> Result<(Value, f64)> {
        let started = self.hooks.elapsed_seconds();
        let result = self.evaluate(scene, candidate)?;
        self.measured
            .push((kind.into(), self.hooks.elapsed_seconds() - started));
        for obj in &self.objectives {
            let name = obj["metric"].as_str().unwrap();
            self.scales.entry(name.into()).or_insert(
                metric(&result, name, &self.aggregation, false)?
                    .abs()
                    .max(1e-20),
            );
        }
        let (score, targets) = score(&result, &self.objectives, &self.scales, &self.aggregation)?;
        self.trace.push(json!({"evaluation":self.count,"kind":kind,"candidate_id":result["candidate"]["id"],
            "score":score,"metrics":result["metrics"],"targets_met":targets,"fidelity":result["fidelity"],"values":vector,
            "elapsed_seconds":self.hooks.elapsed_seconds()}));
        if !matches!(kind, "no_lens" | "uniform_control")
            && result["constraints"]["feasible"] == true
            && score > self.best_score
        {
            self.best_score = score;
            self.best = Some(result.clone());
        }
        if !matches!(kind, "no_lens" | "uniform_control") && result["constraints"]["feasible"] == true {
            // Finalist ranking needs its physical input and scalar feedback,
            // never another copy of the full observation fields.
            self.finalists.push((score, json!({"scene":result["scene"],
                "candidate":result["candidate"],"metrics":result["metrics"],"run_id":result["run_id"]})));
            self.finalists.sort_by(|a, b| b.0.total_cmp(&a.0));
            self.finalists.truncate(3);
        }
        self.retain()?;
        if let Some(best) = &self.best {
            self.hooks
                .checkpoint(best, &self.snapshot())
                .map_err(sink_error)?;
        }
        self.hooks
            .progress(
                &json!({"phase":"inverse_design","evaluations":self.count,"maximum":self.maximum,
            "best_score":self.best.as_ref().map(|_|self.best_score),"search_mode":"ado"}),
            )
            .map_err(sink_error)?;
        Ok((result, score))
    }
    fn baselines(&mut self) -> Result<()> {
        let mut bare = self.scene.clone();
        bare.as_object_mut().unwrap().remove("initial_candidate");
        for beam in bare["beams"].as_array_mut().unwrap() {
            let goal = planar_geometry::goal_points(&self.scene, beam)?;
            beam["goal"]["points_m"] = json!(goal.points);
            beam["goal"]["weights"] = json!(goal.weights);
            beam["goal"]["reference"] = json!("world");
        }
        bare["lenses"] = json!([]);
        let compiled = planar_candidate::compile_candidate(
            &bare,
            None,
            &format!("{}-bare", self.prefix),
            &mut || self.hooks.check(),
        )?;
        let (v, _) = self.compute(&bare, &compiled, "no_lens", None)?;
        self.baselines["no_lens"] =
            json!({"candidate":v["candidate"],"metrics":v["metrics"],"fidelity":v["fidelity"]});
        let uniform = planar_candidate::uniform_control(&self.initial)?;
        let scene = self.scene.clone();
        let (v, _) = self.compute(&scene, &uniform, "uniform_control", None)?;
        self.baselines["uniform_control"] =
            json!({"candidate":v["candidate"],"metrics":v["metrics"],"fidelity":v["fidelity"]});
        let vector = self
            .bounds
            .iter()
            .map(|v| number(&v["initial"]))
            .collect::<Result<Vec<_>>>()?;
        let initial = self.initial.clone();
        let (v, score) =
            self.compute(&scene, &initial, "analytical_initialization", Some(&vector))?;
        self.baselines["initialization"] =
            json!({"candidate":v["candidate"],"metrics":v["metrics"],"fidelity":v["fidelity"]});
        self.seen.push(vector.clone());
        self.pool.push((score, vector));
        Ok(())
    }
    fn feedback(&self) -> Result<Value> {
        let best = self
            .best
            .as_ref()
            .ok_or_else(|| ApiError::invalid("No feasible initialization"))?;
        let vector = &self
            .pool
            .iter()
            .reduce(|a, b| if b.0 > a.0 { b } else { a })
            .unwrap()
            .1;
        let rejections = self
            .trace
            .iter()
            .filter(|v| {
                matches!(
                    v["kind"].as_str(),
                    Some("duplicate_proposal" | "invalid_proposal" | "rejected_physical_candidate")
                )
            })
            .cloned()
            .collect::<Vec<_>>();
        let evaluated = self
            .trace
            .iter()
            .filter(|v| v.get("evaluation").is_some())
            .cloned()
            .collect::<Vec<_>>();
        Ok(
            json!({"operation":"lens bounded physical variable proposal","variables":self.bounds,
            "best_values":vector,"best_metrics":best["metrics"],"evaluated_vectors":self.seen,
            "required_change":"Propose one untested bounded fabrication-lattice vector. Do not repeat the best vector or any evaluated/rejected vector.",
            "recent_rejections":rejections[rejections.len().saturating_sub(3)..],"last_evaluations":evaluated[evaluated.len().saturating_sub(3)..],
            "forbidden":"No score, normalization, materials, targets or budget edits"}),
        )
    }
    fn proposals(&mut self) -> Result<&'static str> {
        let mut rejected = 0;
        let reserve_count = if self.fidelity == "hybrid" { 3 } else { 1 };
        while self.count < self.maximum - reserve_count {
            self.check()?;
            if self.remaining() <= (if self.fidelity == "hybrid" { 4. } else { 2. }) * self.reserve() {
                return Ok("time_reserve_for_fresh_final");
            }
            self.decisions += 1;
            self.hooks.progress(&json!({"phase":"ado_proposal","evaluations":self.count,"maximum":self.maximum,"best_score":self.best_score})).map_err(sink_error)?;
            let feedback = self.feedback()?;
            let request = json!({"role":"geometry","model":self.selection["model"],"evidence":feedback,
                "schema":{"type":"object","additionalProperties":false,"required":["values"],"properties":{"values":{"type":"array","minItems":self.bounds.len(),"maxItems":self.bounds.len(),"items":{"type":"number"}}}},
                "master_seed":self.scene["optimization"]["seed"],"decision_index":self.decisions,
                "timeout_seconds":(self.remaining()-self.reserve()).clamp(0.1,120.),"response_envelope":"optional_yaml_fence"});
            let (proposal, receipt) = self.hooks.propose(&request)?;
            self.check()?;
            require(
                proposal
                    .as_object()
                    .is_some_and(|o| o.len() == 1 && o.contains_key("values")),
                "ADO proposal does not match the closed physical-variable schema.",
            )?;
            let values = proposal["values"].as_array().ok_or_else(|| {
                ApiError::invalid(
                    "ADO proposal does not match the closed physical-variable schema.",
                )
            })?;
            require(
                values.len() == self.bounds.len(),
                "ADO proposal does not match the closed physical-variable schema.",
            )?;
            self.trace
                .push(json!({"kind":"ado_proposal","receipt":receipt,"feedback":feedback}));
            self.retain()?;
            let mut invalid = Vec::new();
            for (v, b) in values.iter().zip(&self.bounds) {
                let (lower, upper, step) = (number(&b["lower"])?, number(&b["upper"])?, number(&b["step"])?);
                let valid = number(v).is_ok_and(|v| {
                    let lattice = (v - lower) / step;
                    v >= lower && v <= upper && (lattice - lattice.round_ties_even()).abs() <= 1e-6
                });
                if !valid {
                    invalid.push(b["path"].as_str().unwrap_or_default());
                }
            }
            if !invalid.is_empty() {
                // Fail closed per proposal: never evaluated, snapped or replaced;
                // the model sees the rejection and the shared allowance bounds retries.
                let reason = format!("Outside declared bounds or fabrication steps for {}; not evaluated. Propose lower + k*step values within [lower, upper].", invalid.join(", "));
                self.trace.push(json!({"kind":"invalid_proposal","decision":self.decisions,"values":values,"reason":reason}));
                self.retain()?;
                rejected += 1;
                if rejected > 30.max(self.maximum * 5) {
                    return Ok("proposal_allowance_exhausted");
                }
                continue;
            }
            let vector = values.iter().map(number).collect::<Result<Vec<_>>>()?;
            if self.seen.contains(&vector) {
                self.trace.push(json!({"kind":"duplicate_proposal","decision":self.decisions,"values":vector,"reason":"Already evaluated or rejected; propose a different feasible physical vector"}));
                self.retain()?;
                rejected += 1;
                if rejected > 30.max(self.maximum * 5) {
                    return Ok("design_space_exhausted");
                }
                continue;
            }
            self.seen.push(vector.clone());
            self.seen.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let proposed = candidate(
                &self.scene,
                &self.initial,
                &self.bounds,
                &vector,
                self.count + 1,
                &mut || self.hooks.check(),
            );
            let evaluated =
                proposed.and_then(|(s, c)| self.compute(&s, &c, "proposal", Some(&vector)));
            match evaluated {
                Ok((_, score)) => {
                    self.pool.push((score, vector));
                    self.pool.sort_by(|a, b| b.0.total_cmp(&a.0));
                    self.pool.truncate(8);
                }
                Err(e) if e.code == ErrorCode::InvalidInput => {
                    self.trace.push(json!({"kind":"rejected_physical_candidate","reason":e.message,"values":vector}));
                    self.retain()?;
                    rejected += 1;
                    if rejected > 30.max(self.maximum * 5) {
                        return Ok("no_further_feasible_candidates");
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok("evaluation_limit")
    }
}
fn relative_change(before: &Value, after: &Value) -> Result<f64> {
    let old = before["records"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Retained records missing"))?;
    let new = after["records"]
        .as_array()
        .ok_or_else(|| ApiError::invalid("Fresh records missing"))?;
    require(old.len() == new.len(), "Fresh record count differs")?;
    let mut maximum: f64 = 0.;
    for (a, b) in old.iter().zip(new) {
        for field in ["tx_bare", "tx_lens", "rx_bare", "rx_lens"] {
            let mut delta = 0.;
            let mut norm = 0.;
            for part in ["real", "imag"] {
                let left = a["fields"][field][part]
                    .as_array()
                    .ok_or_else(|| ApiError::invalid("Retained field absent"))?;
                let right = b["fields"][field][part]
                    .as_array()
                    .ok_or_else(|| ApiError::invalid("Fresh field absent"))?;
                require(left.len() == right.len(), "Fresh field shape differs")?;
                for (l, r) in left.iter().zip(right) {
                    for axis in 0..3 {
                        let x = number(&l[axis])?;
                        let y = number(&r[axis])?;
                        delta += (x - y).powi(2);
                        norm += x * x;
                    }
                }
            }
            let relative = delta.sqrt() / norm.sqrt().max(1e-30);
            require(relative.is_finite(), "Invalid field norm")?;
            maximum = maximum.max(relative);
        }
    }
    require(
        maximum <= 1e-10,
        "Fresh final complex fields exceed original repeatability tolerance",
    )?;
    Ok(maximum)
}
/// Three physical baselines, bounded model proposals and a new complete final
/// evaluation. The caller must supply sanitized model identity, never secrets.
pub fn optimize(
    scene: &Value,
    selection: &Value,
    prefix: &str,
    created: &str,
    hooks: &mut dyn Hooks,
) -> Result<Value> {
    optimize_with_fidelity(scene, selection, prefix, created, "analytical", hooks)
}
/// PNGF evaluates every candidate numerically. Hybrid preserves the original
/// analytical search followed by two physical finalists and a fresh final solve.
pub fn optimize_with_fidelity(
    scene: &Value,
    selection: &Value,
    prefix: &str,
    created: &str,
    fidelity: &str,
    hooks: &mut dyn Hooks,
) -> Result<Value> {
    require(matches!(fidelity, "analytical" | "pngf" | "hybrid"), "Unsupported search fidelity")?;
    let scene = planar_contract::validate_scene(scene)?;
    require(
        selection["model"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty() && s.len() <= 256),
        "Explicit saved model required",
    )?;
    require(
        !prefix.is_empty() && prefix.len() <= 150 && !created.is_empty() && created.len() <= 256,
        "Bounded fresh run identities required",
    )?;
    let initial = planar_candidate::compile_candidate(
        &scene,
        None,
        &format!("{prefix}-initial"),
        &mut || hooks.check(),
    )?;
    let bounds = variables(&scene, &initial)?;
    require(
        !bounds.is_empty(),
        "An unlocked bounded physical variable is required",
    )?;
    let objectives = objectives(&scene)?;
    require(fidelity == "analytical" || !objectives.iter().any(|v| v["metric"] == "local_slab_transmission_fraction"),
        "Local slab transmission is an analytical diagnostic, not solved PNGF transmission efficiency")?;
    let maximum = scene["optimization"]["max_evaluations"]
        .as_u64()
        .ok_or_else(|| ApiError::invalid("Integer evaluation allowance required"))?;
    require(
        maximum >= if fidelity == "hybrid" { 7 } else { 5 },
        "Allow three baselines, a proposal and fresh final evaluation, plus two physical finalists for Hybrid",
    )?;
    let mut s = Search {
        aggregation: scene["optimization"]["aggregation"]
            .as_str()
            .unwrap()
            .into(),
        seconds: number(&scene["optimization"]["max_seconds"])?,
        scene,
        initial,
        bounds,
        objectives,
        selection,
        prefix,
        created,
        hooks,
        count: 0,
        decisions: 0,
        maximum,
        scales: BTreeMap::new(),
        measured: vec![],
        trace: vec![],
        baselines: json!({}),
        pool: vec![],
        seen: vec![],
        best: None,
        best_score: f64::NEG_INFINITY,
        fidelity,
        finalists: vec![],
    };
    s.baselines()?;
    let stopped = match s.proposals() {
        Ok(reason) => reason,
        Err(e)
            if s.best.is_some()
                && matches!(
                    e.code,
                    ErrorCode::InvalidInput
                        | ErrorCode::NativeFailure
                        | ErrorCode::ResourceUnavailable
                ) =>
        {
            s.trace
                .push(json!({"kind":"search_failure","error":e.message}));
            s.retain()?;
            "model_or_solver_failure"
        }
        Err(e) => return Err(e),
    };
    s.check()?;
    if fidelity == "hybrid" {
        require(s.finalists.len() >= 2, "Hybrid requires two distinct feasible physical finalists; no validated search claimed")?;
        let mut qualified = Vec::new();
        for (_, finalist) in s.finalists.iter().take(2).cloned().collect::<Vec<_>>() {
            s.check()?;
            if s.remaining() <= s.reserve() {
                return Err(ApiError::new(ErrorCode::Cancelled, "Insufficient time for Hybrid validation and fresh final evaluation; checkpoint retained"));
            }
            let started = s.hooks.elapsed_seconds();
            let mut physical = s.evaluate_as(&finalist["scene"], &finalist["candidate"], "pngf")?;
            require(physical["candidate"] == finalist["candidate"] && physical["scene"] == finalist["scene"], "Hybrid physical finalist differs from analytical candidate")?;
            s.measured.push(("physical_validation".into(), s.hooks.elapsed_seconds() - started));
            physical["analytical_metrics"] = finalist["metrics"].clone();
            physical["analytical_evaluation_id"] = finalist["run_id"].clone();
            let (score, _) = score(&physical, &s.objectives, &s.scales, &s.aggregation)?;
            s.trace.push(json!({"kind":"physical_final_validation","candidate_id":physical["candidate_id"],"metrics":physical["metrics"],
                "analytical_metrics":finalist["metrics"],"analytical_evaluation_id":finalist["run_id"],"physical_evaluation_id":physical["run_id"],
                "score":score,"evaluation":s.count,"fidelity":"pngf"}));
            s.retain()?;
            qualified.push((score, physical));
        }
        s.best = qualified.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).map(|v| v.1);
    }
    let prior = s
        .best
        .clone()
        .ok_or_else(|| ApiError::invalid("No feasible physical candidate was evaluated"))?;
    if s.remaining() <= s.reserve() {
        return Err(ApiError::new(
            ErrorCode::Cancelled,
            "Insufficient time for a fresh final evaluation; checkpoint retained",
        ));
    }
    let mut best = s.evaluate_as(&prior["scene"], &prior["candidate"], if fidelity == "hybrid" { "pngf" } else { fidelity })?;
    if fidelity == "hybrid" {
        best["fidelity"] = json!("hybrid");
        best["analytical_metrics"] = prior["analytical_metrics"].clone();
        best["provenance"]["hybrid_mode"] = json!("search_finalists");
        best["provenance"]["hybrid_candidate_identical"] = json!(true);
        best["provenance"]["hybrid_fresh_evaluations"] = json!(1);
        best["provenance"]["hybrid_analytical_evaluation_id"] = prior["analytical_evaluation_id"].clone();
    }
    let maximum_change = relative_change(&prior, &best)?;
    let (final_score, targets_met) = score(&best, &s.objectives, &s.scales, &s.aggregation)?;
    let receipt = json!({"performed":true,"candidate_id":best["candidate_id"],"previous_evaluation_id":prior["run_id"],"fresh_evaluation_id":best["run_id"],"candidate_result_cache_used":false,
        "fresh_pngf_source_solve":fidelity != "analytical","maximum_relative_complex_field_change":maximum_change,"relative_repeatability_tolerance":1e-10});
    s.trace.push(json!({"kind":"fresh_final_evaluation","evaluation":s.count,"candidate_id":best["candidate_id"],"score":final_score,"metrics":best["metrics"],"fidelity":fidelity,"receipt":receipt,"elapsed_seconds":s.hooks.elapsed_seconds()}));
    s.retain()?;
    let summary = best
        .get("target_summary")
        .cloned()
        .unwrap_or(json!({"overall":"unspecified","declared_targets":0,"met":0,"not_met":0}));
    best["evaluated_scene"] = best["scene"].clone();
    best["source_scene"] = s.scene;
    best["baselines"] = s.baselines;
    best["search"] = json!({"mode":"ado","requested_fidelity":fidelity,"seed":best["source_scene"]["optimization"]["seed"],"evaluations":s.count,"model_decisions":s.decisions,"stop_reason":stopped,
        "elapsed_seconds":s.hooks.elapsed_seconds(),"targets_met":targets_met,"target_status":summary["overall"],"target_summary":summary,"trace":s.trace,"optimized_variables":s.bounds,"fresh_final_evaluation":receipt,
        "claim":"Completed search is separate from satisfied targets; no unmeasured ADO improvement claim.",
        "model_selection":{"provider":selection.get("provider").unwrap_or(&json!("ollama")),"preset_id":selection.get("preset_id"),"model":selection["model"],"endpoint_origin":selection["endpoint_origin"],"selection_source":"existing configured runtime model; no fallback or settings mutation"}});
    Ok(best)
}
