//! Complete general-output mode admission. The cache contains factors, policy
//! and closed-run qualification, never dynamic state or production answers.
use super::{
    CleanupOwner, Engine, PROGRESS_STEPS, Result, advance_block, cancelled_result, emit, interruption,
    retire_unpublished,
};
use crate::{
    artifact::write_json,
    harp::modes::Ptx,
    scene_output::{SceneOutputs, comparison::Comparison},
};
use metaclaw_harp::{
    local_coupling::qualification::Mode,
    scene::{
        ScenePlan,
        modes::{
            Policy, PreparedModes, Request, ReusableModes, mode_name, qualification_binding,
            select_mode,
        },
    },
};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub(super) struct Cache {
    key: Value,
    factors: Vec<ReusableModes>,
    selected: Mode,
    receipt: Value,
}
pub(super) fn retire_unpublished_origin(cache: &mut Option<Cache>, run: &str) {
    if cache
        .as_ref()
        .is_some_and(|c| c.receipt["native_run_id"] == run)
    {
        *cache = None;
    }
}
pub(super) struct Execution<'a> {
    pub plan: &'a ScenePlan,
    pub fence_steps: usize,
    pub policy: &'a Policy,
    pub run: &'a str,
    pub out: &'a Path,
    pub ptx: Ptx<'a>,
    pub device: i32,
    pub cap: usize,
    pub cancel: &'a AtomicBool,
    pub deadline: Instant,
    pub owner: &'a mut CleanupOwner<Engine>,
    pub total_steps: &'a mut usize,
    pub completed_forwards: &'a mut Vec<Value>,
    pub interrupted: Option<&'static str>,
}
struct Pass {
    mode: Mode,
    comparison: Comparison,
    cost_s: f64,
    common_preparation_s: f64,
    common_storage_rebuilt: bool,
    result: Value,
}
fn selection_cost_s(cost_s: f64, common_preparation_s: f64, preparation_is_sunk: bool) -> f64 {
    if preparation_is_sunk {
        cost_s - common_preparation_s
    } else {
        cost_s
    }
}
/// A different copper candidate invalidates trajectory qualification, but can
/// retain immutable factors when its exact local operator rebind succeeds.
/// Materials/source/grid/clock/output or mode policy changes start fresh.
fn same_factor_family(a: &Value, b: &Value) -> bool {
    a.as_object().is_some_and(|v| v.len() == 3)
        && b.as_object().is_some_and(|v| v.len() == 3)
        && a.get("scene").is_some()
        && a.get("settings").is_some()
        && a["scene"] == b["scene"]
        && a["settings"] == b["settings"]
}
/// All names are fixed, origin-request-relative output roles. Reused requests
/// point to the original request; they never claim fresh reference production.
fn reference_artifacts(mode: Mode) -> Value {
    let prefix = format!("qualification-{}", mode_name(mode));
    json!({"native":format!("{prefix}/native.npz"),"payload":format!("{prefix}/payload.npz"),"receipt":format!("{prefix}/RESULT.json")})
}
fn append_production_cost(result: &mut Value, seconds: f64, scope: &Value) -> Result<()> {
    if !seconds.is_finite()
        || seconds <= 0.
        || result.get("production_complete_evaluation").is_some()
    {
        return Err("invalid or duplicate post-write production clock".into());
    }
    result["production_complete_evaluation"] =
        json!({"seconds":seconds,"receipt":"MODE_COST.json","scope":scope});
    Ok(())
}

impl Execution<'_> {
    fn check(&mut self) -> Result<()> {
        if let Some(reason) = interruption(
            self.cancel.load(Ordering::Acquire),
            Instant::now(),
            self.deadline,
        ) {
            self.interrupted = Some(reason);
            return Err(reason.into());
        }
        Ok(())
    }
    pub(super) fn run(mut self, cache: &mut Option<Cache>) -> Result<Value> {
        let result = self.run_inner(cache);
        if let Some(reason) = self.interrupted {
            if let Some(owner) = self.owner.value.as_mut() {
                owner.reset()?;
            }
            self.owner.close(Engine::close)?;
            retire_unpublished(self.out)?;
            let result =
                cancelled_result(self.run, reason, *self.total_steps, self.completed_forwards);
            write_json(&self.out.join("CANCELLED.json"), &result)?;
            return Ok(result);
        }
        result
    }
    fn run_inner(&mut self, cache: &mut Option<Cache>) -> Result<Value> {
        self.check()?;
        let key = qualification_binding(self.plan);
        let reused = cache.as_ref().is_some_and(|v| v.key == key);
        if !reused {
            // Retire incompatible in-memory proof. Its historical receipts are
            // immutable; no answer or reference output enters the next solve.
            let prior = cache.take().filter(|v| same_factor_family(&v.key, &key));
            let factor_origin = prior.as_ref().map(|v| v.receipt["native_run_id"].clone());
            let start = Instant::now();
            let mut factors = Vec::with_capacity(self.plan.forward_count());
            let mut preparation = vec![];
            let mut smaller_everywhere = true;
            let mut retained_estimate = 0usize;
            let host_cap = self.plan.effective_settings()["host_memory_bytes"]
                .as_u64()
                .ok_or("host cap")? as usize;
            let current = crate::driver::host_available_memory()? as usize;
            let available = host_cap.min(current.saturating_sub(256 * 1024 * 1024));
            let grid = self.plan.resource()["estimated_host_bytes"]
                .as_u64()
                .ok_or("host estimate")? as usize;
            let upper_n = (self.plan.resource()["source_edge_count"]
                .as_u64()
                .ok_or("source edge count")? as usize)
                .saturating_add(6 * self.policy.nodes().map_or(0, <[[usize; 3]]>::len))
                .min(512);
            let scratch = upper_n
                .checked_mul(upper_n)
                .and_then(|n| n.checked_mul(640))
                .ok_or("local scratch estimate overflow")?;
            if grid.checked_add(scratch).is_none_or(|x| x > available) {
                return Err("local factor preparation exceeds current/admitted host memory".into());
            }
            let passes = if self.policy.request() == Request::Hybrid {
                3usize
            } else {
                4
            };
            let storage = self.plan.resource()["estimated_storage_bytes"]
                .as_u64()
                .ok_or("storage estimate")?;
            let storage_cap = self.plan.effective_settings()["storage_bytes"]
                .as_u64()
                .ok_or("storage cap")?;
            if storage
                .checked_mul(passes as u64)
                .is_none_or(|x| x > storage_cap)
            {
                return Err("complete mode references and production exceed storage budget".into());
            }
            for index in 0..self.plan.forward_count() {
                self.check()?;
                let prepared = self.plan.prepare_forward(index)?;
                if grid
                    .checked_add(retained_estimate)
                    .and_then(|x| x.checked_add(scratch))
                    .is_none_or(|x| x > available)
                {
                    return Err(
                        "remaining factor preparation exceeds current/admitted host memory".into(),
                    );
                }
                let previous = prior.as_ref().and_then(|v| v.factors.get(index));
                // This is the original complete physical bind, not a serialized
                // claim that two edits share an operator. An incompatible local
                // region fails without receiving the prior trajectory proof.
                let local = PreparedModes::prepare(&prepared, self.policy, previous)?;
                let n = local.local_preparation().local_states();
                // Conservative retained factors + bases bound; temporary grid
                // storage is separately charged and only one forward is live.
                retained_estimate = retained_estimate
                    .checked_add(
                        n.checked_mul(n)
                            .and_then(|v| v.checked_mul(320))
                            .ok_or("local memory overflow")?,
                    )
                    .ok_or("factor memory overflow")?;
                if grid
                    .checked_add(retained_estimate)
                    .is_none_or(|x| x > available)
                {
                    return Err("local factor cache exceeds current/admitted host memory".into());
                }
                smaller_everywhere &= local.is_reduction();
                let reusable = local.reusable();
                let factor_reused = previous.is_some_and(|v| v.shares_factor_storage(&reusable));
                let mut row = local.receipt().clone();
                row["factor_storage_reused_from_previous_design"] = json!(factor_reused);
                row["factor_preparation_origin_native_run_id"] = if factor_reused {
                    factor_origin.clone().unwrap_or(Value::Null)
                } else {
                    Value::Null
                };
                preparation.push(row);
                factors.push(reusable);
            }
            let preparation_s = start.elapsed().as_secs_f64();
            self.check()?;
            let mut rows = vec![];
            let mut selected = Mode::Direct;
            let mut qualified_steps = 0usize;
            let reduced_requested = matches!(
                self.policy.request(),
                Request::HybridResponse | Request::Adaptive
            );
            let fallback = if reduced_requested && !smaller_everywhere {
                Some(
                    "at least one complete forward has no smaller executable local representation; Direct selected before reference propagation",
                )
            } else {
                None
            };
            if fallback.is_none() {
                let mut references = Vec::new();
                for mode in [Mode::Direct, Mode::Hybrid, Mode::Reduced] {
                    if mode == Mode::Reduced && !reduced_requested {
                        continue;
                    }
                    self.check()?;
                    let path = self.out.join(format!("qualification-{}", mode_name(mode)));
                    std::fs::create_dir(&path)?;
                    references.push(self.pass(mode, &factors, &path, true, None)?);
                    qualified_steps = qualified_steps
                        .checked_add(self.plan.steps_per_forward() * self.plan.forward_count())
                        .ok_or("qualification clock overflow")?;
                }
                // A rebuilt owner makes setup recurring for the forward
                // roster. Charge it for every alternative, including an
                // earlier pass whose owner was retired at a later boundary.
                let preparation_is_sunk =
                    !references.iter().any(|pass| pass.common_storage_rebuilt);
                let direct = &references[0].comparison;
                let hybrid = &references[1].comparison;
                let mut hybrid_ok = false;
                let mut reduced_ok = false;
                for pass in &references {
                    let d = pass.comparison.versus(direct)?;
                    let h = pass.comparison.versus(hybrid)?;
                    let ok = pass.mode == Mode::Direct
                        || metaclaw_harp::scene::comparison::admitted_outputs(&d, &h, self.policy);
                    if pass.mode == Mode::Hybrid {
                        hybrid_ok = ok;
                    }
                    if pass.mode == Mode::Reduced {
                        reduced_ok = ok;
                    }
                    rows.push(json!({"mode":mode_name(pass.mode),"admitted":ok,
                        "native_run_id":pass.result["native_run_id"],"artifacts":reference_artifacts(pass.mode),
                        "versus_direct":{"complex_s11_max":d.complex_s11_max,"field_group_relative_max":d.field_group_relative_max},
                        "versus_hybrid":{"complex_s11_max":h.complex_s11_max,"field_group_relative_max":h.field_group_relative_max},
                        "complete_evaluation_s":pass.cost_s,"common_execution_preparation_s":pass.common_preparation_s,
                        "common_storage_rebuilt":pass.common_storage_rebuilt,"common_execution_preparation_is_sunk":preparation_is_sunk,
                        "remaining_complete_evaluation_s":selection_cost_s(pass.cost_s,pass.common_preparation_s,preparation_is_sunk),
                        "cost_scope":"physical coefficient preparation, factor rebind, mode graph/allocation preparation, reset, propagation, finite checks, complete application extraction and durable artifacts/readback; recurring common setup charged for all alternatives if any reference owner rebuilds; otherwise retained common preparation is sunk",
                        "native_forward_count":self.plan.forward_count(),"physical_steps":self.plan.steps_per_forward()*self.plan.forward_count()}));
                }
                selected = select_mode(
                    self.policy.request(),
                    hybrid_ok,
                    reduced_ok,
                    &references
                        .iter()
                        .map(|p| {
                            (
                                p.mode,
                                selection_cost_s(
                                    p.cost_s,
                                    p.common_preparation_s,
                                    preparation_is_sunk,
                                ),
                            )
                        })
                        .collect::<Vec<_>>(),
                )?;
            }
            let receipt = json!({"schema":"metaclaw.scene-local-qualification/1","source":"fresh_owned_complete_application_runs",
                "native_run_id":self.run,"requested_mode":self.policy.request().name(),"selected_mode":mode_name(selected),
                "input_binding":key,"reference_path_base":"qualification origin request directory",
                "local_preparation":preparation,"local_preparation_s":preparation_s,"conservative_factor_cache_bytes":retained_estimate,
                "complete_reference_trials":rows,"reference_physical_steps":qualified_steps,"shared_preparation_and_qualification_s":start.elapsed().as_secs_f64(),
                "complex_s11_limit":self.policy.trajectory_limit(),"exterior_field_group_relative_limit":0.05,"fallback_reason":fallback,
                "prior_design_trajectory_reused":false,"prior_design_factor_origin_native_run_id":factor_origin,
                "selection_scope":"remaining complete evaluation; common context/buffer/module preparation deducted only when no reference owner rebuilds; any rebuild charges recurring setup for all alternatives; entire frequency roster and sparse field output; all raw incurred costs and rejected trials retained",
                "physical_accuracy_qualified":false,"whole_device_family_admitted":false});
            write_json(&self.out.join("QUALIFICATION.json"), &receipt)?;
            let reopened: Value =
                serde_json::from_slice(&std::fs::read(self.out.join("QUALIFICATION.json"))?)?;
            if reopened != receipt {
                return Err("qualification durable readback differs".into());
            }
            *cache = Some(Cache {
                key,
                factors,
                selected,
                receipt,
            });
        }
        let cache = cache.as_ref().ok_or("missing in-process proof")?;
        self.check()?;
        let mode_plan = json!({"requested":self.policy.request().name(),"executed":mode_name(cache.selected),
            "qualification_reused":reused,"qualification_binding":"exact in-process physical scene/selected metal/source/clock/output settings and fixed worker/device/PTX; resource ceilings rechecked",
            "qualification_origin":{"native_run_id":cache.receipt["native_run_id"],"qualification_receipt":"QUALIFICATION.json",
                "cache_scope":"same worker process, device and loaded PTX; exact input_binding; no persisted token import"},
            "qualification":cache.receipt,"production_complete_cost_receipt":"MODE_COST.json","fresh_production_state":true});
        let pass = self.pass(
            cache.selected,
            &cache.factors,
            self.out,
            false,
            Some(&mode_plan),
        )?;
        let mut result = pass.result;
        let cost = json!({"production_complete_evaluation_s":pass.cost_s,"common_execution_preparation_s":pass.common_preparation_s,"scope":"through application artifacts/result write/readback and final explicit request owner close; excludes subsequent mode-cost and DELIVERY writes"});
        write_json(&self.out.join("MODE_COST.json"), &cost)?;
        // RESULT's existing top-level values remain immutable. The host checks
        // each against the terminal event; post-write clocks are additive.
        append_production_cost(&mut result, pass.cost_s, &cost["scope"])?;
        Ok(result)
    }
    fn pass(
        &mut self,
        mode: Mode,
        factors: &[ReusableModes],
        directory: &Path,
        qualification: bool,
        mode_metadata: Option<&Value>,
    ) -> Result<Pass> {
        let started = Instant::now();
        let mut common_preparation_s = 0.;
        let mut common_storage_rebuilt = false;
        let mut collected = SceneOutputs::new(self.plan)?;
        let run = if qualification {
            format!("{}-q-{}", self.run, mode_name(mode))
        } else {
            self.run.into()
        };
        for (index, factor) in factors.iter().enumerate() {
            self.check()?;
            let start = Instant::now();
            let prepared = self.plan.prepare_forward(index)?;
            let local = if mode == Mode::Direct {
                None
            } else {
                Some(PreparedModes::prepare(
                    &prepared,
                    self.policy,
                    Some(factor),
                )?)
            };
            self.check()?;
            let previous = self.owner.value.take();
            let had_previous = previous.is_some();
            let mut common_storage_reused = false;
            self.owner.acquire(|| {
                let ptx = Ptx {
                    fields: self.ptx.fields,
                    local: self.ptx.local,
                    hybrid: self.ptx.hybrid,
                };
                match previous {
                    Some(engine) => {
                        let (engine, reused) = engine.reconfigure(
                            &prepared,
                            local.as_ref(),
                            mode,
                            ptx,
                            self.device,
                            self.cap,
                        )?;
                        common_storage_reused = reused;
                        Ok(engine)
                    }
                    None => match local.as_ref() {
                        None => Engine::direct(&prepared, ptx.fields, self.device, self.cap),
                        Some(local) => Engine::local(local, mode, ptx, self.device, self.cap),
                    },
                }
            })?;
            common_storage_rebuilt |= had_previous && !common_storage_reused;
            let owner = self.owner.value.as_mut().ok_or("missing owner")?;
            let shared_preparation_s = owner.take_common_preparation_s();
            common_preparation_s += shared_preparation_s;
            owner.reset()?;
            let preparation_s = start.elapsed().as_secs_f64();
            let mut steps = 0;
            while steps < self.plan.steps_per_forward() {
                self.check()?;
                let block = advance_block(steps, self.plan.steps_per_forward(), self.fence_steps, None);
                self.owner
                    .value
                    .as_mut()
                    .ok_or("missing owner")?
                    .advance(block)?;
                steps += block;
                *self.total_steps = self
                    .total_steps
                    .checked_add(block)
                    .ok_or("physical step count overflow")?;
                if steps % PROGRESS_STEPS == 0 || steps == self.plan.steps_per_forward() {
                    emit(
                        json!({"event":"progress","request_id":self.run,"forward_index":index,"forward_count":self.plan.forward_count(),
                        "mode":mode_name(mode),"qualification":qualification,"completed_steps":steps,"completed_steps_total":self.total_steps}),
                    );
                }
            }
            self.check()?;
            let owner = self.owner.value.as_ref().ok_or("missing owner")?;
            owner.verify_finite()?;
            let raw = owner.outputs()?;
            collected.collect(
                self.plan,
                &prepared,
                &raw,
                &run,
                preparation_s,
                owner.allocated_bytes(),
            )?;
            collected.annotate_last_mode(
                mode_name(mode),
                local.as_ref().map_or(&Value::Null, PreparedModes::receipt),
            )?;
            if let Some(receipt) = collected.forwards.last_mut() {
                receipt["common_storage_reused"] = json!(common_storage_reused);
                receipt["common_execution_preparation_s"] = json!(shared_preparation_s);
                receipt["cuda_initialization_timing"] = json!(owner.initialization_timing());
                receipt["kernel_loads"] = json!(owner.kernel_loads());
            }
            *self.completed_forwards = collected.forwards.clone();
            write_json(
                &directory.join(format!("forward-{index:04}.json")),
                collected.forwards.last().ok_or("forward receipt")?,
            )?;
        }
        if !qualification {
            self.owner.close(Engine::close)?;
        }
        self.check()?;
        let result =
            collected.write_with_mode_metadata(self.plan, &run, directory, mode_metadata)?;
        let comparison = Comparison::from_completed(&result)?;
        self.check()?;
        Ok(Pass {
            mode,
            comparison,
            cost_s: started.elapsed().as_secs_f64(),
            common_preparation_s,
            common_storage_rebuilt,
            result,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::scene::comparison::{Difference, admitted_outputs};
    #[test]
    fn adaptive_charges_recurring_setup_after_any_owner_rebuild() {
        for (preparation_is_sunk, expected) in [(true, Mode::Direct), (false, Mode::Hybrid)] {
            let costs = [
                (
                    Mode::Direct,
                    selection_cost_s(100., 90., preparation_is_sunk),
                ),
                (Mode::Hybrid, selection_cost_s(20., 0., preparation_is_sunk)),
            ];
            assert_eq!(
                select_mode(Request::Adaptive, true, false, &costs).unwrap(),
                expected
            );
        }
    }
    #[test]
    fn post_write_cost_preserves_all_saved_values_and_reference_paths() {
        let original = json!({"status":"completed","mode_plan":{"qualification_origin":{"native_run_id":"first","qualification_receipt":"QUALIFICATION.json"},"qualification_reused":true}});
        let mut event = original.clone();
        append_production_cost(&mut event, 1.2, &json!("complete")).unwrap();
        assert!(
            original
                .as_object()
                .unwrap()
                .iter()
                .all(|(key, value)| event.get(key) == Some(value))
        );
        assert!(append_production_cost(&mut event, 1.2, &Value::Null).is_err());
        assert_eq!(
            reference_artifacts(Mode::Reduced)["receipt"],
            "qualification-hybrid_response/RESULT.json"
        );
    }
    #[test]
    fn failed_origin_is_retired_but_prior_published_proof_survives_cancel() {
        let mut cache = Some(Cache {
            key: Value::Null,
            factors: vec![],
            selected: Mode::Direct,
            receipt: json!({"native_run_id":"first"}),
        });
        retire_unpublished_origin(&mut cache, "cancelled-repeat");
        assert!(cache.is_some());
        retire_unpublished_origin(&mut cache, "first");
        assert!(cache.is_none());
    }
    #[test]
    fn rejected_modes_and_invalid_costs_never_win() {
        let costs = [(Mode::Direct, 3.), (Mode::Hybrid, 2.), (Mode::Reduced, 1.)];
        assert_eq!(
            select_mode(Request::Adaptive, true, true, &costs).unwrap(),
            Mode::Reduced
        );
        assert_eq!(
            select_mode(Request::Adaptive, true, false, &costs).unwrap(),
            Mode::Hybrid
        );
        assert_eq!(
            select_mode(Request::Adaptive, false, true, &costs).unwrap(),
            Mode::Direct
        );
        assert_eq!(
            select_mode(Request::HybridResponse, true, false, &costs).unwrap(),
            Mode::Hybrid
        );
        assert!(select_mode(Request::Adaptive, true, true, &[(Mode::Direct, f64::NAN)]).is_err());
    }
    #[test]
    fn original_thresholds_require_both_references_and_both_outputs() {
        let port = Policy::parse(&json!({"harp_mode":"hybrid"})).unwrap();
        let nodes=Policy::parse(&json!({"harp_mode":"hybrid","native_response":{"schema":"metaclaw.harp-native-response/1","interior_nodes":[[3,3,3]],"trajectory_complex_s_limit":0.03}})).unwrap();
        let ok = Difference {
            complex_s11_max: 0.009,
            field_group_relative_max: 0.049,
        };
        assert!(admitted_outputs(&ok, &ok, &port));
        let fail = Difference {
            complex_s11_max: 0.011,
            field_group_relative_max: 0.,
        };
        assert!(!admitted_outputs(&ok, &fail, &port));
        assert!(admitted_outputs(&ok, &fail, &nodes));
        let field = Difference {
            complex_s11_max: 0.,
            field_group_relative_max: 0.051,
        };
        assert!(!admitted_outputs(&field, &ok, &nodes));
    }
    #[test]
    fn proof_key_binds_operator_clock_and_outputs_not_request_identity_or_caps() {
        let request: Value = serde_json::from_str(include_str!(
            "../../examples/support/scene_mode_fixture.json"
        ))
        .unwrap();
        let prepare = |r: &Value| {
            ScenePlan::from_mode_request(&r["scene"], r.get("candidate"), &r["settings"])
                .unwrap()
                .0
        };
        let base = qualification_binding(&prepare(&request));
        let mut value = request.clone();
        value["candidate"]["id"] = json!("new-owned-request");
        value["settings"]["seconds"] = json!(200.);
        assert_eq!(base, qualification_binding(&prepare(&value)));
        for path in [0, 1, 2, 3] {
            let mut value = request.clone();
            match path {
                0 => value["settings"]["source_phase_rad"] = json!(0.01),
                1 => value["settings"]["duration_ns"] = json!(0.6),
                2 => value["scene"]["materials"][0]["epsilon_r"] = json!(3.3),
                _ => {
                    value["settings"]["field_observer"]["points"][0]["position_m"][0] =
                        json!(0.0093)
                }
            }
            assert_ne!(base, qualification_binding(&prepare(&value)));
        }
    }
    #[test]
    fn changed_copper_may_rebind_factors_but_never_reuse_trajectory_proof() {
        let base =
            json!({"scene":{"id":"physical"},"conductors":["a"],"settings":{"duration_ns":20.}});
        let mut edit = base.clone();
        edit["conductors"] = json!(["b"]);
        assert_ne!(base, edit);
        assert!(same_factor_family(&base, &edit));
        edit["settings"]["duration_ns"] = json!(10.);
        assert!(!same_factor_family(&base, &edit));
        edit = base.clone();
        edit["scene"]["material"] = json!(2.7);
        assert!(!same_factor_family(&base, &edit));
        assert!(!same_factor_family(&Value::Null, &Value::Null));
    }
}
