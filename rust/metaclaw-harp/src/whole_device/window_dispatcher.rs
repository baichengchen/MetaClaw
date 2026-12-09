//! Fixed-query original finite-window CPU dispatcher. A scoped caller keeps
//! immutable physical plans/maps alive while the selected evaluator reuses its
//! allocations. Every losing dynamic owner is dropped before production.
//! Persisted plan admission and cross-width process orchestration are separate;
//! no saved response can become a fresh calibration result through this API.
use super::{
    original::OriginalFamily,
    window, window_arrays,
    window_evaluator::Evaluator,
    window_evidence::{WindowEvidence, validate_query},
    window_native::Prepared,
    window_selection::{self, Origin},
};
use crate::{
    float64::{
        backend::{self, Factory, Input, Owner as Native},
        executor::Config,
    },
    scene::{
        float64::candidates::{Candidates, Qualification},
        modes::Policy,
    },
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

pub struct Settings<'a> {
    pub logical_mode: &'a str,
    pub reduction_implementation: &'a str,
    /// Trusted frozen package identity, not a claim inferred from a cost file.
    pub runtime_identity: &'a Value,
    pub maximum_host_bytes: usize,
    pub maximum_native_workspace_bytes: usize,
    pub window: window::Limits,
}
enum Engine<'a> {
    Native(Box<Native<'a>>),
    Window(Box<Evaluator<'a>>),
}
enum NativeAdmission<'a, 'b> {
    Local(Qualification<'a, 'b>),
    Direct {
        config: Box<Config<'b>>,
        maximum_bytes: usize,
        receipt: Value,
        backend: &'a dyn Factory,
    },
}
impl NativeAdmission<'_, '_> {
    fn receipt(&self) -> &Value {
        match self {
            Self::Local(q) => q.receipt(),
            Self::Direct { receipt, .. } => receipt,
        }
    }
    fn take_fresh(&mut self, mode: &str) -> Option<Value> {
        match self {
            Self::Local(q) => q.take_fresh(mode),
            Self::Direct { .. } => None,
        }
    }
    fn with_native_owner<T>(
        &self,
        mode: &str,
        action: impl FnOnce(Native<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        match self {
            Self::Local(q) => q.with_backend_owner(mode, action),
            Self::Direct {
                config,
                maximum_bytes,
                backend,
                ..
            } => {
                if mode != "direct" {
                    return Err(
                        "local native preparation refused; only explicit Direct fallback admitted"
                            .into(),
                    );
                }
                action(backend.create(Input::Direct(config.clone()), *maximum_bytes)?)
            }
        }
    }
}
pub struct Selected<'a> {
    engine: Option<Engine<'a>>,
    query: Value,
    logical: String,
    implementation: String,
    pending: Option<Value>,
    plan: Value,
    binding: Value,
    preparation_s: f64,
    publications: u64,
    production_solves: u64,
    last_close: Option<Value>,
}
impl Selected<'_> {
    pub fn plan(&self) -> &Value {
        &self.plan
    }
    pub fn implementation(&self) -> &str {
        &self.implementation
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.publications
    }
    pub fn query(&self) -> &Value {
        &self.query
    }
    /// `save` writes/readbacks the eight arrays only. A process owner persists
    /// the returned final metadata afterward and charges that delivery too.
    pub fn evaluate(
        &mut self,
        query: &Value,
        mut save: impl FnMut(&Value) -> Result<Value, String>,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        if self.engine.is_none() {
            return Err("finite-window dispatcher closed".into());
        }
        if query != &self.query {
            return Err("fixed dispatcher query changed; release and reprepare".into());
        }
        if cancel() {
            return Err("dispatcher cancelled before evaluation".into());
        }
        let start = Instant::now();
        let (mut output, origin) = if let Some(fresh) = self.pending.take() {
            (fresh, "fresh_selected_planning_trial")
        } else {
            let result = match self.engine.as_mut().ok_or("closed")? {
                Engine::Native(n) => n.evaluate(&mut cancel)?,
                Engine::Window(w) => w.evaluate(&mut cancel)?,
            };
            self.production_solves = self
                .production_solves
                .checked_add(1)
                .ok_or("production counter overflow")?;
            (result, "fresh_production")
        };
        if cancel() {
            return Err("dispatcher cancelled before publication".into());
        }
        window_arrays::validate(&output)?;
        let provenance = if self.implementation == "whole_device_window" {
            output["evidence"]["numerical_provenance"].clone()
        } else {
            output["native"].clone()
        };
        let payload = save(&output)?;
        if cancel() {
            return Err("dispatcher cancelled after payload; no completed result".into());
        }
        self.publications = self
            .publications
            .checked_add(1)
            .ok_or("publication counter overflow")?;
        output["schema"] = json!("metaclaw.harp-finite-window-result/1");
        output["query"] = query.clone();
        output["actual_mode"] = json!(self.logical);
        output["requested_mode"] = json!(self.logical);
        output["implementation_mode"] = json!(self.implementation);
        output["executed_mode"] = json!(self.implementation);
        output["actual_device"] = if self.implementation == "whole_device_window" {
            json!("cpu")
        } else {
            provenance["device"].clone()
        };
        output["precision"] = json!("float64/complex128");
        output["model_id"] = self.binding["model_id"].clone();
        output["rank"] = self.binding["rank"].clone();
        output["full_dimension"] = self.binding["full_dimension"].clone();
        output["geometry"] = self.binding["geometry"].clone();
        output["evidence"] = json!({"response_kind":super::window_evidence::RESPONSE_KIND,"fresh_solve_count":self.publications,
            "planning_solve_count":self.plan["operational_planning_solve_count"],"production_solve_count":self.production_solves,"publication_origin":origin,
            "physical_convergence":"not_established","mathematical_certificate":false,
            "full_grid_update_calls_this_evaluation":if origin=="fresh_production" && self.implementation!="whole_device_window" {self.binding["contract"]["sample_count"].clone()}else{json!(0)},
            "operational_reference_solves_this_evaluation":0,"reduced_endpoint_executed":origin=="fresh_production" && self.implementation=="whole_device_window",
            "model_id":self.binding["model_id"],"family_id":self.query["family_id"],"numerical_provenance":provenance,
            "actual_terminal_clock":if self.implementation=="hybrid" || self.implementation=="hybrid_response" {"n*dt (implicit local midpoint)"}else{"(n+1/2)*dt (explicit midpoint)"},"contract":self.binding["contract"]});
        output["planning"] = self.plan.clone();
        output["preparation_wall_s"] = json!(self.preparation_s);
        output["planning_wall_s"] = self.plan["selection_wall_s"].clone();
        output["complete_evaluation_wall_s"] = json!(start.elapsed().as_secs_f64());
        output["payload_receipt"] = payload;
        output["timing_scope"] = json!(
            "dispatcher preparation includes planning (do not add twice), excludes prior model/bundle loading; complete evaluation includes reset/solve/extraction/durable eight arrays; caller result metadata/outer delivery separate"
        );
        Ok(output)
    }
    pub fn close(&mut self) -> Value {
        if let Some(v) = &self.last_close {
            return v.clone();
        }
        self.pending = None;
        let mut native = Ok(json!({"gpu_context_created":false}));
        if let Some(mut engine) = self.engine.take() {
            match &mut engine {
                Engine::Native(n) => native = n.close(),
                Engine::Window(w) => {
                    w.close();
                }
            }
            drop(engine);
        }
        let context = native
            .as_ref()
            .map_or(Value::Null, |v| v["gpu_context_created"].clone());
        let value = json!({"selected_dynamic_owner_released":native.is_ok(),"publication_count":self.publications,"production_solve_count":self.production_solves,"gpu_context_created":context,"native_close":native.as_ref().ok(),"close_error":native.as_ref().err()});
        self.last_close = Some(value.clone());
        value
    }
}
impl Drop for Selected<'_> {
    fn drop(&mut self) {
        self.close();
    }
}

struct Binding<'a> {
    query: &'a Value,
    settings: &'a Settings<'a>,
    model: &'a OriginalFamily,
    evidence: &'a WindowEvidence,
    start: Instant,
}
impl Binding<'_> {
    fn selected<'a>(
        &self,
        engine: Engine<'a>,
        implementation: &str,
        pending: Option<Value>,
        plan: Value,
    ) -> Selected<'a> {
        Selected {
            engine: Some(engine),
            query: self.query.clone(),
            logical: self.settings.logical_mode.into(),
            implementation: implementation.into(),
            pending,
            plan,
            binding: json!({"model_id":self.model.model_id(),"rank":self.model.coefficients().rank(),"full_dimension":self.model.coefficients().full_dimension(),"geometry":self.model.metadata()["metadata"]["online_contract"]["geometry"],"contract":self.evidence.bundle()["contract"]}),
            preparation_s: self.start.elapsed().as_secs_f64(),
            publications: 0,
            production_solves: 0,
            last_close: None,
        }
    }
}
fn invoke<T>(
    mut selected: Selected<'_>,
    action: impl FnOnce(&mut Selected<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let result = action(&mut selected);
    let close = selected.close();
    if close["selected_dynamic_owner_released"] != true {
        return Err(format!(
            "selected native cleanup failed: {close}; operation error: {:?}",
            result.err()
        ));
    }
    result
}
fn validate_binding(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
) -> Result<(), String> {
    validate_query(query)?;
    if !["direct", "hybrid", "reduced", "adaptive"].contains(&settings.logical_mode)
        || !["auto", "local_response", "whole_device_window"]
            .contains(&settings.reduction_implementation)
        || settings.runtime_identity.is_null()
        || !settings.runtime_identity.is_object()
        || settings.maximum_host_bytes == 0
        || settings.maximum_native_workspace_bytes == 0
        || query["family_id"] != model.coefficients().family_id()
        || query["frequencies_hz"] != json!(evidence.frequencies())
        || evidence.bundle()["model_id"] != model.model_id()
    {
        return Err("finite-window dispatcher binding/route/limits".into());
    }
    Ok(())
}
fn validate_backend(settings: &Settings<'_>, backend: &dyn Factory) -> Result<(), String> {
    let expected = settings
        .runtime_identity
        .get("device")
        .and_then(Value::as_str)
        .unwrap_or("cpu");
    if !["cpu", "cuda"].contains(&backend.device()) || expected != backend.device() {
        return Err("native backend differs from trusted runtime identity".into());
    }
    Ok(())
}
fn identity(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
    candidate_mode: &str,
) -> Value {
    json!({"model_id":model.model_id(),"family_id":query["family_id"],"bundle":evidence.bundle(),"width_mm":query["width_mm"],"candidate_pool":candidate_mode,"runtime":settings.runtime_identity,"output_policy":super::window_evidence::OUTPUT_POLICY})
}

/// Exact identity used for a persisted calibration plan. This performs the
/// same fixed-family/query/route validation as activation, without a solve.
pub fn saved_identity(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
) -> Result<Value, String> {
    validate_binding(model, evidence, query, settings)?;
    let candidate = match (settings.logical_mode, settings.reduction_implementation) {
        ("hybrid", _) => "hybrid",
        ("reduced", "local_response") => "hybrid_response",
        ("adaptive", _) => "adaptive",
        _ => return Err("this explicit mode does not consume a saved selection plan".into()),
    };
    Ok(identity(model, evidence, query, settings, candidate))
}

/// Activate a reference-replayed saved plan. Reopening executes zero numerical
/// solves and never supplies a pending result. Preparation/SVD may be rebuilt
/// for a selected native implementation; its actual cost remains in setup.
pub fn with_saved_family<T>(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
    saved: &super::window_plan::SavedPlan,
    action: impl FnOnce(&mut Selected<'_>) -> Result<T, String>,
) -> Result<T, String> {
    with_saved_family_backend(
        model,
        evidence,
        query,
        settings,
        saved,
        &backend::CPU,
        action,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn with_saved_family_backend<T>(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
    saved: &super::window_plan::SavedPlan,
    backend: &dyn Factory,
    action: impl FnOnce(&mut Selected<'_>) -> Result<T, String>,
) -> Result<T, String> {
    validate_backend(settings, backend)?;
    validate_binding(model, evidence, query, settings)?;
    let candidate_mode = match (settings.logical_mode, settings.reduction_implementation) {
        ("hybrid", _) => "hybrid",
        ("reduced", "local_response") => "hybrid_response",
        ("adaptive", _) => "adaptive",
        _ => return Err("this explicit mode does not consume a saved selection plan".into()),
    };
    let expected = saved_identity(model, evidence, query, settings)?;
    if saved.identity() != &expected {
        return Err("saved dispatcher runtime/family/width identity changed".into());
    }
    let selection = window_selection::select(
        saved.record(),
        &expected,
        settings.logical_mode,
        settings.reduction_implementation,
        query["expected_evaluations"]
            .as_u64()
            .ok_or("evaluations")? as usize,
        Origin::Persisted,
    )?;
    let mode = selection["selected"].as_str().ok_or("selected mode")?;
    let binding = Binding {
        query,
        settings,
        model,
        evidence,
        start: Instant::now(),
    };
    let plan = json!({"source":selection["source"],"selected":mode,"candidates":saved.record()["candidates"],"expected_evaluations":query["expected_evaluations"],"estimated_remaining_cost_s":selection["estimated_remaining_cost_s"],"selection_wall_s":0.,"historical_calibration_wall_s":saved.record()["calibration_wall_s"],"historical_planning_solve_count":saved.record()["planning_solve_count"],"operational_planning_solve_count":0,"native_context_released":mode=="whole_device_window","persisted_plan_reuse":true,"numerical_references_replayed":true,"saved_output_is_fresh":false,"offline_preparation":evidence.bundle()["offline_preparation"]});
    if mode == "whole_device_window" {
        let mut window = Evaluator::new(model, evidence, settings.window)?;
        window.set_query(query, "reduced", "whole_device_window", "cpu", "float64")?;
        return invoke(
            binding.selected(Engine::Window(Box::new(window)), mode, None, plan),
            action,
        );
    }
    let physical = Prepared::new(model, evidence, query, settings.maximum_host_bytes)?;
    if mode == "direct" {
        let native = backend.create(
            Input::Direct(Box::new(physical.physical.config())),
            settings.maximum_native_workspace_bytes,
        )?;
        return invoke(
            binding.selected(Engine::Native(Box::new(native)), mode, None, plan),
            action,
        );
    }
    let mut policy = json!({"harp_mode":candidate_mode});
    if let Some(nodes) = evidence
        .bundle()
        .get("native_response")
        .filter(|v| !v.is_null())
    {
        policy["native_response"] = nodes.clone();
    }
    let policy = Policy::parse(&policy)?;
    let pool = Candidates::prepare_with_backend(
        &physical.physical,
        &policy,
        None,
        settings.maximum_native_workspace_bytes,
        backend,
    )?;
    let qualification = pool.admit_saved(saved)?;
    qualification.with_backend_owner(mode, |native| {
        invoke(
            binding.selected(Engine::Native(Box::new(native)), mode, None, plan),
            action,
        )
    })
}
/// Execute inside the selected immutable-owner scope. The callback may run the
/// process protocol loop. The fixed query is checked on every evaluation.
/// Calibration callbacks must retain all reference payloads and their failures.
#[allow(clippy::too_many_arguments)]
pub fn with_family<T>(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
    save: impl FnMut(&str, &Value) -> Result<Value, String>,
    retain_plan: impl FnMut(&Value) -> Result<Value, String>,
    cancel: impl FnMut() -> bool,
    action: impl FnOnce(&mut Selected<'_>) -> Result<T, String>,
) -> Result<T, String> {
    with_family_backend(
        model,
        evidence,
        query,
        settings,
        &backend::CPU,
        save,
        retain_plan,
        cancel,
        action,
    )
}
#[allow(clippy::too_many_arguments)]
pub fn with_family_backend<T>(
    model: &OriginalFamily,
    evidence: &WindowEvidence,
    query: &Value,
    settings: &Settings<'_>,
    backend: &dyn Factory,
    mut save: impl FnMut(&str, &Value) -> Result<Value, String>,
    mut retain_plan: impl FnMut(&Value) -> Result<Value, String>,
    mut cancel: impl FnMut() -> bool,
    action: impl FnOnce(&mut Selected<'_>) -> Result<T, String>,
) -> Result<T, String> {
    validate_backend(settings, backend)?;
    validate_binding(model, evidence, query, settings)?;
    let binding = Binding {
        query,
        settings,
        model,
        evidence,
        start: Instant::now(),
    };
    if settings.logical_mode == "reduced" && settings.reduction_implementation != "local_response" {
        let mut window = Evaluator::new(model, evidence, settings.window)?;
        window.set_query(query, "reduced", "whole_device_window", "cpu", "float64")?;
        let plan = json!({"source":"explicit_mode","selected":"whole_device_window","candidates":[],"selection_wall_s":0.,"operational_planning_solve_count":0,"native_context_released":true,"offline_preparation":evidence.bundle()["offline_preparation"]});
        return invoke(
            binding.selected(
                Engine::Window(Box::new(window)),
                "whole_device_window",
                None,
                plan,
            ),
            action,
        );
    }
    let physical = Prepared::new(model, evidence, query, settings.maximum_host_bytes)?;
    if cancel() {
        return Err("dispatcher cancelled after physical preparation".into());
    }
    if settings.logical_mode == "direct" {
        let direct = backend.create(
            Input::Direct(Box::new(physical.physical.config())),
            settings.maximum_native_workspace_bytes,
        )?;
        let plan = json!({"source":"explicit_mode","selected":"direct","candidates":[],"selection_wall_s":0.,"operational_planning_solve_count":0,"native_context_released":false});
        return invoke(
            binding.selected(Engine::Native(Box::new(direct)), "direct", None, plan),
            action,
        );
    }
    let planning_start = Instant::now();
    let candidate_mode = match settings.logical_mode {
        "hybrid" => "hybrid",
        "reduced" => "hybrid_response",
        _ => "adaptive",
    };
    let mut policy = json!({"harp_mode":candidate_mode});
    if let Some(nodes) = evidence
        .bundle()
        .get("native_response")
        .filter(|v| !v.is_null())
    {
        policy["native_response"] = nodes.clone();
    }
    let policy = Policy::parse(&policy)?;
    let pool_start = Instant::now();
    let prepared_pool = Candidates::prepare_with_backend(
        &physical.physical,
        &policy,
        None,
        settings.maximum_native_workspace_bytes,
        backend,
    );
    let pool = match prepared_pool {
        Ok(p) => Ok(p),
        Err(error) if settings.logical_mode == "adaptive" => Err(error),
        Err(error) => return Err(error),
    };
    let mut qualified = match &pool {
        Ok(pool) => NativeAdmission::Local(pool.qualify(
            |mode, out| save(&format!("native-{mode}"), out),
            &mut cancel,
        )?),
        Err(error) => NativeAdmission::Direct {
            config: Box::new(physical.physical.config()),
            maximum_bytes: settings.maximum_native_workspace_bytes,
            backend,
            receipt: json!({"source":"local_preparation_refused_then_direct","planning_solve_count":0,"reference_physical_steps":0,"rejected_preparation_wall_s":pool_start.elapsed().as_secs_f64(),
            "candidates":[{"implementation":"hybrid","device":backend.device(),"eligible":false,"unavailable_reason":error,"complete_evaluation_s":null},{"implementation":"hybrid_response","device":backend.device(),"eligible":false,"unavailable_reason":error,"complete_evaluation_s":null}]}),
        },
    };
    let mut rows = qualified.receipt()["candidates"]
        .as_array()
        .cloned()
        .ok_or("native candidate rows")?;
    let mut fresh = BTreeMap::new();
    let mut count = qualified.receipt()["planning_solve_count"]
        .as_u64()
        .ok_or("native planning count")?;
    for row in &rows {
        let mode = row["implementation"]
            .as_str()
            .ok_or("native implementation")?;
        if row["eligible"] == true
            && let Some(output) = qualified.take_fresh(mode)
        {
            fresh.insert(mode.to_owned(), output);
        }
    }
    if !fresh.contains_key("direct") {
        let (reference, cost, delivery) = qualified.with_native_owner("direct", |mut native| {
            let started = Instant::now();
            let output = native.evaluate(&mut cancel)?;
            let delivery = save("native-direct", &output)?;
            let elapsed = started.elapsed().as_secs_f64();
            native.close()?;
            Ok((output, elapsed, delivery))
        })?;
        count += 1;
        rows.push(json!({"implementation":"direct","device":backend.device(),"eligible":true,"accuracy":window_arrays::compare(&reference,&reference)?,"complete_evaluation_s":cost,"first_factor_s":0.,"prepared_activation_estimate_s":pool_start.elapsed().as_secs_f64()-cost,"durable_output":delivery}));
        fresh.insert("direct".into(), reference);
    }
    let reference = fresh.get("direct").ok_or("missing Direct reference")?;
    let mut window = None;
    if settings.logical_mode == "adaptive" {
        let attempt = Instant::now();
        let mut publication_failed = false;
        let outcome = (|| -> Result<_, String> {
            evidence.admit(query)?;
            let activation = Instant::now();
            let mut w = Evaluator::new(model, evidence, settings.window)?;
            w.set_query(query, "reduced", "whole_device_window", "cpu", "float64")?;
            let activation_s = activation.elapsed().as_secs_f64();
            let first_start = Instant::now();
            let first = w.evaluate(&mut cancel)?;
            count += 1;
            let first_delivery =
                save("window-first", &first).inspect_err(|_| publication_failed = true)?;
            let first_cost = first_start.elapsed().as_secs_f64();
            let second_start = Instant::now();
            let second = w.evaluate(&mut cancel)?;
            count += 1;
            let second_delivery =
                save("window-resident", &second).inspect_err(|_| publication_failed = true)?;
            let resident_cost = second_start.elapsed().as_secs_f64();
            let accuracy = window_arrays::compare(reference, &second)?;
            Ok((
                w,
                second,
                json!({"implementation":"whole_device_window","device":"cpu","eligible":accuracy["passed"],"accuracy":accuracy,"first_complete_evaluation_s":first_cost,"first_factor_s":first["timings_s"]["factorization"],"complete_evaluation_s":resident_cost,"prepared_activation_estimate_s":activation_s,"durable_first":first_delivery,"durable_resident":second_delivery}),
            ))
        })();
        match outcome {
            Ok((w, output, row)) => {
                if row["eligible"] == true {
                    fresh.insert("whole_device_window".into(), output);
                }
                rows.push(row);
                window = Some(w);
            }
            Err(error) => {
                if publication_failed {
                    return Err(format!("calibration publication failed: {error}"));
                }
                if cancel() {
                    return Err("dispatcher calibration cancelled".into());
                }
                rows.push(json!({"implementation":"whole_device_window","device":"cpu","eligible":false,"unavailable_reason":error,"complete_evaluation_s":null,"rejected_attempt_wall_s":attempt.elapsed().as_secs_f64()}));
            }
        }
    } else {
        rows.push(json!({"implementation":"whole_device_window","device":"cpu","eligible":false,"unavailable_reason":"whole-device candidate not requested by explicit mode","complete_evaluation_s":null}));
    }
    let identity = identity(model, evidence, query, settings, candidate_mode);
    let record = json!({"schema":"metaclaw.harp-finite-window-plan/1","identity":identity,"candidates":rows,"calibration_wall_s":planning_start.elapsed().as_secs_f64(),"planning_solve_count":count,"native_preparation":qualified.receipt(),"offline_preparation":evidence.bundle()["offline_preparation"]});
    if cancel() {
        return Err("dispatcher cancelled before plan retention".into());
    }
    // The complete bundle binding is persisted once. Repeating its canonical
    // PEC mask in every result would change the original compact output scope.
    let plan_receipt = retain_plan(&record)?;
    if cancel() {
        return Err("dispatcher cancelled after plan retention".into());
    }
    let selection = window_selection::select(
        &record,
        &identity,
        settings.logical_mode,
        settings.reduction_implementation,
        query["expected_evaluations"].as_u64().ok_or("count")? as usize,
        Origin::FreshCalibration,
    )?;
    let selected = selection["selected"]
        .as_str()
        .ok_or("selection")?
        .to_owned();
    let pending = fresh
        .remove(&selected)
        .ok_or("selected fresh calibration output missing")?;
    let plan = json!({"source":selection["source"],"selected":selected,"candidates":record["candidates"],"record_receipt":plan_receipt,"expected_evaluations":query["expected_evaluations"],"same_queried_width":true,"estimated_remaining_cost_s":selection["estimated_remaining_cost_s"],"selection_wall_s":planning_start.elapsed().as_secs_f64(),"operational_planning_solve_count":count,"shared_preparation_and_planning_is_sunk":true,"selection_rule":selection["selection_rule"],"native_context_released":selected=="whole_device_window","offline_preparation":evidence.bundle()["offline_preparation"],"persisted_plan_reuse":false});
    if selected == "whole_device_window" {
        let window = window.take().ok_or("selected window owner missing")?;
        // All native calibration states were already dropped by qualification.
        return invoke(
            binding.selected(
                Engine::Window(Box::new(window)),
                &selected,
                Some(pending),
                plan,
            ),
            action,
        );
    }
    drop(window);
    qualified.with_native_owner(&selected, |native| {
        invoke(
            binding.selected(
                Engine::Native(Box::new(native)),
                &selected,
                Some(pending),
                plan,
            ),
            action,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Layout, float64::Coefficients};
    fn with_native<T>(action: impl FnOnce(Config<'_>) -> T) -> T {
        let layout = Layout::new([3, 3, 3]).unwrap();
        let ne = layout.count(true);
        let nh = layout.count(false);
        let widths = vec![1.; 9];
        let sh = vec![0.1; nh];
        let ie = vec![0.2; ne];
        let ca = vec![1.; ne];
        let cb = vec![0.01; ne];
        let pec = vec![0; ne];
        let profiles = [1., 0., 0.].repeat(layout.profile_rows());
        action(Config {
            layout,
            coefficients: Coefficients {
                widths: &widths,
                sh: &sh,
                ie: &ie,
                ca: &ca,
                cb: &cb,
                profiles: &profiles,
                pec: &pec,
            },
            dt: 0.01,
            pulse: &[1., 0.5, 0.2, 0.],
            frequencies: &[0.05, 0.1],
            resistance: 50.,
            indices: &[0],
            g: &[1.],
            observer: None,
        })
    }
    fn selected(config: Config<'_>, pending: Option<Value>) -> Selected<'_> {
        Selected {
            engine: Some(Engine::Native(Box::new(
                Native::direct(config, 1 << 20).unwrap(),
            ))),
            query: json!({"width":10}),
            logical: "adaptive".into(),
            implementation: "direct".into(),
            pending,
            plan: json!({"operational_planning_solve_count":1}),
            binding: json!({"model_id":"fixture","rank":2,"full_dimension":config.layout.count(true)+config.layout.count(false),"contract":{"sample_count":4,"dt_s":0.01}}),
            preparation_s: 0.,
            publications: 0,
            production_solves: 0,
            last_close: None,
        }
    }
    #[test]
    fn actual_fresh_planning_result_is_consumed_once_then_state_resets() {
        with_native(|config| {
            let mut calibration = Native::direct(config, 1 << 20).unwrap();
            let first = calibration.evaluate(|| false).unwrap();
            drop(calibration);
            let mut dispatcher = selected(config, Some(first.clone()));
            let query = dispatcher.query.clone();
            let planned = dispatcher
                .evaluate(&query, |_| Ok(json!({"test_readback":true})), || false)
                .unwrap();
            assert_eq!(
                planned["evidence"]["publication_origin"],
                "fresh_selected_planning_trial"
            );
            assert_eq!(planned["evidence"]["production_solve_count"], 0);
            assert_eq!(
                planned["evidence"]["full_grid_update_calls_this_evaluation"],
                0
            );
            let fresh = dispatcher
                .evaluate(&query, |_| Ok(json!({})), || false)
                .unwrap();
            assert_eq!(fresh["evidence"]["publication_origin"], "fresh_production");
            assert_eq!(fresh["evidence"]["production_solve_count"], 1);
            assert_eq!(fresh["evidence"]["fresh_solve_count"], 2);
            assert_eq!(
                fresh["evidence"]["full_grid_update_calls_this_evaluation"],
                4
            );
            assert_eq!(planned["s11"], fresh["s11"]);
            assert_eq!(fresh["s11"], first["s11"]);
            assert!(
                dispatcher
                    .evaluate(&json!({"width":11}), |_| panic!("no output"), || false)
                    .is_err()
            );
            let close = dispatcher.close();
            assert_eq!(close["selected_dynamic_owner_released"], true);
            assert!(
                dispatcher
                    .evaluate(&query, |_| panic!("closed"), || false)
                    .is_err()
            );
        });
    }
    #[test]
    fn failed_publication_cannot_reissue_a_selected_trial_as_fresh() {
        with_native(|config| {
            let first = Native::direct(config, 1 << 20)
                .unwrap()
                .evaluate(|| false)
                .unwrap();
            let mut dispatcher = selected(config, Some(first));
            let query = dispatcher.query.clone();
            assert!(
                dispatcher
                    .evaluate(&query, |_| Err("durable output refused".into()), || false)
                    .is_err()
            );
            assert_eq!(dispatcher.publications, 0);
            assert!(dispatcher.pending.is_none());
            let fresh = dispatcher
                .evaluate(&query, |_| Ok(json!({})), || false)
                .unwrap();
            assert_eq!(fresh["evidence"]["publication_origin"], "fresh_production");
            assert_eq!(fresh["evidence"]["production_solve_count"], 1);
            assert_eq!(fresh["evidence"]["fresh_solve_count"], 1);
        });
    }
    #[test]
    fn rejected_local_owner_cannot_activate_a_local_mode() {
        with_native(|config| {
            let owner = NativeAdmission::Direct {
                backend: &backend::CPU,
                config: Box::new(config),
                maximum_bytes: 1 << 20,
                receipt: json!({"reason":"admission refused"}),
            };
            assert!(
                owner
                    .with_native_owner::<()>("hybrid", |_| panic!("must refuse"))
                    .is_err()
            );
            owner
                .with_native_owner("direct", |mut n| {
                    assert_eq!(n.evaluate(|| false)?["native"]["completed_steps"], 4);
                    Ok(())
                })
                .unwrap();
        });
    }
    #[test]
    fn failed_native_fence_cannot_become_a_successful_dispatcher_close() {
        struct Unknown;
        impl crate::float64::backend::NativeSession for Unknown {
            fn evaluate(&mut self, _: &mut dyn FnMut() -> bool) -> Result<Value, String> {
                Err("unused".into())
            }
            fn close(&mut self) -> Result<Value, String> {
                Err("fence completion unknown".into())
            }
        }
        with_native(|config| {
            let mut dispatcher = selected(config, None);
            dispatcher.engine = Some(Engine::Native(Box::new(Native::new(Box::new(Unknown)))));
            let close = dispatcher.close();
            assert_eq!(close["selected_dynamic_owner_released"], false);
            assert!(close["gpu_context_created"].is_null());
            assert_eq!(close["close_error"], "fence completion unknown");
            assert_eq!(dispatcher.close(), close);
        });
    }
    #[test]
    fn durable_family_owner_cancel_recovery_and_fixed_query() {
        use super::super::{window_family_worker, window_native_worker, window_payload};
        use std::{
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let parent = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = parent.join(format!("family-owner-{}-{stamp}", std::process::id()));
        with_native(|config| {
            let mut selected = selected(config, None);
            selected.query = json!({"width":10,"frequencies_hz":[0.05,0.1]});
            let query = selected.query.clone();
            let limits = window_native_worker::Limits {
                maximum_output_bytes: 8 << 20,
                maximum_queries: 5,
                query_seconds: 10.,
                session_seconds: 30.,
            };
            let mut owner = window_family_worker::Session::new(
                &mut selected,
                &root,
                limits,
                &json!({"fixture":"actual four-step FP64 Direct"}),
            )
            .unwrap();
            let first = owner.evaluate("first", &query, || false).unwrap();
            assert_eq!(first["event"], "result");
            let saved: Value =
                serde_json::from_slice(&fs::read(root.join("first/RESULT.json")).unwrap()).unwrap();
            assert_eq!(saved, first["result"]);
            window_payload::verify_arrays(&root.join("first/payload.npz"), &saved, 1 << 20)
                .unwrap();
            let wrong = json!({"width":11,"frequencies_hz":[0.05,0.1]});
            assert!(owner.evaluate("wrong", &wrong, || false).is_err());
            assert!(!root.join("wrong").exists());
            // Cancel after the metadata write: durable partial bytes exist,
            // but they cannot acquire a completion marker or be called fresh.
            let cancelled = owner
                .evaluate("cancelled", &query, || {
                    root.join("cancelled/RESULT.json").exists()
                })
                .unwrap();
            assert_eq!(cancelled["event"], "failed");
            assert_eq!(cancelled["completion_published"], false);
            assert!(!root.join("cancelled/complete.json").exists());
            let recovered = owner.evaluate("recovered", &query, || false).unwrap();
            assert_eq!(recovered["result"]["s11"], saved["s11"]);
            assert_eq!(
                recovered["result"]["evidence"]["publication_origin"],
                "fresh_production"
            );
            assert_eq!(recovered["result"]["evidence"]["production_solve_count"], 3);
            assert!(owner.evaluate("first", &query, || false).is_err());
            let closed = owner.close("test").unwrap();
            assert_eq!(
                closed["numerical_close"]["selected_dynamic_owner_released"],
                true
            );
            assert!(owner.evaluate("late", &query, || false).is_err());
            drop(owner);
            assert!(selected.engine.is_none());
        });
        // Only this test's exclusive owner is cleaned; assertion failures keep
        // the original failure tree for investigation.
        for dir in ["first", "cancelled", "recovered"] {
            for entry in fs::read_dir(root.join(dir)).unwrap() {
                fs::remove_file(entry.unwrap().path()).unwrap();
            }
            fs::remove_dir(root.join(dir)).unwrap();
        }
        for entry in fs::read_dir(&root).unwrap() {
            fs::remove_file(entry.unwrap().path()).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
}
