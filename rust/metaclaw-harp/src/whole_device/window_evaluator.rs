//! Original explicit CPU finite-window Reduced caller. Native FP64 Direct,
//! Hybrid/local response and measured Adaptive selection are not substituted.
use super::{
    original::OriginalFamily,
    response::Complex64,
    window::{Limits, NativeWindowSession, SourceTransform},
    window_evidence::{RESPONSE_KIND, WindowEvidence},
};
use serde_json::{Value, json};
use std::time::Instant;
pub const RESULT_SCHEMA: &str = "metaclaw.harp-finite-window-result/1";
/// Path-free original catalogue and ready binding. The caller must first load
/// the immutable model and validate its exact-point evidence bundle.
pub fn describe(model: &OriginalFamily, evidence: &WindowEvidence) -> Value {
    let bundle = evidence.bundle();
    let rows = bundle["point_evidence"]
        .as_array()
        .expect("validated evidence rows");
    let passed = rows
        .iter()
        .filter(|r| r["passed"] == true)
        .map(|r| r["width_mm"].clone())
        .collect::<Vec<_>>();
    let failed = rows
        .iter()
        .filter(|r| r["passed"] != true)
        .map(|r| r["width_mm"].clone())
        .collect::<Vec<_>>();
    let points = rows
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.as_object_mut().unwrap().remove("provenance");
            r
        })
        .collect::<Vec<_>>();
    json!({"family_id":model.coefficients().family_id(),"model_id":model.model_id(),"rank":model.coefficients().rank(),"full_dimension":model.coefficients().full_dimension(),"frequencies_hz":evidence.frequencies(),"geometry":model.metadata()["metadata"]["online_contract"]["geometry"],"width_bounds_mm":[model.coefficients().knots()[0],model.coefficients().knots()[model.coefficients().knots().len()-1]],"validated_widths_mm":passed,"qualified_widths_mm":passed,"rejected_widths_mm":failed,"contract":bundle["contract"],"point_evidence":points,"query_schema":super::window_evidence::QUERY_SCHEMA,"response_kind":RESPONSE_KIND,"window":bundle["contract"],"device":"cpu","offline_preparation":bundle["offline_preparation"],"actual_mode":"finite_window_prepared","supported_modes":["reduced"],"supported_reduction_implementations":["whole_device_window"],"physical_convergence":"not_established","mathematical_certificate":false,"accuracy_scope":{"kind":"empirical_exact_points","maximum_complex_s11_error":0.0025,"reference":"native finite-window direct","physical_convergence":"not_established"},"coefficient_bytes":model.coefficients().coefficient_bytes(),"artifact_bytes":model.archive_bytes(),"accuracy_qualified":false})
}

pub fn admit_described_query(query: &Value, description: &Value) -> Result<(), String> {
    super::window_evidence::validate_query(query)?;
    if query["family_id"] != description["family_id"]
        || query["frequencies_hz"] != description["frequencies_hz"]
        || description["query_schema"] != super::window_evidence::QUERY_SCHEMA
        || description["validated_widths_mm"]
            .as_array()
            .is_none_or(|a| !a.iter().any(|v| v.as_f64() == query["width_mm"].as_f64()))
    {
        return Err("query is outside the exact admitted finite-window descriptor".into());
    }
    Ok(())
}

pub fn validate_admitted_result(
    query: &Value,
    result: &Value,
    description: &Value,
) -> Result<(), String> {
    admit_described_query(query, description)?;
    validate_result(query, result)?;
    let e = &result["evidence"];
    let p = &e["numerical_provenance"];
    if result["model_id"] != description["model_id"]
        || result["rank"] != description["rank"]
        || result["full_dimension"] != description["full_dimension"]
        || result["geometry"] != description["geometry"]
        || e["model_id"] != description["model_id"]
        || e["family_id"] != description["family_id"]
        || e["contract"] != description["contract"]
        || e["physical_convergence"] != "not_established"
        || e["mathematical_certificate"] != false
        || e["full_grid_update_calls_this_evaluation"] != 0
        || e["operational_reference_solves_this_evaluation"] != 0
        || e["planning_solve_count"] != 0
        || e["reduced_endpoint_executed"] != true
        || e["publication_origin"] != "fresh_production"
        || e["actual_terminal_clock"] != "(n+1/2)*dt (explicit midpoint)"
        || p["fresh_solve_count"] != e["fresh_solve_count"]
    {
        return Err("finite-window saved numerical/clock/model binding".into());
    }
    validate_provenance(p, description)
}
/// Pure spectral/clock/model admission shared with the family dispatcher.
/// Numerical solve counters and publication counters are distinct there;
/// callers must separately bind their own lifecycle and selected plan.
pub fn validate_provenance(p: &Value, description: &Value) -> Result<(), String> {
    if p["model_id"] != description["model_id"]
        || p["family_id"] != description["family_id"]
        || p["sample_count"] != description["contract"]["sample_count"]
        || p["dt_s"] != description["contract"]["dt_s"]
        || p["electric_rank"] != description["contract"]["electric_rank"]
        || p["magnetic_rank"] != description["contract"]["magnetic_rank"]
        || p["port_clock"] != "(n+1/2)*dt"
        || p["dft_sign"] != "negative"
        || p["window"] != "rectangular"
        || p["initial_state"] != "zero"
        || p["endpoint_term_retained"] != true
        || p["all_modes_retained"] != true
        || p["fresh_solve_count"].as_u64().is_none_or(|n| n == 0)
    {
        return Err("finite-window saved numerical/clock/model binding".into());
    }
    for (name, maximum) in [
        ("eigenvector_condition", 1e8),
        ("eigen_decomposition_relative_defect", 1e-12),
        ("window_amplified_backward_indicator", 1e-8),
        ("maximum_endpoint_s11_roundoff_estimate", 1e-8),
    ] {
        if p[name]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < 0. || v > maximum)
        {
            return Err(format!("unadmitted finite-window diagnostic {name}"));
        }
    }
    let condition = p["eigenvector_condition"].as_f64().unwrap();
    let floor = 1e-6 * condition.max(1.);
    if p["source_coverage_floor"].as_f64() != Some(floor)
        || p["minimum_source_dft_over_l1"]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v < floor)
    {
        return Err("finite-window source coverage".into());
    }
    Ok(())
}
pub struct Evaluator<'a> {
    model: &'a OriginalFamily,
    evidence: &'a WindowEvidence,
    window: NativeWindowSession<'a>,
    query: Option<Value>,
    preparation_s: f64,
    closed: bool,
}
fn pairs(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|z| [z.re, z.im]).collect()
}
impl<'a> Evaluator<'a> {
    pub fn new(
        model: &'a OriginalFamily,
        evidence: &'a WindowEvidence,
        limits: Limits,
    ) -> Result<Self, String> {
        let start = Instant::now();
        if evidence.bundle()["model_id"] != model.model_id()
            || evidence.bundle()["family_id"] != model.coefficients().family_id()
        {
            return Err("window evidence belongs to another model".into());
        }
        let window = NativeWindowSession::prepare(
            model.coefficients(),
            evidence.electric_rank(),
            evidence.dt(),
            evidence.source(),
            limits,
        )
        .map_err(|e| format!("finite-window preparation: {e:?}"))?;
        Ok(Self {
            model,
            evidence,
            window,
            query: None,
            preparation_s: start.elapsed().as_secs_f64(),
            closed: false,
        })
    }
    /// Keep explicit implementation selection. In particular, `auto` cannot
    /// silently omit the original native alternatives and claim a winner.
    pub fn set_query(
        &mut self,
        query: &Value,
        mode: &str,
        implementation: &str,
        device: &str,
        precision: &str,
    ) -> Result<(), String> {
        self.query = None;
        if self.closed {
            return Err("finite-window evaluator closed".into());
        }
        if mode != "reduced"
            || implementation != "whole_device_window"
            || device != "cpu"
            || precision != "float64"
        {
            return Err(
                "only explicit CPU FP64 reduced/whole_device_window is migrated by this caller"
                    .into(),
            );
        }
        self.evidence.admit(query)?;
        self.query = Some(query.clone());
        Ok(())
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.window.fresh_solve_count()
    }
    pub fn last_factor_attempt(&self) -> super::window::FactorAttempt {
        self.window.last_factor_attempt()
    }
    pub fn evaluate(&mut self, cancel: impl FnMut() -> bool) -> Result<Value, String> {
        if self.closed {
            return Err("finite-window evaluator closed".into());
        }
        let query = self
            .query
            .as_ref()
            .ok_or("no admitted finite-window query")?;
        self.evidence.admit(query)?;
        let start = Instant::now();
        let output = self
            .window
            .evaluate(
                query["width_mm"].as_f64().ok_or("width")?,
                self.evidence.frequencies(),
                self.model.coefficients().family_id(),
                cancel,
            )
            .map_err(|e| format!("finite-window numerical refusal: {e:?}"))?;
        let diagnostics = &output.diagnostics;
        let numerical = json!({"response_kind":RESPONSE_KIND,"dt_s":output.dt,"sample_count":output.samples,"duration_s":output.dt*output.samples as f64,"active_source_samples":output.active_source_samples,"zero_source_suffix_skipped_exactly":output.samples-output.active_source_samples,"initial_state":"zero","port_clock":"(n+1/2)*dt","eigenvector_condition":diagnostics.eigenvector_condition,"eigen_decomposition_relative_defect":diagnostics.eigen_relative_defect,"model_id":self.model.model_id(),"family_id":self.model.coefficients().family_id(),"modal_backward_error_eta":diagnostics.backward_error,"window_amplified_backward_indicator":diagnostics.window_amplified_backward,"maximum_endpoint_s11_roundoff_estimate":diagnostics.maximum_s11_roundoff,"minimum_source_dft_over_l1":diagnostics.minimum_source_coverage,"source_coverage_floor":diagnostics.source_coverage_floor,"source_transform":match output.source_transform {SourceTransform::DirectDft=>"direct_dft",SourceTransform::UniformCzt=>"czt"},"fresh_solve_count":output.fresh_solve_count,"all_modes_retained":true,"factor_cache_hit":output.factor_cache_hit,"factorization_count":usize::from(!output.factor_cache_hit),"electric_rank":self.evidence.electric_rank(),"magnetic_rank":self.model.coefficients().rank()-self.evidence.electric_rank(),"dft_sign":"negative","window":"rectangular","endpoint_term_retained":true,"reference_impedance_ohm":self.model.coefficients().z0(),"full_grid_propagation":false,"native_response_lookup":false,"physical_convergence":"not_established"});
        let result = json!({"schema":RESULT_SCHEMA,"query":query,"actual_mode":"reduced","requested_mode":"reduced","implementation_mode":"whole_device_window","executed_mode":"whole_device_window","actual_device":"cpu","precision":"float64/complex128","frequencies_hz":output.frequencies_hz,"voltage":pairs(&output.voltage),"current":pairs(&output.current),"source_voltage":pairs(&output.source_voltage),"s11":pairs(&output.s11),"impedance_ohm":output.impedance.iter().map(|z|z.map(|v|[v.re,v.im])).collect::<Vec<_>>(),"impedance_pole":output.impedance.iter().map(Option::is_none).collect::<Vec<_>>(),"excitation_valid":vec![true;output.s11.len()],"evidence":{"response_kind":RESPONSE_KIND,"fresh_solve_count":output.fresh_solve_count,"planning_solve_count":0,"production_solve_count":output.fresh_solve_count,"publication_origin":"fresh_production","physical_convergence":"not_established","mathematical_certificate":false,"full_grid_update_calls_this_evaluation":0,"operational_reference_solves_this_evaluation":0,"reduced_endpoint_executed":true,"model_id":self.model.model_id(),"family_id":self.model.coefficients().family_id(),"numerical_provenance":numerical,"actual_terminal_clock":"(n+1/2)*dt (explicit midpoint)","contract":self.evidence.bundle()["contract"]},"timings_s":{"factorization":output.timings.factorization_s,"endpoint":output.timings.endpoint_s,"spectrum":output.timings.spectrum_s,"total":output.timings.total_s},"planning":{"source":"explicit_implementation","selected":"whole_device_window","operational_planning_solve_count":0,"offline_preparation":self.evidence.bundle()["offline_preparation"],"selection_rule":"explicit request; no alternatives measured or speed claim"},"preparation_wall_s":self.preparation_s,"planning_wall_s":0.,"complete_evaluation_wall_s":start.elapsed().as_secs_f64(),"timing_scope":"caller preparation excludes archive load; evaluation excludes output persistence, which the worker charges separately","coefficient_bytes":self.model.coefficients().coefficient_bytes(),"rank":self.model.coefficients().rank(),"full_dimension":self.model.coefficients().full_dimension(),"numerical_work":{"reduced_unknowns":self.model.coefficients().rank(),"full_grid_steps":0,"represented_native_steps":output.samples},"accuracy_scope":{"kind":"empirical_exact_native_window_points","maximum_complex_s11_error":0.0025,"physical_convergence":"not_established","mathematical_certificate":false},"geometry":self.model.metadata()["metadata"]["online_contract"]["geometry"],"model_id":self.model.model_id()});
        validate_admitted_result(query, &result, &describe(self.model, self.evidence))?;
        Ok(result)
    }
    pub fn close(&mut self) {
        self.window.close();
        self.query = None;
        self.closed = true;
    }
}
impl Drop for Evaluator<'_> {
    fn drop(&mut self) {
        self.close();
    }
}

/// Strict output admission for the implemented explicit CPU branch. The later
/// native selector must use its own measured implementation/device counters.
pub fn validate_result(query: &Value, result: &Value) -> Result<(), String> {
    super::window_evidence::validate_query(query)?;
    if result["schema"] != RESULT_SCHEMA
        || result["query"] != *query
        || result["frequencies_hz"] != query["frequencies_hz"]
        || result["actual_mode"] != "reduced"
        || result["implementation_mode"] != "whole_device_window"
        || result["actual_device"] != "cpu"
        || result["precision"] != "float64/complex128"
    {
        return Err("finite-window result identity/mode binding".into());
    }
    super::window_arrays::validate(result)?;
    if result["evidence"]["fresh_solve_count"]
        .as_u64()
        .is_none_or(|v| v == 0)
    {
        return Err("source validity/fresh count".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complete_eight_array_contract_and_explicit_mode_cannot_be_substituted() {
        let query = json!({"schema":super::super::window_evidence::QUERY_SCHEMA,"family_id":"family","width_mm":10.,"frequencies_hz":[4e9],"accuracy_policy":"validated_points","expected_evaluations":1});
        let result = json!({"schema":RESULT_SCHEMA,"query":query,"actual_mode":"reduced","implementation_mode":"whole_device_window","actual_device":"cpu","precision":"float64/complex128","frequencies_hz":[4e9],"voltage":[[1.,0.]],"current":[[0.02,0.]],"source_voltage":[[2.,0.]],"s11":[[0.,0.]],"impedance_ohm":[[50.,0.]],"impedance_pole":[false],"excitation_valid":[true],"evidence":{"fresh_solve_count":1}});
        validate_result(&query, &result).unwrap();
        for key in [
            "voltage",
            "current",
            "source_voltage",
            "s11",
            "impedance_ohm",
            "impedance_pole",
            "excitation_valid",
        ] {
            let mut bad = result.clone();
            bad.as_object_mut().unwrap().remove(key);
            assert!(validate_result(&query, &bad).is_err(), "{key}");
        }
        for (key, value) in [
            ("actual_mode", json!("adaptive")),
            ("actual_device", json!("cuda")),
            ("precision", json!("float32/complex64")),
            ("impedance_pole", json!([true])),
        ] {
            let mut bad = result.clone();
            bad[key] = value;
            assert!(validate_result(&query, &bad).is_err());
        }
    }

    #[test]
    fn saved_admission_binds_exact_width_clock_and_original_spectral_guards() {
        let query = json!({"schema":super::super::window_evidence::QUERY_SCHEMA,"family_id":"f","width_mm":10.,"frequencies_hz":[4e9],"accuracy_policy":"validated_points","expected_evaluations":1});
        let contract = json!({"sample_count":32,"dt_s":1e-12,"electric_rank":1,"magnetic_rank":1});
        let descriptor = json!({"family_id":"f","model_id":"m","rank":2,"full_dimension":8,"geometry":{},"contract":contract,"query_schema":super::super::window_evidence::QUERY_SCHEMA,"frequencies_hz":[4e9],"validated_widths_mm":[10.]});
        let provenance = json!({"model_id":"m","family_id":"f","sample_count":32,"dt_s":1e-12,"electric_rank":1,"magnetic_rank":1,"port_clock":"(n+1/2)*dt","dft_sign":"negative","window":"rectangular","initial_state":"zero","endpoint_term_retained":true,"all_modes_retained":true,"fresh_solve_count":1,"eigenvector_condition":2.,"eigen_decomposition_relative_defect":1e-15,"window_amplified_backward_indicator":1e-10,"maximum_endpoint_s11_roundoff_estimate":1e-10,"source_coverage_floor":2e-6,"minimum_source_dft_over_l1":0.1});
        let result = json!({"schema":RESULT_SCHEMA,"query":query,"model_id":"m","rank":2,"full_dimension":8,"geometry":{},"actual_mode":"reduced","implementation_mode":"whole_device_window","actual_device":"cpu","precision":"float64/complex128","frequencies_hz":[4e9],"voltage":[[1.,0.]],"current":[[0.02,0.]],"source_voltage":[[2.,0.]],"s11":[[0.,0.]],"impedance_ohm":[[50.,0.]],"impedance_pole":[false],"excitation_valid":[true],"evidence":{"model_id":"m","family_id":"f","contract":contract,"fresh_solve_count":1,"physical_convergence":"not_established","mathematical_certificate":false,"full_grid_update_calls_this_evaluation":0,"operational_reference_solves_this_evaluation":0,"planning_solve_count":0,"reduced_endpoint_executed":true,"publication_origin":"fresh_production","actual_terminal_clock":"(n+1/2)*dt (explicit midpoint)","numerical_provenance":provenance}});
        validate_admitted_result(&query, &result, &descriptor).unwrap();
        for (key, value) in [
            ("sample_count", json!(33)),
            ("dt_s", json!(2e-12)),
            ("window_amplified_backward_indicator", json!(1.01e-8)),
            ("eigen_decomposition_relative_defect", json!(1.01e-12)),
            ("source_coverage_floor", json!(0.)),
            ("endpoint_term_retained", json!(false)),
        ] {
            let mut bad = result.clone();
            bad["evidence"]["numerical_provenance"][key] = value;
            assert!(
                validate_admitted_result(&query, &bad, &descriptor).is_err(),
                "{key}"
            );
        }
        let mut wrong = query.clone();
        wrong["width_mm"] = json!(10.1);
        assert!(admit_described_query(&wrong, &descriptor).is_err());
    }
}
