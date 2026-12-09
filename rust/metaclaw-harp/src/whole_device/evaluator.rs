//! Original path-free, reduced-only response caller. Full-grid qualification,
//! fallback and physical field reconstruction are separate outer operations.
//! This caller cannot claim those operations have zero cost when they occurred.
use super::{
    artifact::LoadedFamily,
    preparation::AffineCoefficients,
    response::{AccuracyPolicy, Limits, OnlineSession, ResponseError, Spectrum},
};
use serde_json::{Value, json};
use std::time::Instant;
pub const QUERY_SCHEMA: &str = "metaclaw.harp-whole-device-query/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-whole-device-result/1";
pub const MODE: &str = "whole_device_rom";
/// Pure original query contract, shared by the process caller and runtime. This
/// validates syntax only; the prepared family still owns domain admission.
pub fn validate_query(value: &Value) -> Result<(), String> {
    let keys = [
        "schema",
        "family_id",
        "width_mm",
        "frequencies_hz",
        "accuracy_policy",
    ];
    let o = value.as_object().ok_or("query must be an object")?;
    let family = value["family_id"].as_str().unwrap_or_default();
    if o.len() != keys.len()
        || keys.iter().any(|k| !o.contains_key(*k))
        || value["schema"] != QUERY_SCHEMA
        || family.is_empty()
        || family.len() > 128
        || !family.as_bytes()[0].is_ascii_alphanumeric()
        || !family
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        || value["width_mm"]
            .as_f64()
            .is_none_or(|x| !x.is_finite() || x <= 0.)
        || !matches!(
            value["accuracy_policy"].as_str(),
            Some("diagnostic" | "engineering_validated_domain" | "certified_pointwise")
        )
    {
        return Err("invalid original reduced query".into());
    }
    roster(&value["frequencies_hz"]).map_err(|_| "invalid frequency roster".to_string())?;
    Ok(())
}
/// Validate complete RF output without loading a basis or doing another solve.
/// This is output-contract verification, not an independent accuracy test.
pub fn validate_result(value: &Value, query: &Value) -> Result<(), String> {
    validate_query(query)?;
    if value["schema"] != RESULT_SCHEMA
        || value["actual_mode"] != MODE
        || value["query"] != *query
        || value["frequencies_hz"] != query["frequencies_hz"]
    {
        return Err("reduced result query/mode binding".into());
    }
    let n = query["frequencies_hz"]
        .as_array()
        .ok_or("frequencies")?
        .len();
    let pair = |v: &Value| {
        v.as_array().is_some_and(|a| {
            a.len() == 2 && a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite))
        })
    };
    for name in ["s11", "voltage", "current"] {
        if value[name]
            .as_array()
            .is_none_or(|a| a.len() != n || !a.iter().all(pair))
        {
            return Err(format!("invalid required RF array {name}"));
        }
    }
    let z = value["impedance_ohm"]
        .as_array()
        .filter(|a| a.len() == n)
        .ok_or("impedance roster")?;
    let poles = value["impedance_pole"]
        .as_array()
        .filter(|a| a.len() == n)
        .ok_or("pole roster")?;
    for (z, p) in z.iter().zip(poles) {
        if !match p.as_bool() {
            Some(true) => z.is_null(),
            Some(false) => pair(z),
            None => false,
        } {
            return Err("invalid impedance/pole pair".into());
        }
    }
    let e = &value["evidence"];
    if e["fresh_solve_count"].as_u64().is_none_or(|n| n == 0) {
        return Err("missing fresh solve count".into());
    }
    for k in [
        "full_grid_update_calls",
        "full_grid_field_allocations",
        "operational_reference_solves",
        "basis_reconstructions",
    ] {
        if e[k].as_u64() != Some(0) {
            return Err(format!("invalid reduced-only invariant {k}"));
        }
    }
    Ok(())
}
#[derive(Debug)]
pub enum Error {
    Query,
    Contract,
    Closed,
    NoQuery,
    Numerical(ResponseError),
}
impl From<ResponseError> for Error {
    fn from(e: ResponseError) -> Self {
        Self::Numerical(e)
    }
}
pub(super) fn roster(v: &Value) -> Result<Vec<f64>, Error> {
    let values = v.as_array().ok_or(Error::Contract)?;
    if values.is_empty() || values.len() > 10001 {
        return Err(Error::Contract);
    }
    let values: Vec<_> = values
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or(Error::Contract)
        })
        .collect::<Result<_, _>>()?;
    if values.windows(2).any(|v| v[0] >= v[1]) {
        return Err(Error::Contract);
    }
    Ok(values)
}
/// Only a completely read-back Rust artifact can mint this caller owner. Tall
/// bases and the native descriptor are dropped during this explicit handoff.
pub struct PreparedOnline {
    model: AffineCoefficients,
    frequencies: Vec<f64>,
    geometry: Value,
    artifact_id: String,
    admission_s: f64,
}
impl PreparedOnline {
    pub fn from_loaded(loaded: LoadedFamily<'_, '_>) -> Result<Self, Error> {
        let manifest = loaded.manifest();
        let binding = &manifest["binding"];
        let frequencies = roster(&binding["online_contract"]["frequencies_hz"])?;
        let geometry = binding["online_contract"]["geometry"]
            .as_object()
            .ok_or(Error::Contract)?;
        let family = loaded.model().family_id();
        loaded
            .model()
            .check_query(family, loaded.model().knots()[0], &frequencies)
            .map_err(|e| Error::Numerical(e.into()))?;
        let geometry = Value::Object(geometry.clone());
        let artifact_id = binding["artifact_id"]
            .as_str()
            .ok_or(Error::Contract)?
            .to_owned();
        let admission_s = loaded.admission_s;
        Ok(Self {
            model: loaded.into_online(),
            frequencies,
            geometry,
            artifact_id,
            admission_s,
        })
    }
    pub fn describe(&self) -> Value {
        json!({"family_id":self.model.family_id(),"rank":self.model.rank(),"full_dimension":self.model.full_dimension(),
        "width_bounds_mm":[self.model.knots()[0],self.model.knots().last().unwrap()],"frequencies_hz":self.frequencies,"geometry":self.geometry,
        "accuracy_scope":self.model.accuracy_scope(),"model_id":self.artifact_id,"coefficient_bytes":self.model.coefficient_bytes(),
        "actual_mode":MODE,"field_reconstruction":"separate operation; unavailable in this response query","offline_artifact_admission_s":self.admission_s})
    }
    pub fn evaluator(&self, limits: Limits) -> Result<Evaluator<'_>, Error> {
        Ok(Evaluator {
            family: self,
            session: OnlineSession::new(&self.model, limits)?,
            query: None,
            closed: false,
        })
    }
}
struct Query {
    value: Value,
    width: f64,
    policy: AccuracyPolicy,
}
fn query(value: &Value, family: &PreparedOnline) -> Result<Query, Error> {
    let object = value.as_object().ok_or(Error::Query)?;
    let fields = [
        "schema",
        "family_id",
        "width_mm",
        "frequencies_hz",
        "accuracy_policy",
    ];
    if object.len() != fields.len()
        || fields.iter().any(|f| !object.contains_key(*f))
        || value["schema"] != QUERY_SCHEMA
        || value["family_id"] != family.model.family_id()
    {
        return Err(Error::Query);
    }
    let width = value["width_mm"]
        .as_f64()
        .filter(|x| x.is_finite() && *x > 0.)
        .ok_or(Error::Query)?;
    if roster(&value["frequencies_hz"])? != family.frequencies {
        return Err(Error::Contract);
    }
    family
        .model
        .check_query(family.model.family_id(), width, &family.frequencies)
        .map_err(|_| Error::Query)?;
    let policy = match value["accuracy_policy"].as_str() {
        Some("diagnostic") => AccuracyPolicy::Diagnostic,
        Some("engineering_validated_domain") => AccuracyPolicy::EngineeringValidatedDomain,
        Some("certified_pointwise") => AccuracyPolicy::CertifiedPointwise,
        _ => return Err(Error::Query),
    };
    Ok(Query {
        value: value.clone(),
        width,
        policy,
    })
}
pub struct Evaluation {
    pub result: Value,
    pub spectrum: Spectrum,
}
pub struct Evaluator<'a> {
    family: &'a PreparedOnline,
    session: OnlineSession<'a>,
    query: Option<Query>,
    closed: bool,
}
impl Evaluator<'_> {
    pub fn fresh_solve_count(&self) -> u64 {
        self.session.fresh_solve_count()
    }
    /// Same model/device only; changing either requires explicit preparation.
    /// No stale old query remains executable after a rejected replacement.
    pub fn set_query(&mut self, value: &Value, device: &str, precision: &str) -> Result<(), Error> {
        self.query = None;
        if self.closed {
            return Err(Error::Closed);
        }
        if device != "cpu" || precision != "float64" {
            return Err(Error::Contract);
        }
        self.query = Some(query(value, self.family)?);
        Ok(())
    }
    pub fn evaluate(&mut self, cancel: impl FnMut() -> bool) -> Result<Evaluation, Error> {
        if self.closed {
            return Err(Error::Closed);
        }
        let query = self.query.as_ref().ok_or(Error::NoQuery)?;
        let begin = Instant::now();
        let spectrum = self.session.evaluate(
            self.family.model.family_id(),
            query.width,
            &self.family.frequencies,
            query.policy,
            false,
            cancel,
        )?;
        let production_s = begin.elapsed().as_secs_f64();
        let pairs =
            |v: &[super::response::Complex64]| v.iter().map(|x| [x.re, x.im]).collect::<Vec<_>>();
        let impedance: Vec<_> = spectrum
            .impedance
            .iter()
            .map(|z| z.map(|z| [z.re, z.im]))
            .collect();
        let poles: Vec<_> = spectrum.impedance.iter().map(Option::is_none).collect();
        let t = spectrum.timings;
        let result = json!({"schema":RESULT_SCHEMA,"query":query.value,"actual_mode":MODE,"executed_mode":MODE,
            "frequencies_hz":spectrum.frequencies_hz,"s11":pairs(&spectrum.s11),"impedance_ohm":impedance,"impedance_pole":poles,
            "voltage":pairs(&spectrum.voltage),"current":pairs(&spectrum.current),"geometry":self.family.geometry,
            "model_id":self.family.artifact_id,"accuracy_scope":self.family.model.accuracy_scope(),"rank":self.family.model.rank(),
            "full_dimension":self.family.model.full_dimension(),"actual_device":"cpu","precision":"float64/complex128",
            "coefficient_bytes":self.family.model.coefficient_bytes(),"production_wall_s":production_s,
            "timings_s":{"preparation":t.preparation_s,"shifted_solves":t.shifted_solves_s,"residual":t.residual_s,"output":t.output_s,"total":t.total_s},
            "evidence":{"fresh_solve_count":spectrum.fresh_solve_count,"same_operator_factors_reused":spectrum.same_operator_factors_reused,
                "full_grid_update_calls":0,"full_grid_field_allocations":0,"operational_reference_solves":0,"basis_reconstructions":0,
                "frozen_empirical_domain_covered":spectrum.frozen_empirical_domain_covered,"empirical_residual_guard_passed":spectrum.empirical_residual_guard_passed,
                "qualification":"unqualified","model_id":self.family.artifact_id},
            "output_persistence":"caller must durably save all returned numerical arrays before publishing completion",
            "offline_admission_s":self.family.admission_s});
        Ok(Evaluation { result, spectrum })
    }
    pub fn close(&mut self) {
        self.session.close();
        self.query = None;
        self.closed = true;
    }
}
