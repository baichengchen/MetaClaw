//! Original whole_device_dynamic_repair algebra: the offline electric
//! rank-exchange candidate, its declared plan, metadata scrubbing and the
//! time-only partial-width admission. The old basis prefix is protected; a
//! declared number of trailing directions is replaced by POD directions of
//! actual changed-design fields, never growing the electric order. The result
//! is an unqualified candidate: curl completion and independent validation
//! remain separate calls, and no old accuracy claim is inherited.
use super::{
    family_law::{check, frobenius, orthogonality_error},
    pod::{Limits as PodLimits, StreamingPod},
};
use serde_json::{Map, Value, json};

/// Original frozen DynamicPlan admission.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicPlan {
    pub training_widths_mm: Vec<f64>,
    pub duration_ns: f64,
    pub correction_slots: usize,
    pub frequency_band_hz: [f64; 2],
    pub precision: String,
    pub samples_per_highest_period: usize,
    pub allow_partial_widths: bool,
    pub finalization_reserve_s: f64,
}

impl DynamicPlan {
    /// Original defaults: float64, four samples per highest period, no partial
    /// widths and a 10 s finalization reserve.
    pub fn new(
        training_widths_mm: Vec<f64>,
        duration_ns: f64,
        correction_slots: usize,
        frequency_band_hz: [f64; 2],
    ) -> Result<Self, String> {
        Self {
            training_widths_mm,
            duration_ns,
            correction_slots,
            frequency_band_hz,
            precision: "float64".into(),
            samples_per_highest_period: 4,
            allow_partial_widths: false,
            finalization_reserve_s: 10.,
        }
        .validated()
    }
    pub fn validated(self) -> Result<Self, String> {
        let w = &self.training_widths_mm;
        if w.is_empty()
            || !w.iter().all(|x| x.is_finite() && *x > 0.)
            || (0..w.len()).any(|i| w[..i].contains(&w[i]))
        {
            return Err("Distinct finite training widths must be declared".into());
        }
        if !self.duration_ns.is_finite() || self.duration_ns <= 0. {
            return Err("Positive native training horizon must be explicit".into());
        }
        let band = self.frequency_band_hz;
        if !(0. < band[0] && band[0] < band[1]) || !band.iter().all(|x| x.is_finite()) {
            return Err("An explicit finite physical frequency band is required".into());
        }
        if self.correction_slots < 1 {
            return Err("A positive integer replacement capacity is required".into());
        }
        if self.precision != "float64" {
            return Err("This repair route does not reduce native field precision".into());
        }
        if self.samples_per_highest_period < 4 {
            return Err(
                "At least four training samples per highest-band period are required".into(),
            );
        }
        if !self.finalization_reserve_s.is_finite() || self.finalization_reserve_s <= 0. {
            return Err("A positive finite finalization reserve must be declared".into());
        }
        Ok(self)
    }
    /// Strict JSON admission of the original dataclass fields. Integers must be
    /// JSON integers and booleans JSON booleans; numeric strings and booleans
    /// in numeric fields are rejected (the original's float() coercion of
    /// width strings is not reproduced).
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let keys = [
            "training_widths_mm",
            "duration_ns",
            "correction_slots",
            "frequency_band_hz",
            "precision",
            "samples_per_highest_period",
            "allow_partial_widths",
            "finalization_reserve_s",
        ];
        let o = v.as_object().ok_or("DynamicPlan must be a JSON object")?;
        if let Some(k) = o.keys().find(|k| !keys.contains(&k.as_str())) {
            return Err(format!("Unexpected DynamicPlan field {k}"));
        }
        let number = |key: &str, message: &str| -> Result<f64, String> {
            v[key].as_f64().ok_or_else(|| message.to_string())
        };
        let integer = |key: &str, default: Option<usize>, message: &str| -> Result<usize, String> {
            match v.get(key) {
                None => default.ok_or_else(|| message.to_string()),
                Some(x) => match x.as_u64() {
                    Some(n) => usize::try_from(n).map_err(|_| message.to_string()),
                    None if x.as_i64().is_some() => Ok(0),
                    None => Err(message.to_string()),
                },
            }
        };
        let widths = v["training_widths_mm"]
            .as_array()
            .ok_or("Distinct finite training widths must be declared")?
            .iter()
            .map(|x| {
                x.as_f64()
                    .ok_or_else(|| "Distinct finite training widths must be declared".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let band = v["frequency_band_hz"]
            .as_array()
            .filter(|a| a.len() == 2)
            .and_then(|a| Some([a[0].as_f64()?, a[1].as_f64()?]))
            .ok_or("An explicit finite physical frequency band is required")?;
        let plan = Self {
            training_widths_mm: widths,
            duration_ns: number(
                "duration_ns",
                "Positive native training horizon must be explicit",
            )?,
            correction_slots: integer(
                "correction_slots",
                None,
                "A positive integer replacement capacity is required",
            )?,
            frequency_band_hz: band,
            precision: match v.get("precision") {
                None => "float64".into(),
                Some(p) => p
                    .as_str()
                    .ok_or("This repair route does not reduce native field precision")?
                    .into(),
            },
            samples_per_highest_period: integer(
                "samples_per_highest_period",
                Some(4),
                "At least four training samples per highest-band period are required",
            )?,
            allow_partial_widths: match v.get("allow_partial_widths") {
                None => false,
                Some(b) => b
                    .as_bool()
                    .ok_or("Partial-width policy must be an explicit boolean")?,
            },
            finalization_reserve_s: match v.get("finalization_reserve_s") {
                None => 10.,
                Some(_) => number(
                    "finalization_reserve_s",
                    "A positive finite finalization reserve must be declared",
                )?,
            },
        };
        plan.validated()
    }
    /// The original dataclasses.asdict record.
    pub fn to_json(&self) -> Value {
        json!({"training_widths_mm":self.training_widths_mm,"duration_ns":self.duration_ns,
            "correction_slots":self.correction_slots,"frequency_band_hz":self.frequency_band_hz,
            "precision":self.precision,"samples_per_highest_period":self.samples_per_highest_period,
            "allow_partial_widths":self.allow_partial_widths,
            "finalization_reserve_s":self.finalization_reserve_s})
    }
}

/// Column defects of unit-normalized nonzero mandatory directions outside the
/// row-major orthonormal block `q` (rows x k). Zero directions are skipped.
pub fn span_errors(
    q: &[f64],
    rows: usize,
    k: usize,
    directions: &[f64],
    columns: usize,
) -> Result<Vec<f64>, String> {
    if directions.iter().any(|x| !x.is_finite()) {
        return Err("mandatory directions must be a finite real matrix".into());
    }
    if rows.checked_mul(columns) != Some(directions.len()) || rows.checked_mul(k) != Some(q.len()) {
        return Err("Mandatory direction/native electric row mismatch".into());
    }
    let mut errors = Vec::new();
    for c in 0..columns {
        let norm = frobenius((0..rows).map(|r| directions[r * columns + c]));
        if norm <= 0. {
            continue;
        }
        let a: Vec<f64> = (0..rows)
            .map(|r| directions[r * columns + c] / norm)
            .collect();
        let mut p = vec![0.; k];
        for r in 0..rows {
            for j in 0..k {
                p[j] += q[r * k + j] * a[r];
            }
        }
        let residual = (0..rows).map(|r| {
            let projected: f64 = (0..k).map(|j| q[r * k + j] * p[j]).sum();
            a[r] - projected
        });
        errors.push(frobenius(residual));
    }
    Ok(errors)
}

/// A bounded *candidate*, never a guarantee of output accuracy. The leading
/// old-basis subspace is protected; equal total order is an experiment
/// constraint, not a statement about the physically required rank.
pub struct ElectricRankExchange {
    dimension: usize,
    capacity: usize,
    retained_prefix: usize,
    source_span_errors: Vec<f64>,
    mandatory: Vec<f64>,
    mandatory_columns: usize,
    accumulator: StreamingPod,
    input_columns: u64,
}

impl ElectricRankExchange {
    /// `old_basis` row-major n x rank; `mandatory` row-major n x columns.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        old_basis: &[f64],
        n: usize,
        rank: usize,
        correction_slots: usize,
        mandatory: &[f64],
        mandatory_columns: usize,
        limits: PodLimits,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, String> {
        if old_basis.iter().any(|x| !x.is_finite()) || n.checked_mul(rank) != Some(old_basis.len())
        {
            return Err("existing electric basis must be a finite real matrix".into());
        }
        if !(0 < rank && rank <= n) || orthogonality_error(old_basis, n, rank) > 1e-8 {
            return Err("Existing electric basis must be orthonormal".into());
        }
        if !(0 < correction_slots && correction_slots < rank) {
            return Err("Replacement slots must leave a nonempty protected subspace".into());
        }
        let keep = rank - correction_slots;
        let prefix: Vec<f64> = old_basis
            .chunks_exact(rank)
            .flat_map(|row| row[..keep].iter().copied())
            .collect();
        let defects = span_errors(&prefix, n, keep, mandatory, mandatory_columns)?;
        if defects.iter().any(|&d| d > 1e-8) {
            return Err("Rank exchange would remove a mandatory source/charge direction".into());
        }
        let accumulator = StreamingPod::prepare(n, rank, &prefix, keep, 1e-12, limits, &mut cancel)
            .map_err(|e| format!("StreamingPOD admission failed: {e:?}"))?;
        Ok(Self {
            dimension: n,
            capacity: rank,
            retained_prefix: keep,
            source_span_errors: defects,
            mandatory: mandatory.to_vec(),
            mandatory_columns,
            accumulator,
            input_columns: 0,
        })
    }
    /// Adds one real row-major snapshot block (n x columns). The protected
    /// prefix is eliminated by StreamingPOD reorthogonalization, never fitted.
    pub fn add(
        &mut self,
        block: &[f64],
        columns: usize,
        cancel: impl FnMut() -> bool,
    ) -> Result<(), String> {
        let record = self
            .accumulator
            .add(block, columns, cancel)
            .map_err(|e| format!("Native snapshot block rejected: {e:?}"))?;
        self.input_columns = record.snapshots;
        Ok(())
    }
    pub fn input_columns(&self) -> u64 {
        self.input_columns
    }
    pub fn accumulator(&self) -> &StreamingPod {
        &self.accumulator
    }
    /// Returns (row-major basis, actual rank, receipt). Orthogonality and the
    /// mandatory span are checked again on the final basis.
    pub fn finish(
        &self,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<(Vec<f64>, usize, Value), String> {
        if self.input_columns == 0 {
            return Err("No actual dynamic snapshots were collected".into());
        }
        check(&mut cancel)?;
        let q = self
            .accumulator
            .basis(None, &mut cancel)
            .map_err(|e| format!("StreamingPOD basis failed: {e:?}"))?;
        self.receipt(q)
    }
    /// Final admission of an explicitly supplied candidate basis (n x k).
    pub fn receipt(&self, q: Vec<f64>) -> Result<(Vec<f64>, usize, Value), String> {
        let n = self.dimension;
        if n == 0 || q.len() % n != 0 {
            return Err("Electric candidate exceeded rank/finite-value admission".into());
        }
        let k = q.len() / n;
        if k > self.capacity || q.iter().any(|x| !x.is_finite()) {
            return Err("Electric candidate exceeded rank/finite-value admission".into());
        }
        let orthogonality = orthogonality_error(&q, n, k);
        let final_span = span_errors(&q, n, k, &self.mandatory, self.mandatory_columns)?;
        if orthogonality > 1e-8 || final_span.iter().any(|&d| d > 1e-8) {
            return Err(
                "Final electric candidate lost orthogonality or mandatory source/charge span"
                    .into(),
            );
        }
        let receipt = json!({"original_electric_rank":self.capacity,
            "protected_old_prefix_rank":self.retained_prefix,
            "requested_replacement_slots":self.capacity-self.retained_prefix,
            "actual_electric_rank":k,"dynamic_snapshot_columns":self.input_columns,
            "mandatory_direction_span_errors":self.source_span_errors,
            "final_mandatory_direction_span_errors":final_span,
            "final_orthogonality_error":orthogonality,
            "construction":"retained_native_prefix_plus_POD_of_actual_dynamic_residuals",
            "accuracy":"unqualified; all original and independent cases must be checked",
            "old_tail_is_not_locked":true});
        Ok((q, k, receipt))
    }
}

fn finite_number(v: &Value) -> bool {
    v.as_f64().is_some_and(f64::is_finite)
}

fn scrub_primitive(v: &Value) -> bool {
    match v {
        Value::String(_) => true,
        Value::Number(_) => finite_number(v),
        Value::Array(a) => a.iter().all(scrub_primitive),
        _ => false,
    }
}

/// Non-admitting physical hints only. No nested certificate is copied from a
/// prior trial space, even under an otherwise physical key.
pub fn scrub_candidate_metadata(metadata: &Value) -> Result<Value, String> {
    let m = metadata
        .as_object()
        .ok_or("Candidate metadata must be a JSON object")?;
    let mut copied = Map::new();
    for key in ["origin", "fixed_coordinates"] {
        if let Some(s) = m.get(key).filter(|v| v.is_string()) {
            copied.insert(key.into(), s.clone());
        }
    }
    for key in ["native_descriptor", "parameter_law"] {
        if let Some(id) = m
            .get(key)
            .and_then(Value::as_object)
            .and_then(|o| o.get("id"))
            .filter(|v| v.is_string())
        {
            copied.insert(key.into(), json!({"id":id}));
        }
    }
    if let Some(contract) = m
        .get("online_contract")
        .and_then(Value::as_object)
        .filter(|o| !o.is_empty())
    {
        let mut result = Map::new();
        if let Some(unit) = contract.get("width_unit").filter(|v| v.is_string()) {
            result.insert("width_unit".into(), unit.clone());
        }
        if let Some(f) = contract
            .get("frequencies_hz")
            .and_then(Value::as_array)
            .filter(|a| a.iter().all(finite_number))
        {
            result.insert("frequencies_hz".into(), Value::Array(f.clone()));
        }
        let keys = [
            "id",
            "cavity_origin_mm",
            "cavity_size_mm",
            "insert_center_mm",
            "insert_size_mm",
            "width_parameter_axis",
            "port_path_mm",
            "port_bounds_mm",
            "port_reference_ohm",
        ];
        let empty = Map::new();
        let geometry = match contract.get("geometry") {
            None => Some(&empty),
            Some(g) => g.as_object(),
        };
        if let Some(geometry) = geometry {
            let mut kept = Map::new();
            for key in keys {
                if let Some(v) = geometry.get(key).filter(|v| scrub_primitive(v)) {
                    kept.insert(key.into(), v.clone());
                }
            }
            result.insert("geometry".into(), Value::Object(kept));
        }
        result.insert(
            "qualification".into(),
            json!({"physical_convergence":"unqualified","response_accuracy":"unqualified"}),
        );
        copied.insert("online_contract".into(), Value::Object(result));
    }
    copied.insert(
        "physical_convergence".into(),
        json!({"status":"unqualified"}),
    );
    copied.insert(
        "candidate_status".into(),
        json!("offline_dynamic_candidate_only"),
    );
    Ok(Value::Object(copied))
}

/// Chunk counts used by the native graph replay of `advance`, which chunks at
/// 128 steps; these graphs are prewarmed before a trajectory.
pub fn graph_counts(stride: usize, count: usize) -> Vec<usize> {
    let mut result = Vec::new();
    for requested in [
        stride.min(count),
        if stride == 0 { 0 } else { count % stride },
    ] {
        if requested >= 128 && !result.contains(&128) {
            result.push(128);
        }
        let tail = requested % 128;
        if tail != 0 && !result.contains(&tail) {
            result.push(tail);
        }
    }
    result.sort_unstable();
    result
}

/// Time-only next-width admission; no response error is read.
pub fn continue_width(remaining_s: f64, observed_width_s: f64, plan: &DynamicPlan) -> bool {
    remaining_s >= observed_width_s + plan.finalization_reserve_s
}

/// Original training snapshot stride: at least `samples_per_highest_period`
/// samples of the highest band frequency, rounded down, never below one step.
pub fn snapshot_stride(plan: &DynamicPlan, dt: f64) -> Result<usize, String> {
    if !dt.is_finite() || dt <= 0. {
        return Err("Native timestep must be finite and positive".into());
    }
    let value =
        (1. / (plan.samples_per_highest_period as f64 * plan.frequency_band_hz[1] * dt)).floor();
    Ok(if value >= 1. { value as usize } else { 1 })
}
