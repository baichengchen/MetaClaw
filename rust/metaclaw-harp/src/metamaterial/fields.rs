//! Candidate-bound regional field metrics, measured parent-child effects, tail
//! indicator and heuristic preference.
//!
//! Port of `fields.py`. Everything here is arithmetic on one candidate's own
//! observer arrays (or on two records of the same numerics for a measured
//! effect). Nothing predicts: no adjoint, gradient, sign rule or expected dB.
//! Phases are kept wherever a difference is measured (complex differences,
//! never differences of magnitudes). Tangential E is reported, never a ranking
//! input alone.
use super::{Result, np_max, observer as O, py_eq, py_truthy, scene as S};
use nalgebra::Complex;
use serde_json::{Map, Value, json};

pub type C64 = Complex<f64>;

pub const EFFECT_SCHEMA: &str = "metaclaw.harp-metamaterial-measured-effect/1";
pub const PREFERENCE_VERSION: &str = "metaclaw.harp-metamaterial-heuristic-field-preference/1";
pub const TAIL_INDICATOR: &str = "port_voltage_ringdown_tail/1";
pub const LEVEL_CLAMP_DB: i64 = 200;
pub const INFLUENCE_THRESHOLD_DB: i64 = 3;
pub const INFLUENCE_CLASSES: [&str; 4] = ["high", "medium", "low", "coarse"];
pub const QUANTITIES: [&str; 3] = ["En", "Ht", "Et"];
pub const EFFECT_LABELS: [&str; 3] = ["improved", "worsened", "inconclusive"];

fn unit(quantity: &str) -> &'static str {
    if quantity == "Ht" { "A/m" } else { "V/m" }
}

/// A level in dB as Python returns it: the clamp (or the zero fallback) is an
/// integer or `0.`; an unclamped level is a float.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    Int(i64),
    Float(f64),
}
impl Level {
    pub fn as_f64(self) -> f64 {
        match self {
            Level::Int(i) => i as f64,
            Level::Float(f) => f,
        }
    }
    pub fn to_json(self) -> Value {
        match self {
            Level::Int(i) => json!(i),
            Level::Float(f) => json!(f),
        }
    }
}

/// 20 log10(value/reference) clamped to +/-LEVEL_CLAMP_DB; (db, clamped flag).
// The negated comparisons keep Python's NaN semantics: `not (x > 0)` holds for NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub fn clamped_db(value: f64, reference: f64) -> (Level, bool) {
    if !(reference > 0.) || !(value > 0.) {
        if value > 0. && !(reference > 0.) {
            return (Level::Int(LEVEL_CLAMP_DB), true);
        }
        if !(value > 0.) && reference > 0. {
            return (Level::Int(-LEVEL_CLAMP_DB), true);
        }
        return (Level::Float(0.), true);
    }
    let db = 20. * (value / reference).log10();
    if db > LEVEL_CLAMP_DB as f64 {
        return (Level::Int(LEVEL_CLAMP_DB), true);
    }
    if db < -(LEVEL_CLAMP_DB as f64) {
        return (Level::Int(-LEVEL_CLAMP_DB), true);
    }
    (Level::Float(db), false)
}

/// Integer dB level (round half to even) and clamp flag.
pub fn level(value: f64, reference: f64) -> (i64, bool) {
    let (db, clamped) = clamped_db(value, reference);
    (db.as_f64().round_ties_even() as i64, clamped)
}

/// One `[re, im]` pair; `null` (not available) is NaN + NaN i.
pub fn complex(value: &Value) -> Result<C64> {
    if value.is_null() {
        return Ok(C64::new(f64::NAN, f64::NAN));
    }
    let pair = value
        .as_array()
        .filter(|p| p.len() == 2)
        .ok_or("complex values must be trailing [re, im] pairs")?;
    let part = |v: &Value| v.as_f64().ok_or("complex parts must be numbers");
    Ok(C64::new(part(&pair[0])?, part(&pair[1])?))
}
/// `[N][2]` pairs -> complex vector.
pub fn complex_vector(value: &Value) -> Result<Vec<C64>> {
    value
        .as_array()
        .ok_or("complex vector must be an array of pairs")?
        .iter()
        .map(complex)
        .collect()
}
/// `[P][C][F][2]` pairs -> complex array; ragged input is refused.
pub fn complex_array3(value: &Value) -> Result<Vec<Vec<Vec<C64>>>> {
    let rows = value
        .as_array()
        .ok_or("complex array must be nested lists")?;
    let out: Vec<Vec<Vec<C64>>> = rows
        .iter()
        .map(|row| {
            row.as_array()
                .ok_or("complex array must be nested lists")?
                .iter()
                .map(complex_vector)
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<_>>()?;
    let inner = out.first().map(Vec::len).unwrap_or(0);
    let depth = out
        .first()
        .and_then(|r| r.first())
        .map(Vec::len)
        .unwrap_or(0);
    if out
        .iter()
        .any(|r| r.len() != inner || r.iter().any(|c| c.len() != depth))
    {
        return Err("complex array is ragged".into());
    }
    Ok(out)
}
/// Complex `[..., F]` -> nested `[re, im]` lists; columns with valid[f] false become null.
pub fn pairs3(array: &[Vec<Vec<C64>>], valid: Option<&[bool]>) -> Value {
    json!(
        array
            .iter()
            .map(|row| row
                .iter()
                .map(|c| c
                    .iter()
                    .enumerate()
                    .map(|(f, z)| if valid.is_some_and(|v| !v[f]) {
                        Value::Null
                    } else {
                        json!([z.re, z.im])
                    })
                    .collect::<Vec<_>>())
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}

/// Observer arrays of one record (`fields` of a native record).
pub struct FieldArrays {
    pub point_ids: Vec<String>,
    pub components: Vec<String>,
    pub frequencies_hz: Vec<Value>,
    pub peak: Vec<Vec<Vec<C64>>>,
    pub source_valid: Vec<bool>,
}
fn strings(value: &Value, what: &str) -> Result<Vec<String>> {
    value
        .as_array()
        .ok_or_else(|| format!("{what} must be a list"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("{what} entries must be text"))
        })
        .collect()
}
impl FieldArrays {
    pub fn from_json(fields: &Value) -> Result<Self> {
        Ok(Self {
            point_ids: strings(&fields["point_ids"], "point_ids")?,
            components: strings(&fields["components"], "components")?,
            frequencies_hz: fields["frequencies_hz"]
                .as_array()
                .ok_or("frequencies_hz must be a list")?
                .clone(),
            peak: complex_array3(&fields["peak"])?,
            source_valid: fields["source_valid"]
                .as_array()
                .map(|v| v.iter().map(py_truthy).collect())
                .unwrap_or_default(),
        })
    }
}

/// Per quantity: magnitude `[P][F]` and complex vector `[P][F][n]`.
pub struct Quantity {
    pub magnitude: Vec<Vec<f64>>,
    pub vector: Vec<Vec<Vec<C64>>>,
}

/// |En|, |Ht|, |Et| per probe and frequency from normalized peak phasors
/// (index order of [`QUANTITIES`]).
pub fn probe_quantities(fields: &FieldArrays) -> Result<[Quantity; 3]> {
    let peak = &fields.peak;
    if peak.len() != fields.point_ids.len()
        || peak
            .first()
            .is_some_and(|r| r.len() != fields.components.len())
    {
        return Err("peak phasor array shape differs from point/component rosters".into());
    }
    let frequencies = peak.first().and_then(|r| r.first()).map_or(0, Vec::len);
    let regions = O::regions();
    let mut out: [Quantity; 3] = std::array::from_fn(|_| Quantity {
        magnitude: vec![vec![0.; frequencies]; fields.point_ids.len()],
        vector: vec![Vec::new(); fields.point_ids.len()],
    });
    for (p, pid) in fields.point_ids.iter().enumerate() {
        let region = regions
            .iter()
            .find(|r| r.point_ids.contains(pid))
            .ok_or_else(|| format!("probe is not part of the frozen regional protocol: {pid}"))?;
        let selections: [&[String]; 3] = [
            std::slice::from_ref(&region.normal_component),
            &region.tangential_h,
            &region.tangential_e,
        ];
        for (q, names) in selections.iter().enumerate() {
            let index: Vec<usize> = names
                .iter()
                .map(|n| {
                    fields
                        .components
                        .iter()
                        .position(|c| c == n)
                        .ok_or_else(|| format!("{n} is not in list"))
                })
                .collect::<Result<_>>()?;
            out[q].vector[p] = (0..frequencies)
                .map(|f| index.iter().map(|&c| peak[p][c][f]).collect())
                .collect();
            for (f, slot) in out[q].magnitude[p].iter_mut().enumerate() {
                let sum: f64 = index
                    .iter()
                    .map(|&c| {
                        let a = peak[p][c][f].norm();
                        a * a
                    })
                    .fold(0., |acc, x| acc + x);
                *slot = sum.sqrt();
            }
        }
    }
    Ok(out)
}

/// sqrt(mean(x^2)) with numpy's sequential small-array reduction.
fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|x| x * x).fold(0., |a, b| a + b) / values.len() as f64).sqrt()
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.
    }
}

fn frequency_u64(value: &Value) -> Result<u64> {
    value
        .as_u64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|f| f.is_finite() && *f >= 0.)
                .map(|f| f as u64)
        })
        .ok_or_else(|| "frequency must be a nonnegative number".into())
}

/// Core-shaped field evidence plus the numerical detail, from one candidate's
/// own arrays. Levels are integer dB of the region RMS relative to the
/// same-candidate, same-frequency median over the sixteen side regions. Rows
/// exist only at source-valid frequencies. Returns `(evidence, detail)`.
pub fn region_metrics(
    fields: &FieldArrays,
    candidate_id: &str,
    native_run_id: &str,
) -> Result<(Value, Value)> {
    let frequencies: Vec<u64> = fields
        .frequencies_hz
        .iter()
        .map(frequency_u64)
        .collect::<Result<_>>()?;
    if frequencies != O::FREQUENCIES_HZ {
        return Err("observer frequencies differ from the frozen protocol".into());
    }
    let valid = &fields.source_valid;
    if valid.len() != frequencies.len() {
        return Err("source validity length differs from the frequency roster".into());
    }
    let quantities = probe_quantities(fields)?;
    let regions = O::regions();
    let point_index = |pid: &String| {
        fields
            .point_ids
            .iter()
            .position(|p| p == pid)
            .ok_or_else(|| format!("probe {pid} missing from the record"))
    };
    // rms[q][f][region]
    let mut rms_values = vec![vec![vec![f64::NAN; regions.len()]; frequencies.len()]; 3];
    let mut detail_regions = Map::new();
    for (r, region) in regions.iter().enumerate() {
        let rows: Vec<usize> = region
            .point_ids
            .iter()
            .map(point_index)
            .collect::<Result<_>>()?;
        let mut per_frequency = Vec::new();
        for (fi, &f) in frequencies.iter().enumerate() {
            let mut record = json!({"frequency_hz":f,"source_valid":valid[fi],"row":null});
            if valid[fi] {
                for (q, name) in QUANTITIES.iter().enumerate() {
                    let magnitudes: Vec<f64> = rows
                        .iter()
                        .map(|&p| quantities[q].magnitude[p][fi])
                        .collect();
                    if !magnitudes.iter().all(|m| m.is_finite()) {
                        return Err(format!(
                            "nonfinite normalized field magnitude at source-valid frequency {f} Hz"
                        ));
                    }
                    let value = rms(&magnitudes);
                    rms_values[q][fi][r] = value;
                    let (absolute, absolute_clamped) = clamped_db(value, 1.);
                    let spread = if value > 0. {
                        clamped_db(np_max(magnitudes.iter().copied()), value).0
                    } else {
                        Level::Float(0.)
                    };
                    record[*name] = json!({"rms":value,"unit":unit(name),"probe_magnitudes":magnitudes,
                        "absolute_db_re_1_unit":absolute.to_json(),"absolute_clamped":absolute_clamped,
                        "spread_db":spread.to_json()});
                }
            }
            per_frequency.push(record);
        }
        detail_regions.insert(
            region.region_id.clone(),
            json!({"region_id":region.region_id,"point_ids":region.point_ids,"standoff_mm":region.standoff_mm,
                "coarse":region.coarse,"normal_component":region.normal_component,"tangential_e":region.tangential_e,
                "tangential_h":region.tangential_h,"per_frequency":per_frequency}),
        );
    }
    let side: Vec<usize> = (0..regions.len()).filter(|&r| !regions[r].coarse).collect();
    let mut references = vec![vec![f64::NAN; frequencies.len()]; 3];
    let mut references_json = Map::new();
    for (q, name) in QUANTITIES.iter().enumerate() {
        let mut by_frequency = Map::new();
        for (fi, &f) in frequencies.iter().enumerate() {
            if valid[fi] {
                let values: Vec<f64> = side.iter().map(|&r| rms_values[q][fi][r]).collect();
                references[q][fi] = median(&values);
                by_frequency.insert(f.to_string(), json!(references[q][fi]));
            }
        }
        references_json.insert((*name).into(), Value::Object(by_frequency));
    }
    let mut rows = Vec::new();
    for (r, region) in regions.iter().enumerate() {
        for (fi, &f) in frequencies.iter().enumerate() {
            if !valid[fi] {
                continue;
            }
            let record = &mut detail_regions[&region.region_id]["per_frequency"][fi];
            let mut levels = [0i64; 3];
            for (q, name) in QUANTITIES.iter().enumerate() {
                let (l, clamped) = level(rms_values[q][fi][r], references[q][fi]);
                levels[q] = l;
                record[*name]["relative_db"] = json!(l);
                record[*name]["relative_reference_rms"] = json!(references[q][fi]);
                record[*name]["relative_clamped"] = json!(clamped);
            }
            let spread_db = record["En"]["spread_db"].as_f64().unwrap_or(f64::NAN);
            let spread = spread_db.round_ties_even() as i64;
            let id = format!("fe:{candidate_id}:{}:{f}", region.region_id);
            record["row"] = json!(id);
            rows.push(json!({"evidence_id":id,"candidate_id":candidate_id,"region_id":region.region_id,
                "frequency_hz":f,"En_db":levels[0],"Ht_db":levels[1],"Et_db":levels[2],
                "spread_db":spread.clamp(-LEVEL_CLAMP_DB, LEVEL_CLAMP_DB),"standoff_mm":region.standoff_mm,
                "receipt_ref":native_run_id}));
        }
    }
    let valid_hz: Vec<u64> = frequencies
        .iter()
        .zip(valid)
        .filter(|(_, v)| **v)
        .map(|(f, _)| *f)
        .collect();
    let invalid_hz: Vec<u64> = frequencies
        .iter()
        .zip(valid)
        .filter(|(_, v)| !**v)
        .map(|(f, _)| *f)
        .collect();
    let evidence = json!({"schema":O::EVIDENCE_SCHEMA,"candidate_id":candidate_id,"native_run_id":native_run_id,
        "normalization":O::NORMALIZATION,"source_valid_hz":valid_hz,"rows":rows});
    let detail = json!({"version":O::PROTOCOL_VERSION,"candidate_id":candidate_id,"native_run_id":native_run_id,
        "evidence_class":"sparse fixed stand-off air probes; region RMS over four probes of normalized peak phasors",
        "normalization":O::NORMALIZATION,"available_power_w":O::AVAILABLE_POWER_W,
        "level_definition":"integer dB of region RMS relative to the same-candidate, same-frequency median over the 16 side regions; absolute dB re 1 V/m or 1 A/m retained; spread = 20 log10(max probe |En| / RMS |En|)",
        "reference_rms":references_json,"reference_scope":"median over the 16 side regions at the same source-valid frequency",
        "standoff_statement":O::STANDOFF_STATEMENT,
        "et_note":"tangential E vanishes on copper by the boundary condition; Et is reported, never a ranking input alone",
        "regions":detail_regions,"source_valid_hz":valid_hz,"rows_omitted_source_invalid":invalid_hz});
    Ok((evidence, detail))
}

/// Port ring-down indicator: max |v_port| over the last `fraction` of samples /
/// global max. A finite-window indicator only, never a gate by itself.
pub fn tail_indicator(
    port_history: &[Vec<f64>],
    sample_times_s: Option<&[f64]>,
    fraction: f64,
) -> Result<Value> {
    let columns = port_history.first().map_or(0, Vec::len);
    if port_history.is_empty() || columns < 1 || port_history.iter().any(|r| r.len() != columns) {
        return Err(
            "port history must be [samples, columns] with the port voltage in column 0".into(),
        );
    }
    let voltage: Vec<f64> = port_history.iter().map(|r| r[0].abs()).collect();
    if !voltage.iter().all(|v| v.is_finite()) {
        return Err("nonfinite port history".into());
    }
    let n = voltage.len();
    let k = ((fraction * n as f64).ceil() as usize).max(1);
    let global_peak = np_max(voltage.iter().copied());
    let index = voltage
        .iter()
        .position(|&v| v == global_peak)
        .unwrap_or_default();
    let tail_peak = np_max(voltage[n.saturating_sub(k)..].iter().copied());
    let time = sample_times_s.and_then(|t| t.get(index).copied());
    let valid = global_peak > 0.;
    Ok(
        json!({"indicator":TAIL_INDICATOR,"last_fraction":fraction,"samples":n,"tail_samples":k,
        "global_peak_v":global_peak,"global_peak_index":index,"global_peak_time_s":time,
        "tail_peak_v":tail_peak,"ratio":if valid {Some(tail_peak/global_peak)} else {None},
        "valid":valid,"invalid_reason":if valid {None} else {Some("zero global peak: invalid, not zero tail")},
        "note":"finite-window indicator only; not a convergence, accuracy or adequacy statement; raw history retained in spectra.npz"}),
    )
}

struct TargetDb {
    frequency_hz: u64,
    s11_db: f64,
    miss_db: f64,
    index: usize,
}

fn targets_db(s11: &Value, frequencies: &[Value]) -> Result<(Vec<C64>, Vec<TargetDb>)> {
    let values = complex_vector(s11)?;
    let mut rows = Vec::new();
    for f in S::TARGETS_HZ {
        let index = frequencies
            .iter()
            .position(|v| py_eq(v, &json!(f)))
            .ok_or_else(|| format!("{f} is not in list"))?;
        let magnitude = values
            .get(index)
            .ok_or("S11 sample count differs from the sweep")?
            .norm();
        let clipped = if magnitude.is_nan() {
            f64::NAN
        } else {
            magnitude.max(1e-15)
        };
        let db = 20. * clipped.log10();
        let excess = db - S::TARGET_MAX_S11_DB;
        rows.push(TargetDb {
            frequency_hz: f,
            s11_db: db,
            miss_db: if excess > 0. { excess } else { 0. },
            index,
        });
    }
    Ok((values, rows))
}

fn get<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}
fn or_empty(value: &Value) -> Value {
    if py_truthy(value) {
        value.clone()
    } else {
        json!({})
    }
}

/// Keys whose values differ between two records (empty when comparable).
pub fn same_numerics(parent: &Value, child: &Value) -> Vec<String> {
    let mut reasons = Vec::new();
    for key in ["scene_id", "scene_revision", "builder"] {
        if !py_eq(get(&parent["binding"], key), get(&child["binding"], key)) {
            reasons.push(key.to_owned());
        }
    }
    for key in ["route", "numerical_settings"] {
        if !py_eq(get(parent, key), get(child, key)) {
            reasons.push(key.to_owned());
        }
    }
    let (pr, cr) = (
        or_empty(get(parent, "resource")),
        or_empty(get(child, "resource")),
    );
    for key in [
        "dt_seconds",
        "required_time_steps_per_forward",
        "grid_cells",
    ] {
        if !py_eq(get(&pr, key), get(&cr, key)) {
            reasons.push(format!("resource.{key}"));
        }
    }
    if !py_eq(get(parent, "frequencies_hz"), get(child, "frequencies_hz")) {
        reasons.push("frequencies_hz".into());
    }
    let (pf, cf) = (
        or_empty(get(parent, "fields")),
        or_empty(get(child, "fields")),
    );
    for key in ["point_ids", "components", "frequencies_hz"] {
        if !py_eq(get(&pf, key), get(&cf, key)) {
            reasons.push(format!("fields.{key}"));
        }
    }
    reasons
}

fn label(change_improves: bool, change_worsens: bool) -> &'static str {
    if change_improves {
        "improved"
    } else if change_worsens {
        "worsened"
    } else {
        "inconclusive"
    }
}

/// Exact, phase-preserving parent -> child differences from two records of the
/// same numerics. Categorical labels are computed here so a small model never
/// infers a sign. `min_improvement_db` is echoed as given.
pub fn measured_effect(
    parent: &Value,
    child: &Value,
    region_ids: &[String],
    min_improvement_db: Option<&Value>,
) -> Result<Value> {
    let (pb, cb) = (&parent["binding"], &child["binding"]);
    if py_eq(&pb["candidate_id"], &cb["candidate_id"])
        && py_eq(get(pb, "record_id"), get(cb, "record_id"))
    {
        return Err("measured effect needs two distinct records".into());
    }
    let mismatch = same_numerics(parent, child);
    if !mismatch.is_empty() {
        return Err(format!(
            "records are not comparable (different numerics): {}",
            mismatch.join(", ")
        ));
    }
    let threshold = match min_improvement_db {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_f64().ok_or("min_improvement_db must be a number")?),
    };
    let frequencies = parent["frequencies_hz"]
        .as_array()
        .ok_or("frequencies_hz must be a list")?;
    let (s_parent, t_parent) = targets_db(&parent["s11"], frequencies)?;
    let (s_child, t_child) = targets_db(&child["s11"], frequencies)?;
    if s_parent.len() != s_child.len() {
        return Err("S11 sample counts differ".into());
    }
    let delta: Vec<C64> = s_child.iter().zip(&s_parent).map(|(c, p)| c - p).collect();
    let mut targets = Vec::new();
    for (a, b) in t_parent.iter().zip(&t_child) {
        let change = b.s11_db - a.s11_db;
        let d = delta[a.index];
        targets.push(
            json!({"frequency_hz":a.frequency_hz,"parent_s11_db":a.s11_db,"child_s11_db":b.s11_db,
            "delta_s11_db":change,"complex_delta":[d.re,d.im],"abs_complex_delta":d.norm(),
            "label":threshold.map(|m| label(change <= -m, change >= m))}),
        );
    }
    let objective_parent = t_parent.iter().fold(0., |s, t| s + t.miss_db);
    let objective_child = t_child.iter().fold(0., |s, t| s + t.miss_db);
    let mut sorted_regions = region_ids.to_vec();
    sorted_regions.sort();
    let native = |b: &Value| {
        b.get("native_run_id")
            .cloned()
            .unwrap_or_else(|| get(b, "record_id").clone())
    };
    let mut effect = json!({"schema":EFFECT_SCHEMA,
        "effect_id":format!("me:{}:{}", super::py_str(&pb["candidate_id"]), super::py_str(&cb["candidate_id"])),
        "parent_candidate_id":pb["candidate_id"],"child_candidate_id":cb["candidate_id"],
        "parent_native_run_id":native(pb),"child_native_run_id":native(cb),
        "region_ids":sorted_regions,"targets":targets,
        "objective_sum_excess_db":{"parent":objective_parent,"child":objective_child,"delta":objective_child-objective_parent,
            "label":threshold.map(|m| label(objective_parent-objective_child > m, objective_child-objective_parent > m))},
        "min_improvement_db":min_improvement_db.cloned().unwrap_or(Value::Null),
        "max_abs_complex_delta_all_samples":np_max(delta.iter().map(|d| d.norm())),
        "complex_delta_all_samples":delta.iter().map(|d| [d.re, d.im]).collect::<Vec<_>>(),
        "validity":"valid for this (parent, child) pair only; stale once the parent changes",
        "no_prediction":"measured differences; no gradient, adjoint, sign rule or expected dB is derived","fields":null});
    if py_truthy(get(parent, "fields")) && py_truthy(get(child, "fields")) {
        let fp = FieldArrays::from_json(&parent["fields"])?;
        let fc = FieldArrays::from_json(&child["fields"])?;
        let qp = probe_quantities(&fp)?;
        let qc = probe_quantities(&fc)?;
        let valid: Vec<bool> = fp
            .source_valid
            .iter()
            .zip(&fc.source_valid)
            .map(|(a, b)| *a && *b)
            .collect();
        let mut rows = Map::new();
        for region in O::regions() {
            let probes: Vec<usize> = region
                .point_ids
                .iter()
                .map(|pid| {
                    fp.point_ids
                        .iter()
                        .position(|p| p == pid)
                        .ok_or_else(|| format!("probe {pid} missing from the parent record"))
                })
                .collect::<Result<_>>()?;
            let mut per_frequency = Vec::new();
            for (fi, f) in O::FREQUENCIES_HZ.iter().enumerate() {
                let both = *valid
                    .get(fi)
                    .ok_or("source validity shorter than the frequency roster")?;
                if !both {
                    per_frequency.push(json!({"frequency_hz":f,"source_valid_both":false}));
                    continue;
                }
                let mut entry = json!({"frequency_hz":f,"source_valid_both":true});
                for (q, name) in QUANTITIES.iter().enumerate() {
                    let diff: Vec<f64> = probes
                        .iter()
                        .map(|&p| {
                            qc[q].vector[p][fi]
                                .iter()
                                .zip(&qp[q].vector[p][fi])
                                .map(|(c, p)| {
                                    let a = (c - p).norm();
                                    a * a
                                })
                                .fold(0., |s, x| s + x)
                                .sqrt()
                        })
                        .collect();
                    let parent_magnitudes: Vec<f64> =
                        probes.iter().map(|&p| qp[q].magnitude[p][fi]).collect();
                    let parent_rms = rms(&parent_magnitudes);
                    let value = rms(&diff);
                    entry[*name] = json!({"rms_complex_difference":value,"unit":unit(name),"parent_rms":parent_rms,
                        "relative_to_parent_db":clamped_db(value, parent_rms).0.to_json()});
                }
                per_frequency.push(entry);
            }
            rows.insert(
                region.region_id.clone(),
                json!({"touched":region_ids.contains(&region.region_id),"standoff_mm":region.standoff_mm,
                    "per_frequency":per_frequency}),
            );
        }
        let both_hz: Vec<u64> = O::FREQUENCIES_HZ
            .iter()
            .zip(&valid)
            .filter(|(_, v)| **v)
            .map(|(f, _)| *f)
            .collect();
        effect["fields"] = json!({"definition":"per region and frequency: RMS over probes of |F_child - F_parent| with complex phasors (phase preserved); never a difference of magnitudes",
            "source_valid_both_hz":both_hz,"regions":rows});
    }
    Ok(effect)
}

fn number(value: &Value) -> f64 {
    match value {
        Value::Bool(b) => f64::from(u8::from(*b)),
        _ => value.as_f64().unwrap_or(f64::NAN),
    }
}

/// Influence class per catalogue item from the current parent's own field
/// levels. Heuristic, no sign. `parent_evidence` may be null.
pub fn heuristic_preference(
    parent_evidence: &Value,
    parent_targets: &[Value],
    items: &[Value],
    parent_candidate_id: &str,
) -> Result<Value> {
    let mut receipt = json!({"version":PREFERENCE_VERSION,
        "label":"heuristic influence only: magnitude of the parent field at touched regions; no sign, no gradient, no predicted dB",
        "parent_candidate_id":parent_candidate_id,"parent_native_run_id":null,"worst_unmet_target_hz":null,
        "inputs":{},"ranks":{},"reason":null,"threshold_db":INFLUENCE_THRESHOLD_DB,"class_order":INFLUENCE_CLASSES});
    let unmet: Vec<&Value> = parent_targets
        .iter()
        .filter(|t| !py_truthy(&t["met"]))
        .collect();
    if unmet.is_empty() {
        receipt["reason"] = json!("all sampled targets met at the parent; nothing to rank");
        return Ok(receipt);
    }
    let key = |t: &Value| (number(&t["s11_db"]), -number(&t["frequency_hz"]));
    let mut worst = unmet[0];
    for t in &unmet[1..] {
        let (a, b) = (key(t), key(worst));
        if a.0 > b.0 || (a.0 == b.0 && a.1 > b.1) {
            worst = t;
        }
    }
    let worst_hz = number(&worst["frequency_hz"]).trunc();
    receipt["worst_unmet_target_hz"] = json!(worst_hz as i64);
    if !py_truthy(parent_evidence)
        || !py_eq(
            get(parent_evidence, "candidate_id"),
            &json!(parent_candidate_id),
        )
    {
        receipt["reason"] = json!("no field evidence bound to this parent");
        return Ok(receipt);
    }
    let mut levels = Map::new();
    for row in parent_evidence["rows"]
        .as_array()
        .ok_or("parent evidence rows must be a list")?
    {
        if number(&row["frequency_hz"]) == worst_hz
            && py_eq(&row["candidate_id"], &json!(parent_candidate_id))
        {
            let (en, ht) = (&row["En_db"], &row["Ht_db"]);
            let chosen = if number(ht) > number(en) { ht } else { en };
            let id = row["region_id"].as_str().ok_or("region_id must be text")?;
            levels.insert(id.to_owned(), chosen.clone());
        }
    }
    let expected: std::collections::BTreeSet<String> = O::region_ids().into_iter().collect();
    if levels
        .keys()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>()
        != expected
    {
        receipt["reason"] = json!(
            "parent field evidence incomplete at the worst unmet target (source-invalid or missing regions)"
        );
        return Ok(receipt);
    }
    receipt["parent_native_run_id"] = parent_evidence["native_run_id"].clone();
    receipt["inputs"] = Value::Object(levels.clone());
    let mut scored = Vec::new();
    for item in items {
        let regions: Vec<String> = if py_truthy(get(item, "region_ids")) {
            strings(&item["region_ids"], "region_ids")?
        } else {
            Vec::new()
        };
        let side: Vec<&String> = regions.iter().filter(|r| *r != "top").collect();
        let (influence, level) = if regions.is_empty() {
            ("coarse", Value::Null)
        } else if side.is_empty() {
            ("coarse", levels["top"].clone())
        } else {
            let mut best = levels
                .get(side[0].as_str())
                .ok_or_else(|| format!("unknown region {}", side[0]))?;
            for r in &side[1..] {
                let v = levels
                    .get(r.as_str())
                    .ok_or_else(|| format!("unknown region {r}"))?;
                if number(v) > number(best) {
                    best = v;
                }
            }
            let l = number(best);
            let class = if l >= INFLUENCE_THRESHOLD_DB as f64 {
                "high"
            } else if l <= -(INFLUENCE_THRESHOLD_DB as f64) {
                "low"
            } else {
                "medium"
            };
            (class, best.clone())
        };
        let class = INFLUENCE_CLASSES
            .iter()
            .position(|c| *c == influence)
            .unwrap_or_default();
        let edit = item["edit_id"]
            .as_str()
            .ok_or("edit_id must be text")?
            .to_owned();
        scored.push((class, edit, influence, level, regions));
    }
    scored.sort_by(|a, b| (a.0, &a.1).cmp(&(b.0, &b.1)));
    let mut ranks = Map::new();
    for (rank, (_, edit, influence, level, regions)) in scored.into_iter().enumerate() {
        ranks.insert(
            edit,
            json!({"rank":rank,"influence":influence,"level_db":level,"region_ids":regions}),
        );
    }
    receipt["ranks"] = Value::Object(ranks);
    Ok(receipt)
}
