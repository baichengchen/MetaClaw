//! Offline half of finite_window_evidence: the deployment bundle builder and
//! its exact-width helpers. Pass/fail is computed from real port arrays, never
//! accepted from a flag; failed points are retained. Building a bundle is an
//! offline evidence operation, not an online reference solve, and exact
//! tested widths never authorize interpolation or a convergence claim.
use super::{
    family_law::format_g,
    original::OriginalFamily,
    window_arrays,
    window_evidence::{MAXIMUM_ERROR, OUTPUT_POLICY, RESPONSE_KIND, WindowEvidence},
};
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, path::Path};

pub const SCHEMA: &str = "metaclaw.harp-finite-window-evidence/1";
pub const MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;
pub type Result<T> = core::result::Result<T, String>;

/// Python equality of decoded JSON values: numbers by value (bool as 0/1),
/// sequences elementwise and mappings keywise.
pub fn py_eq(a: &Value, b: &Value) -> bool {
    fn numeric(v: &Value) -> Option<f64> {
        match v {
            Value::Bool(b) => Some(f64::from(u8::from(*b))),
            Value::Number(n) => n.as_f64(),
            _ => None,
        }
    }
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        (Value::Number(n), Value::Number(m)) => match (n.as_i64(), m.as_i64()) {
            (Some(i), Some(j)) => i == j,
            _ => match (n.as_u64(), m.as_u64()) {
                (Some(i), Some(j)) => i == j,
                _ => n.as_f64() == m.as_f64(),
            },
        },
        _ => match (numeric(a), numeric(b)) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
    }
}

fn real(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn truth(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn first_insert(case: &Value) -> Result<&Value> {
    case["scene"]["dielectrics"]
        .as_array()
        .and_then(|d| d.iter().find(|v| v["id"] == "insert"))
        .ok_or_else(|| "Canonical scene must identify its variable insert".into())
}

fn insert_center(case: &Value) -> Result<f64> {
    let b = &first_insert(case)?["bounds_m"];
    match (real(&b[0]), real(&b[1])) {
        (Some(lo), Some(hi)) => Ok(0.5 * (lo + hi)),
        _ => Err("Insert bounds must be numeric".into()),
    }
}

/// Original `source_from_case`: the native FP64 Gaussian-modulated midpoint
/// waveform at (n + offset) dt. Library exp/cos may differ by a few ulps.
pub fn source_from_case(case: &Value, dt: f64, count: usize, offset: f64) -> Result<Vec<f64>> {
    let s = &case["settings"];
    let get = |k: &str| real(&s[k]).ok_or_else(|| format!("Numeric source setting {k} required"));
    let sigma = 1. / (core::f64::consts::TAU * get("source_width_hz")?);
    let (amplitude, frequency, phase) = (
        get("source_amplitude")?,
        get("source_frequency_hz")?,
        get("source_phase_rad")?,
    );
    Ok((0..count)
        .map(|i| {
            let tau = (i as f64 + offset) * dt - 6. * sigma;
            let q = tau / sigma;
            amplitude
                * (-0.5 * (q * q)).exp()
                * (core::f64::consts::TAU * frequency * tau + phase).cos()
        })
        .collect())
}

/// Original `_contract`: the exact finite-window source/clock/output contract
/// of a canonical FP64 case and its reduced model.
pub fn contract(case: &Value, model: &OriginalFamily, source: &[f64]) -> Result<Value> {
    let c = model.coefficients();
    if case["precision"] != "float64" {
        return Err("Canonical native case must explicitly carry actual float64 precision".into());
    }
    for key in [
        "field_observer",
        "qualification_surface_flux",
        "surface_flux",
        "field_output",
    ] {
        if truth(&case[key]) {
            return Err(format!(
                "Finite-window route admits port outputs only: {key}"
            ));
        }
    }
    let dt = real(&case["resource"]["dt_seconds"])
        .filter(|x| x.is_finite() && *x > 0.)
        .ok_or("Finite positive native dt is required")?;
    let n = case["resource"]["required_time_steps_per_forward"]
        .as_u64()
        .filter(|n| (1..=1_000_000).contains(n))
        .ok_or("Bounded native source window is required")? as usize;
    let band = c.frequency_band_hz();
    let f = case["scene"]["frequencies_hz"]
        .as_array()
        .and_then(|a| a.iter().map(real).collect::<Option<Vec<f64>>>())
        .filter(|f| {
            !f.is_empty()
                && f.len() <= 10001
                && f.iter().all(|x| x.is_finite())
                && f.windows(2).all(|w| w[1] - w[0] > 0.)
                && f[0] >= band[0]
                && f[f.len() - 1] <= band[1]
        })
        .ok_or("Model and canonical frequency contract differ")?;
    let amplitude = real(&case["settings"]["source_amplitude"])
        .filter(|a| a.is_finite() && *a > 0.)
        .ok_or("Positive finite frozen source amplitude is required")?;
    let expected = source_from_case(case, dt, n, 0.5)?;
    let allowance = 4. * f64::EPSILON * amplitude.abs();
    if source.len() != n
        || source.iter().any(|x| !x.is_finite())
        || source
            .iter()
            .zip(&expected)
            .any(|(a, b)| !((a - b).abs() <= allowance))
    {
        return Err("Source samples differ from exact native FP64 midpoint waveform".into());
    }
    let ports = case["scene"]["ports"].as_array();
    if ports.is_none_or(|p| p.len() != 1 || real(&p[0]["reference_ohm"]) != Some(c.z0())) {
        return Err("Prepared single-port reference impedance differs".into());
    }
    if model.parameter_name() != "width_mm" {
        return Err("Finite-window route requires an explicit width_mm family".into());
    }
    let inserts = case["scene"]["dielectrics"]
        .as_array()
        .map_or(0, |d| d.iter().filter(|v| v["id"] == "insert").count());
    if inserts != 1 {
        return Err("Canonical scene must identify its variable insert".into());
    }
    let electric = model.metadata()["metadata"]["electric_rank"]
        .as_u64()
        .unwrap_or(0) as usize;
    Ok(
        json!({"response_kind":RESPONSE_KIND,"dt_s":dt,"sample_count":n,"frequencies_hz":f,
        "reference_impedance_ohm":c.z0(),"source_clock":"(n+1/2)*dt","dft_sign":"negative",
        "window":"rectangular",
        "reconstructed_source_check":"absolute 4 epsilon times source amplitude libm allowance; saved samples preserved exactly",
        "initial_state":"zero","output_policy":OUTPUT_POLICY,"precision":"float64/complex128",
        "electric_rank":electric,"magnetic_rank":c.rank() as i64-electric as i64,
        "coefficient_precision":"float64","reduced_device":"cpu"}),
    )
}

/// Original `physical_contract`: exact fixed-family physical/source witness.
pub fn physical_contract(case: &Value) -> Result<Value> {
    let mut scene = case["scene"].clone();
    let map = scene.as_object_mut().ok_or("Physical scene required")?;
    for key in ["id", "name", "revision", "provenance", "targets"] {
        map.remove(key);
    }
    let center = insert_center(case)?;
    let insert = scene["dielectrics"]
        .as_array_mut()
        .and_then(|d| d.iter_mut().find(|v| v["id"] == "insert"))
        .ok_or("Canonical scene must identify its variable insert")?;
    insert["bounds_m"][0] = json!("center-minus-width/2");
    insert["bounds_m"][1] = json!("center-plus-width/2");
    let mut candidate = case["candidate"].clone();
    candidate
        .as_object_mut()
        .ok_or("Candidate object required")?
        .remove("id");
    let s = &case["settings"];
    let mut source = serde_json::Map::new();
    for key in [
        "source_width_hz",
        "source_frequency_hz",
        "source_amplitude",
        "source_phase_rad",
    ] {
        source.insert(
            key.into(),
            s.get(key)
                .cloned()
                .ok_or(format!("Source setting {key} required"))?,
        );
    }
    Ok(
        json!({"scene":scene,"insert_center_x_m":center,"candidate":candidate,"source":source,
        "dt_s":case["resource"]["dt_seconds"],
        "sample_count":case["resource"]["required_time_steps_per_forward"],
        "native_mask":case["native_mask"],"precision":case["precision"]}),
    )
}

/// Original `_check_row_binding`.
fn check_row_binding(
    provenance: &Value,
    case: &Value,
    model: &OriginalFamily,
    contract: &Value,
    width: f64,
) -> Result<()> {
    let c = model.coefficients();
    let native = &provenance["reference_receipt"];
    let reduced = &provenance["reduced_provenance"];
    let reference = &provenance["reference_case"];
    if !reference.is_object() || !py_eq(&physical_contract(reference)?, &physical_contract(case)?) {
        return Err("Qualification reference physical/source case differs from this family".into());
    }
    let center = insert_center(reference)?;
    let bounds = &first_insert(reference)?["bounds_m"];
    if !py_eq(
        &json!([bounds[0], bounds[1]]),
        &json!([center - width * 0.0005, center + width * 0.0005]),
    ) {
        return Err("Qualification reference case differs from its exact width".into());
    }
    let actual = &native["actual"];
    if !py_eq(&native["family_id"], &json!(c.family_id()))
        || !py_eq(&native["width_mm"], &json!(width))
        || !py_eq(&native["precision"], &json!("float64"))
        || native["source_array_equal"] != true
        || native["midpoint_clock_array_equal"] != true
        || !py_eq(
            &native["native_coordinate_and_material_binding"],
            &json!("checked against compiled grid/PEC/port and exact family coefficients"),
        )
        || !py_eq(&actual["dt_s"], &contract["dt_s"])
        || !py_eq(&actual["steps"], &contract["sample_count"])
        || !py_eq(&actual["completed_steps"], &contract["sample_count"])
    {
        return Err(
            "Native qualification lacks matching family, clock, source and execution evidence"
                .into(),
        );
    }
    let expected = json!({"model_id":model.model_id(),"family_id":c.family_id(),
        "response_kind":RESPONSE_KIND,"dt_s":contract["dt_s"],"sample_count":contract["sample_count"],
        "port_clock":"(n+1/2)*dt","electric_rank":contract["electric_rank"],
        "magnetic_rank":contract["magnetic_rank"]});
    if expected
        .as_object()
        .unwrap()
        .iter()
        .any(|(k, v)| !py_eq(&reduced[k], v))
    {
        return Err("Reduced qualification belongs to a different model or finite window".into());
    }
    Ok(())
}

/// Original `build_bundle`, without writing. Each row is {width_mm,
/// reference, reduced, provenance} with eight-array RF payloads in the shared
/// JSON form (complex pairs, null impedance at flagged poles). The same
/// admission as online loading is applied before the bundle is returned.
pub fn build_bundle(
    model: &OriginalFamily,
    canonical_case: &Value,
    source_samples: &[f64],
    evidence_rows: &[Value],
    native_response: Option<&Value>,
) -> Result<Value> {
    if evidence_rows.is_empty() {
        return Err("At least one measured point is required".into());
    }
    let family = evidence_rows[0]["provenance"]["reference_receipt"]["family_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("Native evidence must identify its prepared physical family")?;
    let c = model.coefficients();
    if family != c.family_id() {
        return Err("Native family ID mismatch".into());
    }
    let contract = contract(canonical_case, model, source_samples)?;
    let knots = c.knots();
    let mut rows: Vec<Value> = Vec::with_capacity(evidence_rows.len());
    for row in evidence_rows {
        let width = real(&row["width_mm"])
            .filter(|w| w.is_finite())
            .ok_or("Finite qualification width is required")?;
        if width < knots[0]
            || width > knots[knots.len() - 1]
            || rows.iter().any(|r| r["width_mm"].as_f64() == Some(width))
        {
            return Err("Duplicate or out-of-family qualification width".into());
        }
        if !py_eq(
            &row["reference"]["frequencies_hz"],
            &contract["frequencies_hz"],
        ) {
            return Err("Qualification arrays differ from canonical frequencies".into());
        }
        let provenance = row.get("provenance").cloned().unwrap_or(json!({}));
        check_row_binding(&provenance, canonical_case, model, &contract, width)?;
        let comparison = window_arrays::compare(&row["reference"], &row["reduced"])?;
        let mut point = json!({"width_mm":width});
        let p = point.as_object_mut().unwrap();
        for (k, v) in comparison.as_object().unwrap() {
            p.insert(k.clone(), v.clone());
        }
        p.insert("provenance".into(), provenance);
        rows.push(point);
    }
    let bundle = json!({"schema":SCHEMA,"family_id":c.family_id(),"model_id":model.model_id(),
        "contract":contract,"canonical_case":canonical_case,"source_samples":source_samples,
        "point_evidence":rows,"native_response":native_response.cloned().unwrap_or(Value::Null),
        "qualification_scope":"empirical exact tested widths and finite native window only; no interpolation",
        "offline_preparation":{"state":"preexisting_model","total_build_wall_s":null,
            "explanation":"Inherited model training/projection cost is not reconstructed as zero"},
        "physical_convergence":"not_established","mathematical_certificate":false});
    WindowEvidence::validate(bundle.clone(), model)?;
    if serde_json::to_vec(&bundle)
        .map_err(|e| e.to_string())?
        .len()
        > MAX_BUNDLE_BYTES
    {
        return Err("Evidence bundle exceeds its storage limit".into());
    }
    Ok(bundle)
}

/// Original `write_json`: compact JSON plus newline, flushed, then atomically
/// replacing the owned receipt.
pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    let parent = path.parent().ok_or("Receipt path has no parent")?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or("Receipt file name required")?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temporary = parent.join(format!("{name}.writing-{}-{nonce:x}", std::process::id()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| e.to_string())?;
        let mut raw = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        raw.push(b'\n');
        file.write_all(&raw).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        std::fs::rename(&temporary, path).map_err(|e| e.to_string())
    })();
    let _ = std::fs::remove_file(&temporary);
    result
}

/// Original `admit_width`: exact retained point only, never interpolated.
pub fn admit_width(bundle: &Value, width: f64) -> Result<Value> {
    for row in bundle["point_evidence"].as_array().into_iter().flatten() {
        if row["width_mm"].as_f64() == Some(width) {
            if row["passed"] == true {
                return Ok(row.clone());
            }
            return Err("Requested width failed the retained finite-window accuracy gate".into());
        }
    }
    Err("Requested width has no exact-point finite-window accuracy evidence".into())
}

/// Original `case_at`: the canonical case at one exact width.
pub fn case_at(bundle: &Value, width: f64) -> Result<Value> {
    let mut case = bundle["canonical_case"].clone();
    let center = insert_center(&case)?;
    let half = width * 0.0005;
    let insert = case["scene"]["dielectrics"]
        .as_array_mut()
        .and_then(|d| d.iter_mut().find(|v| v["id"] == "insert"))
        .ok_or("Canonical scene must identify its variable insert")?;
    insert["bounds_m"][0] = json!(center - half);
    insert["bounds_m"][1] = json!(center + half);
    case["candidate"]["id"] = json!(prepared_width_id(width));
    case["precision"] = json!("float64");
    case["qualification_port_history"] = json!(false);
    Ok(case)
}

/// Original candidate label f'prepared-width-{float(width):g}'.
pub fn prepared_width_id(width: f64) -> String {
    format!("prepared-width-{}", format_g(width, 6))
}

/// The strict pass rule of a retained point (for callers re-deriving it).
pub fn point_passed(error: f64, flags: &[bool]) -> bool {
    error <= MAXIMUM_ERROR && flags.iter().all(|&f| f)
}
