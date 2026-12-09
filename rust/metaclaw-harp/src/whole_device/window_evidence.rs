//! Original finite-window deployment evidence and exact-point admission.
//! These are trusted deployment files, never client-supplied certificates.
//! Measured passing widths do not authorize interpolation or convergence claims.
use super::original::OriginalFamily;
use serde_json::{Value, json};
use std::{fs::File, io::Read, path::Path};

pub const QUERY_SCHEMA: &str = "metaclaw.harp-finite-window-query/1";
pub const RESPONSE_KIND: &str = "native_staggered_rectangular_midpoint_finite_window";
pub const OUTPUT_POLICY: &str = "eight_port_arrays_uncompressed_npz_flush_fsync/1";
pub const MAXIMUM_ERROR: f64 = 0.0025;
pub type Result<T> = core::result::Result<T, String>;
pub struct WindowEvidence {
    bundle: Value,
    source: Box<[f64]>,
    frequencies: Box<[f64]>,
    dt: f64,
    electric_rank: usize,
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or("finite number required".into())
}
fn count(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or("integer count required".into())
}
fn numbers(v: &Value) -> Result<Vec<f64>> {
    v.as_array()
        .ok_or("numeric array required")?
        .iter()
        .map(number)
        .collect()
}
pub fn validate_query(query: &Value) -> Result<()> {
    let keys = [
        "schema",
        "family_id",
        "width_mm",
        "frequencies_hz",
        "accuracy_policy",
        "expected_evaluations",
    ];
    let family = query["family_id"].as_str().unwrap_or_default();
    if query
        .as_object()
        .is_none_or(|o| o.len() != keys.len() || keys.iter().any(|k| !o.contains_key(*k)))
        || query["schema"] != QUERY_SCHEMA
        || family.is_empty()
        || family.len() > 128
        || !family.as_bytes()[0].is_ascii_alphanumeric()
        || !family
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        || number(&query["width_mm"])? <= 0.
        || query["accuracy_policy"] != "validated_points"
    {
        return Err("finite-window query syntax".into());
    }
    let f = numbers(&query["frequencies_hz"])?;
    let n = count(&query["expected_evaluations"])?;
    if f.is_empty()
        || f.len() > 10001
        || f[0] <= 0.
        || f.windows(2).any(|w| w[0] >= w[1])
        || n == 0
        || n > 1_000_000
    {
        return Err("finite-window query roster/evaluation budget".into());
    }
    Ok(())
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
fn insert(case: &Value) -> Result<&Value> {
    let values = case["scene"]["dielectrics"]
        .as_array()
        .ok_or("dielectrics")?;
    let mut found = values.iter().filter(|v| v["id"] == "insert");
    let value = found.next().ok_or("missing variable insert")?;
    if found.next().is_some() {
        return Err("duplicate variable insert".into());
    }
    Ok(value)
}
fn physical(case: &Value) -> Result<Value> {
    let mut scene = case["scene"].clone();
    let map = scene.as_object_mut().ok_or("physical scene")?;
    for key in ["id", "name", "revision", "provenance", "targets"] {
        map.remove(key);
    }
    let bounds = insert(case)?["bounds_m"]
        .as_array()
        .filter(|v| v.len() == 6)
        .ok_or("insert bounds")?;
    let center = 0.5 * (number(&bounds[0])? + number(&bounds[1])?);
    let b = scene["dielectrics"]
        .as_array_mut()
        .ok_or("dielectrics")?
        .iter_mut()
        .find(|v| v["id"] == "insert")
        .ok_or("insert")?;
    b["bounds_m"][0] = json!("center-minus-width/2");
    b["bounds_m"][1] = json!("center-plus-width/2");
    let mut candidate = case["candidate"].clone();
    candidate.as_object_mut().ok_or("candidate")?.remove("id");
    let mut source = json!({});
    for key in [
        "source_width_hz",
        "source_frequency_hz",
        "source_amplitude",
        "source_phase_rad",
    ] {
        number(&case["settings"][key])?;
        source[key] = case["settings"][key].clone();
    }
    Ok(
        json!({"scene":scene,"insert_center_x_m":center,"candidate":candidate,"source":source,"dt_s":case["resource"]["dt_seconds"],"sample_count":case["resource"]["required_time_steps_per_forward"],"native_mask":case["native_mask"],"precision":case["precision"]}),
    )
}
impl WindowEvidence {
    pub fn load(path: &Path, model: &OriginalFamily) -> Result<Self> {
        let meta = std::fs::symlink_metadata(path).map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.file_type().is_symlink() || meta.len() > 64 * 1024 * 1024 {
            return Err("bundle path/size".into());
        }
        let mut raw = Vec::new();
        File::open(path)
            .map_err(|e| e.to_string())?
            .take(64 * 1024 * 1024 + 1)
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
        if raw.len() > 64 * 1024 * 1024 {
            return Err("bundle budget".into());
        }
        Self::validate(
            serde_json::from_slice(&raw).map_err(|e| e.to_string())?,
            model,
        )
    }
    pub fn validate(bundle: Value, model: &OriginalFamily) -> Result<Self> {
        let coefficients = model.coefficients();
        if bundle["schema"] != "metaclaw.harp-finite-window-evidence/1"
            || bundle["family_id"] != coefficients.family_id()
            || bundle["model_id"] != model.model_id()
        {
            return Err("finite-window model/family binding".into());
        }
        let case = &bundle["canonical_case"];
        if case["precision"] != "float64" || model.parameter_name() != "width_mm" {
            return Err("original finite-window FP64 width family required".into());
        }
        for key in [
            "field_observer",
            "qualification_surface_flux",
            "surface_flux",
            "field_output",
        ] {
            if truth(&case[key]) {
                return Err(format!(
                    "finite-window route supports port outputs only: {key}"
                ));
            }
        }
        let dt = number(&case["resource"]["dt_seconds"])?;
        let samples = count(&case["resource"]["required_time_steps_per_forward"])?;
        if dt <= 0. || samples == 0 || samples > 1_000_000 {
            return Err("native finite-window clock budget".into());
        }
        let frequencies = numbers(&case["scene"]["frequencies_hz"])?;
        let band = coefficients.frequency_band_hz();
        if frequencies.is_empty()
            || frequencies.len() > 10001
            || frequencies.windows(2).any(|w| w[0] >= w[1])
            || frequencies[0] < band[0]
            || *frequencies.last().unwrap() > band[1]
        {
            return Err("finite-window frequency contract".into());
        }
        let source = numbers(&bundle["source_samples"])?;
        if source.len() != samples {
            return Err("source sample count".into());
        }
        let settings = &case["settings"];
        let amplitude = number(&settings["source_amplitude"])?;
        let width = number(&settings["source_width_hz"])?;
        let frequency = number(&settings["source_frequency_hz"])?;
        let phase = number(&settings["source_phase_rad"])?;
        if amplitude <= 0. || width <= 0. {
            return Err("positive source amplitude/width".into());
        }
        let sigma = 1. / (core::f64::consts::TAU * width);
        for (i, &saved) in source.iter().enumerate() {
            let tau = (i as f64 + 0.5) * dt - 6. * sigma;
            let q = tau / sigma;
            let calculated = amplitude
                * (-0.5 * (q * q)).exp()
                * (core::f64::consts::TAU * frequency * tau + phase).cos();
            if !calculated.is_finite()
                || (saved - calculated).abs() > 4. * f64::EPSILON * amplitude.abs()
            {
                return Err("saved FP64 midpoint waveform differs".into());
            }
        }
        let ports = case["scene"]["ports"].as_array().ok_or("ports")?;
        if ports.len() != 1 || number(&ports[0]["reference_ohm"])? != coefficients.z0() {
            return Err("single-port reference impedance".into());
        }
        insert(case)?;
        let electric_rank = count(&model.metadata()["metadata"]["electric_rank"])?;
        if electric_rank == 0 || electric_rank >= coefficients.rank() {
            return Err("electric/magnetic reduced partition".into());
        }
        let contract = json!({"response_kind":RESPONSE_KIND,"dt_s":dt,"sample_count":samples,"frequencies_hz":frequencies,"reference_impedance_ohm":coefficients.z0(),"source_clock":"(n+1/2)*dt","dft_sign":"negative","window":"rectangular","reconstructed_source_check":"absolute 4 epsilon times source amplitude libm allowance; saved samples preserved exactly","initial_state":"zero","output_policy":OUTPUT_POLICY,"precision":"float64/complex128","electric_rank":electric_rank,"magnetic_rank":coefficients.rank()-electric_rank,"coefficient_precision":"float64","reduced_device":"cpu"});
        if bundle["contract"] != contract {
            return Err("finite-window source/window/output contract changed".into());
        }
        let points = bundle["point_evidence"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or("empty point evidence")?;
        let mut seen = Vec::new();
        let expected_physical = physical(case)?;
        for row in points {
            let width = number(&row["width_mm"])?;
            let error = number(&row["maximum_complex_s11_error"])?;
            let knots = coefficients.knots();
            if seen.contains(&width)
                || width < knots[0]
                || width > *knots.last().unwrap()
                || error < 0.
                || number(&row["maximum_complex_s11_limit"])? != MAXIMUM_ERROR
            {
                return Err("point evidence bounds/duplicate/limit".into());
            }
            seen.push(width);
            let mut flags = true;
            for name in [
                "pole_mask_match",
                "all_s11_finite",
                "all_zin_finite_or_flagged_pole",
                "spectral_admission_passed",
            ] {
                flags &= row[name].as_bool().ok_or("point evidence flag")?;
            }
            if row["passed"].as_bool() != Some(error <= MAXIMUM_ERROR && flags)
                || row["reference_kind"] != RESPONSE_KIND
            {
                return Err("point decision or reference kind".into());
            }
            let provenance = &row["provenance"];
            let reference = &provenance["reference_case"];
            if physical(reference)? != expected_physical {
                return Err("reference physical/source case differs".into());
            }
            let bounds = &insert(reference)?["bounds_m"];
            let center = 0.5 * (number(&bounds[0])? + number(&bounds[1])?);
            if number(&bounds[0])? != center - width * 0.0005
                || number(&bounds[1])? != center + width * 0.0005
            {
                return Err("reference exact width differs".into());
            }
            let native = &provenance["reference_receipt"];
            if native["family_id"] != coefficients.family_id()
                || number(&native["width_mm"])? != width
                || native["precision"] != "float64"
                || native["source_array_equal"] != true
                || native["midpoint_clock_array_equal"] != true
                || native["native_coordinate_and_material_binding"]
                    != "checked against compiled grid/PEC/port and exact family coefficients"
                || native["actual"]["dt_s"] != contract["dt_s"]
                || native["actual"]["steps"] != contract["sample_count"]
                || native["actual"]["completed_steps"] != contract["sample_count"]
            {
                return Err("native point source/clock/execution binding".into());
            }
            let reduced = &provenance["reduced_provenance"];
            let expected = json!({"model_id":model.model_id(),"family_id":coefficients.family_id(),"response_kind":RESPONSE_KIND,"dt_s":dt,"sample_count":samples,"port_clock":"(n+1/2)*dt","electric_rank":electric_rank,"magnetic_rank":coefficients.rank()-electric_rank});
            if expected
                .as_object()
                .unwrap()
                .iter()
                .any(|(k, v)| reduced[k] != *v)
            {
                return Err("reduced point model/window binding".into());
            }
        }
        Ok(Self {
            bundle,
            source: source.into_boxed_slice(),
            frequencies: frequencies.into_boxed_slice(),
            dt,
            electric_rank,
        })
    }
    pub fn admit(&self, query: &Value) -> Result<&Value> {
        validate_query(query)?;
        if query.as_object().is_none_or(|o| o.len() != 6)
            || query["schema"] != QUERY_SCHEMA
            || query["family_id"] != self.bundle["family_id"]
            || query["accuracy_policy"] != "validated_points"
            || query["frequencies_hz"] != self.bundle["contract"]["frequencies_hz"]
        {
            return Err("finite-window query contract".into());
        }
        let count = count(&query["expected_evaluations"])?;
        if count == 0 || count > 1_000_000 {
            return Err("expected evaluation budget".into());
        }
        let width = number(&query["width_mm"])?;
        let row = self.bundle["point_evidence"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["width_mm"].as_f64() == Some(width))
            .ok_or("no exact-point finite-window accuracy evidence")?;
        if row["passed"] != true {
            return Err("width failed retained finite-window accuracy gate".into());
        }
        Ok(row)
    }
    pub fn source(&self) -> &[f64] {
        &self.source
    }
    pub fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn electric_rank(&self) -> usize {
        self.electric_rank
    }
    pub fn bundle(&self) -> &Value {
        &self.bundle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_query_syntax_refuses_boolean_counts_and_hidden_fields() {
        let q = json!({"schema":QUERY_SCHEMA,"family_id":"prepared:family","width_mm":10.,"frequencies_hz":[4e9,8e9],"accuracy_policy":"validated_points","expected_evaluations":10});
        validate_query(&q).unwrap();
        for (key, value) in [
            ("expected_evaluations", json!(true)),
            ("width_mm", json!(false)),
            ("frequencies_hz", json!([8e9, 4e9])),
            ("accuracy_policy", json!("diagnostic")),
            ("family_id", json!("../family")),
        ] {
            let mut bad = q.clone();
            bad[key] = value;
            assert!(validate_query(&bad).is_err());
        }
        let mut bad = q;
        bad["model_path"] = json!("private");
        assert!(validate_query(&bad).is_err());
    }
}
