//! Original immutable project/result binding, shared by worker, host and Studio.
use crate::{Result, same_data, source};
use serde_json::Value;
pub const RESULT_SCHEMA: &str = "metahz.rfic-amplifier-result/v1";
pub fn run_id(s: &str) -> bool {
    s.len() == 12
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|n| n.is_finite())
        .ok_or_else(|| "Missing finite native result value".into())
}
fn array(v: &Value, lo: usize, hi: usize) -> Result<&[Value]> {
    v.as_array()
        .filter(|a| (lo..=hi).contains(&a.len()))
        .map(Vec::as_slice)
        .ok_or_else(|| "Native result array has unsupported bounds".into())
}
fn bounded(v: &Value, depth: usize, count: &mut usize) -> Result<()> {
    *count += 1;
    if depth > 48 || *count > 2_000_000 {
        return Err("Native result exceeds structural bounds".into());
    }
    match v {
        Value::Number(_) => {
            number(v)?;
        }
        Value::Array(a) => {
            for x in a {
                bounded(x, depth + 1, count)?;
            }
        }
        Value::Object(o) => {
            for x in o.values() {
                bounded(x, depth + 1, count)?;
            }
        }
        Value::String(s) if s.len() > 1024 * 1024 => {
            return Err("Native text exceeds bounded limit".into());
        }
        _ => {}
    }
    Ok(())
}
pub fn validate_result(value: &Value, project: &Value, run: &str, input: &str) -> Result<()> {
    source::validate_project(project)?;
    bounded(value, 0, &mut 0)?;
    if !run_id(run)
        || !run_id(input)
        || value["schema"] != RESULT_SCHEMA
        || value["run_id"] != run
        || value["input_id"] != input
        || !same_data(&value["project"], project)
    {
        return Err("Amplifier result does not match its immutable request".into());
    }
    for key in ["engine", "version"] {
        if value["solver"][key].as_str().is_none_or(str::is_empty) {
            return Err("Missing native circuit engine identity".into());
        }
    }
    if value["validation"]["native_executed"] != true
        || value["dc"].as_object().is_none_or(|o| o.is_empty())
        || !value["coverage"].is_object()
        || !value["artifacts"].is_object()
    {
        return Err("Native transistor execution, operating point or coverage is absent".into());
    }
    let signal = &value["small_signal"];
    let frequencies = array(&signal["frequencies_Hz"], 1, 1001)?;
    let mut prior = 0.;
    for f in frequencies {
        let f = number(f)?;
        if f <= prior {
            return Err("Native frequencies must be positive and increasing".into());
        }
        prior = f;
    }
    let matrices = array(&signal["s_matrix"], frequencies.len(), frequencies.len())?;
    if !same_data(
        &signal["reference_resistances_ohm"],
        &serde_json::json!([50., 50.]),
    ) {
        return Err("Native reference resistances differ from the two-port contract".into());
    }
    for matrix in matrices {
        for row in array(matrix, 2, 2)? {
            for z in array(row, 2, 2)? {
                if z.as_object()
                    .is_none_or(|o| o.len() != 2 || !o.contains_key("re") || !o.contains_key("im"))
                {
                    return Err("Incomplete native complex two-port matrix".into());
                }
                number(&z["re"])?;
                number(&z["im"])?;
            }
        }
    }
    for name in [
        "s21_gain_dB",
        "k_factor",
        "delta_magnitude",
        "unconditionally_stable",
    ] {
        for v in array(&signal[name], frequencies.len(), frequencies.len())? {
            if name == "unconditionally_stable" {
                if !v.is_null() && !v.is_boolean() {
                    return Err("Invalid native stability flag".into());
                }
            } else if !v.is_null() {
                number(v)?;
            }
        }
    }
    if !same_data(
        &signal["carrier"]["frequency_Hz"],
        &project["analysis"]["frequency_Hz"],
    ) {
        return Err("Native selected frequency differs from requested carrier".into());
    }
    for d in array(&value["dc"]["devices"], 1, 128)? {
        if d["terminal_nodes"].as_object().is_none_or(|o| {
            o.len() != 4 || ["c", "b", "e", "bn"].iter().any(|k| !o.contains_key(*k))
        }) {
            return Err("Missing four-terminal native transistor operating point".into());
        }
    }
    if project["analysis"]["kind"] == "nonlinear" {
        let nonlinear = &value["nonlinear"];
        if !same_data(
            &nonlinear["carrier_frequency_Hz"],
            &project["analysis"]["frequency_Hz"],
        ) || nonlinear["harmonic_orders"] != serde_json::json!([1, 2, 3, 4, 5])
        {
            return Err("Missing native nonlinear carrier/harmonic coverage".into());
        }
        let enabled = project["source"]["enabled"] == true;
        let mut powers = vec![];
        for p in array(&nonlinear["points"], 1, 8)? {
            if enabled {
                powers.push(number(&p["available_source_power_dBm"])?);
            } else if !p["available_source_power_dBm"].is_null()
                || number(&p["available_source_power_W"])? != 0.
            {
                return Err("Disabled RF source has nonzero drive".into());
            }
            for (i, h) in array(&p["output_harmonics"], 5, 5)?.iter().enumerate() {
                if h["order"].as_u64() != Some(i as u64 + 1) {
                    return Err("Incomplete native harmonic roster".into());
                }
            }
            for key in [
                "model_limits_passed",
                "settling_passed",
                "performance_valid",
            ] {
                if !p[key].is_boolean() {
                    return Err("Missing nonlinear validity evidence".into());
                }
            }
            let violations = array(&p["model_limit_violations"], 0, 128)?;
            if p["performance_valid"] == true
                && (p["model_limits_passed"] != true
                    || p["settling_passed"] != true
                    || !violations.is_empty())
            {
                return Err("Nonlinear performance contradicts its native validity checks".into());
            }
        }
        if enabled
            && (powers.windows(2).any(|p| p[1] <= p[0])
                || powers.last().copied()
                    != Some(number(&project["source"]["available_power_dBm"])?))
        {
            return Err("Nonlinear sweep differs from requested drive maximum".into());
        }
    } else if !value["nonlinear"].is_null() {
        return Err("Small-signal request cannot adopt a nonlinear result".into());
    }
    Ok(())
}
