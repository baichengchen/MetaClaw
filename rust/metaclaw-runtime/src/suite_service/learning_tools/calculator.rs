//! Original RF calculator contracts, canonical units and bounded validation.
//! These analytical equations do not imply a solver run or material validation.
use super::{Result, Value, json};
use std::f64::consts::PI;
mod coplanar;
mod lines;
mod networks;
mod propagation;
mod query;
pub(super) use query::parse as explicit_query;
pub(super) fn alternatives(id: &str) -> &'static [&'static str] {
    match id {
        "wavelength_freq" => &["freq_ghz", "wavelength_mm"],
        "vswr_return_loss" => &["vswr", "return_loss_db", "gamma"],
        "dbm_watts" => &["dbm", "watts"],
        _ => &[],
    }
}
/// Adds the calculators whose definitions the runtime owns (no Python
/// original exists for them) to an opened catalog. A packaged entry with the
/// same id is replaced, so the definition and the kernel cannot disagree.
pub(super) fn merge_runtime_definitions(catalog: &mut Value) -> Result<()> {
    for (definition, order) in coplanar::definitions() {
        let id = definition["id"].clone();
        let definitions = catalog["calculator_definitions"]
            .as_array_mut()
            .ok_or("Calculator definitions missing")?;
        definitions.retain(|d| d["id"] != id);
        definitions.push(definition);
        if definitions.len() > 128 {
            return Err("Learning resource schema differs".into());
        }
        catalog["calculator_argument_order"]
            .as_object_mut()
            .ok_or("Calculator argument order missing")?
            .insert(id.as_str().unwrap_or_default().to_owned(), order);
    }
    Ok(())
}
const C0: f64 = 299792458.;
const MU0: f64 = 4e-7 * PI;
const KB: f64 = 1.380649e-23;
fn r(v: f64, p: usize) -> f64 {
    format!("{v:.p$}").parse().unwrap_or(v)
}
fn n(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(0.)
}
fn s<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
fn ten(x: f64) -> f64 {
    10f64.powf(x)
}

pub(super) fn validate(
    v: &Value,
    schema: &Value,
    path: &str,
    defaults: &mut Vec<String>,
    order: Option<&Value>,
) -> Result<Value> {
    match schema["type"].as_str() {
        Some("object") => {
            let o = v
                .as_object()
                .ok_or_else(|| format!("{path} must be an object"))?;
            let props = schema["properties"]
                .as_object()
                .ok_or("Invalid installed parameter schema")?;
            if o.keys().any(|k| !props.contains_key(k)) {
                return Err(format!("Unknown {path} field"));
            }
            for k in schema["required"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                if !o.contains_key(k) {
                    return Err(format!("Please provide {path}.{k}"));
                }
            }
            let keys: Vec<_> = if let Some(order) = order.and_then(Value::as_array) {
                order.iter().filter_map(Value::as_str).collect()
            } else {
                props.keys().map(String::as_str).collect()
            };
            let mut out = json!({});
            for k in keys {
                let def = &props[k];
                let child = if path == "params" {
                    k.to_owned()
                } else {
                    format!("{path}.{k}")
                };
                if let Some(v) = o.get(k) {
                    out[k] = validate(v, def, &child, defaults, None)?;
                } else if let Some(v) = def.get("default") {
                    out[k] = v.clone();
                    defaults.push(child);
                }
            }
            Ok(out)
        }
        Some("number" | "integer") => {
            let x = v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("{path} must be a finite number in the declared unit"))?;
            if schema["type"] == "integer" && x.fract() != 0. {
                return Err(format!("{path} must be an integer"));
            }
            if schema["minimum"].as_f64().is_some_and(|b| x < b)
                || schema["maximum"].as_f64().is_some_and(|b| x > b)
                || schema["exclusiveMinimum"].as_f64().is_some_and(|b| x <= b)
            {
                return Err(format!("{path} is outside the declared bounds"));
            }
            Ok(v.clone())
        }
        Some("string") => {
            let text = v
                .as_str()
                .ok_or_else(|| format!("{path} must be a string"))?;
            if text.chars().count() > schema["maxLength"].as_u64().unwrap_or(1024) as usize
                || schema["enum"].as_array().is_some_and(|a| !a.contains(v))
            {
                return Err(format!("{path} is outside the allowed values"));
            }
            Ok(v.clone())
        }
        Some("array") => {
            let a = v
                .as_array()
                .ok_or_else(|| format!("{path} must be an array"))?;
            if a.len() < schema["minItems"].as_u64().unwrap_or(0) as usize
                || a.len() > schema["maxItems"].as_u64().unwrap_or(1024) as usize
            {
                return Err(format!("{path} item count is outside bounds"));
            }
            Ok(Value::Array(
                a.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        validate(v, &schema["items"], &format!("{path}[{i}]"), defaults, None)
                    })
                    .collect::<Result<_>>()?,
            ))
        }
        _ => Err("Unsupported installed parameter schema".into()),
    }
}
pub(super) fn calculate(catalog: &Value, body: &Value) -> Result<Value> {
    if !body.is_object() {
        return Err("A calculator object is required".into());
    }
    if body.get("query").is_some() {
        return Err("Use the structured calculator parameters; natural-language interpretation requires a separately configured model owner".into());
    }
    let definitions = catalog["calculator_definitions"]
        .as_array()
        .ok_or("Calculator definitions missing")?;
    let Some(id) = body
        .get("calculator")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        let calculators = definitions
            .iter()
            .map(|d| (s(d, "id").to_owned(), d["description"].clone()))
            .collect::<serde_json::Map<_, _>>();
        return Ok(
            json!({"success":true,"calculators":calculators,"definitions":definitions,"lm":{"configured":false,"reason":"Natural-language interpreter is not bound; structured calculators are available"}}),
        );
    };
    let definition = definitions
        .iter()
        .find(|d| d["id"] == id)
        .ok_or("Unknown calculator")?;
    let mut defaults = Vec::new();
    let empty = json!({});
    let p = validate(
        body.get("params").unwrap_or(&empty),
        &definition["parameters"],
        "params",
        &mut defaults,
        catalog["calculator_argument_order"].get(id),
    )?;
    let alternatives = alternatives(id);
    if !alternatives.is_empty() && alternatives.iter().filter(|k| p.get(**k).is_some()).count() != 1
    {
        return Err(format!(
            "Provide exactly one of {}",
            alternatives.join(", ")
        ));
    }
    let mut result = match id {
        "microstrip_impedance"
        | "microstrip_width"
        | "grounded_coplanar_waveguide"
        | "grounded_coplanar_synthesis" => lines::calculate(id, &p)?,
        coplanar::ANALYSIS | coplanar::SYNTHESIS => coplanar::calculate(id, &p)?,
        "filter_synthesis" | "impedance_matching" | "noise_figure_cascade" => {
            networks::calculate(id, &p)?
        }
        _ => propagation::calculate(id, &p)?,
    };
    // JSON finite guards must not silently replace overflow with null.
    fn finite(v: &Value) -> bool {
        match v {
            Value::Array(a) => a.iter().all(finite),
            Value::Object(o) => o.values().all(finite),
            Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
            Value::Null => false,
            _ => true,
        }
    }
    let mut checked = result.clone();
    if let Some(o) = checked.as_object_mut() {
        for key in ["ripple_db", "s11_before_db", "s11_after_db", "vswr_before"] {
            if o.get(key).is_some_and(Value::is_null) {
                o.remove(key);
            }
        }
    }
    if !finite(&checked) {
        return Err("Inputs exceed the finite calculation range".into());
    }
    let obj = result
        .as_object_mut()
        .ok_or("Calculator result must be an object")?;
    obj.entry("calculator").or_insert(json!(id));
    obj.entry("status").or_insert(json!("calculated"));
    result["submitted_inputs"] = p;
    result["defaulted_inputs"] = json!(defaults);
    Ok(json!({"success":true,"calculator":id,"result":result}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_units_and_bounds_refuse_coercion() {
        let schema = json!({"type":"object","required":["frequency"],"properties":{"frequency":{"type":"number","exclusiveMinimum":0},"count":{"type":"integer","minimum":1,"maximum":4096}}});
        for value in [
            json!({"frequency":true}),
            json!({"frequency":"1 GHz"}),
            json!({"frequency":-1}),
            json!({"frequency":1,"count":1.5}),
            json!({"frequency":1,"extra":2}),
        ] {
            assert!(validate(&value, &schema, "params", &mut vec![], None).is_err());
        }
    }
    #[test]
    fn bounded_array_and_unknown_id_refuse() {
        let schema = json!({"type":"array","minItems":1,"maxItems":2,"items":{"type":"number"}});
        assert!(validate(&json!([1, 2, 3]), &schema, "angles", &mut vec![], None).is_err());
        assert!(
            calculate(
                &json!({"calculator_definitions":[]}),
                &json!({"calculator":"eval"})
            )
            .is_err()
        );
    }
    #[test]
    fn inverse_cpw_cannot_clip_unreachable_targets() {
        assert!(lines::calculate("grounded_coplanar_synthesis",&json!({"target_ohm":10000.,"height_mm":1.6,"eps_r":4.4,"solve_for":"width","gap_mm":0.3,"minimum_mm":1.,"maximum_mm":2.})).is_err());
    }
}
