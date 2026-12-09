//! Original quantity kinds and unit conversion. Logarithmic kinds stay logarithmic.
use crate::records::*;
use serde_json::{Value, json};
use std::sync::OnceLock;
pub fn registry() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        serde_json::from_str(include_str!("assets/units.json")).expect("retained unit registry")
    })
}
pub fn validate_quantity(v: &Value, path: &str, kind: Option<&str>) -> Result<Value> {
    closed(v, path, &["value", "unit"], &["quantity_kind"])?;
    let declared = v.get("quantity_kind").and_then(Value::as_str);
    if let (Some(kind), Some(declared)) = (kind, declared)
        && kind != declared
    {
        return Err(Error::new(
            "UNIT_MISMATCH",
            format!("expected {kind}, got {declared}"),
            path,
        ));
    }
    let unit = s(&v["unit"]);
    let r = registry();
    let u = r["units"].get(unit).ok_or_else(|| {
        Error::new(
            "UNKNOWN_UNIT",
            format!("unit {unit:?} is not registered"),
            path,
        )
    })?;
    let kinds = rows(&u[0]);
    let kind = kind
        .or(declared)
        .or_else(|| {
            if kinds.len() == 1 {
                kinds[0].as_str()
            } else {
                None
            }
        })
        .ok_or_else(|| {
            Error::new(
                "MISSING_QUANTITY_KIND",
                format!("unit {unit:?} needs quantity_kind"),
                path,
            )
        })?;
    let k = r["kinds"].get(kind).ok_or_else(|| {
        Error::new(
            "UNKNOWN_QUANTITY_KIND",
            format!("quantity kind {kind:?} is not registered"),
            path,
        )
    })?;
    if !kinds.iter().any(|v| v == kind) {
        return Err(Error::new(
            "UNIT_MISMATCH",
            format!("unit {unit:?} cannot express {kind}"),
            path,
        ));
    }
    let value = number(&v["value"], &format!("{path}.value"))? * u[1].as_f64().unwrap()
        + if kind == "temperature_difference" {
            0.
        } else {
            u[2].as_f64().unwrap()
        };
    if !value.is_finite() {
        return Err(Error::new(
            "NON_FINITE_NUMBER",
            "number must be finite",
            format!("{path}.canonical_value"),
        ));
    }
    if kind == "absolute_temperature" && value < 0. {
        return Err(Error::new(
            "OUT_OF_DOMAIN",
            "absolute temperature below 0 K",
            path,
        ));
    }
    Ok(json!({"value":value,"unit":k[1],"quantity_kind":kind}))
}
