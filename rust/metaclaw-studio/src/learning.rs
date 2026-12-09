//! Executable RF learning methods: pure Rust port of `shared/rf-learning`
//! (`rf-engine.mjs` 6.0.0 and the `rf-methods.mjs` registry). SI inputs and
//! outputs keep the original JSON shape, refusals and validity limits. The
//! root browser owns state; this module only calculates and renders.
mod complex;
mod engine;
mod json;
mod registry;
mod samples;
mod view;
pub mod workspace;
#[cfg(test)]
mod tests;

use registry::FieldKind;
use serde_json::{Map, Value, json};

pub use registry::{invocation_of, invoke, physical_seed};

/// The authoritative method registry (`METHOD_REGISTRY`) as JSON.
pub fn methods() -> Value {
    Value::Array(registry::registry().iter().map(registry::Method::value).collect())
}
/// Initial SI inputs of a method, as the original editors start.
pub fn defaults(method: &str) -> Option<Value> {
    let m = registry::find(method)?;
    let mut inputs = Map::new();
    for f in &m.inputs {
        inputs.insert(f.key.into(), f.initial());
    }
    Some(Value::Object(inputs))
}
/// `invokeMethod` for the registered version of `method` without component edits.
/// Returns the complete `metahz.learning-calculation/1` object.
pub fn calculate(method: &str, input: &Value) -> Result<Value, String> {
    let m = registry::find(method).ok_or("Unknown registered method")?;
    invoke(&json!({"method_id": m.id, "method_version": m.version, "inputs": input}))
}
/// Converts one edited parameter text (display units) to its SI JSON value.
/// Blank nullable fields become null. Text that is not a finite number is
/// retained as a string, so `calculate` refuses it with the original message.
pub fn parameter(method: &str, key: &str, text: &str) -> Result<Value, String> {
    let m = registry::find(method).ok_or("Unknown registered method")?;
    let field = m.field(key).ok_or_else(|| format!("inputs: unsupported field {key}"))?;
    Ok(match &field.kind {
        FieldKind::Choice { .. } => Value::String(text.into()),
        FieldKind::Number { display_scale, nullable, .. } => {
            let t = text.trim();
            match t.parse::<f64>() {
                _ if t.is_empty() && *nullable => Value::Null,
                Ok(x) if (x * display_scale).is_finite() => json::num(x * display_scale),
                _ => Value::String(text.into()),
            }
        }
    })
}
/// `RF.sweep` of a calculation's actual circuit (including component edits).
pub fn sweep(calculation: &Value, lo_hz: f64, hi_hz: f64, count: f64) -> Result<Value, String> {
    let circuit = registry::circuit_of(calculation)?.ok_or("This method has no circuit response")?;
    let samples = engine::sweep(&circuit, lo_hz, hi_hz, count)?;
    let rows = samples
        .into_iter()
        .map(|(f, r)| json::merge(&json::obj([("fHz", json::num(f))]), r.value()))
        .collect::<Vec<_>>();
    let rows = Value::Array(rows);
    json::check(&rows, "network response")?;
    Ok(rows)
}
/// Structured method selector, parameter editors, formulas, values and limits.
/// `result` is a calculation from [`calculate`]/[`invoke`]; `error` its refusal.
pub fn render(method: &str, input: &Value, result: Option<&Value>, error: Option<&str>) -> String {
    view::render(method, input, result, error)
}
