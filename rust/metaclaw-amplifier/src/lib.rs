//! Source, circuit translation and native readback contracts for the IHP reference.
#![forbid(unsafe_code)]
pub mod analysis;
pub mod contract;
pub mod coupling;
pub mod deck;
pub mod raw;
pub mod readback;
pub mod source;
pub mod study60;
pub mod t1;
pub mod terminal;
pub mod transient;
pub mod validation;
use serde_json::Value;
pub type Result<T> = std::result::Result<T, String>;
pub fn same_data(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            if a == b {
                return true;
            }
            let int_float = |integer: &serde_json::Number, float: &serde_json::Number| {
                let Some(f) = float.as_f64() else {
                    return false;
                };
                if f.fract() != 0. {
                    return false;
                }
                if let Some(i) = integer.as_u64() {
                    (0. ..18_446_744_073_709_551_616.).contains(&f) && f as u64 == i
                } else if let Some(i) = integer.as_i64() {
                    (-9_223_372_036_854_775_808. ..9_223_372_036_854_775_808.).contains(&f)
                        && f as i64 == i
                } else {
                    false
                }
            };
            if a.is_f64() && !b.is_f64() {
                int_float(b, a)
            } else if b.is_f64() && !a.is_f64() {
                int_float(a, b)
            } else {
                false
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_data(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|other| same_data(v, other)))
        }
        _ => a == b,
    }
}
