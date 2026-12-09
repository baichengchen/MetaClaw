//! Complex arithmetic matching the original `rf-engine.mjs` operation order.
use super::json::num;
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}
pub const fn z(re: f64, im: f64) -> C {
    C { re, im }
}
pub const ZERO: C = z(0.0, 0.0);
pub const ONE: C = z(1.0, 0.0);
pub fn add(a: C, b: C) -> C {
    z(a.re + b.re, a.im + b.im)
}
pub fn sub(a: C, b: C) -> C {
    z(a.re - b.re, a.im - b.im)
}
pub fn mul(a: C, b: C) -> C {
    z(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}
pub fn scale(a: C, t: f64) -> C {
    z(a.re * t, a.im * t)
}
pub fn conj(a: C) -> C {
    z(a.re, -a.im)
}
pub fn abs(a: C) -> f64 {
    a.re.hypot(a.im)
}
/// Smith-style scaled division; refuses zero, NaN and infinite divisors.
pub fn div(a: C, b: C) -> Result<C, String> {
    let h = js_max(b.re.abs(), b.im.abs());
    if !h.is_finite() || h <= 0.0 {
        return Err("Singular complex division".into());
    }
    let (br, bi) = (b.re / h, b.im / h);
    let den = br * br + bi * bi;
    Ok(z(
        (a.re / h * br + a.im / h * bi) / den,
        (a.im / h * br - a.re / h * bi) / den,
    ))
}
pub fn inv(a: C) -> Result<C, String> {
    div(ONE, a)
}
pub fn value(a: C) -> Value {
    json!({"re": num(a.re), "im": num(a.im)})
}
/// ECMAScript `Math.max`: NaN propagates and +0 is above -0.
pub fn js_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else if a.is_sign_positive() {
        a
    } else {
        b
    }
}
/// ECMAScript `Math.min`: NaN propagates and -0 is below +0.
pub fn js_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a
    } else if b < a {
        b
    } else if a.is_sign_negative() {
        a
    } else {
        b
    }
}
