//! Numeric readback syntax, separate from physical/scientific tolerances.
//!
//! Callers opt into unit conversion per property and retain their own existing
//! comparison thresholds. Only formerly text-exact literal readbacks use the
//! declared 64-ULP serialization allowance below; this is not a guarantee about
//! the number of digits emitted by every vendor getter/version.
//! That allowance never matches a nonzero value to zero or changes a sign.
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseError {
    Syntax,
    NonFinite,
    OutOfRange,
}

fn unquote(raw: &str) -> Result<&str, ParseError> {
    let raw = raw.trim();
    if raw.starts_with(['\'', '"']) || raw.ends_with(['\'', '"']) {
        let quote = raw.chars().next().ok_or(ParseError::Syntax)?;
        if !matches!(quote, '\'' | '"') {
            return Err(ParseError::Syntax);
        }
        raw.strip_prefix(quote)
            .and_then(|s| s.strip_suffix(quote))
            .map(str::trim)
            .ok_or(ParseError::Syntax)
    } else {
        Ok(raw)
    }
}

fn nonfinite_spelling(raw: &str) -> bool {
    let raw = raw.trim().trim_matches(['\'', '"']).trim();
    let lower = raw.to_ascii_lowercase();
    let lower = lower
        .strip_prefix('+')
        .or_else(|| lower.strip_prefix('-'))
        .unwrap_or(&lower)
        .trim_start();
    ["inf", "nan"]
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

fn parts(raw: &str) -> Result<(f64, &str), ParseError> {
    let text = unquote(raw)?;
    if nonfinite_spelling(text) {
        return Err(ParseError::NonFinite);
    }
    let bytes = text.as_bytes();
    let mut i = usize::from(bytes.first().is_some_and(|b| matches!(*b, b'+' | b'-')));
    let mut digits = 0;
    while bytes.get(i).is_some_and(u8::is_ascii_digit) {
        i += 1;
        digits += 1;
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return Err(ParseError::Syntax);
    }
    let mantissa_end = i;
    if bytes.get(i).is_some_and(|b| matches!(*b, b'e' | b'E')) {
        i += 1;
        if bytes.get(i).is_some_and(|b| matches!(*b, b'+' | b'-')) {
            i += 1;
        }
        let first = i;
        while bytes.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        if first == i {
            return Err(ParseError::Syntax);
        }
    }
    let value = text[..i].parse::<f64>().map_err(|_| ParseError::Syntax)?;
    if !value.is_finite() {
        return Err(ParseError::NonFinite);
    }
    if value == 0.
        && bytes[..mantissa_end]
            .iter()
            .any(|b| matches!(*b, b'1'..=b'9'))
    {
        return Err(ParseError::OutOfRange);
    }
    Ok((value, text[i..].trim()))
}

/// Approved units/aliases. SI prefix case remains significant: mW != MW.
fn unit(raw: &str) -> Option<(&'static str, f64)> {
    Some(match raw {
        "" | "1" => ("scalar", 1.),
        "m" | "meter" => ("length", 1.),
        "cm" | "centimeter" => ("length", 1e-2),
        "mm" | "millimeter" => ("length", 1e-3),
        "um" | "µm" | "μm" | "micrometer" => ("length", 1e-6),
        "nm" => ("length", 1e-9),
        "mil" => ("length", 25.4e-6),
        "in" => ("length", 0.0254),
        "Hz" => ("frequency", 1.),
        "kHz" => ("frequency", 1e3),
        "MHz" => ("frequency", 1e6),
        "GHz" => ("frequency", 1e9),
        "THz" => ("frequency", 1e12),
        "°" => ("angle", std::f64::consts::PI / 180.),
        "rad" => ("angle", 1.),
        "s" => ("time", 1.),
        "ms" => ("time", 1e-3),
        "us" | "µs" | "μs" => ("time", 1e-6),
        "ns" => ("time", 1e-9),
        "ps" => ("time", 1e-12),
        "fs" => ("time", 1e-15),
        "S/m" | "S_per_meter" | "siemens/m" | "siemens_per_meter" => ("conductivity", 1.),
        "mS/m" => ("conductivity", 1e-3),
        "kg/m^3" | "kg_per_meter_cubed" => ("density", 1.),
        "g/cm^3" => ("density", 1e3),
        "V/m" | "V_per_meter" => ("electric_field", 1.),
        "mV/m" => ("electric_field", 1e-3),
        "ohm" | "Ohm" | "Ω" => ("impedance", 1.),
        "kohm" | "kOhm" => ("impedance", 1e3),
        "Mohm" | "MOhm" => ("impedance", 1e6),
        "mohm" | "mOhm" => ("impedance", 1e-3),
        "W" | "w" => ("power", 1.),
        "mW" => ("power", 1e-3),
        "uW" | "µW" | "μW" => ("power", 1e-6),
        "kW" => ("power", 1e3),
        "MW" => ("power", 1e6),
        _ if raw.eq_ignore_ascii_case("deg") => ("angle", std::f64::consts::PI / 180.),
        _ => return None,
    })
}

fn parse(raw: &str, target: &str, convert: bool, allow_unitless: bool) -> Result<f64, String> {
    let (value, actual) = parts(raw).map_err(|e| match e {
        ParseError::NonFinite => "Nonfinite native quantity",
        ParseError::Syntax => "Native quantity is not a complete numeric literal",
        ParseError::OutOfRange => "Nonzero native quantity underflows its numeric representation",
    })?;
    let actual = if actual.is_empty() && allow_unitless {
        target
    } else {
        actual
    };
    let (dimension, scale) = unit(actual).ok_or("Unsupported native quantity unit")?;
    let (expected_dimension, expected_scale) =
        unit(target).ok_or("Unsupported requested quantity unit")?;
    if dimension != expected_dimension || (!convert && scale != expected_scale) {
        return Err("Native quantity dimension or unit differs".into());
    }
    let converted = value * (scale / expected_scale);
    if !converted.is_finite() || (value != 0. && converted == 0.) {
        return Err("Native quantity conversion is nonfinite".into());
    }
    Ok(converted)
}

/// Complete dimensionless literal; never evaluates an expression or variable.
pub fn scalar(raw: &str) -> Result<f64, String> {
    parse(raw, "", false, false)
}

/// Exact unit or explicitly approved same-scale alias; no SI prefix conversion.
pub fn exact(raw: &str, expected_unit: &str) -> Result<f64, String> {
    parse(raw, expected_unit, false, false)
}

/// Explicit per-property opt-in to dimensionally valid unit conversion.
/// `allow_unitless` means this getter's numeric values use its declared model unit.
pub fn converted(raw: &str, expected_unit: &str, allow_unitless: bool) -> Result<f64, String> {
    parse(raw, expected_unit, true, allow_unitless)
}

pub fn value(
    raw: &Value,
    expected_unit: &str,
    convert: bool,
    allow_unitless: bool,
) -> Result<f64, String> {
    if unit(expected_unit).is_none() {
        return Err("Unsupported requested quantity unit".into());
    }
    if let Some(number) = raw.as_f64() {
        if number.is_finite() {
            return Ok(number);
        }
    } else if let Some(raw) = raw.as_str() {
        return parse(raw, expected_unit, convert, allow_unitless);
    }
    Err("Finite native numeric scalar required; booleans are not numbers".into())
}

/// Numeric cardinalities accept formatting changes, never fractional counts or
/// a tolerance. This helper is not used for entity IDs or symbolic references.
pub fn count_equal(raw: &Value, expected: u64) -> bool {
    if expected > (1_u64 << 53) {
        return false;
    }
    let text = match raw {
        Value::String(text) => text.clone(),
        Value::Number(number) => number.to_string(),
        _ => return false,
    };
    if scalar(&text).is_err() {
        return false;
    }
    let Ok(text) = unquote(&text) else {
        return false;
    };
    let text = text.strip_prefix('+').unwrap_or(text);
    let negative = text.starts_with('-');
    let text = text.strip_prefix('-').unwrap_or(text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let Ok(exponent) = exponent.parse::<i64>() else {
        return false;
    };
    let fraction = mantissa.split_once('.').map_or(0, |(_, s)| s.len());
    let mut digits = mantissa.chars().filter(|c| *c != '.').collect::<String>();
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut scale = exponent.saturating_sub(fraction as i64);
    while digits.ends_with('0') {
        digits.pop();
        scale = scale.saturating_add(1);
    }
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return expected == 0;
    }
    if negative || !(0..=16).contains(&scale) || digits.len() + scale as usize > 16 {
        return false;
    }
    digits
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(10_u64.pow(scale as u32)))
        .is_some_and(|n| n <= (1_u64 << 53) && n == expected)
}

/// Serialization allowance for formerly text-exact scalar literal readbacks.
/// This is not a scientific convergence, RF-frequency or geometry tolerance.
pub fn representation_equal(actual: f64, expected: f64) -> bool {
    actual.is_finite()
        && expected.is_finite()
        && (actual == expected
            || actual != 0.
                && expected != 0.
                && actual.is_sign_negative() == expected.is_sign_negative()
                && actual.to_bits().abs_diff(expected.to_bits()) <= 64)
}

/// Closed finite quantity comparison for bindings admitted as numeric literals.
pub fn literal_equal(actual: &str, expected: &str, convert_units: bool) -> bool {
    let (Ok((av, au)), Ok((ev, eu))) = (parts(actual), parts(expected)) else {
        return false;
    };
    let (Some((ad, scale)), Some((ed, expected_scale))) = (unit(au), unit(eu)) else {
        return false;
    };
    let converted = av * (scale / expected_scale);
    ad == ed
        && (convert_units || scale == expected_scale)
        && (av == 0. || converted != 0.)
        && representation_equal(converted, ev)
}

/// Exact text for an expression/dependency already admitted by the caller.
/// This does not parse, evaluate, or admit an AEDT expression. For example,
/// admitted `infill_height` and `1mm/2` are identities rather than literals.
pub fn admitted_expression_equal(actual: &str, expected: &str) -> bool {
    actual == expected
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn shared_cross_language_quantity_conformance_fixture() {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/fixtures/native_quantity.json"))
                .expect("Versioned conformance fixture");
        assert_eq!(fixture["schema"], "metaclaw.native-quantity-conformance/1");
        for case in fixture["cases"].as_array().expect("Conformance cases") {
            let actual = case["observed"].as_str().unwrap();
            let expected = case["expected"].as_str().unwrap();
            let matches = match case["context"].as_str().expect("Explicit readback context") {
                "literal" => literal_equal(actual, expected, case["convert"].as_bool().unwrap()),
                "admitted_expression" => admitted_expression_equal(actual, expected),
                _ => panic!("Unknown quantity conformance context"),
            };
            assert_eq!(
                matches,
                case["equal"].as_bool().unwrap(),
                "{}",
                case["name"],
            );
        }
    }

    #[test]
    fn native_literal_syntax_and_aliases_do_not_require_identical_text() {
        for raw in [
            "3.33012701892219mm",
            " 3.33012701892219 mm ",
            "'3.33012701892219mm'",
            "3.33012701892219e0mm",
        ] {
            assert!(literal_equal(raw, "3.330127018922193mm", false));
        }
        assert!(literal_equal("+5e1 Ohm", "50ohm", false));
        assert_eq!(scalar("'.025e+1'"), Ok(0.25));
        assert_eq!(value(&json!(" .02 "), "", false, false), Ok(0.02));
        assert!(value(&json!(true), "", false, false).is_err());
        assert!(count_equal(&json!("2.000e0"), 2));
        assert!(!count_equal(&json!("2.00000000000001"), 2));
        assert!(!count_equal(&json!(true), 1));
        assert!(!count_equal(&json!("9007199254740993"), 9007199254740992));
        assert!(count_equal(
            &json!("9.007199254740992e15"),
            9007199254740992
        ));
        assert!(!value(&json!(1.), "bogus", false, false).is_ok());
    }

    #[test]
    fn dimensional_conversion_requires_explicit_property_opt_in() {
        assert!(exact("1000um", "mm").is_err());
        assert_eq!(converted("1000um", "mm", false), Ok(1.));
        assert_eq!(converted("60000MHz", "Hz", false), Ok(60e9));
        assert_eq!(converted("1e3mW", "W", false), Ok(1.));
        assert_eq!(converted("1e-3MOhm", "ohm", false), Ok(1000.));
        assert!(converted("60mHz", "Hz", false).is_err());
        assert!(converted("1mm", "GHz", false).is_err());
        assert!(converted("1", "mm", false).is_err());
        assert_eq!(converted("1", "mm", true), Ok(1.));
        assert!(!literal_equal("1000um", "1mm", false));
        assert!(literal_equal("1000um", "1mm", true));
    }

    #[test]
    fn invalid_nonfinite_and_expression_strings_never_become_numeric_literals() {
        for raw in [
            "NaN",
            "Inf",
            "-Infinity",
            "NaNmm",
            "'infGHz'",
            "NaNbogus",
            " - Inf unknown ",
            "1e999mm",
            "1e-999mm",
        ] {
            assert!(!literal_equal(raw, raw, true));
        }
        for raw in ["1e", "1e+mm", "2mm trailing", "2+3mm", "Height", "1/2"] {
            assert!(converted(raw, "mm", true).is_err());
        }
        assert!(!literal_equal("Height/2", "Height/2", true));
        assert!(admitted_expression_equal("Height/2", "Height/2"));
        assert!(!literal_equal("height/2", "Height/2", true));
        assert!(!literal_equal("0.5mm", "Height/2", true));
        assert!(converted("1e-320nm", "m", false).is_err());
        assert!(!literal_equal("1/2", "1/2", true));
        assert!(admitted_expression_equal("1/2", "1/2"));
        assert!(!literal_equal("1bogus/unit", "1bogus/unit", false));
        assert!(!literal_equal(" Height ", "Height", false));
        assert!(!literal_equal("1mm/2", "1mm/2", false));
        assert!(admitted_expression_equal("1mm/2", "1mm/2"));
        assert!(admitted_expression_equal("infill_height", "infill_height"));
        assert!(admitted_expression_equal("influence", "influence"));
        assert!(!admitted_expression_equal(" Height ", "Height"));
        assert!(literal_equal(
            "\"3.33012701892219mm\"",
            "3.330127018922193mm",
            false
        ));
        for raw in ["'1mm\"", "\"1mm'", "1mm'", "'1mm"] {
            assert!(converted(raw, "mm", false).is_err());
            assert!(!literal_equal(raw, raw, true));
        }
    }

    #[test]
    fn representation_allowance_has_a_fixed_ulp_boundary_exact_zero_and_sign() {
        let expected = 3.330127018922193_f64;
        assert!(representation_equal(
            f64::from_bits(expected.to_bits() + 64),
            expected
        ));
        assert!(!representation_equal(
            f64::from_bits(expected.to_bits() + 65),
            expected
        ));
        assert!(!representation_equal(1e-320, 0.));
        assert!(!representation_equal(-1e-320, 1e-320));
        assert!(representation_equal(-0., 0.));
        assert!(!representation_equal(f64::NAN, f64::NAN));
        assert!(!representation_equal(f64::INFINITY, f64::INFINITY));
        assert!(!literal_equal("3.3301271mm", "3.330127018922193mm", true));
    }

    #[test]
    fn synthetic_fifteen_digit_serialization_is_tested_across_finite_exponents() {
        // This is a synthetic format stress test, not a vendor precision claim.
        for exponent in [-300, -100, -6, 0, 6, 100, 300] {
            for sign in [-1., 1.] {
                let expected = sign * 1.2345678901234567 * 10_f64.powi(exponent);
                let observed = format!("{expected:.14e}mm");
                assert!(
                    literal_equal(&observed, &format!("{expected}mm"), false),
                    "{observed}"
                );
                let raw = format!("  +{:.17e} mm  ", expected.abs());
                assert_eq!(exact(&raw, "mm"), Ok(expected.abs()));
            }
        }
        assert!(scalar("1e-999").is_err());
        assert!(scalar("-1e-999").is_err());
        assert_eq!(exact("0e-999mm", "mm"), Ok(0.));
    }
}
