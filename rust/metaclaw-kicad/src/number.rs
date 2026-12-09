//! Numbers written the way KiCad writes them (FormatDouble2Str): magnitudes at or below 1e-4 as a fixed
//! 16-digit fraction with trailing zeros removed, everything else as printf "%.10g". KiCad stores lengths as
//! integers (nanometres on boards, 100 nm in schematics and symbols), so a millimetre value is first rounded
//! to that grid, halves away from zero as KiROUND does.

/// Decimal places of KiCad's internal grid on boards and footprints, in millimetres.
pub const BOARD_DECIMALS: u32 = 6;
/// Decimal places of KiCad's internal grid in schematics and symbols, in millimetres.
pub const SCHEMATIC_DECIMALS: u32 = 4;

/// Text of `value` as KiCad writes it, or `None` for NaN and infinities (KiCad cannot write them).
/// `decimals` rounds to that many places first (KiCad's internal grid); pass `None` for values that are
/// not lengths on a grid, such as angles, which KiCad writes unrounded. A negative zero is written `-0`
/// without rounding (KiCad does this for angles) and `0` after rounding to a grid.
pub fn format_kicad_number(value: f64, decimals: Option<u32>) -> Option<String> {
    if !value.is_finite() {
        return None;
    }
    let mut v = value;
    if let Some(d) = decimals {
        let scale = 10f64.powi(d.min(400) as i32);
        let scaled = (v.abs() * scale).round();
        // A value so large (or a grid so fine) that the scaled value overflows is already on the grid.
        if scale.is_finite() && scaled.is_finite() {
            v = if v < 0.0 && scaled != 0.0 {
                -scaled
            } else {
                scaled
            } / scale;
        }
    }
    if v == 0.0 {
        return Some(if v.is_sign_negative() { "-0" } else { "0" }.to_string());
    }
    if v.abs() <= 0.0001 {
        let mut text = format!("{v:.16}");
        strip_fraction_zeros(&mut text);
        return Some(text);
    }
    Some(format_g10(v))
}

/// printf("%.10g").
fn format_g10(v: f64) -> String {
    const PRECISION: i32 = 10;
    let sci = format!("{:.*e}", (PRECISION - 1) as usize, v);
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let x: i32 = exponent.parse().unwrap_or(0);
    if !(-4..PRECISION).contains(&x) {
        let mut m = mantissa.to_string();
        strip_fraction_zeros(&mut m);
        let sign = if x < 0 { '-' } else { '+' };
        return format!("{m}e{sign}{:02}", x.abs());
    }
    let mut text = format!("{:.*}", (PRECISION - 1 - x) as usize, v);
    strip_fraction_zeros(&mut text);
    text
}

fn strip_fraction_zeros(text: &mut String) {
    if !text.contains('.') {
        return;
    }
    while text.ends_with('0') {
        text.pop();
    }
    if text.ends_with('.') {
        text.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f(v: f64, d: Option<u32>) -> String {
        format_kicad_number(v, d).unwrap()
    }

    #[test]
    fn writes_numbers_as_kicad_does() {
        let b = Some(BOARD_DECIMALS);
        assert_eq!(f(1.2345674, b), "1.234567");
        assert_eq!(f(0.1 + 0.2, b), "0.3");
        assert_eq!(f(-0.0, b), "0");
        assert_eq!(f(-0.0, None), "-0");
        assert_eq!(f(90.0, None), "90");
        assert_eq!(f(-12.5, b), "-12.5");
        assert_eq!(f(0.00005, b), "0.00005");
        assert_eq!(f(1e-7, None), "0.0000001");
        assert_eq!(f(1e-7, b), "0");
        assert_eq!(f(12345.6789, b), "12345.6789");
        assert_eq!(f(254.00001, Some(SCHEMATIC_DECIMALS)), "254");
        assert_eq!(f(1.5e10, None), "1.5e+10");
        assert_eq!(f(123456789012.0, None), "1.23456789e+11");
        assert_eq!(f(9999999999.5, None), "1e+10");
        assert_eq!(f(0.000123456789012, None), "0.000123456789");
        assert_eq!(format_kicad_number(f64::NAN, b), None);
        assert_eq!(format_kicad_number(f64::INFINITY, None), None);
    }

    #[test]
    fn halves_round_away_from_zero() {
        let b = Some(BOARD_DECIMALS);
        assert_eq!(f(0.0000025, b), "0.000003");
        assert_eq!(f(-0.0000025, b), "-0.000003");
        assert_eq!(f(-1.00005, Some(4)), "-1.0001");
        assert_eq!(f(-0.0000004, b), "0");
    }
}
