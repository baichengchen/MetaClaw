//! Units and number formats of Altium's ASCII files.
//!
//! One length type serves both documents: [`Coord`] = 1/10000 mil (2.54 nm), Altium's PCB internal unit. The PCB
//! ASCII form writes it as mil with 4 decimals (`1311.1024mil`), poured-copper contours as raw integers
//! (`MVX0=16766389.000000`). The schematic unit is 10 mil ("DXP unit") with a fraction field in 1/100000 of that
//! unit, which is again 1/10000 mil: `LOCATION.X=400|LOCATION.X_FRAC=12345` = 4001.2345 mil.

use serde::{Deserialize, Serialize};

/// Length in 1/10000 mil (2.54 nm). Altium's PCB internal unit; also the schematic's fraction resolution.
pub type Coord = i64;

/// Coord per mil.
pub const PER_MIL: i64 = 10_000;
/// Coord per schematic unit (10 mil).
pub const PER_SCH_UNIT: i64 = 100_000;

/// A point in Coord units. y grows upward in both Altium documents.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point {
    pub x: Coord,
    pub y: Coord,
}

impl Point {
    pub const fn new(x: Coord, y: Coord) -> Self {
        Point { x, y }
    }
}

/// Divide and round half away from zero.
fn div_round(n: i128, d: i128) -> i128 {
    let q = n / d;
    let r = n % d;
    if 2 * r.abs() >= d.abs() {
        if (n < 0) != (d < 0) { q - 1 } else { q + 1 }
    } else {
        q
    }
}

/// KiCad nanometres -> Coord, exact integer arithmetic (1 Coord = 2.54 nm = 127/50 nm), rounded half away from 0.
pub fn nm_to_coord(nm: i64) -> Coord {
    div_round(nm as i128 * 50, 127) as Coord
}

/// Millimetres -> Coord (rounded to the nearest Coord). Non-finite input gives 0; callers check finiteness first.
pub fn mm_to_coord(mm: f64) -> Coord {
    if !mm.is_finite() {
        return 0;
    }
    (mm * 1.0e6 * 50.0 / 127.0).round() as Coord
}

/// Coord -> millimetres.
pub fn coord_to_mm(c: Coord) -> f64 {
    c as f64 * 127.0 / 50.0 / 1.0e6
}

/// Mil -> Coord (rounded).
pub fn mil_to_coord(mil: f64) -> Coord {
    (mil * PER_MIL as f64).round() as Coord
}

/// `1311.1024mil`, `0mil`, `-3.937mil`: 4 decimals with trailing zeros removed, as Altium writes it.
pub fn fmt_mil(c: Coord) -> String {
    let neg = c < 0;
    let a = c.unsigned_abs();
    let int = a / PER_MIL as u64;
    let frac = a % PER_MIL as u64;
    let mut s = String::new();
    if neg && a != 0 {
        s.push('-');
    }
    s.push_str(&int.to_string());
    if frac != 0 {
        let f = format!("{frac:04}");
        s.push('.');
        s.push_str(f.trim_end_matches('0'));
    }
    s.push_str("mil");
    s
}

/// Raw internal unit with 6 decimals, the form of poured-copper contours (`MVX0=91261260.000000`).
pub fn fmt_raw(c: Coord) -> String {
    format!("{c}.000000")
}

/// Altium's float form for angles and similar: `' 2.70000000000000E+0002'` (sign column, 14 decimals, 4-digit
/// exponent). Angles are normalised by the caller.
pub fn fmt_altium_float(v: f64) -> String {
    let v = if v == 0.0 { 0.0 } else { v }; // no negative zero
    let s = format!("{:.14E}", v);
    let (mant, exp) = s.split_once('E').unwrap_or((&s, "0"));
    let (sign, digits) = match exp.strip_prefix('-') {
        Some(d) => ('-', d),
        None => ('+', exp),
    };
    let lead = if v >= 0.0 { " " } else { "" };
    format!("{lead}{mant}E{sign}{digits:0>4}")
}

/// Normalise an angle to [0, 360).
pub fn norm_deg(a: f64) -> f64 {
    let r = a.rem_euclid(360.0);
    // values within 1e-9 of 360 print as 360.00000000000000; fold them to 0
    if (360.0 - r).abs() < 1e-9 { 0.0 } else { r }
}

/// Schematic coordinate as (integer 10-mil units, fraction in 1/100000 unit). Both parts carry the sign of the value
/// (truncation toward zero), so the value is `int * 100000 + frac`.
pub fn sch_split(c: Coord) -> (i64, i64) {
    (c / PER_SCH_UNIT, c % PER_SCH_UNIT)
}

/// Schematic coordinate from whole 10-mil units.
pub const fn sch_units(u: i64) -> Coord {
    u * PER_SCH_UNIT
}

/// Round to a multiple of `grid` (half away from zero).
pub fn round_to(c: Coord, grid: Coord) -> Coord {
    div_round(c as i128, grid as i128) as Coord * grid
}

/// Round up (toward +inf) to a multiple of `grid` (grid > 0).
pub fn ceil_to(c: Coord, grid: Coord) -> Coord {
    let r = c.rem_euclid(grid);
    if r == 0 { c } else { c - r + grid }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nm_and_mm_conversions() {
        assert_eq!(nm_to_coord(25_400), 10_000); // 1 mil
        assert_eq!(nm_to_coord(1_000_000), 393_701); // 1 mm = 39.3701 mil (393700.787 rounded)
        assert_eq!(nm_to_coord(-1_000_000), -393_701);
        assert_eq!(nm_to_coord(127), 50);
        assert_eq!(nm_to_coord(1), 0); // 0.39 -> 0
        assert_eq!(nm_to_coord(2), 1); // 0.787 -> 1
        assert_eq!(mm_to_coord(1.0), 393_701);
        assert_eq!(mm_to_coord(0.018), 7_087); // 0.7087mil, FORMAT_NOTES' copper thickness
        assert_eq!(mm_to_coord(1.27), 500_000); // 50 mil exactly
        assert!((coord_to_mm(393_701) - 1.0000005).abs() < 1e-6);
    }

    #[test]
    fn mil_format_matches_altium() {
        assert_eq!(fmt_mil(13_111_024), "1311.1024mil");
        assert_eq!(fmt_mil(0), "0mil");
        assert_eq!(fmt_mil(39_370), "3.937mil");
        assert_eq!(fmt_mil(10_000_000), "1000mil");
        assert_eq!(fmt_mil(-5), "-0.0005mil");
        assert_eq!(fmt_mil(7_087), "0.7087mil");
        assert_eq!(fmt_raw(91_261_260), "91261260.000000");
    }

    #[test]
    fn altium_float_form() {
        assert_eq!(fmt_altium_float(270.0), " 2.70000000000000E+0002");
        assert_eq!(fmt_altium_float(0.0), " 0.00000000000000E+0000");
        assert_eq!(fmt_altium_float(90.0), " 9.00000000000000E+0001");
        assert_eq!(fmt_altium_float(-0.0), " 0.00000000000000E+0000");
        assert_eq!(
            fmt_altium_float(115.482258462412),
            " 1.15482258462412E+0002"
        );
        assert_eq!(fmt_altium_float(0.5), " 5.00000000000000E-0001");
        assert_eq!(fmt_altium_float(-45.0), "-4.50000000000000E+0001");
        assert_eq!(norm_deg(-90.0), 270.0);
        assert_eq!(norm_deg(720.0), 0.0);
        assert_eq!(norm_deg(359.9999999999999), 0.0);
    }

    #[test]
    fn schematic_units_and_frac() {
        assert_eq!(sch_split(sch_units(400)), (400, 0));
        assert_eq!(sch_split(40_012_345), (400, 12_345));
        assert_eq!(sch_split(-40_012_345), (-400, -12_345));
        // KiCad's 1.27 mm schematic grid is 50 mil = 5 units exactly
        assert_eq!(sch_split(mm_to_coord(1.27)), (5, 0));
        assert_eq!(round_to(149_999, 500_000), 0);
        assert_eq!(round_to(250_000, 500_000), 500_000);
        assert_eq!(ceil_to(1, 500_000), 500_000);
        assert_eq!(ceil_to(500_000, 500_000), 500_000);
        assert_eq!(ceil_to(-1, 500_000), 0);
    }
}
