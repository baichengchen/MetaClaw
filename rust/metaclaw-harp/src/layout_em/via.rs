//! Geometry and reference arithmetic for opt-in round plated vias.
//!
//! These functions prepare geometry only. They do not install a conductor,
//! modify a Yee mass, or establish a conformal FDTD discretization.
//! In particular, area and perimeter are independent measures; replacing both
//! by a single cell occupancy does not preserve either operator in general.
//!
//! The logarithmic capacity of a square of side s is
//! Gamma(1/4)^2 s / (4 pi^(3/2)); that of a circle of radius r is r.
//! Source: W. Dijkstra and R. M. M. Mattheij, "A relation between the logarithmic
//! capacity and the condition number of the BEM-matrices", Table 1:
//! https://msvlab.ntou.edu.tw/grades/bem(2008)/W.Dijkstra.pdf .
//! The capacity equivalence preserves the leading-log EXTERNAL inductance of
//! a long prismatic conductor with a remote return. It is not a theorem about
//! a short via's pad/antipad discontinuities or internal inductance.

use std::f64::consts::{PI, TAU};

pub const SQUARE_LOG_CAPACITY_PER_SIDE: f64 = 0.590_170_299_508_048_1;

/// A discrete PEC node square looks larger than its node extent. Keep the
/// forced lines inside the equivalent square so calibration weights stay >= 1.
pub const ROUND_BARREL_LINE_FRACTION: f64 = 0.9;

/// Minimum cells across the drill diameter in a local refinement band.
pub const ROUND_VIA_CELLS_PER_DRILL: usize = 8;
/// Minimum cells across the smallest radial clearance in a refinement band.
pub const ROUND_VIA_CELLS_PER_GAP: usize = 6;
/// Inset of each forced band barrel line from the equivalent square, in local cells.
pub const ROUND_BARREL_BAND_OFFSET_CELLS: f64 = 0.1;

type Result<T> = std::result::Result<T, String>;

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquivalentBarrel {
    pub outer_radius_mm: f64,
    pub square_side_mm: f64,
    pub log_capacity_radius_mm: f64,
}

/// Equivalent external radius, not an equal-area square.
pub fn equivalent_square(outer_radius_mm: f64) -> Result<EquivalentBarrel> {
    if !positive(outer_radius_mm) {
        return Err("Round via outer radius must be positive and finite".into());
    }
    let square_side_mm = outer_radius_mm / SQUARE_LOG_CAPACITY_PER_SIDE;
    if !square_side_mm.is_finite() {
        return Err("Round via equivalent square overflows".into());
    }
    Ok(EquivalentBarrel {
        outer_radius_mm,
        square_side_mm,
        log_capacity_radius_mm: square_side_mm * SQUARE_LOG_CAPACITY_PER_SIDE,
    })
}

/// Concentric, nonmagnetic, uniform coaxial barrel reference, excluding ends,
/// internal inductance and discrete reference-plane spreading. Millimetres in,
/// henries out. The return radius is the continuous outer cylinder radius;
/// a plane's antipad radius is not automatically that return cylinder.
/// NIST Monograph 96, electrical parameter equations:
/// https://www.nist.gov/system/files/documents/calibrations/mn96.pdf .
#[allow(dead_code)] // Reference arithmetic, kept separate from board preparation.
pub fn coax_external_inductance_h(
    length_mm: f64,
    outer_radius_mm: f64,
    return_radius_mm: f64,
) -> Result<f64> {
    if !positive(length_mm)
        || !positive(outer_radius_mm)
        || !positive(return_radius_mm)
        || return_radius_mm <= outer_radius_mm
    {
        return Err("Coaxial reference needs positive length and nested finite radii".into());
    }
    let inductance = 2e-7 * length_mm * 1e-3 * (return_radius_mm.ln() - outer_radius_mm.ln());
    if !inductance.is_finite() {
        return Err("Coaxial reference inductance overflows".into());
    }
    Ok(inductance)
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)] // Exact partition reference for the arithmetic gate.
pub struct CircleCellWeights {
    pub area_mm2: f64,
    pub area_fraction: f64,
    pub arc_length_mm: f64,
}

fn validate_circle(center_mm: [f64; 2], radius_mm: f64) -> Result<()> {
    if center_mm.iter().any(|v| !v.is_finite())
        || !positive(radius_mm)
        || !positive(radius_mm * radius_mm)
    {
        return Err("Circular feature needs a finite center and positive radius".into());
    }
    Ok(())
}

fn primitive(x: f64, radius: f64) -> f64 {
    let x = x.clamp(0., radius);
    0.5 * (x * (radius * radius - x * x).max(0.).sqrt() + radius * radius * (x / radius).asin())
}

// Integral from (0,0) to (x,y), with oriented limits in each coordinate.
fn quadrant_area(x: f64, y: f64, radius: f64) -> f64 {
    let sign = x.signum() * y.signum();
    let x = x.abs().min(radius);
    let y = y.abs().min(radius);
    let flat_end = x.min((radius * radius - y * y).max(0.).sqrt());
    sign * (y * flat_end + primitive(x, radius) - primitive(flat_end, radius))
}

/// Exact analytic circle/rectangle area and exact circular arc length within
/// the rectangle. Separate measures let a future edge-Hodge installation
/// preserve area and perimeter without renormalizing one into the other.
/// Adjacent cells partition both measures, including when a circle crosses a
/// corner or a tangent; no polygon tessellation or sampling is involved.
#[allow(dead_code)] // Native sheets use chord lengths, not area fractions.
pub fn circle_cell_weights(
    center_mm: [f64; 2],
    radius_mm: f64,
    bounds_mm: [f64; 4],
) -> Result<CircleCellWeights> {
    validate_circle(center_mm, radius_mm)?;
    if bounds_mm.iter().any(|v| !v.is_finite())
        || bounds_mm[0] >= bounds_mm[1]
        || bounds_mm[2] >= bounds_mm[3]
    {
        return Err("Circular feature cell must have positive finite dimensions".into());
    }
    let [x0, x1, y0, y1] = [
        bounds_mm[0] - center_mm[0],
        bounds_mm[1] - center_mm[0],
        bounds_mm[2] - center_mm[1],
        bounds_mm[3] - center_mm[1],
    ];
    let cell_area = (x1 - x0) * (y1 - y0);
    if !positive(cell_area) || [x0, x1, y0, y1].iter().any(|v| !v.is_finite()) {
        return Err("Circular feature cell area must be positive and finite".into());
    }
    let area_mm2 = (quadrant_area(x1, y1, radius_mm)
        - quadrant_area(x0, y1, radius_mm)
        - quadrant_area(x1, y0, radius_mm)
        + quadrant_area(x0, y0, radius_mm))
    .clamp(0., cell_area);
    let mut angles = vec![0., TAU];
    for x in [x0, x1] {
        if x.abs() < radius_mm {
            let theta = (x / radius_mm).acos();
            angles.extend([theta, TAU - theta]);
        }
    }
    for y in [y0, y1] {
        if y.abs() < radius_mm {
            let theta = (y / radius_mm).asin();
            angles.extend([theta.rem_euclid(TAU), (PI - theta).rem_euclid(TAU)]);
        }
    }
    angles.sort_by(f64::total_cmp);
    angles.dedup();
    let mut arc_angle = 0.;
    for pair in angles.windows(2) {
        let mid = 0.5 * (pair[0] + pair[1]);
        let [x, y] = [radius_mm * mid.cos(), radius_mm * mid.sin()];
        if x >= x0 && x <= x1 && y >= y0 && y <= y1 {
            arc_angle += pair[1] - pair[0];
        }
    }
    Ok(CircleCellWeights {
        area_mm2,
        area_fraction: area_mm2 / cell_area,
        arc_length_mm: radius_mm * arc_angle,
    })
}

/// Fraction of an axis-aligned electric edge covered by a circular pad.
/// `axis` is 0 for x and 1 for y; `fixed_mm` is the other coordinate.
/// Antipad metal occupancy is its complement, 1 - this fraction.
pub fn circle_edge_fraction(
    center_mm: [f64; 2],
    radius_mm: f64,
    axis: usize,
    fixed_mm: f64,
    interval_mm: [f64; 2],
) -> Result<f64> {
    validate_circle(center_mm, radius_mm)?;
    if axis > 1
        || !fixed_mm.is_finite()
        || interval_mm.iter().any(|v| !v.is_finite())
        || interval_mm[0] >= interval_mm[1]
    {
        return Err("Circular feature edge must be finite and axis aligned".into());
    }
    let offset = fixed_mm - center_mm[1 - axis];
    if offset.abs() >= radius_mm {
        return Ok(0.);
    }
    let half = (radius_mm * radius_mm - offset * offset).sqrt();
    let lo = interval_mm[0].max(center_mm[axis] - half);
    let hi = interval_mm[1].min(center_mm[axis] + half);
    Ok(((hi - lo).max(0.) / (interval_mm[1] - interval_mm[0])).clamp(0., 1.))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarrelSpan {
    pub z_min_mm: f64,
    pub z_max_mm: f64,
}

/// Clip an already authored blind/buried/through barrel by back-drill depths
/// measured from its low and high ends. The caller must separately confirm
/// the surviving endpoints connect to the requested layer metal.
pub fn backdrilled_span(
    z_min_mm: f64,
    z_max_mm: f64,
    drill_from_low_mm: f64,
    drill_from_high_mm: f64,
) -> Result<BarrelSpan> {
    if !z_min_mm.is_finite()
        || !z_max_mm.is_finite()
        || z_min_mm >= z_max_mm
        || !drill_from_low_mm.is_finite()
        || !drill_from_high_mm.is_finite()
        || drill_from_low_mm < 0.
        || drill_from_high_mm < 0.
    {
        return Err("Back-drill depths and barrel span must be finite and nonnegative".into());
    }
    let z_min_mm = z_min_mm + drill_from_low_mm;
    let z_max_mm = z_max_mm - drill_from_high_mm;
    if z_min_mm >= z_max_mm {
        return Err("Back-drill removes the entire conductive barrel".into());
    }
    Ok(BarrelSpan { z_min_mm, z_max_mm })
}

/// Snap only to an existing mesh line within the authored absolute tolerance.
/// No candidate means retain the authored coordinate. The lower line wins a
/// tie. Sorting is not required and this function never inserts a mesh line.
pub fn snap_coordinate_mm(value_mm: f64, lines_mm: &[f64], tolerance_mm: f64) -> Result<f64> {
    if !value_mm.is_finite()
        || !tolerance_mm.is_finite()
        || tolerance_mm < 0.
        || lines_mm.iter().any(|v| !v.is_finite())
    {
        return Err("Via mesh snapping needs finite coordinates and nonnegative tolerance".into());
    }
    let mut selected = value_mm;
    let mut distance = f64::INFINITY;
    for &line in lines_mm {
        let d = (line - value_mm).abs();
        if d <= tolerance_mm && (d < distance || (d == distance && line < selected)) {
            selected = line;
            distance = d;
        }
    }
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_barrel_line_fraction_is_frozen() {
        assert_eq!(ROUND_BARREL_LINE_FRACTION, 0.9);
    }

    #[test]
    fn round_via_band_constants_are_frozen() {
        assert_eq!(ROUND_VIA_CELLS_PER_DRILL, 8);
        assert_eq!(ROUND_VIA_CELLS_PER_GAP, 6);
        assert_eq!(ROUND_BARREL_BAND_OFFSET_CELLS, 0.1);
    }

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a:.17e} != {b:.17e}");
    }

    #[test]
    fn equivalent_radius_preserves_log_capacity_not_area() {
        let eq = equivalent_square(0.15).unwrap();
        close(eq.log_capacity_radius_mm, 0.15, 3e-17);
        close(eq.square_side_mm / 0.15, 1.694426169587958, 1e-14);
        assert!((eq.square_side_mm.powi(2) - PI * 0.15_f64.powi(2)).abs() > 0.005);
        let round = coax_external_inductance_h(1.6, 0.15, 0.5).unwrap();
        let square = coax_external_inductance_h(1.6, eq.log_capacity_radius_mm, 0.5).unwrap();
        close(round, square, 1e-24);
        close(round, 3.852712973842996e-10, 1e-24);
    }

    #[test]
    fn circle_measures_partition_on_graded_translated_cells() {
        let center = [0.13, -0.21];
        let radius = 0.73;
        let xs = [-2., -0.52, -0.07, 0.13, 0.46, 0.8, 2.];
        let ys = [-2., -0.63, -0.21, 0.18, 0.51, 2.];
        let mut area = 0.;
        let mut arc = 0.;
        for x in xs.windows(2) {
            for y in ys.windows(2) {
                let w = circle_cell_weights(center, radius, [x[0], x[1], y[0], y[1]]).unwrap();
                assert!((0. ..=1.).contains(&w.area_fraction));
                area += w.area_mm2;
                arc += w.arc_length_mm;
            }
        }
        close(area, PI * radius * radius, 2e-15);
        close(arc, TAU * radius, 2e-15);
    }

    #[test]
    fn quarter_circle_corner_tangent_and_full_cells() {
        let w = circle_cell_weights([0., 0.], 1., [0., 2., 0., 2.]).unwrap();
        close(w.area_mm2, PI / 4., 2e-16);
        close(w.arc_length_mm, PI / 2., 2e-16);
        let full = circle_cell_weights([0., 0.], 2., [-0.1, 0.1, -0.1, 0.1]).unwrap();
        close(full.area_fraction, 1., 3e-14);
        close(full.arc_length_mm, 0., 0.);
        let tangent = circle_cell_weights([0., 0.], 1., [1., 2., -2., 2.]).unwrap();
        close(tangent.area_mm2, 0., 0.);
        close(tangent.arc_length_mm, 0., 0.);
    }

    #[test]
    fn covered_electric_edge_length_is_exact() {
        close(
            circle_edge_fraction([0., 0.], 1., 0, 0., [-2., 2.]).unwrap(),
            0.5,
            0.,
        );
        close(
            circle_edge_fraction([0., 0.], 1., 1, 0.6, [-1., 1.]).unwrap(),
            0.8,
            1e-16,
        );
        close(
            circle_edge_fraction([0., 0.], 1., 0, 1., [-2., 2.]).unwrap(),
            0.,
            0.,
        );
    }

    #[test]
    fn blind_buried_and_backdrilled_spans_are_explicit() {
        let span = backdrilled_span(0.2, 1.6, 0., 0.3).unwrap();
        close(span.z_min_mm, 0.2, 0.);
        close(span.z_max_mm, 1.3, 0.);
        assert!(backdrilled_span(0., 1., 0.4, 0.6).is_err());
        assert!(backdrilled_span(0., 1., -0.1, 0.).is_err());
    }

    #[test]
    fn snapping_is_bounded_deterministic_and_opt_in() {
        close(snap_coordinate_mm(0.5, &[1., 0.], 0.5).unwrap(), 0., 0.);
        close(snap_coordinate_mm(0.5, &[1., 0.], 0.49).unwrap(), 0.5, 0.);
        close(snap_coordinate_mm(0.5, &[0.5001], 0.).unwrap(), 0.5, 0.);
        assert!(snap_coordinate_mm(0., &[f64::NAN], 1.).is_err());
    }

    #[test]
    fn invalid_geometry_is_refused() {
        assert!(equivalent_square(0.).is_err());
        assert!(coax_external_inductance_h(1., 0.5, 0.4).is_err());
        assert!(circle_cell_weights([0., 0.], -1., [0., 1., 0., 1.]).is_err());
        assert!(circle_edge_fraction([0., 0.], 1., 2, 0., [0., 1.]).is_err());
    }
}
