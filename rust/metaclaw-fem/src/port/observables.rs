//! Power, current and voltage of peak exp(+j omega t - j beta z) mode phasors.

use super::waveguide::{
    Element, FieldElement, ModeProblem, ModeSet, WaveguideMode, checked_mode, exterior_edge,
};
use crate::fem::quadrature::{seg_rule, tri_rule};
use crate::mesh::TRI_EDGES;
use crate::mesh::predicates::orient2d_sign;
use crate::{C64, FemError, Point2, Result, Scalar, par};
use num_bigint::{BigInt, BigUint};
use num_traits::{Float, Signed, ToPrimitive};
use std::cmp::Ordering;
use std::collections::BTreeSet;

const ZERO: C64 = C64::new(0.0, 0.0);

fn invalid(message: &str) -> FemError {
    FemError::Invalid(message.into())
}

fn finite(value: C64, name: &str) -> Result<C64> {
    if !value.is_finite() {
        return Err(FemError::Numerical(format!("nonfinite mode {name}")));
    }
    Ok(value)
}

fn delta(a: Point2, b: Point2) -> Point2 {
    [b[0] - a[0], b[1] - a[1]]
}

fn degree(p: &ModeProblem<'_>) -> u32 {
    2 * u32::from(p.order) + 6
}

/// Evaluate the complex peak-phasor power over the material cross-section.
pub(super) fn integrated_power(
    p: &ModeProblem<'_>,
    set: &ModeSet,
    mode: &WaveguideMode,
) -> Result<C64> {
    if p.mesh.tris.is_empty() {
        return Err(invalid("mesh has no elements"));
    }
    let rule = tri_rule(degree(p))?;
    let parts = par::map_chunks(p.mesh.tris.len(), 32, |range| {
        let mut power = ZERO;
        for t in range {
            let element = Element::new(p.mesh, t)?;
            let det_j = element.affine.det_j;
            let mut fields = FieldElement::new(p, set, mode, t, element)?;
            for (&lambda, &weight) in rule.points.iter().zip(&rule.weights) {
                let (e, h) = fields.fields(lambda)?;
                power += (e[0] * h[1].conj() - e[1] * h[0].conj()) * (0.5 * weight * det_j);
            }
        }
        Ok(power)
    });
    finite(parts.into_iter().sum::<Result<C64>>()?, "power")
}

/// Integrate complex power P = (1/2) integral (E x H*) · z dA for peak phasors.
pub fn mode_power(p: &ModeProblem<'_>, set: &ModeSet, mode: usize) -> Result<C64> {
    integrated_power(p, set, checked_mode(set, mode)?)
}

/// Integrate peak current I = integral H · dl along a closed counter-clockwise contour.
///
/// Pass boundary-edge indices in traversal order. Field traces use the sole
/// material-side triangle of each edge.
pub fn contour_current(
    p: &ModeProblem<'_>,
    set: &ModeSet,
    mode: usize,
    contour: &[u32],
) -> Result<C64> {
    let mode = checked_mode(set, mode)?;
    if contour.len() < 3 {
        return Err(invalid("conductor contour needs at least three edges"));
    }
    let edges = contour
        .iter()
        .map(|&i| {
            p.mesh
                .boundary_edges
                .get(i as usize)
                .copied()
                .ok_or_else(|| invalid("conductor contour edge out of range"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut vertices = Vec::with_capacity(edges.len());
    let mut unique = BTreeSet::new();
    for (i, &[a, b]) in edges.iter().enumerate() {
        let previous = edges[(i + edges.len() - 1) % edges.len()];
        let v = match (previous.contains(&a), previous.contains(&b)) {
            (true, false) => a,
            (false, true) => b,
            _ => return Err(invalid("contour edges must form a single ordered loop")),
        };
        if !unique.insert(v) {
            return Err(invalid("conductor contour repeats a vertex"));
        }
        vertices.push(v);
    }

    let xy = vertices
        .iter()
        .map(|&v| {
            p.mesh
                .points
                .get(v as usize)
                .copied()
                .filter(|point| point.iter().all(|x| x.is_finite()))
                .ok_or_else(|| invalid("conductor contour vertex must be valid and finite"))
        })
        .collect::<Result<Vec<_>>>()?;
    let exact = exact_points(&xy);
    let signed_area: BigInt = exact
        .iter()
        .zip(exact.iter().cycle().skip(1))
        .map(|(a, b)| &a[0] * &b[1] - &a[1] * &b[0])
        .sum();
    if !signed_area.is_positive() {
        return Err(invalid(
            "conductor contour must enclose positive counter-clockwise area",
        ));
    }

    let rule = seg_rule(degree(p))?;
    let mut current = ZERO;
    for (i, &edge) in contour.iter().enumerate() {
        let j = (i + 1) % contour.len();
        let d = delta(xy[i], xy[j]);
        let (t, local_edge) = exterior_edge(p, edge as usize)?;
        let [mut a, mut b] = TRI_EDGES[local_edge];
        if p.mesh.tris[t][a] != vertices[i] {
            std::mem::swap(&mut a, &mut b);
        }
        let mut fields = FieldElement::new(p, set, mode, t, Element::new(p.mesh, t)?)?;
        for (&[s, t], &weight) in rule.points.iter().zip(&rule.weights) {
            let mut lambda = [0.0; 3];
            lambda[a] = s;
            lambda[b] = t;
            let (_, h) = fields.fields(lambda)?;
            current += (h[0] * d[0] + h[1] * d[1]) * weight;
        }
    }
    finite(current, "contour current")
}

// Every finite binary64 coordinate is an integer times a power of two. Using
// a common exponent preserves area signs and ratios of edge determinants.
fn exact_points(points: &[Point2]) -> Vec<[BigInt; 2]> {
    let parts: Vec<_> = points
        .iter()
        .map(|point| point.map(Float::integer_decode))
        .collect();
    let exponent = parts
        .iter()
        .flatten()
        .filter(|part| part.0 != 0)
        .map(|part| part.1)
        .min()
        .unwrap_or(0);
    parts
        .into_iter()
        .map(|point| {
            point.map(|(mantissa, power, sign)| {
                if mantissa == 0 {
                    BigInt::ZERO
                } else {
                    BigInt::from(mantissa as i64 * i64::from(sign)) << (power - exponent) as usize
                }
            })
        })
        .collect()
}

struct SegmentParameter {
    numerator: BigUint,
    denominator: BigUint,
}

impl SegmentParameter {
    fn endpoint(n: u8) -> Self {
        Self {
            numerator: n.into(),
            denominator: 1u8.into(),
        }
    }

    fn crossing(x: Point2, y: Point2, a: Point2, b: Point2) -> Self {
        let points = exact_points(&[x, y, a, b]);
        let dx = &points[1][0] - &points[0][0];
        let dy = &points[1][1] - &points[0][1];
        let area = |p: &[BigInt; 2]| {
            (&dx * (&p[1] - &points[0][1]) - &dy * (&p[0] - &points[0][0]))
                .magnitude()
                .clone()
        };
        let numerator = area(&points[2]);
        let denominator = &numerator + area(&points[3]);
        Self {
            numerator,
            denominator,
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        (&self.numerator * &other.denominator).cmp(&(&other.numerator * &self.denominator))
    }

    fn value(&self) -> f64 {
        ratio(&self.numerator, &self.denominator)
    }

    fn length_to(&self, end: &Self) -> f64 {
        let numerator = &end.numerator * &self.denominator - &self.numerator * &end.denominator;
        ratio(&numerator, &(&self.denominator * &end.denominator))
    }
}

fn ratio(numerator: &BigUint, denominator: &BigUint) -> f64 {
    // Convert the leading bits separately to keep even very small ratios in
    // range for binary64 without overflowing either operand on conversion.
    let mantissa = |value: &BigUint| {
        let shift = value.bits().saturating_sub(54) as usize;
        ((value >> shift).to_f64().unwrap_or(0.0), shift as i32)
    };
    let (n, ne) = mantissa(numerator);
    let (d, de) = mantissa(denominator);
    let exponent = ne - de;
    let scale = exponent.clamp(-1022, 1023);
    (n / d * 2.0_f64.powi(exponent - scale)) * 2.0_f64.powi(scale)
}

// Clip in the segment parameter, preserving exact ordering at shared edges.
fn segment_interval(vertices: [Point2; 3], a: Point2, b: Point2) -> Option<[SegmentParameter; 2]> {
    let (mut lo, mut hi) = (SegmentParameter::endpoint(0), SegmentParameter::endpoint(1));
    for i in 0..3 {
        let x = vertices[i];
        let y = vertices[(i + 1) % 3];
        match (orient2d_sign(x, y, a) < 0, orient2d_sign(x, y, b) < 0) {
            (true, true) => return None,
            (true, false) => {
                let crossing = SegmentParameter::crossing(x, y, a, b);
                if crossing.cmp(&lo).is_gt() {
                    lo = crossing;
                }
            }
            (false, true) => {
                let crossing = SegmentParameter::crossing(x, y, a, b);
                if crossing.cmp(&hi).is_lt() {
                    hi = crossing;
                }
            }
            (false, false) => {}
        }
    }
    lo.cmp(&hi).is_lt().then_some([lo, hi])
}

/// Compute peak line voltage V = -integral_a^b E · dl.
///
/// Split at segment-triangle intersections and use Gauss-Legendre quadrature
/// on each piece. A segment on a shared edge uses one tangential trace.
pub fn line_voltage(
    p: &ModeProblem<'_>,
    set: &ModeSet,
    mode: usize,
    a: Point2,
    b: Point2,
) -> Result<C64> {
    let mode = checked_mode(set, mode)?;
    let d = delta(a, b);
    if a.into_iter().chain(b).chain(d).any(|x| !x.is_finite()) {
        return Err(invalid(
            "line voltage endpoints and displacement must be finite",
        ));
    }
    let mut intervals = Vec::new();
    for t in 0..p.mesh.tris.len() {
        let element = Element::new(p.mesh, t)?;
        if let Some([lo, hi]) = segment_interval(element.affine.vertices, a, b) {
            intervals.push((lo, hi, t, element));
        }
    }
    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
    let rule = seg_rule(degree(p))?;
    let mut covered = SegmentParameter::endpoint(0);
    let mut voltage = ZERO;
    for (lo, hi, t, element) in intervals {
        if !hi.cmp(&covered).is_gt() {
            continue;
        }
        if lo.cmp(&covered).is_gt() {
            return Err(FemError::Geometry(
                "voltage segment leaves the cross-section".into(),
            ));
        }
        let length = covered.length_to(&hi);
        let start = covered.value();
        let affine = element.affine;
        let mut fields = FieldElement::new(p, set, mode, t, element)?;
        for (&[_, t], &weight) in rule.points.iter().zip(&rule.weights) {
            let fraction = t.mul_add(length, start);
            let point = [d[0].mul_add(fraction, a[0]), d[1].mul_add(fraction, a[1])];
            let (e, _) = fields.fields(affine.lambda_at(point))?;
            voltage -= (e[0] * d[0] + e[1] * d[1]) * (length * weight);
        }
        covered = hi;
    }
    if covered.cmp(&SegmentParameter::endpoint(1)).is_lt() {
        return Err(FemError::Geometry(
            "voltage segment leaves the cross-section".into(),
        ));
    }
    finite(voltage, "line voltage")
}

/// Compute the peak-phasor power-current impedance Z = 2 P / |I|^2.
///
/// P includes the factor of one half in complex power and I is the peak
/// counter-clockwise contour current.
pub fn z_power_current(
    p: &ModeProblem<'_>,
    set: &ModeSet,
    mode: usize,
    contour: &[u32],
) -> Result<C64> {
    let power = mode_power(p, set, mode)?;
    if power.re <= 0.0 {
        return Err(FemError::Refused("nonpositive_incident_power".into()));
    }
    let current = contour_current(p, set, mode, contour)?.norm();
    if current == 0.0 || !current.is_finite() {
        return Err(FemError::Refused(
            "power-current impedance needs nonzero finite current".into(),
        ));
    }
    finite((power / current) / current * 2.0, "power-current impedance")
}

/// Choose the sign so Re V > 0 on the peak-phasor reference line.
///
/// Both coefficient fields receive the same sign. Complex power is invariant.
pub fn polarity_by_voltage(
    p: &ModeProblem<'_>,
    set: &mut ModeSet,
    mode: usize,
    a: Point2,
    b: Point2,
) -> Result<()> {
    let voltage = line_voltage(p, set, mode, a, b)?;
    if voltage.re == 0.0 {
        return Err(FemError::Refused(
            "voltage polarity needs nonzero real line voltage".into(),
        ));
    }
    if voltage.re < 0.0 {
        let mode = &mut set.modes[mode];
        for v in mode.u.iter_mut().chain(&mut mode.p) {
            *v = -*v;
        }
    }
    Ok(())
}
