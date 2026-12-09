//! Original region exclusion, radiated E/H and outgoing far-field amplitudes.
//! These operators consume response-bound coefficients; they do not solve or
//! qualify a mesh. Invalid material/interface samples remain explicitly masked.
use super::{C, Error, Result, Vec3, basis::Basis, math::*, operator, quadrature};
use serde::Serialize;
const MAX_POINTS: usize = 200_000;
fn check_cancel(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        return Err(Error {
            code: "cancelled",
            message: "Surface field evaluation cancelled".into(),
        });
    }
    Ok(())
}
fn points_checked(points: &[Vec3]) -> Result<()> {
    if points.len() > MAX_POINTS || points.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::domain(
            "Surface observations require at most 200000 finite physical points",
        ));
    }
    Ok(())
}
fn cross_c(a: [C; 3], b: [C; 3]) -> [C; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[derive(Debug, Serialize)]
pub struct Classification {
    pub valid: Vec<bool>,
    pub reasons: Vec<&'static str>,
}
pub fn classify(
    basis: &Basis,
    points: &[Vec3],
    exclusion: f64,
    closed: bool,
    cancel: &dyn Fn() -> bool,
) -> Result<Classification> {
    points_checked(points)?;
    if !exclusion.is_finite() || exclusion < 0. || basis.triangles.is_empty() {
        return Err(Error::domain(
            "Surface exclusion distance or closed interface is invalid",
        ));
    }
    let mut valid = Vec::with_capacity(points.len());
    let mut reasons = Vec::with_capacity(points.len());
    for &point in points {
        check_cancel(cancel)?;
        let mut distance = f64::INFINITY;
        let mut angle = 0.;
        for (t, triangle) in basis.triangle_vertices_m.iter().enumerate() {
            if t % 192 == 0 {
                check_cancel(cancel)?;
            }
            let e0 = sub(triangle[1], triangle[0]);
            let e1 = sub(triangle[2], triangle[0]);
            let aa = dot(e0, e0);
            let ab = dot(e0, e1);
            let bb = dot(e1, e1);
            let v = sub(point, triangle[0]);
            let av = dot(v, e0);
            let bv = dot(v, e1);
            let determinant = aa * bb - ab * ab;
            let s = (bb * av - ab * bv) / determinant;
            let u = (aa * bv - ab * av) / determinant;
            if s >= 0. && u >= 0. && s + u <= 1. {
                distance = distance.min(dot(v, basis.normals[t]).abs());
            }
            for edge in 0..3 {
                let start = triangle[edge];
                let tangent = sub(triangle[(edge + 1) % 3], start);
                let fraction =
                    (dot(sub(point, start), tangent) / dot(tangent, tangent)).clamp(0., 1.);
                distance = distance.min(norm(sub(sub(point, start), scale(tangent, fraction))));
            }
            if closed {
                let a = sub(triangle[0], point);
                let b = sub(triangle[1], point);
                let c = sub(triangle[2], point);
                let ra = norm(a);
                let rb = norm(b);
                let rc = norm(c);
                let numerator = dot(a, cross(b, c));
                let denominator = ra * rb * rc + dot(a, b) * rc + dot(b, c) * ra + dot(c, a) * rb;
                angle += 2. * numerator.atan2(denominator);
            }
        }
        let reason = if distance <= exclusion {
            "on_interface"
        } else if closed && angle.abs() > 2. * std::f64::consts::PI {
            "inside_material"
        } else {
            "valid"
        };
        valid.push(reason == "valid");
        reasons.push(reason);
    }
    Ok(Classification { valid, reasons })
}
#[derive(Debug, Serialize)]
pub struct Fields {
    pub electric_v_m: Vec<[C; 3]>,
    pub magnetic_a_m: Vec<[C; 3]>,
}
/// Original fixed blocks (24 observations, 192 source triangles) bound working
/// memory independently of the observation raster and complete mesh sizes.
#[allow(clippy::too_many_arguments)]
pub fn evaluate(
    basis: &Basis,
    electric: &[C],
    magnetic: &[C],
    points: &[Vec3],
    frequency: f64,
    epsilon_r: C,
    order: usize,
    valid: Option<&[bool]>,
    cancel: &dyn Fn() -> bool,
) -> Result<Fields> {
    points_checked(points)?;
    if !frequency.is_finite()
        || frequency <= 0.
        || !epsilon_r.finite()
        || epsilon_r.0 <= 0.
        || epsilon_r.1 > 0.
        || !(2..=32).contains(&order)
        || valid.is_some_and(|v| v.len() != points.len())
    {
        return Err(Error::domain(
            "Surface field frequency, passive medium, quadrature or mask invalid",
        ));
    }
    let (ae, ve) = basis.affine_current(electric)?;
    let (am, vm) = basis.affine_current(magnetic)?;
    let omega = 2. * std::f64::consts::PI * frequency;
    let epsilon = epsilon_r * operator::EPS0;
    let k = operator::sqrt(epsilon * operator::MU0) * omega;
    let nan = [C(f64::NAN, f64::NAN); 3];
    let mut output = Fields {
        electric_v_m: vec![nan; points.len()],
        magnetic_a_m: vec![nan; points.len()],
    };
    let ids: Vec<usize> = (0..points.len())
        .filter(|&i| valid.is_none_or(|v| v[i]))
        .collect();
    for chunk in ids.chunks(24) {
        check_cancel(cancel)?;
        let p: Vec<Vec3> = chunk.iter().map(|&i| points[i]).collect();
        let mut e = vec![[C::ZERO; 3]; p.len()];
        let mut h = e.clone();
        for start in (0..basis.triangles.len()).step_by(192) {
            check_cancel(cancel)?;
            let end = (start + 192).min(basis.triangles.len());
            let integrals = quadrature::radiation_integrals(
                &p,
                &basis.triangle_vertices_m[start..end],
                k,
                order,
            )?;
            for (i, point) in p.iter().enumerate() {
                let mut tj = [C::ZERO; 3];
                let mut tm = tj;
                let mut kj = tj;
                let mut km = tj;
                for t in start..end {
                    let index = i * (end - start) + t - start;
                    let scalar = integrals.scalar[index];
                    let moment = integrals.moment[index];
                    let gradient = integrals.gradient[index];
                    let jc = std::array::from_fn(|j| ae[t] * point[j] + ve[t][j]);
                    let mc = std::array::from_fn(|j| am[t] * point[j] + vm[t][j]);
                    let cj = cross_c(gradient, jc);
                    let cm = cross_c(gradient, mc);
                    for j in 0..3 {
                        tj[j] = tj[j]
                            + moment[j] * ae[t]
                            + scalar * ve[t][j]
                            + gradient[j] * ae[t] * 2. / (k * k);
                        tm[j] = tm[j]
                            + moment[j] * am[t]
                            + scalar * vm[t][j]
                            + gradient[j] * am[t] * 2. / (k * k);
                        kj[j] = kj[j] + cj[j];
                        km[j] = km[j] + cm[j];
                    }
                }
                for j in 0..3 {
                    e[i][j] = e[i][j] - C::J * (omega * operator::MU0) * tj[j] - km[j];
                    h[i][j] = h[i][j] + kj[j] - C::J * omega * epsilon * tm[j];
                }
            }
        }
        for (i, &id) in chunk.iter().enumerate() {
            if e[i].iter().chain(&h[i]).any(|x| !x.finite()) {
                return Err(Error::numerical("Nonfinite valid surface field"));
            }
            output.electric_v_m[id] = e[i];
            output.magnetic_a_m[id] = h[i];
        }
    }
    Ok(output)
}
pub fn far(
    basis: &Basis,
    electric: &[C],
    magnetic: &[C],
    directions: &[Vec3],
    frequency: f64,
    order: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<[C; 3]>> {
    points_checked(directions)?;
    // Matches the original NumPy allclose(norm, 1, atol=1e-12) predicate,
    // including its default relative tolerance; directions are never normalized.
    if !frequency.is_finite()
        || frequency <= 0.
        || !(2..=32).contains(&order)
        || directions
            .iter()
            .any(|d| (norm(*d) - 1.).abs() > 1e-5 + 1e-12)
    {
        return Err(Error::domain(
            "Surface far-field directions, frequency or quadrature invalid",
        ));
    }
    let (ae, ve) = basis.affine_current(electric)?;
    let (am, vm) = basis.affine_current(magnetic)?;
    let omega = 2. * std::f64::consts::PI * frequency;
    let k = omega / operator::C0;
    let mut result = vec![[C::ZERO; 3]; directions.len()];
    let block = 192.min((16 * 1024 * 1024 / (16 * order * order * 64)).max(1));
    for start in (0..basis.triangles.len()).step_by(block) {
        check_cancel(cancel)?;
        let end = (start + block).min(basis.triangles.len());
        let (points, weights) =
            quadrature::triangle_samples(&basis.triangle_vertices_m[start..end], order)?;
        for (offset, chunk) in directions.chunks(64).enumerate() {
            check_cancel(cancel)?;
            for (di, &direction) in chunk.iter().enumerate() {
                let mut je = [C::ZERO; 3];
                let mut me = je;
                for t in start..end {
                    for (point, &weight) in points[t - start].iter().zip(&weights[t - start]) {
                        let phase = C::cis(k * dot(direction, *point)) * weight;
                        for j in 0..3 {
                            je[j] = je[j] + phase * (ae[t] * point[j] + ve[t][j]);
                            me[j] = me[j] + phase * (am[t] * point[j] + vm[t][j]);
                        }
                    }
                }
                let parallel = je[0] * direction[0] + je[1] * direction[1] + je[2] * direction[2];
                let dm = cross_c(direction.map(|x| C(x, 0.)), me);
                for j in 0..3 {
                    let transverse = je[j] - parallel * direction[j];
                    result[offset * 64 + di][j] = result[offset * 64 + di][j]
                        + (-C::J * (omega * operator::MU0) * transverse + C::J * k * dm[j])
                            / (4. * std::f64::consts::PI);
                }
            }
        }
    }
    if result.iter().flatten().any(|x| !x.finite()) {
        return Err(Error::numerical("Nonfinite surface far field"));
    }
    Ok(result)
}
#[derive(Debug, Serialize)]
pub struct Pattern {
    pub directions: Vec<Vec3>,
    pub solid_angle_weights_sr: Vec<f64>,
    pub electric_far_v: Vec<[C; 3]>,
    pub eta_ohm: f64,
    pub angular_order: usize,
    pub source_quadrature_order: usize,
    pub radiated_power_w: f64,
}
pub fn pattern(
    basis: &Basis,
    electric: &[C],
    magnetic: &[C],
    frequency: f64,
    angular_order: usize,
    source_order: usize,
    cancel: &dyn Fn() -> bool,
) -> Result<Pattern> {
    if !(2..=64).contains(&angular_order) {
        return Err(Error::domain(
            "Radiation angular order must be 2 through 64",
        ));
    }
    let (x, w) = crate::flexible_wire::gauss_rule(angular_order)
        .map_err(|e| Error::numerical(e.to_string()))?;
    let mut directions = Vec::with_capacity(2 * angular_order * angular_order);
    let mut weights = Vec::with_capacity(directions.capacity());
    for (&x, &weight) in x.iter().zip(&w) {
        let z = 2. * x - 1.;
        let radius = (1. - z * z).sqrt();
        for i in 0..2 * angular_order {
            let phi = std::f64::consts::PI * i as f64 / angular_order as f64;
            directions.push([radius * phi.cos(), radius * phi.sin(), z]);
            weights.push(2. * weight * std::f64::consts::PI / angular_order as f64);
        }
    }
    let electric_far_v = far(
        basis,
        electric,
        magnetic,
        &directions,
        frequency,
        source_order,
        cancel,
    )?;
    let eta = (operator::MU0 / operator::EPS0).sqrt();
    let power = electric_far_v
        .iter()
        .zip(&weights)
        .map(|(f, &w)| w * f.iter().map(|x| x.abs().powi(2)).sum::<f64>())
        .sum::<f64>()
        / (2. * eta);
    if !power.is_finite() || power < 0. {
        return Err(Error::numerical("Nonfinite radiation power"));
    }
    Ok(Pattern {
        directions,
        solid_angle_weights_sr: weights,
        electric_far_v,
        eta_ohm: eta,
        angular_order,
        source_quadrature_order: source_order,
        radiated_power_w: power,
    })
}
