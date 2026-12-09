//! Exact static singularity extraction plus the original outgoing remainder.
//! No softened distance or fabricated diagonal is admitted.
use super::{C, Error, Result, Triangle, Vec3, math::*};
pub const KERNEL_REVISION: &str = "static_extraction_direct_far_64diam_v2";
const MAX_PAIRS: usize = 1_000_000;

pub fn triangle_rule(order: usize) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    if !(2..=32).contains(&order) {
        return Err(Error::domain(
            "Triangle quadrature order must be 2 through 32",
        ));
    }
    let (x, w) =
        crate::flexible_wire::gauss_rule(order).map_err(|e| Error::numerical(e.to_string()))?;
    let mut barycentric = Vec::with_capacity(order * order);
    let mut weights = Vec::with_capacity(order * order);
    for (i, &u) in x.iter().enumerate() {
        for (j, &v) in x.iter().enumerate() {
            barycentric.push([1. - u - (1. - u) * v, u, (1. - u) * v]);
            weights.push(w[i] * w[j] * (1. - u));
        }
    }
    Ok((barycentric, weights))
}
pub fn triangle_geometry(triangles: &[Triangle]) -> Result<(Vec<f64>, Vec<Vec3>)> {
    let mut areas = Vec::with_capacity(triangles.len());
    let mut normals = Vec::with_capacity(triangles.len());
    if triangles.len() > 800_000 {
        return Err(Error::domain(
            "Triangle geometry exceeds bounded mesh policy",
        ));
    }
    for triangle in triangles {
        if triangle.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::domain("Triangles must contain finite coordinates"));
        }
        let n = cross(sub(triangle[1], triangle[0]), sub(triangle[2], triangle[0]));
        let twice = norm(n);
        if !twice.is_finite() || twice <= 0. {
            return Err(Error::domain("Zero-area or nonfinite source triangle"));
        }
        areas.push(twice / 2.);
        normals.push(scale(n, 1. / twice));
    }
    Ok((areas, normals))
}
pub type TriangleSamples = (Vec<Vec<Vec3>>, Vec<Vec<f64>>);
pub fn triangle_samples(triangles: &[Triangle], order: usize) -> Result<TriangleSamples> {
    let (b, w) = triangle_rule(order)?;
    if triangles
        .len()
        .checked_mul(b.len())
        .is_none_or(|n| n > 4_000_000)
    {
        return Err(Error::domain(
            "Triangle samples exceed four-million-node allocation",
        ));
    }
    let (areas, _) = triangle_geometry(triangles)?;
    let mut points = Vec::with_capacity(triangles.len());
    let mut weights = Vec::with_capacity(triangles.len());
    for (triangle, area) in triangles.iter().zip(areas) {
        points.push(
            b.iter()
                .map(|b| {
                    std::array::from_fn(|j| {
                        b[0] * triangle[0][j] + b[1] * triangle[1][j] + b[2] * triangle[2][j]
                    })
                })
                .collect(),
        );
        weights.push(w.iter().map(|v| 2. * area * v).collect());
    }
    Ok((points, weights))
}
pub struct Integrals {
    pub point_count: usize,
    pub triangle_count: usize,
    pub scalar: Vec<C>,
    pub moment: Vec<[C; 3]>,
    pub gradient: Vec<[C; 3]>,
}
fn finite(r: &Integrals) -> Result<()> {
    if r.scalar
        .iter()
        .chain(r.moment.iter().flatten())
        .chain(r.gradient.iter().flatten())
        .any(|v| !v.finite())
    {
        return Err(Error::numerical("Triangle radiation integral is nonfinite"));
    }
    Ok(())
}
pub fn static_triangle_integrals(points: &[Vec3], triangles: &[Triangle]) -> Result<Integrals> {
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::domain(
            "Observations must contain finite physical coordinates",
        ));
    }
    let count = points
        .len()
        .checked_mul(triangles.len())
        .filter(|v| *v <= MAX_PAIRS)
        .ok_or_else(|| Error::domain("Triangle integration exceeds one-million-pair allocation"))?;
    let (areas, normals) = triangle_geometry(triangles)?;
    let mut out = Integrals {
        point_count: points.len(),
        triangle_count: triangles.len(),
        scalar: Vec::with_capacity(count),
        moment: Vec::with_capacity(count),
        gradient: Vec::with_capacity(count),
    };
    for point in points {
        for (t, triangle) in triangles.iter().enumerate() {
            let normal = normals[t];
            let mut d = dot(sub(*point, triangle[0]), normal);
            if d.abs() <= 2e-12 * (2. * areas[t]).sqrt() {
                d = 0.;
            }
            let projection = sub(*point, scale(normal, d));
            let vectors = triangle.map(|p| sub(p, *point));
            let radius = vectors.map(norm);
            let determinant = dot(vectors[0], cross(vectors[1], vectors[2]));
            let mut denominator = radius[0] * radius[1] * radius[2];
            denominator += dot(vectors[0], vectors[1]) * radius[2];
            denominator += dot(vectors[1], vectors[2]) * radius[0];
            denominator += dot(vectors[2], vectors[0]) * radius[1];
            let omega = if d == 0. {
                0.
            } else {
                -2. * determinant.atan2(denominator)
            };
            let mut scalar = -d * omega;
            let mut gradient = scale(normal, -omega);
            let mut relative = [0.; 3];
            for edge in 0..3 {
                let start = triangle[edge];
                let edge_vector = sub(triangle[(edge + 1) % 3], start);
                let length = norm(edge_vector);
                let tangent = scale(edge_vector, 1. / length);
                let outward = cross(tangent, normal);
                let relative_start = sub(start, projection);
                let p = dot(relative_start, outward);
                let s0 = dot(relative_start, tangent);
                let s1 = s0 + length;
                let a2 = p * p + d * d;
                let a = a2.sqrt();
                if a == 0. && s0 <= 0. && s1 >= 0. {
                    return Err(Error::domain(
                        "Observation on an ideal triangle edge requires exclusion or a limiting trace",
                    ));
                }
                let line = if a > 0. {
                    (s1 / a).asinh() - (s0 / a).asinh()
                } else {
                    (s1 / s0).abs().ln().abs()
                };
                let r0 = (s0 * s0 + a2).sqrt();
                let r1 = (s1 * s1 + a2).sqrt();
                let line_radius = 0.5 * (s1 * r1 - s0 * r0 + a2 * line);
                scalar += p * line;
                gradient = sub(gradient, scale(outward, line));
                relative = add(relative, scale(outward, line_radius));
            }
            out.scalar.push(C(scalar, 0.));
            out.moment
                .push(add(scale(projection, scalar), relative).map(|v| C(v, 0.)));
            out.gradient.push(gradient.map(|v| C(v, 0.)));
        }
    }
    finite(&out)?;
    Ok(out)
}
fn exp(z: C) -> C {
    C::cis(z.1) * z.0.exp()
}
fn expm1(z: C) -> C {
    // Preserve the small real remainder without subtracting two near-unit values.
    C(
        z.0.exp_m1() * z.1.cos() - 2. * (z.1 / 2.).sin().powi(2),
        z.0.exp() * z.1.sin(),
    )
}
pub fn radiation_integrals(
    points: &[Vec3],
    triangles: &[Triangle],
    k: C,
    order: usize,
) -> Result<Integrals> {
    if !k.finite() || k.0 < 0. || k.1 > 0. {
        return Err(Error::domain(
            "Wavenumber must use the passive outgoing branch",
        ));
    }
    let mut out = static_triangle_integrals(points, triangles)?;
    let (sources, weights) = triangle_samples(triangles, order)?;
    for (p, point) in points.iter().enumerate() {
        for (t, triangle) in triangles.iter().enumerate() {
            let i = p * triangles.len() + t;
            let diameter = (0..3)
                .flat_map(|a| (0..3).map(move |b| norm(sub(triangle[a], triangle[b]))))
                .fold(0., f64::max);
            let far = norm(sub(*point, triangle[0])) > 64. * diameter;
            if far {
                out.scalar[i] = C::ZERO;
                out.moment[i] = [C::ZERO; 3];
                out.gradient[i] = [C::ZERO; 3];
            }
            for (source, weight) in sources[t].iter().zip(&weights[t]) {
                let delta = sub(*point, *source);
                let radius = norm(delta);
                let z = -C::J * k * radius;
                let remainder = if far {
                    exp(z) / radius
                } else if radius > 0. {
                    expm1(z) / radius
                } else {
                    -C::J * k
                };
                let weighted = remainder * *weight;
                out.scalar[i] = out.scalar[i] + weighted;
                for (j, coordinate) in source.iter().enumerate() {
                    out.moment[i][j] = out.moment[i][j] + weighted * *coordinate;
                }
                let numerator = if z.abs() < 1e-3 {
                    -z * z
                        * (C(0.5, 0.)
                            + z * (C(1. / 3., 0.)
                                + z * (C(1. / 8., 0.) + z * (C(1. / 30., 0.) + z / 144.))))
                } else {
                    expm1(z) - z * exp(z)
                };
                let radial = if far {
                    -exp(z) * (C(1., 0.) - z) / radius.powi(3)
                } else if radius > 0. {
                    -numerator / radius.powi(3)
                } else {
                    C::ZERO
                };
                for (j, coordinate) in delta.iter().enumerate() {
                    out.gradient[i][j] = out.gradient[i][j] + radial * *weight * *coordinate;
                }
            }
        }
    }
    let factor = 1. / (4. * std::f64::consts::PI);
    for v in &mut out.scalar {
        *v = *v * factor;
    }
    for v in out.moment.iter_mut().chain(&mut out.gradient).flatten() {
        *v = *v * factor;
    }
    finite(&out)?;
    Ok(out)
}
pub fn subdivide_triangle([a, b, c]: Triangle) -> [Triangle; 4] {
    let ab = scale(add(a, b), 0.5);
    let bc = scale(add(b, c), 0.5);
    let ca = scale(add(c, a), 0.5);
    [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
}
struct Adaptive<'a> {
    source: Triangle,
    k: C,
    order: usize,
    rtol: f64,
    max_depth: usize,
    cancelled: &'a dyn Fn() -> bool,
}
impl Adaptive<'_> {
    fn integral(&self, triangle: Triangle) -> Result<C> {
        if (self.cancelled)() {
            return Err(Error {
                code: "cancelled",
                message: "Triangle-pair integration cancelled".into(),
            });
        }
        let (points, weights) = triangle_samples(&[triangle], self.order)?;
        let values = radiation_integrals(&points[0], &[self.source], self.k, self.order)?;
        Ok(weights[0]
            .iter()
            .zip(values.scalar)
            .fold(C::ZERO, |sum, (w, v)| sum + v * *w))
    }
    fn recurse(&self, triangle: Triangle, parent: C, floor: f64, depth: usize) -> Result<(C, f64)> {
        let children = subdivide_triangle(triangle);
        let values: Vec<C> = children
            .iter()
            .map(|t| self.integral(*t))
            .collect::<Result<_>>()?;
        let total = values.iter().fold(C::ZERO, |a, b| a + *b);
        let error = (total - parent).abs();
        if error <= floor + self.rtol * total.abs() {
            return Ok((total, error));
        }
        if depth >= self.max_depth {
            return Err(Error::numerical(
                "Triangle-pair quadrature reached subdivision limit before convergence",
            ));
        }
        let mut sum = C::ZERO;
        let mut estimate = 0.;
        for (child, value) in children.into_iter().zip(values) {
            let (v, e) = self.recurse(child, value, floor / 4., depth + 1)?;
            sum = sum + v;
            estimate += e;
        }
        Ok((sum, estimate))
    }
}
#[allow(clippy::too_many_arguments)] // Mirrors the original bounded scalar-pair contract.
pub fn adaptive_scalar_pair(
    test: Triangle,
    source: Triangle,
    k: C,
    order: usize,
    rtol: f64,
    atol: f64,
    max_depth: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<(C, f64)> {
    if !rtol.is_finite()
        || rtol <= 0.
        || rtol >= 1.
        || !atol.is_finite()
        || atol < 0.
        || max_depth > 8
    {
        return Err(Error::domain(
            "Triangle-pair tolerance/depth exceeds bounded policy",
        ));
    }
    let a = Adaptive {
        source,
        k,
        order,
        rtol,
        max_depth,
        cancelled,
    };
    let value = a.integral(test)?;
    a.recurse(test, value, atol, 0)
}
