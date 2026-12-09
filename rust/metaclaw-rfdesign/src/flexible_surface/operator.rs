//! Original independent-region dense Galerkin reference. Adaptive/compressed
//! execution is a separate owner and is never silently replaced by this path.
use super::{C, Error, Result, Vec3, basis::Basis, compile::Discretization, math::*, quadrature};
use serde::Serialize;
pub const C0: f64 = 299792458.;
pub const MU0: f64 = 4e-7 * std::f64::consts::PI;
pub const EPS0: f64 = 1. / (MU0 * C0 * C0);
pub(crate) fn sqrt(z: C) -> C {
    let r = z.abs();
    let a = ((r + z.0) / 2.).max(0.).sqrt();
    let b = ((r - z.0) / 2.).max(0.).sqrt();
    C(a, if z.1 < 0. { -b } else { b })
}
fn cross_complex(a: [C; 3], b: Vec3) -> [C; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub struct Local {
    pub source_count: usize,
    pub electric: Vec<C>,
    pub magnetic: Vec<C>,
    pub curl: Vec<C>,
}
pub fn local(
    basis: &Basis,
    test: usize,
    sources: &[usize],
    frequency: f64,
    epsilon_r: C,
    order: usize,
) -> Result<Local> {
    if test >= basis.triangles.len() {
        return Err(Error::domain("Test triangle index outside basis"));
    }
    let (points, weights) =
        quadrature::triangle_samples(&[basis.triangle_vertices_m[test]], order)?;
    local_samples(
        basis,
        test,
        sources,
        frequency,
        epsilon_r,
        order,
        &points[0],
        &weights[0],
    )
}
/// Same original local reaction with an independently selected outer panel rule.
#[allow(clippy::too_many_arguments)]
pub fn local_samples(
    basis: &Basis,
    test: usize,
    sources: &[usize],
    frequency: f64,
    epsilon_r: C,
    order: usize,
    points: &[Vec3],
    weights: &[f64],
) -> Result<Local> {
    if test >= basis.triangles.len()
        || sources.iter().any(|i| *i >= basis.triangles.len())
        || sources.len() > 192
        || !frequency.is_finite()
        || frequency <= 0.
        || !epsilon_r.finite()
        || epsilon_r.0 <= 0.
        || epsilon_r.1 > 0.
        || points.is_empty()
        || points.len() > 32 * 32
        || points.len() != weights.len()
        || points.iter().flatten().any(|v| !v.is_finite())
        || weights.iter().any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(Error::domain(
            "Region local physical inputs or bounded source block invalid",
        ));
    }
    let omega = 2. * std::f64::consts::PI * frequency;
    let epsilon = epsilon_r * EPS0;
    let k = sqrt(epsilon * MU0) * omega;
    let triangles: Vec<_> = sources
        .iter()
        .map(|i| basis.triangle_vertices_m[*i])
        .collect();
    let integrals = quadrature::radiation_integrals(points, &triangles, k, order)?;
    let n = sources.len();
    let mut out = Local {
        source_count: n,
        electric: vec![C::ZERO; 9 * n],
        magnetic: vec![C::ZERO; 9 * n],
        curl: vec![C::ZERO; 9 * n],
    };
    for (s, &source) in sources.iter().enumerate() {
        let mut scalar = C::ZERO;
        for (q, w) in weights.iter().enumerate() {
            scalar = scalar + integrals.scalar[q * n + s] * *w;
        }
        for a in 0..3 {
            for b in 0..3 {
                let test_factor = basis.triangle_signs[test][a] / (2. * basis.areas_m2[test]);
                let source_factor = basis.triangle_signs[source][b] / (2. * basis.areas_m2[source]);
                let mut v = C::ZERO;
                let mut curl = C::ZERO;
                for (q, p) in points.iter().enumerate() {
                    let test_basis =
                        scale(sub(*p, basis.triangle_vertices_m[test][a]), test_factor);
                    let potential: [C; 3] = std::array::from_fn(|j| {
                        (integrals.moment[q * n + s][j]
                            - integrals.scalar[q * n + s] * basis.triangle_vertices_m[source][b][j])
                            * source_factor
                    });
                    let curl_source = cross_complex(
                        integrals.gradient[q * n + s],
                        sub(*p, basis.triangle_vertices_m[source][b]),
                    )
                    .map(|v| v * source_factor);
                    for j in 0..3 {
                        v = v + potential[j] * (test_basis[j] * weights[q]);
                        curl = curl + curl_source[j] * (test_basis[j] * weights[q]);
                    }
                }
                let d = scalar
                    * (basis.triangle_signs[test][a] / basis.areas_m2[test])
                    * (basis.triangle_signs[source][b] / basis.areas_m2[source]);
                let index = a * n * 3 + s * 3 + b;
                out.electric[index] = C::J * (omega * MU0) * v + d / (C::J * omega * epsilon);
                out.magnetic[index] = C::J * omega * epsilon * v + d / (C::J * (omega * MU0));
                out.curl[index] = curl;
            }
        }
    }
    if out
        .electric
        .iter()
        .chain(&out.magnetic)
        .chain(&out.curl)
        .any(|v| !v.finite())
    {
        return Err(Error::numerical("Nonfinite Galerkin region reaction"));
    }
    Ok(out)
}
#[derive(Clone, Debug, Serialize)]
pub struct Region {
    pub count: usize,
    pub electric: Vec<C>,
    pub magnetic: Vec<C>,
    pub curl: Vec<C>,
}
pub fn region(
    basis: &Basis,
    frequency: f64,
    epsilon: C,
    order: usize,
    maximum_bytes: usize,
    cancelled: &dyn Fn() -> bool,
) -> Result<Region> {
    let n = basis.count();
    let count = n
        .checked_mul(n)
        .ok_or_else(|| Error::domain("Dense region dimensions overflow"))?;
    if count.checked_mul(48).is_none_or(|v| v > maximum_bytes) || maximum_bytes > 512 * 1024 * 1024
    {
        return Err(Error::domain(
            "Dense region exceeds declared memory policy (maximum512MiB)",
        ));
    }
    let mut out = Region {
        count: n,
        electric: vec![C::ZERO; count],
        magnetic: vec![C::ZERO; count],
        curl: vec![C::ZERO; count],
    };
    for t in 0..basis.triangles.len() {
        for start in (0..basis.triangles.len()).step_by(192) {
            if cancelled() {
                return Err(Error {
                    code: "cancelled",
                    message: "Surface region assembly cancelled".into(),
                });
            }
            let sources: Vec<_> = (start..(start + 192).min(basis.triangles.len())).collect();
            let values = local(basis, t, &sources, frequency, epsilon, order)?;
            for (matrix, values) in [
                (&mut out.electric, values.electric),
                (&mut out.magnetic, values.magnetic),
                (&mut out.curl, values.curl),
            ] {
                for a in 0..3 {
                    let row = basis.triangle_basis[t][a];
                    if row < 0 {
                        continue;
                    }
                    for (s, source) in sources.iter().enumerate() {
                        for b in 0..3 {
                            let col = basis.triangle_basis[*source][b];
                            if col < 0 {
                                continue;
                            }
                            let index = row as usize * n + col as usize;
                            matrix[index] =
                                matrix[index] + values[a * sources.len() * 3 + s * 3 + b];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
#[derive(Clone, Debug, Serialize)]
pub struct Coupled {
    pub count: usize,
    pub values: Vec<C>,
    pub formulation: String,
}
pub fn coupled(
    d: &Discretization,
    exterior: &Region,
    interior: &Region,
    formulation: &str,
    maximum_bytes: usize,
) -> Result<Coupled> {
    let nd = d.basis.count();
    let nc = d.conductor_basis_indices.len();
    let n = nc + 2 * nd;
    if !["trace", "direct_sheet"].contains(&formulation)
        || exterior.count != nd
        || interior.count != nd
        || [exterior, interior].iter().any(|r| {
            r.electric.len() != nd * nd || r.magnetic.len() != nd * nd || r.curl.len() != nd * nd
        })
    {
        return Err(Error::domain(
            "Coupled region ownership/dimensions or formulation invalid",
        ));
    }
    let count = n
        .checked_mul(n)
        .filter(|v| v.checked_mul(16).is_some_and(|b| b <= maximum_bytes))
        .ok_or_else(|| Error::domain("Coupled matrix exceeds declared memory budget"))?;
    if maximum_bytes > 512 * 1024 * 1024 {
        return Err(Error::domain("Dense coupled memory policy exceeds512MiB"));
    }
    let mut a = vec![C::ZERO; count];
    let ec = nc;
    let mc = nc + nd;
    for (i, &ci) in d.conductor_basis_indices.iter().enumerate() {
        for (j, &cj) in d.conductor_basis_indices.iter().enumerate() {
            a[i * n + j] = exterior.electric[ci * nd + cj];
        }
        for j in 0..nd {
            a[i * n + ec + j] = exterior.electric[ci * nd + j];
            a[i * n + mc + j] = exterior.curl[ci * nd + j];
            a[(ec + j) * n + i] = exterior.electric[j * nd + ci];
            a[(mc + j) * n + i] = exterior.curl[j * nd + ci];
            if formulation == "direct_sheet" {
                a[(ec + j) * n + i] = a[(ec + j) * n + i] - interior.electric[j * nd + ci];
                a[(mc + j) * n + i] = a[(mc + j) * n + i] - interior.curl[j * nd + ci];
            }
        }
    }
    for ((row, col), value) in d
        .overlap
        .rows
        .iter()
        .zip(&d.overlap.columns)
        .zip(&d.overlap.data)
    {
        if let Some(i) = d.conductor_basis_indices.iter().position(|v| v == row) {
            a[i * n + mc + col] = a[i * n + mc + col] - C(*value / 2., 0.);
        }
        if formulation == "trace"
            && let Some(j) = d.conductor_basis_indices.iter().position(|v| v == col)
        {
            a[(mc + row) * n + j] = a[(mc + row) * n + j] + C(*value / 2., 0.);
        }
    }
    for i in 0..nd {
        for j in 0..nd {
            let index = i * nd + j;
            a[(ec + i) * n + ec + j] = exterior.electric[index] + interior.electric[index];
            a[(ec + i) * n + mc + j] = exterior.curl[index] + interior.curl[index];
            a[(mc + i) * n + ec + j] = exterior.curl[index] + interior.curl[index];
            a[(mc + i) * n + mc + j] = -exterior.magnetic[index] - interior.magnetic[index];
        }
    }
    if a.iter().any(|v| !v.finite()) {
        return Err(Error::numerical("Nonfinite coupled operator"));
    }
    Ok(Coupled {
        count: n,
        values: a,
        formulation: formulation.into(),
    })
}
