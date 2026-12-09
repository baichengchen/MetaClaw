//! Source-law-aligned planar skin diffusion with an exact bulk-resistance DC
//! completion. Nonzero lowband physical authority is deliberately not inferred.
use super::reduction::{SkinImpedance, SkinTerm, realize_skin_line_with_limits};
use super::{CoaxResponse, MU0, TAU, UniformCoax};
use crate::{Error, Result, coupling::PassiveStateSpace};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanarCoaxControls {
    pub spectral_terms: usize,
    pub projection_shifts_hz: Vec<f64>,
    pub sections: usize,
    pub minimum_hz: f64,
    pub maximum_hz: f64,
    pub plan_identity: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanarCoaxReduction {
    pub schema: String,
    pub model: PassiveStateSpace,
    pub geometry: UniformCoax,
    pub controls: PlanarCoaxControls,
    pub inner: SkinImpedance,
    pub outer: SkinImpedance,
    pub effective_thickness_m: [f64; 2],
    pub spectral_tail_bound_ohm_m: [f64; 2],
    pub native_coefficients_fitted: bool,
    pub physical_qualified: bool,
    pub domain_limitations: Vec<String>,
}

fn dimensions(g: &UniformCoax) -> [(f64, f64); 2] {
    [
        (
            std::f64::consts::PI * g.inner_radius_m.powi(2),
            TAU * g.inner_radius_m,
        ),
        (
            std::f64::consts::PI * (g.outer_radius_m.powi(2) - g.outer_bore_radius_m.powi(2)),
            TAU * g.outer_bore_radius_m,
        ),
    ]
}

/// Independent analytic slab response, evaluated by stable complex coth.
/// The effective thickness fixes exact bulk DC resistance; it is not a claim
/// of the finite cylinder's internal lowfrequency inductance.
pub fn planar_slab_impedance(
    area: f64,
    perimeter: f64,
    sigma: f64,
    frequency_hz: f64,
) -> Result<C> {
    if [area, perimeter, sigma]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        || !frequency_hz.is_finite()
        || frequency_hz < 0.
    {
        return Err(Error::InvalidInput(
            "positive SI planar slab dimensions and finite nonnegative frequency".into(),
        ));
    }
    if frequency_hz == 0. {
        return Ok(C::new(1. / (sigma * area), 0.));
    }
    let s = C::new(0., TAU * frequency_hz);
    let d = area / perimeter;
    let k = (s * MU0 * sigma).sqrt();
    let surface = (s * MU0 / sigma).sqrt();
    let q = (-2. * k * d).exp();
    let result = surface * (1. + q) / (1. - q) / perimeter;
    if !result.re.is_finite() || !result.im.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(result)
}
impl UniformCoax {
    pub fn planar_completion_response(&self, frequency_hz: f64) -> Result<CoaxResponse> {
        self.validate()?;
        let dim = dimensions(self);
        self.response_from_internal_impedances(
            frequency_hz,
            0,
            planar_slab_impedance(dim[0].0, dim[0].1, self.conductivity_s_m, frequency_hz)?,
            planar_slab_impedance(dim[1].0, dim[1].1, self.conductivity_s_m, frequency_hz)?,
        )
    }
}

fn projected_skin(
    area: f64,
    perimeter: f64,
    sigma: f64,
    c: &PlanarCoaxControls,
) -> Result<(SkinImpedance, f64)> {
    let d = area / perimeter;
    let rdc = 1. / (sigma * area);
    let pole0 = std::f64::consts::PI.powi(2) / (MU0 * sigma * d * d);
    let poles: Vec<_> = (1..=c.spectral_terms)
        .map(|n| pole0 * (n as f64).powi(2))
        .collect();
    let forcing = (2. * rdc).sqrt();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for &f in &c.projection_shifts_hz {
        let s = C::new(0., TAU * f);
        for imaginary in [false, true] {
            let mut v: Vec<_> = poles
                .iter()
                .map(|&p| {
                    let z = forcing / (s + p);
                    if imaginary { z.im } else { z.re }
                })
                .collect();
            let scale = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            if scale == 0. {
                return Err(Error::Singular);
            }
            for v in &mut v {
                *v /= scale;
            }
            for _ in 0..2 {
                for q in &basis {
                    let dot = v.iter().zip(q).map(|(a, b)| a * b).sum::<f64>();
                    for (a, b) in v.iter_mut().zip(q) {
                        *a -= dot * b;
                    }
                }
            }
            let norm = v.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                for v in &mut v {
                    *v /= norm;
                }
                basis.push(v);
            }
        }
    }
    if basis.len() < 2 {
        return Err(Error::Budget);
    }
    let n = basis.len();
    let matrix = DMatrix::from_fn(n, n, |i, j| {
        basis[i]
            .iter()
            .zip(&basis[j])
            .zip(&poles)
            .map(|((a, b), p)| a * b * p)
            .sum::<f64>()
    });
    let rhs = DVector::from_iterator(n, basis.iter().map(|v| v.iter().sum::<f64>() * forcing));
    let eigen = SymmetricEigen::new(matrix);
    let weights = eigen.eigenvectors.transpose() * rhs;
    let mut terms = Vec::new();
    for j in 0..n {
        let pole = eigen.eigenvalues[j];
        let resistance = weights[j] * weights[j];
        if !pole.is_finite() || pole <= 0. || !resistance.is_finite() || resistance < 0. {
            return Err(Error::InvalidInput(
                "positive projected planar diffusion spectrum".into(),
            ));
        }
        if resistance > 0. {
            terms.push(SkinTerm {
                resistance_ohm_m: resistance,
                pole_rad_s: pole,
            });
        }
    }
    terms.sort_by(|a, b| a.pole_rad_s.total_cmp(&b.pole_rad_s));
    let exact_inductance = MU0 * d / (3. * perimeter);
    let tail_inductance = exact_inductance - poles.iter().map(|p| 2. * rdc / p).sum::<f64>();
    if !tail_inductance.is_finite() || tail_inductance < 0. {
        return Err(Error::NonFinite);
    }
    // For omitted n>N, replacing s/(s+p) by s/p has error at most
    // |s|²/p²; integral_n>N n^-4 <= 1/(3N³).
    let tail_bound =
        2. * rdc * (TAU * c.maximum_hz / pole0).powi(2) / (3. * (c.spectral_terms as f64).powi(3));
    Ok((
        SkinImpedance {
            dc_ohm_m: rdc,
            instantaneous_inductance_h_m: tail_inductance,
            exact_dc_internal_inductance_h_m: exact_inductance,
            terms,
            iterations: 0,
        },
        tail_bound,
    ))
}

pub fn reduce_planar_coax(g: &UniformCoax, c: &PlanarCoaxControls) -> Result<PlanarCoaxReduction> {
    reduce_planar_coax_with_limits(g, c, &crate::coupling::CouplingResourceLimits::default())
}
pub fn reduce_planar_coax_with_limits(
    g: &UniformCoax,
    c: &PlanarCoaxControls,
    limits: &crate::coupling::CouplingResourceLimits,
) -> Result<PlanarCoaxReduction> {
    limits.validate()?;
    g.validate()?;
    if !(64..=32768).contains(&c.spectral_terms)
        || !(1..=8).contains(&c.sections)
        || !(2..=12).contains(&c.projection_shifts_hz.len())
        || c.plan_identity.trim().is_empty()
        || !c.minimum_hz.is_finite()
        || !c.maximum_hz.is_finite()
        || c.minimum_hz <= 0.
        || c.maximum_hz <= c.minimum_hz
        || c.projection_shifts_hz
            .iter()
            .any(|v| !v.is_finite() || *v < c.minimum_hz || *v > c.maximum_hz)
        || c.projection_shifts_hz.windows(2).any(|v| v[0] >= v[1])
    {
        return Err(Error::Budget);
    }
    let dim = dimensions(g);
    let (inner, ib) = projected_skin(dim[0].0, dim[0].1, g.conductivity_s_m, c)?;
    let (outer, ob) = projected_skin(dim[1].0, dim[1].1, g.conductivity_s_m, c)?;
    let mut model =
        realize_skin_line_with_limits(g, c.sections, c.maximum_hz, 16, &inner, &outer, limits)?;
    model.minimum_hz = c.minimum_hz;
    model.validate_with_limits(limits)?;
    Ok(PlanarCoaxReduction{schema:"metaclaw.uniform-coax-planar-completion/1".into(),model,geometry:g.clone(),controls:c.clone(),
        inner,outer,effective_thickness_m:[dim[0].0/dim[0].1,dim[1].0/dim[1].1],spectral_tail_bound_ohm_m:[ib,ob],
        native_coefficients_fitted:false,physical_qualified:false,
        domain_limitations:vec!["Exact bulk DC resistance and separately admitted planar-IBC RF band only; nonzero lowband not physically qualified".into(),
            "Internal cylinder lowfrequency inductance, arbitrary time/envelope/slowband admission and native mesh/device qualification are separate".into()]})
}
