//! Passive physical pi-line reduction. Skin impedances are fitted in ohm/m,
//! then connected in series with L and shunt C; no negative parallel-Y
//! residue is discarded and no arbitrary frequency-only termination is used.
use super::{MU0, TAU, UniformCoax, radial_impedance};
use crate::{Error, Result, coupling::PassiveStateSpace};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoaxReductionControls {
    #[serde(default)]
    pub method: CoaxReductionMethod,
    pub sections: usize,
    pub skin_poles_per_conductor: usize,
    pub training_frequencies_hz: Vec<f64>,
    pub minimum_pole_rad_s: f64,
    pub maximum_pole_rad_s: f64,
    pub maximum_iterations: usize,
    pub kkt_tolerance: f64,
    pub low_frequency_moment_weight: f64,
    pub maximum_hz: f64,
    pub radial_cells: usize,
    pub plan_identity: String,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoaxReductionMethod {
    #[default]
    PositiveNnls,
    DiffusionKrylov,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkinTerm {
    pub resistance_ohm_m: f64,
    pub pole_rad_s: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SkinImpedance {
    pub dc_ohm_m: f64,
    pub instantaneous_inductance_h_m: f64,
    pub exact_dc_internal_inductance_h_m: f64,
    pub terms: Vec<SkinTerm>,
    pub iterations: usize,
}
impl SkinImpedance {
    pub fn value(&self, f: f64) -> C {
        let s = C::new(0., TAU * f);
        C::new(self.dc_ohm_m, 0.)
            + s * self.instantaneous_inductance_h_m
            + self
                .terms
                .iter()
                .map(|t| t.resistance_ohm_m * s / (s + t.pole_rad_s))
                .sum::<C>()
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoaxReduction {
    pub schema: String,
    pub model: PassiveStateSpace,
    pub geometry: UniformCoax,
    pub controls: CoaxReductionControls,
    pub inner: SkinImpedance,
    pub outer: SkinImpedance,
    pub physical_qualified: bool,
}

fn nnls(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    maximum: usize,
    tolerance: f64,
) -> Result<(Vec<f64>, usize)> {
    let k = a.ncols();
    let mut x = DVector::zeros(k);
    let mut active = vec![false; k];
    let scales: Vec<f64> = (0..k).map(|j| a.column(j).norm()).collect();
    if scales.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err(Error::Singular);
    }
    let a = DMatrix::from_fn(a.nrows(), k, |i, j| a[(i, j)] / scales[j]);
    let mut count = 0;
    loop {
        let w = a.transpose() * (b - &a * &x);
        let next = (0..k)
            .filter(|&i| !active[i] && w[i] > tolerance)
            .max_by(|&i, &j| w[i].total_cmp(&w[j]));
        let Some(next) = next else { break };
        active[next] = true;
        loop {
            count += 1;
            if count > maximum {
                return Err(Error::NonConverged {
                    stage: "positive skin-impedance NNLS".into(),
                    residual: w.norm(),
                });
            }
            let indices: Vec<_> = (0..k).filter(|&i| active[i]).collect();
            let selected = DMatrix::from_fn(a.nrows(), indices.len(), |i, j| a[(i, indices[j])]);
            let zsmall = selected
                .svd(true, true)
                .solve(b, 1e-13)
                .map_err(|_| Error::Singular)?;
            let mut z = DVector::zeros(k);
            for (&i, &v) in indices.iter().zip(zsmall.iter()) {
                z[i] = v;
            }
            if indices.iter().all(|&i| z[i] > 0.) {
                x = z;
                break;
            }
            let alpha = indices
                .iter()
                .filter(|&&i| z[i] <= 0.)
                .map(|&i| x[i] / (x[i] - z[i]))
                .fold(1_f64, f64::min);
            x += alpha * (z - &x);
            for i in 0..k {
                if active[i] && x[i] <= 1e-14 * b.norm().max(1.) {
                    x[i] = 0.;
                    active[i] = false;
                }
            }
        }
    }
    let result: Vec<_> = x.iter().zip(scales).map(|(v, s)| v / s).collect();
    if result.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err(Error::NonFinite);
    }
    Ok((result, count))
}
fn skin(
    r0: f64,
    r1: f64,
    sigma: f64,
    inside: bool,
    c: &CoaxReductionControls,
) -> Result<SkinImpedance> {
    if matches!(c.method, CoaxReductionMethod::DiffusionKrylov) {
        return diffusion_skin(r0, r1, sigma, inside, c);
    }
    let rdc = 1. / (sigma * std::f64::consts::PI * (r1 * r1 - r0 * r0));
    let l0 = if !inside {
        MU0 / (8. * std::f64::consts::PI)
    } else {
        let d = r1 * r1 - r0 * r0;
        MU0 / (TAU * d * d)
            * (r1.powi(4) * (r1 / r0).ln() - r1 * r1 * d + (r1.powi(4) - r0.powi(4)) / 4.)
    };
    if !l0.is_finite() || l0 <= 0. {
        return Err(Error::NonFinite);
    }
    let poles: Vec<f64> = (0..c.skin_poles_per_conductor)
        .map(|i| {
            c.minimum_pole_rad_s
                * (c.maximum_pole_rad_s / c.minimum_pole_rad_s)
                    .powf(i as f64 / (c.skin_poles_per_conductor - 1) as f64)
        })
        .collect();
    let wscale = TAU * c.maximum_hz;
    let rows = 2 * c.training_frequencies_hz.len() + 1;
    let cols = poles.len() + 1;
    let mut design = DMatrix::zeros(rows, cols);
    let mut target = DVector::zeros(rows);
    for (i, &f) in c.training_frequencies_hz.iter().enumerate() {
        let s = C::new(0., TAU * f);
        let z = radial_impedance(r0, r1, sigma, f, c.radial_cells, inside)?;
        let scale = z.norm().max(rdc);
        let residual = z - rdc;
        target[2 * i] = residual.re / scale;
        target[2 * i + 1] = residual.im / scale;
        for (j, &p) in poles.iter().enumerate() {
            let v = s / (s + p) / scale;
            design[(2 * i, j)] = v.re;
            design[(2 * i + 1, j)] = v.im;
        }
        design[(2 * i + 1, cols - 1)] = TAU * f / wscale / scale;
    }
    for (j, &p) in poles.iter().enumerate() {
        design[(rows - 1, j)] = c.low_frequency_moment_weight / (p * l0);
    }
    design[(rows - 1, cols - 1)] = c.low_frequency_moment_weight / (wscale * l0);
    target[rows - 1] = c.low_frequency_moment_weight;
    let (values, iterations) = nnls(&design, &target, c.maximum_iterations, c.kkt_tolerance)?;
    let moment = values[cols - 1] / wscale
        + values[..poles.len()]
            .iter()
            .zip(&poles)
            .map(|(v, p)| v / p)
            .sum::<f64>();
    if !moment.is_finite() || moment <= 0. {
        return Err(Error::Singular);
    }
    // Preserve the independently derived magnetostatic first moment exactly.
    // Positive scalar renormalization preserves every physical R/L branch.
    let ratio = l0 / moment;
    Ok(SkinImpedance {
        dc_ohm_m: rdc,
        instantaneous_inductance_h_m: values[cols - 1] / wscale * ratio,
        exact_dc_internal_inductance_h_m: l0,
        terms: values[..poles.len()]
            .iter()
            .zip(poles)
            .filter(|(v, _)| **v > 0.)
            .map(|(v, p)| SkinTerm {
                resistance_ohm_m: v * ratio,
                pole_rad_s: p,
            })
            .collect(),
        iterations,
    })
}

/// Congruence projection of the positive radial diffusion operators. The
/// constant DC mode is removed exactly; real resolvents span a mass-orthogonal
/// subspace. Diagonalizing its positive stiffness gives positive series skin
/// residues, rather than clipping an unconstrained frequency fit.
fn diffusion_skin(
    r0: f64,
    r1: f64,
    sigma: f64,
    inside: bool,
    c: &CoaxReductionControls,
) -> Result<SkinImpedance> {
    let cells = c.radial_cells;
    if !(8..=1024).contains(&cells) {
        return Err(Error::Budget);
    }
    let n = cells + 1;
    let edges: Vec<_> = (0..=cells)
        .map(|j| {
            let u = j as f64 / cells as f64;
            if inside {
                r0 + (r1 - r0) * u.powi(3)
            } else {
                r1 - (r1 - r0) * (1. - u).powi(3)
            }
        })
        .collect();
    let mut stiffness = vec![0.; cells];
    let mut md = vec![0.; n];
    let mut mu = vec![0.; cells];
    for j in 0..cells {
        let lo = edges[j];
        let hi = edges[j + 1];
        let dr = hi - lo;
        stiffness[j] = TAU * (hi + lo) / (2. * MU0 * dr);
        md[j] += TAU * sigma * dr * (lo / 3. + dr / 12.);
        md[j + 1] += TAU * sigma * dr * (lo / 3. + dr / 4.);
        mu[j] = TAU * sigma * dr * (lo / 6. + dr / 12.);
    }
    let mass = |v: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                md[i] * v[i]
                    + if i > 0 { mu[i - 1] * v[i - 1] } else { 0. }
                    + if i < cells { mu[i] * v[i + 1] } else { 0. }
            })
            .collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let area_mass = sigma * std::f64::consts::PI * (r1 * r1 - r0 * r0);
    let constant = vec![1. / area_mass.sqrt(); n];
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let surface = if inside { 0 } else { cells };
    for k in 0..c.skin_poles_per_conductor {
        // Include the exact DC derivative mode without subtracting a huge
        // near-null resolvent. A fixed gauge makes its stiffness solve SPD;
        // the mass projection below removes that arbitrary gauge exactly.
        let shift = if k == 0 {
            0.
        } else {
            c.minimum_pole_rad_s
                * (c.maximum_pole_rad_s / c.minimum_pole_rad_s)
                    .powf((k - 1) as f64 / (c.skin_poles_per_conductor - 2).max(1) as f64)
        };
        let mut diagonal: Vec<_> = md.iter().map(|v| shift * v).collect();
        let upper: Vec<_> = mu
            .iter()
            .zip(&stiffness)
            .map(|(m, s)| shift * m - s)
            .collect();
        for j in 0..cells {
            diagonal[j] += stiffness[j];
            diagonal[j + 1] += stiffness[j];
        }
        let mut v = vec![0.; n];
        v[surface] = 1.;
        let unknowns = if k == 0 {
            for (rhs, mass_constant) in v.iter_mut().zip(mass(&constant)) {
                *rhs -= mass_constant * constant[surface];
            }
            v[n - 1] = 0.;
            n - 1
        } else {
            n
        };
        for j in 1..unknowns {
            let ratio = upper[j - 1] / diagonal[j - 1];
            diagonal[j] -= ratio * upper[j - 1];
            v[j] -= ratio * v[j - 1];
        }
        v[unknowns - 1] /= diagonal[unknowns - 1];
        for j in (0..unknowns - 1).rev() {
            v[j] = (v[j] - upper[j] * v[j + 1]) / diagonal[j];
        }
        // Twice-applied mass Gram-Schmidt also removes the exact null mode.
        for _ in 0..2 {
            for q in std::iter::once(&constant).chain(basis.iter()) {
                let amount = dot(q, &mass(&v));
                for (vi, qi) in v.iter_mut().zip(q) {
                    *vi -= amount * qi;
                }
            }
        }
        let norm = dot(&v, &mass(&v)).sqrt();
        if !norm.is_finite() || norm <= 1e-25 {
            return Err(Error::Singular);
        }
        v.iter_mut().for_each(|x| *x /= norm);
        basis.push(v);
    }
    let reduced = DMatrix::from_fn(basis.len(), basis.len(), |i, j| {
        (0..cells)
            .map(|k| {
                stiffness[k] * (basis[i][k + 1] - basis[i][k]) * (basis[j][k + 1] - basis[j][k])
            })
            .sum::<f64>()
    });
    let eig = SymmetricEigen::new(reduced);
    let mut terms = Vec::new();
    for j in 0..basis.len() {
        let pole = eig.eigenvalues[j];
        let coefficient = (0..basis.len())
            .map(|i| basis[i][surface] * eig.eigenvectors[(i, j)])
            .sum::<f64>();
        if !pole.is_finite() || pole <= 0. || !coefficient.is_finite() {
            return Err(Error::InvalidInput(
                "nonpositive projected diffusion mode".into(),
            ));
        }
        terms.push(SkinTerm {
            resistance_ohm_m: coefficient * coefficient,
            pole_rad_s: pole,
        });
    }
    let l0 = if !inside {
        MU0 / (8. * std::f64::consts::PI)
    } else {
        let d = r1 * r1 - r0 * r0;
        MU0 / (TAU * d * d)
            * (r1.powi(4) * (r1 / r0).ln() - r1 * r1 * d + (r1.powi(4) - r0.powi(4)) / 4.)
    };
    let moment = terms
        .iter()
        .map(|t| t.resistance_ohm_m / t.pole_rad_s)
        .sum::<f64>();
    let tail = l0 - moment;
    if !tail.is_finite() || tail < -1e-4 * l0 {
        return Err(Error::InvalidInput(
            "projected radial moment exceeds magnetostatic bound".into(),
        ));
    }
    Ok(SkinImpedance {
        dc_ohm_m: 1. / area_mass,
        // Congruence projection retains only the admitted finite-band radial
        // operator. Do not extrapolate a magnetostatic truncation remainder as
        // a frequency-independent series inductance at every RF harmonic.
        instantaneous_inductance_h_m: 0.,
        exact_dc_internal_inductance_h_m: l0,
        terms,
        iterations: basis.len(),
    })
}
pub fn reduce_uniform_coax(g: &UniformCoax, c: &CoaxReductionControls) -> Result<CoaxReduction> {
    reduce_uniform_coax_with_limits(g, c, &crate::coupling::CouplingResourceLimits::default())
}
pub fn reduce_uniform_coax_with_limits(
    g: &UniformCoax,
    c: &CoaxReductionControls,
    limits: &crate::coupling::CouplingResourceLimits,
) -> Result<CoaxReduction> {
    limits.validate()?;
    g.validate()?;
    if !(1..=8).contains(&c.sections)
        || !(2..=24).contains(&c.skin_poles_per_conductor)
        || c.training_frequencies_hz.len() < 2 * c.skin_poles_per_conductor
        || c.training_frequencies_hz.len() > 1024
        || c.maximum_iterations == 0
        || c.maximum_iterations > 4096
        || c.plan_identity.trim().is_empty()
    {
        return Err(Error::Budget);
    }
    for v in [
        c.minimum_pole_rad_s,
        c.maximum_pole_rad_s,
        c.kkt_tolerance,
        c.low_frequency_moment_weight,
        c.maximum_hz,
    ] {
        if !v.is_finite() || v <= 0. {
            return Err(Error::InvalidInput(
                "positive finite coax reduction controls".into(),
            ));
        }
    }
    if c.maximum_pole_rad_s <= c.minimum_pole_rad_s
        || c.training_frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0. || *f > c.maximum_hz)
        || c.training_frequencies_hz.windows(2).any(|v| v[0] >= v[1])
    {
        return Err(Error::InvalidInput(
            "bounded ordered skin training lattice".into(),
        ));
    }
    let inner = skin(0., g.inner_radius_m, g.conductivity_s_m, false, c)?;
    let outer = skin(
        g.outer_bore_radius_m,
        g.outer_radius_m,
        g.conductivity_s_m,
        true,
        c,
    )?;
    let model = realize_skin_line_with_limits(
        g,
        c.sections,
        c.maximum_hz,
        c.radial_cells,
        &inner,
        &outer,
        limits,
    )?;
    Ok(CoaxReduction {
        schema: "metaclaw.uniform-coax-passive-reduction/1".into(),
        model,
        geometry: g.clone(),
        controls: c.clone(),
        inner,
        outer,
        physical_qualified: false,
    })
}

pub(super) fn realize_skin_line_with_limits(
    g: &UniformCoax,
    sections: usize,
    maximum_hz: f64,
    radial_cells: usize,
    inner: &SkinImpedance,
    outer: &SkinImpedance,
    limits: &crate::coupling::CouplingResourceLimits,
) -> Result<PassiveStateSpace> {
    limits.validate()?;
    let mut terms = inner.terms.clone();
    terms.extend(outer.terms.clone());
    let branches = 1 + terms.len();
    let n = sections * branches + sections - 1;
    if n > limits.maximum_passive_states {
        return Err(Error::Budget);
    }
    let length = g.length_m / sections as f64;
    let reference = g.response(0., radial_cells)?;
    let l = (reference.external_inductance_h_m
        + inner.instantaneous_inductance_h_m
        + outer.instantaneous_inductance_h_m)
        * length;
    let cap = reference.capacitance_f_m * length;
    let rdc = (inner.dc_ohm_m + outer.dc_ohm_m) * length;
    let mut a = vec![0.; n * n];
    let mut b = vec![0.; n * 2];
    let mut cc = vec![0.; 2 * n];
    for section in 0..sections {
        let current = section * branches;
        a[current * n + current] -= rdc / l;
        for (j, term) in terms.iter().enumerate() {
            let state = current + 1 + j;
            let r = term.resistance_ohm_m * length;
            let lj = r / term.pole_rad_s;
            let v0 = 1. / l.sqrt();
            let v1 = -1. / lj.sqrt();
            for (row, u) in [(current, v0), (state, v1)] {
                for (column, v) in [(current, v0), (state, v1)] {
                    a[row * n + column] -= r * u * v;
                }
            }
        }
        if section == 0 {
            b[current * 2] = 1. / l.sqrt();
            cc[current] = b[current * 2];
        } else {
            let v = sections * branches + section - 1;
            let gain = 1. / (l * cap).sqrt();
            a[current * n + v] += gain;
            a[v * n + current] -= gain;
        }
        if section + 1 == sections {
            b[current * 2 + 1] = -1. / l.sqrt();
            cc[n + current] = b[current * 2 + 1];
        } else {
            let v = sections * branches + section;
            let gain = 1. / (l * cap).sqrt();
            a[current * n + v] -= gain;
            a[v * n + current] += gain;
        }
    }
    let mut storage = vec![0.; n * n];
    for i in 0..n {
        storage[i * n + i] = 1.;
    }
    let model = PassiveStateSpace {
        ports: 2,
        states: n,
        a,
        b,
        c: cc,
        d: vec![0.; 4],
        e: vec![cap / 2., 0., 0., cap / 2.],
        storage,
        state_units: vec!["sqrt(J)".into(); n],
        minimum_hz: 0.,
        maximum_hz,
        dc_valid: true,
    };
    model.validate_with_limits(limits)?;
    Ok(model)
}
