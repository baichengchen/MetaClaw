//! Homogeneous rectangular PEC waveguide modes of the discrete Yee operator.
//!
//! Local coordinates `(u,v,w)` form a right-handed frame; propagation is +w.
//! Phasors use `exp(+i omega t - i beta w)`. Transverse H is at the Yee half-w
//! plane and half-time: values below have those physical-coordinate phase
//! factors removed, not an implicit interpolation onto the E plane.
//!
//! The TE longitudinal H lives at transverse cell centres (Neumann), whereas
//! TM longitudinal E lives at nodes (Dirichlet). This is a separable 2-D
//! generalized finite-volume eigenproblem, including graded transverse cells.
//! A heterogeneous cross-section is deliberately not represented by this type.

use nalgebra::{Complex, DMatrix, DVector, SVD, Schur, SymmetricEigen};

pub type WaveComplex = Complex<f64>;
pub const VACUUM_EPSILON: f64 = crate::physical::EPS0;
pub const VACUUM_MU: f64 = crate::physical::MU0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeFamily {
    Te,
    Tm,
    Tem,
}

/// Homogeneous material values are the actual constitutive values installed
/// on the 3-D grid, not effective material values fitted from an impedance.
#[derive(Clone, Debug)]
pub struct RectangularGuide {
    pub u_nodes_m: Vec<f64>,
    pub v_nodes_m: Vec<f64>,
    pub longitudinal_step_m: f64,
    pub dt_s: f64,
    pub epsilon_r: f64,
    pub mu_r: f64,
    pub conductivity_s_m: f64,
}

#[derive(Clone, Debug)]
pub struct FullWaveMode {
    pub frequency_hz: f64,
    pub family: ModeFamily,
    pub indices: [usize; 2],
    pub shape: [usize; 2],
    /// Positive real beta, negative imaginary beta for passive attenuation.
    pub beta_per_m: WaveComplex,
    pub beta_hat_per_m: WaveComplex,
    pub impedance_ohm: WaveComplex,
    pub cutoff_eigenvalue_per_m2: f64,
    pub eigen_relative_residual: f64,
    /// Eu/Hv: `(nu,nv+1)`, u contiguous. Ev/Hu: `(nu+1,nv)`.
    pub e_u: Vec<WaveComplex>,
    pub e_v: Vec<WaveComplex>,
    pub h_u: Vec<WaveComplex>,
    pub h_v: Vec<WaveComplex>,
    /// Hz on `(nu,nv)` for TE; Ez on `(nu+1,nv+1)` for TM.
    pub scalar_longitudinal: Vec<WaveComplex>,
    /// Dual transverse area at each Eu/Hv or Ev/Hu sample.
    pub e_u_weights_m2: Vec<f64>,
    pub e_v_weights_m2: Vec<f64>,
}

impl FullWaveMode {
    /// Time-averaged real power; normalization gives one watt to roundoff.
    pub fn power_w(&self) -> f64 {
        let a: f64 = self
            .e_u
            .iter()
            .zip(&self.h_v)
            .zip(&self.e_u_weights_m2)
            .map(|((e, h), w)| (e * h.conj()).re * w)
            .sum();
        let b: f64 = self
            .e_v
            .iter()
            .zip(&self.h_u)
            .zip(&self.e_v_weights_m2)
            .map(|((e, h), w)| (e * h.conj()).re * w)
            .sum();
        0.5 * (a - b)
    }
}

#[derive(Clone, Debug)]
struct EigenAxis {
    values: Vec<f64>,
    vectors: Vec<Vec<f64>>,
    residuals: Vec<f64>,
}

/// Prepared transverse operators are reused for every frequency/excitation.
/// Dense eigensolves happen here only, never during a time step.
#[derive(Clone, Debug)]
pub struct PreparedRectangularGuide {
    guide: RectangularGuide,
    widths: [Vec<f64>; 2],
    duals: [Vec<f64>; 2],
    te: [EigenAxis; 2],
    tm: [EigenAxis; 2],
}

fn widths(nodes: &[f64]) -> Result<Vec<f64>, String> {
    if nodes.len() < 3 || nodes.len() > 513 || nodes.iter().any(|v| !v.is_finite()) {
        return Err("A waveguide transverse axis needs 2 to 512 finite cells.".into());
    }
    let d: Vec<f64> = nodes.windows(2).map(|p| p[1] - p[0]).collect();
    if d.iter().any(|v| *v <= 0. || !v.is_finite()) {
        return Err("Waveguide transverse nodes must be strictly increasing.".into());
    }
    Ok(d)
}

fn duals(d: &[f64]) -> Vec<f64> {
    (0..=d.len())
        .map(|i| {
            if i == 0 {
                d[0] * 0.5
            } else if i == d.len() {
                d[i - 1] * 0.5
            } else {
                (d[i - 1] + d[i]) * 0.5
            }
        })
        .collect()
}

fn axis_eigen(d: &[f64], neumann: bool) -> Result<EigenAxis, String> {
    let n = if neumann { d.len() } else { d.len() - 1 };
    let mass: Vec<f64> = if neumann {
        d.to_vec()
    } else {
        (1..d.len()).map(|i| (d[i - 1] + d[i]) * 0.5).collect()
    };
    let mut stiffness = DMatrix::<f64>::zeros(n, n);
    if neumann {
        for i in 0..n - 1 {
            let a = 2. / (d[i] + d[i + 1]);
            stiffness[(i, i)] += a;
            stiffness[(i + 1, i + 1)] += a;
            stiffness[(i, i + 1)] -= a;
            stiffness[(i + 1, i)] -= a;
        }
    } else {
        for i in 0..n {
            stiffness[(i, i)] = 1. / d[i] + 1. / d[i + 1];
            if i + 1 < n {
                stiffness[(i, i + 1)] = -1. / d[i + 1];
                stiffness[(i + 1, i)] = -1. / d[i + 1];
            }
        }
    }
    let symmetric = DMatrix::from_fn(n, n, |i, j| stiffness[(i, j)] / (mass[i] * mass[j]).sqrt());
    let scale = (0..n).map(|i| symmetric[(i, i)]).fold(0f64, f64::max);
    if !scale.is_finite() || scale <= 0. {
        return Err("The waveguide transverse operator has an invalid metric.".into());
    }
    let eig = SymmetricEigen::try_new(symmetric / scale, 1e-14, n.saturating_mul(1000))
        .ok_or("The waveguide transverse eigensolver did not converge.")?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| eig.eigenvalues[*a].total_cmp(&eig.eigenvalues[*b]));
    let mut values = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    let mut residuals = Vec::with_capacity(n);
    for (rank, k) in order.into_iter().enumerate() {
        let lambda = if neumann && rank == 0 {
            0.
        } else {
            eig.eigenvalues[k] * scale
        };
        if lambda < 0. || !lambda.is_finite() {
            return Err("The waveguide transverse eigenvalue is not nonnegative.".into());
        }
        let mut vector: Vec<f64> = if neumann && rank == 0 {
            vec![1.; n]
        } else {
            (0..n)
                .map(|i| eig.eigenvectors[(i, k)] / mass[i].sqrt())
                .collect()
        };
        let peak = vector.iter().map(|v| v.abs()).fold(0f64, f64::max);
        let sign = vector
            .iter()
            .find(|v| v.abs() >= peak * (1. - 1e-10))
            .copied()
            .unwrap_or(1.)
            .signum();
        for v in &mut vector {
            *v /= peak * sign;
        }
        let mut numerator = 0f64;
        let mut denominator = 0f64;
        for i in 0..n {
            let kv: f64 = (0..n).map(|j| stiffness[(i, j)] * vector[j]).sum();
            numerator = numerator.max((kv - lambda * mass[i] * vector[i]).abs());
            denominator = denominator.max(
                (0..n)
                    .map(|j| stiffness[(i, j)].abs() * vector[j].abs())
                    .sum::<f64>()
                    + (lambda * mass[i] * vector[i]).abs(),
            );
        }
        let residual = numerator / denominator.max(f64::MIN_POSITIVE);
        if !residual.is_finite() || residual > 1e-10 {
            return Err("The waveguide transverse eigenmode failed its residual check.".into());
        }
        values.push(lambda);
        vectors.push(vector);
        residuals.push(residual);
    }
    Ok(EigenAxis {
        values,
        vectors,
        residuals,
    })
}

impl PreparedRectangularGuide {
    pub fn new(guide: RectangularGuide) -> Result<Self, String> {
        let du = widths(&guide.u_nodes_m)?;
        let dv = widths(&guide.v_nodes_m)?;
        if !guide.longitudinal_step_m.is_finite()
            || guide.longitudinal_step_m <= 0.
            || !guide.dt_s.is_finite()
            || guide.dt_s <= 0.
            || !guide.epsilon_r.is_finite()
            || guide.epsilon_r <= 0.
            || !guide.mu_r.is_finite()
            || guide.mu_r <= 0.
            || !guide.conductivity_s_m.is_finite()
            || guide.conductivity_s_m < 0.
        {
            return Err(
                "A waveguide needs positive finite spacing, timestep and material coefficients."
                    .into(),
            );
        }
        let min_u = du.iter().copied().fold(f64::INFINITY, f64::min);
        let min_v = dv.iter().copied().fold(f64::INFINITY, f64::min);
        let speed = 1. / (VACUUM_EPSILON * VACUUM_MU * guide.epsilon_r * guide.mu_r).sqrt();
        let bound = 1.
            / (speed
                * (min_u.powi(-2) + min_v.powi(-2) + guide.longitudinal_step_m.powi(-2)).sqrt());
        if guide.dt_s > bound * (1. + 1e-12) {
            return Err("The waveguide timestep exceeds the conservative Yee CFL bound.".into());
        }
        let te = [axis_eigen(&du, true)?, axis_eigen(&dv, true)?];
        let tm = [axis_eigen(&du, false)?, axis_eigen(&dv, false)?];
        let duals = [duals(&du), duals(&dv)];
        Ok(Self {
            guide,
            widths: [du, dv],
            duals,
            te,
            tm,
        })
    }

    pub fn solve(
        &self,
        family: ModeFamily,
        m: usize,
        n: usize,
        frequency_hz: f64,
    ) -> Result<FullWaveMode, String> {
        let omega = std::f64::consts::TAU * frequency_hz;
        if !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || omega * self.guide.dt_s >= std::f64::consts::PI
        {
            return Err(
                "A waveguide frequency must be positive and below temporal Nyquist.".into(),
            );
        }
        let (spectra, indices) = match family {
            ModeFamily::Te if m != 0 || n != 0 => (&self.te, [m, n]),
            ModeFamily::Tm if m > 0 && n > 0 => (&self.tm, [m - 1, n - 1]),
            _ => {
                return Err(
                    "TE00 and TM modes with a zero index do not exist in a hollow PEC guide."
                        .into(),
                );
            }
        };
        if (0..2).any(|i| indices[i] >= spectra[i].values.len()) {
            return Err(
                "The requested waveguide mode is not represented on the transverse Yee grid."
                    .into(),
            );
        }
        let kc2 = spectra[0].values[indices[0]] + spectra[1].values[indices[1]];
        let wh = 2. * (omega * self.guide.dt_s * 0.5).sin() / self.guide.dt_s;
        let mu = VACUUM_MU * self.guide.mu_r;
        let eps = WaveComplex::new(
            VACUUM_EPSILON * self.guide.epsilon_r,
            -self.guide.conductivity_s_m * (omega * self.guide.dt_s * 0.5).cos() / wh,
        );
        let kh2 = eps * (wh * wh * mu) - WaveComplex::new(kc2, 0.);
        if kh2.re <= 0. {
            return Err("The requested waveguide mode is at or below cutoff and cannot be power normalized.".into());
        }
        let bh = kh2.sqrt();
        let argument = bh * (self.guide.longitudinal_step_m * 0.5);
        if self.guide.conductivity_s_m == 0. && argument.re >= 1. {
            return Err(
                "The requested waveguide mode is beyond longitudinal spatial Nyquist.".into(),
            );
        }
        // The lossless branch is real by construction. Complex asin can
        // leave a tiny imaginary roundoff even on its real branch.
        let beta = if self.guide.conductivity_s_m == 0. {
            WaveComplex::new(
                (2. / self.guide.longitudinal_step_m) * argument.re.asin(),
                0.,
            )
        } else {
            argument.asin() * (2. / self.guide.longitudinal_step_m)
        };
        if beta.re <= 0. || beta.im > 1e-10 || !beta.re.is_finite() || !beta.im.is_finite() {
            return Err("The waveguide propagation branch is not a forward passive mode.".into());
        }
        let z = match family {
            ModeFamily::Te => WaveComplex::new(wh * mu, 0.) / bh,
            ModeFamily::Tm => bh / (eps * wh),
            ModeFamily::Tem => unreachable!(),
        };
        let nu = self.widths[0].len();
        let nv = self.widths[1].len();
        let a = &spectra[0].vectors[indices[0]];
        let b = &spectra[1].vectors[indices[1]];
        let mut scalar = match family {
            ModeFamily::Te => vec![WaveComplex::new(0., 0.); nu * nv],
            ModeFamily::Tm => vec![WaveComplex::new(0., 0.); (nu + 1) * (nv + 1)],
            ModeFamily::Tem => unreachable!(),
        };
        match family {
            ModeFamily::Te => {
                for j in 0..nv {
                    for i in 0..nu {
                        scalar[j * nu + i] = WaveComplex::new(a[i] * b[j], 0.);
                    }
                }
            }
            ModeFamily::Tm => {
                for j in 1..nv {
                    for i in 1..nu {
                        scalar[j * (nu + 1) + i] = WaveComplex::new(a[i - 1] * b[j - 1], 0.);
                    }
                }
            }
            ModeFamily::Tem => unreachable!(),
        }
        let mut eu = vec![WaveComplex::new(0., 0.); nu * (nv + 1)];
        let mut ev = vec![WaveComplex::new(0., 0.); (nu + 1) * nv];
        let mut hu = ev.clone();
        let mut hv = eu.clone();
        let mut wu = vec![0.; eu.len()];
        let mut wv = vec![0.; ev.len()];
        let imaginary = WaveComplex::new(0., 1.);
        for j in 0..=nv {
            for i in 0..nu {
                let k = j * nu + i;
                wu[k] = self.widths[0][i] * self.duals[1][j];
                eu[k] = match family {
                    ModeFamily::Te if j > 0 && j < nv => {
                        -imaginary
                            * (wh * mu / kc2)
                            * (scalar[j * nu + i] - scalar[(j - 1) * nu + i])
                            / self.duals[1][j]
                    }
                    ModeFamily::Te => WaveComplex::new(0., 0.),
                    ModeFamily::Tm => {
                        -imaginary * bh / kc2
                            * (scalar[j * (nu + 1) + i + 1] - scalar[j * (nu + 1) + i])
                            / self.widths[0][i]
                    }
                    ModeFamily::Tem => unreachable!(),
                };
                hv[k] = eu[k] / z;
            }
        }
        for j in 0..nv {
            for i in 0..=nu {
                let k = j * (nu + 1) + i;
                wv[k] = self.duals[0][i] * self.widths[1][j];
                ev[k] = match family {
                    ModeFamily::Te if i > 0 && i < nu => {
                        imaginary * (wh * mu / kc2) * (scalar[j * nu + i] - scalar[j * nu + i - 1])
                            / self.duals[0][i]
                    }
                    ModeFamily::Te => WaveComplex::new(0., 0.),
                    ModeFamily::Tm => {
                        -imaginary * bh / kc2
                            * (scalar[(j + 1) * (nu + 1) + i] - scalar[j * (nu + 1) + i])
                            / self.widths[1][j]
                    }
                    ModeFamily::Tem => unreachable!(),
                };
                hu[k] = -ev[k] / z;
            }
        }
        let mut mode = FullWaveMode {
            frequency_hz,
            family,
            indices: [m, n],
            shape: [nu, nv],
            beta_per_m: beta,
            beta_hat_per_m: bh,
            impedance_ohm: z,
            cutoff_eigenvalue_per_m2: kc2,
            eigen_relative_residual: spectra[0].residuals[indices[0]]
                .max(spectra[1].residuals[indices[1]]),
            e_u: eu,
            e_v: ev,
            h_u: hu,
            h_v: hv,
            scalar_longitudinal: scalar,
            e_u_weights_m2: wu,
            e_v_weights_m2: wv,
        };
        let power = mode.power_w();
        if !power.is_finite() || power <= 0. {
            return Err(
                "The waveguide mode has no finite positive real power for normalization.".into(),
            );
        }
        let normalization = 1. / power.sqrt();
        for v in mode
            .e_u
            .iter_mut()
            .chain(&mut mode.e_v)
            .chain(&mut mode.h_u)
            .chain(&mut mode.h_v)
            .chain(&mut mode.scalar_longitudinal)
        {
            *v *= normalization;
        }
        Ok(mode)
    }

    /// Traverse the represented separable modes for cutoff admission.
    pub fn transverse_spectrum(
        &self,
    ) -> impl Iterator<Item = (ModeFamily, usize, usize, f64)> + '_ {
        [(ModeFamily::Te, &self.te, 0), (ModeFamily::Tm, &self.tm, 1)]
            .into_iter()
            .flat_map(|(family, spectra, offset)| {
                spectra[0]
                    .values
                    .iter()
                    .enumerate()
                    .flat_map(move |(i, a)| {
                        spectra[1]
                            .values
                            .iter()
                            .enumerate()
                            .filter_map(move |(j, b)| {
                                (i + j + 2 * offset > 0).then_some((
                                    family,
                                    i + offset,
                                    j + offset,
                                    a + b,
                                ))
                            })
                    })
            })
    }
}

pub fn solve_rectangular(
    guide: &RectangularGuide,
    family: ModeFamily,
    m: usize,
    n: usize,
    frequency_hz: f64,
) -> Result<FullWaveMode, String> {
    PreparedRectangularGuide::new(guide.clone())?.solve(family, m, n, frequency_hz)
}

/// Full-vector lossless dielectric cross-section with rectangular PEC walls.
/// Entries are the SAME Yee-averaged relative permittivities as the 3-D
/// operator: Eu and Ev have the complete boundary-inclusive transverse shapes
/// documented by `FullWaveMode`; Ew has `(nu+1,nv+1)` nodal entries. Uniform
/// scalar permeability is required. Conductivity/dispersive laws are not
/// represented by this lossless contract.
#[derive(Clone, Debug)]
pub struct VectorCrossSection {
    pub u_nodes_m: Vec<f64>,
    pub v_nodes_m: Vec<f64>,
    pub longitudinal_step_m: f64,
    pub dt_s: f64,
    pub epsilon_u_r: Vec<f64>,
    pub epsilon_v_r: Vec<f64>,
    pub epsilon_w_r: Vec<f64>,
    pub mu_r: f64,
}

#[derive(Clone, Debug)]
pub struct VectorWaveMode {
    pub frequency_hz: f64,
    /// Modes are ordered by decreasing beta squared at this frequency.
    pub spectrum_index: usize,
    pub shape: [usize; 2],
    pub beta_per_m: f64,
    pub beta_hat_per_m: f64,
    pub eigen_relative_residual: f64,
    pub e_u: Vec<WaveComplex>,
    pub e_v: Vec<WaveComplex>,
    pub h_u: Vec<WaveComplex>,
    pub h_v: Vec<WaveComplex>,
    pub e_w: Vec<WaveComplex>,
    pub h_w: Vec<WaveComplex>,
    pub e_u_weights_m2: Vec<f64>,
    pub e_v_weights_m2: Vec<f64>,
}

impl VectorWaveMode {
    pub fn power_w(&self) -> f64 {
        0.5 * (self
            .e_u
            .iter()
            .zip(&self.h_v)
            .zip(&self.e_u_weights_m2)
            .map(|((e, h), w)| (e * h.conj()).re * w)
            .sum::<f64>()
            - self
                .e_v
                .iter()
                .zip(&self.h_u)
                .zip(&self.e_v_weights_m2)
                .map(|((e, h), w)| (e * h.conj()).re * w)
                .sum::<f64>())
    }
}

/// The frequency-independent curl, gradient and dielectric divergence are
/// prepared once. The frequency-dependent dense eigenproblem is bounded to
/// 256 transverse unknowns and executes only when a frequency is prepared.
#[derive(Clone, Debug)]
pub struct PreparedVectorGuide {
    section: VectorCrossSection,
    widths: [Vec<f64>; 2],
    duals: [Vec<f64>; 2],
    curl: DMatrix<f64>,
    divergence: DMatrix<f64>,
    gradient: DMatrix<f64>,
    operator_static: DMatrix<f64>,
    epsilon_transverse: Vec<f64>,
    epsilon_longitudinal: Vec<f64>,
}

fn eu_id(nu: usize, nv: usize, i: usize, j: usize) -> Option<usize> {
    (i < nu && j > 0 && j < nv).then(|| (j - 1) * nu + i)
}
fn ev_id(nu: usize, nv: usize, i: usize, j: usize) -> Option<usize> {
    (i > 0 && i < nu && j < nv).then(|| nu * (nv - 1) + j * (nu - 1) + i - 1)
}
fn ew_id(nu: usize, nv: usize, i: usize, j: usize) -> Option<usize> {
    (i > 0 && i < nu && j > 0 && j < nv).then(|| (j - 1) * (nu - 1) + i - 1)
}

impl PreparedVectorGuide {
    pub fn new(section: VectorCrossSection) -> Result<Self, String> {
        let du = widths(&section.u_nodes_m)?;
        let dv = widths(&section.v_nodes_m)?;
        let nu = du.len();
        let nv = dv.len();
        let ne = nu * (nv - 1) + (nu - 1) * nv;
        if ne > 256
            || section.epsilon_u_r.len() != nu * (nv + 1)
            || section.epsilon_v_r.len() != (nu + 1) * nv
            || section.epsilon_w_r.len() != (nu + 1) * (nv + 1)
            || section
                .epsilon_u_r
                .iter()
                .chain(&section.epsilon_v_r)
                .chain(&section.epsilon_w_r)
                .any(|x| !x.is_finite() || *x <= 0.)
            || !section.mu_r.is_finite()
            || section.mu_r <= 0.
            || !section.dt_s.is_finite()
            || section.dt_s <= 0.
            || !section.longitudinal_step_m.is_finite()
            || section.longitudinal_step_m <= 0.
        {
            return Err("A vector waveguide requires at most 256 unknowns and positive finite native Yee material arrays.".into());
        }
        let min_eps = section
            .epsilon_u_r
            .iter()
            .chain(&section.epsilon_v_r)
            .chain(&section.epsilon_w_r)
            .copied()
            .fold(f64::INFINITY, f64::min);
        let min_u = du.iter().copied().fold(f64::INFINITY, f64::min);
        let min_v = dv.iter().copied().fold(f64::INFINITY, f64::min);
        let dt_bound = (VACUUM_EPSILON * VACUUM_MU * min_eps * section.mu_r).sqrt()
            / (min_u.powi(-2) + min_v.powi(-2) + section.longitudinal_step_m.powi(-2)).sqrt();
        if section.dt_s > dt_bound * (1. + 1e-12) {
            return Err(
                "The vector waveguide timestep exceeds the conservative Yee CFL bound.".into(),
            );
        }
        let wu = duals(&du);
        let wv = duals(&dv);
        let mut eps = vec![0.; ne];
        for j in 1..nv {
            for i in 0..nu {
                eps[eu_id(nu, nv, i, j).unwrap()] = section.epsilon_u_r[j * nu + i];
            }
        }
        for j in 0..nv {
            for i in 1..nu {
                eps[ev_id(nu, nv, i, j).unwrap()] = section.epsilon_v_r[j * (nu + 1) + i];
            }
        }
        let nz = (nu - 1) * (nv - 1);
        let mut ez = vec![0.; nz];
        for j in 1..nv {
            for i in 1..nu {
                ez[ew_id(nu, nv, i, j).unwrap()] = section.epsilon_w_r[j * (nu + 1) + i];
            }
        }
        let mut curl = DMatrix::<f64>::zeros(nu * nv, ne);
        let mut rotation = DMatrix::<f64>::zeros(ne, nu * nv);
        for (j, &dv_j) in dv.iter().enumerate() {
            for (i, &du_i) in du.iter().enumerate() {
                let row = j * nu + i;
                if let Some(k) = ev_id(nu, nv, i + 1, j) {
                    curl[(row, k)] += 1. / du_i;
                }
                if let Some(k) = ev_id(nu, nv, i, j) {
                    curl[(row, k)] -= 1. / du_i;
                }
                if let Some(k) = eu_id(nu, nv, i, j + 1) {
                    curl[(row, k)] -= 1. / dv_j;
                }
                if let Some(k) = eu_id(nu, nv, i, j) {
                    curl[(row, k)] += 1. / dv_j;
                }
            }
        }
        for j in 1..nv {
            for i in 0..nu {
                let row = eu_id(nu, nv, i, j).unwrap();
                rotation[(row, j * nu + i)] -= 1. / wv[j];
                rotation[(row, (j - 1) * nu + i)] += 1. / wv[j];
            }
        }
        for j in 0..nv {
            for i in 1..nu {
                let row = ev_id(nu, nv, i, j).unwrap();
                rotation[(row, j * nu + i)] += 1. / wu[i];
                rotation[(row, j * nu + i - 1)] -= 1. / wu[i];
            }
        }
        let mut divergence = DMatrix::<f64>::zeros(nz, ne);
        let mut gradient = DMatrix::<f64>::zeros(ne, nz);
        for (j, &wv_j) in wv.iter().enumerate().take(nv).skip(1) {
            for (i, &wu_i) in wu.iter().enumerate().take(nu).skip(1) {
                let row = ew_id(nu, nv, i, j).unwrap();
                for (id, sign, weight) in [
                    (eu_id(nu, nv, i, j), 1., wu_i),
                    (eu_id(nu, nv, i - 1, j), -1., wu_i),
                    (ev_id(nu, nv, i, j), 1., wv_j),
                    (ev_id(nu, nv, i, j - 1), -1., wv_j),
                ] {
                    let k = id.unwrap();
                    divergence[(row, k)] += sign * eps[k] / weight;
                }
            }
        }
        for j in 1..nv {
            for (i, &du_i) in du.iter().enumerate() {
                let row = eu_id(nu, nv, i, j).unwrap();
                if let Some(k) = ew_id(nu, nv, i + 1, j) {
                    gradient[(row, k)] += 1. / du_i;
                }
                if let Some(k) = ew_id(nu, nv, i, j) {
                    gradient[(row, k)] -= 1. / du_i;
                }
            }
        }
        for (j, &dv_j) in dv.iter().enumerate() {
            for i in 1..nu {
                let row = ev_id(nu, nv, i, j).unwrap();
                if let Some(k) = ew_id(nu, nv, i, j + 1) {
                    gradient[(row, k)] += 1. / dv_j;
                }
                if let Some(k) = ew_id(nu, nv, i, j) {
                    gradient[(row, k)] -= 1. / dv_j;
                }
            }
        }
        let mut scaled_divergence = divergence.clone();
        for i in 0..nz {
            for j in 0..ne {
                scaled_divergence[(i, j)] /= ez[i];
            }
        }
        let operator_static = &rotation * &curl + &gradient * scaled_divergence;
        if operator_static
            .iter()
            .chain(curl.iter())
            .chain(divergence.iter())
            .chain(gradient.iter())
            .any(|v| !v.is_finite())
        {
            return Err("The vector waveguide grid exceeds finite operator arithmetic.".into());
        }
        Ok(Self {
            section,
            widths: [du, dv],
            duals: [wu, wv],
            curl,
            divergence,
            gradient,
            operator_static,
            epsilon_transverse: eps,
            epsilon_longitudinal: ez,
        })
    }

    pub fn solve(
        &self,
        frequency_hz: f64,
        mode_count: usize,
    ) -> Result<Vec<VectorWaveMode>, String> {
        let omega = std::f64::consts::TAU * frequency_hz;
        let ne = self.epsilon_transverse.len();
        if !frequency_hz.is_finite()
            || frequency_hz <= 0.
            || omega * self.section.dt_s >= std::f64::consts::PI
            || mode_count == 0
            || mode_count > 32
            || mode_count > ne
        {
            return Err("A vector waveguide needs a positive sub-Nyquist frequency and 1 to 32 represented modes.".into());
        }
        let wh = 2. * (omega * self.section.dt_s * 0.5).sin() / self.section.dt_s;
        let mu = VACUUM_MU * self.section.mu_r;
        let mut matrix = self.operator_static.clone();
        for i in 0..ne {
            matrix[(i, i)] += wh * wh * mu * VACUUM_EPSILON * self.epsilon_transverse[i];
        }
        let scale = matrix.iter().map(|v| v.abs()).fold(0f64, f64::max);
        if !scale.is_finite() || scale <= 0. {
            return Err(
                "The vector waveguide frequency exceeds finite operator arithmetic.".into(),
            );
        }
        let normalized = &matrix / scale;
        let schur = Schur::try_new(normalized.clone(), 1e-14, ne * 3000)
            .ok_or("The vector waveguide Schur decomposition did not converge.")?;
        let spectrum = schur.complex_eigenvalues();
        if spectrum
            .iter()
            .any(|v| v.im.abs() > 1e-9 || !v.re.is_finite())
        {
            return Err(
                "The lossless vector waveguide spectrum failed its real-eigenvalue check.".into(),
            );
        }
        let mut values: Vec<f64> = spectrum.iter().map(|v| v.re).collect();
        values.sort_by(|a, b| b.total_cmp(a));
        if values
            .iter()
            .take(mode_count)
            .any(|&v| v <= 0. || (v * scale).sqrt() * self.section.longitudinal_step_m * 0.5 >= 1.)
        {
            return Err(
                "A requested vector waveguide mode is below cutoff or beyond spatial Nyquist."
                    .into(),
            );
        }
        let nu = self.widths[0].len();
        let nv = self.widths[1].len();
        let mut out = Vec::with_capacity(mode_count);
        let mut cached_first = usize::MAX;
        let mut cached_vectors = DMatrix::zeros(0, 0);
        let mut cached_values = DVector::zeros(0);
        for rank in 0..mode_count {
            let first = (0..=rank)
                .find(|&i| (values[i] - values[rank]).abs() < 1e-9)
                .unwrap();
            let end = (rank + 1..ne)
                .find(|&i| (values[i] - values[rank]).abs() >= 1e-9)
                .unwrap_or(ne);
            let lambda = values[first..end].iter().sum::<f64>() / (end - first) as f64;
            if first != cached_first {
                let mut shifted = normalized.clone();
                for i in 0..ne {
                    shifted[(i, i)] -= lambda;
                }
                let svd = SVD::try_new(shifted, false, true, 1e-14, ne * 3000)
                    .ok_or("The vector waveguide nullspace solve did not converge.")?;
                cached_values = svd.singular_values;
                cached_vectors = svd
                    .v_t
                    .ok_or("The vector waveguide nullspace did not return vectors.")?;
                cached_first = first;
            }
            let row = ne - 1 - (rank - first);
            if cached_values[row] > 1e-8 {
                return Err(
                    "The vector waveguide mode failed its nullspace residual check.".into(),
                );
            }
            let mut vector = DVector::from_fn(ne, |i, _| cached_vectors[(row, i)]);
            let peak = vector.iter().map(|v| v.abs()).fold(0f64, f64::max);
            let sign = vector
                .iter()
                .find(|v| v.abs() >= peak * (1. - 1e-10))
                .copied()
                .unwrap_or(1.)
                .signum();
            vector *= sign;
            let applied = &normalized * &vector;
            let residual = (&applied - &vector * lambda).norm()
                / (applied.norm() + lambda.abs() * vector.norm());
            if !residual.is_finite() || residual > 1e-10 {
                return Err(
                    "The vector waveguide eigenmode failed its operator residual check.".into(),
                );
            }
            let bh = (lambda * scale).sqrt();
            let beta = 2. / self.section.longitudinal_step_m
                * (bh * self.section.longitudinal_step_m * 0.5).asin();
            let div = &self.divergence * &vector;
            let ez = DVector::from_fn(div.len(), |i, _| {
                WaveComplex::new(0., -div[i] / (bh * self.epsilon_longitudinal[i]))
            });
            let grad_ez = &self.gradient.map(|v| WaveComplex::new(v, 0.)) * &ez;
            let hz = (&self.curl * &vector).map(|v| WaveComplex::new(0., v / (wh * mu)));
            let mut eu = vec![WaveComplex::new(0., 0.); nu * (nv + 1)];
            let mut ev = vec![WaveComplex::new(0., 0.); (nu + 1) * nv];
            let mut hu = ev.clone();
            let mut hv = eu.clone();
            let mut e_w = vec![WaveComplex::new(0., 0.); (nu + 1) * (nv + 1)];
            let mut wu = vec![0.; eu.len()];
            let mut wv = vec![0.; ev.len()];
            for j in 0..=nv {
                for i in 0..nu {
                    let index = j * nu + i;
                    wu[index] = self.widths[0][i] * self.duals[1][j];
                    if let Some(k) = eu_id(nu, nv, i, j) {
                        eu[index] = WaveComplex::new(vector[k], 0.);
                        hv[index] =
                            (eu[index] * bh - WaveComplex::new(0., 1.) * grad_ez[k]) / (wh * mu);
                    }
                }
            }
            for j in 0..nv {
                for i in 0..=nu {
                    let index = j * (nu + 1) + i;
                    wv[index] = self.duals[0][i] * self.widths[1][j];
                    if let Some(k) = ev_id(nu, nv, i, j) {
                        ev[index] = WaveComplex::new(vector[k], 0.);
                        hu[index] =
                            (-ev[index] * bh + WaveComplex::new(0., 1.) * grad_ez[k]) / (wh * mu);
                    }
                }
            }
            for j in 1..nv {
                for i in 1..nu {
                    e_w[j * (nu + 1) + i] = ez[ew_id(nu, nv, i, j).unwrap()];
                }
            }
            let mut mode = VectorWaveMode {
                frequency_hz,
                spectrum_index: rank,
                shape: [nu, nv],
                beta_per_m: beta,
                beta_hat_per_m: bh,
                eigen_relative_residual: residual,
                e_u: eu,
                e_v: ev,
                h_u: hu,
                h_v: hv,
                e_w,
                h_w: hz.iter().copied().collect(),
                e_u_weights_m2: wu,
                e_v_weights_m2: wv,
            };
            let power = mode.power_w();
            if !power.is_finite() || power <= 0. {
                return Err(
                    "The vector waveguide mode has no positive finite forward real power.".into(),
                );
            }
            let normalization = 1. / power.sqrt();
            for v in mode
                .e_u
                .iter_mut()
                .chain(&mut mode.e_v)
                .chain(&mut mode.h_u)
                .chain(&mut mode.h_v)
                .chain(&mut mode.e_w)
                .chain(&mut mode.h_w)
            {
                *v *= normalization;
            }
            out.push(mode);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn te10_closed_64_cell_value_and_graded_dense_problem() {
        let a = 0.02286;
        let du = a / 64.;
        let mut uniform = guide();
        uniform.u_nodes_m = (0..=64).map(|j| du * j as f64).collect();
        let plan = PreparedRectangularGuide::new(uniform).unwrap();
        let actual = plan.te[0].values[1];
        let closed = (2. / du * (std::f64::consts::PI / 128.).sin()).powi(2);
        assert!((actual / closed - 1.).abs() < 1e-12);

        let mut graded = guide();
        graded.u_nodes_m = (0..8)
            .scan(0., |x, j| {
                let previous = *x;
                *x += if j % 2 == 0 { 1e-4 } else { 1.3e-4 };
                Some(previous)
            })
            .collect();
        graded.v_nodes_m = (0..=4).map(|j| 1e-4 * j as f64).collect();
        let plan = PreparedRectangularGuide::new(graded).unwrap();
        let [dx, dy] = &plan.widths;
        let (nx, ny) = (dx.len(), dy.len());
        let mut k = DMatrix::<f64>::zeros(nx * ny, nx * ny);
        let mut add = |a, b, w| {
            k[(a, a)] += w;
            k[(b, b)] += w;
            k[(a, b)] -= w;
            k[(b, a)] -= w;
        };
        for j in 0..ny {
            for i in 0..nx {
                let id = j * nx + i;
                if i + 1 < nx {
                    add(id, id + 1, 2. * dy[j] / (dx[i] + dx[i + 1]));
                }
                if j + 1 < ny {
                    add(id, id + nx, 2. * dx[i] / (dy[j] + dy[j + 1]));
                }
            }
        }
        for j in 0..nx * ny {
            for i in 0..nx * ny {
                k[(i, j)] /= (dx[i % nx] * dy[i / nx] * dx[j % nx] * dy[j / nx]).sqrt();
            }
        }
        let mut values = SymmetricEigen::new(k).eigenvalues.as_slice().to_vec();
        values.sort_by(f64::total_cmp);
        let fields = plan.solve(ModeFamily::Te, 1, 0, 260e9).unwrap();
        let err = (fields.cutoff_eigenvalue_per_m2 / values[1] - 1.).abs();
        assert!(err < 1e-10, "{err:.17e}");
        assert!((fields.power_w() - 1.).abs() < 1e-10);
        println!(
            "U1 uniform kc2 relation {:.17e}; graded dense relation {err:.17e}",
            (actual / closed - 1.).abs()
        );
    }

    #[test]
    fn lossless_guide_beta_stays_exactly_real_over_frozen_band() {
        let d = 0.02286 / 64.;
        let prepared = PreparedRectangularGuide::new(RectangularGuide {
            u_nodes_m: (0..=64).map(|j| j as f64 * d).collect(),
            v_nodes_m: (0..=32).map(|j| j as f64 * d).collect(),
            longitudinal_step_m: d,
            dt_s: 0.95 * d * (VACUUM_EPSILON * VACUUM_MU / 3.).sqrt(),
            epsilon_r: 1.,
            mu_r: 1.,
            conductivity_s_m: 0.,
        })
        .unwrap();
        for i in 82..=124 {
            let mode = prepared
                .solve(ModeFamily::Te, 1, 0, i as f64 * 1e8)
                .unwrap();
            assert_eq!(mode.beta_per_m.im.to_bits(), 0);
            assert!((mode.power_w() - 1.).abs() < 1e-10);
        }
    }
    fn guide() -> RectangularGuide {
        RectangularGuide {
            u_nodes_m: (0..=30).map(|i| i as f64 * 0.0001).collect(),
            v_nodes_m: (0..=15).map(|i| i as f64 * 0.0001).collect(),
            longitudinal_step_m: 0.0001,
            dt_s: 1.5e-13,
            epsilon_r: 1.,
            mu_r: 1.,
            conductivity_s_m: 0.,
        }
    }
    #[test]
    fn te10_matches_discrete_dispersion_and_one_watt() {
        let g = guide();
        let mode = solve_rectangular(&g, ModeFamily::Te, 1, 0, 70e9).unwrap();
        let dx = g.u_nodes_m[1] - g.u_nodes_m[0];
        let kc = 2. / dx * (std::f64::consts::PI / (2. * 30.)).sin();
        let wh = 2. * (std::f64::consts::PI * 70e9 * g.dt_s).sin() / g.dt_s;
        let bh = (wh * wh * VACUUM_MU * VACUUM_EPSILON - kc * kc).sqrt();
        let beta = 2. / g.longitudinal_step_m * (bh * g.longitudinal_step_m / 2.).asin();
        assert!((mode.beta_per_m.re / beta - 1.).abs() < 1e-11);
        assert!((mode.cutoff_eigenvalue_per_m2 / (kc * kc) - 1.).abs() < 1e-11);
        assert!((mode.power_w() - 1.).abs() < 2e-14);
        assert!(mode.eigen_relative_residual < 1e-12);
        println!(
            "TE10 discrete beta relative error={:.16e}, power error={:.16e}, eigen residual={:.16e}",
            (mode.beta_per_m.re / beta - 1.).abs(),
            (mode.power_w() - 1.).abs(),
            mode.eigen_relative_residual
        );
        assert!(mode.e_u.iter().all(|v| v.norm() == 0.));
        assert!(mode.e_v.iter().any(|v| v.norm() > 0.));
    }
    #[test]
    fn tm11_and_graded_te_are_power_normalized() {
        let mut g = guide();
        let tm = solve_rectangular(&g, ModeFamily::Tm, 1, 1, 150e9).unwrap();
        assert!((tm.power_w() - 1.).abs() < 2e-14);
        assert!(tm.eigen_relative_residual < 1e-12);
        for (i, x) in g.u_nodes_m.iter_mut().enumerate() {
            *x = 0.003 * (i as f64 / 30.).powf(1.2);
        }
        g.dt_s = 5e-14;
        let te = solve_rectangular(&g, ModeFamily::Te, 1, 0, 70e9).unwrap();
        assert!((te.power_w() - 1.).abs() < 2e-14);
        assert!(te.eigen_relative_residual < 1e-12);
    }
    #[test]
    fn conductive_guide_is_passive_and_reuses_eigenbasis() {
        let mut g = guide();
        g.conductivity_s_m = 0.01;
        let prepared = PreparedRectangularGuide::new(g).unwrap();
        let a = prepared.solve(ModeFamily::Te, 1, 0, 70e9).unwrap();
        let b = prepared.solve(ModeFamily::Te, 1, 0, 80e9).unwrap();
        assert!(a.beta_per_m.im < 0. && b.beta_per_m.im < 0.);
        assert!(a.beta_per_m.re < b.beta_per_m.re);
        assert_eq!(a.cutoff_eigenvalue_per_m2, b.cutoff_eigenvalue_per_m2);
        assert!((a.power_w() - 1.).abs() < 2e-14);
    }
    #[test]
    fn graded_mode_fields_satisfy_staggered_longitudinal_curls() {
        let mut g = guide();
        for (i, x) in g.u_nodes_m.iter_mut().enumerate() {
            *x = 0.003 * (i as f64 / 30.).powf(1.1);
        }
        g.dt_s = 5e-14;
        let p = PreparedRectangularGuide::new(g.clone()).unwrap();
        for family in [ModeFamily::Te, ModeFamily::Tm] {
            let mode = p.solve(family, 1, 1, 150e9).unwrap();
            let [nu, nv] = mode.shape;
            let wh = 2. * (std::f64::consts::PI * 150e9 * g.dt_s).sin() / g.dt_s;
            let mut error = 0f64;
            let mut reference = 0f64;
            match family {
                ModeFamily::Te => {
                    for j in 0..nv {
                        for i in 0..nu {
                            let curl = (mode.e_v[j * (nu + 1) + i + 1]
                                - mode.e_v[j * (nu + 1) + i])
                                / p.widths[0][i]
                                - (mode.e_u[(j + 1) * nu + i] - mode.e_u[j * nu + i])
                                    / p.widths[1][j];
                            let expected = WaveComplex::new(0., -wh * VACUUM_MU)
                                * mode.scalar_longitudinal[j * nu + i];
                            error = error.max((curl - expected).norm());
                            reference = reference.max(expected.norm());
                        }
                    }
                }
                ModeFamily::Tm => {
                    for j in 1..nv {
                        for i in 1..nu {
                            let curl = (mode.h_v[j * nu + i] - mode.h_v[j * nu + i - 1])
                                / p.duals[0][i]
                                - (mode.h_u[j * (nu + 1) + i] - mode.h_u[(j - 1) * (nu + 1) + i])
                                    / p.duals[1][j];
                            let expected = WaveComplex::new(0., wh * VACUUM_EPSILON)
                                * mode.scalar_longitudinal[j * (nu + 1) + i];
                            error = error.max((curl - expected).norm());
                            reference = reference.max(expected.norm());
                        }
                    }
                }
                ModeFamily::Tem => unreachable!(),
            }
            assert!(
                error / reference < 1e-10,
                "{family:?} residual {}",
                error / reference
            );
            println!(
                "{family:?} graded longitudinal curl residual={:.16e}",
                error / reference
            );
        }
    }
    fn vector_section() -> VectorCrossSection {
        let nu = 8;
        let nv = 5;
        VectorCrossSection {
            u_nodes_m: (0..=nu).map(|i| i as f64 * 0.0005).collect(),
            v_nodes_m: (0..=nv).map(|i| i as f64 * 0.0004).collect(),
            longitudinal_step_m: 0.0002,
            dt_s: 1e-13,
            epsilon_u_r: vec![1.; nu * (nv + 1)],
            epsilon_v_r: vec![1.; (nu + 1) * nv],
            epsilon_w_r: vec![1.; (nu + 1) * (nv + 1)],
            mu_r: 1.,
        }
    }
    #[test]
    fn full_vector_uniform_limit_includes_independent_degenerate_modes() {
        let section = vector_section();
        let p = PreparedVectorGuide::new(section.clone()).unwrap();
        let modes = p.solve(110e9, 5).unwrap();
        let wh = 2. * (std::f64::consts::PI * 110e9 * section.dt_s).sin() / section.dt_s;
        let k2 = wh * wh * VACUUM_MU * VACUUM_EPSILON;
        let mut expected = Vec::new();
        for m in 0..8 {
            for n in 0..5 {
                let transverse = (2. / 0.0005 * (std::f64::consts::PI * m as f64 / 16.).sin())
                    .powi(2)
                    + (2. / 0.0004 * (std::f64::consts::PI * n as f64 / 10.).sin()).powi(2);
                if m + n > 0 {
                    expected.push(k2 - transverse);
                }
                if m > 0 && n > 0 {
                    expected.push(k2 - transverse);
                }
            }
        }
        expected.sort_by(|a, b| b.total_cmp(a));
        for (mode, exact) in modes.iter().zip(&expected) {
            assert!((mode.beta_hat_per_m.powi(2) / exact - 1.).abs() < 1e-10);
            assert!((mode.power_w() - 1.).abs() < 1e-12);
            assert!(mode.eigen_relative_residual < 1e-10);
        }
        println!(
            "vector uniform max discrete beta-squared relative error={:.16e}, max eigen residual={:.16e}",
            modes
                .iter()
                .zip(&expected)
                .map(|(m, e)| (m.beta_hat_per_m.powi(2) / e - 1.).abs())
                .fold(0f64, f64::max),
            modes
                .iter()
                .map(|m| m.eigen_relative_residual)
                .fold(0f64, f64::max)
        );
        let a = &modes[3];
        let b = &modes[4];
        let dot: f64 = a
            .e_u
            .iter()
            .chain(&a.e_v)
            .zip(b.e_u.iter().chain(&b.e_v))
            .map(|(x, y)| (x.conj() * y).re)
            .sum();
        let na: f64 = a.e_u.iter().chain(&a.e_v).map(|x| x.norm_sqr()).sum();
        let nb: f64 = b.e_u.iter().chain(&b.e_v).map(|x| x.norm_sqr()).sum();
        assert!(dot.abs() / (na * nb).sqrt() < 1e-8);
    }
    #[test]
    fn inhomogeneous_vector_fields_satisfy_transverse_maxwell_equations() {
        let mut s = vector_section();
        for (i, x) in s.u_nodes_m.iter_mut().enumerate() {
            *x = 0.004 * (i as f64 / 8.).powf(1.15);
        }
        for j in 0..=5 {
            for i in 0..8 {
                s.epsilon_u_r[j * 8 + i] = if i < 4 { 2. } else { 4. };
            }
        }
        for j in 0..5 {
            for i in 0..=8 {
                s.epsilon_v_r[j * 9 + i] = if i < 4 {
                    2.
                } else if i == 4 {
                    3.
                } else {
                    4.
                };
            }
        }
        for j in 0..=5 {
            for i in 0..=8 {
                s.epsilon_w_r[j * 9 + i] = if i < 4 {
                    2.
                } else if i == 4 {
                    3.
                } else {
                    4.
                };
            }
        }
        let p = PreparedVectorGuide::new(s.clone()).unwrap();
        let modes = p.solve(80e9, 4).unwrap();
        let wh = 2. * (std::f64::consts::PI * 80e9 * s.dt_s).sin() / s.dt_s;
        for m in modes {
            let mut error = 0f64;
            let mut reference = 0f64;
            for j in 1..5 {
                for i in 0..8 {
                    let k = j * 8 + i;
                    let actual = (m.h_w[j * 8 + i] - m.h_w[(j - 1) * 8 + i]) / p.duals[1][j]
                        + WaveComplex::new(0., m.beta_hat_per_m) * m.h_v[k];
                    let expected =
                        WaveComplex::new(0., wh * VACUUM_EPSILON * s.epsilon_u_r[k]) * m.e_u[k];
                    error = error.max((actual - expected).norm());
                    reference = reference.max(expected.norm());
                }
            }
            for j in 0..5 {
                for i in 1..8 {
                    let k = j * 9 + i;
                    let actual = -(m.h_w[j * 8 + i] - m.h_w[j * 8 + i - 1]) / p.duals[0][i]
                        - WaveComplex::new(0., m.beta_hat_per_m) * m.h_u[k];
                    let expected =
                        WaveComplex::new(0., wh * VACUUM_EPSILON * s.epsilon_v_r[k]) * m.e_v[k];
                    error = error.max((actual - expected).norm());
                    reference = reference.max(expected.norm());
                }
            }
            assert!(
                error / reference < 1e-9,
                "transverse Maxwell residual {}",
                error / reference
            );
            println!(
                "inhomogeneous graded vector mode {} Maxwell residual={:.16e}, power error={:.16e}",
                m.spectrum_index,
                error / reference,
                (m.power_w() - 1.).abs()
            );
            assert!((m.power_w() - 1.).abs() < 1e-12);
        }
    }
    #[test]
    fn invalid_cutoff_and_unrepresented_modes_are_refused() {
        let p = PreparedRectangularGuide::new(guide()).unwrap();
        assert!(
            p.solve(ModeFamily::Te, 1, 0, 1e9)
                .unwrap_err()
                .contains("cutoff")
        );
        assert!(p.solve(ModeFamily::Te, 0, 0, 70e9).is_err());
        assert!(p.solve(ModeFamily::Tm, 1, 0, 70e9).is_err());
        assert!(p.solve(ModeFamily::Te, 30, 0, 70e9).is_err());
        let mut g = guide();
        g.dt_s = 1.;
        assert!(
            PreparedRectangularGuide::new(g)
                .unwrap_err()
                .contains("CFL")
        );
    }
}
