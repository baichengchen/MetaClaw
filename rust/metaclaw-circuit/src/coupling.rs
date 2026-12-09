//! Causal passive EM terminal coupling with an explicit storage certificate.
//!
//! i = C z + D v + E dv/dt, dz/dt = A z + B v. The full storage
//! state participates in DAE restart; no RF-only sample supplies a DC model.
use crate::{DaeModel, Error, Result, finite};
use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
mod budget;
pub use budget::CouplingResourceLimits;
pub mod coax;
pub mod extraction;
pub mod fit;
pub mod foster;
pub mod poles;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub geometry_id: String,
    pub extraction_id: String,
    pub circuit_id: String,
    pub port_names: Vec<String>,
    pub reference_planes: Vec<String>,
    pub reference_ohms: Vec<f64>,
    pub wave_convention: String,
}
impl Binding {
    pub fn validate(&self, ports: usize) -> Result<()> {
        if [&self.geometry_id, &self.extraction_id, &self.circuit_id]
            .iter()
            .any(|s| s.trim().is_empty())
            || self.port_names.len() != ports
            || self.reference_planes.len() != ports
            || self.reference_ohms.len() != ports
            || self.wave_convention != "power-rms:+jwt"
            || self.port_names.iter().any(|s| s.trim().is_empty())
            || self.reference_planes.iter().any(|s| s.trim().is_empty())
            || self
                .reference_ohms
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidInput("EM/circuit binding".into()));
        }
        for (i, name) in self.port_names.iter().enumerate() {
            if self.port_names[..i].contains(name) {
                return Err(Error::InvalidInput("duplicate EM port".into()));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalPair {
    pub positive: usize,
    pub negative: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassiveStateSpace {
    pub ports: usize,
    pub states: usize,
    /// Row-major real matrices with explicit SI state units supplied by producer.
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
    pub e: Vec<f64>,
    /// Positive-definite P; storage = (z^T P z + v^T E v)/2.
    pub storage: Vec<f64>,
    pub state_units: Vec<String>,
    pub minimum_hz: f64,
    pub maximum_hz: f64,
    pub dc_valid: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PortPower {
    pub frequency_hz: f64,
    pub currents_rms_a: Vec<crate::hb::Fourier>,
    /// Net real power entering all declared ports. This includes every modeled
    /// dissipative/radiative channel together; it is not material loss alone.
    pub entering_w: f64,
    pub numerical_roundoff_w: f64,
}

/// Correlated inner-device primitives plus the complete passive augmented-DAE
/// covariance. Passive loss is at one explicitly supplied equilibrium temperature.
pub struct CoupledNoise<'a, M: DaeModel, N: crate::periodic::NoiseModel> {
    model: &'a CoupledModel<M>,
    inner: &'a N,
    passive_covariance: Vec<f64>,
    passive_equations: Vec<usize>,
    names: Vec<String>,
    inner_channels: usize,
}
impl<M: DaeModel, N: crate::periodic::NoiseModel> crate::periodic::NoiseModel
    for CoupledNoise<'_, M, N>
{
    fn channel_names(&self) -> Vec<String> {
        self.names.clone()
    }
    fn stationary_covariance(&self, frequency_hz: f64) -> Result<Vec<Vec<Complex64>>> {
        self.model.admit_frequencies(&[frequency_hz])?;
        let inner = self.inner.stationary_covariance(frequency_hz)?;
        let k = self.inner_channels;
        if inner.len() != k || inner.iter().any(|row| row.len() != k) {
            return Err(Error::Dimension);
        }
        let total = self.names.len();
        let n = self.model.dimension();
        let mut result = vec![vec![Complex64::new(0., 0.); total]; total];
        for i in 0..k {
            for j in 0..k {
                result[i][j] = inner[i][j];
            }
        }
        for (i, &row) in self.passive_equations.iter().enumerate() {
            for (j, &column) in self.passive_equations.iter().enumerate() {
                result[k + i][k + j] =
                    Complex64::new(self.passive_covariance[row * n + column], 0.);
            }
        }
        Ok(result)
    }
    fn coupling(
        &self,
        time_s: f64,
        state: &[f64],
        frequency_hz: f64,
    ) -> Result<Vec<Vec<Complex64>>> {
        if state.len() != self.model.dimension() {
            return Err(Error::Dimension);
        }
        finite(state)?;
        self.model.admit_frequencies(&[frequency_hz])?;
        let n = self.model.core_dimension();
        let k = self.inner_channels;
        let inner = self.inner.coupling(time_s, &state[..n], frequency_hz)?;
        if inner.len() != n || inner.iter().any(|row| row.len() != k) {
            return Err(Error::Dimension);
        }
        let total = self.model.dimension();
        let mut result = vec![vec![Complex64::new(0., 0.); self.names.len()]; total];
        for i in 0..n {
            for j in 0..k {
                result[i][j] = inner[i][j];
            }
        }
        for (i, &equation) in self.passive_equations.iter().enumerate() {
            result[equation][k + i] = Complex64::new(1., 0.);
        }
        Ok(result)
    }
}
fn symmetric_psd(matrix: &[f64], n: usize, strict: bool) -> Result<()> {
    finite(matrix)?;
    if matrix.len() != n * n {
        return Err(Error::Dimension);
    }
    if n == 0 {
        return Ok(());
    }
    // Congruent diagonal equilibration preserves inertia while removing mixed
    // state/port units. A large stable state must not hide active conductance.
    let tolerance = 128. * f64::EPSILON * n as f64;
    let mut scaled = vec![0.; n * n];
    for i in 0..n {
        let diagonal = matrix[i * n + i];
        if diagonal < 0. || (strict && diagonal == 0.) {
            return Err(Error::InvalidInput(
                "negative or singular storage diagonal".into(),
            ));
        }
        if diagonal == 0. && (0..n).any(|j| matrix[i * n + j] != 0. || matrix[j * n + i] != 0.) {
            return Err(Error::InvalidInput(
                "nonzero coupling on zero storage diagonal".into(),
            ));
        }
    }
    for i in 0..n {
        for j in 0..n {
            let scale_i = matrix[i * n + i].sqrt();
            let scale_j = matrix[j * n + j].sqrt();
            if scale_i > 0. && scale_j > 0. {
                let a = matrix[i * n + j] / scale_i / scale_j;
                let b = matrix[j * n + i] / scale_j / scale_i;
                if !a.is_finite() || !b.is_finite() {
                    return Err(Error::NonFinite);
                }
                if (a - b).abs() > tolerance * a.abs().max(b.abs()).max(1.) {
                    return Err(Error::InvalidInput(
                        "nonsymmetric storage certificate".into(),
                    ));
                }
                scaled[i * n + j] = 0.5 * a + 0.5 * b;
            }
        }
    }
    let eigen = SymmetricEigen::new(DMatrix::from_row_slice(n, n, &scaled));
    if eigen.eigenvalues.iter().any(|v| {
        !v.is_finite()
            || if strict {
                *v <= tolerance
            } else {
                *v < -tolerance
            }
    }) {
        return Err(Error::InvalidInput("nonpassive storage certificate".into()));
    }
    Ok(())
}
impl PassiveStateSpace {
    pub fn validate(&self) -> Result<()> {
        self.validate_with_limits(&CouplingResourceLimits::default())
    }
    pub fn validate_with_limits(&self, limits: &CouplingResourceLimits) -> Result<()> {
        limits.validate()?;
        let (n, p) = (self.states, self.ports);
        if p == 0 || p > 32 || n > limits.maximum_passive_states {
            return Err(Error::Budget);
        }
        if self.a.len() != n * n
            || self.b.len() != n * p
            || self.c.len() != p * n
            || self.d.len() != p * p
            || self.e.len() != p * p
            || self.storage.len() != n * n
            || self.state_units.len() != n
        {
            return Err(Error::Dimension);
        }
        for values in [&self.a, &self.b, &self.c, &self.d, &self.e, &self.storage] {
            finite(values)?;
        }
        if self.state_units.iter().any(|s| s.trim().is_empty())
            || !self.minimum_hz.is_finite()
            || !self.maximum_hz.is_finite()
            || self.minimum_hz < 0.
            || self.maximum_hz <= self.minimum_hz
        {
            return Err(Error::InvalidInput("state-space units or coverage".into()));
        }
        symmetric_psd(&self.storage, n, true)?;
        symmetric_psd(&self.e, p, false)?;
        // Positive-real KYP certificate, retaining cross-port/state couplings.
        let k = n + p;
        let mut w = vec![0.; k * k];
        for i in 0..n {
            for j in 0..n {
                for h in 0..n {
                    w[i * k + j] -= self.a[h * n + i] * self.storage[h * n + j]
                        + self.storage[i * n + h] * self.a[h * n + j];
                }
            }
        }
        for i in 0..n {
            for j in 0..p {
                let mut value = self.c[j * n + i];
                for h in 0..n {
                    value -= self.storage[i * n + h] * self.b[h * p + j];
                }
                w[i * k + n + j] = value;
                w[(n + j) * k + i] = value;
            }
        }
        for i in 0..p {
            for j in 0..p {
                w[(n + i) * k + n + j] = self.d[i * p + j] + self.d[j * p + i];
            }
        }
        symmetric_psd(&w, k, false)
    }
    pub fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
        self.admit_frequencies_with_limits(frequencies, &CouplingResourceLimits::default())
    }
    pub fn admit_frequencies_with_limits(
        &self,
        frequencies: &[f64],
        limits: &CouplingResourceLimits,
    ) -> Result<()> {
        self.validate_with_limits(limits)?;
        self.admit_frequency_coverage(frequencies, limits)
    }
    // Call only after validating this exact model and limits. PreparedAdmittance
    // holds an immutable borrow; CoupledModel owns a private immutable copy.
    // Keep query/resource checks live without repeating their fixed KYP proof.
    fn admit_frequency_coverage(
        &self,
        frequencies: &[f64],
        limits: &CouplingResourceLimits,
    ) -> Result<()> {
        limits.validate()?;
        if self.ports == 0 || self.ports > 32 || self.states > limits.maximum_passive_states {
            return Err(Error::Budget);
        }
        if frequencies.is_empty() {
            return Err(Error::InvalidInput(
                "explicit frequency coverage required".into(),
            ));
        }
        for &frequency in frequencies {
            let f = frequency.abs();
            if !f.is_finite()
                || if f == 0. {
                    !self.dc_valid
                } else {
                    f < self.minimum_hz || f > self.maximum_hz
                }
            {
                return Err(Error::Unsupported(format!(
                    "EM frequency coverage: {frequency} Hz"
                )));
            }
        }
        Ok(())
    }
    pub fn admittance(&self, frequency_hz: f64) -> Result<Vec<Complex64>> {
        self.admittance_with_limits(frequency_hz, &CouplingResourceLimits::default())
    }
    pub fn admittance_with_limits(
        &self,
        frequency_hz: f64,
        limits: &CouplingResourceLimits,
    ) -> Result<Vec<Complex64>> {
        self.admit_frequencies_with_limits(&[frequency_hz], limits)?;
        self.admittance_validated(frequency_hz)
    }
    /// Validate the fixed model once before a dense extraction/holdout sweep.
    pub fn prepare_admittance(&self) -> Result<PreparedAdmittance<'_>> {
        self.prepare_admittance_with_limits(&CouplingResourceLimits::default())
    }
    pub fn prepare_admittance_with_limits(
        &self,
        limits: &CouplingResourceLimits,
    ) -> Result<PreparedAdmittance<'_>> {
        self.validate_with_limits(limits)?;
        Ok(PreparedAdmittance {
            model: self,
            limits: *limits,
        })
    }
    pub fn port_power(&self, frequency_hz: f64, voltages_rms_v: &[Complex64]) -> Result<PortPower> {
        self.port_power_with_limits(
            frequency_hz,
            voltages_rms_v,
            &CouplingResourceLimits::default(),
        )
    }
    pub fn port_power_with_limits(
        &self,
        frequency_hz: f64,
        voltages_rms_v: &[Complex64],
        limits: &CouplingResourceLimits,
    ) -> Result<PortPower> {
        if voltages_rms_v.len() != self.ports {
            return Err(Error::Dimension);
        }
        if voltages_rms_v
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        let y = self.admittance_with_limits(frequency_hz, limits)?;
        let currents = (0..self.ports)
            .map(|i| {
                (0..self.ports)
                    .map(|j| y[i * self.ports + j] * voltages_rms_v[j])
                    .sum::<Complex64>()
            })
            .collect::<Vec<_>>();
        let mut entering = 0.;
        let mut scale = 0.;
        for (v, i) in voltages_rms_v.iter().zip(&currents) {
            let power = v.conj() * i;
            entering += power.re;
            scale += v.norm() * i.norm();
        }
        let roundoff = 256. * f64::EPSILON * (self.ports as f64) * scale;
        if !entering.is_finite()
            || !roundoff.is_finite()
            || currents
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        if entering < -roundoff {
            return Err(Error::InvalidInput("negative passive port power".into()));
        }
        Ok(PortPower {
            frequency_hz,
            currents_rms_a: currents.into_iter().map(crate::hb::Fourier::from).collect(),
            entering_w: entering,
            numerical_roundoff_w: roundoff,
        })
    }
    fn admittance_validated(&self, frequency_hz: f64) -> Result<Vec<Complex64>> {
        let (n, p) = (self.states, self.ports);
        let s = Complex64::new(0., std::f64::consts::TAU * frequency_hz);
        let mut y: Vec<_> = self
            .d
            .iter()
            .zip(&self.e)
            .map(|(&d, &e)| Complex64::new(d, 0.) + s * e)
            .collect();
        if n > 0 {
            let matrix = DMatrix::from_fn(
                n,
                n,
                |i, j| if i == j { s } else { Complex64::default() } - self.a[i * n + j],
            );
            let b = DMatrix::from_fn(n, p, |i, j| Complex64::new(self.b[i * p + j], 0.));
            let z = matrix.lu().solve(&b).ok_or(Error::Singular)?;
            for i in 0..p {
                for j in 0..p {
                    for h in 0..n {
                        y[i * p + j] += self.c[i * n + h] * z[(h, j)];
                    }
                }
            }
        }
        if y.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(y)
    }
    /// Withheld extraction comparison; caller freezes tolerance before fitting.
    pub fn verify_sample(
        &self,
        frequency_hz: f64,
        expected: &[Complex64],
        absolute_tolerance_s: f64,
    ) -> Result<f64> {
        self.verify_sample_with_limits(
            frequency_hz,
            expected,
            absolute_tolerance_s,
            &CouplingResourceLimits::default(),
        )
    }
    pub fn verify_sample_with_limits(
        &self,
        frequency_hz: f64,
        expected: &[Complex64],
        absolute_tolerance_s: f64,
        limits: &CouplingResourceLimits,
    ) -> Result<f64> {
        if expected.len() != self.ports * self.ports
            || !absolute_tolerance_s.is_finite()
            || absolute_tolerance_s <= 0.
            || expected
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::InvalidInput("EM comparison sample".into()));
        }
        let actual = self.admittance_with_limits(frequency_hz, limits)?;
        let error = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0., f64::max);
        if error > absolute_tolerance_s {
            return Err(Error::NonConverged {
                stage: "withheld EM admittance".into(),
                residual: error,
            });
        }
        Ok(error)
    }
}

/// Immutable validated realization. Frequency and finite-result gates remain
/// active on every query; only the unchanged storage proof is reused.
pub struct PreparedAdmittance<'a> {
    model: &'a PassiveStateSpace,
    limits: CouplingResourceLimits,
}
impl PreparedAdmittance<'_> {
    pub fn resource_limits(&self) -> CouplingResourceLimits {
        self.limits
    }
    pub fn admittance(&self, frequency_hz: f64) -> Result<Vec<Complex64>> {
        self.model
            .admit_frequency_coverage(&[frequency_hz], &self.limits)?;
        self.model.admittance_validated(frequency_hz)
    }
}

/// Real-reference RMS power waves, currents entering the passive network.
pub fn scattering_to_admittance(s: &[Complex64], zref: &[f64]) -> Result<Vec<Complex64>> {
    let n = zref.len();
    if n == 0 || n > 32 || s.len() != n * n {
        return Err(Error::Dimension);
    }
    if zref.iter().any(|v| !v.is_finite() || *v <= 0.)
        || s.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let matrix = DMatrix::from_row_slice(n, n, s);
    if matrix
        .clone()
        .svd(false, false)
        .singular_values
        .iter()
        .any(|v| *v > 1. + 1e-9)
    {
        return Err(Error::InvalidInput(
            "active sampled S-parameter block".into(),
        ));
    }
    let identity = DMatrix::<Complex64>::identity(n, n);
    let denominator = &identity + &matrix;
    let singular = denominator.clone().svd(false, false).singular_values;
    if singular.min() <= 0. || singular.max() / singular.min() > 1e12 {
        return Err(Error::Singular);
    }
    let y = denominator
        .lu()
        .solve(&(&identity - &matrix))
        .ok_or(Error::Singular)?;
    let mut out = vec![Complex64::default(); n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = y[(i, j)] / (zref[i].sqrt() * zref[j].sqrt());
        }
    }
    if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(out)
}

pub struct CoupledModel<M> {
    inner: M,
    // Construction validates the owned block with these exact limits. Neither
    // has a mutable accessor, so frequency queries can reuse that storage proof.
    block: PassiveStateSpace,
    terminals: Vec<TerminalPair>,
    pub binding: Binding,
    limits: CouplingResourceLimits,
}
impl<M: DaeModel> CoupledModel<M> {
    pub fn noise<'a, N: crate::periodic::NoiseModel>(
        &'a self,
        inner: &'a N,
        temperature_k: f64,
    ) -> Result<CoupledNoise<'a, M, N>> {
        self.noise_with_channel_limit(inner, temperature_k, 64)
    }
    /// Explicit bounded capacity for every original and passive correlated
    /// primitive. The default remains64; no positive loss mode is omitted.
    pub fn noise_with_channel_limit<'a, N: crate::periodic::NoiseModel>(
        &'a self,
        inner: &'a N,
        temperature_k: f64,
        maximum_channels: usize,
    ) -> Result<CoupledNoise<'a, M, N>> {
        if maximum_channels == 0 || maximum_channels > self.limits.maximum_noise_channels {
            return Err(Error::Budget);
        }
        let device_names = inner.channel_names();
        if device_names
            .iter()
            .enumerate()
            .any(|(i, s)| s.trim().is_empty() || s.len() > 1000 || device_names[..i].contains(s))
        {
            return Err(Error::InvalidInput(
                "unique inner physical noise primitives".into(),
            ));
        }
        let inner_channels = device_names.len();
        let passive_covariance = self.equilibrium_noise_covariance_rhs_two_sided(temperature_k)?;
        let dimension = self.dimension();
        let passive_equations: Vec<usize> = (0..dimension)
            .filter(|&i| passive_covariance[i * dimension + i] > 0.)
            .collect();
        for i in 0..dimension {
            if passive_covariance[i * dimension + i] < 0.
                || passive_covariance[i * dimension + i] == 0.
                    && (0..dimension).any(|j| passive_covariance[i * dimension + j] != 0.)
            {
                return Err(Error::InvalidInput(
                    "zero passive covariance diagonal has cross forcing".into(),
                ));
            }
        }
        if inner_channels + passive_equations.len() > maximum_channels {
            return Err(Error::Budget);
        }
        if inner_channels + passive_equations.len() == 0 {
            return Err(Error::InvalidInput(
                "at least one declared physical noise primitive".into(),
            ));
        }
        let mut names: Vec<String> = device_names.iter().map(|n| format!("inner/{n}")).collect();
        names.extend(
            passive_equations
                .iter()
                .map(|i| format!("passive_em/equation_rhs/{i}")),
        );
        Ok(CoupledNoise {
            model: self,
            inner,
            passive_covariance,
            passive_equations,
            names,
            inner_channels,
        })
    }
    pub fn new(
        inner: M,
        block: PassiveStateSpace,
        terminals: Vec<TerminalPair>,
        binding: Binding,
        frequencies: &[f64],
    ) -> Result<Self> {
        Self::new_with_limits(
            inner,
            block,
            terminals,
            binding,
            frequencies,
            CouplingResourceLimits::default(),
        )
    }
    pub fn new_with_limits(
        inner: M,
        block: PassiveStateSpace,
        terminals: Vec<TerminalPair>,
        binding: Binding,
        frequencies: &[f64],
        limits: CouplingResourceLimits,
    ) -> Result<Self> {
        block.admit_frequencies_with_limits(frequencies, &limits)?;
        binding.validate(block.ports)?;
        let n = inner.dimension();
        if n == 0
            || n.checked_add(block.states).ok_or(Error::Budget)? > 256
            || terminals.len() != block.ports
        {
            return Err(Error::Dimension);
        }
        for t in &terminals {
            if t.positive >= n || t.negative.is_some_and(|v| v >= n || v == t.positive) {
                return Err(Error::InvalidInput(
                    "EM differential terminal mapping".into(),
                ));
            }
        }
        Ok(Self {
            inner,
            block,
            terminals,
            binding,
            limits,
        })
    }
    pub fn resource_limits(&self) -> CouplingResourceLimits {
        self.limits
    }
    pub fn core_dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Equilibrium thermal-noise covariance of this passive block's full DAE
    /// RHS, TWO-SIDED per Hz. All modeled loss channels must share the explicitly
    /// supplied temperature. Device noise from `inner` is not included.
    ///
    /// For KYP matrix W and storage P, Q=kBT*L*W*L^T. L maps P^-1 into the
    /// state RHS and port incidence into core KCL. Its nonzero cross covariance
    /// is essential when C != B^T P. Eliminating the states yields the
    /// equilibrium short-circuit current CSD kBT*(Y+Y^H), not 4kBT Re(Y).
    pub fn equilibrium_noise_covariance_rhs_two_sided(
        &self,
        temperature_k: f64,
    ) -> Result<Vec<f64>> {
        if !temperature_k.is_finite() || temperature_k <= 0. {
            return Err(Error::InvalidInput(
                "positive equilibrium temperature for every passive loss channel".into(),
            ));
        }
        self.block.validate_with_limits(&self.limits)?;
        let n = self.block.states;
        let p = self.block.ports;
        let k = n + p;
        let total = self.dimension();
        let core = self.core_dimension();
        let a = DMatrix::from_row_slice(n, n, &self.block.a);
        let b = DMatrix::from_row_slice(n, p, &self.block.b);
        let c = DMatrix::from_row_slice(p, n, &self.block.c);
        let d = DMatrix::from_row_slice(p, p, &self.block.d);
        let storage = DMatrix::from_row_slice(n, n, &self.block.storage);
        let inverse = if n == 0 {
            DMatrix::zeros(0, 0)
        } else {
            storage.clone().lu().try_inverse().ok_or(Error::Singular)?
        };
        let zz = -(a.transpose() * &storage + &storage * &a);
        let zp = c.transpose() - &storage * &b;
        let mut w = DMatrix::zeros(k, k);
        for i in 0..n {
            for j in 0..n {
                w[(i, j)] = zz[(i, j)];
            }
            for j in 0..p {
                w[(i, n + j)] = zp[(i, j)];
                w[(n + j, i)] = zp[(i, j)];
            }
        }
        for i in 0..p {
            for j in 0..p {
                w[(n + i, n + j)] = d[(i, j)] + d[(j, i)];
            }
        }
        let mut lift = DMatrix::zeros(total, k);
        for i in 0..n {
            for j in 0..n {
                lift[(core + i, j)] = inverse[(i, j)];
            }
        }
        for (port, t) in self.terminals.iter().enumerate() {
            lift[(t.positive, n + port)] += 1.;
            if let Some(i) = t.negative {
                lift[(i, n + port)] -= 1.;
            }
        }
        let covariance = (lift.clone() * w * lift.transpose()) * (1.380_649e-23 * temperature_k);
        let mut out = vec![0.; total * total];
        for i in 0..total {
            for j in 0..total {
                out[i * total + j] = 0.5 * covariance[(i, j)] + 0.5 * covariance[(j, i)];
            }
        }
        finite(&out)?;
        Ok(out)
    }
    fn extend_probe_jacobian(
        &self,
        mut entries: crate::JacobianEntries,
    ) -> Result<Option<crate::JacobianEntries>> {
        let n = self.inner.dimension();
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        entries.dimension = self.dimension();
        let p = self.block.ports;
        let m = self.block.states;
        let incidence = |i: usize| {
            let t = &self.terminals[i];
            let mut v = vec![(t.positive, 1.)];
            if let Some(j) = t.negative {
                v.push((j, -1.));
            }
            v
        };
        for i in 0..p {
            for j in 0..p {
                for (r, rs) in incidence(i) {
                    for (c, cs) in incidence(j) {
                        entries
                            .charge
                            .push((r, c, rs * cs * self.block.e[i * p + j]));
                        entries
                            .current
                            .push((r, c, rs * cs * self.block.d[i * p + j]));
                    }
                }
            }
            for j in 0..m {
                for (r, s) in incidence(i) {
                    entries
                        .current
                        .push((r, n + j, s * self.block.c[i * m + j]));
                }
            }
        }
        for i in 0..m {
            entries.charge.push((n + i, n + i, 1.));
            for j in 0..m {
                entries
                    .current
                    .push((n + i, n + j, -self.block.a[i * m + j]));
            }
            for j in 0..p {
                for (c, s) in incidence(j) {
                    entries
                        .current
                        .push((n + i, c, -s * self.block.b[i * p + j]));
                }
            }
        }
        crate::derivatives::validate_entries(&entries)?;
        Ok(Some(entries))
    }
    fn add_probe_linear_current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.inner.dimension();
        let p = self.block.ports;
        let m = self.block.states;
        let v = self.voltages(x);
        let z = &x[n..];
        let port: Vec<f64> = (0..p)
            .map(|i| {
                (0..p).map(|j| self.block.d[i * p + j] * v[j]).sum::<f64>()
                    + (0..m).map(|j| self.block.c[i * m + j] * z[j]).sum::<f64>()
            })
            .collect();
        self.lift(&port, out);
        for i in 0..m {
            out[n + i] = -(0..m).map(|j| self.block.a[i * m + j] * z[j]).sum::<f64>()
                - (0..p).map(|j| self.block.b[i * p + j] * v[j]).sum::<f64>();
        }
        finite(out)
    }
    fn validate_state(&self, x: &[f64], out: &[f64]) -> Result<()> {
        if x.len() != self.dimension() || out.len() != x.len() {
            return Err(Error::Dimension);
        }
        finite(x)
    }
    fn voltages(&self, x: &[f64]) -> Vec<f64> {
        self.terminals
            .iter()
            .map(|t| x[t.positive] - t.negative.map_or(0., |i| x[i]))
            .collect()
    }
    fn lift(&self, port: &[f64], out: &mut [f64]) {
        for (t, &v) in self.terminals.iter().zip(port) {
            out[t.positive] += v;
            if let Some(i) = t.negative {
                out[i] -= v;
            }
        }
    }
}
impl<M: DaeModel> DaeModel for CoupledModel<M> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.inner.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.inner.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        let probes = self.inner.linear_state_probes()?;
        crate::state_probes::validate_probes(&probes, self.inner.dimension())?;
        Ok(probes)
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        if probes.is_empty() {
            return self.current(x, out);
        }
        self.validate_state(x, out)?;
        let n = self.inner.dimension();
        out.fill(0.);
        self.inner
            .current_with_probes(&x[..n], probes, &mut out[..n])?;
        self.add_probe_linear_current(x, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        if probes.is_empty() {
            return self.analytic_jacobian(x);
        }
        if x.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        let Some(entries) = self
            .inner
            .analytic_jacobian_with_probes(&x[..self.inner.dimension()], probes)?
        else {
            return Ok(None);
        };
        self.extend_probe_jacobian(entries)
    }
    fn dimension(&self) -> usize {
        self.inner.dimension() + self.block.states
    }
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        if state.len() != self.dimension() || derivative.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(state)?;
        finite(derivative)?;
        let n = self.inner.dimension();
        self.inner.operating_limits(&state[..n], &derivative[..n])
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        let n = self.inner.dimension();
        if x.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        let Some(entries) = self.inner.analytic_jacobian(&x[..n])? else {
            return Ok(None);
        };
        self.extend_probe_jacobian(entries)
    }
    fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
        self.block
            .admit_frequency_coverage(frequencies, &self.limits)?;
        self.inner.admit_frequencies(frequencies)
    }
    fn admit_time_domain(&self) -> Result<()> {
        Err(Error::Unsupported(
            "finite-band EM extraction has no admitted arbitrary-transient bandwidth".into(),
        ))
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        context.validate()?;
        if let Some(binding) = &context.physical_spectral {
            self.admit_frequencies(&binding.physical_frequencies_hz)?;
            let mut contracts = self
                .inner
                .admit_periodic_reference(context)?
                .ok_or_else(|| {
                    Error::Unsupported(
                        "finite spectral EM reference requires the exact inner model contract"
                            .into(),
                    )
                })?
                .model_contracts;
            if contracts.is_empty() {
                return Err(Error::Unsupported(
                    "missing inner finite spectral model binding".into(),
                ));
            }
            contracts.push(crate::PeriodicModelContract{model_identity:"causal-passive-finite-EM-realization".into(),thermal_profile:"deterministic-no-noise-admission".into(),numerical_region:serde_json::json!({"minimum_hz":self.block.minimum_hz,"maximum_hz":self.block.maximum_hz,"dc_valid":self.block.dc_valid}),maximum_admitted_frequency_hz:self.block.maximum_hz,parameter_binding:Some(serde_json::to_value((&self.block,&self.binding,&self.terminals)).map_err(|_|Error::NonFinite)?)});
            return Ok(Some(crate::PeriodicReferenceAdmission::finite(
                context, contracts,
            )?));
        }
        self.admit_time_domain()?;
        self.inner.admit_periodic_reference(context)
    }
    fn admit_envelope(&self) -> Result<()> {
        Err(Error::Unsupported(
            "finite-band EM extraction requires explicit modulation-sideband qualification".into(),
        ))
    }
    fn admit_envelope_band(&self, carriers_hz: &[f64], offsets_hz: &[f64]) -> Result<()> {
        if carriers_hz.is_empty()
            || offsets_hz.is_empty()
            || carriers_hz.len() > 16384
            || offsets_hz.len() > 4096
            || carriers_hz
                .len()
                .checked_mul(offsets_hz.len())
                .and_then(|n| n.checked_mul(2))
                .ok_or(Error::Budget)?
                > 65536
        {
            return Err(Error::Budget);
        }
        // Explicit discrete slow Fourier offsets qualify every actual carrier
        // sideband. No bounding rectangle or implied-hold bandwidth is guessed.
        let mut frequencies = Vec::with_capacity(2 * carriers_hz.len() * offsets_hz.len());
        for &carrier in carriers_hz {
            for &offset in offsets_hz {
                if !carrier.is_finite() || !offset.is_finite() {
                    return Err(Error::NonFinite);
                }
                frequencies.push(carrier + offset);
                frequencies.push(carrier - offset);
            }
        }
        self.block
            .admit_frequency_coverage(&frequencies, &self.limits)?;
        self.inner.admit_envelope_band(carriers_hz, offsets_hz)
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.validate_state(x, out)?;
        let n = self.inner.dimension();
        let p = self.block.ports;
        out.fill(0.);
        self.inner.charge(&x[..n], &mut out[..n])?;
        let v = self.voltages(x);
        let port: Vec<_> = (0..p)
            .map(|i| (0..p).map(|j| self.block.e[i * p + j] * v[j]).sum())
            .collect();
        self.lift(&port, out);
        out[n..].copy_from_slice(&x[n..]);
        finite(out)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        self.validate_state(from, out)?;
        self.validate_state(to, out)?;
        let n = self.core_dimension();
        let p = self.block.ports;
        out.fill(0.);
        self.inner
            .charge_increment(&from[..n], &to[..n], &mut out[..n])?;
        let dv: Vec<f64> = self
            .terminals
            .iter()
            .map(|t| {
                (to[t.positive] - from[t.positive]) - t.negative.map_or(0., |i| to[i] - from[i])
            })
            .collect();
        let dq: Vec<f64> = (0..p)
            .map(|i| (0..p).map(|j| self.block.e[i * p + j] * dv[j]).sum())
            .collect();
        self.lift(&dq, out);
        for (i, value) in out[n..].iter_mut().enumerate() {
            *value = to[n + i] - from[n + i];
        }
        finite(out)
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        self.validate_state(from, out)?;
        self.validate_state(to, out)?;
        let n = self.core_dimension();
        let Some(inner) =
            self.inner
                .charge_increment_with_witness(&from[..n], &to[..n], &mut out[..n])?
        else {
            return Ok(None);
        };
        let mut builder = crate::charge_increment::Builder::seed(inner, self.dimension())?;
        let from_nodes = self
            .terminals
            .iter()
            .map(|t| (from[t.positive], t.negative.map_or(0., |i| from[i])))
            .collect::<Vec<_>>();
        let to_nodes = self
            .terminals
            .iter()
            .map(|t| (to[t.positive], t.negative.map_or(0., |i| to[i])))
            .collect::<Vec<_>>();
        let p = self.block.ports;
        for (i, terminal) in self.terminals.iter().enumerate() {
            let group = crate::charge_increment::Group::linear_port(
                &self.block.e[i * p..(i + 1) * p],
                &from_nodes,
                &to_nodes,
            )?;
            builder.stamp_group(terminal.positive, &group)?;
            if let Some(negative) = terminal.negative {
                builder.stamp_group(negative, &group.negated())?;
            }
        }
        for i in n..self.dimension() {
            builder.assign_identity(i, from[i], to[i])?;
        }
        let witness = builder.finish()?;
        witness.write_delta(out)?;
        Ok(Some(witness))
    }

    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        self.validate_state(reference, out)?;
        self.validate_state(state, out)?;
        out.fill(0.);
        let core = self.core_dimension();
        let supplied = self.inner.nonlinear_charge_remainder(
            &reference[..core],
            &state[..core],
            &mut out[..core],
        )?;
        finite(out)?;
        Ok(supplied)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.validate_state(x, out)?;
        let n = self.inner.dimension();
        out.fill(0.);
        self.inner.current(&x[..n], &mut out[..n])?;
        self.add_probe_linear_current(x, out)
    }
}

#[cfg(test)]
mod grouped_charge_tests {
    use super::*;
    use crate::charge_increment::Builder;
    use std::cell::Cell;
    #[derive(Default)]
    struct FrozenCancellation {
        q_calls: Cell<usize>,
        some_calls: Cell<usize>,
    }
    impl DaeModel for FrozenCancellation {
        fn dimension(&self) -> usize {
            3
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            self.q_calls.set(self.q_calls.get() + 1);
            out.fill(0.);
            let (a, b) = if x[0] == 0. {
                (1.413163998205698e-13, -1.4147402737808254e-13)
            } else {
                (1.409624727500288e-13, -1.4154346506225415e-13)
            };
            out[0] += a;
            out[0] += b;
            Ok(())
        }
        fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            out.fill(0.);
            Ok(())
        }
        fn charge_increment(&self, _: &[f64], _: &[f64], _: &mut [f64]) -> Result<()> {
            Err(Error::Unsupported("requires witness".into()))
        }
        fn charge_increment_with_witness(
            &self,
            _: &[f64],
            _: &[f64],
            out: &mut [f64],
        ) -> Result<Option<crate::ChargeIncrementWitness>> {
            self.some_calls.set(self.some_calls.get() + 1);
            let mut b = Builder::new(3)?;
            b.stamp(
                0,
                1.413163998205698e-13,
                1.409624727500288e-13,
                -3.539270705410157e-16,
            )?;
            b.stamp(
                0,
                -1.4147402737808254e-13,
                -1.4154346506225415e-13,
                -6.943768417160397e-17,
            )?;
            let w = b.finish()?;
            w.write_delta(out)?;
            Ok(Some(w))
        }
    }
    fn block(e: Vec<f64>) -> PassiveStateSpace {
        PassiveStateSpace {
            ports: 2,
            states: 1,
            a: vec![-2.],
            b: vec![1., 1.],
            c: vec![1., 1.],
            d: vec![1., 0., 0., 1.],
            e,
            storage: vec![1.],
            state_units: vec!["A".into()],
            minimum_hz: 0.01,
            maximum_hz: 8.,
            dc_valid: true,
        }
    }
    fn binding() -> Binding {
        Binding {
            geometry_id: "manufactured".into(),
            extraction_id: "source-only".into(),
            circuit_id: "no-physical-claim".into(),
            port_names: vec!["one".into(), "two".into()],
            reference_planes: vec!["a".into(), "b".into()],
            reference_ohms: vec![50.; 2],
            wave_convention: "power-rms:+jwt".into(),
        }
    }
    #[test]
    fn inner_and_cross_port_cancellation_preserves_actual_groups_and_identity_bits() {
        let terminals = vec![
            TerminalPair {
                positive: 0,
                negative: Some(1),
            },
            TerminalPair {
                positive: 0,
                negative: Some(2),
            },
        ];
        let m = CoupledModel::new(
            FrozenCancellation::default(),
            block(vec![2e-12, -1e-12, -1e-12, 2e-12]),
            terminals,
            binding(),
            &[0., 1., 3.],
        )
        .unwrap();
        let a = [0., -1., 1., -0.];
        let b = [0.25, -0.75, 1.25, -0.];
        let mut q0 = vec![0.; 4];
        let mut q1 = q0.clone();
        let mut d = q0.clone();
        m.charge(&a, &mut q0).unwrap();
        m.charge(&b, &mut q1).unwrap();
        assert_eq!(q0[3].to_bits(), (-0f64).to_bits());
        assert_eq!(q1[3].to_bits(), (-0f64).to_bits());
        m.inner.q_calls.set(0);
        let w = m
            .charge_increment_with_witness(&a, &b, &mut d)
            .unwrap()
            .unwrap();
        assert_eq!(m.inner.q_calls.get(), 0);
        assert_eq!(m.inner.some_calls.get(), 1);
        w.validate_against(&q0, &q1, &d).unwrap();
        assert!(
            (d[0] - (q1[0] - q0[0])).abs()
                > 16. * f64::EPSILON * (q0[0].abs() + q1[0].abs() + d[0].abs())
        );
        let mut wrong = q1.clone();
        wrong[0] = wrong[0].next_up();
        assert!(w.validate_against(&q0, &wrong, &d).is_err());
        assert!(m.admit_time_domain().is_err());
        assert!(m.admit_frequencies(&[9.]).is_err());
        let scaled = crate::network::ScaledModel {
            model: m,
            state_scales: vec![2., 0.5, 4., 0.1],
            equation_scales: vec![0.05, 0.07, 0.1, 2.],
        };
        let a = a
            .iter()
            .zip(&scaled.state_scales)
            .map(|(a, s)| a / s)
            .collect::<Vec<_>>();
        let b = b
            .iter()
            .zip(&scaled.state_scales)
            .map(|(b, s)| b / s)
            .collect::<Vec<_>>();
        scaled.charge(&a, &mut q0).unwrap();
        scaled.charge(&b, &mut q1).unwrap();
        scaled
            .charge_increment_with_witness(&a, &b, &mut d)
            .unwrap()
            .unwrap()
            .validate_against(&q0, &q1, &d)
            .unwrap();
    }
    struct Transistor {
        enabled: bool,
        plain: Cell<usize>,
    }
    impl Transistor {
        fn q(x: &[f64]) -> [f64; 3] {
            [0.2 * x[0] + 0.001 * x[0].powi(3), 0.1 * x[1], 0.15 * x[2]]
        }
        fn delta(a: &[f64], b: &[f64]) -> [f64; 3] {
            [
                (b[0] - a[0]) * (0.2 + 0.001 * (b[0] * b[0] + b[0] * a[0] + a[0] * a[0])),
                0.1 * (b[1] - a[1]),
                0.15 * (b[2] - a[2]),
            ]
        }
    }
    impl DaeModel for Transistor {
        fn dimension(&self) -> usize {
            3
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out.fill(0.);
            for (i, q) in Self::q(x).iter().enumerate() {
                out[i] += q;
            }
            Ok(())
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out.copy_from_slice(&[
                x[0] + 0.05 * x[0].powi(3),
                x[1] - 0.2 * x[0] + 0.02 * x[1].powi(3),
                x[2] + 0.1 * x[1],
            ]);
            Ok(())
        }
        fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
            Ok(Some(crate::JacobianEntries {
                dimension: 3,
                charge: vec![(0, 0, 0.2 + 0.003 * x[0] * x[0]), (1, 1, 0.1), (2, 2, 0.15)],
                current: vec![
                    (0, 0, 1. + 0.15 * x[0] * x[0]),
                    (1, 0, -0.2),
                    (1, 1, 1. + 0.06 * x[1] * x[1]),
                    (2, 1, 0.1),
                    (2, 2, 1.),
                ],
            }))
        }
        fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
            self.plain.set(self.plain.get() + 1);
            if self.enabled {
                return Err(Error::Unsupported(
                    "manufactured enabled path must consume witness".into(),
                ));
            }
            out.copy_from_slice(&Self::delta(a, b));
            Ok(())
        }
        fn charge_increment_with_witness(
            &self,
            a: &[f64],
            b: &[f64],
            out: &mut [f64],
        ) -> Result<Option<crate::ChargeIncrementWitness>> {
            if !self.enabled {
                return Ok(None);
            }
            let qa = Self::q(a);
            let qb = Self::q(b);
            let d = Self::delta(a, b);
            let mut witness = Builder::new(3)?;
            for i in 0..3 {
                witness.stamp(i, qa[i], qb[i], d[i])?;
            }
            let witness = witness.finish()?;
            witness.write_delta(out)?;
            Ok(Some(witness))
        }
        fn admit_time_domain(&self) -> Result<()> {
            Err(Error::Unsupported(
                "manufactured finite-reference only".into(),
            ))
        }
        fn admit_periodic_reference(
            &self,
            c: &crate::PeriodicReferenceContext,
        ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
            c.validate()?;
            let physical = c
                .physical_spectral
                .as_ref()
                .ok_or_else(|| Error::Unsupported("explicit finite source binding".into()))?;
            if physical
                .physical_frequencies_hz
                .iter()
                .any(|f| f.abs() > 8.)
            {
                return Err(Error::Unsupported("manufactured band".into()));
            }
            Ok(Some(crate::PeriodicReferenceAdmission::finite(
                c,
                vec![crate::PeriodicModelContract {
                    model_identity:
                        "manufactured nonlinear controlled transistor, not vendor device".into(),
                    thermal_profile: "isothermal source-unit".into(),
                    numerical_region: serde_json::json!({"source_unit_only":true}),
                    maximum_admitted_frequency_hz: 8.,
                    parameter_binding: Some(
                        serde_json::json!({"q":[0.2,0.001,0.1,0.15],"f":[0.05,0.2,0.02,0.1]}),
                    ),
                }],
            )?))
        }
    }
    #[test]
    fn manufactured_finite_transistor_rational_pss_forces_witness_and_refines_all_states() {
        use crate::{hb, periodic, periodic_spectral};
        let mut m = CoupledModel::new(
            Transistor {
                enabled: true,
                plain: Cell::new(0),
            },
            block(vec![0.03, -0.01, -0.01, 0.02]),
            vec![
                TerminalPair {
                    positive: 0,
                    negative: Some(2),
                },
                TerminalPair {
                    positive: 1,
                    negative: Some(2),
                },
            ],
            binding(),
            &[0., 1., 3.],
        )
        .unwrap();
        let lattice = hb::Lattice::new(vec![1.], vec![3], 4).unwrap();
        let mut source = hb::Spectrum::zeros(4, &lattice).unwrap();
        for k in [-1, 1] {
            source
                .set(&lattice, 0, &[k], hb::Fourier { re: 0.05, im: 0. })
                .unwrap();
        }
        let hb_options = hb::Options {
            newton: crate::numerics::NewtonOptions {
                absolute_tolerance: 1e-11,
                relative_tolerance: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        // HB legitimately uses the plain charge-remainder API. Force Some only
        // for the periodic consumers under test; q/f/J and model binding are identical.
        m.inner.enabled = false;
        let solved = hb::solve(&m, &lattice, &source, &hb_options, None).unwrap();
        m.inner.enabled = true;
        m.inner.plain.set(0);
        let mut options = periodic::ShootingOptions::with_scales(vec![1.; 4]);
        options.time.method = periodic::IntegrationMethod::ConstrainedTrBdf2;
        options.time.charge_rank = Some(4);
        options.time.newton.absolute_tolerance = 1e-11;
        options.time.newton.relative_tolerance = 0.;
        options.newton = options.time.newton.clone();
        options.closure_tolerance = 1e-9;
        options.continuation_tolerance = 1e-9;
        let controls = periodic_spectral::FiniteSpectralControls {
            reported_modes: vec![vec![1]],
            maximum_audit_samples: 65536,
            maximum_audit_workspace_bytes: 512 << 20,
        };
        let wave = periodic_spectral::BoundPeriodicSource::from_hb(
            &m,
            &lattice,
            &source,
            1.,
            64,
            &options.time,
            controls,
        )
        .unwrap();
        let mut orbits = Vec::new();
        for steps in [64, 128, 256] {
            orbits.push(periodic::driven_pss(&m, &wave, &[0.; 4], 1., steps, &options).unwrap());
        }
        assert_eq!(m.inner.plain.get(), 0);
        assert!(m.admit_time_domain().is_err());
        for pair in orbits.windows(2) {
            let mut error = 0f64;
            let mut signal = 0f64;
            for (i, x) in pair[0].trajectory.states.iter().enumerate() {
                for (j, v) in x.iter().enumerate() {
                    error = error.hypot(v - pair[1].trajectory.states[2 * i][j]);
                    signal = signal.hypot(pair[1].trajectory.states[2 * i][j]);
                }
            }
            assert!(error / signal.max(1e-3) < 1e-3);
        }
        periodic_spectral::verify_orbits(
            &m,
            &mut orbits,
            &lattice,
            &solved.spectrum,
            &options.time,
        )
        .unwrap();
        let floquet = periodic::floquet(&m, &orbits[2], &options.time).unwrap();
        assert!(floquet.maximum_multiplier_magnitude < 1. - 1e-5);
    }
}
