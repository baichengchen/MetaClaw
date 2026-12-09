//! Bounded nonlinear harmonic balance for a charge/current DAE.
//!
//! The actual nonlinear evaluation grid is independent of the retained Fourier
//! order. Multi-tone states live on a tensor torus, not a rounded common period.
//! Real unknowns enforce conjugate symmetry by construction. This deliberately
//! small default CPU reference uses direct Fourier sums and dense damped Newton.
//! The explicit accelerated entrypoint adds FFT and matrix-free Newton–Krylov
//! with separate limits. Neither path implies foundry-device qualification.
use crate::{
    DaeModel, Error, Result,
    numerics::{NewtonOptions, solve_newton},
};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
mod accelerated;
#[cfg(test)]
pub(crate) mod charge_diagnostic;
mod failure;
mod fft;
mod progress;
pub(crate) use accelerated::AcceleratedEnvelopeStepper;
pub use accelerated::{
    AcceleratedLimits, AcceleratedOptions, AcceleratedReport, AcceleratedStatistics,
    TransformBackend, project_accelerated, solve_accelerated, solve_accelerated_with_progress,
};
pub use failure::{
    LineSearchFailureDiagnostic, LineSearchFailureSnapshot, LineSearchTrial, LineSearchTrialOutcome,
};
pub use progress::{
    LinearProgress, MAX_PROGRESS_RECORDS, ProgressCallback, ProgressEvent, ProgressRecord,
    ProgressSession,
};

const MAX_MODES: usize = 255;
const MAX_UNKNOWNS: usize = 256;
const MAX_SAMPLES: usize = 4096;
const MAX_BASIS_ENTRIES: usize = 262_144;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Fourier {
    pub re: f64,
    pub im: f64,
}
impl From<Complex64> for Fourier {
    fn from(z: Complex64) -> Self {
        Self { re: z.re, im: z.im }
    }
}
impl From<Fourier> for Complex64 {
    fn from(z: Fourier) -> Self {
        Self::new(z.re, z.im)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Lattice {
    pub fundamentals_hz: Vec<f64>,
    pub orders: Vec<usize>,
    /// Multiplies each torus-axis nonlinear sampling count (2*order+1).
    pub oversample: usize,
}
impl Lattice {
    pub fn new(fundamentals_hz: Vec<f64>, orders: Vec<usize>, oversample: usize) -> Result<Self> {
        let lattice = Self {
            fundamentals_hz,
            orders,
            oversample,
        };
        lattice.layout()?;
        Ok(lattice)
    }
    pub fn modes(&self) -> Result<Vec<Vec<i32>>> {
        Ok(self.layout()?.modes)
    }
    pub fn frequencies_hz(&self) -> Result<Vec<f64>> {
        Ok(self.layout()?.frequencies)
    }
    pub fn mode_count(&self) -> Result<usize> {
        Ok(self.layout()?.modes.len())
    }
    pub fn nonlinear_sample_count(&self) -> Result<usize> {
        Ok(self.layout()?.samples)
    }
    pub fn index(&self, mode: &[i32]) -> Result<usize> {
        self.layout()?
            .modes
            .iter()
            .position(|k| k == mode)
            .ok_or_else(|| Error::InvalidInput("HB mode outside retained lattice".into()))
    }
    fn layout(&self) -> Result<Layout> {
        self.layout_bounded(127, MAX_MODES, MAX_SAMPLES, Some(MAX_BASIS_ENTRIES))
    }
    fn layout_bounded(
        &self,
        maximum_order_per_axis: usize,
        maximum_modes: usize,
        maximum_samples: usize,
        maximum_basis: Option<usize>,
    ) -> Result<Layout> {
        if self.fundamentals_hz.is_empty()
            || self.fundamentals_hz.len() > 3
            || self.fundamentals_hz.len() != self.orders.len()
            || self
                .fundamentals_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || !(1..=1023).contains(&maximum_order_per_axis)
            || self
                .orders
                .iter()
                .any(|&k| k == 0 || k > maximum_order_per_axis)
            || self.oversample == 0
            || self.oversample > 16
        {
            return Err(Error::InvalidInput(
                "HB requires 1..3 positive finite tones, positive orders and oversample 1..16"
                    .into(),
            ));
        }
        let counts = self
            .orders
            .iter()
            .map(|k| {
                k.checked_mul(2)
                    .and_then(|n| n.checked_add(1))
                    .ok_or(Error::Budget)
            })
            .collect::<Result<Vec<_>>>()?;
        let count = counts
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(Error::Budget)?;
        let sample_counts = counts
            .iter()
            .map(|n| n.checked_mul(self.oversample).ok_or(Error::Budget))
            .collect::<Result<Vec<_>>>()?;
        let samples = sample_counts
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(Error::Budget)?;
        if count > maximum_modes
            || samples > maximum_samples
            || maximum_basis
                .is_some_and(|limit| count.checked_mul(samples).is_none_or(|size| size > limit))
        {
            return Err(Error::Budget);
        }
        let mut modes = Vec::with_capacity(count);
        for linear in 0..count {
            let mut offset = linear;
            let mut mode = vec![0; counts.len()];
            for a in (0..counts.len()).rev() {
                mode[a] = (offset % counts[a]) as i32 - self.orders[a] as i32;
                offset /= counts[a];
            }
            modes.push(mode);
        }
        let frequencies: Vec<_> = modes
            .iter()
            .map(|k| {
                k.iter()
                    .zip(&self.fundamentals_hz)
                    .map(|(k, f)| f64::from(*k) * f)
                    .sum::<f64>()
            })
            .collect();
        if frequencies
            .iter()
            .any(|f| !f.is_finite() || !(core::f64::consts::TAU * f).is_finite())
        {
            return Err(Error::NonFinite);
        }
        // A tensor with colliding physical frequencies has a redundant parameterization.
        // Use a single base tone for commensurate cases rather than a false torus.
        let scale = frequencies.iter().fold(0f64, |a, b| a.max(b.abs()));
        let mut sorted_frequencies = frequencies.clone();
        sorted_frequencies.sort_by(f64::total_cmp);
        for pair in sorted_frequencies.windows(2) {
            if (pair[1] - pair[0]).abs() <= 64. * f64::EPSILON * scale {
                return Err(Error::Unsupported(
                    "HB lattice contains colliding physical frequencies; use a nonredundant basis"
                        .into(),
                ));
            }
        }
        let canonical: Vec<_> = modes
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                k.iter()
                    .find(|v| **v != 0)
                    .is_some_and(|v| *v > 0)
                    .then_some(i)
            })
            .collect();
        Ok(Layout {
            modes,
            frequencies,
            canonical,
            samples,
            sample_counts,
            dc: count / 2,
        })
    }
}
#[derive(Clone)]
struct Layout {
    modes: Vec<Vec<i32>>,
    frequencies: Vec<f64>,
    canonical: Vec<usize>,
    sample_counts: Vec<usize>,
    samples: usize,
    dc: usize,
}
fn charge_reference(
    model: &impl DaeModel,
    reference: &[f64],
) -> Result<(Vec<f64>, Option<nalgebra::DMatrix<f64>>)> {
    charge_reference_with_probes(model, reference, &[])
}
fn charge_reference_with_probes(
    model: &impl DaeModel,
    reference: &[f64],
    probes: &[f64],
) -> Result<(Vec<f64>, Option<nalgebra::DMatrix<f64>>)> {
    let n = model.dimension();
    let mut charge = vec![f64::NAN; n];
    model.charge(reference, &mut charge)?;
    crate::finite(&charge)?;
    let entries = if probes.is_empty() {
        model.analytic_jacobian(reference)?
    } else {
        model.analytic_jacobian_with_probes(reference, probes)?
    };
    if !probes.is_empty() && entries.is_none() {
        return Err(Error::Unsupported(
            "declared stable state probes require a matching analytic Jacobian".into(),
        ));
    }
    let linear = if let Some(entries) = entries {
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        let mut matrix = nalgebra::DMatrix::zeros(n, n);
        for (row, column, value) in entries.charge {
            matrix[(row, column)] += value;
        }
        Some(matrix)
    } else {
        None
    };
    Ok((charge, linear))
}
fn charge_remainder(
    model: &impl DaeModel,
    reference: &[f64],
    state: &[f64],
    linear: Option<&nalgebra::DMatrix<f64>>,
    out: &mut [f64],
) -> Result<()> {
    if linear.is_some() && model.nonlinear_charge_remainder(reference, state, out)? {
        return crate::finite(out);
    }
    model.charge_increment(reference, state, out)?;
    if let Some(linear) = linear {
        for row in 0..out.len() {
            out[row] -= (0..state.len())
                .map(|column| linear[(row, column)] * (state[column] - reference[column]))
                .sum::<f64>();
        }
    }
    crate::finite(out)
}
fn restore_linear_charge(
    projected: &mut [Complex64],
    state: &Spectrum,
    reference: &[f64],
    reference_charge: &[f64],
    linear: Option<&nalgebra::DMatrix<f64>>,
    layout: &Layout,
) -> Result<()> {
    let n = state.dimension;
    let h = layout.modes.len();
    if projected.len() != n * h
        || state.coefficients.len() != n * h
        || reference.len() != n
        || reference_charge.len() != n
    {
        return Err(Error::Dimension);
    }
    for row in 0..n {
        projected[row * h + layout.dc].re += reference_charge[row];
        if let Some(linear) = linear {
            for k in 0..h {
                for column in 0..n {
                    let mut value = Complex64::from(state.coefficients[column * h + k]);
                    if k == layout.dc {
                        value.re -= reference[column];
                    }
                    projected[row * h + k] += linear[(row, column)] * value;
                }
            }
        }
    }
    if projected
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(())
}

/// State-major Fourier coefficients: c[state * modes + mode].
/// Reconstruct x(theta)=sum_k c_k exp(j k.theta); positive-frequency peak=2|c_k|.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spectrum {
    pub dimension: usize,
    pub coefficients: Vec<Fourier>,
}
impl Spectrum {
    pub fn zeros(dimension: usize, lattice: &Lattice) -> Result<Self> {
        let h = lattice.mode_count()?;
        if dimension == 0 || dimension.checked_mul(h).ok_or(Error::Budget)? > MAX_UNKNOWNS {
            return Err(Error::Budget);
        }
        Ok(Self {
            dimension,
            coefficients: vec![Fourier::default(); dimension * h],
        })
    }
    /// Sets a mode and its conjugate together; DC must be real.
    pub fn set(
        &mut self,
        lattice: &Lattice,
        state: usize,
        mode: &[i32],
        value: Fourier,
    ) -> Result<()> {
        let layout = lattice.layout()?;
        self.validate(&layout)?;
        if state >= self.dimension || !value.re.is_finite() || !value.im.is_finite() {
            return Err(Error::InvalidInput("HB coefficient state or value".into()));
        }
        let k = layout
            .modes
            .iter()
            .position(|k| k == mode)
            .ok_or_else(|| Error::InvalidInput("HB mode outside retained lattice".into()))?;
        if k == layout.dc && value.im != 0. {
            return Err(Error::InvalidInput("HB DC coefficient must be real".into()));
        }
        let h = layout.modes.len();
        self.coefficients[state * h + k] = value;
        self.coefficients[state * h + h - 1 - k] = Fourier {
            re: value.re,
            im: -value.im,
        };
        Ok(())
    }
    pub fn get(&self, lattice: &Lattice, state: usize, mode: &[i32]) -> Result<Fourier> {
        let layout = lattice.layout()?;
        self.validate(&layout)?;
        if state >= self.dimension {
            return Err(Error::Dimension);
        }
        let k = layout
            .modes
            .iter()
            .position(|k| k == mode)
            .ok_or_else(|| Error::InvalidInput("HB mode outside retained lattice".into()))?;
        Ok(self.coefficients[state * layout.modes.len() + k])
    }
    fn validate(&self, l: &Layout) -> Result<()> {
        self.validate_bounded(l, MAX_UNKNOWNS)
    }
    fn validate_bounded(&self, l: &Layout, maximum_unknowns: usize) -> Result<()> {
        let h = l.modes.len();
        if self.dimension == 0
            || self.dimension.checked_mul(h).ok_or(Error::Budget)? > maximum_unknowns
        {
            return Err(Error::Budget);
        }
        if self.coefficients.len() != self.dimension * h {
            return Err(Error::Dimension);
        }
        if self
            .coefficients
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        for s in 0..self.dimension {
            for k in 0..h {
                let a = self.coefficients[s * h + k];
                let b = self.coefficients[s * h + h - 1 - k];
                if a.re != b.re || a.im != -b.im {
                    return Err(Error::InvalidInput(
                        "HB real-waveform conjugate symmetry required".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
pub type HarmonicSource = Spectrum;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub newton: NewtonOptions,
    /// Equally spaced source-amplitude continuation; all tolerances stay fixed.
    pub continuation_steps: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            newton: NewtonOptions::default(),
            continuation_steps: 1,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Solution {
    pub spectrum: Spectrum,
    pub residual_norm: f64,
    pub newton_iterations: usize,
    pub continuation_steps: usize,
    pub nonlinear_samples: usize,
    pub retained_modes: usize,
}

struct Projector {
    layout: Layout,
    cos: Vec<f64>,
    sin: Vec<f64>,
}
impl Projector {
    fn new(lattice: &Lattice) -> Result<Self> {
        let layout = lattice.layout()?;
        Self::from_layout(layout, usize::MAX)
    }
    /// Reuse the already admitted accelerated layout; never re-enter legacy127.
    /// Both basis entries and actual cosine/sine bytes are checked BEFORE Vecs.
    fn from_layout(layout: Layout, maximum_workspace_bytes: usize) -> Result<Self> {
        let entries = layout
            .modes
            .len()
            .checked_mul(layout.samples)
            .ok_or(Error::Budget)?;
        let bytes = layout
            .canonical
            .len()
            .checked_mul(layout.samples)
            .and_then(|n| n.checked_mul(2 * core::mem::size_of::<f64>()))
            .ok_or(Error::Budget)?;
        if entries > MAX_BASIS_ENTRIES || bytes > maximum_workspace_bytes {
            return Err(Error::Budget);
        }
        let p = layout.canonical.len();
        let mut cos = vec![0.; layout.samples * p];
        let mut sin = cos.clone();
        for t in 0..layout.samples {
            let mut linear = t;
            let mut phases = vec![0.; layout.sample_counts.len()];
            for a in (0..phases.len()).rev() {
                phases[a] = core::f64::consts::TAU * (linear % layout.sample_counts[a]) as f64
                    / layout.sample_counts[a] as f64;
                linear /= layout.sample_counts[a];
            }
            for (j, &k) in layout.canonical.iter().enumerate() {
                let phase: f64 = layout.modes[k]
                    .iter()
                    .zip(&phases)
                    .map(|(k, phi)| f64::from(*k) * phi)
                    .sum();
                (sin[t * p + j], cos[t * p + j]) = phase.sin_cos();
            }
        }
        Ok(Self { layout, cos, sin })
    }
    fn unpack(&self, dimension: usize, real: &[f64]) -> Spectrum {
        let h = self.layout.modes.len();
        let mut coefficients = vec![Fourier::default(); dimension * h];
        for s in 0..dimension {
            coefficients[s * h + self.layout.dc].re = real[s * h];
            for (j, &k) in self.layout.canonical.iter().enumerate() {
                let value = Fourier {
                    re: real[s * h + 1 + 2 * j],
                    im: real[s * h + 2 + 2 * j],
                };
                coefficients[s * h + k] = value;
                coefficients[s * h + h - 1 - k] = Fourier {
                    re: value.re,
                    im: -value.im,
                };
            }
        }
        Spectrum {
            dimension,
            coefficients,
        }
    }
    fn pack(&self, spectrum: &Spectrum) -> Vec<f64> {
        let h = self.layout.modes.len();
        let mut real = vec![0.; spectrum.dimension * h];
        for s in 0..spectrum.dimension {
            real[s * h] = spectrum.coefficients[s * h + self.layout.dc].re;
            for (j, &k) in self.layout.canonical.iter().enumerate() {
                let c = spectrum.coefficients[s * h + k];
                real[s * h + 1 + 2 * j] = c.re;
                real[s * h + 2 + 2 * j] = c.im;
            }
        }
        real
    }
    fn project(
        &self,
        model: &impl DaeModel,
        real: &[f64],
    ) -> Result<(Vec<Complex64>, Vec<Complex64>)> {
        let n = model.dimension();
        let h = self.layout.modes.len();
        if real.len() != n * h {
            return Err(Error::Dimension);
        }
        if real.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let p = self.layout.canonical.len();
        let mut x = vec![0.; n];
        let mut q = vec![f64::NAN; n];
        let mut f = q.clone();
        let mut projected_q = vec![Complex64::default(); n * h];
        let mut projected_f = projected_q.clone();
        // Split exact analytic linear charge before Fourier projection. This
        // prevents a large bias charge leaking through roundoff into j*w*Q.
        let reference = (0..n)
            .map(|s| {
                real[s * h]
                    + (0..p)
                        .map(|j| {
                            2. * (real[s * h + 1 + 2 * j] * self.cos[j]
                                - real[s * h + 2 + 2 * j] * self.sin[j])
                        })
                        .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let (reference_charge, linear_charge) = charge_reference(model, &reference)?;
        let weight = 1. / self.layout.samples as f64;
        for t in 0..self.layout.samples {
            for s in 0..n {
                let mut value = real[s * h];
                for j in 0..p {
                    value += 2.
                        * (real[s * h + 1 + 2 * j] * self.cos[t * p + j]
                            - real[s * h + 2 + 2 * j] * self.sin[t * p + j]);
                }
                x[s] = value;
            }
            if x.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            q.fill(f64::NAN);
            f.fill(f64::NAN);
            charge_remainder(model, &reference, &x, linear_charge.as_ref(), &mut q)?;
            model.current(&x, &mut f)?;
            if q.iter().chain(&f).any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            for s in 0..n {
                projected_q[s * h + self.layout.dc].re += q[s] * weight;
                projected_f[s * h + self.layout.dc].re += f[s] * weight;
                for (j, &k) in self.layout.canonical.iter().enumerate() {
                    let phase = Complex64::new(self.cos[t * p + j], -self.sin[t * p + j]) * weight;
                    projected_q[s * h + k] += phase * q[s];
                    projected_f[s * h + k] += phase * f[s];
                }
            }
        }
        restore_linear_charge(
            &mut projected_q,
            &self.unpack(n, real),
            &reference,
            &reference_charge,
            linear_charge.as_ref(),
            &self.layout,
        )?;
        Ok((projected_q, projected_f))
    }
    fn residual(
        &self,
        model: &impl DaeModel,
        source: &Spectrum,
        real: &[f64],
        amplitude: f64,
    ) -> Result<Vec<f64>> {
        self.residual_with_slow(model, source, real, amplitude, None)
    }
    fn residual_with_slow(
        &self,
        model: &impl DaeModel,
        source: &Spectrum,
        real: &[f64],
        amplitude: f64,
        slow: Option<(&[Complex64], f64)>,
    ) -> Result<Vec<f64>> {
        let n = model.dimension();
        let h = self.layout.modes.len();
        let (projected_q, projected_f) = self.project(model, real)?;
        let mut residual = Spectrum {
            dimension: n,
            coefficients: vec![Fourier::default(); n * h],
        };
        for s in 0..n {
            let dc = s * h + self.layout.dc;
            residual.coefficients[dc].re =
                projected_f[dc].re - amplitude * source.coefficients[dc].re;
            if let Some((previous, dt)) = slow {
                residual.coefficients[dc].re += (projected_q[dc].re - previous[dc].re) / dt;
            }
            for &k in &self.layout.canonical {
                let i = s * h + k;
                let omega = core::f64::consts::TAU * self.layout.frequencies[k];
                let mut value = projected_f[i] + Complex64::new(0., omega) * projected_q[i]
                    - amplitude * Complex64::from(source.coefficients[i]);
                if let Some((previous, dt)) = slow {
                    value += (projected_q[i] - previous[i]) / dt;
                }
                residual.coefficients[i] = value.into();
                residual.coefficients[s * h + h - 1 - k] = value.conj().into();
            }
        }
        let packed = self.pack(&residual);
        if packed.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(packed)
    }
}

/// Shared nonlinear torus projection and implicit slow-envelope step. The
/// envelope owner reuses this basis across all slow-time Newton solves.
pub(crate) struct EnvelopeStepper {
    projector: Projector,
}
impl EnvelopeStepper {
    pub(crate) fn new(lattice: &Lattice) -> Result<Self> {
        Ok(Self {
            projector: Projector::new(lattice)?,
        })
    }
    pub(crate) fn norm(&self, spectrum: &Spectrum) -> Result<f64> {
        spectrum.validate(&self.projector.layout)?;
        let value = crate::numerics::norm(&self.projector.pack(spectrum));
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::NonFinite)
        }
    }
    pub(crate) fn difference_norm(&self, a: &Spectrum, b: &Spectrum) -> Result<f64> {
        a.validate(&self.projector.layout)?;
        b.validate(&self.projector.layout)?;
        if a.dimension != b.dimension {
            return Err(Error::Dimension);
        }
        let delta: Vec<_> = self
            .projector
            .pack(a)
            .iter()
            .zip(self.projector.pack(b))
            .map(|(a, b)| a - b)
            .collect();
        let value = crate::numerics::norm(&delta);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::NonFinite)
        }
    }
    pub(crate) fn step(
        &self,
        model: &impl DaeModel,
        source: &Spectrum,
        previous: &Spectrum,
        dt: f64,
        options: &NewtonOptions,
    ) -> Result<(Spectrum, f64, usize)> {
        model.admit_envelope()?;
        model.admit_harmonic_balance()?;
        model.admit_frequencies(&self.projector.layout.frequencies)?;
        source.validate(&self.projector.layout)?;
        previous.validate(&self.projector.layout)?;
        if model.dimension() != source.dimension || previous.dimension != source.dimension {
            return Err(Error::Dimension);
        }
        if !dt.is_finite() || dt <= 0. {
            return Err(Error::InvalidInput(
                "positive finite slow step required".into(),
            ));
        }
        let initial = self.projector.pack(previous);
        let old_charge = self.projector.project(model, &initial)?.0;
        let evaluate = |x: &[f64]| {
            self.projector
                .residual_with_slow(model, source, x, 1., Some((&old_charge, dt)))
        };
        let solved = solve_newton(&initial, options, evaluate)?;
        let checked = crate::numerics::norm(&evaluate(&solved.state)?);
        let threshold = options
            .absolute_tolerance
            .max(options.relative_tolerance * self.norm(source)?);
        if !checked.is_finite() || checked > threshold {
            return Err(Error::NonConverged {
                stage: "true slow-envelope residual".into(),
                residual: checked,
            });
        }
        Ok((
            self.projector.unpack(source.dimension, &solved.state),
            checked,
            solved.iterations,
        ))
    }
}

/// Solve d q(x)/dt + f(x) = source on the admitted Fourier lattice.
pub fn solve(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &HarmonicSource,
    options: &Options,
    initial: Option<&Spectrum>,
) -> Result<Solution> {
    model.admit_harmonic_balance()?;
    model.admit_frequencies(&lattice.frequencies_hz()?)?;
    let projector = Projector::new(lattice)?;
    source.validate(&projector.layout)?;
    if model.dimension() != source.dimension {
        return Err(Error::Dimension);
    }
    if options.continuation_steps == 0 || options.continuation_steps > 32 {
        return Err(Error::InvalidInput(
            "HB continuation steps must be 1..32".into(),
        ));
    }
    let mut state = if let Some(initial) = initial {
        initial.validate(&projector.layout)?;
        if initial.dimension != source.dimension {
            return Err(Error::Dimension);
        }
        projector.pack(initial)
    } else {
        vec![0.; source.coefficients.len()]
    };
    let mut iterations = 0;
    let mut residual_norm = f64::INFINITY;
    for step in 1..=options.continuation_steps {
        let amplitude = step as f64 / options.continuation_steps as f64;
        let solution = solve_newton(&state, &options.newton, |x| {
            projector.residual(model, source, x, amplitude)
        })?;
        iterations += solution.iterations;
        state = solution.state;
        residual_norm = solution.residual_norm;
    }
    let checked = projector.residual(model, source, &state, 1.)?;
    let source_norm = crate::numerics::norm(&projector.pack(source));
    let threshold = options
        .newton
        .absolute_tolerance
        .max(options.newton.relative_tolerance * source_norm);
    residual_norm = crate::numerics::norm(&checked).max(residual_norm);
    if !residual_norm.is_finite() || residual_norm > threshold {
        return Err(Error::NonConverged {
            stage: "source-scaled true HB residual".into(),
            residual: residual_norm,
        });
    }
    Ok(Solution {
        spectrum: projector.unpack(source.dimension, &state),
        residual_norm,
        newton_iterations: iterations,
        continuation_steps: options.continuation_steps,
        nonlinear_samples: projector.layout.samples,
        retained_modes: projector.layout.modes.len(),
    })
}

/// Fresh real-packed harmonic residual, ordered DC then canonical real/imag pairs
/// within each state. Suitable for finite-difference periodic linearization.
pub fn residual(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &HarmonicSource,
    state: &Spectrum,
) -> Result<Vec<f64>> {
    model.admit_harmonic_balance()?;
    model.admit_frequencies(&lattice.frequencies_hz()?)?;
    let projector = Projector::new(lattice)?;
    source.validate(&projector.layout)?;
    state.validate(&projector.layout)?;
    if source.dimension != model.dimension() || state.dimension != source.dimension {
        return Err(Error::Dimension);
    }
    projector.residual(model, source, &projector.pack(state), 1.)
}

/// Evaluate the real waveform at a point on the phase torus (radians).
pub fn reconstruct(lattice: &Lattice, state: &Spectrum, phases: &[f64]) -> Result<Vec<f64>> {
    let layout = lattice.layout()?;
    state.validate(&layout)?;
    if phases.len() != lattice.orders.len() || phases.iter().any(|p| !p.is_finite()) {
        return Err(Error::InvalidInput("HB torus phases".into()));
    }
    let h = layout.modes.len();
    let mut x = vec![0.; state.dimension];
    for (s, value) in x.iter_mut().enumerate() {
        *value = state.coefficients[s * h + layout.dc].re;
        for &k in &layout.canonical {
            let phase: f64 = layout.modes[k]
                .iter()
                .zip(phases)
                .map(|(k, p)| f64::from(*k) * p)
                .sum();
            let c = state.coefficients[s * h + k];
            *value += 2. * (c.re * phase.cos() - c.im * phase.sin());
        }
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(x)
}

/// Fourier/Parseval relative waveform change over the union of both lattices.
/// Missing coarse modes count as zero, so discarded fine harmonics cannot hide.
/// This is a refinement indicator, not an independent physical error bound.
pub fn refinement_error(
    coarse_lattice: &Lattice,
    coarse: &Spectrum,
    fine_lattice: &Lattice,
    fine: &Spectrum,
) -> Result<f64> {
    let a = coarse_lattice.layout()?;
    let b = fine_lattice.layout()?;
    coarse.validate(&a)?;
    fine.validate(&b)?;
    if coarse.dimension != fine.dimension
        || coarse_lattice.fundamentals_hz != fine_lattice.fundamentals_hz
    {
        return Err(Error::InvalidInput(
            "HB refinement requires the same state and fundamental frequencies".into(),
        ));
    }
    let mut delta = 0f64;
    let mut reference = 0f64;
    for s in 0..fine.dimension {
        for (j, mode) in b.modes.iter().enumerate() {
            let z = Complex64::from(fine.coefficients[s * b.modes.len() + j]);
            let previous = a
                .modes
                .iter()
                .position(|k| k == mode)
                .map_or(Complex64::default(), |i| {
                    Complex64::from(coarse.coefficients[s * a.modes.len() + i])
                });
            delta = delta.hypot((z - previous).norm());
            reference = reference.hypot(z.norm());
        }
        for (i, mode) in a.modes.iter().enumerate() {
            if !b.modes.iter().any(|k| k == mode) {
                delta =
                    delta.hypot(Complex64::from(coarse.coefficients[s * a.modes.len() + i]).norm());
            }
        }
    }
    if reference == 0. {
        if delta == 0. {
            Ok(0.)
        } else {
            Err(Error::InvalidInput(
                "HB refinement has zero reference norm".into(),
            ))
        }
    } else {
        let value = delta / reference;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::NonFinite)
        }
    }
}

#[cfg(test)]
mod projector_policy_tests {
    use super::*;
    #[test]
    fn validated_high_order_direct_basis_preflights_exact_buffer_bytes() {
        let limits = AcceleratedLimits::default()
            .with_maximum_order_per_axis(255)
            .unwrap();
        let lattice = Lattice::new_accelerated(vec![1.], vec![159], 1, &limits).unwrap();
        let layout = lattice
            .layout_bounded(255, limits.maximum_modes, limits.maximum_samples, None)
            .unwrap();
        let bytes = 319 * 159 * 2 * core::mem::size_of::<f64>();
        assert!(matches!(
            Projector::from_layout(layout.clone(), bytes - 1),
            Err(Error::Budget)
        ));
        let admitted = Projector::from_layout(layout, bytes).unwrap();
        assert_eq!((admitted.cos.len() + admitted.sin.len()) * 8, bytes);
        let lattice = Lattice::new_accelerated(vec![1.], vec![255], 2, &limits).unwrap();
        assert!(matches!(
            Projector::from_layout(
                lattice
                    .layout_bounded(255, limits.maximum_modes, limits.maximum_samples, None)
                    .unwrap(),
                usize::MAX
            ),
            Err(Error::Budget)
        ));
    }
}
