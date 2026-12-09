//! Explicit FFT/Newton–Krylov owner. The dense/direct default remains separate.
use super::{
    Fourier, HarmonicSource, Lattice, Layout, Projector, Solution, Spectrum, fft::FftTorus,
};
use crate::{
    DaeModel, Error, JacobianEntries, Result, derivatives, krylov,
    numerics::{NewtonOptions, norm},
};
use nalgebra::{DMatrix, DVector, Dyn, LU};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::{cell::RefCell, time::Instant};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TransformBackend {
    DirectDft,
    Fft,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceleratedLimits {
    /// Per carrier axis. Legacy/default127; explicit opt-in is bounded by1023.
    #[serde(
        default = "default_maximum_order_per_axis",
        skip_serializing_if = "is_default_maximum_order_per_axis"
    )]
    pub maximum_order_per_axis: usize,
    pub maximum_states: usize,
    pub maximum_unknowns: usize,
    pub maximum_modes: usize,
    pub maximum_samples: usize,
    pub maximum_workspace_bytes: usize,
}
fn default_maximum_order_per_axis() -> usize {
    127
}
fn is_default_maximum_order_per_axis(value: &usize) -> bool {
    *value == 127
}
impl Default for AcceleratedLimits {
    fn default() -> Self {
        Self {
            maximum_order_per_axis: default_maximum_order_per_axis(),
            maximum_states: 128,
            maximum_unknowns: 32768,
            maximum_modes: 1023,
            maximum_samples: 16384,
            maximum_workspace_bytes: 256 * 1024 * 1024,
        }
    }
}
impl AcceleratedLimits {
    pub fn with_maximum_order_per_axis(mut self, maximum: usize) -> Result<Self> {
        if !(1..=1023).contains(&maximum) {
            return Err(Error::InvalidInput(
                "accelerated HB maximum order must be1..1023".into(),
            ));
        }
        self.maximum_order_per_axis = maximum;
        Ok(self)
    }
    fn layout(&self, lattice: &Lattice) -> Result<Layout> {
        if !(1..=1023).contains(&self.maximum_order_per_axis)
            || !(1..=256).contains(&self.maximum_states)
            || !(1..=262144).contains(&self.maximum_unknowns)
            || !(1..=16383).contains(&self.maximum_modes)
            || !(1..=262144).contains(&self.maximum_samples)
            || self.maximum_workspace_bytes == 0
            || self.maximum_workspace_bytes > 2 * 1024 * 1024 * 1024
        {
            return Err(Error::InvalidInput("accelerated HB limits".into()));
        }
        lattice.layout_bounded(
            self.maximum_order_per_axis,
            self.maximum_modes,
            self.maximum_samples,
            None,
        )
    }
    fn check(&self, spectrum: &Spectrum, layout: &Layout) -> Result<()> {
        if spectrum.dimension > self.maximum_states {
            return Err(Error::Budget);
        }
        spectrum.validate_bounded(layout, self.maximum_unknowns)
    }
}
impl Lattice {
    pub fn new_accelerated(
        fundamentals_hz: Vec<f64>,
        orders: Vec<usize>,
        oversample: usize,
        limits: &AcceleratedLimits,
    ) -> Result<Self> {
        let l = Self {
            fundamentals_hz,
            orders,
            oversample,
        };
        limits.layout(&l)?;
        Ok(l)
    }
    pub fn modes_accelerated(&self, limits: &AcceleratedLimits) -> Result<Vec<Vec<i32>>> {
        Ok(limits.layout(self)?.modes)
    }
    pub fn frequencies_accelerated(&self, limits: &AcceleratedLimits) -> Result<Vec<f64>> {
        Ok(limits.layout(self)?.frequencies)
    }
}
impl Spectrum {
    pub fn zeros_accelerated(
        dimension: usize,
        lattice: &Lattice,
        limits: &AcceleratedLimits,
    ) -> Result<Self> {
        let layout = limits.layout(lattice)?;
        let count = dimension
            .checked_mul(layout.modes.len())
            .ok_or(Error::Budget)?;
        if dimension == 0 || dimension > limits.maximum_states || count > limits.maximum_unknowns {
            return Err(Error::Budget);
        }
        Ok(Self {
            dimension,
            coefficients: vec![Fourier::default(); count],
        })
    }
    pub fn set_accelerated(
        &mut self,
        lattice: &Lattice,
        limits: &AcceleratedLimits,
        state: usize,
        mode: &[i32],
        value: Fourier,
    ) -> Result<()> {
        let layout = limits.layout(lattice)?;
        limits.check(self, &layout)?;
        if state >= self.dimension || !value.re.is_finite() || !value.im.is_finite() {
            return Err(Error::InvalidInput("accelerated HB coefficient".into()));
        }
        let k = layout
            .modes
            .iter()
            .position(|k| k == mode)
            .ok_or_else(|| Error::InvalidInput("retained accelerated HB mode".into()))?;
        if k == layout.dc && value.im != 0. {
            return Err(Error::InvalidInput("real DC required".into()));
        }
        let h = layout.modes.len();
        self.coefficients[state * h + k] = value;
        self.coefficients[state * h + h - 1 - k] = Fourier {
            re: value.re,
            im: -value.im,
        };
        Ok(())
    }
    pub fn get_accelerated(
        &self,
        lattice: &Lattice,
        limits: &AcceleratedLimits,
        state: usize,
        mode: &[i32],
    ) -> Result<Fourier> {
        let layout = limits.layout(lattice)?;
        limits.check(self, &layout)?;
        if state >= self.dimension {
            return Err(Error::Dimension);
        }
        let k = layout
            .modes
            .iter()
            .position(|k| k == mode)
            .ok_or_else(|| Error::InvalidInput("retained accelerated HB mode".into()))?;
        Ok(self.coefficients[state * layout.modes.len() + k])
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AcceleratedOptions {
    pub newton: NewtonOptions,
    pub krylov: krylov::Options,
    pub limits: AcceleratedLimits,
    pub continuation_steps: usize,
    pub transform: TransformBackend,
    pub use_block_preconditioner: bool,
}
impl Default for AcceleratedOptions {
    fn default() -> Self {
        Self {
            newton: NewtonOptions::default(),
            krylov: krylov::Options::default(),
            limits: AcceleratedLimits::default(),
            continuation_steps: 1,
            transform: TransformBackend::Fft,
            use_block_preconditioner: true,
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AcceleratedStatistics {
    pub residual_evaluations: usize,
    pub charge_evaluations: usize,
    pub charge_increment_queries: usize,
    pub nonlinear_charge_remainder_queries: usize,
    pub current_evaluations: usize,
    pub analytic_stamp_evaluations: usize,
    pub analytic_linearizations: usize,
    pub finite_difference_linearizations: usize,
    pub jacobian_vector_products: usize,
    pub finite_difference_jacobian_vector_products: usize,
    pub preconditioner_applications: usize,
    pub completed_linear_iterations: usize,
    pub failed_linear_solves: usize,
    pub newton_updates: usize,
    pub rejected_backtracks: usize,
    pub continuation_stages_completed: usize,
    pub transform_calls: usize,
    pub transform_wall_s: f64,
    pub analytic_stamp_wall_s: f64,
    pub model_wall_s: f64,
    pub linear_solve_wall_s: f64,
    pub total_wall_s: f64,
    /// Bounded working-buffer estimate; FFT-plan internals, model-owned memory
    /// and allocator bookkeeping are excluded. This is not measured peak RSS.
    pub admitted_workspace_bytes: usize,
    pub true_residual_norm: Option<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AcceleratedReport {
    /// Additive failure-only data. It never populates `solution` or qualifies
    /// the iterate, and successful/legacy JSON omits the field entirely.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line_search_failure: Option<super::LineSearchFailureDiagnostic>,
    pub solution: Option<Solution>,
    pub failure: Option<String>,
    pub transform: TransformBackend,
    pub block_preconditioner: bool,
    pub statistics: AcceleratedStatistics,
}

struct Counted<'a, M> {
    model: &'a M,
    statistics: &'a RefCell<AcceleratedStatistics>,
}
impl<M: DaeModel> DaeModel for Counted<'_, M> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.model.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.model.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.model.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        let started = Instant::now();
        self.statistics.borrow_mut().current_evaluations += 1;
        let result = self.model.current_with_probes(x, probes, out);
        self.statistics.borrow_mut().model_wall_s += started.elapsed().as_secs_f64();
        result
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<JacobianEntries>> {
        let started = Instant::now();
        self.statistics.borrow_mut().analytic_stamp_evaluations += 1;
        let result = self.model.analytic_jacobian_with_probes(x, probes);
        self.statistics.borrow_mut().analytic_stamp_wall_s += started.elapsed().as_secs_f64();
        result
    }
    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        let started = Instant::now();
        self.statistics
            .borrow_mut()
            .nonlinear_charge_remainder_queries += 1;
        let result = self.model.nonlinear_charge_remainder(reference, state, out);
        self.statistics.borrow_mut().model_wall_s += started.elapsed().as_secs_f64();
        result
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let t = Instant::now();
        self.statistics.borrow_mut().charge_evaluations += 1;
        let r = self.model.charge(x, out);
        self.statistics.borrow_mut().model_wall_s += t.elapsed().as_secs_f64();
        r
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let t = Instant::now();
        self.statistics.borrow_mut().current_evaluations += 1;
        let r = self.model.current(x, out);
        self.statistics.borrow_mut().model_wall_s += t.elapsed().as_secs_f64();
        r
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        let started = Instant::now();
        self.statistics.borrow_mut().charge_increment_queries += 1;
        let result = self.model.charge_increment(from, to, out);
        self.statistics.borrow_mut().model_wall_s += started.elapsed().as_secs_f64();
        result
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        let started = Instant::now();
        let result = self.model.charge_increment_with_witness(from, to, out);
        if !matches!(result, Ok(None)) {
            let mut stats = self.statistics.borrow_mut();
            stats.charge_increment_queries += 1;
            stats.model_wall_s += started.elapsed().as_secs_f64();
        }
        result
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let t = Instant::now();
        self.statistics.borrow_mut().analytic_stamp_evaluations += 1;
        let r = self.model.analytic_jacobian(x);
        self.statistics.borrow_mut().analytic_stamp_wall_s += t.elapsed().as_secs_f64();
        r
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.model.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.model.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.model.admit_periodic_reference(context)
    }
    fn admit_envelope(&self) -> Result<()> {
        self.model.admit_envelope()
    }
}
enum Transform {
    Direct(Projector),
    Fft(FftTorus),
}
struct Engine {
    layout: Layout,
    transform: Transform,
    statistics: RefCell<AcceleratedStatistics>,
    limits: AcceleratedLimits,
    base_workspace_bytes: usize,
    probes: Vec<crate::LinearStateProbe>,
}
impl Engine {
    fn new(lattice: &Lattice, options: &AcceleratedOptions, states: usize) -> Result<Self> {
        options.krylov.validate()?;
        let l = options.limits.layout(lattice)?;
        if states == 0
            || states > options.limits.maximum_states
            || states.checked_mul(l.modes.len()).ok_or(Error::Budget)?
                > options.limits.maximum_unknowns
        {
            return Err(Error::Budget);
        }
        let u = states * l.modes.len();
        let base = states
            .checked_mul(l.samples)
            .and_then(|n| n.checked_mul(8 * 8))
            .and_then(|n| n.checked_add(u * 8 * 12))
            .and_then(|n| n.checked_add(states * states * 8 + states * 8 * 4))
            .ok_or(Error::Budget)?;
        let gmres = krylov::workspace_bytes(u, options.krylov.restart.min(u))?;
        let blocks = (l.canonical.len() + 1)
            .checked_mul(states * states * 16 + states * 32)
            .ok_or(Error::Budget)?;
        let bytes = base
            .checked_add(gmres)
            .and_then(|b| {
                b.checked_add(if options.use_block_preconditioner {
                    blocks
                } else {
                    0
                })
            })
            .ok_or(Error::Budget)?;
        if bytes > options.limits.maximum_workspace_bytes {
            return Err(Error::Budget);
        }
        let transform = match options.transform {
            TransformBackend::DirectDft => Transform::Direct(Projector::from_layout(
                l.clone(),
                options
                    .limits
                    .maximum_workspace_bytes
                    .checked_sub(bytes)
                    .ok_or(Error::Budget)?,
            )?),
            TransformBackend::Fft => Transform::Fft(FftTorus::new(&l.sample_counts, &l.modes)?),
        };
        let extra = match &transform {
            Transform::Direct(p) => (p.cos.capacity() + p.sin.capacity()) * 8,
            Transform::Fft(f) => f.workspace_bytes(),
        };
        let bytes = bytes.checked_add(extra).ok_or(Error::Budget)?;
        if bytes > options.limits.maximum_workspace_bytes {
            return Err(Error::Budget);
        }
        Ok(Self {
            layout: l,
            transform,
            statistics: RefCell::new(AcceleratedStatistics {
                admitted_workspace_bytes: bytes,
                ..AcceleratedStatistics::default()
            }),
            limits: options.limits.clone(),
            base_workspace_bytes: bytes,
            probes: Vec::new(),
        })
    }
    fn bind_probes(mut self, model: &impl DaeModel) -> Result<Self> {
        let probes = model.linear_state_probes()?;
        crate::state_probes::validate_probes(&probes, model.dimension())?;
        if probes.capacity() > 1024 {
            return Err(Error::Budget);
        }
        // Include simultaneously live probe spectra, synthesized samples,
        // per-point values and metadata before allocating any probe buffers.
        let extra = probes
            .len()
            .checked_mul(
                self.layout
                    .modes
                    .len()
                    .checked_mul(16)
                    .ok_or(Error::Budget)?
                    .checked_add(self.layout.samples.checked_mul(8).ok_or(Error::Budget)?)
                    .ok_or(Error::Budget)?
                    .checked_add(8)
                    .ok_or(Error::Budget)?,
            )
            .ok_or(Error::Budget)?
            .checked_add(
                probes
                    .capacity()
                    .checked_mul(std::mem::size_of::<crate::LinearStateProbe>())
                    .ok_or(Error::Budget)?,
            )
            .ok_or(Error::Budget)?;
        let bytes = self
            .base_workspace_bytes
            .checked_add(extra)
            .ok_or(Error::Budget)?;
        if bytes > self.limits.maximum_workspace_bytes {
            return Err(Error::Budget);
        }
        self.base_workspace_bytes = bytes;
        self.statistics.borrow_mut().admitted_workspace_bytes = bytes;
        self.probes = probes;
        Ok(self)
    }
    fn probe_waveforms(&self, state: &Spectrum) -> Result<Vec<f64>> {
        if self.probes.is_empty() {
            return Ok(Vec::new());
        }
        let h = self.layout.modes.len();
        let mut coefficients = vec![Complex64::default(); self.probes.len() * h];
        for (index, probe) in self.probes.iter().enumerate() {
            for k in 0..h {
                let positive = probe.positive.map_or(Complex64::default(), |t| {
                    Complex64::from(state.coefficients[t.state * h + k]) * t.factor
                });
                let negative = probe.negative.map_or(Complex64::default(), |t| {
                    Complex64::from(state.coefficients[t.state * h + k]) * t.factor
                });
                coefficients[index * h + k] = positive - negative;
            }
        }
        self.synthesize(&coefficients, self.probes.len())
    }
    fn pack(&self, spectrum: &Spectrum) -> Vec<f64> {
        let h = self.layout.modes.len();
        let mut out = vec![0.; spectrum.dimension * h];
        for s in 0..spectrum.dimension {
            out[s * h] = spectrum.coefficients[s * h + self.layout.dc].re;
            for (j, &k) in self.layout.canonical.iter().enumerate() {
                out[s * h + 1 + 2 * j] = spectrum.coefficients[s * h + k].re;
                out[s * h + 2 + 2 * j] = spectrum.coefficients[s * h + k].im;
            }
        }
        out
    }
    fn unpack(&self, states: usize, values: &[f64]) -> Spectrum {
        let h = self.layout.modes.len();
        let mut out = Spectrum {
            dimension: states,
            coefficients: vec![Fourier::default(); states * h],
        };
        for s in 0..states {
            out.coefficients[s * h + self.layout.dc].re = values[s * h];
            for (j, &k) in self.layout.canonical.iter().enumerate() {
                let z = Fourier {
                    re: values[s * h + 1 + 2 * j],
                    im: values[s * h + 2 + 2 * j],
                };
                out.coefficients[s * h + k] = z;
                out.coefficients[s * h + h - 1 - k] = Fourier {
                    re: z.re,
                    im: -z.im,
                };
            }
        }
        out
    }
    fn synthesize(&self, coeff: &[Complex64], states: usize) -> Result<Vec<f64>> {
        let t = Instant::now();
        let result = match &self.transform {
            Transform::Fft(f) => f.synthesize(coeff, states),
            Transform::Direct(p) => {
                let h = self.layout.modes.len();
                let samples = self.layout.samples;
                let count = self.layout.canonical.len();
                let mut out = vec![0.; states * samples];
                for s in 0..states {
                    for t in 0..samples {
                        let mut x = coeff[s * h + self.layout.dc].re;
                        for (j, &k) in self.layout.canonical.iter().enumerate() {
                            let z = coeff[s * h + k];
                            x += 2. * (z.re * p.cos[t * count + j] - z.im * p.sin[t * count + j]);
                        }
                        out[s * samples + t] = x;
                    }
                }
                Ok(out)
            }
        };
        let mut stats = self.statistics.borrow_mut();
        stats.transform_calls += 1;
        stats.transform_wall_s += t.elapsed().as_secs_f64();
        result
    }
    fn project(&self, values: &[f64], states: usize) -> Result<Vec<Complex64>> {
        let t = Instant::now();
        let h = self.layout.modes.len();
        let result = match &self.transform {
            Transform::Fft(f) => f.project(values, states),
            Transform::Direct(p) => {
                let count = self.layout.canonical.len();
                let mut out = vec![Complex64::default(); states * h];
                let weight = 1. / self.layout.samples as f64;
                for t in 0..self.layout.samples {
                    for s in 0..states {
                        let v = values[s * self.layout.samples + t];
                        out[s * h + self.layout.dc].re += v * weight;
                        for (j, &k) in self.layout.canonical.iter().enumerate() {
                            out[s * h + k] +=
                                Complex64::new(p.cos[t * count + j], -p.sin[t * count + j])
                                    * (v * weight);
                        }
                    }
                }
                Ok(out)
            }
        };
        let mut stats = self.statistics.borrow_mut();
        stats.transform_calls += 1;
        stats.transform_wall_s += t.elapsed().as_secs_f64();
        drop(stats);
        let mut out = result?;
        for s in 0..states {
            out[s * h + self.layout.dc].im = 0.;
            for &k in &self.layout.canonical {
                out[s * h + h - 1 - k] = out[s * h + k].conj();
            }
        }
        if out.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(out)
    }
    fn waveform(&self, states: usize, packed: &[f64]) -> Result<Vec<f64>> {
        self.synthesize(
            &self
                .unpack(states, packed)
                .coefficients
                .into_iter()
                .map(Complex64::from)
                .collect::<Vec<_>>(),
            states,
        )
    }
    fn nonlinear(
        &self,
        model: &impl DaeModel,
        packed: &[f64],
    ) -> Result<(Vec<Complex64>, Vec<Complex64>)> {
        let n = model.dimension();
        let samples = self.layout.samples;
        let waveform = self.waveform(n, packed)?;
        let probes = self.probe_waveforms(&self.unpack(n, packed))?;
        let mut probe_values = vec![0.; self.probes.len()];
        let mut q = vec![0.; n * samples];
        let mut f = q.clone();
        let mut x = vec![0.; n];
        let mut qt = vec![f64::NAN; n];
        let mut ft = qt.clone();
        let reference = (0..n).map(|s| waveform[s * samples]).collect::<Vec<_>>();
        for (i, value) in probe_values.iter_mut().enumerate() {
            *value = probes[i * samples];
        }
        let (reference_charge, linear_charge) =
            super::charge_reference_with_probes(model, &reference, &probe_values)?;
        for t in 0..samples {
            for s in 0..n {
                x[s] = waveform[s * samples + t];
            }
            qt.fill(f64::NAN);
            ft.fill(f64::NAN);
            super::charge_remainder(model, &reference, &x, linear_charge.as_ref(), &mut qt)?;
            if self.probes.is_empty() {
                model.current(&x, &mut ft)?;
            } else {
                for (i, value) in probe_values.iter_mut().enumerate() {
                    *value = probes[i * samples + t];
                }
                model.current_with_probes(&x, &probe_values, &mut ft)?;
            }
            crate::finite(&qt)?;
            crate::finite(&ft)?;
            for s in 0..n {
                q[s * samples + t] = qt[s];
                f[s * samples + t] = ft[s];
            }
        }
        let mut q = self.project(&q, n)?;
        super::restore_linear_charge(
            &mut q,
            &self.unpack(n, packed),
            &reference,
            &reference_charge,
            linear_charge.as_ref(),
            &self.layout,
        )?;
        Ok((q, self.project(&f, n)?))
    }
    fn residual(
        &self,
        model: &impl DaeModel,
        source: &Spectrum,
        packed: &[f64],
        amplitude: f64,
        slow: Option<(&[Complex64], f64)>,
    ) -> Result<Vec<f64>> {
        self.statistics.borrow_mut().residual_evaluations += 1;
        crate::finite(packed)?;
        let (q, f) = self.nonlinear(model, packed)?;
        let h = self.layout.modes.len();
        let mut r = vec![Complex64::default(); q.len()];
        for i in 0..r.len() {
            let omega = core::f64::consts::TAU * self.layout.frequencies[i % h];
            r[i] = f[i] + Complex64::new(0., omega) * q[i]
                - amplitude * Complex64::from(source.coefficients[i]);
            if let Some((previous, dt)) = slow {
                r[i] += (q[i] - previous[i]) / dt;
            }
        }
        self.pack_complex(model.dimension(), &r)
    }
    fn pack_complex(&self, states: usize, values: &[Complex64]) -> Result<Vec<f64>> {
        if values
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(self.pack(&Spectrum {
            dimension: states,
            coefficients: values.iter().copied().map(Fourier::from).collect(),
        }))
    }
}

struct Linearization {
    stamps: Option<Vec<JacobianEntries>>,
    average_q: DMatrix<f64>,
    average_f: DMatrix<f64>,
    point_samples: Vec<f64>,
}
impl Linearization {
    fn new(
        engine: &Engine,
        model: &impl DaeModel,
        packed: &[f64],
        difference_step: f64,
    ) -> Result<Self> {
        let n = model.dimension();
        let samples = engine.layout.samples;
        let waveform = engine.waveform(n, packed)?;
        let probes = engine.probe_waveforms(&engine.unpack(n, packed))?;
        let mut probe_values = vec![0.; engine.probes.len()];
        let mut x = vec![0.; n];
        let mut stamps = Vec::with_capacity(samples);
        let mut q = DMatrix::zeros(n, n);
        let mut f = q.clone();
        let mut bytes = engine
            .base_workspace_bytes
            .checked_add(samples * std::mem::size_of::<JacobianEntries>())
            .ok_or(Error::Budget)?;
        for t in 0..samples {
            for s in 0..n {
                x[s] = waveform[s * samples + t];
            }
            let j = if engine.probes.is_empty() {
                model.analytic_jacobian(&x)?
            } else {
                for (i, value) in probe_values.iter_mut().enumerate() {
                    *value = probes[i * samples + t];
                }
                model.analytic_jacobian_with_probes(&x, &probe_values)?
            };
            let Some(j) = j else {
                if !engine.probes.is_empty() {
                    return Err(Error::Unsupported(
                        "declared stable state probes require a matching analytic Jacobian".into(),
                    ));
                }
                let mean: Vec<_> = (0..n)
                    .map(|s| packed[s * engine.layout.modes.len()])
                    .collect();
                let j = derivatives::dense_jacobians(model, &mean, difference_step)?;
                engine
                    .statistics
                    .borrow_mut()
                    .finite_difference_linearizations += 1;
                return Ok(Self {
                    stamps: None,
                    average_q: j.charge,
                    average_f: j.current,
                    point_samples: waveform,
                });
            };
            derivatives::validate_entries(&j)?;
            if j.dimension != n {
                return Err(Error::Dimension);
            }
            bytes = bytes
                .checked_add(
                    (j.charge.capacity() + j.current.capacity())
                        * std::mem::size_of::<(usize, usize, f64)>(),
                )
                .ok_or(Error::Budget)?;
            if bytes > engine.limits.maximum_workspace_bytes {
                return Err(Error::Budget);
            }
            for &(row, col, value) in &j.charge {
                q[(row, col)] += value / samples as f64;
            }
            for &(row, col, value) in &j.current {
                f[(row, col)] += value / samples as f64;
            }
            stamps.push(j);
        }
        let mut stats = engine.statistics.borrow_mut();
        stats.analytic_linearizations += 1;
        stats.admitted_workspace_bytes = stats.admitted_workspace_bytes.max(bytes);
        Ok(Self {
            stamps: Some(stamps),
            average_q: q,
            average_f: f,
            point_samples: waveform,
        })
    }
    fn jvp(
        &self,
        engine: &Engine,
        model: &impl DaeModel,
        direction: &[f64],
        step: f64,
        slow: Option<(&[Complex64], f64)>,
    ) -> Result<Vec<f64>> {
        engine.statistics.borrow_mut().jacobian_vector_products += 1;
        let n = model.dimension();
        let samples = engine.layout.samples;
        let h = engine.layout.modes.len();
        let dx = engine.waveform(n, direction)?;
        let mut q = vec![0.; n * samples];
        let mut f = q.clone();
        let mut v = vec![0.; n];
        let mut x = vec![0.; n];
        if self.stamps.is_none() {
            engine
                .statistics
                .borrow_mut()
                .finite_difference_jacobian_vector_products += 1;
        }
        for t in 0..samples {
            for s in 0..n {
                v[s] = dx[s * samples + t];
                x[s] = self.point_samples[s * samples + t];
            }
            let values = if let Some(stamps) = &self.stamps {
                derivatives::apply_entries(&stamps[t], &v)?
            } else {
                derivatives::jacobian_vector(model, &x, &v, step)?
            };
            for s in 0..n {
                q[s * samples + t] = values.charge[s];
                f[s * samples + t] = values.current[s];
            }
        }
        let q = engine.project(&q, n)?;
        let f = engine.project(&f, n)?;
        let result: Vec<_> = q
            .iter()
            .zip(f)
            .enumerate()
            .map(|(i, (&q, f))| {
                f + Complex64::new(
                    slow.map_or(0., |(_, dt)| 1. / dt),
                    core::f64::consts::TAU * engine.layout.frequencies[i % h],
                ) * q
            })
            .collect();
        engine.pack_complex(n, &result)
    }
}
struct Blocks {
    factors: Vec<LU<Complex64, Dyn, Dyn>>,
}
impl Blocks {
    fn new(
        engine: &Engine,
        linear: &Linearization,
        slow: Option<(&[Complex64], f64)>,
    ) -> Result<Self> {
        let n = linear.average_f.nrows();
        let mut factors = Vec::with_capacity(engine.layout.canonical.len() + 1);
        for k in std::iter::once(engine.layout.dc).chain(engine.layout.canonical.iter().copied()) {
            let omega = core::f64::consts::TAU * engine.layout.frequencies[k];
            let matrix = DMatrix::from_fn(n, n, |i, j| {
                Complex64::new(
                    linear.average_f[(i, j)]
                        + slow.map_or(0., |(_, dt)| linear.average_q[(i, j)] / dt),
                    omega * linear.average_q[(i, j)],
                )
            });
            let factor = matrix.lu();
            if !factor.is_invertible() {
                return Err(Error::Singular);
            }
            factors.push(factor);
        }
        Ok(Self { factors })
    }
    fn apply(&self, engine: &Engine, vector: &[f64], states: usize) -> Result<Vec<f64>> {
        let h = engine.layout.modes.len();
        let spectrum = engine.unpack(states, vector);
        let mut result = spectrum.clone();
        for (block, k) in std::iter::once(engine.layout.dc)
            .chain(engine.layout.canonical.iter().copied())
            .enumerate()
        {
            let b = DVector::from_iterator(
                states,
                (0..states).map(|s| Complex64::from(spectrum.coefficients[s * h + k])),
            );
            let x = self.factors[block].solve(&b).ok_or(Error::Singular)?;
            for s in 0..states {
                result.coefficients[s * h + k] = x[s].into();
                result.coefficients[s * h + h - 1 - k] = x[s].conj().into();
            }
        }
        let out = engine.pack(&result);
        crate::finite(&out)?;
        Ok(out)
    }
}

struct LineSearchCapture<'a> {
    lattice: &'a Lattice,
    state: &'a [f64],
    residual: &'a [f64],
    current: f64,
    target: f64,
    iteration: usize,
    amplitude: f64,
    linear: &'a krylov::Solution,
    controls: &'a krylov::Options,
    trials: &'a [Option<super::LineSearchTrial>; 40],
}
fn capture_line_search(
    engine: &Engine,
    capture: LineSearchCapture<'_>,
) -> super::LineSearchFailureDiagnostic {
    use super::{LineSearchFailureDiagnostic, LineSearchFailureSnapshot, LineSearchTrial};
    let step_norm = norm(&capture.linear.state);
    for (quantity, value) in [
        ("true_residual_norm", capture.current),
        ("required_residual_norm", capture.target),
        ("source_amplitude", capture.amplitude),
        (
            "last_linear_true_residual_norm",
            capture.linear.true_residual_norm,
        ),
        (
            "last_linear_relative_residual",
            capture.linear.relative_residual,
        ),
        (
            "last_linear_absolute_tolerance",
            capture.controls.absolute_tolerance,
        ),
        (
            "last_linear_relative_tolerance",
            capture.controls.relative_tolerance,
        ),
        ("undamped_step_norm", step_norm),
    ] {
        if !value.is_finite() {
            return LineSearchFailureDiagnostic::NonFiniteObservation {
                quantity: quantity.into(),
            };
        }
    }
    let count = capture.trials.iter().flatten().count();
    let bytes = capture
        .state
        .len()
        .checked_mul(24)
        .and_then(|v| v.checked_add(count * std::mem::size_of::<LineSearchTrial>()))
        .and_then(|v| v.checked_add(std::mem::size_of::<LineSearchFailureSnapshot>()))
        .and_then(|v| v.checked_add(std::mem::size_of::<LineSearchFailureDiagnostic>()))
        .and_then(|v| v.checked_add(capture.lattice.orders.len() * std::mem::size_of::<usize>()))
        .and_then(|v| v.checked_add(capture.lattice.fundamentals_hz.len() * 8))
        .and_then(|v| v.checked_add(engine.statistics.borrow().admitted_workspace_bytes))
        .unwrap_or(usize::MAX);
    if bytes > engine.limits.maximum_workspace_bytes {
        return LineSearchFailureDiagnostic::WorkspaceUnavailable {
            required_workspace_bytes: bytes,
            maximum_workspace_bytes: engine.limits.maximum_workspace_bytes,
        };
    }
    let mut trials = Vec::with_capacity(count);
    trials.extend(capture.trials.iter().flatten().copied());
    let snapshot = LineSearchFailureSnapshot {
        lattice: capture.lattice.clone(),
        state_spectrum: engine.unpack(
            capture.state.len() / engine.layout.modes.len(),
            capture.state,
        ),
        packed_equation_residual: capture.residual.to_vec(),
        true_residual_norm: capture.current,
        required_residual_norm: capture.target,
        newton_iteration: capture.iteration,
        source_amplitude: capture.amplitude,
        last_linear_true_residual_norm: capture.linear.true_residual_norm,
        last_linear_relative_residual: capture.linear.relative_residual,
        last_linear_iterations: capture.linear.iterations,
        last_linear_absolute_tolerance: capture.controls.absolute_tolerance,
        last_linear_relative_tolerance: capture.controls.relative_tolerance,
        undamped_step_norm: step_norm,
        trials,
        qualification_claim: false,
    };
    engine.statistics.borrow_mut().admitted_workspace_bytes = bytes;
    LineSearchFailureDiagnostic::Captured {
        snapshot: Box::new(snapshot),
    }
}

// The optional final argument observes failure only; the same function also
// serves the envelope owner, which does not request an HB failure snapshot.
#[allow(clippy::too_many_arguments)]
fn newton(
    engine: &Engine,
    model: &impl DaeModel,
    source: &Spectrum,
    initial: &[f64],
    amplitude: f64,
    options: &AcceleratedOptions,
    slow: Option<(&[Complex64], f64)>,
    mut failure_capture: Option<(&Lattice, &mut Option<super::LineSearchFailureDiagnostic>)>,
    mut progress: Option<&mut dyn FnMut(super::ProgressEvent) -> Result<()>>,
) -> Result<Vec<f64>> {
    let mut state = initial.to_vec();
    let target = options
        .newton
        .absolute_tolerance
        .max(options.newton.relative_tolerance * norm(&engine.pack(source)) * amplitude);
    for iteration in 0..=options.newton.max_iterations {
        let residual = engine.residual(model, source, &state, amplitude, slow)?;
        let current = norm(&residual);
        if !current.is_finite() {
            return Err(Error::NonFinite);
        }
        engine.statistics.borrow_mut().true_residual_norm = Some(current);
        if let Some(emit) = progress.as_deref_mut() {
            emit(super::ProgressEvent::NewtonBegin {
                iteration,
                current_true_residual_norm: current,
                target_residual_norm: target,
            })?;
        }
        if current <= target {
            let checked = norm(&engine.residual(model, source, &state, amplitude, slow)?);
            if checked <= target {
                return Ok(state);
            }
            return Err(Error::NonConverged {
                stage: "fresh accelerated HB residual".into(),
                residual: checked,
            });
        }
        if iteration == options.newton.max_iterations {
            return Err(Error::NonConverged {
                stage: "accelerated HB Newton limit".into(),
                residual: current,
            });
        }
        let linear = Linearization::new(engine, model, &state, options.newton.difference_step)?;
        let blocks = options
            .use_block_preconditioner
            .then(|| Blocks::new(engine, &linear, slow))
            .transpose()?;
        let rhs: Vec<_> = residual.iter().map(|v| -v).collect();
        let mut controls = options.krylov.clone();
        controls.absolute_tolerance = controls.absolute_tolerance.min(0.1 * target);
        controls.maximum_workspace_bytes = controls
            .maximum_workspace_bytes
            .min(options.limits.maximum_workspace_bytes);
        let start = Instant::now();
        let solved = krylov::solve(
            |v| linear.jvp(engine, model, v, options.newton.difference_step, slow),
            |v| {
                engine.statistics.borrow_mut().preconditioner_applications += 1;
                blocks
                    .as_ref()
                    .map_or_else(|| Ok(v.to_vec()), |b| b.apply(engine, v, model.dimension()))
            },
            &rhs,
            None,
            &controls,
        );
        engine.statistics.borrow_mut().linear_solve_wall_s += start.elapsed().as_secs_f64();
        let solved = match solved {
            Ok(s) => s,
            Err(e) => {
                engine.statistics.borrow_mut().failed_linear_solves += 1;
                return Err(e);
            }
        };
        engine.statistics.borrow_mut().completed_linear_iterations += solved.iterations;
        if let Some(emit) = progress.as_deref_mut() {
            emit(super::ProgressEvent::GmresCompleted {
                iteration,
                current_true_residual_norm: current,
                target_residual_norm: target,
                linear: super::LinearProgress::from(&solved),
            })?;
        }
        let mut damping = 1.;
        let mut accepted = None;
        let mut accepted_norm = None;
        // NewtonOptions::validate admits at most40 trials. No diagnostic heap
        // allocation or extra model/FFT evaluation occurs on the success path.
        let mut trials = [None; 40];
        for trial in trials.iter_mut().take(options.newton.max_backtracks) {
            let candidate: Vec<_> = state
                .iter()
                .zip(&solved.state)
                .map(|(x, d)| x + damping * d)
                .collect();
            match engine.residual(model, source, &candidate, amplitude, slow) {
                Ok(r) => {
                    let candidate_norm = norm(&r);
                    let bound = (1. - 1e-4 * damping) * current;
                    if failure_capture.is_some() {
                        *trial = Some(super::LineSearchTrial {
                            damping,
                            residual_norm: candidate_norm.is_finite().then_some(candidate_norm),
                            armijo_bound: Some(bound),
                            outcome: if candidate_norm.is_finite() {
                                super::LineSearchTrialOutcome::FiniteResidual
                            } else {
                                super::LineSearchTrialOutcome::NonFiniteResidualNorm
                            },
                        });
                    }
                    if candidate_norm <= bound {
                        if progress.is_some() {
                            accepted_norm = Some(candidate_norm);
                        }
                        accepted = Some(candidate);
                        break;
                    }
                }
                Err(error @ (Error::NonFinite | Error::Unsupported(_))) => {
                    if failure_capture.is_some() {
                        *trial = Some(super::LineSearchTrial {
                            damping,
                            residual_norm: None,
                            armijo_bound: None,
                            outcome: if matches!(error, Error::NonFinite) {
                                super::LineSearchTrialOutcome::NonFiniteModel
                            } else {
                                super::LineSearchTrialOutcome::UnsupportedModel
                            },
                        });
                    }
                }
                Err(e) => return Err(e),
            }
            engine.statistics.borrow_mut().rejected_backtracks += 1;
            damping *= 0.5;
        }
        state = accepted.ok_or_else(|| {
            if let Some((lattice, output)) = failure_capture.as_mut() {
                **output = Some(capture_line_search(
                    engine,
                    LineSearchCapture {
                        lattice,
                        state: &state,
                        residual: &residual,
                        current,
                        target,
                        iteration,
                        amplitude,
                        linear: &solved,
                        controls: &controls,
                        trials: &trials,
                    },
                ));
            }
            Error::NonConverged {
                stage: "accelerated HB line search".into(),
                residual: current,
            }
        })?;
        engine.statistics.borrow_mut().newton_updates += 1;
        if let Some(emit) = progress.as_deref_mut() {
            emit(super::ProgressEvent::NewtonAccepted {
                iteration,
                current_true_residual_norm: current,
                target_residual_norm: target,
                accepted_candidate_residual_norm: accepted_norm.ok_or(Error::Dimension)?,
                damping,
            })?;
        }
    }
    unreachable!()
}

pub fn project_accelerated(
    model: &impl DaeModel,
    lattice: &Lattice,
    state: &Spectrum,
    backend: TransformBackend,
    limits: &AcceleratedLimits,
) -> Result<(Spectrum, Spectrum)> {
    let options = AcceleratedOptions {
        transform: backend,
        limits: limits.clone(),
        ..AcceleratedOptions::default()
    };
    let engine = Engine::new(lattice, &options, model.dimension())?.bind_probes(model)?;
    limits.check(state, &engine.layout)?;
    if model.dimension() != state.dimension {
        return Err(Error::Dimension);
    }
    model.admit_harmonic_balance()?;
    model.admit_frequencies(&engine.layout.frequencies)?;
    let counted = Counted {
        model,
        statistics: &engine.statistics,
    };
    let (q, f) = engine.nonlinear(&counted, &engine.pack(state))?;
    Ok((
        Spectrum {
            dimension: state.dimension,
            coefficients: q.into_iter().map(Fourier::from).collect(),
        },
        Spectrum {
            dimension: state.dimension,
            coefficients: f.into_iter().map(Fourier::from).collect(),
        },
    ))
}
/// Invalid inputs return Err before work. Numerical failure returns a report
/// with no accepted solution and retained work counters, including failed JVPs.
pub fn solve_accelerated(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &HarmonicSource,
    options: &AcceleratedOptions,
    initial: Option<&Spectrum>,
) -> Result<AcceleratedReport> {
    solve_accelerated_internal(model, lattice, source, options, initial, None)
}
pub fn solve_accelerated_with_progress(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &HarmonicSource,
    options: &AcceleratedOptions,
    initial: Option<&Spectrum>,
    progress: &mut super::ProgressSession<'_>,
) -> Result<AcceleratedReport> {
    solve_accelerated_internal(model, lattice, source, options, initial, Some(progress))
}
fn solve_accelerated_internal(
    model: &impl DaeModel,
    lattice: &Lattice,
    source: &HarmonicSource,
    options: &AcceleratedOptions,
    initial: Option<&Spectrum>,
    mut progress: Option<&mut super::ProgressSession<'_>>,
) -> Result<AcceleratedReport> {
    options.newton.validate()?;
    if options.continuation_steps == 0 || options.continuation_steps > 32 {
        return Err(Error::InvalidInput(
            "accelerated continuation controls".into(),
        ));
    }
    let started = Instant::now();
    let engine = Engine::new(lattice, options, model.dimension())?.bind_probes(model)?;
    options.limits.check(source, &engine.layout)?;
    if model.dimension() != source.dimension {
        return Err(Error::Dimension);
    }
    model.admit_harmonic_balance()?;
    model.admit_frequencies(&engine.layout.frequencies)?;
    let mut state = if let Some(x) = initial {
        options.limits.check(x, &engine.layout)?;
        if x.dimension != source.dimension {
            return Err(Error::Dimension);
        }
        engine.pack(x)
    } else {
        vec![0.; source.coefficients.len()]
    };
    let counted = Counted {
        model,
        statistics: &engine.statistics,
    };
    let solve_index = progress
        .as_deref_mut()
        .map(|p| p.begin_solve())
        .transpose()?
        .unwrap_or(0);
    let mut line_search_failure = None;
    let result: Result<Solution> = (|| {
        for stage in 1..=options.continuation_steps {
            let observed = progress.is_some();
            let mut emit = |event| {
                if let Some(p) = progress.as_deref_mut() {
                    // Preserve the first sink error. No later publication can
                    // turn a failed observer into an accepted trace.
                    if p.failed() {
                        return Ok(());
                    }
                    p.emit(
                        solve_index,
                        stage,
                        lattice,
                        engine.layout.samples,
                        started.elapsed().as_secs_f64(),
                        event,
                        engine.statistics.borrow().clone(),
                    )?;
                }
                Ok(())
            };
            if observed {
                emit(super::ProgressEvent::StageBegin)?;
            }
            let solved = newton(
                &engine,
                &counted,
                source,
                &state,
                stage as f64 / options.continuation_steps as f64,
                options,
                None,
                Some((lattice, &mut line_search_failure)),
                if observed { Some(&mut emit) } else { None },
            );
            match solved {
                Ok(solved) => {
                    state = solved;
                    engine.statistics.borrow_mut().continuation_stages_completed += 1;
                    if observed {
                        emit(super::ProgressEvent::StageEnd {
                            success: true,
                            failure: None,
                        })?;
                    }
                }
                Err(error) => {
                    if observed {
                        emit(super::ProgressEvent::StageEnd {
                            success: false,
                            failure: Some(error.to_string()),
                        })?;
                    }
                    return Err(error);
                }
            }
        }
        let residual_norm = norm(&engine.residual(&counted, source, &state, 1., None)?);
        let stats = engine.statistics.borrow();
        Ok(Solution {
            spectrum: engine.unpack(source.dimension, &state),
            residual_norm,
            newton_iterations: stats.newton_updates,
            continuation_steps: options.continuation_steps,
            nonlinear_samples: engine.layout.samples,
            retained_modes: engine.layout.modes.len(),
        })
    })();
    engine.statistics.borrow_mut().total_wall_s = started.elapsed().as_secs_f64();
    if progress.as_ref().is_some_and(|p| p.failed()) {
        return match result {
            Err(error) => Err(error),
            Ok(_) => Err(Error::InvalidInput("HB progress sink failed".into())),
        };
    }
    let statistics = engine.statistics.into_inner();
    Ok(match result {
        Ok(solution) => AcceleratedReport {
            line_search_failure: None,
            solution: Some(solution),
            failure: None,
            transform: options.transform,
            block_preconditioner: options.use_block_preconditioner,
            statistics,
        },
        Err(error) => AcceleratedReport {
            line_search_failure,
            solution: None,
            failure: Some(error.to_string()),
            transform: options.transform,
            block_preconditioner: options.use_block_preconditioner,
            statistics,
        },
    })
}

/// Shared FFT/AFT owner for actual two-time envelope steps. It reuses plans
/// across slow steps and retains all counters when a numerical solve fails.
pub(crate) struct AcceleratedEnvelopeStepper {
    engine: Engine,
    options: AcceleratedOptions,
}
impl AcceleratedEnvelopeStepper {
    pub(crate) fn new(
        model: &impl DaeModel,
        lattice: &Lattice,
        options: &AcceleratedOptions,
    ) -> Result<Self> {
        options.newton.validate()?;
        let started = Instant::now();
        let engine = Engine::new(lattice, options, model.dimension())?.bind_probes(model)?;
        engine.statistics.borrow_mut().total_wall_s = started.elapsed().as_secs_f64();
        Ok(Self {
            engine,
            options: options.clone(),
        })
    }
    pub(crate) fn norm(&self, state: &Spectrum) -> Result<f64> {
        self.options.limits.check(state, &self.engine.layout)?;
        Ok(norm(&self.engine.pack(state)))
    }
    pub(crate) fn difference_norm(&self, a: &Spectrum, b: &Spectrum) -> Result<f64> {
        self.norm(a)?;
        self.norm(b)?;
        if a.dimension != b.dimension {
            return Err(Error::Dimension);
        }
        Ok(norm(
            &self
                .engine
                .pack(a)
                .iter()
                .zip(self.engine.pack(b))
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ))
    }
    pub(crate) fn samples(&self) -> usize {
        self.engine.layout.samples
    }
    pub(crate) fn statistics(&self) -> AcceleratedStatistics {
        self.engine.statistics.borrow().clone()
    }
    pub(crate) fn step(
        &self,
        model: &impl DaeModel,
        source: &Spectrum,
        previous: &Spectrum,
        dt: f64,
    ) -> Result<(Spectrum, f64, usize)> {
        let started = Instant::now();
        let result = (|| {
            self.norm(source)?;
            self.norm(previous)?;
            if source.dimension != model.dimension() || previous.dimension != model.dimension() {
                return Err(Error::Dimension);
            }
            if !dt.is_finite() || dt <= 0. {
                return Err(Error::InvalidInput("envelope slow step".into()));
            }
            let counted = Counted {
                model,
                statistics: &self.engine.statistics,
            };
            let before = self.engine.statistics.borrow().newton_updates;
            let packed = self.engine.pack(previous);
            let (old_q, _) = self.engine.nonlinear(&counted, &packed)?;
            let state = newton(
                &self.engine,
                &counted,
                source,
                &packed,
                1.,
                &self.options,
                Some((&old_q, dt)),
                None,
                None,
            )?;
            let residual =
                norm(
                    &self
                        .engine
                        .residual(&counted, source, &state, 1., Some((&old_q, dt)))?,
                );
            let iterations = self.engine.statistics.borrow().newton_updates - before;
            Ok((
                self.engine.unpack(model.dimension(), &state),
                residual,
                iterations,
            ))
        })();
        self.engine.statistics.borrow_mut().total_wall_s += started.elapsed().as_secs_f64();
        result
    }
}

#[cfg(test)]
mod failure_snapshot_tests {
    use super::*;
    #[test]
    fn diagnostic_workspace_refusal_is_explicit_and_does_not_claim_a_state() {
        let options = AcceleratedOptions::default();
        let lattice = Lattice::new(vec![1e6], vec![1], 2).unwrap();
        let engine = Engine::new(&lattice, &options, 1).unwrap();
        engine.statistics.borrow_mut().admitted_workspace_bytes =
            options.limits.maximum_workspace_bytes;
        let linear = krylov::Solution {
            state: vec![1.; 3],
            iterations: 1,
            restarts: 0,
            true_residual_norm: 0.,
            relative_residual: 0.,
            operator_applications: 1,
            preconditioner_applications: 1,
            workspace_bytes: 0,
        };
        let result = capture_line_search(
            &engine,
            LineSearchCapture {
                lattice: &lattice,
                state: &[0.; 3],
                residual: &[1.; 3],
                current: 3f64.sqrt(),
                target: 1e-11,
                iteration: 0,
                amplitude: 1.,
                linear: &linear,
                controls: &options.krylov,
                trials: &[None; 40],
            },
        );
        let super::super::LineSearchFailureDiagnostic::WorkspaceUnavailable {
            required_workspace_bytes,
            maximum_workspace_bytes,
        } = result
        else {
            panic!("a full snapshot must not be allocated beyond the work budget")
        };
        assert!(required_workspace_bytes > maximum_workspace_bytes);
        assert_eq!(
            maximum_workspace_bytes,
            options.limits.maximum_workspace_bytes
        );
        assert_eq!(
            engine.statistics.borrow().admitted_workspace_bytes,
            maximum_workspace_bytes
        );
    }
    #[test]
    fn finite_step_components_with_overflowed_norm_cannot_serialize_as_null_proof() {
        let options = AcceleratedOptions::default();
        let lattice = Lattice::new(vec![1e6], vec![1], 2).unwrap();
        let engine = Engine::new(&lattice, &options, 1).unwrap();
        let linear = krylov::Solution {
            state: vec![1.7e308; 3],
            iterations: 1,
            restarts: 0,
            true_residual_norm: 0.,
            relative_residual: 0.,
            operator_applications: 1,
            preconditioner_applications: 1,
            workspace_bytes: 0,
        };
        let result = capture_line_search(
            &engine,
            LineSearchCapture {
                lattice: &lattice,
                state: &[0.; 3],
                residual: &[1.; 3],
                current: 3f64.sqrt(),
                target: 1e-11,
                iteration: 0,
                amplitude: 1.,
                linear: &linear,
                controls: &options.krylov,
                trials: &[None; 40],
            },
        );
        let value = serde_json::to_value(result).unwrap();
        assert_eq!(value["availability"], "non_finite_observation");
        assert_eq!(value["quantity"], "undamped_step_norm");
        assert!(value.get("snapshot").is_none());
    }
}

#[cfg(test)]
#[path = "precision_audit.rs"]
mod precision_audit;
