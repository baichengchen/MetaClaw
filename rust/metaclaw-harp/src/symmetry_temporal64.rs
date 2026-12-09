//! Implementation-only, separately admitted temporal-validation controller.
//! Frozen24^3 fixture, rolling256-step windows, <=2048steps/600s/256MiB.
//! This is NOT a production trajectory certificate or physical qualification.
use crate::{
    Error,
    copper_edit::C64 as C,
    field_storage64::FieldStorage64,
    incident_field::{
        Dipole, Fields, ReciprocalElectricTarget, scattered_interference_power_sample,
    },
    physical::{
        EPS0, MU0,
        global_harmonic64::{ComplexField64, GlobalHarmonic64},
        sampler64::PhysicalSampler64,
    },
    symmetry_harmonic64::ExperimentalEvaluation64,
    symmetry_sampled::RawSampledSymmetryRun,
    tiled_grid::{Field, TilePlan64},
};
use std::time::{Duration, Instant};
pub const PROTOCOL: &str = "experimental-symmetry-temporal-validation/1";
pub const WINDOW: usize = 256;
pub const MAX_STEPS: usize = 2048;
pub const MAX_WINDOWS: usize = 8;
pub const MAX_BYTES: u64 = 256 << 20;
pub const SURFACES: [[[u64; 2]; 3]; 2] = [[[7, 17]; 3], [[8, 16]; 3]];
const PROFILE_BUDGET: u64 = 1 << 20;
const FIXED_WORKSPACE: u64 = 128 << 10; // fit/evaluator stack and bounded scalar output allowance
const SEGMENT: u64 = 1024;
const DRIFT: f64 = 1e-3;
const RESIDUAL: f64 = 1e-4;
const BALANCE: f64 = 0.005;
const SURFACE_TARGET: f64 = 1e-2;
#[derive(Clone, Copy, Debug)]
pub struct TemporalMemory64 {
    pub accounted_peak_bytes: u64,
    pub raw_run_bytes: u64,
    pub raw_preparation_peak_bytes: u64,
    pub full_field_samples: u64,
    pub fit_capacity_bytes: u64,
    pub rolling_capacity_bytes: u64,
    pub forcing_capacity_bytes: u64,
    pub residual_capacity_bytes: u64,
    pub metric_capacity_bytes: u64,
    pub workspace_bytes: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct TemporalWindow64 {
    pub window: usize,
    pub first_step: usize,
    pub last_step: usize,
    pub surfaces: [ExperimentalEvaluation64; 2],
    pub surface_e_h_drift: Option<[[f64; 2]; 2]>,
    pub target_drift: Option<[f64; 2]>,
    pub flux_drift: Option<[f64; 2]>,
    pub continuum_pla_loss_w: f64,
    pub loss_drift: Option<f64>,
    pub source_relative_residual: f64,
    pub magnetic_mismatch: f64,
    pub balance_error: [f64; 2],
    pub surface_target_difference: f64,
    pub surface_power_difference: f64,
    pub resolved_target: bool,
    pub resolved_power: bool,
    pub drift_pass: bool,
    pub drift_consecutive_passes: usize,
    pub drift_settled: bool,
    pub adjacent_pass: bool,
    pub consecutive_passes: usize,
    pub all_gates_admitted: bool,
}
pub struct TemporalValidation64<'p, 'a> {
    run: RawSampledSymmetryRun<'p, 'a>,
    rhs_fit: Vec<[f64; 3]>,
    windows: [Vec<C>; 2],
    normalization: Vec<f64>,
    loss: Vec<f64>,
    gram: [[[f64; 3]; 3]; 2],
    fe: Vec<(u64, C)>,
    fh: Vec<(u64, C)>,
    operator_rhs: ComplexField64,
    operator_input: ComplexField64,
    operator_output: ComplexField64,
    dipole: Dipole,
    kernel: ReciprocalElectricTarget,
    direct: C,
    incident_trace_norm: [[f64; 2]; 2],
    incident_h_norm: f64,
    target_floor: f64,
    power_floor: f64,
    rhs_norm: f64,
    completed: usize,
    samples: usize,
    streak: usize,
    drift_streak: usize,
    poisoned: bool,
    settled: bool,
    reports: [Option<TemporalWindow64>; MAX_WINDOWS],
    memory: TemporalMemory64,
    started: Instant,
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
fn relative(error: f64, a: f64, b: f64, floor: f64) -> Result<f64, Error> {
    if [error, a, b, floor].iter().any(|v| !v.is_finite())
        || error < 0.
        || a < 0.
        || b < 0.
        || floor <= 0.
    {
        return Err(Error::NonFinite);
    }
    let value = error / a.max(b).max(floor);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}
fn publication_fence(raw_failed: bool, observer_elapsed: Duration) -> Result<(), Error> {
    if raw_failed || observer_elapsed > Duration::from_secs(600) {
        Err(Error::InvalidClock)
    } else {
        Ok(())
    }
}
fn publish_report(
    reports: &mut [Option<TemporalWindow64>; MAX_WINDOWS],
    completed: &mut usize,
    report: TemporalWindow64,
    raw_failed: bool,
    observer_elapsed: Duration,
) -> Result<(), Error> {
    publication_fence(raw_failed, observer_elapsed)?;
    if *completed >= MAX_WINDOWS || report.window != *completed + 1 {
        return Err(Error::InvalidClock);
    }
    reports[*completed] = Some(report);
    *completed += 1;
    Ok(())
}
fn inverse(mut a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Error> {
    let row_norm = a
        .iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0f64, f64::max);
    if !row_norm.is_finite() || row_norm == 0. {
        return Err(Error::InvalidClock);
    }
    let mut b = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for k in 0..3 {
        let p = (k..3)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        if a[p][k].abs() < 1e-12 * row_norm {
            return Err(Error::DecompositionDidNotConverge);
        }
        a.swap(k, p);
        b.swap(k, p);
        let d = a[k][k];
        for j in 0..3 {
            a[k][j] /= d;
            b[k][j] /= d;
        }
        for i in 0..3 {
            if i != k {
                let m = a[i][k];
                for j in 0..3 {
                    a[i][j] -= m * a[k][j];
                    b[i][j] -= m * b[k][j];
                }
            }
        }
    }
    let inv_norm = b
        .iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0f64, f64::max);
    if !inv_norm.is_finite() || row_norm * inv_norm > 1e8 {
        return Err(Error::DecompositionDidNotConverge);
    }
    Ok(b)
}
fn vec_fill<T: Copy>(n: usize, value: T) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Shape)?;
    v.resize(n, value);
    Ok(v)
}
fn native_position(axes: &[Vec<f64>; 3], f: Field, c: usize, q: [u64; 3]) -> [f64; 3] {
    core::array::from_fn(|a| {
        let i = q[a] as usize;
        if (f == Field::Electric) == (a == c) {
            (axes[a][i] + axes[a][i + 1]) / 2.
        } else {
            axes[a][i]
        }
    })
}
/// Retained negative-time source increments converted to the positive-time operator.
// GlobalHarmonic64 is already exp(+i omega t). Fitted fields are NOT conjugated.
fn operator_fit(value: C) -> Result<C, Error> {
    if finite(value) {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}
fn next_streak(previous: usize, pass: bool) -> usize {
    if pass { previous + 1 } else { 0 }
}
fn resolved_power_signal(loss: f64, flux: [f64; 2], floor: f64) -> bool {
    floor.is_finite()
        && floor > 0.
        && loss.is_finite()
        && loss >= floor
        && flux.iter().all(|&p| p.is_finite() && p <= -floor)
}
fn continuum_loss_value(loss: &[f64], e: &[C]) -> Result<f64, Error> {
    if loss.len() > e.len() || loss.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err(Error::InvalidCoefficient);
    }
    let value = 0.5
        * loss
            .iter()
            .zip(e)
            .map(|(&rate, &v)| rate * v.norm_sqr())
            .sum::<f64>();
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::NonFinite)
    }
}
fn forcing(delta: C, dt: f64, loss: f64, electric: bool) -> Result<C, Error> {
    let divisor = if electric {
        dt / (1. + 0.5 * dt * loss)
    } else {
        dt
    };
    let result = delta.conj() / divisor;
    if divisor <= 0. || !divisor.is_finite() || !finite(result) {
        return Err(Error::NonFinite);
    }
    Ok(result)
}
fn frozen_fixture(run: &RawSampledSymmetryRun<'_, '_>) -> Result<(), Error> {
    let input = run.plan().input();
    let dx = 5. * 2f64.powi(-13);
    if run.failed()
        || run.completed_steps() != 0
        || run.temporal_validation_admission() != Some(MAX_STEPS)
        || run.plan().grid().cells() != [24; 3]
        || run.dt() != 0.7 * dx / (299792458. * 3f64.sqrt())
        || input.frequency_hz != 60e9
        || input.source_position_m != [0., 0., -5.]
        || input.moment_x_re_im != [1e-15, 0.3e-15]
        || input.material.epsilon_r != [2.57; 3]
        || input.material.mu_r != [1.; 3]
        || input.material.sigma_s_m != std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015
        || input.height.origin_m != [-dx, -dx, 0.]
        || input.height.pitch_m != [dx / 2.; 2]
        || input.height.shape != [4; 2]
        || input.height.material != 0
    {
        return Err(Error::InvalidCoefficient);
    }
    for a in 0..3 {
        if input.axes[a].len() != 25
            || input.axes[a]
                .iter()
                .enumerate()
                .any(|(i, &x)| x != (i as f64 - 12.) * dx)
            || input.mask_bounds[a] != [input.axes[a][5], input.axes[a][19]]
        {
            return Err(Error::InvalidGrid);
        }
    }
    for (i, &h) in input.height.heights_m.iter().enumerate() {
        let x = (i % 4).min(3 - i % 4);
        let y = (i / 4).min(3 - i / 4);
        if h != dx * [0.25, 0.5, 0.75, 1.][2 * y + x] {
            return Err(Error::InvalidCoefficient);
        }
    }
    Ok(())
}
impl<'p, 'a> TemporalValidation64<'p, 'a> {
    /// Preflight/preparation only. Propagation needs separate reviewed permission.
    /// Frozen physical inputs, thresholds, windows, surfaces and caps are not caller parameters.
    pub fn prepare(run: RawSampledSymmetryRun<'p, 'a>, budget: u64) -> Result<Self, Error> {
        let started = Instant::now();
        frozen_fixture(&run)?;
        if budget > MAX_BYTES {
            return Err(Error::Shape);
        }
        let grid = run.plan().grid();
        let ne = grid.count(Field::Electric);
        let nh = grid.count(Field::Magnetic);
        let total = add(ne, nh)?;
        let fit_bytes = mul(total, 24)?;
        let rolling_bytes = mul(total, 32)?;
        let forcing_bytes = mul(total, core::mem::size_of::<(u64, C)>() as u64)?;
        let field_bytes = mul(FieldStorage64::required_bytes(ne, SEGMENT)?, 2)?;
        let residual_bytes = mul(field_bytes, 3)?;
        let metric_bytes = mul(add(total, ne)?, 8)?;
        let raw = run.memory().accounted_live_bytes;
        let raw_preparation_peak = run.memory().planned_payload_peak.max(raw);
        let base = add(
            raw.checked_sub(core::mem::size_of::<RawSampledSymmetryRun<'_, '_>>() as u64)
                .ok_or(Error::Overflow)?,
            core::mem::size_of::<Self>() as u64,
        )?;
        let workspace = add(PROFILE_BUDGET, FIXED_WORKSPACE)?;
        let planned = [
            fit_bytes,
            rolling_bytes,
            forcing_bytes,
            residual_bytes,
            metric_bytes,
            workspace,
            1024,
        ]
        .into_iter()
        .try_fold(base, add)?;
        if planned.max(raw_preparation_peak) > budget {
            return Err(Error::Shape);
        }
        let input = run.plan().input();
        // Regenerate only the frozen small CPML profile within the admitted
        // PROFILE_BUDGET workspace; no historical source identity substitutes.
        let expected_profiles = crate::physical::boundary64::exterior_cpml(
            input.axes,
            run.dt(),
            [[2; 2]; 3],
            crate::physical::CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )?;
        if input.profiles.electric != expected_profiles.electric
            || input.profiles.magnetic != expected_profiles.magnetic
        {
            return Err(Error::InvalidCoefficient);
        }
        drop(expected_profiles);
        let sampler = PhysicalSampler64::new(
            input.axes,
            std::slice::from_ref(input.material),
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        for limits in SURFACES {
            let bounds = core::array::from_fn(|a| {
                [
                    input.axes[a][limits[a][0] as usize],
                    input.axes[a][limits[a][1] as usize],
                ]
            });
            let margin = 2. * (input.axes[0][1] - input.axes[0][0]);
            if !sampler.supports_inside(bounds, margin)
                || (0..3).any(|a| {
                    bounds[a][0] < input.mask_bounds[a][0] + margin
                        || bounds[a][1] > input.mask_bounds[a][1] - margin
                })
            {
                return Err(Error::InvalidGrid);
            }
        }
        let rhs_fit = vec_fill(total as usize, [0.; 3])?;
        let windows = [
            vec_fill(total as usize, C::new(0., 0.))?,
            vec_fill(total as usize, C::new(0., 0.))?,
        ];
        let mut normalization = vec_fill(total as usize, 0.)?;
        let mut loss = vec_fill(ne as usize, 0.)?;
        let mut fe = Vec::new();
        fe.try_reserve_exact(ne as usize)
            .map_err(|_| Error::Shape)?;
        let mut fh = Vec::new();
        fh.try_reserve_exact(nh as usize)
            .map_err(|_| Error::Shape)?;
        let dipole = Dipole::new(
            input.source_position_m,
            input.frequency_hz,
            [
                C::new(input.moment_x_re_im[0], input.moment_x_re_im[1]),
                C::new(0., 0.),
                C::new(0., 0.),
            ],
            "frozen temporal validation source",
        )
        .map_err(|_| Error::InvalidCoefficient)?;
        let kernel = ReciprocalElectricTarget::new(60e9, [0., 0., 3000.], 0)
            .map_err(|_| Error::InvalidCoefficient)?;
        let heap = (dipole.heap_bytes() + kernel.heap_bytes()) as u64;
        if heap > 1024 {
            return Err(Error::Shape);
        }
        let direct = dipole
            .field([0., 0., 3000.])
            .map_err(|_| Error::NonFinite)?
            .e[0]
            .conj();
        let target_floor = direct.norm() * 1e-6;
        let center = dipole.field([0., 0., 0.]).map_err(|_| Error::NonFinite)?;
        let area = (input.axes[0][17] - input.axes[0][7]) * (input.axes[1][17] - input.axes[1][7]);
        let power_floor = 0.5
            * (center.e[0] * center.h[1].conj() - center.e[1] * center.h[0].conj()).re
            * area
            * 1e-12;
        if !power_floor.is_finite()
            || power_floor <= 0.
            || !target_floor.is_finite()
            || target_floor <= 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut incident_h_norm = 0f64;
        for f in [Field::Electric, Field::Magnetic] {
            let offset = if f == Field::Electric { 0 } else { ne };
            for i in 0..grid.count(f) {
                let (c, q) = grid.decode(f, i).ok_or(Error::InvalidIndex)?;
                let damping = if f == Field::Electric {
                    let m = sampler.electric(c, q)?;
                    normalization[i as usize] = m.mass.sqrt();
                    loss[i as usize] = m.loss;
                    m.loss
                } else {
                    normalization[(offset + i) as usize] = MU0 * sampler.magnetic(c, q)?;
                    0.
                };
                let z = run.correction(f, c, q)?;
                if z != C::new(0., 0.) {
                    let value = forcing(z, run.dt(), damping, f == Field::Electric)?;
                    if f == Field::Electric {
                        fe.push((i, value));
                    } else {
                        fh.push((i, value));
                    }
                }
                if f == Field::Magnetic {
                    let z = dipole
                        .field(native_position(input.axes, f, c, q))
                        .map_err(|_| Error::NonFinite)?
                        .h[c]
                        * normalization[(offset + i) as usize];
                    incident_h_norm = incident_h_norm.hypot(z.norm());
                }
            }
        }
        if normalization.iter().any(|v| !v.is_finite() || *v <= 0.)
            || !incident_h_norm.is_finite()
            || incident_h_norm <= 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut incident_trace_norm = [[0f64; 2]; 2];
        for (s, limits) in SURFACES.into_iter().enumerate() {
            let plan = crate::surface_capture64::SurfaceCapturePlan64::new(grid, limits)?;
            for (b, block) in plan.blocks().iter().enumerate() {
                let f = usize::from(block.field == Field::Magnetic);
                for j in 0..block.bounds.count()? {
                    let index = plan.global_index(b, j)?;
                    let (c, q) = grid.decode(block.field, index).ok_or(Error::InvalidIndex)?;
                    if block.field == Field::Electric {
                        let m = sampler.electric(c, q)?;
                        if m.epsilon != 1. || m.loss != 0. {
                            return Err(Error::InvalidCoefficient);
                        }
                    }
                    let fields = dipole
                        .field(native_position(input.axes, block.field, c, q))
                        .map_err(|_| Error::NonFinite)?;
                    let z = if f == 0 { fields.e[c] } else { fields.h[c] };
                    incident_trace_norm[s][f] = incident_trace_norm[s][f].hypot(z.norm());
                }
            }
        }
        let op = GlobalHarmonic64::new(sampler, input.profiles, run.dt(), 60e9, PROFILE_BUDGET)?;
        let mut operator_rhs = ComplexField64::zeroed(ne, SEGMENT, field_bytes)?;
        let operator_input = ComplexField64::zeroed(ne, SEGMENT, field_bytes)?;
        let operator_output = ComplexField64::zeroed(ne, SEGMENT, field_bytes)?;
        op.rhs_from_sparse(&fe, &fh, &mut operator_rhs, planned, ne)?;
        let mut rhs_norm = 0f64;
        for i in 0..ne {
            rhs_norm = rhs_norm.hypot(operator_rhs.get(i)?.norm());
        }
        if !rhs_norm.is_finite() || rhs_norm < 1e-300 {
            return Err(Error::InvalidCoefficient);
        }
        drop(op);
        let actual_fit = mul(rhs_fit.capacity() as u64, 24)?;
        let actual_roll = mul((windows[0].capacity() + windows[1].capacity()) as u64, 16)?;
        let actual_force = mul(
            (fe.capacity() + fh.capacity()) as u64,
            core::mem::size_of::<(u64, C)>() as u64,
        )?;
        let actual_metric = mul((normalization.capacity() + loss.capacity()) as u64, 8)?;
        let actual_residual = add(
            add(
                operator_rhs.allocated_bytes(),
                operator_input.allocated_bytes(),
            )?,
            operator_output.allocated_bytes(),
        )?;
        let actual = [
            actual_fit,
            actual_roll,
            actual_force,
            actual_metric,
            actual_residual,
            workspace,
            heap,
        ]
        .into_iter()
        .try_fold(base, add)?;
        if actual.max(raw_preparation_peak) > budget {
            return Err(Error::Shape);
        }
        let memory = TemporalMemory64 {
            accounted_peak_bytes: actual.max(raw_preparation_peak),
            raw_run_bytes: raw,
            raw_preparation_peak_bytes: raw_preparation_peak,
            full_field_samples: total,
            fit_capacity_bytes: actual_fit,
            rolling_capacity_bytes: actual_roll,
            forcing_capacity_bytes: actual_force,
            residual_capacity_bytes: actual_residual,
            metric_capacity_bytes: actual_metric,
            workspace_bytes: workspace,
        };
        publication_fence(run.failed(), started.elapsed())?;
        Ok(Self {
            run,
            rhs_fit,
            windows,
            normalization,
            loss,
            gram: [[[0.; 3]; 3]; 2],
            fe,
            fh,
            operator_rhs,
            operator_input,
            operator_output,
            dipole,
            kernel,
            direct,
            incident_trace_norm,
            incident_h_norm,
            target_floor,
            power_floor,
            rhs_norm,
            completed: 0,
            samples: 0,
            streak: 0,
            drift_streak: 0,
            poisoned: false,
            settled: false,
            reports: [None; MAX_WINDOWS],
            memory,
            started,
        })
    }
    pub fn memory(&self) -> TemporalMemory64 {
        self.memory
    }
    pub fn source_forcing_entries(&self) -> [usize; 2] {
        [self.fe.len(), self.fh.len()]
    }
    pub fn completed_steps(&self) -> usize {
        self.run.completed_steps()
    }
    pub fn poisoned(&self) -> bool {
        self.poisoned || self.run.failed()
    }
    pub fn reports(&self) -> &[Option<TemporalWindow64>; MAX_WINDOWS] {
        &self.reports
    }
    pub fn drift_settled(&self) -> bool {
        self.drift_streak >= 3 && !self.poisoned()
    }
    pub fn all_gates_admitted(&self) -> bool {
        self.settled && !self.poisoned()
    }
    /// Reserved for separately reviewed native execution. Preparation/tests do not call this.
    pub fn advance_capture(&mut self) -> Result<Option<TemporalWindow64>, Error> {
        if self.poisoned() || self.settled || self.completed == MAX_WINDOWS {
            self.poisoned = true;
            return Err(Error::InvalidClock);
        }
        self.poisoned = true;
        if self.started.elapsed() > Duration::from_secs(600)
            || self.run.completed_steps() != self.completed * WINDOW + self.samples
        {
            return Err(Error::InvalidClock);
        }
        self.run.advance(1)?;
        let step = self.completed * WINDOW + self.samples + 1;
        if self.run.failed() || self.run.completed_steps() != step {
            return Err(Error::InvalidClock);
        }
        let phase = [
            std::f64::consts::TAU * 60e9 * step as f64 * self.run.dt(),
            std::f64::consts::TAU * 60e9 * (step as f64 - 0.5) * self.run.dt(),
        ];
        let basis = phase.map(|p| [1., p.cos(), p.sin()]);
        let grid = self.run.plan().grid();
        let ne = grid.count(Field::Electric);
        for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
            let offset = if slot == 0 { 0 } else { ne };
            for i in 0..grid.count(f) {
                let (c, q) = grid.decode(f, i).ok_or(Error::InvalidIndex)?;
                let v = self.run.get(f, c, q)?;
                let row = &mut self.rhs_fit[(offset + i) as usize];
                for j in 0..3 {
                    row[j] += v * basis[slot][j];
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite);
                }
            }
        }
        for (f, x) in basis.iter().enumerate() {
            for i in 0..3 {
                for j in 0..3 {
                    self.gram[f][i][j] += x[i] * x[j];
                }
            }
        }
        self.samples += 1;
        let report = if self.samples == WINDOW {
            Some(self.finish_window()?)
        } else {
            None
        };
        if let Some(value) = report {
            // Complete all workspace resets before the publication fence. A
            // timeout/failed raw run never appends this newly computed report.
            self.rhs_fit.fill([0.; 3]);
            self.gram = [[[0.; 3]; 3]; 2];
            publish_report(
                &mut self.reports,
                &mut self.completed,
                value,
                self.run.failed(),
                self.started.elapsed(),
            )?;
            self.samples = 0;
            self.streak = value.consecutive_passes;
            self.drift_streak = value.drift_consecutive_passes;
            self.settled = value.all_gates_admitted;
        } else {
            publication_fence(self.run.failed(), self.started.elapsed())?;
        }
        self.poisoned = false;
        Ok(report)
    }
    fn finish_window(&mut self) -> Result<TemporalWindow64, Error> {
        let inverses = [inverse(self.gram[0])?, inverse(self.gram[1])?];
        let slot = self.completed % 2;
        let grid = self.run.plan().grid();
        let ne = grid.count(Field::Electric);
        for (i, rhs) in self.rhs_fit.iter().enumerate() {
            let f = usize::from(i >= ne as usize);
            let coeff: [f64; 3] =
                core::array::from_fn(|k| (0..3).map(|j| inverses[f][k][j] * rhs[j]).sum());
            let z = C::new(coeff[1], -coeff[2]);
            if !finite(z) {
                return Err(Error::NonFinite);
            }
            self.windows[slot][i] = z;
        }
        let current = &self.windows[slot];
        let input = self.run.plan().input();
        let sampler = PhysicalSampler64::new(
            input.axes,
            std::slice::from_ref(input.material),
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        let op =
            GlobalHarmonic64::new(sampler, input.profiles, self.run.dt(), 60e9, PROFILE_BUDGET)?;
        for i in 0..ne {
            self.operator_input
                .set(i, operator_fit(current[i as usize])?)?;
        }
        let tiles = TilePlan64::new(grid, [4; 3])?;
        op.apply(
            &tiles,
            &self.operator_input,
            &mut self.operator_output,
            self.memory.accounted_peak_bytes,
            ne,
        )?;
        let mut error = 0f64;
        for i in 0..ne {
            error = error.hypot((self.operator_output.get(i)? - self.operator_rhs.get(i)?).norm());
        }
        let residual = error / self.rhs_norm;
        let mut he = 0f64;
        let mut hn = 0f64;
        let mut hm = 0f64;
        for i in 0..grid.count(Field::Magnetic) {
            let forcing = self
                .fh
                .binary_search_by_key(&i, |p| p.0)
                .map_or(C::new(0., 0.), |j| self.fh[j].1);
            let predicted = op.magnetic_phasor(&self.operator_input, i, forcing)?;
            let measured = operator_fit(current[(ne + i) as usize])?;
            he = he.hypot((predicted - measured).norm());
            hn = hn.hypot(predicted.norm());
            hm = hm.hypot(measured.norm());
        }
        let magnetic_mismatch = relative(he, hn, hm, self.incident_h_norm * 1e-12)?;
        drop(op);
        let continuum_loss = continuum_loss_value(&self.loss, current)?;
        let read = |f: Field, c: usize, q: [u64; 3]| -> Result<C, Error> {
            let i = grid.index(f, c, q).ok_or(Error::InvalidIndex)?
                + if f == Field::Electric { 0 } else { ne };
            Ok(current[i as usize] / self.normalization[i as usize])
        };
        let surfaces = [
            evaluate_surface(
                input.axes,
                SURFACES[0],
                &self.dipole,
                &self.kernel,
                self.direct,
                &read,
            )?,
            evaluate_surface(
                input.axes,
                SURFACES[1],
                &self.dipole,
                &self.kernel,
                self.direct,
                &read,
            )?,
        ];
        let mut e_h_drift = [[f64::INFINITY; 2]; 2];
        let mut target_drift = [f64::INFINITY; 2];
        let mut flux_drift = [f64::INFINITY; 2];
        let mut loss_drift = f64::INFINITY;
        if self.completed > 0 {
            let previous = &self.windows[1 - slot];
            let old = self.reports[self.completed - 1].ok_or(Error::InvalidClock)?;
            for (s, limits) in SURFACES.into_iter().enumerate() {
                let plan = crate::surface_capture64::SurfaceCapturePlan64::new(grid, limits)?;
                let mut difference = [0f64; 2];
                let mut nn = [0f64; 2];
                let mut pn = [0f64; 2];
                for (b, block) in plan.blocks().iter().enumerate() {
                    let f = usize::from(block.field == Field::Magnetic);
                    for j in 0..block.bounds.count()? {
                        let i = (plan.global_index(b, j)? + if f == 0 { 0 } else { ne }) as usize;
                        let x = current[i] / self.normalization[i];
                        let y = previous[i] / self.normalization[i];
                        difference[f] = difference[f].hypot((x - y).norm());
                        nn[f] = nn[f].hypot(x.norm());
                        pn[f] = pn[f].hypot(y.norm());
                    }
                }
                for f in 0..2 {
                    e_h_drift[s][f] = relative(
                        difference[f],
                        nn[f],
                        pn[f],
                        self.incident_trace_norm[s][f] * 1e-12,
                    )?;
                }
                target_drift[s] = relative(
                    (surfaces[s].enclosed - old.surfaces[s].enclosed).norm(),
                    surfaces[s].enclosed.norm(),
                    old.surfaces[s].enclosed.norm(),
                    self.target_floor,
                )?;
                flux_drift[s] = relative(
                    (surfaces[s].corrected_outward_power_w
                        - old.surfaces[s].corrected_outward_power_w)
                        .abs(),
                    surfaces[s].corrected_outward_power_w.abs(),
                    old.surfaces[s].corrected_outward_power_w.abs(),
                    self.power_floor,
                )?;
            }
            loss_drift = relative(
                (continuum_loss - old.continuum_pla_loss_w).abs(),
                continuum_loss.abs(),
                old.continuum_pla_loss_w.abs(),
                self.power_floor,
            )?;
        }
        let balance_error = surfaces.map(|s| {
            (s.corrected_outward_power_w + continuum_loss).abs()
                / s.corrected_outward_power_w
                    .abs()
                    .max(continuum_loss)
                    .max(self.power_floor)
        });
        let surface_target_difference = relative(
            (surfaces[0].enclosed - surfaces[1].enclosed).norm(),
            surfaces[0].enclosed.norm(),
            surfaces[1].enclosed.norm(),
            self.target_floor,
        )?;
        let surface_power_difference =
            (surfaces[0].corrected_outward_power_w - surfaces[1].corrected_outward_power_w).abs()
                / surfaces[0]
                    .corrected_outward_power_w
                    .abs()
                    .max(surfaces[1].corrected_outward_power_w.abs())
                    .max(continuum_loss)
                    .max(self.power_floor);
        let resolved_target = surfaces
            .iter()
            .all(|s| s.enclosed.norm() >= self.target_floor);
        let resolved_power = resolved_power_signal(
            continuum_loss,
            surfaces.map(|s| s.corrected_outward_power_w),
            self.power_floor,
        );
        if [
            residual,
            magnetic_mismatch,
            continuum_loss,
            surface_target_difference,
            surface_power_difference,
        ]
        .iter()
        .chain(&balance_error)
        .any(|x| !x.is_finite())
            || continuum_loss < 0.
        {
            return Err(Error::NonFinite);
        }
        let previous = self.completed.checked_sub(1).and_then(|i| self.reports[i]);
        let previous_resolved = previous.is_some_and(|r| r.resolved_target && r.resolved_power);
        // Drift-only diagnostics do not silently become physical power admission.
        // Stable positive flux can be reported as stable while failing balance/sign gates.
        let drift_resolved = resolved_target
            && continuum_loss >= self.power_floor
            && surfaces
                .iter()
                .all(|s| s.corrected_outward_power_w.abs() >= self.power_floor)
            && previous.is_some_and(|r| {
                r.resolved_target
                    && r.continuum_pla_loss_w >= self.power_floor
                    && r.surfaces
                        .iter()
                        .all(|s| s.corrected_outward_power_w.abs() >= self.power_floor)
            });
        let drift_pass = drift_resolved
            && e_h_drift
                .iter()
                .flatten()
                .chain(&target_drift)
                .chain(&flux_drift)
                .all(|&v| v <= DRIFT)
            && loss_drift <= DRIFT;
        let adjacent_pass = drift_pass
            && previous_resolved
            && resolved_power
            && residual <= RESIDUAL
            && magnetic_mismatch <= DRIFT
            && balance_error.iter().all(|&v| v <= BALANCE)
            && surface_target_difference <= SURFACE_TARGET
            && surface_power_difference <= BALANCE;
        let streak = next_streak(self.streak, adjacent_pass);
        let drift_streak = next_streak(self.drift_streak, drift_pass);
        let record = TemporalWindow64 {
            window: self.completed + 1,
            first_step: self.completed * WINDOW + 1,
            last_step: (self.completed + 1) * WINDOW,
            surfaces,
            surface_e_h_drift: (self.completed > 0).then_some(e_h_drift),
            target_drift: (self.completed > 0).then_some(target_drift),
            flux_drift: (self.completed > 0).then_some(flux_drift),
            continuum_pla_loss_w: continuum_loss,
            loss_drift: (self.completed > 0).then_some(loss_drift),
            source_relative_residual: residual,
            magnetic_mismatch,
            balance_error,
            surface_target_difference,
            surface_power_difference,
            resolved_target,
            resolved_power,
            drift_pass,
            drift_consecutive_passes: drift_streak,
            drift_settled: drift_streak >= 3,
            adjacent_pass,
            consecutive_passes: streak,
            all_gates_admitted: streak >= 3,
        };
        Ok(record)
    }
}
/// Face-local collocation on full physical coordinates, without orbit weighting.
fn interpolate(
    axes: &[Vec<f64>; 3],
    limits: [[u64; 2]; 3],
    face: usize,
    f: Field,
    c: usize,
    mut cell: [u64; 3],
    read: &impl Fn(Field, usize, [u64; 3]) -> Result<C, Error>,
) -> Result<C, Error> {
    let normal = face / 2;
    if c == normal {
        return Ok(C::new(0., 0.));
    }
    let k = limits[normal][face % 2];
    cell[normal] = k;
    let mut weights = [0.; 3];
    if f == Field::Electric {
        weights[3 - normal - c] = 0.5;
    } else {
        cell[normal] = k - 1;
        weights[c] = 0.5;
        let axis = &axes[normal];
        let k = k as usize;
        weights[normal] = (axis[k] - axis[k - 1]) / (axis[k + 1] - axis[k - 1]);
    }
    let mut sum = C::new(0., 0.);
    for bits in 0..8 {
        let w = (0..3)
            .map(|a| {
                if (bits >> a) & 1 == 0 {
                    1. - weights[a]
                } else {
                    weights[a]
                }
            })
            .product::<f64>();
        if w == 0. {
            continue;
        }
        let q = core::array::from_fn(|a| cell[a] + ((bits >> a) & 1) as u64);
        sum += w * read(f, c, q)?;
    }
    Ok(sum)
}
fn evaluate_surface(
    axes: &[Vec<f64>; 3],
    limits: [[u64; 2]; 3],
    dipole: &Dipole,
    kernel: &ReciprocalElectricTarget,
    direct: C,
    read: &impl Fn(Field, usize, [u64; 3]) -> Result<C, Error>,
) -> Result<ExperimentalEvaluation64, Error> {
    let zero = Fields {
        e: [C::new(0., 0.); 3],
        h: [C::new(0., 0.); 3],
    };
    let mut raw = [C::new(0., 0.); 2];
    let mut incident = raw;
    let mut power = [0.; 2];
    let mut quadrature = 0;
    let read_incident = |f, c, q| {
        let fields = dipole
            .field(native_position(axes, f, c, q))
            .map_err(|_| Error::NonFinite)?;
        Ok(if f == Field::Electric {
            fields.e[c].conj()
        } else {
            fields.h[c].conj()
        })
    };
    for face in 0..6 {
        let normal = face / 2;
        let a = (normal + 1) % 3;
        let b = (normal + 2) % 3;
        for i in limits[a][0]..limits[a][1] {
            for j in limits[b][0]..limits[b][1] {
                let mut cell = [0; 3];
                cell[normal] = limits[normal][face % 2];
                cell[a] = i;
                cell[b] = j;
                let p = core::array::from_fn(|q| {
                    if q == normal {
                        axes[q][cell[q] as usize]
                    } else {
                        (axes[q][cell[q] as usize] + axes[q][cell[q] as usize + 1]) / 2.
                    }
                });
                let n = core::array::from_fn(|q| {
                    if q == normal {
                        if face % 2 == 0 { -1. } else { 1. }
                    } else {
                        0.
                    }
                });
                let area = (axes[a][i as usize + 1] - axes[a][i as usize])
                    * (axes[b][j as usize + 1] - axes[b][j as usize]);
                let weights = kernel
                    .weights(p, n, area)
                    .map_err(|_| Error::InvalidCoefficient)?;
                let mut total = zero;
                let mut inc = zero;
                for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                    for c in 0..3 {
                        let v = interpolate(axes, limits, face, f, c, cell, read)?;
                        let vi = interpolate(axes, limits, face, f, c, cell, &read_incident)?;
                        if slot == 0 {
                            total.e[c] = v;
                            inc.e[c] = vi;
                        } else {
                            total.h[c] = v;
                            inc.h[c] = vi;
                        }
                        raw[slot] += weights[3 * slot + c].conj() * v;
                        incident[slot] += weights[3 * slot + c].conj() * vi;
                    }
                }
                let exact = dipole.field(p).map_err(|_| Error::NonFinite)?;
                let exact = Fields {
                    e: exact.e.map(|z| z.conj()),
                    h: exact.h.map(|z| z.conj()),
                };
                power[0] += scattered_interference_power_sample(total, zero, zero, n, area)
                    .map_err(|_| Error::NonFinite)?;
                power[1] += scattered_interference_power_sample(total, inc, exact, n, area)
                    .map_err(|_| Error::NonFinite)?;
                quadrature += 1;
            }
        }
    }
    let enclosed = raw[0] + raw[1] - incident[0] - incident[1];
    let total = enclosed + direct;
    if raw
        .iter()
        .chain(&incident)
        .chain([&total, &enclosed, &direct])
        .any(|&z| !finite(z))
        || power.iter().any(|v| !v.is_finite())
    {
        return Err(Error::NonFinite);
    }
    Ok(ExperimentalEvaluation64 {
        raw_parts: raw,
        incident_parts: incident,
        direct_feed: direct,
        enclosed,
        total,
        raw_outward_power_w: power[0],
        corrected_outward_power_w: power[1],
        quadrature_points: quadrature,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frozen_forcing_keeps_loss_and_phase_conventions() {
        let dt = 0.03;
        let loss = 7.;
        let fe = C::new(2., -3.);
        let fh = C::new(-0.7, 0.2);
        let cb = dt / (1. + 0.5 * dt * loss);
        assert!((forcing(fe.conj() * cb, dt, loss, true).unwrap() - fe).norm() < 1e-14);
        assert!((forcing(fh.conj() * dt, dt, loss, false).unwrap() - fh).norm() < 1e-14);
        assert!((forcing(fe.conj() * cb, dt, loss, true).unwrap() - fe.conj()).norm() > 1.);
        assert!(forcing(fe, 0., loss, true).is_err());
    }
    #[test]
    fn fit_has_fixed_condition_gate_and_native_half_step_phase() {
        assert!(inverse([[1.; 3]; 3]).is_err());
        let z = C::new(2., -3.);
        for offset in [0., -0.5] {
            let mut gram = [[0.; 3]; 3];
            let mut rhs = [0.; 3];
            for n in 1..=WINDOW {
                let p = 0.317 * (n as f64 + offset);
                let x = [1., p.cos(), p.sin()];
                let v = 0.4 + (z * C::from_polar(1., p)).re;
                for i in 0..3 {
                    rhs[i] += v * x[i];
                    for j in 0..3 {
                        gram[i][j] += x[i] * x[j];
                    }
                }
            }
            let inv = inverse(gram).unwrap();
            let c: [f64; 3] = core::array::from_fn(|i| (0..3).map(|j| inv[i][j] * rhs[j]).sum());
            assert!((C::new(c[1], -c[2]) - z).norm() < 1e-13);
        }
    }
    #[test]
    fn drift_is_symmetric_and_rejects_nonfinite() {
        assert_eq!(
            relative(2., 3., 4., 0.1).unwrap(),
            relative(2., 4., 3., 0.1).unwrap()
        );
        assert_eq!(relative(2., 1., 1., 0.1).unwrap(), 2.);
        assert!(relative(f64::NAN, 1., 1., 0.1).is_err());
        assert!(relative(0., 0., 0., 0.).is_err());
        assert!(mul(u64::MAX, 56).is_err());
    }
    #[test]
    fn affine_staggered_collocation_is_exact_without_mirror_faces() {
        let axes = core::array::from_fn(|_| {
            (0..=24)
                .map(|i| (i as f64 - 12.) * 0.001)
                .collect::<Vec<_>>()
        });
        let limits = SURFACES[0];
        let affine =
            |p: [f64; 3]| C::new(1. + 2. * p[0] - 3. * p[1] + 4. * p[2], 0.3 + p[0] + p[1]);
        for face in 0..6 {
            let normal = face / 2;
            let mut cell = [9, 10, 11];
            cell[normal] = limits[normal][face % 2];
            let p = core::array::from_fn(|a| {
                if a == normal {
                    axes[a][cell[a] as usize]
                } else {
                    (axes[a][cell[a] as usize] + axes[a][cell[a] as usize + 1]) / 2.
                }
            });
            assert_ne!(p[normal], 0.);
            for f in [Field::Electric, Field::Magnetic] {
                for c in 0..3 {
                    let got = interpolate(&axes, limits, face, f, c, cell, &|f, c, q| {
                        Ok(affine(native_position(&axes, f, c, q)))
                    })
                    .unwrap();
                    let expected = if c == normal {
                        C::new(0., 0.)
                    } else {
                        affine(p)
                    };
                    assert!((got - expected).norm() < 1e-14);
                }
            }
        }
    }
    #[test]
    fn positive_time_fitted_fields_match_independent_native_complex_operator() {
        use crate::physical::{
            CpmlSettings, Material, PhysicalMesh, boundary64::exterior_cpml, cpml_profiles,
            open_harmonic::OpenHarmonic,
        };
        let dims = [5, 6, 7];
        let axes =
            core::array::from_fn(|a| (0..=dims[a]).map(|i| i as f64 * 0.0006).collect::<Vec<_>>());
        let materials = [Material {
            id: "non-real operator convention".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.15,
        }];
        let heights = [crate::physical::HeightField {
            id: "lossy non-real synthetic".into(),
            material: 0,
            origin_m: [0.0008; 3],
            pitch_m: [0.0007, 0.0011],
            shape: [2, 2],
            heights_m: vec![0.000713, 0.001117, 0.001319, 0.001711],
        }];
        let mesh = PhysicalMesh::compile_with_height_fields(
            axes.clone(),
            &materials,
            &[],
            &[],
            &heights,
            true,
        )
        .unwrap();
        let dt = 0.5 * mesh.cfl_limit();
        let settings = CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 1e9,
            grading_order: 3.,
        };
        let native_profiles = cpml_profiles(&mesh, dt, [[1; 2]; 3], settings).unwrap();
        let profiles = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).unwrap();
        let native =
            OpenHarmonic::new(&mesh, dt, 60e9, &native_profiles, 1000, 64 << 20, 40, 10).unwrap();
        let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
        let grid = sampler.layout();
        let ne = grid.count(Field::Electric);
        let nh = grid.count(Field::Magnetic);
        let global = GlobalHarmonic64::new(sampler, &profiles, dt, 60e9, 1 << 20).unwrap();
        let fitted: Vec<C> = (0..ne)
            .map(|i| C::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
            .collect();
        let mut input = ComplexField64::zeroed(ne, 31, 1 << 20).unwrap();
        let mut output = ComplexField64::zeroed(ne, 31, 1 << 20).unwrap();
        for (i, &v) in fitted.iter().enumerate() {
            input.set(i as u64, operator_fit(v).unwrap()).unwrap();
        }
        let expected = native.apply(&fitted);
        let tiles = TilePlan64::new(grid, [2, 3, 2]).unwrap();
        global
            .apply(&tiles, &input, &mut output, 3 << 20, ne)
            .unwrap();
        let mut error = 0f64;
        let mut denominator = 0f64;
        for i in 0..ne {
            error = error.hypot((output.get(i).unwrap() - expected[i as usize]).norm());
            denominator = denominator.hypot(expected[i as usize].norm());
        }
        assert!(error / denominator < 2e-12);
        // A non-real sparse source exercises source-only conjugation and cb.
        let rate_e = C::new(0.2, -0.7);
        let rate_h = C::new(-0.3, 0.8);
        let loss = 7.;
        let cb = dt / (1. + 0.5 * dt * loss);
        let fe = [(0, forcing(rate_e.conj() * cb, dt, loss, true).unwrap())];
        let fh = [(1, forcing(rate_h.conj() * dt, dt, 0., false).unwrap())];
        let mut dense_h = vec![C::new(0., 0.); nh as usize];
        dense_h[1] = rate_h;
        let mut expected_rhs = native.ce.matvec_c(&dense_h);
        expected_rhs[0] += C::new(0., native.wd) * rate_e;
        let scale = 1. / (std::f64::consts::TAU * 60e9).powi(2);
        global
            .rhs_from_sparse(&fe, &fh, &mut output, 3 << 20, ne)
            .unwrap();
        let mut rhs_error = 0f64;
        let mut rhs_norm = 0f64;
        for i in 0..ne {
            let want = expected_rhs[i as usize] * scale;
            rhs_error = rhs_error.hypot((output.get(i).unwrap() - want).norm());
            rhs_norm = rhs_norm.hypot(want.norm());
        }
        assert!(rhs_error / rhs_norm < 2e-12);
        let curl = native.ch.matvec_c(&fitted);
        let mut h_error = 0f64;
        let mut h_norm = 0f64;
        let mut wrongly_conjugated = 0f64;
        for i in 0..nh {
            let expected = (dense_h[i as usize] - curl[i as usize]) / C::new(0., native.wd);
            let measured_positive = operator_fit(expected).unwrap();
            let actual = global
                .magnetic_phasor(&input, i, dense_h[i as usize])
                .unwrap();
            h_error = h_error.hypot((actual - measured_positive).norm());
            h_norm = h_norm.hypot(expected.norm());
            wrongly_conjugated = wrongly_conjugated.hypot((actual - expected.conj()).norm());
        }
        assert!(h_error / h_norm < 2e-12);
        assert!(wrongly_conjugated / h_norm > 0.1);
        // Explicitly prove the originally proposed field conjugation is wrong.
        for (i, &v) in fitted.iter().enumerate() {
            input.set(i as u64, v.conj()).unwrap();
        }
        global
            .apply(&tiles, &input, &mut output, 3 << 20, ne)
            .unwrap();
        let mut wrong = 0f64;
        for i in 0..ne {
            wrong = wrong.hypot((output.get(i).unwrap() - expected[i as usize]).norm());
        }
        assert!(wrong / denominator > 0.1);
        println!(
            "synthetic operator phase: E={}, RHS={}, H={}, wrong-E={}, wrong-H={}; zero propagation",
            error / denominator,
            rhs_error / rhs_norm,
            h_error / h_norm,
            wrong / denominator,
            wrongly_conjugated / h_norm
        );
    }
    #[test]
    fn continuum_loss_and_three_adjacent_passes_keep_physical_limits() {
        let e = [C::new(2., 3.), C::new(-1., 0.5)];
        assert_eq!(continuum_loss_value(&[2., 4.], &e).unwrap(), 15.5);
        assert!(continuum_loss_value(&[-1.], &e).is_err());
        assert!(!resolved_power_signal(0., [0.; 2], 1e-12));
        assert!(!resolved_power_signal(1., [-1., 1.], 1e-12));
        assert!(!resolved_power_signal(1e-13, [-1e-13; 2], 1e-12));
        assert!(resolved_power_signal(1., [-1.; 2], 1e-12));
        let mut streak = 0;
        for (pass, want) in [
            (false, 0),
            (true, 1),
            (true, 2),
            (false, 0),
            (true, 1),
            (true, 2),
            (true, 3),
        ] {
            streak = next_streak(streak, pass);
            assert_eq!(streak, want);
        }
    }
    #[test]
    fn expired_raw_or_observer_never_publishes_new_passing_window() {
        // Manufactured passing records test transaction ordering only.
        let zero = ExperimentalEvaluation64 {
            raw_parts: [C::new(0., 0.); 2],
            incident_parts: [C::new(0., 0.); 2],
            direct_feed: C::new(0., 0.),
            enclosed: C::new(0., 0.),
            total: C::new(0., 0.),
            raw_outward_power_w: 0.,
            corrected_outward_power_w: 0.,
            quadrature_points: 600,
        };
        let record = |window| TemporalWindow64 {
            window,
            first_step: (window - 1) * WINDOW + 1,
            last_step: window * WINDOW,
            surfaces: [zero; 2],
            surface_e_h_drift: Some([[0.; 2]; 2]),
            target_drift: Some([0.; 2]),
            flux_drift: Some([0.; 2]),
            continuum_pla_loss_w: 0.,
            loss_drift: Some(0.),
            source_relative_residual: 0.,
            magnetic_mismatch: 0.,
            balance_error: [0.; 2],
            surface_target_difference: 0.,
            surface_power_difference: 0.,
            resolved_target: true,
            resolved_power: true,
            drift_pass: true,
            drift_consecutive_passes: 3,
            drift_settled: true,
            adjacent_pass: true,
            consecutive_passes: 3,
            all_gates_admitted: true,
        };
        let mut reports = [None; MAX_WINDOWS];
        let mut completed = 0;
        assert!(
            publish_report(
                &mut reports,
                &mut completed,
                record(1),
                true,
                Duration::ZERO
            )
            .is_err()
        );
        assert!(
            publish_report(
                &mut reports,
                &mut completed,
                record(1),
                false,
                Duration::from_secs(601)
            )
            .is_err()
        );
        assert_eq!(completed, 0);
        assert!(reports.iter().all(Option::is_none));
        publish_report(
            &mut reports,
            &mut completed,
            record(1),
            false,
            Duration::ZERO,
        )
        .unwrap();
        assert!(
            publish_report(
                &mut reports,
                &mut completed,
                record(2),
                true,
                Duration::from_secs(1)
            )
            .is_err()
        );
        assert!(
            publish_report(
                &mut reports,
                &mut completed,
                record(2),
                false,
                Duration::from_secs(601)
            )
            .is_err()
        );
        assert_eq!(completed, 1);
        assert_eq!(reports[0].unwrap().window, 1);
        assert!(reports[0].unwrap().all_gates_admitted);
        assert!(reports[1..].iter().all(Option::is_none));
        // This same fence protects the final ready-return of prepare().
        assert!(publication_fence(true, Duration::ZERO).is_err());
        assert!(publication_fence(false, Duration::from_secs(601)).is_err());
    }
}
