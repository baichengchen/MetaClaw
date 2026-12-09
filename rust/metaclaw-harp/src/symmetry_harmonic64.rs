//! Bounded experimental two-window harmonic observer for the raw quotient.
//! Owns advance authority, not production run/source/observer certificates.
//! Persistence is unauthenticated experimental evidence, never qualification.
use crate::{
    Error,
    copper_edit::C64 as C,
    incident_field::{
        Dipole, Fields, ReciprocalElectricTarget, scattered_interference_power_sample,
    },
    physical::sampler64::PhysicalSampler64,
    surface_capture64::SurfaceCapturePlan64,
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_surface64::ExperimentalSurfaceView64,
    tiled_grid::Field,
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct ExperimentalCaptureBudget64 {
    pub samples_per_window: usize,
    pub max_traces: u64,
    pub max_quadrature: u64,
    pub max_bytes: u64,
    /// Cooperative check before and after each bounded step; external watchdog
    /// is still required to bound a stalled native operation.
    pub max_wall_time: Duration,
}
#[derive(Clone, Copy, Debug)]
pub struct ExperimentalEvaluation64 {
    pub raw_parts: [C; 2],
    pub incident_parts: [C; 2],
    pub direct_feed: C,
    pub enclosed: C,
    pub total: C,
    pub raw_outward_power_w: f64,
    pub corrected_outward_power_w: f64,
    pub quadrature_points: u64,
}
pub struct ExperimentalSymmetryCapture64<'p, 'a> {
    run: RawSampledSymmetryRun<'p, 'a>,
    plan: SurfaceCapturePlan64,
    limits: [[u64; 2]; 3],
    budget: ExperimentalCaptureBudget64,
    rhs: Vec<[f64; 3]>,
    windows: [Vec<C>; 2],
    gram: [[[f64; 3]; 3]; 2],
    completed_windows: usize,
    samples: usize,
    poisoned: bool,
    dipole: Dipole,
    kernel: ReciprocalElectricTarget,
    direct: C,
    started: Instant,
    charged_bytes: u64,
    quadrature: u64,
}
fn checked_add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn inverse(mut a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Error> {
    let scale = a.iter().flatten().fold(0f64, |x, &y| x.max(y.abs()));
    if !scale.is_finite() || scale == 0. {
        return Err(Error::InvalidClock);
    }
    let mut b = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for k in 0..3 {
        let p = (k..3)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        if a[p][k].abs() < 1e-12 * scale {
            return Err(Error::DecompositionDidNotConverge);
        }
        a.swap(k, p);
        b.swap(k, p);
        let pivot = a[k][k];
        for j in 0..3 {
            a[k][j] /= pivot;
            b[k][j] /= pivot;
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
    if b.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(b)
}
impl<'p, 'a> ExperimentalSymmetryCapture64<'p, 'a> {
    pub fn new(
        run: RawSampledSymmetryRun<'p, 'a>,
        limits: [[u64; 2]; 3],
        target: [f64; 3],
        component: usize,
        budget: ExperimentalCaptureBudget64,
    ) -> Result<Self, Error> {
        if run.failed()
            || run.completed_steps() != 0
            || !(6..=60).contains(&budget.samples_per_window)
            || budget.max_bytes > 256 << 20
            || budget.max_wall_time.is_zero()
            || budget.max_wall_time > Duration::from_secs(300)
        {
            return Err(Error::InvalidClock);
        }
        let plan = SurfaceCapturePlan64::new(run.plan().grid(), limits)?;
        if plan.traces() > budget.max_traces {
            return Err(Error::Shape);
        }
        let input = run.plan().input();
        let sampler = PhysicalSampler64::new(
            input.axes,
            std::slice::from_ref(input.material),
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        let bounds: [[f64; 2]; 3] = core::array::from_fn(|a| {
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
            || (0..2).any(|a| bounds[a][0] >= 0. || bounds[a][1] <= 0.)
            || target.iter().any(|x| !x.is_finite())
            || (0..3).all(|a| target[a] >= bounds[a][0] && target[a] <= bounds[a][1])
        {
            return Err(Error::InvalidGrid);
        }
        let mut quadrature = 0u64;
        for axis in 0..3 {
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            quadrature = checked_add(
                quadrature,
                (limits[a][1] - limits[a][0])
                    .checked_mul(limits[b][1] - limits[b][0])
                    .and_then(|n| n.checked_mul(2))
                    .ok_or(Error::Overflow)?,
            )?;
        }
        if quadrature > budget.max_quadrature {
            return Err(Error::Shape);
        }
        // Budget run owned+borrowed storage, this wrapper's complete inline size,
        // RHS, both retained windows, source/kernel heap capacities, and snapshot
        // inline working storage. No collocation arrays, serialized output, or
        // caller-owned copies are allocated by this API. Allocator/RSS not claimed.
        let base = run
            .memory()
            .accounted_live_bytes
            .checked_sub(core::mem::size_of::<RawSampledSymmetryRun<'_, '_>>() as u64)
            .ok_or(Error::Overflow)?;
        let mut charged = checked_add(base, core::mem::size_of::<Self>() as u64)?;
        charged = checked_add(
            charged,
            core::mem::size_of::<ExperimentalSurfaceView64<'_, '_, '_>>() as u64,
        )?;
        let trace_bytes = plan
            .traces()
            .checked_mul(24 + 2 * 16)
            .ok_or(Error::Overflow)?;
        if checked_add(checked_add(charged, trace_bytes)?, 1024)? > budget.max_bytes {
            return Err(Error::Shape);
        }
        let dipole = Dipole::new(
            input.source_position_m,
            input.frequency_hz,
            [
                C::new(input.moment_x_re_im[0], input.moment_x_re_im[1]),
                C::new(0., 0.),
                C::new(0., 0.),
            ],
            "experimental symmetry harmonic source",
        )
        .map_err(|_| Error::InvalidCoefficient)?;
        let kernel = ReciprocalElectricTarget::new(input.frequency_hz, target, component)
            .map_err(|_| Error::InvalidCoefficient)?;
        let source_heap = (dipole.heap_bytes() + kernel.heap_bytes()) as u64;
        if source_heap > 1024 {
            return Err(Error::Shape);
        }
        charged = checked_add(charged, source_heap)?;
        if checked_add(charged, trace_bytes)? > budget.max_bytes {
            return Err(Error::Shape);
        }
        let direct = dipole.field(target).map_err(|_| Error::NonFinite)?.e[component].conj();
        let count = usize::try_from(plan.traces()).map_err(|_| Error::Overflow)?;
        let mut rhs = Vec::new();
        rhs.try_reserve_exact(count).map_err(|_| Error::Shape)?;
        rhs.resize(count, [0.; 3]);
        let mut windows: [Vec<C>; 2] = [Vec::new(), Vec::new()];
        for w in &mut windows {
            w.try_reserve_exact(count).map_err(|_| Error::Shape)?;
            w.resize(count, C::new(0., 0.));
        }
        charged = checked_add(
            charged,
            (rhs.capacity() as u64)
                .checked_mul(24)
                .ok_or(Error::Overflow)?,
        )?;
        for w in &windows {
            charged = checked_add(
                charged,
                (w.capacity() as u64)
                    .checked_mul(16)
                    .ok_or(Error::Overflow)?,
            )?;
        }
        if charged > budget.max_bytes {
            return Err(Error::Shape);
        }
        Ok(Self {
            run,
            plan,
            limits,
            budget,
            rhs,
            windows,
            gram: [[[0.; 3]; 3]; 2],
            completed_windows: 0,
            samples: 0,
            poisoned: false,
            dipole,
            kernel,
            direct,
            started: Instant::now(),
            charged_bytes: charged,
            quadrature,
        })
    }
    pub fn charged_bytes(&self) -> u64 {
        self.charged_bytes
    }
    pub fn completed_windows(&self) -> usize {
        self.completed_windows
    }
    pub fn poisoned(&self) -> bool {
        self.poisoned || self.run.failed()
    }
    pub fn completed_steps(&self) -> usize {
        self.run.completed_steps()
    }
    /// Read-only access cannot bypass the exclusively owned advance path.
    pub fn run(&self) -> &RawSampledSymmetryRun<'p, 'a> {
        &self.run
    }
    pub fn plan(&self) -> &SurfaceCapturePlan64 {
        &self.plan
    }
    /// Exactly one step, sampled once; there is no push, external identity, skip,
    /// replay, mutable run accessor, or production certificate constructor.
    pub fn advance_capture(&mut self) -> Result<(), Error> {
        if self.poisoned() || self.completed_windows == 2 {
            self.poisoned = true;
            return Err(Error::InvalidClock);
        }
        self.poisoned = true;
        if self.started.elapsed() > self.budget.max_wall_time {
            return Err(Error::InvalidClock);
        }
        let expected = self.completed_windows * self.budget.samples_per_window + self.samples;
        if self.run.completed_steps() != expected {
            return Err(Error::InvalidClock);
        }
        self.run.advance(1)?;
        if self.run.failed() || self.run.completed_steps() != expected + 1 {
            return Err(Error::InvalidClock);
        }
        let omega = std::f64::consts::TAU * self.run.plan().input().frequency_hz;
        let phase = [
            omega * (expected + 1) as f64 * self.run.dt(),
            omega * (expected as f64 + 0.5) * self.run.dt(),
        ];
        let x = phase.map(|p| [1., p.cos(), p.sin()]);
        let view = ExperimentalSurfaceView64::new(&self.run, self.limits, self.budget.max_traces)?;
        view.visit(|s| {
            let f = usize::from(s.field == Field::Magnetic);
            let rhs = &mut self.rhs[s.trace_index as usize];
            for j in 0..3 {
                rhs[j] += s.value_si * x[f][j];
            }
            if rhs.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            Ok(())
        })?;
        for (f, row) in x.iter().enumerate() {
            for i in 0..3 {
                for j in 0..3 {
                    self.gram[f][i][j] += row[i] * row[j];
                }
            }
        }
        self.samples += 1;
        if self.samples == self.budget.samples_per_window {
            let inv = [inverse(self.gram[0])?, inverse(self.gram[1])?];
            for b in self.plan.blocks() {
                let f = usize::from(b.field == Field::Magnetic);
                for j in 0..b.bounds.count()? {
                    let i = (b.offset + j) as usize;
                    let coefficients: [f64; 3] = core::array::from_fn(|k| {
                        (0..3).map(|q| inv[f][k][q] * self.rhs[i][q]).sum()
                    });
                    let z = C::new(coefficients[1], -coefficients[2]);
                    if !z.re.is_finite() || !z.im.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    self.windows[self.completed_windows][i] = z;
                }
            }
            self.completed_windows += 1;
            self.samples = 0;
            self.rhs.fill([0.; 3]);
            self.gram = [[[0.; 3]; 3]; 2];
        }
        if self.started.elapsed() > self.budget.max_wall_time {
            return Err(Error::InvalidClock);
        }
        self.poisoned = false;
        Ok(())
    }
    pub fn phasor(&self, window: usize, trace: u64) -> Result<C, Error> {
        if self.poisoned() || window >= self.completed_windows {
            return Err(Error::InvalidClock);
        }
        self.windows[window]
            .get(usize::try_from(trace).map_err(|_| Error::Overflow)?)
            .copied()
            .ok_or(Error::InvalidIndex)
    }
    fn native_position(&self, f: Field, c: usize, q: [u64; 3]) -> [f64; 3] {
        core::array::from_fn(|a| {
            let v = &self.run.plan().input().axes[a];
            let i = q[a] as usize;
            if (f == Field::Electric) == (a == c) {
                (v[i] + v[i + 1]) / 2.
            } else {
                v[i]
            }
        })
    }
    fn interpolate(
        &self,
        face: usize,
        f: Field,
        c: usize,
        cell: [u64; 3],
        mut read: impl FnMut(u64, [u64; 3]) -> Result<C, Error>,
    ) -> Result<C, Error> {
        let normal = face / 2;
        if c == normal {
            return Ok(C::new(0., 0.));
        }
        let rank = (0..c).filter(|&a| a != normal).count();
        let block = &self.plan.blocks()[face * 4 + usize::from(f == Field::Magnetic) * 2 + rank];
        let face_node = self.limits[normal][face % 2];
        let mut lower = cell;
        lower[normal] = face_node;
        let mut weights = [0.; 3];
        if f == Field::Electric {
            weights[3 - normal - c] = 0.5;
        } else {
            lower[normal] = face_node - 1;
            weights[c] = 0.5;
            let axis = &self.run.plan().input().axes[normal];
            let k = face_node as usize;
            weights[normal] = (axis[k] - axis[k - 1]) / (axis[k + 1] - axis[k - 1]);
        }
        let dims = core::array::from_fn::<_, 3, _>(|a| block.bounds.end[a] - block.bounds.start[a]);
        let mut total = C::new(0., 0.);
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
            let q = core::array::from_fn(|a| lower[a] + ((bits >> a) & 1) as u64);
            if !block.bounds.contains(q) {
                return Err(Error::InvalidIndex);
            }
            let local = ((q[0] - block.bounds.start[0]) * dims[1] + q[1] - block.bounds.start[1])
                * dims[2]
                + q[2]
                - block.bounds.start[2];
            total += read(block.offset + local, q)? * w;
        }
        Ok(total)
    }
    /// Native positive-time output. Conjugation below converts the existing
    /// negative-time analytic source/kernel convention, NEVER mirror symmetry.
    pub fn evaluate(&mut self, window: usize) -> Result<ExperimentalEvaluation64, Error> {
        let result = if self.started.elapsed() > self.budget.max_wall_time {
            Err(Error::InvalidClock)
        } else {
            self.evaluate_inner(window)
        };
        if self.started.elapsed() > self.budget.max_wall_time {
            self.poisoned = true;
            return Err(Error::InvalidClock);
        }
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    fn evaluate_inner(&self, window: usize) -> Result<ExperimentalEvaluation64, Error> {
        if self.poisoned() || window >= self.completed_windows {
            return Err(Error::InvalidClock);
        }
        let mut raw = [C::new(0., 0.); 2];
        let mut incident = raw;
        let mut power = [0.; 2];
        let zero = Fields {
            e: [C::new(0., 0.); 3],
            h: [C::new(0., 0.); 3],
        };
        let axes = self.run.plan().input().axes;
        for face in 0..6 {
            let normal = face / 2;
            let a = (normal + 1) % 3;
            let b = (normal + 2) % 3;
            for i in self.limits[a][0]..self.limits[a][1] {
                for j in self.limits[b][0]..self.limits[b][1] {
                    let mut cell = [0; 3];
                    cell[normal] = self.limits[normal][face % 2];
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
                    let weights = self
                        .kernel
                        .weights(p, n, area)
                        .map_err(|_| Error::InvalidCoefficient)?;
                    let mut sampled = zero;
                    let mut inc = zero;
                    for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
                        for c in 0..3 {
                            let v =
                                self.interpolate(face, f, c, cell, |t, _| self.phasor(window, t))?;
                            let vi = self.interpolate(face, f, c, cell, |_, q| {
                                let v = self
                                    .dipole
                                    .field(self.native_position(f, c, q))
                                    .map_err(|_| Error::NonFinite)?;
                                Ok(if f == Field::Electric {
                                    v.e[c].conj()
                                } else {
                                    v.h[c].conj()
                                })
                            })?;
                            if slot == 0 {
                                sampled.e[c] = v;
                                inc.e[c] = vi;
                            } else {
                                sampled.h[c] = v;
                                inc.h[c] = vi;
                            }
                            raw[slot] += weights[3 * slot + c].conj() * v;
                            incident[slot] += weights[3 * slot + c].conj() * vi;
                        }
                    }
                    let exact = self.dipole.field(p).map_err(|_| Error::NonFinite)?;
                    let exact = Fields {
                        e: exact.e.map(|z| z.conj()),
                        h: exact.h.map(|z| z.conj()),
                    };
                    power[0] += scattered_interference_power_sample(sampled, zero, zero, n, area)
                        .map_err(|_| Error::NonFinite)?;
                    power[1] += scattered_interference_power_sample(sampled, inc, exact, n, area)
                        .map_err(|_| Error::NonFinite)?;
                }
            }
        }
        let enclosed = raw[0] + raw[1] - incident[0] - incident[1];
        let total = enclosed + self.direct;
        if raw
            .iter()
            .chain(&incident)
            .chain([&total, &enclosed, &self.direct])
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
            || power.iter().any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(ExperimentalEvaluation64 {
            raw_parts: raw,
            incident_parts: incident,
            direct_feed: self.direct,
            enclosed,
            total,
            raw_outward_power_w: power[0],
            corrected_outward_power_w: power[1],
            quadrature_points: self.quadrature,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fit_refuses_singular_and_preserves_complex_phase() {
        assert!(inverse([[1.; 3]; 3]).is_err());
        let z = C::new(2., -3.);
        let mut gram = [[0.; 3]; 3];
        let mut rhs = [0.; 3];
        for n in 0..40 {
            let p = 0.37 * (n as f64 - 0.5);
            let x = [1., p.cos(), p.sin()];
            let v = 0.7 + (z * C::from_polar(1., p)).re;
            for i in 0..3 {
                rhs[i] += v * x[i];
                for j in 0..3 {
                    gram[i][j] += x[i] * x[j];
                }
            }
        }
        let inv = inverse(gram).unwrap();
        let fit: [f64; 3] = core::array::from_fn(|i| (0..3).map(|j| inv[i][j] * rhs[j]).sum());
        assert!((C::new(fit[1], -fit[2]) - z).norm() < 1e-13);
    }
}
