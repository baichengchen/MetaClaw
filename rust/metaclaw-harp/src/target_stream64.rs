//! Constant-storage, on-the-fly closed-surface target projection.
//! Reference execution: recomputes Green weights/interpolation each sample.
//! Physical surface, spatial quadrature and temporal settling convergence remain
//! mandatory. No full-volume/surface DFT array, ROM, or far-zone approximation.
use crate::{
    Error,
    incident_field::ReciprocalElectricTarget,
    physical::{MU0, sampler64::PhysicalSampler64},
    source_transport64::DipoleTfsf64,
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
use rustfft::num_complex::Complex64 as C;
#[derive(Clone, Default)]
struct Fit {
    gram: [[f64; 3]; 3],
    rhs: [C; 3],
    samples: u64,
}
impl Fit {
    fn push(&mut self, value: C, phase: f64) {
        let x = [1., phase.cos(), phase.sin()];
        for i in 0..3 {
            for j in 0..3 {
                self.gram[i][j] += x[i] * x[j];
            }
            self.rhs[i] += value * x[i];
        }
        self.samples += 1;
    }
    fn phasor(&self) -> Result<C, Error> {
        if self.samples < 6 {
            return Err(Error::InvalidClock);
        }
        let mut a = self.gram;
        let mut b = self.rhs;
        let scale = a.iter().flatten().fold(0f64, |n, &x| n.max(x.abs()));
        for k in 0..3 {
            let p = (k..3)
                .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
                .unwrap();
            if a[p][k].abs() < 1e-12 * scale {
                return Err(Error::DecompositionDidNotConverge);
            }
            a.swap(p, k);
            b.swap(p, k);
            let pivot = a[k][k];
            for v in &mut a[k][k..] {
                *v /= pivot;
            }
            b[k] /= pivot;
            for i in 0..3 {
                if i == k {
                    continue;
                }
                let m = a[i][k];
                let pivot_row = a[k];
                for (v, &coefficient) in a[i][k..].iter_mut().zip(&pivot_row[k..]) {
                    *v -= m * coefficient;
                }
                let bk = b[k];
                b[i] -= m * bk;
            }
        }
        Ok(b[1] - C::new(0., 1.) * b[2])
    }
}
/// Peak-SI native exp(+i omega t) target phasors. These are raw measurements,
/// not an accepted converged result or gain/focusing-efficiency normalization.
pub struct TargetReading64 {
    pub enclosed_e: C,
    pub raw_enclosed_e: C,
    pub incident_surface_leakage_e: C,
    pub direct_feed_e: C,
    pub total_e: C,
    pub samples: u64,
}
pub struct TargetStream64<'a> {
    run_identity: u64,
    source_identity: u64,
    dt: f64,
    axes: &'a [Vec<f64>; 3],
    limits: [[usize; 2]; 3],
    kernel: ReciprocalElectricTarget,
    frequency: f64,
    direct: C,
    incident_surface: [C; 2],
    fit_e: Fit,
    fit_h: Fit,
    last_step: Option<u64>,
    max_samples: u64,
    quadrature: u64,
}
impl<'a> TargetStream64<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        axes: &'a [Vec<f64>; 3],
        run: &DielectricYee64<'_>,
        source: &DipoleTfsf64<'_>,
        bounds: [[f64; 2]; 3],
        target: [f64; 3],
        component: usize,
        max_quadrature: u64,
        max_samples: u64,
    ) -> Result<Self, Error> {
        let sampler = run.sampler();
        if !source.matches_run(run)
            || sampler.axes() != axes
            || component >= 3
            || !(6..=1_000_000).contains(&max_samples)
            || target.iter().any(|x| !x.is_finite())
        {
            return Err(Error::InvalidCoefficient);
        }
        let dx = axes[0][1] - axes[0][0];
        if !sampler.supports_inside(bounds, 2. * dx)
            || (0..3).all(|a| target[a] >= bounds[a][0] && target[a] <= bounds[a][1])
        {
            return Err(Error::InvalidCoefficient);
        }
        let sb = source.bounds();
        if (0..3).any(|a| bounds[a][0] < sb[a][0] + 2. * dx || bounds[a][1] > sb[a][1] - 2. * dx) {
            return Err(Error::InvalidGrid);
        }
        let mut limits = [[0; 2]; 3];
        for a in 0..3 {
            for side in 0..2 {
                let mut it = axes[a]
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| (**x - bounds[a][side]).abs() < 1e-14);
                limits[a][side] = it.next().ok_or(Error::InvalidGrid)?.0;
                if it.next().is_some() {
                    return Err(Error::InvalidGrid);
                }
            }
            if limits[a][0] >= limits[a][1] {
                return Err(Error::InvalidGrid);
            }
        }
        let mut quadrature = 0u64;
        for a in 0..3 {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            quadrature = quadrature
                .checked_add(
                    2 * ((limits[b][1] - limits[b][0]) as u64)
                        * ((limits[c][1] - limits[c][0]) as u64),
                )
                .ok_or(Error::Overflow)?;
        }
        if quadrature > max_quadrature {
            return Err(Error::Shape);
        }
        let direct = source
            .dipole()
            .field(target)
            .map_err(|_| Error::NonFinite)?
            .e[component]
            .conj();
        let mut out = Self {
            run_identity: run.identity(),
            source_identity: source.identity(),
            dt: run.dt_s(),
            axes,
            limits,
            kernel: ReciprocalElectricTarget::new(
                source.dipole().frequency_hz(),
                target,
                component,
            )
            .map_err(|_| Error::InvalidCoefficient)?,
            frequency: source.dipole().frequency_hz(),
            direct,
            incident_surface: [C::new(0., 0.); 2],
            fit_e: Fit::default(),
            fit_h: Fit::default(),
            last_step: None,
            max_samples,
            quadrature,
        };
        // Known incident phasor passes through exactly the same staggered SI
        // interpolation and surface quadrature. No fitted vacuum-run subtraction.
        out.incident_surface = out.project_with(|field, c, p| {
            out.sample_with(sampler, field, c, p, |_, q, mass| {
                let position = core::array::from_fn(|a| out.coordinate(field, c, a, q[a] as usize));
                let sample = source
                    .dipole()
                    .field(position)
                    .map_err(|_| Error::NonFinite)?;
                Ok((if field == Field::Electric {
                    sample.e[c]
                } else {
                    sample.h[c]
                })
                .conj()
                    * mass)
            })
        })?;
        Ok(out)
    }
    pub fn storage_bytes() -> usize {
        core::mem::size_of::<Self>()
    }
    pub fn allocated_bytes(&self) -> usize {
        Self::storage_bytes() + self.kernel.heap_bytes()
    }
    pub fn quadrature_points(&self) -> u64 {
        self.quadrature
    }
    fn coordinate(&self, field: Field, c: usize, a: usize, q: usize) -> f64 {
        if (field == Field::Electric) == (a == c) {
            (self.axes[a][q] + self.axes[a][q + 1]) / 2.
        } else {
            self.axes[a][q]
        }
    }
    fn sample_with(
        &self,
        sampler: &PhysicalSampler64<'_>,
        field: Field,
        c: usize,
        p: [f64; 3],
        mut read: impl FnMut(u64, [u64; 3], f64) -> Result<C, Error>,
    ) -> Result<C, Error> {
        let mut total = C::new(0., 0.);
        self.visit_corners(sampler, field, c, p, |i, q, w, mass| {
            total += w * read(i, q, mass)? / mass;
            Ok(())
        })?;
        Ok(total)
    }
    fn visit_corners(
        &self,
        sampler: &PhysicalSampler64<'_>,
        field: Field,
        c: usize,
        p: [f64; 3],
        mut visit: impl FnMut(u64, [u64; 3], f64, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let grid = sampler.layout();
        let bounds = grid.bounds(field, c).ok_or(Error::InvalidIndex)?;
        let mut lower = [0usize; 3];
        let mut weight = [0.; 3];
        for a in 0..3 {
            let begin = bounds.start[a] as usize;
            let end = bounds.end[a] as usize;
            if p[a] < self.coordinate(field, c, a, begin)
                || p[a] > self.coordinate(field, c, a, end - 1)
            {
                return Err(Error::InvalidIndex);
            }
            let mut lo = begin;
            let mut hi = end - 1;
            while hi - lo > 1 {
                let m = (lo + hi) / 2;
                if self.coordinate(field, c, a, m) <= p[a] {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            lower[a] = lo;
            let x = self.coordinate(field, c, a, lo);
            weight[a] = (p[a] - x) / (self.coordinate(field, c, a, hi) - x);
        }

        for bits in 0..8 {
            let q = core::array::from_fn(|a| (lower[a] + ((bits >> a) & 1)) as u64);
            let w = (0..3)
                .map(|a| {
                    if ((bits >> a) & 1) == 0 {
                        1. - weight[a]
                    } else {
                        weight[a]
                    }
                })
                .product::<f64>();
            if w == 0. {
                continue;
            }
            let i = grid.index(field, c, q).ok_or(Error::InvalidIndex)?;
            let mass = if field == Field::Electric {
                sampler.electric(c, q)?.mass.sqrt()
            } else {
                MU0 * sampler.magnetic(c, q)?
            };
            visit(i, q, w, mass)?;
        }
        Ok(())
    }
    pub fn push(&mut self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        let step = run.transport.completed_steps();
        if run.identity() != self.run_identity
            || run.dt_s() != self.dt
            || !run.source_is_current(self.source_identity)
            || run.source_completion_span() != Some(1)
            || run.sampler().axes() != self.axes
            || !run.transport.at_full_step()
            || step == 0
            || self.fit_e.samples >= self.max_samples
            || self.last_step.is_some_and(|last| last + 1 != step)
        {
            return Err(Error::InvalidClock);
        }
        let sums = self.project_with(|field, c, p| {
            self.sample_with(run.sampler(), field, c, p, |i, _, _| {
                Ok(C::new(run.transport.field(field).get(i)?, 0.))
            })
        })?;
        let omega = 2. * core::f64::consts::PI * self.frequency;
        self.fit_e.push(sums[0], omega * (step as f64) * run.dt_s());
        self.fit_h
            .push(sums[1], omega * (step as f64 - 0.5) * run.dt_s());
        self.last_step = Some(step);
        Ok(())
    }
    fn project_with(
        &self,
        mut sample: impl FnMut(Field, usize, [f64; 3]) -> Result<C, Error>,
    ) -> Result<[C; 2], Error> {
        let mut sums = [C::new(0., 0.); 2];
        self.visit_panels(|p, weights| {
            for (slot, field) in [Field::Electric, Field::Magnetic].iter().enumerate() {
                for c in 0..3 {
                    sums[slot] += weights[3 * slot + c].conj() * sample(*field, c, p)?;
                }
            }
            Ok(())
        })?;
        if sums.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(sums)
    }
    fn visit_panels(
        &self,
        mut visit: impl FnMut([f64; 3], [C; 6]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for axis in 0..3 {
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            for side in 0..2 {
                for i in self.limits[a][0]..self.limits[a][1] {
                    for j in self.limits[b][0]..self.limits[b][1] {
                        let mut p = [0.; 3];
                        p[axis] = self.axes[axis][self.limits[axis][side]];
                        p[a] = (self.axes[a][i] + self.axes[a][i + 1]) / 2.;
                        p[b] = (self.axes[b][j] + self.axes[b][j + 1]) / 2.;
                        let mut normal = [0.; 3];
                        normal[axis] = if side == 0 { -1. } else { 1. };
                        let area = (self.axes[a][i + 1] - self.axes[a][i])
                            * (self.axes[b][j + 1] - self.axes[b][j]);
                        let weights = self
                            .kernel
                            .weights(p, normal, area)
                            .map_err(|_| Error::InvalidCoefficient)?;
                        visit(p, weights)?;
                    }
                }
            }
        }
        Ok(())
    }
    pub fn reading(&self) -> Result<TargetReading64, Error> {
        let raw_enclosed_e = self.fit_e.phasor()? + self.fit_h.phasor()?;
        let incident_surface_leakage_e = self.incident_surface[0] + self.incident_surface[1];
        let enclosed_e = raw_enclosed_e - incident_surface_leakage_e;
        Ok(TargetReading64 {
            enclosed_e,
            raw_enclosed_e,
            incident_surface_leakage_e,
            direct_feed_e: self.direct,
            total_e: enclosed_e + self.direct,
            samples: self.fit_e.samples,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn harmonic_fit_keeps_native_phase_with_complex_weights_and_dc() {
        let z = C::new(2., -3.);
        let w = C::new(-0.3, 0.7);
        let mut f = Fit::default();
        for n in 0..29 {
            let p = 0.7 * n as f64;
            f.push(w * ((z * C::from_polar(1., p)).re) + C::new(0.1, 0.2), p);
        }
        assert!((f.phasor().unwrap() - w * z).norm() < 1e-13);
    }
    #[test]
    fn harmonic_fit_rejects_rank_deficient_clock() {
        let mut f = Fit::default();
        for _ in 0..10 {
            f.push(C::new(1., 0.), 0.);
        }
        assert!(f.phasor().is_err());
    }
}

#[cfg(test)]
#[path = "target_functional64.rs"]
mod functional;
