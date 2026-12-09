//! Raw host-only finite-window observation and its real-inner-product transpose.
//! No run/source certificate, device execution, reverse Yee/CPML or steady-state adjoint.
//! Byte admission covers owned map/two-window sums and inline clock/fit metadata.
//! Borrowed input/gradient/output buffers require separate caller admission.
use crate::{Error, surface_capture_exec64::inverse, tiled_grid::Field};
const CAP: usize = 16 * 1024 * 1024;
const MAX_DOF: usize = 3 * 25 * 25 * 25;
#[derive(Clone, Copy, Debug)]
pub struct Trace {
    pub field: Field,
    pub index: usize,
    /// Exact native energy-to-SI divisor. Applied before each accumulation.
    pub divisor: f64,
}
/// Two fixed, consecutive windows. All output triples are [DC, Re, Im],
/// with exp(+i omega t), i.e. fitted a*cos+b*sin becomes a-i*b.
pub struct RawWindowFit {
    traces: Vec<Trace>,
    sums: Vec<[f64; 3]>,
    basis: [[[[f64; 3]; 2]; 32]; 2],
    inv: [[[[f64; 3]; 3]; 2]; 2],
    counts: [usize; 2],
    first: u64,
    samples: usize,
    dofs: [usize; 2],
    finished: [bool; 2],
    poisoned: bool,
    allocated: usize,
}
impl RawWindowFit {
    pub fn new(
        traces: &[Trace],
        dofs: [usize; 2],
        first: u64,
        samples: usize,
        frequency: f64,
        dt: f64,
        max_bytes: usize,
    ) -> Result<Self, Error> {
        if traces.is_empty()
            || traces.len() > 2 * MAX_DOF
            || !(6..=32).contains(&samples)
            || dofs.iter().any(|&n| n == 0 || n > MAX_DOF)
            || !frequency.is_finite()
            || frequency <= 0.
            || !dt.is_finite()
            || dt <= 0.
            || max_bytes > CAP
        {
            return Err(Error::Shape);
        }
        let last = first
            .checked_add((2 * samples - 1) as u64)
            .ok_or(Error::Overflow)?;
        // Beyond this range integer step-to-f64 conversion is not exact.
        if last > (1u64 << 52) {
            return Err(Error::InvalidClock);
        }
        for t in traces {
            if t.index >= dofs[usize::from(t.field == Field::Magnetic)]
                || !t.divisor.is_finite()
                || t.divisor <= 0.
            {
                return Err(Error::InvalidIndex);
            }
        }
        let required = traces
            .len()
            .checked_mul(core::mem::size_of::<Trace>() + 48)
            .and_then(|n| n.checked_add(core::mem::size_of::<Self>()))
            .ok_or(Error::Overflow)?;
        if required > max_bytes {
            return Err(Error::Shape);
        }
        let mut basis = [[[[0.; 3]; 2]; 32]; 2];
        let mut inv = [[[[0.; 3]; 3]; 2]; 2];
        for w in 0..2 {
            let mut gram = [[[0.; 3]; 3]; 2];
            for (k, stored_basis) in basis[w].iter_mut().enumerate().take(samples) {
                let step = first + (w * samples + k) as u64;
                let omega = 2. * core::f64::consts::PI * frequency;
                let phase = [omega * step as f64 * dt, omega * (step as f64 - 0.5) * dt];
                let x = phase.map(|p| [1., p.cos(), p.sin()]);
                if x.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                *stored_basis = x;
                for slot in 0..2 {
                    for i in 0..3 {
                        for j in 0..3 {
                            gram[slot][i][j] += x[slot][i] * x[slot][j];
                        }
                    }
                }
            }
            inv[w] = [inverse(gram[0])?, inverse(gram[1])?];
        }
        let mut map = Vec::new();
        map.try_reserve_exact(traces.len())
            .map_err(|_| Error::Shape)?;
        map.extend_from_slice(traces);
        let mut sums = Vec::new();
        sums.try_reserve_exact(2 * traces.len())
            .map_err(|_| Error::Shape)?;
        sums.resize(2 * traces.len(), [0.; 3]);
        let allocated = core::mem::size_of::<Self>()
            + map.capacity() * core::mem::size_of::<Trace>()
            + sums.capacity() * core::mem::size_of::<[f64; 3]>();
        if allocated > max_bytes {
            return Err(Error::Shape);
        }
        Ok(Self {
            traces: map,
            sums,
            basis,
            inv,
            counts: [0; 2],
            first,
            samples,
            dofs,
            finished: [false; 2],
            poisoned: false,
            allocated,
        })
    }
    pub fn allocated_bytes(&self) -> usize {
        self.allocated
    }
    pub fn push(&mut self, step: u64, e: &[f64], h: &[f64]) -> Result<(), Error> {
        if self.poisoned {
            return Err(Error::InvalidClock);
        }
        let w = usize::from(self.finished[0]);
        if self.finished[w]
            || step != self.first + (w * self.samples + self.counts[w]) as u64
            || self.counts[w] >= self.samples
        {
            return Err(Error::InvalidClock);
        }
        if [e.len(), h.len()] != self.dofs {
            return Err(Error::Shape);
        }
        // Validate every used value before touching any accumulator.
        for t in &self.traces {
            let v = if t.field == Field::Electric {
                e[t.index]
            } else {
                h[t.index]
            } / t.divisor;
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        self.poisoned = true;
        for (i, t) in self.traces.iter().enumerate() {
            let slot = usize::from(t.field == Field::Magnetic);
            let value = if slot == 0 { e[t.index] } else { h[t.index] } / t.divisor;
            for j in 0..3 {
                self.sums[w * self.traces.len() + i][j] +=
                    value * self.basis[w][self.counts[w]][slot][j];
                if !self.sums[w * self.traces.len() + i][j].is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        self.counts[w] += 1;
        self.poisoned = false;
        Ok(())
    }
    pub fn finish(&mut self) -> Result<(), Error> {
        let w = usize::from(self.finished[0]);
        if self.poisoned || self.finished[w] || self.counts[w] != self.samples {
            return Err(Error::InvalidClock);
        }
        self.poisoned = true;
        for (i, t) in self.traces.iter().enumerate() {
            let rhs = self.sums[w * self.traces.len() + i];
            let inv = self.inv[w][usize::from(t.field == Field::Magnetic)];
            let c: [f64; 3] = core::array::from_fn(|j| (0..3).map(|k| inv[j][k] * rhs[k]).sum());
            if c.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            self.sums[w * self.traces.len() + i] = [c[0], c[1], -c[2]];
        }
        self.finished[w] = true;
        self.poisoned = false;
        Ok(())
    }
    pub fn values(&self, window: usize) -> Result<&[[f64; 3]], Error> {
        if window >= 2 || self.poisoned || !self.finished[window] {
            return Err(Error::InvalidClock);
        }
        Ok(&self.sums[window * self.traces.len()..(window + 1) * self.traces.len()])
    }
    /// For L=sum(g_dc*dc+g_re*Re+g_im*Im), ADD dL/d(native energy sample)
    /// into caller buffers. Duplicate traces add, rather than overwrite.
    /// On arithmetic overflow the caller must discard both output buffers.
    pub fn transpose_sample(
        &self,
        window: usize,
        sample: usize,
        gradient: &[[f64; 3]],
        e: &mut [f64],
        h: &mut [f64],
    ) -> Result<(), Error> {
        self.values(window)?;
        if sample >= self.samples
            || gradient.len() != self.traces.len()
            || [e.len(), h.len()] != self.dofs
        {
            return Err(Error::Shape);
        }
        if gradient
            .iter()
            .flatten()
            .chain(e.iter())
            .chain(h.iter())
            .any(|v| !v.is_finite())
        {
            return Err(Error::NonFinite);
        }
        for (t, g) in self.traces.iter().zip(gradient) {
            let slot = usize::from(t.field == Field::Magnetic);
            let signs = [g[0], g[1], -g[2]];
            let inv = self.inv[window][slot];
            let rhs: [f64; 3] =
                core::array::from_fn(|k| (0..3).map(|j| inv[j][k] * signs[j]).sum());
            let value = (0..3)
                .map(|k| self.basis[window][sample][slot][k] * rhs[k])
                .sum::<f64>()
                / t.divisor;
            let out = if slot == 0 {
                &mut e[t.index]
            } else {
                &mut h[t.index]
            };
            *out += value;
            if !out.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn traces() -> [Trace; 3] {
        [
            Trace {
                field: Field::Electric,
                index: 0,
                divisor: 2.3,
            },
            Trace {
                field: Field::Magnetic,
                index: 0,
                divisor: 0.7,
            },
            Trace {
                field: Field::Electric,
                index: 0,
                divisor: 2.3,
            },
        ]
    }
    fn fit(perturb: f64) -> RawWindowFit {
        let mut f = RawWindowFit::new(&traces(), [1, 1], 7, 16, 0.17, 0.37, CAP).unwrap();
        for w in 0..2 {
            for k in 0..16 {
                let n = (w * 16 + k) as f64;
                f.push(
                    7 + w * 16 + k,
                    &[1.2 + (n * 0.3).sin() + n * n * 0.001 + perturb * (n * 0.7).cos()],
                    &[-0.6 + (n * 0.13).cos() + perturb * (n * 0.8).sin()],
                )
                .unwrap();
            }
            f.finish().unwrap();
        }
        f
    }
    #[test]
    fn transpose_dot_and_finite_difference_with_duplicate_dc_nonharmonic() {
        let f = fit(0.);
        let g = [[0.3, -0.4, 0.8], [-0.9, 0.7, -0.2], [0.2, 0.6, -0.3]];
        for w in 0..2 {
            let mut dot = 0.;
            for k in 0..16 {
                let mut e = [0.];
                let mut h = [0.];
                f.transpose_sample(w, k, &g, &mut e, &mut h).unwrap();
                let n = (w * 16 + k) as f64;
                dot += e[0] * (n * 0.7).cos() + h[0] * (n * 0.8).sin();
            }
            let objective = |v: &RawWindowFit| {
                v.values(w)
                    .unwrap()
                    .iter()
                    .zip(g)
                    .map(|(a, b)| (0..3).map(|j| a[j] * b[j]).sum::<f64>())
                    .sum::<f64>()
            };
            let linear = objective(&fit(1.)) - objective(&f);
            let fd = (objective(&fit(1e-5)) - objective(&fit(-1e-5))) / 2e-5;
            assert!((dot - linear).abs() < 2e-12, "{dot} {linear}");
            assert!((dot - fd).abs() < 2e-9, "{dot} {fd}");
            assert_eq!(
                f.values(w).unwrap()[0].map(f64::to_bits),
                f.values(w).unwrap()[2].map(f64::to_bits)
            );
        }
    }
    #[test]
    fn clocks_nonfinite_budget_and_singular_refuse() {
        assert!(RawWindowFit::new(&traces(), [1, 1], 7, 16, 0.17, 0.37, 1).is_err());
        assert!(RawWindowFit::new(&traces(), [1, 1], 7, 16, 1e-40, 0.37, CAP).is_err());
        assert!(RawWindowFit::new(&traces(), [1, 1], u64::MAX, 16, 0.17, 0.37, CAP).is_err());
        let mut f = RawWindowFit::new(&traces(), [1, 1], 7, 16, 0.17, 0.37, CAP).unwrap();
        assert!(f.push(8, &[1.], &[1.]).is_err());
        assert!(f.push(7, &[f64::NAN], &[1.]).is_err());
        f.push(7, &[1.], &[1.]).unwrap();
        assert!(f.push(7, &[1.], &[1.]).is_err());
        assert!(f.finish().is_err());
        assert!(f.values(0).is_err());
        assert!(f.allocated_bytes() < CAP);
    }
    #[test]
    fn all_volume_traces_staggered_analytic_two_windows() {
        let dofs = [36, 54];
        let mut traces = Vec::new();
        for (slot, &count) in dofs.iter().enumerate() {
            for index in 0..count {
                traces.push(Trace {
                    field: if slot == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    },
                    index,
                    divisor: 1. + index as f64 * 0.03,
                });
            }
        }
        let mut fit = RawWindowFit::new(&traces, dofs, 3, 32, 0.21, 0.43, CAP).unwrap();
        for w in 0..2 {
            for k in 0..32 {
                let step = 3 + w * 32 + k;
                let values = |slot: usize| -> Vec<f64> {
                    (0..dofs[slot])
                        .map(|i| {
                            let p = 2.
                                * core::f64::consts::PI
                                * 0.21
                                * (step as f64 - if slot == 0 { 0. } else { 0.5 })
                                * 0.43;
                            (1. + i as f64 * 0.03)
                                * (0.2 + i as f64 * 0.001 + 0.7 * p.cos() - 0.4 * p.sin())
                        })
                        .collect()
                };
                fit.push(step, &values(0), &values(1)).unwrap();
            }
            fit.finish().unwrap();
            for (t, v) in traces.iter().zip(fit.values(w as usize).unwrap()) {
                let expected = [0.2 + t.index as f64 * 0.001, 0.7, 0.4];
                for j in 0..3 {
                    assert!((v[j] - expected[j]).abs() < 2e-14);
                }
            }
        }
    }
}
