//! Separate host-only persistent diagnostic fit. No device execution or endpoint authority.
//! Fixed 64 batches of eight samples, two 256-sample windows. Old eight-step gates unchanged.
use crate::{
    Error,
    resident_harmonic_contract64::Trace,
    resident_observation64::{ObservationMetadata64, ObservationPlan64},
    surface_capture_exec64::inverse,
    tiled_grid::Field,
};
const SAMPLES: usize = 512;
const WINDOW: usize = 256;
const CAP: usize = 64 * 1024 * 1024;
/// Run-derived raw fit metadata is not a physical observer certificate.
pub struct PersistentWindow64 {
    traces: Vec<Trace>,
    sums: Vec<[f64; 3]>,
    basis: [[[f64; 3]; 2]; SAMPLES],
    inverses: [[[[f64; 3]; 3]; 2]; 2],
    conditions: [[f64; 2]; 2],
    first: u64,
    source_identity: u64,
    next: usize,
    active: Option<usize>,
    poisoned: bool,
    dofs: [usize; 2],
    allocated: usize,
    metadata: Option<ObservationMetadata64>,
}
pub struct PersistentFit64 {
    pub fitted: Vec<[f64; 3]>,
    pub conditions: [[f64; 2]; 2],
    pub first: u64,
    pub last: u64,
    pub metadata: Option<ObservationMetadata64>,
}
impl PersistentWindow64 {
    /// Copies only immutable run-derived traces. Caller admits the original plan concurrently.
    pub fn new(plan: &ObservationPlan64, max_bytes: usize) -> Result<Self, Error> {
        let m = plan.metadata();
        Self::build(
            plan.traces(),
            [
                m.full_electric_count as usize,
                m.full_magnetic_count as usize,
            ],
            plan.first_step(),
            m.source_identity,
            m.frequency_hz,
            m.dt_s,
            max_bytes,
            Some(m),
            plan.owned_bytes() as usize,
        )
    }
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit bounded raw fit construction"
    )]
    fn build(
        traces: &[Trace],
        dofs: [usize; 2],
        first: u64,
        source_identity: u64,
        frequency: f64,
        dt: f64,
        max_bytes: usize,
        metadata: Option<ObservationMetadata64>,
        retained: usize,
    ) -> Result<Self, Error> {
        if first == 0
            || traces.is_empty()
            || traces.len() > 83880
            || dofs.iter().any(|&x| x == 0 || x > 3 * 25 * 25 * 25)
            || max_bytes > CAP
            || !frequency.is_finite()
            || frequency <= 0.
            || !dt.is_finite()
            || dt <= 0.
        {
            return Err(Error::Shape);
        }
        if first.checked_add(511).ok_or(Error::Overflow)? > 1u64 << 52 {
            return Err(Error::InvalidClock);
        }
        let need = traces
            .len()
            .checked_mul(core::mem::size_of::<Trace>() + 48)
            .and_then(|x| x.checked_add(core::mem::size_of::<Self>()))
            .and_then(|x| x.checked_add(retained))
            .ok_or(Error::Overflow)?;
        if need > max_bytes {
            return Err(Error::Shape);
        }
        for t in traces {
            if t.index >= dofs[usize::from(t.field == Field::Magnetic)]
                || !t.divisor.is_finite()
                || t.divisor <= 0.
            {
                return Err(Error::InvalidCoefficient);
            }
        }
        let mut basis = [[[0.; 3]; 2]; SAMPLES];
        let mut inverses = [[[[0.; 3]; 3]; 2]; 2];
        let mut conditions = [[0.; 2]; 2];
        for w in 0..2 {
            let mut gram = [[[0.; 3]; 3]; 2];
            for k in 0..WINDOW {
                let n = (first + (w * WINDOW + k) as u64) as f64;
                let omega = 2. * core::f64::consts::PI * frequency;
                let x = [omega * n * dt, omega * (n - 0.5) * dt].map(|p| [1., p.cos(), p.sin()]);
                if x.iter().flatten().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                basis[w * WINDOW + k] = x;
                for s in 0..2 {
                    for i in 0..3 {
                        for j in 0..3 {
                            gram[s][i][j] += x[s][i] * x[s][j];
                        }
                    }
                }
            }
            for s in 0..2 {
                inverses[w][s] = inverse(gram[s])?;
                let norm = |a: [[f64; 3]; 3]| {
                    a.iter()
                        .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
                        .fold(0f64, f64::max)
                };
                conditions[w][s] = norm(gram[s]) * norm(inverses[w][s]);
                if !conditions[w][s].is_finite() || conditions[w][s] > 20000. {
                    return Err(Error::DecompositionDidNotConverge);
                }
            }
        }
        let mut map = Vec::new();
        map.try_reserve_exact(traces.len())
            .map_err(|_| Error::Shape)?;
        map.extend_from_slice(traces);
        let mut sums = Vec::new();
        sums.try_reserve_exact(2 * traces.len())
            .map_err(|_| Error::Shape)?;
        sums.resize(2 * traces.len(), [0.; 3]);
        let allocated = map.capacity() * core::mem::size_of::<Trace>()
            + sums.capacity() * 24
            + core::mem::size_of::<Self>();
        if allocated.checked_add(retained).ok_or(Error::Overflow)? > max_bytes {
            return Err(Error::Shape);
        }
        Ok(Self {
            traces: map,
            sums,
            basis,
            inverses,
            conditions,
            first,
            source_identity,
            next: 0,
            active: None,
            poisoned: false,
            dofs,
            allocated,
            metadata,
        })
    }
    #[cfg(feature = "resident-persistent")]
    pub(crate) fn batch_bases(&self, batch: usize) -> Result<[[[f64; 3]; 2]; 8], Error> {
        if batch >= 64 {
            return Err(Error::InvalidClock);
        }
        Ok(core::array::from_fn(|k| self.basis[batch * 8 + k]))
    }
    #[cfg(feature = "resident-persistent")]
    pub(crate) fn finish_raw_banks(
        mut self,
        banks: [Vec<[f64; 3]>; 2],
    ) -> Result<PersistentFit64, Error> {
        let bytes = banks
            .iter()
            .try_fold(self.allocated, |a, b| {
                a.checked_add(b.capacity().checked_mul(24)?)
            })
            .ok_or(Error::Overflow)?;
        if bytes > CAP
            || banks
                .iter()
                .any(|b| b.len() != self.traces.len() || b.iter().flatten().any(|v| !v.is_finite()))
        {
            return Err(Error::Shape);
        }
        for (w, b) in banks.into_iter().enumerate() {
            self.sums[w * self.traces.len()..(w + 1) * self.traces.len()].copy_from_slice(&b);
        }
        self.next = 512;
        self.active = None;
        self.finish()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.allocated
    }
    pub fn conditions(&self) -> [[f64; 2]; 2] {
        self.conditions
    }
    pub fn begin_batch(&mut self, source_identity: u64, batch: usize) -> Result<(), Error> {
        if self.poisoned
            || self.active.is_some()
            || batch >= 64
            || self.next != batch * 8
            || source_identity != self.source_identity
        {
            return Err(Error::InvalidClock);
        }
        self.active = Some(batch);
        Ok(())
    }
    pub fn push(&mut self, step: u64, e: &[f64], h: &[f64]) -> Result<(), Error> {
        if self.poisoned
            || self.next >= SAMPLES
            || self.active != Some(self.next / 8)
            || step != self.first + self.next as u64
        {
            return Err(Error::InvalidClock);
        }
        if [e.len(), h.len()] != self.dofs {
            return Err(Error::Shape);
        }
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
        let w = self.next / WINDOW;
        for (i, t) in self.traces.iter().enumerate() {
            let s = usize::from(t.field == Field::Magnetic);
            let v = if s == 0 { e[t.index] } else { h[t.index] } / t.divisor;
            for j in 0..3 {
                self.sums[w * self.traces.len() + i][j] += v * self.basis[self.next][s][j];
                if !self.sums[w * self.traces.len() + i][j].is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        self.next += 1;
        self.poisoned = false;
        Ok(())
    }
    pub fn end_batch(&mut self, batch: usize) -> Result<(), Error> {
        if self.poisoned || self.active != Some(batch) || self.next != (batch + 1) * 8 {
            return Err(Error::InvalidClock);
        }
        self.active = None;
        Ok(())
    }
    pub fn poison(&mut self) {
        self.poisoned = true;
    }
    /// Consumes both raw banks, returns neither if any late inversion/finite check fails.
    pub fn finish(mut self) -> Result<PersistentFit64, Error> {
        if self.poisoned || self.active.is_some() || self.next != SAMPLES {
            return Err(Error::InvalidClock);
        }
        for w in 0..2 {
            for (i, t) in self.traces.iter().enumerate() {
                let rhs = self.sums[w * self.traces.len() + i];
                let inv = self.inverses[w][usize::from(t.field == Field::Magnetic)];
                let c: [f64; 3] =
                    core::array::from_fn(|j| (0..3).map(|k| inv[j][k] * rhs[k]).sum());
                if c.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NonFinite);
                }
                self.sums[w * self.traces.len() + i] = [c[0], c[1], -c[2]];
            }
        }
        Ok(PersistentFit64 {
            fitted: self.sums,
            conditions: self.conditions,
            first: self.first,
            last: self.first + 511,
            metadata: self.metadata,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fit() -> PersistentWindow64 {
        PersistentWindow64::build(
            &[
                Trace {
                    field: Field::Electric,
                    index: 0,
                    divisor: 2.,
                },
                Trace {
                    field: Field::Magnetic,
                    index: 0,
                    divisor: 3.,
                },
                Trace {
                    field: Field::Electric,
                    index: 0,
                    divisor: 2.,
                },
            ],
            [1, 1],
            1,
            7,
            60e9,
            0.25e-12,
            CAP,
            None,
            0,
        )
        .unwrap()
    }
    #[test]
    fn two_windows_absolute_clocks_and_batch_seams() {
        let mut f = fit();
        for b in 0..64 {
            f.begin_batch(7, b).unwrap();
            for k in 0..8 {
                let n = 1 + b * 8 + k;
                let omega = 2. * core::f64::consts::PI * 60e9;
                let e = omega * n as f64 * 0.25e-12;
                let h = omega * (n as f64 - 0.5) * 0.25e-12;
                f.push(
                    n as u64,
                    &[2. * (1.2 + 0.7 * e.cos() - 0.3 * e.sin())],
                    &[3. * (-0.4 + 0.2 * h.cos() + 0.8 * h.sin())],
                )
                .unwrap();
            }
            f.end_batch(b).unwrap();
        }
        let o = f.finish().unwrap();
        for w in 0..2 {
            for (got, want) in o.fitted[w * 3..w * 3 + 3].iter().zip([
                [1.2, 0.7, 0.3],
                [-0.4, 0.2, -0.8],
                [1.2, 0.7, 0.3],
            ]) {
                for j in 0..3 {
                    assert!((got[j] - want[j]).abs() < 1e-13)
                }
            }
        }
        assert!(o.conditions.iter().flatten().all(|&x| x < 10.));
    }
    #[test]
    fn refusal_and_late_failure_never_return_partial_fit() {
        let mut f = fit();
        assert!(f.begin_batch(8, 0).is_err());
        f.begin_batch(7, 0).unwrap();
        assert!(f.push(2, &[0.], &[0.]).is_err());
        assert!(f.end_batch(0).is_err());
        assert!(f.finish().is_err());
        let mut f = fit();
        f.poison();
        assert!(f.begin_batch(7, 0).is_err());
        assert!(f.finish().is_err());
        let mut f = fit();
        f.next = 512;
        f.sums[5] = [f64::MAX; 3];
        f.inverses[1][0] = [[2.; 3]; 3];
        assert!(f.finish().is_err());
    }
    #[test]
    fn capacity_clock_and_condition_refusals() {
        let t = [Trace {
            field: Field::Electric,
            index: 0,
            divisor: 1.,
        }];
        assert!(PersistentWindow64::build(&t, [1, 1], 1, 0, 60e9, 0.25e-12, 1, None, 0).is_err());
        assert!(
            PersistentWindow64::build(&t, [1, 1], u64::MAX, 0, 60e9, 0.25e-12, CAP, None, 0)
                .is_err()
        );
        assert!(PersistentWindow64::build(&t, [1, 1], 1, 0, 60e9, 1e-30, CAP, None, 0).is_err());
    }
}
