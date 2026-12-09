//! Host-only declaration checks. No allocation/native admission, GPU, endpoint,
//! fit or certificate API. The caller must independently verify actual capacities.
use crate::canonical::invalid;
use metaclaw_contracts::ApiError;

#[derive(Clone, Copy, Debug)]
pub struct WindowLimits64 {
    pub host_bytes: usize,
    pub device_bytes: usize,
    pub source_identity: u64,
    /// First inclusive OUTPUT sample step; source input step is one less.
    pub first_step: u64,
    pub dt: f64,
    /// Declared ceiling only; this host checker cannot enforce native launches/time.
    pub max_launches: u64,
    pub deadline_seconds: f64,
}
/// Actual simultaneous byte capacities, supplied by the owning caller. This
/// planner checks arithmetic and ceilings; it cannot inspect external allocations.
#[derive(Clone, Copy, Debug)]
pub struct WindowCapacities64 {
    pub shape: [usize; 3],
    pub traces: usize,
    pub retained_device_bytes: usize,
    pub retained_host_bytes: usize,
    /// Actual combined E/H source-value capacity for ONE step, excluding index maps.
    pub source_slice_bytes: usize,
    pub trace_map_bytes: usize,
    pub endpoint_readback_bytes: usize,
    pub fit_bytes: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowLedger64 {
    pub device_bytes: usize,
    pub host_bytes: usize,
    /// Conservatively retained basis records for all512 samples.
    pub basis_bytes: usize,
    /// Conservatively retained descriptor records for all512 samples.
    pub descriptor_bytes: usize,
    /// Simultaneous old/new eight-step source batches (16 per-step slices).
    pub source_bytes: usize,
    /// Planned transfer volume across64 refills; never observed successful traffic.
    pub planned_source_traffic_bytes: usize,
    pub planned_launches: u64,
    pub two_sum_bytes: usize,
    pub sum_readback_overlap_bytes: usize,
}
/// Pure index declaration check for 24-cubed. Duplicate surface traces are allowed;
/// this does not bind a map to a run or grant observation/source authority.
pub fn validate_field_indices(electric: &[u64], magnetic: &[u64]) -> Result<(), ApiError> {
    let total = electric
        .len()
        .checked_add(magnetic.len())
        .ok_or_else(|| invalid("window trace count overflow"))?;
    if !(1..=83880).contains(&total)
        || electric.iter().any(|&i| i >= 38088)
        || magnetic.iter().any(|&i| i >= 43200)
    {
        return Err(invalid("window24 trace index bound"));
    }
    Ok(())
}
fn sum(parts: &[usize]) -> Result<usize, ApiError> {
    parts.iter().try_fold(0usize, |a, b| {
        a.checked_add(*b)
            .ok_or_else(|| invalid("window capacity overflow"))
    })
}
fn mul(a: usize, b: usize) -> Result<usize, ApiError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("window capacity overflow"))
}
#[derive(Clone, Copy, Debug)]
pub struct BatchClock64 {
    pub batch: usize,
    pub source_identity: u64,
    pub window: usize,
    pub source_input_steps: [u64; 8],
    pub output_steps: [u64; 8],
    /// Preserve omega*n*dt and omega*(n-.5)*dt; no precomputed time.
    pub dt: f64,
}
pub struct PersistentWindowAdmission64 {
    limits: WindowLimits64,
    ledger: WindowLedger64,
    next: usize,
    pending: bool,
    failed: bool,
    finished: bool,
}
impl PersistentWindowAdmission64 {
    pub fn new(limits: WindowLimits64, c: WindowCapacities64) -> Result<Self, ApiError> {
        if c.shape != [24; 3]
            || !(1..=83880).contains(&c.traces)
            || limits.host_bytes == 0
            || limits.host_bytes > 256 * 1024 * 1024
            || limits.device_bytes == 0
            || limits.device_bytes > 128 * 1024 * 1024
            || limits.max_launches != 2560
            || !limits.deadline_seconds.is_finite()
            || limits.deadline_seconds <= 0.
            || limits.deadline_seconds > 25.
            || limits.first_step == 0
            || !limits.dt.is_finite()
            || limits.dt <= 0.
            || c.retained_device_bytes == 0
            || c.retained_host_bytes == 0
            || c.source_slice_bytes == 0
            || c.endpoint_readback_bytes == 0
            || c.trace_map_bytes < mul(c.traces, 16)?
            || c.fit_bytes < mul(c.traces, 48)?
        {
            return Err(invalid("persistent window profile/capacities"));
        }
        let last = limits
            .first_step
            .checked_add(511)
            .ok_or_else(|| invalid("window clock overflow"))?;
        // Exact integer and half-integer conversion is required for absolute clocks.
        if last > (1u64 << 52) || !((last as f64) * limits.dt).is_finite() {
            return Err(invalid("window absolute clock precision/finite gate"));
        }
        let basis_bytes = 512 * 48;
        let descriptor_bytes = 512 * 72;
        let source_bytes = mul(c.source_slice_bytes, 16)?;
        let planned_source_traffic_bytes = mul(c.source_slice_bytes, 512)?;
        let two_sum_bytes = mul(c.traces, 48)?;
        let sum_readback_overlap_bytes = mul(two_sum_bytes, 2)?;
        let device_bytes = sum(&[
            c.retained_device_bytes,
            c.trace_map_bytes,
            basis_bytes,
            descriptor_bytes,
            source_bytes,
            two_sum_bytes,
        ])?;
        let host_bytes = sum(&[
            c.retained_host_bytes,
            mul(device_bytes, 2)?,
            sum_readback_overlap_bytes,
            c.endpoint_readback_bytes,
            c.fit_bytes,
            65536,
        ])?;
        if device_bytes > limits.device_bytes || host_bytes > limits.host_bytes {
            return Err(invalid("persistent window simultaneous capacity ceiling"));
        }
        Ok(Self {
            limits,
            ledger: WindowLedger64 {
                device_bytes,
                host_bytes,
                basis_bytes,
                descriptor_bytes,
                source_bytes,
                planned_source_traffic_bytes,
                planned_launches: 2560,
                two_sum_bytes,
                sum_readback_overlap_bytes,
            },
            next: 0,
            pending: false,
            failed: false,
            finished: false,
        })
    }
    pub fn ledger(&self) -> WindowLedger64 {
        self.ledger
    }
    pub fn windows(&self) -> [(u64, u64); 2] {
        let first = self.limits.first_step;
        [(first, first + 255), (first + 256, first + 511)]
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn poison(&mut self) {
        self.failed = true;
    }
    fn reject<T>(&mut self) -> Result<T, ApiError> {
        self.failed = true;
        Err(invalid("persistent window order/identity/poison gate"))
    }
    pub fn begin_batch(
        &mut self,
        source_identity: u64,
        batch: usize,
    ) -> Result<BatchClock64, ApiError> {
        if self.failed
            || self.finished
            || self.pending
            || batch != self.next
            || batch >= 64
            || source_identity != self.limits.source_identity
        {
            return self.reject();
        }
        let mut clock = BatchClock64 {
            batch,
            source_identity,
            window: batch / 32,
            source_input_steps: [0; 8],
            output_steps: [0; 8],
            dt: self.limits.dt,
        };
        for i in 0..8 {
            let step = self.limits.first_step + (batch * 8 + i) as u64;
            clock.output_steps[i] = step;
            clock.source_input_steps[i] = step - 1;
        }
        self.pending = true;
        Ok(clock)
    }
    pub fn complete_batch(&mut self, batch: usize) -> Result<(), ApiError> {
        if self.failed || self.finished || !self.pending || batch != self.next {
            return self.reject();
        }
        self.pending = false;
        self.next += 1;
        Ok(())
    }
    /// Admission completion only. Never promotes raw output or authorizes a source commit.
    pub fn finish(&mut self) -> Result<(), ApiError> {
        if self.failed || self.finished || self.pending || self.next != 64 {
            return self.reject();
        }
        self.finished = true;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn make() -> PersistentWindowAdmission64 {
        PersistentWindowAdmission64::new(
            WindowLimits64 {
                host_bytes: 256 * 1024 * 1024,
                device_bytes: 128 * 1024 * 1024,
                source_identity: 7,
                first_step: 2,
                dt: 0.25e-12,
                max_launches: 2560,
                deadline_seconds: 25.,
            },
            WindowCapacities64 {
                shape: [24; 3],
                traces: 83880,
                retained_device_bytes: 4_000_000,
                retained_host_bytes: 1_000_000,
                source_slice_bytes: 1024,
                trace_map_bytes: 83880 * 16,
                endpoint_readback_bytes: 2_000_000,
                fit_bytes: 83880 * 48,
            },
        )
        .unwrap()
    }
    #[test]
    fn all_batches_preserve_absolute_clocks_and_inclusive_windows() {
        let mut p = make();
        assert_eq!(p.windows(), [(2, 257), (258, 513)]);
        for b in 0..64 {
            let c = p.begin_batch(7, b).unwrap();
            assert_eq!(c.window, b / 32);
            assert_eq!(c.output_steps[7], 9 + 8 * b as u64);
            assert_eq!(c.source_input_steps[0] + 1, c.output_steps[0]);
            assert_eq!(c.dt, 0.25e-12);
            p.complete_batch(b).unwrap();
        }
        p.finish().unwrap();
        assert!(p.finish().is_err());
    }
    #[test]
    fn ordering_identity_and_failures_are_sticky() {
        for case in 0..4 {
            let mut p = make();
            match case {
                0 => {
                    assert!(p.begin_batch(8, 0).is_err());
                }
                1 => {
                    assert!(p.begin_batch(7, 1).is_err());
                }
                2 => {
                    assert!(p.complete_batch(0).is_err());
                }
                _ => {
                    p.begin_batch(7, 0).unwrap();
                    assert!(p.begin_batch(7, 0).is_err());
                }
            }
            assert!(p.failed());
            assert!(p.begin_batch(7, 0).is_err());
            assert!(p.finish().is_err());
        }
    }
    #[test]
    fn ledger_contains_both_windows_and_checked_products() {
        let p = make();
        let l = p.ledger();
        assert_eq!(l.basis_bytes, 512 * 48);
        assert_eq!(l.descriptor_bytes, 512 * 72);
        assert_eq!(l.source_bytes, 16 * 1024);
        assert_eq!(l.planned_source_traffic_bytes, 512 * 1024);
        assert_eq!(l.planned_launches, 2560);
        assert_eq!(l.two_sum_bytes, 83880 * 48);
        assert_eq!(l.sum_readback_overlap_bytes, 83880 * 96);
        assert!(sum(&[usize::MAX, 1]).is_err());
        assert!(mul(usize::MAX, 2).is_err());
    }
    #[test]
    fn declared_budget_clock_and_profile_refusals_are_host_only() {
        let limits = make().limits;
        let c = WindowCapacities64 {
            shape: [24; 3],
            traces: 4,
            retained_device_bytes: 4096,
            retained_host_bytes: 4096,
            source_slice_bytes: 8,
            trace_map_bytes: 64,
            endpoint_readback_bytes: 1024,
            fit_bytes: 192,
        };
        let good = PersistentWindowAdmission64::new(limits, c)
            .unwrap()
            .ledger();
        let mut l = limits;
        l.host_bytes = good.host_bytes - 1;
        assert!(PersistentWindowAdmission64::new(l, c).is_err());
        l = limits;
        l.device_bytes = good.device_bytes - 1;
        assert!(PersistentWindowAdmission64::new(l, c).is_err());
        for step in [0, u64::MAX, (1u64 << 52)] {
            l = limits;
            l.first_step = step;
            assert!(PersistentWindowAdmission64::new(l, c).is_err());
        }
        for dt in [0., -1., f64::NAN, f64::INFINITY] {
            l = limits;
            l.dt = dt;
            assert!(PersistentWindowAdmission64::new(l, c).is_err());
        }
        let mut bad = c;
        bad.source_slice_bytes = usize::MAX;
        assert!(PersistentWindowAdmission64::new(limits, bad).is_err());
        bad = c;
        bad.shape = [48; 3];
        assert!(PersistentWindowAdmission64::new(limits, bad).is_err());
        bad = c;
        bad.trace_map_bytes = 63;
        assert!(PersistentWindowAdmission64::new(limits, bad).is_err());
        bad = c;
        bad.fit_bytes = 191;
        assert!(PersistentWindowAdmission64::new(limits, bad).is_err());
    }
    #[test]
    fn source_refills_launch_time_and_field_bounds_are_explicit() {
        let p = make();
        let l = p.ledger();
        assert_eq!(l.planned_source_traffic_bytes / l.source_bytes, 32);
        assert!(validate_field_indices(&[0, 38087, 0], &[43199]).is_ok());
        assert!(validate_field_indices(&[38088], &[]).is_err());
        assert!(validate_field_indices(&[], &[43200]).is_err());
        assert!(validate_field_indices(&[], &[]).is_err());
        let c = WindowCapacities64 {
            shape: [24; 3],
            traces: 4,
            retained_device_bytes: 4096,
            retained_host_bytes: 4096,
            source_slice_bytes: 8,
            trace_map_bytes: 64,
            endpoint_readback_bytes: 1024,
            fit_bytes: 192,
        };
        for launches in [0, 40, 2559, 2561] {
            let mut limits = p.limits;
            limits.max_launches = launches;
            assert!(PersistentWindowAdmission64::new(limits, c).is_err());
        }
        for seconds in [0., -1., 25.01, f64::NAN, f64::INFINITY] {
            let mut limits = p.limits;
            limits.deadline_seconds = seconds;
            assert!(PersistentWindowAdmission64::new(limits, c).is_err());
        }
    }
}
