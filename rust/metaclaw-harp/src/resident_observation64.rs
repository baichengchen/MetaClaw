//! Host admission for the distinct eight-sample resident observation profile.
//! No device execution or endpoint import is implemented here. Raw fits confer no authority.
use crate::{
    Error, resident_harmonic_contract64::Trace, source_transport64::DipoleTfsf64,
    surface_capture_exec64::inverse, surface_capture64::SurfaceCapturePlan64, tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
const MAX_TRACES: usize = 83_880;
const OBSERVATION_CAP: u64 = 32 * 1024 * 1024;
/// Immutable run-derived metadata. Not an endpoint/source certificate.
#[derive(Clone, Copy, Debug)]
pub struct ObservationMetadata64 {
    pub run_token: (u64, u64, (u64, u64)),
    pub source_identity: u64,
    pub dt_s: f64,
    pub frequency_hz: f64,
    pub grid_cells: [u64; 3],
    pub full_electric_count: u64,
    pub full_magnetic_count: u64,
    pub identity_scope: &'static str,
    pub geometry_scope: &'static str,
}
pub struct ObservationPlan64 {
    token: (u64, u64, (u64, u64)),
    metadata: ObservationMetadata64,
    source: u64,
    traces: Vec<Trace>,
    basis: [[[f64; 3]; 2]; 8],
    inverses: [[[f64; 3]; 3]; 2],
    first: u64,
    conditions: [f64; 2],
    owned: u64,
    bound: u64,
}
impl ObservationPlan64 {
    pub fn new(
        run: &DielectricYee64<'_>,
        source: &DipoleTfsf64<'_>,
        limits: [[u64; 2]; 3],
        observation_bytes: u64,
    ) -> Result<Self, Error> {
        source.validate_resident_span(run, 8)?;
        let grid = run.sampler().layout();
        if grid.cells().iter().any(|&n| n > 24) || observation_bytes > OBSERVATION_CAP {
            return Err(Error::Shape);
        }
        let surface = SurfaceCapturePlan64::new(grid, limits)?;
        let total = grid
            .count(Field::Electric)
            .checked_add(grid.count(Field::Magnetic))
            .and_then(|n| n.checked_add(surface.traces()))
            .ok_or(Error::Overflow)?;
        if total as usize > MAX_TRACES {
            return Err(Error::Shape);
        }
        // Conservative simultaneous reserve: map+encodings+zero initialization+typed
        // readback+fitted output+two-window CPU oracle/map, not just persistent sums.
        let mut bound = total
            .checked_mul(256)
            .and_then(|n| n.checked_add(1024 * 1024))
            .ok_or(Error::Overflow)?;
        if bound > observation_bytes {
            return Err(Error::Shape);
        }
        let axes = run.sampler().axes();
        let bounds = core::array::from_fn(|a| {
            [
                axes[a][limits[a][0] as usize],
                axes[a][limits[a][1] as usize],
            ]
        });
        let dx = axes[0][1] - axes[0][0];
        let sb = source.bounds();
        if !run.sampler().supports_inside(bounds, 2. * dx)
            || (0..3)
                .any(|a| bounds[a][0] < sb[a][0] + 2. * dx || bounds[a][1] > sb[a][1] - 2. * dx)
        {
            return Err(Error::InvalidGrid);
        }
        let first = run
            .transport
            .completed_steps()
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        let (basis, inverses, conditions) =
            clock_plan(first, source.dipole().frequency_hz(), run.dt_s())?;
        let mut traces = Vec::new();
        traces
            .try_reserve_exact(total as usize)
            .map_err(|_| Error::Shape)?;
        let owned = (core::mem::size_of::<Self>()
            + traces.capacity() * core::mem::size_of::<Trace>()) as u64;
        let extra_capacity = (traces.capacity() as u64)
            .checked_sub(total)
            .and_then(|n| n.checked_mul(core::mem::size_of::<Trace>() as u64))
            .ok_or(Error::Overflow)?;
        bound = bound.checked_add(extra_capacity).ok_or(Error::Overflow)?;
        if owned > observation_bytes || owned > bound || bound > observation_bytes {
            return Err(Error::Shape);
        }
        let mut add = |field, index| -> Result<(), Error> {
            let (c, q) = grid.decode(field, index).ok_or(Error::InvalidIndex)?;
            let divisor = if field == Field::Electric {
                run.sampler().electric(c, q)?.mass.sqrt()
            } else {
                crate::physical::MU0 * run.sampler().magnetic(c, q)?
            };
            if !divisor.is_finite() || divisor <= 0. {
                return Err(Error::InvalidCoefficient);
            }
            traces.push(Trace {
                field,
                index: index as usize,
                divisor,
            });
            Ok(())
        };
        for f in [Field::Electric, Field::Magnetic] {
            for i in 0..grid.count(f) {
                add(f, i)?;
            }
        }
        for (b, block) in surface.blocks().iter().enumerate() {
            for local in 0..block.bounds.count()? {
                add(block.field, surface.global_index(b, local)?)?;
            }
        }
        Ok(Self {
            token: run.state_token(),
            metadata: ObservationMetadata64 {
                run_token: run.state_token(),
                source_identity: source.identity(),
                dt_s: run.dt_s(),
                frequency_hz: source.dipole().frequency_hz(),
                grid_cells: grid.cells(),
                full_electric_count: grid.count(Field::Electric),
                full_magnetic_count: grid.count(Field::Magnetic),
                identity_scope: "process-local binding only, not persistent authentication",
                geometry_scope: "external immutable geometry/material/source manifest required; grid counts alone do not define physical axes",
            },
            source: source.identity(),
            traces,
            basis,
            inverses,
            first,
            conditions,
            owned,
            bound,
        })
    }
    pub fn validate_binding(
        &self,
        run: &DielectricYee64<'_>,
        source: &DipoleTfsf64<'_>,
    ) -> Result<(), Error> {
        if self.token != run.state_token()
            || self.source != source.identity()
            || !source.matches_run(run)
        {
            return Err(Error::InvalidClock);
        }
        Ok(())
    }
    pub fn metadata(&self) -> ObservationMetadata64 {
        self.metadata
    }
    pub fn traces(&self) -> &[Trace] {
        &self.traces
    }
    pub fn bases(&self) -> &[[[f64; 3]; 2]; 8] {
        &self.basis
    }
    pub fn first_step(&self) -> u64 {
        self.first
    }
    pub fn conditions(&self) -> [f64; 2] {
        self.conditions
    }
    pub fn owned_bytes(&self) -> u64 {
        self.owned
    }
    pub fn simultaneous_observation_bound(&self) -> u64 {
        self.bound
    }
    /// Raw sum transformation only; cannot publish an endpoint or source certificate.
    /// Consumes its buffer and validates every transformed value before returning any fit.
    pub fn finish_raw(&self, mut sums: Vec<[f64; 3]>) -> Result<Vec<[f64; 3]>, Error> {
        if sums.len() != self.traces.len()
            || sums.capacity() as u64 * 24 > self.bound
            || sums.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Shape);
        }
        for (t, rhs) in self.traces.iter().zip(&mut sums) {
            let inv = self.inverses[usize::from(t.field == Field::Magnetic)];
            let c: [f64; 3] = core::array::from_fn(|j| (0..3).map(|k| inv[j][k] * rhs[k]).sum());
            if c.iter().any(|v| !v.is_finite()) {
                return Err(Error::NonFinite);
            }
            *rhs = [c[0], c[1], -c[2]];
        }
        Ok(sums)
    }
}
type ClockPlan = ([[[f64; 3]; 2]; 8], [[[f64; 3]; 3]; 2], [f64; 2]);
fn clock_plan(first: u64, frequency: f64, dt: f64) -> Result<ClockPlan, Error> {
    if first.checked_add(7).ok_or(Error::Overflow)? > 1u64 << 52
        || !frequency.is_finite()
        || frequency <= 0.
        || !dt.is_finite()
        || dt <= 0.
    {
        return Err(Error::InvalidClock);
    }
    let mut basis = [[[0.; 3]; 2]; 8];
    let mut gram = [[[0.; 3]; 3]; 2];
    for (k, x) in basis.iter_mut().enumerate() {
        let n = (first + k as u64) as f64;
        let omega = 2. * core::f64::consts::PI * frequency;
        *x = [omega * n * dt, omega * (n - 0.5) * dt].map(|p| [1., p.cos(), p.sin()]);
        if x.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        for s in 0..2 {
            for i in 0..3 {
                for j in 0..3 {
                    gram[s][i][j] += x[s][i] * x[s][j];
                }
            }
        }
    }
    let inverses = [inverse(gram[0])?, inverse(gram[1])?];
    let norm = |m: [[f64; 3]; 3]| {
        m.iter()
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0f64, f64::max)
    };
    let conditions = core::array::from_fn(|s| norm(gram[s]) * norm(inverses[s]));
    if conditions.iter().any(|c| !c.is_finite() || *c > 20_000.) {
        return Err(Error::DecompositionDidNotConverge);
    }
    Ok((basis, inverses, conditions))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_condition_gate() {
        let (_, _, c) = clock_plan(2, 60e9, 0.25e-12).unwrap();
        assert!((c[0] - 13124.89115727881).abs() < 1e-6);
        assert!((c[1] - 12913.768048623115).abs() < 1e-6);
        assert!(clock_plan(2, 60e9, 0.01e-12).is_err());
        assert!(clock_plan(u64::MAX, 60e9, 0.25e-12).is_err());
    }
}

/// Atomic endpoint receipt plus raw fitted observations; not an ordinary observer certificate.
#[derive(Debug)]
pub struct ObservationResult64 {
    pub trajectory: crate::resident_warmup64::ResidentReceipt64,
    pub metadata: ObservationMetadata64,
    pub fitted: Vec<[f64; 3]>,
    pub first_step: u64,
    pub last_step: u64,
    pub samples: u8,
    pub surface_limits: [[u64; 2]; 3],
    pub gram_conditions: [f64; 2],
    pub trace_order: &'static str,
}
