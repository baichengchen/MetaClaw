//! Experimental instantaneous reconstruction of the six physical exterior faces.
//!
//! This is not SurfaceCapture64, a harmonic fit, a trajectory certificate, or a
//! finite-target result. It borrows one immutable raw run for the entire visit.
//! Native staggered positions/times and face-local duplicates are retained.
//! Reflection is supplied by the quotient's signed full-grid read, never by
//! conjugation, quarter-area scaling, or adding artificial mirror-plane faces.
//! These are raw total-field traces: no incident subtraction or extra feed term.
use crate::{
    Error,
    physical::{MU0, sampler64::PhysicalSampler64},
    surface_capture64::SurfaceCapturePlan64,
    symmetry_sampled::RawSampledSymmetryRun,
    tiled_grid::Field,
};

#[derive(Clone, Copy, Debug)]
pub struct ExperimentalSurfaceTrace64 {
    pub trace_index: u64,
    pub block_index: usize,
    pub field: Field,
    pub component: usize,
    pub point: [u64; 3],
    /// Actual component position, not an interpolated face quadrature point.
    pub position_m: [f64; 3],
    /// Outward normal of the physical face owning this native trace.
    pub face_normal: [f64; 3],
    pub time_s: f64,
    /// Instantaneous E in V/m or H in A/m. No orbit multiplicity is applied.
    pub value_si: f64,
}

/// A zero-owned-heap snapshot view, bound by borrowing the exact raw run.
/// Callers must separately budget any storage they retain in a visitor. There
/// is deliberately no accumulated, serializable, or production-certified state.
pub struct ExperimentalSurfaceView64<'r, 'p, 'a> {
    run: &'r RawSampledSymmetryRun<'p, 'a>,
    plan: SurfaceCapturePlan64,
    sampler: PhysicalSampler64<'r>,
}
impl<'r, 'p, 'a> ExperimentalSurfaceView64<'r, 'p, 'a> {
    pub fn new(
        run: &'r RawSampledSymmetryRun<'p, 'a>,
        limits: [[u64; 2]; 3],
        max_traces: u64,
    ) -> Result<Self, Error> {
        if run.failed() || run.completed_steps() == 0 {
            return Err(Error::InvalidClock);
        }
        let input = run.plan().input();
        let sampler = PhysicalSampler64::new(
            input.axes,
            std::slice::from_ref(input.material),
            &[],
            std::slice::from_ref(input.height),
            true,
        )?;
        let plan = SurfaceCapturePlan64::new(run.plan().grid(), limits)?;
        if plan.traces() > max_traces {
            return Err(Error::Shape);
        }
        let bounds = core::array::from_fn(|a| {
            [
                input.axes[a][limits[a][0] as usize],
                input.axes[a][limits[a][1] as usize],
            ]
        });
        // Preserve the existing capture's conservative support/source collar.
        // A physical exterior box surrounds both mirror planes, never closes
        // a quotient quadrant with artificial x=0/y=0 current contributions.
        let margin = 2. * (input.axes[0][1] - input.axes[0][0]);
        if !sampler.supports_inside(bounds, margin)
            || (0..3).any(|a| {
                bounds[a][0] < input.mask_bounds[a][0] + margin
                    || bounds[a][1] > input.mask_bounds[a][1] - margin
            })
            || (0..2).any(|a| bounds[a][0] >= 0. || bounds[a][1] <= 0.)
        {
            return Err(Error::InvalidGrid);
        }
        // Check all normal-adjacent native control volumes, not just face nodes.
        for (i, block) in plan.blocks().iter().enumerate() {
            for local in 0..block.bounds.count()? {
                let index = plan.global_index(i, local)?;
                let (c, q) = run
                    .plan()
                    .grid()
                    .decode(block.field, index)
                    .ok_or(Error::InvalidIndex)?;
                if block.field == Field::Electric {
                    let m = sampler.electric(c, q)?;
                    if m.epsilon != 1. || m.loss != 0. {
                        return Err(Error::InvalidCoefficient);
                    }
                }
            }
        }
        Ok(Self { run, plan, sampler })
    }
    pub fn plan(&self) -> &SurfaceCapturePlan64 {
        &self.plan
    }
    /// No owned allocations; this reports the complete inline view size only.
    pub fn inline_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
    /// A callback error may follow earlier callbacks; discard partial consumer
    /// output on any error. This view itself has no mutable accumulation state.
    pub fn visit(
        &self,
        mut emit: impl FnMut(ExperimentalSurfaceTrace64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let step = self.run.completed_steps() as f64;
        for (i, block) in self.plan.blocks().iter().enumerate() {
            let normal_axis = i / 8;
            let normal_sign = if (i / 4) % 2 == 0 { -1. } else { 1. };
            let normal = core::array::from_fn(|a| if a == normal_axis { normal_sign } else { 0. });
            for local in 0..block.bounds.count()? {
                let index = self.plan.global_index(i, local)?;
                let (c, q) = self
                    .run
                    .plan()
                    .grid()
                    .decode(block.field, index)
                    .ok_or(Error::InvalidIndex)?;
                let position = core::array::from_fn(|a| {
                    let axis = &self.sampler.axes()[a];
                    let j = q[a] as usize;
                    let half = if block.field == Field::Electric {
                        a == c
                    } else {
                        a != c
                    };
                    if half {
                        0.5 * (axis[j] + axis[j + 1])
                    } else {
                        axis[j]
                    }
                });
                // Same conversion as authoritative raw full-grid capture.
                let normalization = if block.field == Field::Electric {
                    self.sampler.electric(c, q)?.mass.sqrt()
                } else {
                    MU0 * self.sampler.magnetic(c, q)?
                };
                let value = self.run.get(block.field, c, q)? / normalization;
                if !normalization.is_finite() || normalization <= 0. || !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                emit(ExperimentalSurfaceTrace64 {
                    trace_index: block.offset + local,
                    block_index: i,
                    field: block.field,
                    component: c,
                    point: q,
                    position_m: position,
                    face_normal: normal,
                    time_s: (step
                        - if block.field == Field::Magnetic {
                            0.5
                        } else {
                            0.
                        })
                        * self.run.dt(),
                    value_si: value,
                })?;
            }
        }
        Ok(())
    }
}
