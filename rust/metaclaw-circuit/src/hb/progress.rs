//! Explicit, bounded observations of already computed HB work. No evaluation.
use super::{AcceleratedStatistics, Lattice};
use crate::{Error, Result};
use serde::Serialize;

pub const MAX_PROGRESS_RECORDS: usize = 2048;

#[derive(Clone, Debug, Serialize)]
pub struct LinearProgress {
    pub iterations: usize,
    pub restarts: usize,
    pub true_residual_norm: f64,
    pub relative_residual: f64,
    pub operator_applications: usize,
    pub preconditioner_applications: usize,
}
impl From<&crate::krylov::Solution> for LinearProgress {
    fn from(value: &crate::krylov::Solution) -> Self {
        Self {
            iterations: value.iterations,
            restarts: value.restarts,
            true_residual_norm: value.true_residual_norm,
            relative_residual: value.relative_residual,
            operator_applications: value.operator_applications,
            preconditioner_applications: value.preconditioner_applications,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ProgressEvent {
    StageBegin,
    NewtonBegin {
        iteration: usize,
        current_true_residual_norm: f64,
        target_residual_norm: f64,
    },
    GmresCompleted {
        iteration: usize,
        current_true_residual_norm: f64,
        target_residual_norm: f64,
        linear: LinearProgress,
    },
    NewtonAccepted {
        iteration: usize,
        current_true_residual_norm: f64,
        target_residual_norm: f64,
        accepted_candidate_residual_norm: f64,
        damping: f64,
    },
    StageEnd {
        success: bool,
        failure: Option<String>,
    },
}
#[derive(Clone, Debug, Serialize)]
pub struct ProgressRecord<'a> {
    pub schema: &'static str,
    pub sequence: usize,
    pub solve_index: usize,
    pub continuation_stage: usize,
    pub lattice: &'a Lattice,
    pub nonlinear_samples: usize,
    pub solve_wall_s: f64,
    #[serde(flatten)]
    pub event: ProgressEvent,
    pub statistics: AcceleratedStatistics,
    pub qualification_claim: bool,
}
impl ProgressRecord<'_> {
    pub fn validate(&self) -> Result<()> {
        let finite_nonnegative = |v: f64| v.is_finite() && v >= 0.;
        let stats = &self.statistics;
        let values = [
            self.solve_wall_s,
            stats.transform_wall_s,
            stats.analytic_stamp_wall_s,
            stats.model_wall_s,
            stats.linear_solve_wall_s,
            stats.total_wall_s,
        ];
        if !values
            .into_iter()
            .chain(stats.true_residual_norm)
            .all(finite_nonnegative)
        {
            return Err(Error::NonFinite);
        }
        match &self.event {
            ProgressEvent::NewtonBegin {
                current_true_residual_norm,
                target_residual_norm,
                ..
            }
            | ProgressEvent::NewtonAccepted {
                current_true_residual_norm,
                target_residual_norm,
                ..
            }
            | ProgressEvent::GmresCompleted {
                current_true_residual_norm,
                target_residual_norm,
                ..
            } if ![*current_true_residual_norm, *target_residual_norm]
                .into_iter()
                .all(finite_nonnegative) =>
            {
                return Err(Error::NonFinite);
            }
            _ => {}
        }
        if let ProgressEvent::NewtonAccepted {
            accepted_candidate_residual_norm,
            damping,
            ..
        } = &self.event
            && ![*accepted_candidate_residual_norm, *damping]
                .into_iter()
                .all(finite_nonnegative)
        {
            return Err(Error::NonFinite);
        }
        if let ProgressEvent::GmresCompleted { linear, .. } = &self.event
            && ![linear.true_residual_norm, linear.relative_residual]
                .into_iter()
                .all(finite_nonnegative)
        {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
}
pub type ProgressCallback<'a> = dyn FnMut(&ProgressRecord<'_>) -> Result<()> + 'a;

/// Caller-owned, synchronous session. A failed sink/cap aborts the job, rather
/// than becoming a normally completed scientific nonconvergence. No state is
/// serialized, no callback is installed globally, and old entrypoints use None.
pub struct ProgressSession<'a> {
    callback: &'a mut ProgressCallback<'a>,
    limit: usize,
    emitted: usize,
    solves: usize,
    failed: bool,
}
impl<'a> ProgressSession<'a> {
    pub fn new(callback: &'a mut ProgressCallback<'a>, limit: usize) -> Result<Self> {
        if !(1..=MAX_PROGRESS_RECORDS).contains(&limit) {
            return Err(Error::InvalidInput("HB progress record limit".into()));
        }
        Ok(Self {
            callback,
            limit,
            emitted: 0,
            solves: 0,
            failed: false,
        })
    }
    pub fn records_emitted(&self) -> usize {
        self.emitted
    }
    pub(crate) fn failed(&self) -> bool {
        self.failed
    }
    pub(crate) fn begin_solve(&mut self) -> Result<usize> {
        self.solves = self.solves.checked_add(1).ok_or(Error::Budget)?;
        Ok(self.solves)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit(
        &mut self,
        solve_index: usize,
        continuation_stage: usize,
        lattice: &Lattice,
        nonlinear_samples: usize,
        solve_wall_s: f64,
        event: ProgressEvent,
        statistics: AcceleratedStatistics,
    ) -> Result<()> {
        if self.failed || self.emitted >= self.limit {
            self.failed = true;
            return Err(Error::InvalidInput(
                "HB progress sink/record cap refused".into(),
            ));
        }
        let record = ProgressRecord {
            schema: "metaclaw.hb-progress/1",
            sequence: self.emitted + 1,
            solve_index,
            continuation_stage,
            lattice,
            nonlinear_samples,
            solve_wall_s,
            event,
            statistics,
            qualification_claim: false,
        };
        if let Err(error) = record.validate() {
            self.failed = true;
            return Err(error);
        }
        if let Err(error) = (self.callback)(&record) {
            self.failed = true;
            return Err(error);
        }
        self.emitted += 1;
        Ok(())
    }
}
