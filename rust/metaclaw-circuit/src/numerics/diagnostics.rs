//! Explicit, caller-owned observation of existing Newton work. No model calls.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    fmt::{self, Write as _},
    io,
};

pub const MAX_BYTES: usize = 8 * 1024 * 1024;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticLimits {
    pub maximum_failed_frames: usize,
    pub maximum_depth: usize,
    pub maximum_trials: usize,
    pub maximum_scalar_cells: usize,
    pub maximum_bytes: usize,
}
impl Default for DiagnosticLimits {
    fn default() -> Self {
        Self {
            maximum_failed_frames: 64,
            maximum_depth: 8,
            maximum_trials: 40,
            maximum_scalar_cells: 32768,
            maximum_bytes: MAX_BYTES,
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticPhase {
    GenericNewton,
    PeriodicGrid,
    DrivenShooting,
    DrivenContinuation,
    InitialProjection,
    TrStage,
    Bdf2Endpoint,
    ImplicitEndpoint,
    Variational,
    OperatingDomain,
    TimeRefinement,
    HbWaveComparison,
    SpectralAudit,
    Floquet,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct NewtonContext {
    pub phase: DiagnosticPhase,
    pub period_s: Option<f64>,
    pub grid_steps: Option<usize>,
    pub step_index: Option<usize>,
    pub time_s: Option<f64>,
    pub step_s: Option<f64>,
    pub integration_method: Option<crate::periodic::IntegrationMethod>,
}
impl Default for NewtonContext {
    fn default() -> Self {
        Self {
            phase: DiagnosticPhase::GenericNewton,
            period_s: None,
            grid_steps: None,
            step_index: None,
            time_s: None,
            step_s: None,
            integration_method: None,
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum DiagnosticNumber {
    Finite(f64),
    PositiveInfinity,
    NegativeInfinity,
    Nan,
    Unobserved,
}
impl From<f64> for DiagnosticNumber {
    fn from(x: f64) -> Self {
        if x.is_finite() {
            Self::Finite(x)
        } else if x.is_nan() {
            Self::Nan
        } else if x.is_sign_positive() {
            Self::PositiveInfinity
        } else {
            Self::NegativeInfinity
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct ErrorEvidence {
    pub kind: &'static str,
    pub message: String,
    pub message_truncated: bool,
    /// The observed Error variant contained a structured receipt. This does not
    /// claim an untruncated copy of that receipt was retained in this message.
    pub original_receipt_available: bool,
}
impl ErrorEvidence {
    pub fn bounded(error: &Error) -> Result<Self> {
        let mut value = Self::allocated()?;
        value.assign(error);
        Ok(value)
    }
    fn allocated() -> Result<Self> {
        let mut message = String::new();
        message.try_reserve_exact(1024).map_err(|_| Error::Budget)?;
        Ok(Self {
            kind: "unobserved",
            message,
            message_truncated: false,
            original_receipt_available: false,
        })
    }
    fn assign(&mut self, error: &Error) {
        self.kind = match error {
            Error::InvalidInput(_) => "invalid_input",
            Error::Dimension => "dimension",
            Error::NonFinite => "non_finite",
            Error::NonConverged { .. } => "non_converged",
            Error::Singular => "singular",
            Error::Budget => "budget",
            Error::Unsupported(_) => "unsupported",
            Error::AnalysisFailure { .. } => "analysis_failure",
        };
        self.original_receipt_available = matches!(error, Error::AnalysisFailure { .. });
        self.message.clear();
        let mut writer = LimitedText {
            out: &mut self.message,
            cap: 1024,
            truncated: false,
        };
        let _ = write!(&mut writer, "{error:?}");
        self.message_truncated = writer.truncated;
    }
}
struct LimitedText<'a> {
    out: &'a mut String,
    cap: usize,
    truncated: bool,
}
impl fmt::Write for LimitedText<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let available = self.cap.saturating_sub(self.out.len());
        if s.len() <= available {
            self.out.push_str(s);
            Ok(())
        } else {
            let mut n = available;
            while n > 0 && !s.is_char_boundary(n) {
                n -= 1;
            }
            self.out.push_str(&s[..n]);
            self.truncated = true;
            Err(fmt::Error)
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrialKind {
    Unobserved,
    Accepted,
    InsufficientDecrease,
    NonfiniteResidual,
    ReturnedError,
    WrongDimension,
}
#[derive(Clone, Debug, Serialize)]
pub struct NewtonTrial {
    pub attempted: bool,
    pub damping: Option<DiagnosticNumber>,
    pub norm: Option<DiagnosticNumber>,
    pub kind: TrialKind,
    pub returned_error: ErrorEvidence,
    pub observed_nested_failed_frames: Vec<u64>,
    pub nested_link_overflow: bool,
}
impl NewtonTrial {
    fn allocated() -> Result<Self> {
        let mut ids = Vec::new();
        ids.try_reserve_exact(8).map_err(|_| Error::Budget)?;
        Ok(Self {
            attempted: false,
            damping: None,
            norm: None,
            kind: TrialKind::Unobserved,
            returned_error: ErrorEvidence::allocated()?,
            observed_nested_failed_frames: ids,
            nested_link_overflow: false,
        })
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct NewtonFrame {
    pub id: u64,
    pub parent_frame_id: Option<u64>,
    pub context: NewtonContext,
    pub iteration: Option<usize>,
    pub current_norm: Option<DiagnosticNumber>,
    pub target_norm: Option<DiagnosticNumber>,
    pub state: Vec<DiagnosticNumber>,
    pub residual: Vec<DiagnosticNumber>,
    pub direction: Vec<DiagnosticNumber>,
    pub state_observed: bool,
    pub residual_observed: bool,
    pub direction_observed: bool,
    pub trials: Vec<NewtonTrial>,
    pub attempted_trials: usize,
    pub error: ErrorEvidence,
    pub error_origin: &'static str,
    pub failure_children: Vec<u64>,
    pub failure_link_overflow: bool,
    #[serde(skip)]
    pending_children: Vec<u64>,
    #[serde(skip)]
    pending_overflow: bool,
}
impl NewtonFrame {
    fn allocated(dimension: usize, trials: usize) -> Result<Self> {
        fn numbers(n: usize) -> Result<Vec<DiagnosticNumber>> {
            let mut v = Vec::new();
            v.try_reserve_exact(n).map_err(|_| Error::Budget)?;
            v.resize(n, DiagnosticNumber::Unobserved);
            Ok(v)
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(trials).map_err(|_| Error::Budget)?;
        for _ in 0..trials {
            rows.push(NewtonTrial::allocated()?);
        }
        let mut pending = Vec::new();
        pending.try_reserve_exact(8).map_err(|_| Error::Budget)?;
        let mut failure_children = Vec::new();
        failure_children
            .try_reserve_exact(8)
            .map_err(|_| Error::Budget)?;
        Ok(Self {
            id: 0,
            parent_frame_id: None,
            context: NewtonContext::default(),
            iteration: None,
            current_norm: None,
            target_norm: None,
            state: numbers(dimension)?,
            residual: numbers(dimension)?,
            direction: numbers(dimension)?,
            state_observed: false,
            residual_observed: false,
            direction_observed: false,
            trials: rows,
            attempted_trials: 0,
            error: ErrorEvidence::allocated()?,
            error_origin: "unobserved",
            failure_children,
            failure_link_overflow: false,
            pending_children: pending,
            pending_overflow: false,
        })
    }
    fn reset(&mut self) {
        self.iteration = None;
        self.current_norm = None;
        self.target_norm = None;
        self.state_observed = false;
        self.residual_observed = false;
        self.direction_observed = false;
        self.attempted_trials = 0;
        self.pending_children.clear();
        self.pending_overflow = false;
        self.failure_children.clear();
        self.failure_link_overflow = false;
        self.error_origin = "unobserved";
        self.error.kind = "unobserved";
        self.error.message.clear();
        self.error.message_truncated = false;
        self.error.original_receipt_available = false;
        for v in [&mut self.state, &mut self.residual, &mut self.direction] {
            v.fill(DiagnosticNumber::Unobserved);
        }
        for t in &mut self.trials {
            t.attempted = false;
            t.damping = None;
            t.norm = None;
            t.kind = TrialKind::Unobserved;
            t.returned_error.kind = "unobserved";
            t.returned_error.message.clear();
            t.returned_error.message_truncated = false;
            t.returned_error.original_receipt_available = false;
            t.observed_nested_failed_frames.clear();
            t.nested_link_overflow = false;
        }
    }
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct DiagnosticCounts {
    pub newton_calls: u64,
    pub newton_successes: u64,
    pub newton_failures: u64,
    pub accepted_updates: u64,
    pub residual_trial_errors: u64,
    pub rejected_finite_trials: u64,
    pub frame_evictions: u64,
    pub depth_refusals: u64,
    pub trial_overflows: u64,
    pub contexts_invalid: u64,
}
struct Store {
    pool: Vec<NewtonFrame>,
    active: Vec<NewtonFrame>,
    failed: VecDeque<NewtonFrame>,
    counts: DiagnosticCounts,
    next_id: u64,
    current_context: NewtonContext,
    last_context: NewtonContext,
    complete: bool,
    last_failed_frame_id: Option<u64>,
}
pub struct DiagnosticSession {
    dimension: usize,
    limits: DiagnosticLimits,
    store: RefCell<Store>,
    buffer: RefCell<Vec<u8>>,
    required_scalar_cells: usize,
}
#[derive(Serialize)]
pub struct DiagnosticSnapshot<'a> {
    pub schema: &'static str,
    pub dimension: usize,
    pub limits: &'a DiagnosticLimits,
    pub required_scalar_cells: usize,
    pub complete: bool,
    pub last_observed_context: NewtonContext,
    pub last_failed_frame_id: Option<u64>,
    pub counts: &'a DiagnosticCounts,
    pub recent_failed_frames: &'a VecDeque<NewtonFrame>,
    pub active_frames: &'a Vec<NewtonFrame>,
    pub missing_nested_links: usize,
    pub truncated_error_messages: usize,
    pub coordinate_scope: &'static str,
    pub qualification_claim: bool,
    pub cause_scope: &'static str,
}
impl DiagnosticSession {
    pub fn new(dimension: usize, limits: DiagnosticLimits) -> Result<Self> {
        if dimension == 0
            || dimension > 128
            || limits.maximum_failed_frames == 0
            || limits.maximum_failed_frames > 64
            || limits.maximum_depth == 0
            || limits.maximum_depth > 8
            || limits.maximum_trials == 0
            || limits.maximum_trials > 40
            || limits.maximum_scalar_cells == 0
            || limits.maximum_scalar_cells > 32768
            || limits.maximum_bytes == 0
            || limits.maximum_bytes > MAX_BYTES
        {
            return Err(Error::Budget);
        }
        let total = limits
            .maximum_failed_frames
            .checked_add(limits.maximum_depth)
            .ok_or(Error::Budget)?;
        let cells = dimension
            .checked_mul(3)
            .and_then(|v| v.checked_add(2 * limits.maximum_trials + 5))
            .and_then(|v| v.checked_mul(total))
            .ok_or(Error::Budget)?;
        if cells > limits.maximum_scalar_cells {
            return Err(Error::Budget);
        }
        let mut pool = Vec::new();
        pool.try_reserve_exact(total).map_err(|_| Error::Budget)?;
        for _ in 0..total {
            pool.push(NewtonFrame::allocated(dimension, limits.maximum_trials)?);
        }
        let mut active = Vec::new();
        active
            .try_reserve_exact(limits.maximum_depth)
            .map_err(|_| Error::Budget)?;
        let mut failed = VecDeque::new();
        failed
            .try_reserve(limits.maximum_failed_frames)
            .map_err(|_| Error::Budget)?;
        let mut buffer = Vec::new();
        buffer
            .try_reserve_exact(limits.maximum_bytes)
            .map_err(|_| Error::Budget)?;
        Ok(Self {
            dimension,
            limits,
            store: RefCell::new(Store {
                pool,
                active,
                failed,
                counts: DiagnosticCounts::default(),
                next_id: 0,
                current_context: NewtonContext::default(),
                last_context: NewtonContext::default(),
                complete: true,
                last_failed_frame_id: None,
            }),
            buffer: RefCell::new(buffer),
            required_scalar_cells: cells,
        })
    }
    pub fn dimension(&self) -> usize {
        self.dimension
    }
    pub fn complete(&self) -> bool {
        let s = self.store.borrow();
        let (missing, truncated) = coverage(&s);
        s.complete && s.active.is_empty() && missing == 0 && truncated == 0
    }
    pub fn scope(&self, context: NewtonContext) -> ContextGuard<'_> {
        let mut s = self.store.borrow_mut();
        let previous = s.current_context;
        if [context.period_s, context.time_s, context.step_s]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite())
        {
            s.complete = false;
            s.counts.contexts_invalid += 1;
        } else {
            s.current_context = context;
            s.last_context = context;
        }
        ContextGuard {
            session: self,
            previous,
        }
    }
    pub fn mark(&self, context: NewtonContext) {
        let _ = self.scope(context);
        let mut s = self.store.borrow_mut();
        if [context.period_s, context.time_s, context.step_s]
            .into_iter()
            .flatten()
            .all(|v| v.is_finite())
        {
            s.current_context = context;
            s.last_context = context;
        }
    }
    pub(crate) fn enter(&self, initial: &[f64]) -> FrameGuard<'_> {
        let mut s = self.store.borrow_mut();
        s.counts.newton_calls += 1;
        if initial.len() != self.dimension || s.active.len() >= self.limits.maximum_depth {
            s.complete = false;
            s.counts.depth_refusals += 1;
            return FrameGuard {
                session: self,
                id: None,
                finished: Cell::new(false),
            };
        }
        if s.pool.is_empty()
            && let Some(mut f) = s.failed.pop_front()
        {
            f.reset();
            s.pool.push(f);
            s.counts.frame_evictions += 1;
            s.complete = false;
        }
        let Some(mut frame) = s.pool.pop() else {
            s.complete = false;
            return FrameGuard {
                session: self,
                id: None,
                finished: Cell::new(false),
            };
        };
        frame.reset();
        s.next_id = s.next_id.saturating_add(1);
        frame.id = s.next_id;
        frame.parent_frame_id = s.active.last().map(|f| f.id);
        frame.context = s.current_context;
        copy_numbers(&mut frame.state, initial);
        frame.state_observed = true;
        let id = frame.id;
        s.active.push(frame);
        FrameGuard {
            session: self,
            id: Some(id),
            finished: Cell::new(false),
        }
    }
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>> {
        let s = self.store.borrow();
        let (missing, truncated) = coverage(&s);
        let snapshot = DiagnosticSnapshot {
            schema: "metaclaw.newton-periodic-diagnostics/1",
            dimension: self.dimension,
            limits: &self.limits,
            required_scalar_cells: self.required_scalar_cells,
            complete: s.complete && s.active.is_empty() && missing == 0 && truncated == 0,
            last_observed_context: s.last_context,
            last_failed_frame_id: s.last_failed_frame_id,
            counts: &s.counts,
            recent_failed_frames: &s.failed,
            active_frames: &s.active,
            missing_nested_links: missing,
            truncated_error_messages: truncated,
            coordinate_scope: "exact Newton state and residual coordinates at the callbacks; physical units/scales are supplied by the caller's frozen model/source binding; no units inferred",
            qualification_claim: false,
            cause_scope: "nested failures are observations during the referenced trial, not an inferred device-domain cause; unlinked recent failures are not terminal-cause claims",
        };
        let mut bytes = self.buffer.borrow_mut();
        bytes.clear();
        let mut writer = BoundedBytes {
            out: &mut bytes,
            cap: self.limits.maximum_bytes,
        };
        serde_json::to_writer(&mut writer, &snapshot).map_err(|_| Error::Budget)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(bytes.len())
            .map_err(|_| Error::Budget)?;
        result.extend_from_slice(&bytes);
        Ok(result)
    }
}
fn coverage(s: &Store) -> (usize, usize) {
    let frames = s.failed.iter().chain(&s.active);
    let missing = frames
        .clone()
        .flat_map(|f| {
            f.failure_children.iter().chain(
                f.trials
                    .iter()
                    .take(f.attempted_trials)
                    .flat_map(|t| &t.observed_nested_failed_frames),
            )
        })
        .filter(|id| !s.failed.iter().chain(&s.active).any(|f| f.id == **id))
        .count();
    let truncated = frames
        .map(|f| {
            usize::from(f.error.message_truncated)
                + f.trials
                    .iter()
                    .take(f.attempted_trials)
                    .filter(|t| t.returned_error.message_truncated)
                    .count()
        })
        .sum();
    (missing, truncated)
}
fn copy_numbers(out: &mut [DiagnosticNumber], values: &[f64]) {
    for (to, x) in out.iter_mut().zip(values) {
        *to = (*x).into();
    }
}
pub struct ContextGuard<'a> {
    session: &'a DiagnosticSession,
    previous: NewtonContext,
}
impl Drop for ContextGuard<'_> {
    fn drop(&mut self) {
        self.session.store.borrow_mut().current_context = self.previous;
    }
}
pub(crate) struct FrameGuard<'a> {
    session: &'a DiagnosticSession,
    id: Option<u64>,
    finished: Cell<bool>,
}
impl FrameGuard<'_> {
    pub(crate) fn location(&self, origin: &'static str) {
        self.update(|f| f.error_origin = origin);
    }
    fn update(&self, call: impl FnOnce(&mut NewtonFrame)) {
        if let Some(id) = self.id {
            let mut s = self.session.store.borrow_mut();
            if let Some(f) = s.active.iter_mut().find(|f| f.id == id) {
                call(f);
            }
        }
    }
    pub(crate) fn current(
        &self,
        iteration: usize,
        state: &[f64],
        r: &[f64],
        current: f64,
        target: f64,
    ) {
        self.update(|f| {
            f.iteration = Some(iteration);
            copy_numbers(&mut f.state, state);
            copy_numbers(&mut f.residual, r);
            f.state_observed = true;
            f.residual_observed = true;
            f.current_norm = Some(current.into());
            f.target_norm = Some(target.into());
            f.direction_observed = false;
            f.direction.fill(DiagnosticNumber::Unobserved);
            f.attempted_trials = 0;
            f.pending_children.clear();
            f.pending_overflow = false;
            for t in &mut f.trials {
                t.attempted = false;
                t.damping = None;
                t.norm = None;
                t.kind = TrialKind::Unobserved;
                t.returned_error.kind = "unobserved";
                t.returned_error.message.clear();
                t.returned_error.message_truncated = false;
                t.returned_error.original_receipt_available = false;
                t.observed_nested_failed_frames.clear();
                t.nested_link_overflow = false;
            }
        });
    }
    pub(crate) fn direction(&self, direction: &[f64]) {
        if direction.len() != self.session.dimension {
            self.session.store.borrow_mut().complete = false;
            return;
        }
        self.update(|f| {
            copy_numbers(&mut f.direction, direction);
            f.direction_observed = true;
        });
    }
    pub(crate) fn trial_begin(&self) {
        self.update(|f| {
            f.pending_children.clear();
            f.pending_overflow = false;
        });
    }
    pub(crate) fn trial(
        &self,
        damping: f64,
        norm: Option<f64>,
        kind: TrialKind,
        error: Option<&Error>,
    ) {
        let Some(id) = self.id else {
            return;
        };
        let mut s = self.session.store.borrow_mut();
        if kind == TrialKind::ReturnedError {
            s.counts.residual_trial_errors += 1;
        }
        if kind == TrialKind::InsufficientDecrease {
            s.counts.rejected_finite_trials += 1;
        }
        if kind == TrialKind::Accepted {
            s.counts.accepted_updates += 1;
        }
        let Some(f) = s.active.iter_mut().find(|f| f.id == id) else {
            return;
        };
        if f.attempted_trials >= f.trials.len() {
            s.complete = false;
            s.counts.trial_overflows += 1;
            return;
        }
        let t = &mut f.trials[f.attempted_trials];
        t.attempted = true;
        t.damping = Some(damping.into());
        t.norm = norm.map(Into::into);
        t.kind = kind;
        if let Some(e) = error {
            t.returned_error.assign(e);
        }
        t.observed_nested_failed_frames.clear();
        t.observed_nested_failed_frames
            .extend_from_slice(&f.pending_children);
        t.nested_link_overflow = f.pending_overflow;
        f.attempted_trials += 1;
    }
    pub(crate) fn finish(&self, error: Option<&Error>) {
        if self.finished.replace(true) {
            return;
        }
        let Some(id) = self.id else {
            return;
        };
        let mut s = self.session.store.borrow_mut();
        let Some(position) = s.active.iter().position(|f| f.id == id) else {
            s.complete = false;
            return;
        };
        if position + 1 != s.active.len() {
            s.complete = false;
            return;
        }
        let mut frame = s.active.pop().expect("known frame");
        if let Some(error) = error {
            frame.error.assign(error);
            frame
                .failure_children
                .extend_from_slice(&frame.pending_children);
            frame.failure_link_overflow = frame.pending_overflow;
            s.counts.newton_failures += 1;
            s.last_failed_frame_id = Some(id);
            if s.failed.len() >= self.session.limits.maximum_failed_frames {
                let mut old = s.failed.pop_front().expect("bounded ring");
                old.reset();
                s.pool.push(old);
                s.counts.frame_evictions += 1;
                s.complete = false;
            }
            s.failed.push_back(frame);
            if let Some(parent) = s.active.last_mut() {
                if parent.pending_children.len() < 8 {
                    parent.pending_children.push(id);
                } else {
                    parent.pending_overflow = true;
                    s.complete = false;
                }
            }
        } else {
            s.counts.newton_successes += 1;
            frame.reset();
            s.pool.push(frame);
        }
    }
}
impl Drop for FrameGuard<'_> {
    fn drop(&mut self) {
        if !self.finished.get() {
            self.session.store.borrow_mut().complete = false;
            self.finish(None);
        }
    }
}
struct BoundedBytes<'a> {
    out: &'a mut Vec<u8>,
    cap: usize,
}
impl io::Write for BoundedBytes<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.cap.saturating_sub(self.out.len()) {
            return Err(io::Error::other("diagnostic serialization budget"));
        }
        self.out.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recycled_frame_clears_both_original_receipt_flags_without_equation_calls() {
        let s = DiagnosticSession::new(
            1,
            DiagnosticLimits {
                maximum_failed_frames: 1,
                maximum_depth: 1,
                maximum_trials: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let domain = Error::AnalysisFailure {
            stage: "diagnostic-only old structured error".into(),
            receipt: serde_json::json!({"test_only":true}),
        };
        let first = s.enter(&[0.]);
        first.trial_begin();
        first.trial(1., None, TrialKind::ReturnedError, Some(&domain));
        first.finish(Some(&domain));
        let ordinary = Error::NonConverged {
            stage: "diagnostic-only replacement".into(),
            residual: 1.,
        };
        let second = s.enter(&[0.]);
        second.finish(Some(&ordinary));
        // The second failure evicts the first frame back into the preallocated pool.
        let reused = s.enter(&[1.]);
        reused.trial_begin();
        reused.trial(1., Some(0.), TrialKind::Accepted, None);
        let value: serde_json::Value =
            serde_json::from_slice(&s.snapshot_bytes().unwrap()).unwrap();
        let frame = &value["active_frames"][0];
        assert_eq!(frame["error"]["kind"], "unobserved");
        assert_eq!(frame["error"]["original_receipt_available"], false);
        assert_eq!(frame["trials"][0]["kind"], "accepted");
        assert_eq!(frame["trials"][0]["returned_error"]["kind"], "unobserved");
        assert_eq!(
            frame["trials"][0]["returned_error"]["original_receipt_available"],
            false
        );
        reused.finish(Some(&ordinary));
    }
}
