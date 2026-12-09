//! Charge-before-dispatch event reducer. The caller owns exclusive durable storage.
//! A failed save returns no dispatch and leaves memory unchanged. Unknown work is
//! retained for manual reconciliation; neither process downtime nor retries hide cost.
use crate::{Result, identifier};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Budget {
    pub max_design_evaluations: u32,
    pub max_native_forwards: u32,
    pub max_model_calls: u32,
    pub max_active_seconds: f64,
    pub verification_designs: u32,
    pub verification_native_forwards: u32,
    pub verification_reserve_seconds: f64,
    pub evaluation_timeout_seconds: f64,
    pub verification_timeout_seconds: f64,
    pub model_timeout_seconds: f64,
}
impl Budget {
    pub fn validate(&self) -> Result<()> {
        if !(1..=4096).contains(&self.max_design_evaluations)
            || !(1..=16_777_216).contains(&self.max_native_forwards)
            || self.max_model_calls > 16384
            || self.verification_designs >= self.max_design_evaluations
            || self.verification_native_forwards >= self.max_native_forwards
            || !self.max_active_seconds.is_finite()
            || !(1.0..=2_592_000.0).contains(&self.max_active_seconds)
            || !self.verification_reserve_seconds.is_finite()
            || !(0.0..=self.max_active_seconds).contains(&self.verification_reserve_seconds)
            || [
                self.evaluation_timeout_seconds,
                self.verification_timeout_seconds,
                self.model_timeout_seconds,
            ]
            .iter()
            .any(|x| !x.is_finite() || !(1.0..=86400.0).contains(x))
            || (self.verification_designs == 0) != (self.verification_native_forwards == 0)
        {
            return Err("Invalid bounded discovery budget or verification reserve".into());
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Evaluation,
    Verification,
    Model,
    ModelWarm,
}
impl Kind {
    fn is_model(self) -> bool {
        matches!(self, Self::Model | Self::ModelWarm)
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Operation {
    pub kind: Kind,
    pub request_id: String,
    /// Exact immutable adapter request, including candidate, scene, settings and source.
    pub payload: Value,
    /// Admitted upper bound; a constant-loss sweep charges every frequency forward.
    pub native_forwards: u32,
    pub timeout_seconds: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub operation: Operation,
    pub redispatches: u8,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ready,
    Waiting,
    ManualReconciliation,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub revision: u64,
    pub status: Status,
    pub design_evaluations: u32,
    pub native_forwards: u32,
    pub model_calls: u32,
    pub charged_seconds: f64,
    pub overhead_seconds: f64,
    pub pending: Option<Pending>,
    pub request_ids: BTreeSet<String>,
}
impl Default for State {
    fn default() -> Self {
        Self {
            revision: 0,
            status: Status::Ready,
            design_evaluations: 0,
            native_forwards: 0,
            model_calls: 0,
            charged_seconds: 0.0,
            overhead_seconds: 0.0,
            pending: None,
            request_ids: BTreeSet::new(),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Change {
    Charge {
        operation: Operation,
    },
    Complete {
        request_id: String,
        reported_seconds: f64,
        observed_seconds: f64,
        actual_native_forwards: u32,
    },
    Running {
        request_id: String,
    },
    Unknown {
        request_id: String,
    },
    NeverStarted {
        request_id: String,
    },
    /// Explicit external evidence settles a failed native owner. This neither
    /// refunds the conservatively charged timeout/forwards nor permits replay.
    SettleFailed {
        request_id: String,
        evidence_id: String,
    },
    Overhead {
        seconds: f64,
    },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Event {
    pub expected_revision: u64,
    pub change: Change,
}
impl State {
    pub fn active_seconds(&self) -> f64 {
        self.charged_seconds + self.overhead_seconds
    }
    pub fn plan(
        &self,
        budget: &Budget,
        kind: Kind,
        id: String,
        payload: Value,
        native_forwards: u32,
    ) -> Result<Event> {
        budget.validate()?;
        if self.pending.is_some() || self.status != Status::Ready {
            return Err(
                "Resolve the exact pending request before dispatching another operation".into(),
            );
        }
        if !identifier(&id)
            || self.request_ids.contains(&id)
            || !payload.is_object()
            || serde_json::to_vec(&payload)
                .map_err(|e| e.to_string())?
                .len()
                > 4 * 1024 * 1024
        {
            return Err("A unique bounded request ID and exact object payload of at most 4 MiB are required".into());
        }
        let verification = kind == Kind::Verification;
        let timeout = if verification {
            budget.verification_timeout_seconds
        } else if kind.is_model() {
            budget.model_timeout_seconds
        } else {
            budget.evaluation_timeout_seconds
        };
        let allowance = budget.max_active_seconds
            - self.active_seconds()
            - if verification {
                0.0
            } else {
                budget.verification_reserve_seconds
            };
        let timeout = timeout.min(allowance).floor();
        if timeout < 1.0 {
            return Err("Active-time allowance is exhausted after the verification reserve".into());
        }
        if kind.is_model() {
            if native_forwards != 0 || self.model_calls >= budget.max_model_calls {
                return Err("Model allowance exhausted, or a model request incorrectly declares numerical work".into());
            }
        } else {
            let designs = budget.max_design_evaluations
                - if verification {
                    0
                } else {
                    budget.verification_designs
                };
            let forwards = budget.max_native_forwards
                - if verification {
                    0
                } else {
                    budget.verification_native_forwards
                };
            if native_forwards == 0
                || self.design_evaluations >= designs
                || native_forwards > forwards.saturating_sub(self.native_forwards)
            {
                return Err("Design or native-forward allowance is exhausted after the verification reserve".into());
            }
        }
        Ok(Event {
            expected_revision: self.revision,
            change: Change::Charge {
                operation: Operation {
                    kind,
                    request_id: id,
                    payload,
                    native_forwards,
                    timeout_seconds: timeout,
                },
            },
        })
    }
    pub fn fold(&self, budget: &Budget, event: &Event) -> Result<(Self, Option<Operation>)> {
        budget.validate()?;
        if event.expected_revision != self.revision {
            return Err("Stale discovery revision; no event or dispatch accepted".into());
        }
        let mut next = self.clone();
        next.revision = next
            .revision
            .checked_add(1)
            .ok_or("Discovery revision exhausted")?;
        let mut dispatch = None;
        match &event.change {
            Change::Charge { operation } => {
                let expected = self.plan(
                    budget,
                    operation.kind,
                    operation.request_id.clone(),
                    operation.payload.clone(),
                    operation.native_forwards,
                )?;
                if &expected != event {
                    return Err("Charged operation differs from its admitted budget plan".into());
                }
                if operation.kind.is_model() {
                    next.model_calls += 1;
                } else {
                    next.design_evaluations += 1;
                    next.native_forwards += operation.native_forwards;
                }
                next.request_ids.insert(operation.request_id.clone());
                next.pending = Some(Pending {
                    operation: operation.clone(),
                    redispatches: 0,
                });
                dispatch = Some(operation.clone());
            }
            Change::SettleFailed { request_id, evidence_id } => {
                let pending = self.pending.as_ref().ok_or("No failed native owner to settle")?;
                if self.status != Status::ManualReconciliation
                    || pending.operation.kind.is_model()
                    || request_id != &pending.operation.request_id
                    || !identifier(evidence_id)
                {
                    return Err("Explicit settlement requires the exact unknown native request and immutable evidence identity".into());
                }
                next.pending = None;
                next.status = Status::Ready;
            }
            Change::Overhead { seconds } => {
                if self.pending.is_some()
                    || !seconds.is_finite()
                    || *seconds < 0.0
                    || !(*seconds + next.overhead_seconds).is_finite()
                {
                    return Err("Only finite observed time outside pending operations may be charged as overhead".into());
                }
                next.overhead_seconds += seconds;
            }
            change => {
                let pending = next
                    .pending
                    .as_mut()
                    .ok_or("No pending request to reconcile")?;
                let id = match change {
                    Change::Complete { request_id, .. }
                    | Change::Running { request_id }
                    | Change::Unknown { request_id }
                    | Change::NeverStarted { request_id } => request_id,
                    _ => unreachable!(),
                };
                if id != &pending.operation.request_id {
                    return Err("Reconciliation belongs to another exact request".into());
                }
                if self.status == Status::ManualReconciliation {
                    return Err("Unknown completion requires explicit external reconciliation; automatic continuation is refused".into());
                }
                match change {
                    Change::Complete {
                        reported_seconds,
                        observed_seconds,
                        actual_native_forwards,
                        ..
                    } => {
                        if [reported_seconds, observed_seconds]
                            .iter()
                            .any(|s| !s.is_finite() || **s < 0.0)
                            || *actual_native_forwards > 16_777_216
                            || (pending.operation.kind.is_model() && *actual_native_forwards != 0)
                        {
                            return Err(
                                "Invalid completion cost; pending ownership retained".into()
                            );
                        }
                        let charge = reported_seconds.max(*observed_seconds);
                        if !(next.charged_seconds + charge).is_finite() {
                            return Err("Completion cost overflow".into());
                        }
                        next.charged_seconds += charge;
                        // Failed attempts and upper bounds are never refunded; overspend remains charged.
                        next.native_forwards = next
                            .native_forwards
                            .checked_add(
                                actual_native_forwards
                                    .saturating_sub(pending.operation.native_forwards),
                            )
                            .ok_or("Native counter overflow")?;
                        next.pending = None;
                        next.status = Status::Ready;
                    }
                    Change::Running { .. } => next.status = Status::Waiting,
                    Change::Unknown { .. } => {
                        next.charged_seconds += pending.operation.timeout_seconds;
                        if pending.operation.kind.is_model() {
                            // An unanswered model attempt has no native solve to
                            // reconcile. Charge its whole deadline and record loss;
                            // a new call needs a new charged request identity.
                            next.pending = None;
                            next.status = Status::Ready;
                        } else {
                            next.status = Status::ManualReconciliation;
                        }
                    }
                    Change::NeverStarted { .. } => {
                        if pending.operation.kind.is_model() {
                            return Err("Interrupted model requests are charged, never redispatched as the same attempt".into());
                        }
                        if pending.redispatches >= 1 {
                            return Err("Exact request was already redispatched once; ownership retained for review".into());
                        }
                        let allowance = budget.max_active_seconds
                            - self.active_seconds()
                            - if pending.operation.kind == Kind::Verification {
                                0.0
                            } else {
                                budget.verification_reserve_seconds
                            };
                        // Preserve the exact payload and ID; only the transport deadline may shrink.
                        pending.operation.timeout_seconds =
                            pending.operation.timeout_seconds.min(allowance).floor();
                        if pending.operation.timeout_seconds < 1.0 {
                            return Err(
                                "No active-time allowance remains for a proven never-started retry"
                                    .into(),
                            );
                        }
                        pending.redispatches += 1;
                        next.status = Status::Ready;
                        dispatch = Some(pending.operation.clone());
                    }
                    _ => unreachable!(),
                }
            }
        }
        Ok((next, dispatch))
    }
    /// Save callback must atomically append the event/checkpoint while holding the
    /// runtime's exclusive owner lock. Only its successful return authorizes dispatch.
    pub fn commit(
        &mut self,
        budget: &Budget,
        event: &Event,
        save: impl FnOnce(&Event, &State) -> Result<()>,
    ) -> Result<Option<Operation>> {
        let (next, dispatch) = self.fold(budget, event)?;
        save(event, &next)?;
        *self = next;
        Ok(dispatch)
    }
}
