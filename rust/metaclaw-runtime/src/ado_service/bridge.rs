//! Discovery's only numerical boundary. Implementations forward to the existing
//! workspace owner; they must not create another worker or make self-HTTP calls.
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Admission {
    /// Complete admitted forward count, including every constant-loss frequency.
    pub native_forwards: u32,
    pub admission: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeHandle {
    pub job_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum NativeState {
    Running {
        progress: Value,
    },
    /// Exact durable owning job, including input and native receipt. Completion
    /// alone does not confer result/field or scientific admission on the runner.
    Completed {
        job: Value,
    },
    /// Terminal failure with the durable owning job (never a transport failure).
    Failed {
        job: Value,
        detail: String,
    },
    Unknown {
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum Reconciliation {
    /// Positive durable evidence that this exact request never reached dispatch.
    NeverStarted,
    Running {
        handle: NativeHandle,
    },
    Completed {
        handle: NativeHandle,
        job: Value,
    },
    Failed {
        handle: NativeHandle,
        job: Value,
        detail: String,
    },
    Unknown {
        detail: String,
    },
}

/// Called from the owned discovery/controller thread, never the HTTP thread.
/// Every method must have a bounded wait and must remain responsive when the
/// numerical owner is closing. Errors after submit are uncertain, never proof
/// of non-dispatch. The request-id/input/job binding is durably written by the
/// bridge owner BEFORE numerical dispatch. A reused id with different input
/// must refuse; a reused exact input must return its original job.
pub trait EvaluationBridge: Send {
    fn admit(&mut self, input: &Value) -> Result<Admission>;
    fn submit(
        &mut self,
        request_id: &str,
        input: &Value,
        timeout_seconds: f64,
    ) -> Result<NativeHandle>;
    fn read(&mut self, handle: &NativeHandle) -> Result<NativeState>;
    /// Requests cancellation; this return does not assert completion or cleanup.
    fn cancel(&mut self, handle: &NativeHandle) -> Result<()>;
    fn reconcile(&mut self, request_id: &str, input: &Value) -> Result<Reconciliation>;
}
