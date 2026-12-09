//! Versioned local command/reply messages with a closed operation roster.
//!
//! No message field names a module, callable, script or shell command. The
//! invariants on [`Reply`] make it impossible to present an extraction replay
//! as a solve, an unknown outcome as success, or a failure with outputs.
//! Release facts travel inside the reply as a [`CleanupRecord`], so explicit
//! close never infers cleanup from a terminal status.

use metaclaw_contracts::{ApiError, ErrorCode, ExecutionKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

pub const COMMAND_SCHEMA: &str = "metaclaw.hfss.command/1";
pub const REPLY_SCHEMA: &str = "metaclaw.hfss.reply/1";
/// Schema of the release facts bound into a reply payload under [`CLEANUP_KEY`].
pub const CLEANUP_SCHEMA: &str = "metaclaw.hfss.cleanup/1";
pub const CLEANUP_KEY: &str = "cleanup";
/// Small messages only; meshes, fields and exports stay in owned files.
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
const OWNED_TREE: &str = "owned_process_tree_release";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Capabilities,
    Plan,
    Prepare,
    SolveFresh,
    Extract,
    Inspect,
    ClassifyReuse,
    Cancel,
    Close,
}

impl Operation {
    pub const ALL: [Operation; 9] = [
        Operation::Capabilities,
        Operation::Plan,
        Operation::Prepare,
        Operation::SolveFresh,
        Operation::Extract,
        Operation::Inspect,
        Operation::ClassifyReuse,
        Operation::Cancel,
        Operation::Close,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Operation::Capabilities => "capabilities",
            Operation::Plan => "plan",
            Operation::Prepare => "prepare",
            Operation::SolveFresh => "solve_fresh",
            Operation::Extract => "extract",
            Operation::Inspect => "inspect",
            Operation::ClassifyReuse => "classify_reuse",
            Operation::Cancel => "cancel",
            Operation::Close => "close",
        }
    }

    /// The only execution kind a reply to this operation may report.
    pub fn expected_kind(self) -> ExecutionKind {
        match self {
            Operation::Capabilities | Operation::Inspect | Operation::Cancel | Operation::Close => {
                ExecutionKind::SoftwareDiagnostic
            }
            Operation::Plan | Operation::Prepare | Operation::ClassifyReuse => {
                ExecutionKind::PlanOnly
            }
            Operation::SolveFresh => ExecutionKind::FreshSolve,
            Operation::Extract => ExecutionKind::ExtractionOnly,
        }
    }

    pub fn is_native(self) -> bool {
        matches!(self, Operation::SolveFresh | Operation::Extract)
    }

    fn required_bindings(self) -> &'static [&'static str] {
        match self {
            Operation::Capabilities | Operation::Cancel | Operation::Close => &[],
            Operation::Plan
            | Operation::Prepare
            | Operation::Inspect
            | Operation::ClassifyReuse => &["payload_ref"],
            Operation::SolveFresh => &[
                "payload_ref",
                "expected_model_sha256",
                "expected_source_sha256",
                "output_scope_sha256",
            ],
            Operation::Extract => &[
                "payload_ref",
                "expected_source_sha256",
                "output_scope_sha256",
            ],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeStatus {
    NotRun,
    Completed,
    Failed,
    Unknown,
    Cancelled,
}

fn protocol(message: &str) -> ApiError {
    ApiError::new(ErrorCode::ProtocolMismatch, message)
}

pub(crate) fn is_identifier(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'-'))
}

pub(crate) fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

/// A relative POSIX path inside the owned command directory.
pub(crate) fn is_payload_ref(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 512
        && !value.contains('\\')
        && !value.starts_with('/')
        && value.split('/').all(|part| {
            let bytes = part.as_bytes();
            !bytes.is_empty()
                && bytes.len() <= 128
                && bytes[0].is_ascii_alphanumeric()
                && bytes
                    .iter()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
        })
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Command {
    pub schema: String,
    pub request_id: String,
    pub operation_key: String,
    pub operation: Operation,
    pub session_id: String,
    pub expected_model_sha256: Option<String>,
    pub expected_source_sha256: Option<String>,
    pub output_scope_sha256: Option<String>,
    pub payload_ref: Option<String>,
}

impl Command {
    pub fn new(
        operation: Operation,
        request_id: &str,
        operation_key: &str,
        session_id: &str,
    ) -> Self {
        Self {
            schema: COMMAND_SCHEMA.to_string(),
            request_id: request_id.to_string(),
            operation_key: operation_key.to_string(),
            operation,
            session_id: session_id.to_string(),
            expected_model_sha256: None,
            expected_source_sha256: None,
            output_scope_sha256: None,
            payload_ref: None,
        }
    }

    pub fn validate(&self) -> Result<(), ApiError> {
        if self.schema != COMMAND_SCHEMA {
            return Err(protocol("unsupported HFSS command schema"));
        }
        for (name, value) in [
            ("request_id", &self.request_id),
            ("operation_key", &self.operation_key),
            ("session_id", &self.session_id),
        ] {
            if !is_identifier(value) {
                return Err(ApiError::invalid(format!(
                    "{name} must be a bounded identifier"
                )));
            }
        }
        for (name, value) in [
            ("expected_model_sha256", &self.expected_model_sha256),
            ("expected_source_sha256", &self.expected_source_sha256),
            ("output_scope_sha256", &self.output_scope_sha256),
        ] {
            if value.as_deref().is_some_and(|digest| !is_sha256(digest)) {
                return Err(ApiError::invalid(format!(
                    "{name} must be a lowercase SHA-256 digest"
                )));
            }
        }
        if self
            .payload_ref
            .as_deref()
            .is_some_and(|reference| !is_payload_ref(reference))
        {
            return Err(ApiError::invalid(
                "payload_ref must stay inside the owned command directory",
            ));
        }
        let missing: Vec<&str> = self
            .operation
            .required_bindings()
            .iter()
            .copied()
            .filter(|name| self.binding(name).is_none())
            .collect();
        if !missing.is_empty() {
            return Err(ApiError::invalid(format!(
                "{} requires {}",
                self.operation.as_str(),
                missing.join(", ")
            )));
        }
        Ok(())
    }

    fn binding(&self, name: &str) -> Option<&str> {
        match name {
            "payload_ref" => self.payload_ref.as_deref(),
            "expected_model_sha256" => self.expected_model_sha256.as_deref(),
            "expected_source_sha256" => self.expected_source_sha256.as_deref(),
            "output_scope_sha256" => self.output_scope_sha256.as_deref(),
            _ => None,
        }
    }

    /// Identity of the intended command; a transport retry changes only `request_id`.
    pub fn intent(&self) -> Result<Value, ApiError> {
        let mut value = serde_json::to_value(self)?;
        if let Some(map) = value.as_object_mut() {
            map.remove("request_id");
        }
        Ok(value)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRecord {
    pub role: String,
    pub path: String,
    pub sha256: String,
    pub size_bytes: u64,
}

impl ArtifactRecord {
    pub fn validate(&self) -> Result<(), ApiError> {
        if !is_identifier(&self.role)
            || !Path::new(&self.path).is_absolute()
            || !is_sha256(&self.sha256)
        {
            return Err(protocol(
                "artifact record needs a role, absolute path and SHA-256 digest",
            ));
        }
        Ok(())
    }
}

/// Observed release facts of one operation; `None` means "not observed".
///
/// `native_session_release` is the native worker's tested Desktop release
/// receipt. The two Job facts record a private Job observed empty: every owned
/// descendant process is gone, which is not native acknowledgement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupRecord {
    pub schema: String,
    pub native_session_release: Option<bool>,
    pub supervisor_job_release: Option<bool>,
    pub host_job_release: Option<bool>,
}

/// Explicit-close verdict for one terminal reply, derived from its bound facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanupAssessment {
    pub operation: Operation,
    pub native_status: NativeStatus,
    pub cleanup_verified: bool,
    /// `no_native_work`, `unobserved`, `native_session_and_owned_process_tree_release`
    /// or `owned_process_tree_release` (failed, cancelled or unknown execution).
    pub basis: String,
    pub missing: Vec<String>,
    pub failed: Vec<String>,
    pub native_session_release: Option<bool>,
    pub supervisor_job_release: Option<bool>,
    pub host_job_release: Option<bool>,
}

/// One terminal answer to one command.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reply {
    pub schema: String,
    pub request_id: String,
    pub operation: Operation,
    pub execution_kind: ExecutionKind,
    pub native_status: NativeStatus,
    pub run_id: Option<String>,
    pub solve_id: Option<String>,
    pub original_solve_id: Option<String>,
    pub design_readback_sha256: Option<String>,
    pub production_export_role: Option<String>,
    pub artifacts: Vec<ArtifactRecord>,
    pub payload: Option<Value>,
    pub error: Option<ApiError>,
}

impl Reply {
    /// A typed failure for `command`. Unavailable work is never fake success,
    /// and a non-native operation never reports native status.
    pub fn failure(command: &Command, status: NativeStatus, error: ApiError) -> Self {
        let status = if command.operation.is_native() {
            status
        } else {
            NativeStatus::NotRun
        };
        let code = match status {
            NativeStatus::Unknown => ErrorCode::UnknownCompletion,
            NativeStatus::Cancelled => ErrorCode::Cancelled,
            _ => error.code,
        };
        Self {
            schema: REPLY_SCHEMA.to_string(),
            request_id: command.request_id.clone(),
            operation: command.operation,
            execution_kind: command.operation.expected_kind(),
            native_status: status,
            run_id: None,
            solve_id: None,
            original_solve_id: None,
            design_readback_sha256: None,
            production_export_role: None,
            artifacts: Vec::new(),
            payload: None,
            error: Some(ApiError::new(code, error.message)),
        }
    }

    pub fn succeeded(&self) -> bool {
        self.error.is_none()
    }

    pub fn answers(&self, command: &Command) -> bool {
        self.request_id == command.request_id && self.operation == command.operation
    }

    /// This recorded terminal reply addressed to a retry of the same intent.
    /// Run, solve, original-solve and artifact ownership are unchanged; the
    /// payload records that the retry itself performed no native work.
    pub fn answering(&self, command: &Command) -> Result<Reply, ApiError> {
        if command.request_id == self.request_id {
            return Ok(self.clone());
        }
        if command.operation != self.operation {
            return Err(protocol("retry names another operation"));
        }
        let mut payload = match &self.payload {
            Some(Value::Object(map)) => map.clone(),
            None => serde_json::Map::new(),
            Some(_) => return Err(protocol("reply payload must be an object")),
        };
        payload.insert(
            "idempotent_replay".to_string(),
            serde_json::json!({"original_request_id": self.request_id, "native_work_performed": false}),
        );
        let mut reply = self.clone();
        reply.request_id = command.request_id.clone();
        reply.payload = Some(Value::Object(payload));
        reply.validate()?;
        Ok(reply)
    }

    /// The release facts bound into this reply, if any.
    pub fn cleanup_record(&self) -> Result<Option<CleanupRecord>, ApiError> {
        match cleanup_value(self.payload.as_ref()) {
            None => Ok(None),
            Some(value) => {
                let record: CleanupRecord = serde_json::from_value(value.clone())?;
                if record.schema != CLEANUP_SCHEMA {
                    return Err(protocol("reply cleanup facts differ from their schema"));
                }
                Ok(Some(record))
            }
        }
    }

    /// Explicit-close verdict from the release facts bound into this reply.
    ///
    /// A terminal or completed status never verifies cleanup by itself, and a
    /// reply without native work owns no native resources. A completed native
    /// run needs its native session release and an empty owned process tree.
    /// After failed, cancelled or unknown execution an empty private Job proves
    /// the owned process tree gone; that basis is reported as such, never as
    /// native acknowledgement.
    pub fn cleanup_assessment(&self) -> CleanupAssessment {
        let record = self.cleanup_record().ok().flatten();
        let (native, supervisor, host) = match &record {
            Some(record) => (
                record.native_session_release,
                record.supervisor_job_release,
                record.host_job_release,
            ),
            None => (None, None, None),
        };
        let tree = supervisor == Some(true) || host == Some(true);
        let native_work = self.operation.is_native() && self.native_status != NativeStatus::NotRun;
        let (basis, missing) = if !native_work {
            ("no_native_work", Vec::new())
        } else if record.is_none() {
            ("unobserved", vec!["cleanup_evidence"])
        } else if self.native_status == NativeStatus::Completed {
            let mut missing = Vec::new();
            if native != Some(true) {
                missing.push("native_session_release");
            }
            if !tree {
                missing.push(OWNED_TREE);
            }
            ("native_session_and_owned_process_tree_release", missing)
        } else if tree {
            (OWNED_TREE, Vec::new())
        } else {
            (OWNED_TREE, vec![OWNED_TREE])
        };
        let mut failed = Vec::new();
        for (name, value) in [
            ("native_session_release", native),
            ("supervisor_job_release", supervisor),
            ("host_job_release", host),
        ] {
            if value == Some(false) {
                failed.push(name);
            }
        }
        // A failed native release blocks unless an empty Job proved the owned
        // process tree gone after failed, cancelled or unknown execution.
        let excused = basis == OWNED_TREE && tree;
        let blocking = failed
            .iter()
            .any(|name| *name != "native_session_release" || !excused);
        CleanupAssessment {
            operation: self.operation,
            native_status: self.native_status,
            cleanup_verified: missing.is_empty() && !blocking,
            basis: basis.to_string(),
            missing: missing.into_iter().map(String::from).collect(),
            failed: failed.into_iter().map(String::from).collect(),
            native_session_release: native,
            supervisor_job_release: supervisor,
            host_job_release: host,
        }
    }

    pub fn validate(&self) -> Result<(), ApiError> {
        if self.schema != REPLY_SCHEMA {
            return Err(protocol("unsupported HFSS reply schema"));
        }
        if !is_identifier(&self.request_id) {
            return Err(protocol("reply request_id is not a bounded identifier"));
        }
        for value in [
            &self.run_id,
            &self.solve_id,
            &self.original_solve_id,
            &self.production_export_role,
        ]
        .into_iter()
        .flatten()
        {
            if !is_identifier(value) {
                return Err(protocol("reply identifiers must be bounded"));
            }
        }
        if self
            .design_readback_sha256
            .as_deref()
            .is_some_and(|digest| !is_sha256(digest))
        {
            return Err(protocol("design readback must be a SHA-256 digest"));
        }
        let mut roles = Vec::with_capacity(self.artifacts.len());
        for artifact in &self.artifacts {
            artifact.validate()?;
            roles.push(artifact.role.as_str());
        }
        let count = roles.len();
        roles.sort_unstable();
        roles.dedup();
        if roles.len() != count {
            return Err(ApiError::new(
                ErrorCode::OwnershipMismatch,
                "reply repeats a production role",
            ));
        }
        if self
            .production_export_role
            .as_deref()
            .is_some_and(|role| !roles.contains(&role))
        {
            return Err(protocol(
                "designated production role is not among reply artifacts",
            ));
        }
        if self.execution_kind != self.operation.expected_kind() {
            return Err(protocol("execution kind is not valid for this operation"));
        }
        if self
            .payload
            .as_ref()
            .is_some_and(|payload| !payload.is_object())
        {
            return Err(protocol("reply payload must be an object"));
        }
        self.cleanup_record()?;
        let native = matches!(
            self.execution_kind,
            ExecutionKind::FreshSolve | ExecutionKind::ExtractionOnly
        );
        if !native
            && (self.native_status != NativeStatus::NotRun
                || !self.artifacts.is_empty()
                || self.solve_id.is_some()
                || self.original_solve_id.is_some())
        {
            return Err(protocol("non-native operations cannot report native work"));
        }
        match self.native_status {
            NativeStatus::Completed => {
                if self.error.is_some() {
                    return Err(protocol("completed replies cannot carry an error"));
                }
                let run = self
                    .run_id
                    .as_deref()
                    .ok_or_else(|| protocol("completed native replies bind their run"))?;
                if self.execution_kind == ExecutionKind::FreshSolve {
                    if self.solve_id.as_deref() != Some(run) || self.original_solve_id.is_some() {
                        return Err(protocol(
                            "a fresh solve binds exactly its new run as solve_id",
                        ));
                    }
                } else if self.solve_id.is_some()
                    || self.original_solve_id.is_none()
                    || self.original_solve_id.as_deref() == Some(run)
                {
                    return Err(protocol(
                        "extraction links its original solve and never carries a solve_id",
                    ));
                }
            }
            NativeStatus::NotRun => {
                if self.solve_id.is_some()
                    || self.original_solve_id.is_some()
                    || !self.artifacts.is_empty()
                {
                    return Err(protocol(
                        "a reply without native work cannot bind solves or artifacts",
                    ));
                }
                if native && self.error.is_none() {
                    return Err(protocol(
                        "a native operation that did not run must report its error",
                    ));
                }
            }
            status => {
                let expected = match status {
                    NativeStatus::Unknown => Some(ErrorCode::UnknownCompletion),
                    NativeStatus::Cancelled => Some(ErrorCode::Cancelled),
                    _ => None,
                };
                let consistent = self
                    .error
                    .as_ref()
                    .is_some_and(|error| expected.is_none_or(|code| error.code == code));
                if !consistent || self.solve_id.is_some() || !self.artifacts.is_empty() {
                    return Err(protocol(
                        "an unfinished native reply carries its error and no admitted outputs",
                    ));
                }
            }
        }
        Ok(())
    }
}

fn cleanup_value(payload: Option<&Value>) -> Option<&Value> {
    payload?.get(CLEANUP_KEY)
}

pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, ApiError> {
    let raw = serde_json::to_vec(value)?;
    if raw.len() > MAX_MESSAGE_BYTES {
        return Err(ApiError::invalid(
            "HFSS message exceeds 1 MiB; reference owned artifact files instead",
        ));
    }
    Ok(raw)
}

pub fn decode_command(raw: &[u8]) -> Result<Command, ApiError> {
    if raw.len() > MAX_MESSAGE_BYTES {
        return Err(protocol("HFSS command exceeds its byte bound"));
    }
    let command: Command = serde_json::from_slice(raw)?;
    command.validate()?;
    Ok(command)
}

pub fn decode_reply(raw: &[u8], command: Option<&Command>) -> Result<Reply, ApiError> {
    if raw.len() > MAX_MESSAGE_BYTES {
        return Err(protocol("HFSS reply exceeds its byte bound"));
    }
    let reply: Reply = serde_json::from_slice(raw)?;
    reply.validate()?;
    if command.is_some_and(|command| !reply.answers(command)) {
        return Err(protocol("reply does not answer this command"));
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve() -> Command {
        let mut command = Command::new(
            Operation::SolveFresh,
            "request-1",
            "operation-1",
            "session-1",
        );
        command.expected_model_sha256 = Some("a".repeat(64));
        command.expected_source_sha256 = Some("b".repeat(64));
        command.output_scope_sha256 = Some("c".repeat(64));
        command.payload_ref = Some("payload.json".to_string());
        command
    }

    fn artifact() -> ArtifactRecord {
        ArtifactRecord {
            role: "production_complex_rf".to_string(),
            path: std::env::temp_dir()
                .join("exports")
                .join("antenna-complex-rf.yaml")
                .to_string_lossy()
                .into_owned(),
            sha256: "d".repeat(64),
            size_bytes: 10,
        }
    }

    fn fresh(command: &Command) -> Reply {
        Reply {
            schema: REPLY_SCHEMA.to_string(),
            request_id: command.request_id.clone(),
            operation: command.operation,
            execution_kind: ExecutionKind::FreshSolve,
            native_status: NativeStatus::Completed,
            run_id: Some("design-new".to_string()),
            solve_id: Some("design-new".to_string()),
            original_solve_id: None,
            design_readback_sha256: None,
            production_export_role: Some("production_complex_rf".to_string()),
            artifacts: vec![artifact()],
            payload: None,
            error: None,
        }
    }

    /// Software-fixture release facts; they describe no actual native run.
    fn with_facts(mut reply: Reply, facts: [Option<bool>; 3]) -> Reply {
        let [native, supervisor, host] = facts;
        reply.payload = Some(serde_json::json!({"cleanup": {"schema": CLEANUP_SCHEMA,
            "native_session_release": native, "supervisor_job_release": supervisor,
            "host_job_release": host}}));
        reply
    }

    #[test]
    fn roster_is_closed_and_matches_python_names() {
        for operation in Operation::ALL {
            assert_eq!(
                serde_json::to_string(&operation).unwrap(),
                format!("\"{}\"", operation.as_str())
            );
        }
        for unknown in ["\"eval\"", "\"import\"", "\"shell\"", "\"cached_solve\""] {
            assert!(serde_json::from_str::<Operation>(unknown).is_err());
        }
    }

    #[test]
    fn native_commands_bind_digests_and_payload() {
        let command = solve();
        command.validate().unwrap();
        assert_eq!(decode_command(&encode(&command).unwrap()).unwrap(), command);
        let mut missing = command.clone();
        missing.output_scope_sha256 = None;
        assert_eq!(
            missing.validate().unwrap_err().code,
            ErrorCode::InvalidInput
        );
        let mut bad = command.clone();
        bad.expected_source_sha256 = Some("ABC".to_string());
        assert!(bad.validate().is_err());
        let mut retry = command.clone();
        retry.request_id = "request-retry".to_string();
        assert_eq!(retry.intent().unwrap(), command.intent().unwrap());
    }

    #[test]
    fn payload_reference_stays_inside_the_command_directory() {
        for reference in ["payload.json", "nested/solve_fresh-payload.json"] {
            assert!(is_payload_ref(reference), "{reference}");
        }
        for reference in [
            "",
            "../x.json",
            "/x.json",
            "C:/x.json",
            "a\\b.json",
            "a//b.json",
            "a/",
            ".hidden",
        ] {
            assert!(!is_payload_ref(reference), "{reference}");
        }
    }

    #[test]
    fn decoding_rejects_extra_fields_duplicates_and_nonfinite_tokens() {
        let mut value = serde_json::to_value(solve()).unwrap();
        value["module"] = Value::from("os");
        assert!(decode_command(&serde_json::to_vec(&value).unwrap()).is_err());
        assert!(decode_command(br#"{"schema":"metaclaw.hfss.command/1","schema":"x"}"#).is_err());
        assert!(serde_json::from_slice::<Value>(br#"{"a":NaN}"#).is_err());
    }

    #[test]
    fn replies_cannot_promote_replays_failures_or_unknown_outcomes() {
        let command = solve();
        let reply = fresh(&command);
        reply.validate().unwrap();
        assert_eq!(
            decode_reply(&encode(&reply).unwrap(), Some(&command)).unwrap(),
            reply
        );
        let mut moved = reply.clone();
        moved.solve_id = Some("design-other".to_string());
        assert!(moved.validate().is_err());
        let mut relabelled = reply.clone();
        relabelled.execution_kind = ExecutionKind::ExtractionOnly;
        assert!(relabelled.validate().is_err());
        let unknown = Reply::failure(
            &command,
            NativeStatus::Unknown,
            ApiError::new(ErrorCode::NativeFailure, "lost"),
        );
        unknown.validate().unwrap();
        assert_eq!(
            unknown.error.as_ref().unwrap().code,
            ErrorCode::UnknownCompletion
        );
        let mut promoted = unknown.clone();
        promoted.error = None;
        assert!(promoted.validate().is_err());
        let mut outputs = unknown.clone();
        outputs.artifacts = vec![artifact()];
        assert!(outputs.validate().is_err());
        let other = Command::new(
            Operation::SolveFresh,
            "request-2",
            "operation-1",
            "session-1",
        );
        assert!(decode_reply(&encode(&reply).unwrap(), Some(&other)).is_err());
    }

    #[test]
    fn extraction_is_linked_to_its_original_solve() {
        let mut command = Command::new(Operation::Extract, "request-3", "operation-3", "session-1");
        command.expected_source_sha256 = Some("b".repeat(64));
        command.output_scope_sha256 = Some("c".repeat(64));
        command.payload_ref = Some("payload.json".to_string());
        command.validate().unwrap();
        let mut reply = fresh(&command);
        reply.execution_kind = ExecutionKind::ExtractionOnly;
        reply.run_id = Some("design-extract".to_string());
        reply.solve_id = None;
        reply.original_solve_id = Some("design-original".to_string());
        reply.validate().unwrap();
        let mut solved = reply.clone();
        solved.solve_id = Some("design-extract".to_string());
        assert!(solved.validate().is_err());
        let mut orphan = reply.clone();
        orphan.original_solve_id = None;
        assert!(orphan.validate().is_err());
    }

    #[test]
    fn retry_reply_answers_the_retry_and_keeps_ownership() {
        let command = solve();
        let reply = with_facts(fresh(&command), [Some(true), Some(true), None]);
        let mut retry = command.clone();
        retry.request_id = "request-retry".to_string();
        let answered = reply.answering(&retry).unwrap();
        assert_eq!(
            decode_reply(&encode(&answered).unwrap(), Some(&retry)).unwrap(),
            answered
        );
        assert_eq!(
            (answered.run_id.clone(), answered.solve_id.clone()),
            (reply.run_id.clone(), reply.solve_id.clone())
        );
        assert_eq!(answered.artifacts, reply.artifacts);
        // The retry carries the original release facts; it adds none of its own.
        assert_eq!(
            answered.cleanup_record().unwrap(),
            reply.cleanup_record().unwrap()
        );
        let replay = &answered.payload.as_ref().unwrap()["idempotent_replay"];
        assert_eq!(replay["original_request_id"], "request-1");
        assert_eq!(replay["native_work_performed"], false);
        assert_eq!(reply.answering(&command).unwrap(), reply);
        let mut other = retry.clone();
        other.operation = Operation::Extract;
        assert!(reply.answering(&other).is_err());
    }

    #[test]
    fn non_native_operations_report_no_native_work() {
        let mut plan = Command::new(Operation::Plan, "request-4", "operation-4", "session-1");
        plan.payload_ref = Some("payload.json".to_string());
        let failure = Reply::failure(&plan, NativeStatus::Unknown, ApiError::invalid("bad plan"));
        assert_eq!(failure.native_status, NativeStatus::NotRun);
        failure.validate().unwrap();
        let mut native = failure.clone();
        native.native_status = NativeStatus::Completed;
        native.error = None;
        assert!(native.validate().is_err());
    }

    #[test]
    fn completion_is_never_cleanup_evidence() {
        let completed = fresh(&solve());
        let verdict = completed.cleanup_assessment();
        assert!(!verdict.cleanup_verified);
        assert_eq!(verdict.missing, vec!["cleanup_evidence".to_string()]);
        let released = with_facts(completed.clone(), [Some(true), Some(true), None]);
        released.validate().unwrap();
        let verdict = released.cleanup_assessment();
        assert!(verdict.cleanup_verified);
        assert_eq!(
            verdict.basis,
            "native_session_and_owned_process_tree_release"
        );
        let unacknowledged = with_facts(completed.clone(), [None, Some(true), Some(true)]);
        assert_eq!(
            unacknowledged.cleanup_assessment().missing,
            vec!["native_session_release".to_string()]
        );
        let leaked = with_facts(completed, [Some(true), Some(false), Some(true)]);
        let verdict = leaked.cleanup_assessment();
        assert!(!verdict.cleanup_verified);
        assert_eq!(verdict.failed, vec!["supervisor_job_release".to_string()]);
    }

    #[test]
    fn failed_execution_may_rely_on_job_release_without_native_acknowledgement() {
        let failed = Reply::failure(
            &solve(),
            NativeStatus::Failed,
            ApiError::new(ErrorCode::NativeFailure, "solve failed"),
        );
        let job_only = with_facts(failed.clone(), [Some(false), Some(true), None]);
        let verdict = job_only.cleanup_assessment();
        assert!(verdict.cleanup_verified);
        assert_eq!(verdict.basis, OWNED_TREE);
        assert_eq!(verdict.native_session_release, Some(false));
        assert_eq!(verdict.failed, vec!["native_session_release".to_string()]);
        let unobserved = with_facts(failed, [Some(true), None, None]);
        assert!(!unobserved.cleanup_assessment().cleanup_verified);
    }

    #[test]
    fn work_free_replies_own_no_native_resources() {
        let mut plan = Command::new(Operation::Plan, "request-5", "operation-5", "session-1");
        plan.payload_ref = Some("payload.json".to_string());
        let reply = Reply::failure(&plan, NativeStatus::NotRun, ApiError::invalid("bad plan"));
        assert!(reply.cleanup_assessment().cleanup_verified);
        let not_run = Reply::failure(&solve(), NativeStatus::NotRun, ApiError::invalid("refused"));
        let verdict = not_run.cleanup_assessment();
        assert!(verdict.cleanup_verified && verdict.basis == "no_native_work");
        let unreleased = with_facts(not_run, [None, None, Some(false)]);
        assert!(!unreleased.cleanup_assessment().cleanup_verified);
    }

    #[test]
    fn malformed_cleanup_facts_are_refused() {
        let mut reply = fresh(&solve());
        for facts in [
            serde_json::json!({"schema": "other", "native_session_release": true}),
            serde_json::json!({"schema": CLEANUP_SCHEMA, "native_session_release": "yes"}),
            serde_json::json!({"schema": CLEANUP_SCHEMA, "module": "os"}),
        ] {
            reply.payload = Some(serde_json::json!({ "cleanup": facts }));
            assert!(reply.validate().is_err());
        }
    }
}
