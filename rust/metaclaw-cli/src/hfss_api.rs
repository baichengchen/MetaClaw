//! Explicit HFSS API adoption. Schema 1 retains Python compatibility; schema 2
//! selects the one-shot Rust native worker; schema 3 selects the shared durable
//! native HfssClient. No route performs automatic cross-backend fallback.
use metaclaw_contracts::{ApiError, Seconds};
use metaclaw_hfss::{HfssClient, Reply, SessionClose, WorkerConfig};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};

const REQUEST_SCHEMA: &str = "metaclaw.hfss.cli-request/1";
const MAX_FILE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    schema: String,
    python: PathBuf,
    python_root: PathBuf,
    session_root: PathBuf,
    operation: ReadOnlyOperation,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum ReadOnlyOperation {
    Capabilities {},
    Plan {
        simir_file: PathBuf,
        timeout_s: Seconds,
    },
    Inspect {
        run_root: PathBuf,
    },
}

#[derive(Debug, Serialize)]
pub(crate) struct LegacyReceipt {
    schema: &'static str,
    pub(crate) succeeded: bool,
    operation: &'static str,
    native_execution_requested: bool,
    python: PathBuf,
    python_root: PathBuf,
    session_root: PathBuf,
    reply: Option<Reply>,
    operation_error: Option<ApiError>,
    close: Option<SessionClose>,
    close_error: Option<ApiError>,
    operation_wall_s: f64,
    close_wall_s: f64,
    cli_internal_wall_through_close_s: f64,
    time_boundary: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum Receipt {
    Legacy(Box<LegacyReceipt>),
    Native(Box<metaclaw_hfss::native::client::ApiReceipt>),
    Session(Box<NativeSessionReceipt>),
}
impl Receipt {
    pub(crate) fn succeeded(&self) -> bool {
        match self {
            Self::Legacy(r) => r.succeeded,
            Self::Native(r) => r.succeeded,
            Self::Session(r) => r.succeeded,
        }
    }
}

use metaclaw_hfss::native::coordinator::Receipt as NativeSessionReceipt;
#[cfg(test)]
use metaclaw_hfss::native::coordinator::{Request as NativeSessionRequest, SessionOperation};

fn execute_native_session(raw: &[u8]) -> Result<Receipt, ApiError> {
    let request = metaclaw_hfss::native::coordinator::parse(raw)?;
    Ok(Receipt::Session(Box::new(
        metaclaw_hfss::native::coordinator::execute(request, None)?,
    )))
}

fn read_bounded(path: &Path) -> Result<Vec<u8>, ApiError> {
    let mut contents = Vec::new();
    File::open(path)?
        .take((MAX_FILE_BYTES + 1) as u64)
        .read_to_end(&mut contents)?;
    if contents.len() > MAX_FILE_BYTES {
        return Err(ApiError::invalid("HFSS CLI input exceeds 1 MiB"));
    }
    Ok(contents)
}

fn require_absolute(path: &Path, label: &str) -> Result<(), ApiError> {
    if !path.is_absolute() {
        return Err(ApiError::invalid(format!("{label} must be absolute")));
    }
    Ok(())
}

fn parse_request(raw: &[u8]) -> Result<Request, ApiError> {
    let request: Request = serde_json::from_slice(raw)?;
    if request.schema != REQUEST_SCHEMA {
        return Err(ApiError::invalid("unsupported HFSS CLI request schema"));
    }
    for (label, path) in [
        ("python", &request.python),
        ("python_root", &request.python_root),
        ("session_root", &request.session_root),
    ] {
        require_absolute(path, label)?;
    }
    match &request.operation {
        ReadOnlyOperation::Plan {
            simir_file,
            timeout_s,
        } => {
            require_absolute(simir_file, "simir_file")?;
            if timeout_s.get() <= 0.0 {
                return Err(ApiError::invalid("plan timeout must be positive"));
            }
        }
        ReadOnlyOperation::Inspect { run_root } => require_absolute(run_root, "run_root")?,
        ReadOnlyOperation::Capabilities {} => {}
    }
    Ok(request)
}

/// Schema 2 selects the native implementation explicitly, including its complete
/// retained-output caller. No Python configuration or automatic fallback enters
/// this branch; errors and explicit worker/native cleanup remain in its receipt.
fn execute_native(raw: &[u8]) -> Result<Receipt, ApiError> {
    let request: metaclaw_hfss::native::client::ApiRequest = serde_json::from_slice(raw)?;
    Ok(Receipt::Native(Box::new(
        metaclaw_hfss::native::client::execute(request)?,
    )))
}

/// Close is explicit even if the operation returns a transport or domain error.
/// The client owns all lifecycle policy; this command does not reproduce it.
pub(crate) fn execute(request_file: &Path) -> Result<Receipt, ApiError> {
    let bytes = read_bounded(request_file)?;
    let value: Value = serde_json::from_slice(&bytes)?;
    match value.get("schema").and_then(Value::as_str) {
        Some("metaclaw.hfss.cli-request/3") => execute_native_session(&bytes),
        Some("metaclaw.hfss.cli-request/2") => execute_native(&bytes),
        Some(REQUEST_SCHEMA) => execute_legacy(request_file).map(|r| Receipt::Legacy(Box::new(r))),
        _ => Err(ApiError::invalid(
            "Unsupported HFSS CLI request schema; backend fallback is disabled",
        )),
    }
}

fn execute_legacy(request_file: &Path) -> Result<LegacyReceipt, ApiError> {
    let started = Instant::now();
    let request = parse_request(&read_bounded(request_file)?)?;
    // Read and parse external model data before opening the owned session.
    let simir: Option<Value> = match &request.operation {
        ReadOnlyOperation::Plan { simir_file, .. } => {
            Some(serde_json::from_slice(&read_bounded(simir_file)?)?)
        }
        _ => None,
    };
    let mut client = HfssClient::open(WorkerConfig {
        python: request.python.clone(),
        python_root: request.python_root.clone(),
        session_root: request.session_root.clone(),
    })?;
    let operation_started = Instant::now();
    let (operation, outcome) = match request.operation {
        ReadOnlyOperation::Capabilities {} => ("capabilities", client.capabilities()),
        ReadOnlyOperation::Plan { timeout_s, .. } => (
            "plan",
            // This option is populated in the same exhaustive variant above.
            client.plan(
                simir.expect("plan input parsed before opening client"),
                timeout_s,
            ),
        ),
        ReadOnlyOperation::Inspect { run_root } => ("inspect", client.inspect(&run_root)),
    };
    let operation_wall_s = operation_started.elapsed().as_secs_f64();
    let close_started = Instant::now();
    let close_outcome = client.close();
    let close_wall_s = close_started.elapsed().as_secs_f64();
    let (reply, operation_error) = match outcome {
        Ok(reply) => (Some(reply), None),
        Err(error) => (None, Some(error)),
    };
    let (close, close_error) = match close_outcome {
        Ok(close) => (Some(close), None),
        Err(error) => (None, Some(error)),
    };
    let receipt = LegacyReceipt {
        schema: "metaclaw.hfss.cli-receipt/1",
        succeeded: reply.as_ref().is_some_and(Reply::succeeded)
            && close
                .as_ref()
                .is_some_and(|close| close.workers_reaped && close.cleanup_verified),
        operation,
        native_execution_requested: false,
        python: request.python,
        python_root: request.python_root,
        session_root: request.session_root,
        reply,
        operation_error,
        close,
        close_error,
        operation_wall_s,
        close_wall_s,
        cli_internal_wall_through_close_s: started.elapsed().as_secs_f64(),
        time_boundary: "CLI internal request read through explicit client close; excludes CLI process startup, this receipt serialization/write and stdout. External parent timing is required for complete request-to-output timing. Read-only operation; no native solve interval.",
    };
    metaclaw_runtime::atomic_json_new(&receipt.session_root.join("cli-receipt.json"), &receipt)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(operation: Value) -> Value {
        let root = std::env::temp_dir();
        json!({"schema":REQUEST_SCHEMA,"python":root.join("python.exe"),
            "python_root":root.join("python"),"session_root":root.join("owned-new"),
            "operation":operation})
    }

    #[test]
    fn only_read_only_roster_is_admitted() {
        let root = std::env::temp_dir();
        for operation in [
            json!({"kind":"capabilities"}),
            json!({"kind":"plan","simir_file":root.join("simir.json"),"timeout_s":1.0}),
            json!({"kind":"inspect","run_root":root.join("retained")}),
        ] {
            parse_request(&serde_json::to_vec(&request(operation)).unwrap()).unwrap();
        }
        for kind in ["solve_fresh", "extract", "prepare", "shell", "cancel"] {
            assert!(
                parse_request(&serde_json::to_vec(&request(json!({"kind":kind}))).unwrap())
                    .is_err()
            );
        }
    }

    #[test]
    fn forwarding_simir_preserves_binary64_coordinates_exactly() {
        // Actual h60s01 values that moved one ULP without float_roundtrip.
        let raw = br#"[0.20900000000000002,-0.0073026367974358955,-0.0017000000000000001]"#;
        let expected: [f64; 3] = [
            0.20900000000000002,
            -0.0073026367974358955,
            -0.0017000000000000001,
        ];
        let loaded: Value = serde_json::from_slice(raw).unwrap();
        let forwarded = serde_json::to_vec(&loaded).unwrap();
        let loaded_again: Value = serde_json::from_slice(&forwarded).unwrap();
        for (index, value) in expected.iter().enumerate() {
            assert_eq!(loaded[index].as_f64().unwrap().to_bits(), value.to_bits());
            assert_eq!(
                loaded_again[index].as_f64().unwrap().to_bits(),
                value.to_bits()
            );
        }
    }

    #[test]
    fn saved_extraction_is_explicit_native_and_never_a_legacy_fallback() {
        let root = std::env::temp_dir();
        let value = json!({"schema":"metaclaw.hfss.cli-request/2","backend":"rust_native",
            "native_worker":std::env::current_exe().unwrap(),"session_root":root.join("not-created-hfss-extraction"),
            "operation":{"kind":"extract_saved","payload_file":root.join("not-opened.json")},
            "permit_native_prepare":false});
        let bytes = serde_json::to_vec(&value).unwrap();
        let request: metaclaw_hfss::native::client::ApiRequest =
            serde_json::from_slice(&bytes).unwrap();
        assert!(matches!(
            request.operation,
            metaclaw_hfss::native::client::ApiOperation::ExtractSaved { .. }
        ));
        assert!(execute_native(&bytes).is_err());
        assert!(
            parse_request(
                &serde_json::to_vec(&super::tests::request(json!({"kind":"extract_saved"})))
                    .unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn durable_native_session_schema_is_explicit_and_closed() {
        let root = std::env::temp_dir();
        let base = json!({"schema":"metaclaw.hfss.cli-request/3", "backend":"rust_native_session",
            "native_worker":root.join("native.exe"), "session_root":root.join("new-native-session"),
            "operation":{"kind":"execute", "operation_key":"saved-1",
                "operation":{"kind":"recover_saved", "command_file":root.join("original-command.json")}}});
        let request: NativeSessionRequest = serde_json::from_value(base.clone()).unwrap();
        assert!(!request.resume && !request.permit_native_prepare);
        let mut wrong = base.clone();
        wrong["python"] = json!(root.join("python.exe"));
        assert!(serde_json::from_value::<NativeSessionRequest>(wrong).is_err());
        let mut wrong = base;
        wrong["operation"]["operation"] = json!({"kind":"solve_fresh"});
        assert!(serde_json::from_value::<NativeSessionRequest>(wrong).is_err());
    }

    #[test]
    fn saved_network_read_is_explicit_file_only_native_session_operation() {
        let operation = json!({"kind":"read_network","operation_key":"network01","request":{
            "exports_root":"C:/owned/exports","relative_file":"network.s2p","expected_port_count":2,
            "expected_port_names":["P1","P2"],"expected_frequencies_hz":[60000000000.0],
            "require_native_medium_rows":true,"declared_original_solve_id":"original-solve",
            "declared_solution":"Setup : Sweep"}});
        let parsed: SessionOperation = serde_json::from_value(operation.clone()).unwrap();
        assert!(matches!(parsed, SessionOperation::ReadNetwork { .. }));
        assert!(parse_request(&serde_json::to_vec(&request(operation.clone())).unwrap()).is_err());
        assert!(
            serde_json::from_value::<metaclaw_hfss::native::client::ApiOperation>(operation)
                .is_err()
        );
    }

    #[test]
    fn canonical_extraction_is_selectable_only_on_explicit_native_backend() {
        use metaclaw_hfss::native::session::SavedOperation;
        for operation in [
            json!({"kind":"extract","payload_file":"C:/owned/payload.json"}),
            json!({"kind":"recover_extract","command_file":"C:/owned/command.json"}),
        ] {
            let request: SavedOperation = serde_json::from_value(operation.clone()).unwrap();
            assert!(matches!(
                request,
                SavedOperation::Extract { .. } | SavedOperation::RecoverExtract { .. }
            ));
            assert!(
                parse_request(&serde_json::to_vec(&super::tests::request(operation)).unwrap())
                    .is_err()
            );
        }
    }

    #[test]
    fn existing_caller_accepts_canonical_simir_without_native_payload_files() {
        use metaclaw_hfss::native::session::NativeOperation;
        for kind in ["plan_simir", "prepare_simir"] {
            let op = json!({"kind":kind,"simir_file":"C:/models/line.json","run_root":"C:/owned/model01","project_name":"Line","design_name":"Design1"});
            let parsed: NativeOperation = serde_json::from_value(op.clone()).unwrap();
            assert!(matches!(
                parsed,
                NativeOperation::PlanSimir { .. } | NativeOperation::PrepareSimir { .. }
            ));
            // Legacy schema 1 remains explicit, unchanged and cannot silently
            // route this native capability through Python.
            assert!(
                parse_request(&serde_json::to_vec(&super::tests::request(op)).unwrap()).is_err()
            );
        }
    }

    #[test]
    fn paths_fields_schema_and_duration_fail_closed_before_client_open() {
        let mut value = request(json!({"kind":"capabilities"}));
        value["allow_launch"] = Value::Bool(true);
        assert!(parse_request(&serde_json::to_vec(&value).unwrap()).is_err());
        let mut value = request(json!({"kind":"capabilities","allow_launch":true}));
        assert!(parse_request(&serde_json::to_vec(&value).unwrap()).is_err());
        value = request(json!({"kind":"inspect","run_root":"relative"}));
        assert!(parse_request(&serde_json::to_vec(&value).unwrap()).is_err());
        value = request(json!({"kind":"capabilities"}));
        value["schema"] = Value::String("unknown".into());
        assert!(parse_request(&serde_json::to_vec(&value).unwrap()).is_err());
        for timeout in [-1.0, 0.0] {
            value = request(
                json!({"kind":"plan","simir_file":std::env::temp_dir().join("model"),"timeout_s":timeout}),
            );
            assert!(parse_request(&serde_json::to_vec(&value).unwrap()).is_err());
        }
    }
}
