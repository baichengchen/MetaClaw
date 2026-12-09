//! Fixed native adapter dispatch. Callers may propose source edits, but cannot
//! supply an executable, a command line, or an assertion of native verification.
use super::*;
use crate::{JsonOutputPolicy, OwnedWorker, WorkerSpec};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use metaclaw_contracts::{ExecutionKind, OwnerIdentity};

mod recovery;

const REPORT_SCHEMA: &str = "metaclaw.designer-native-result/1";
const MODULE: &str = "hfss_designer.native";
const MAX_SOURCE_BYTES: u64 = 8 * 1024 * 1024;
// Reserve a complete maximum-size settlement before any worker launch. Ordinary
// source edits and other projects cannot consume this durable reservation.
const SETTLEMENT_HEADROOM: u64 = MAX_DOCUMENT;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct SourceAnchor {
    encoding: String,
    bytes: u64,
    data: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct BaselineAnchor {
    inspect_operation_id: String,
    facts: Value,
}

/// Trusted operator/installation configuration. This is deliberately separate
/// from model-authored commands and is never accepted as a project operation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NativeAdapterConfig {
    pub python: PathBuf,
    pub python_package_root: PathBuf,
    pub allowed_source_roots: Vec<PathBuf>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SyncRequest {
    operation_id: String,
    expected_revision: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportRequest {
    operation_id: String,
    project_id: String,
    title: String,
    source_path: PathBuf,
    design_name: String,
    parameter_bounds: Vec<Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reservation {
    schema: String,
    operation_id: String,
    expected_revision: u64,
    snapshot: Value,
    adapter_request: Value,
    adapter_config: NativeAdapterConfig,
    run_directory: PathBuf,
    report_path: PathBuf,
    worker_spec: WorkerSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_anchor: Option<SourceAnchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baseline_anchor: Option<BaselineAnchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_effects_version: Option<u8>,
    #[serde(default, skip_serializing_if = "is_zero")]
    settlement_reserved_bytes: u64,
}
fn is_zero(value: &u64) -> bool {
    *value == 0
}

pub(super) fn compact_error_memory(reservation: &Value, settlement: &Value) -> Value {
    let report = &settlement["report"];
    let preflight_error = &settlement["preflight"]["error"];
    let error = json!({"native_type":if report["error"].is_null(){preflight_error["type"].clone()}else{report["error"]["type"].clone()},
        "native_message":if report["error"].is_string(){report["error"].clone()}else{report["error"]["message"].clone()},
        "worker_message":settlement["error"],"release_message":report["release_error"],"preflight_message":preflight_error["message"]});
    if error.as_object().unwrap().values().all(Value::is_null) {
        return Value::Null;
    }
    let encoded = serde_json::to_string(&error).unwrap();
    if encoded.len() <= MAX_NATIVE_ERROR_BYTES
        && error
            .as_object()
            .unwrap()
            .values()
            .all(|v| v.is_null() || v.is_string())
    {
        return error;
    }
    json!({"truncated":true,"original_error_bytes":encoded.len(),
        "evidence_path":reservation["report_path"],"message_prefix":encoded.chars().take(512).collect::<String>(),
        "details":"Full native error remains in the retained report; runtime error details are beside the worker directory"})
}

fn bound_settlement(reservation: &Reservation, mut settlement: Settlement) -> Settlement {
    if let Some(error) = settlement.error.as_ref().filter(|e| e.len() > 2048) {
        let path = reservation
            .run_directory
            .parent()
            .unwrap()
            .join("runtime-error.json");
        let retained_message = error
            .chars()
            .take(MAX_DOCUMENT as usize / 8)
            .collect::<String>();
        let details = json!({"schema":"metaclaw.designer-runtime-error/1","operation_id":reservation.operation_id,
            "original_bytes":error.len(),"truncated":retained_message.len()!=error.len(),
            "message":retained_message});
        let retained = crate::atomic_json_new(&path, &details).is_ok()
            || read_json(&path).ok().as_ref() == Some(&details);
        settlement.error = Some(format!(
            "{} [explicitly truncated; original bytes {}; details {} in runtime-error.json beside the native worker]",
            error.chars().take(256).collect::<String>(),
            error.len(),
            if retained { "retained" } else { "unavailable" }
        ));
    }
    settlement.error_memory = Some(compact_error_memory(
        &serde_json::to_value(reservation).unwrap(),
        &serde_json::to_value(&settlement).unwrap(),
    ));
    settlement
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settlement {
    operation_id: String,
    report: Value,
    worker_receipt: Value,
    error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dispatch_refusal: Option<DispatchRefusal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error_memory: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    preflight: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recovery: Option<Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DispatchRefusal {
    schema: String,
    worker_spec: WorkerSpec,
    stage: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportReservation {
    schema: String,
    request: ImportRequest,
    reservation: Reservation,
}
fn write_import_reservation(path: &Path, reservation: &ImportReservation) -> Result<()> {
    if serde_json::to_vec_pretty(reservation)
        .map_err(|e| e.to_string())?
        .len() as u64
        + 1
        > MAX_DOCUMENT
    {
        return Err("Native dispatch refused: source anchor, request and configuration exceed the 16 MiB import-reservation bound".into());
    }
    crate::atomic_json_new(path, reservation).map_err(|e| e.to_string())
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportTerminal {
    schema: String,
    operation_id: String,
    status: String,
    settlement: Settlement,
    admission_error: Option<String>,
}
fn import_terminal(path: &Path, reservation: &Reservation) -> Result<Option<ImportTerminal>> {
    if !path.exists() {
        return Ok(None);
    }
    let terminal: ImportTerminal =
        serde_json::from_value(read_json(path)?).map_err(|e| e.to_string())?;
    let state = settlement_state(reservation, &terminal.settlement)?;
    if terminal.schema != "metaclaw.designer-native-import-terminal/1"
        || terminal.operation_id != reservation.operation_id
        || !((terminal.status == "failed" && state["status"] == "failed")
            || (terminal.status == "admission_failed"
                && state["status"] == "verified"
                && terminal
                    .admission_error
                    .as_ref()
                    .is_some_and(|s| !s.is_empty())))
    {
        return Err("Retained native import terminal outcome differs".into());
    }
    Ok(Some(terminal))
}
fn import_entries_fit(
    genesis: &Value,
    reservation: &Reservation,
    settlement: &Settlement,
) -> Result<()> {
    for entry in [
        compact_entry(0, "import", genesis.clone(), Value::Null),
        compact_entry(
            1,
            "native_reserved",
            serde_json::to_value(reservation).map_err(|e| e.to_string())?,
            Value::Null,
        ),
        compact_entry(
            2,
            "native_settled",
            serde_json::to_value(settlement).map_err(|e| e.to_string())?,
            Value::Null,
        ),
    ] {
        if serde_json::to_vec_pretty(&entry)
            .map_err(|e| e.to_string())?
            .len() as u64
            + 1
            > MAX_DOCUMENT
        {
            return Err("Native inspection cannot be admitted: anchored import/settlement exceeds the 16 MiB journal document bound".into());
        }
    }
    Ok(())
}
pub(super) fn identifier(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 96
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    {
        return Err("Native operation ID must be 1..96 ASCII letters/digits/._-".into());
    }
    Ok(())
}
fn capture_source(path: &Path) -> Result<SourceAnchor> {
    crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    let before = fs::metadata(path).map_err(|e| e.to_string())?;
    if !before.is_file() || before.len() > MAX_SOURCE_BYTES {
        return Err("Native designer source exceeds the 8 MiB anchored import bound".into());
    }
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .take(MAX_SOURCE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let after = fs::metadata(path).map_err(|e| e.to_string())?;
    if bytes.len() as u64 != before.len()
        || before.len() != after.len()
        || before.modified().ok() != after.modified().ok()
    {
        return Err("Native source changed during byte admission".into());
    }
    Ok(SourceAnchor {
        encoding: "base64".into(),
        bytes: bytes.len() as u64,
        data: STANDARD.encode(bytes),
    })
}
fn anchor_bytes(anchor: &SourceAnchor) -> Result<Vec<u8>> {
    if anchor.encoding != "base64"
        || anchor.bytes > MAX_SOURCE_BYTES
        || anchor.data.len() > (MAX_SOURCE_BYTES as usize).div_ceil(3) * 4
    {
        return Err("Invalid retained source byte bound".into());
    }
    let bytes = STANDARD
        .decode(&anchor.data)
        .map_err(|_| "Invalid retained source bytes")?;
    if bytes.len() as u64 != anchor.bytes || STANDARD.encode(&bytes) != anchor.data {
        return Err("Retained source byte encoding differs".into());
    }
    Ok(bytes)
}
fn trusted_baseline(entries: &[Entry]) -> Result<(Reservation, Value)> {
    let mut inspection = None;
    for entry in entries {
        if entry.action == "native_reserved"
            && entry.request["adapter_request"]["operation"] == "inspect"
        {
            let reservation: Reservation =
                serde_json::from_value(entry.request.clone()).map_err(|e| e.to_string())?;
            inspection = Some(reservation);
        }
        if entry.action == "native_settled"
            && let Some(reservation) = inspection.as_ref() {
                let settlement: Settlement =
                    serde_json::from_value(entry.request.clone()).map_err(|e| e.to_string())?;
                if settlement.operation_id == reservation.operation_id
                    && settlement_state(reservation, &settlement)?["status"] == "verified"
                {
                    anchor_bytes(reservation.source_anchor.as_ref().ok_or("Legacy or manual import has no admitted source byte anchor; operator must import_native under a new project identity")?)?;
                    return Ok((reservation.clone(), settlement.report["observed"].clone()));
                }
            }
    }
    Err("Native sync requires the operator's verified import_native and retained source byte anchor".into())
}
pub(super) fn validate_retained_baseline(entries: &[Entry], entry: &Entry) -> Result<()> {
    if entry.action != "native_reserved" {
        return Ok(());
    }
    let reservation: Reservation =
        serde_json::from_value(entry.request.clone()).map_err(|e| e.to_string())?;
    if reservation.adapter_request["operation"] == "inspect" {
        if let Some(anchor) = reservation.source_anchor.as_ref() {
            anchor_bytes(anchor)?;
        } else if entry.schema == ENTRY_SCHEMA && reservation.settlement_reserved_bytes > 0 {
            return Err("New native inspection lacks its admitted source bytes".into());
        }
        if reservation.baseline_anchor.is_some() {
            return Err("Inspection cannot replace its baseline".into());
        }
    } else if let Some(baseline) = reservation.baseline_anchor.as_ref() {
        let (inspect, mut facts) = trusted_baseline(entries)?;
        facts["source_snapshot_path"] = json!(
            reservation
                .run_directory
                .parent()
                .unwrap()
                .join("journal-source.aedt")
        );
        if baseline.inspect_operation_id != inspect.operation_id
            || baseline.facts != facts
            || reservation.source_anchor.is_some()
        {
            return Err("Native baseline differs from immutable inspection observations".into());
        }
    } else if entry.schema == ENTRY_SCHEMA && reservation.settlement_reserved_bytes != 0 {
        return Err("New native sync lacks a journal-bound baseline".into());
    }
    if !matches!(
        reservation.settlement_reserved_bytes,
        0 | SETTLEMENT_HEADROOM
    ) {
        return Err("Invalid native settlement reservation".into());
    }
    Ok(())
}
pub(super) fn retained_settlement_state(reservation: &Value, settlement: &Value) -> Result<Value> {
    settlement_state(
        &serde_json::from_value(reservation.clone()).map_err(|e| e.to_string())?,
        &serde_json::from_value(settlement.clone()).map_err(|e| e.to_string())?,
    )
}
fn config_valid(config: &NativeAdapterConfig, source: &Path) -> Result<()> {
    for path in [&config.python, &config.python_package_root, source] {
        if !path.is_absolute() {
            return Err("Native adapter paths must be absolute".into());
        }
        crate::field_view::no_links(path).map_err(|e| e.to_string())?;
    }
    if !config.python.is_file()
        || !config.python_package_root.is_dir()
        || !config
            .python_package_root
            .join("hfss_designer/native.py")
            .is_file()
        || !config
            .python_package_root
            .join("hfss_designer/__init__.py")
            .is_file()
        || config.allowed_source_roots.is_empty()
        || config.allowed_source_roots.len() > 64
    {
        return Err("Trusted native adapter configuration is incomplete".into());
    }
    crate::field_view::no_links(&config.python_package_root.join("hfss_designer/native.py"))
        .map_err(|e| e.to_string())?;
    crate::field_view::no_links(&config.python_package_root.join("hfss_designer/__init__.py"))
        .map_err(|e| e.to_string())?;
    let source = fs::canonicalize(source).map_err(|e| e.to_string())?;
    let mut allowed = false;
    for root in &config.allowed_source_roots {
        if !root.is_absolute() {
            return Err("Allowed native source root must be absolute".into());
        }
        crate::field_view::no_links(root).map_err(|e| e.to_string())?;
        let root = fs::canonicalize(root).map_err(|e| e.to_string())?;
        if !root.is_dir() {
            return Err("Allowed native source root must be a directory".into());
        }
        allowed |= source.starts_with(root);
    }
    if !allowed {
        return Err("Native source lies outside the operator's admitted roots".into());
    }
    Ok(())
}

// This fixed program only imports the trusted adapter and its inspection
// dependencies. It never calls its entrypoint or any AEDT constructor.
const IMPORT_PROBE: &str = r#"import json, pathlib, sys
result={'schema':'metaclaw.designer-adapter-probe/1','native_launch_allowed':False}
try:
 import psutil
 import metaclaw_core.aedt_edit.document
 import hfss_designer.native as adapter
 result.update(status='ready',module_path=str(pathlib.Path(adapter.__file__).resolve()))
except BaseException as error:
 result.update(status='failed',error={'type':type(error).__name__,'message':str(error)[:4096]})
pathlib.Path(sys.argv[1]).write_text(json.dumps(result),encoding='utf-8')
raise SystemExit(0 if result['status']=='ready' else 2)
"#;

fn probe_adapter(reservation: &Reservation, unreaped: &mut bool) -> Result<()> {
    use std::{
        io::Write,
        process::{Command, Stdio},
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };
    let directory = reservation
        .run_directory
        .parent()
        .unwrap()
        .join("adapter-probe");
    fs::create_dir(&directory).map_err(|e| e.to_string())?;
    let report_path = directory.join("result.json");
    let mut command = Command::new(&reservation.adapter_config.python);
    command
        .args(["-s", "-c", IMPORT_PROBE])
        .arg(&report_path)
        .current_dir(&reservation.adapter_config.python_package_root)
        .envs(&reservation.worker_spec.environment)
        .stdin(Stdio::null())
        .stdout(Stdio::from(
            File::create(directory.join("stdout.log")).map_err(|e| e.to_string())?,
        ))
        .stderr(Stdio::from(
            File::create(directory.join("stderr.log")).map_err(|e| e.to_string())?,
        ));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    crate::filter_designer_service::process::remove_withheld(&mut command);
    let started = Instant::now();
    let spawn_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_millis();
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    *unreaped = true;
    let pid = child.id();
    let launch = json!({"schema":"metaclaw.designer-adapter-probe-owner/1","pid":pid,
        "spawn_unix_ms":spawn_unix_ms,
        "executable":reservation.adapter_config.python,"script":IMPORT_PROBE,"native_launch_allowed":false});
    // A journal error still joins this exact owned handle before returning.
    let owner_error = crate::atomic_json_new(&directory.join("owner.json"), &launch)
        .err()
        .map(|e| e.to_string());
    let mut forced = false;
    let exit = loop {
        match child.try_wait() {
            Ok(Some(exit)) => break exit,
            Ok(None) if started.elapsed() < Duration::from_secs(30) && owner_error.is_none() => {
                std::thread::sleep(Duration::from_millis(20))
            }
            _ => {
                child.kill().map_err(|e| e.to_string())?;
                forced = true;
                break child.wait().map_err(|e| e.to_string())?;
            }
        }
    };
    *unreaped = false;
    let receipt = json!({"schema":"metaclaw.designer-adapter-probe-receipt/1","pid":pid,"worker_reaped":true,
        "forced_leaf_termination":forced,"exit_code":exit.code(),"native_launch_allowed":false,"owner_record_error":owner_error});
    crate::atomic_json_new(&directory.join("receipt.json"), &receipt).map_err(|e| e.to_string())?;
    let report = read_json(&report_path).unwrap_or(Value::Null);
    let expected = native_path_spelling(
        fs::canonicalize(
            reservation
                .adapter_config
                .python_package_root
                .join("hfss_designer/native.py"),
        )
        .map_err(|e| e.to_string())?,
    );
    if !exit.success()
        || forced
        || owner_error.is_some()
        || report["schema"] != "metaclaw.designer-adapter-probe/1"
        || report["native_launch_allowed"] != false
        || report["status"] != "ready"
        || report["module_path"] != json!(expected)
    {
        return Err(format!(
            "Trusted adapter import probe refused before native dispatch; inspect {}",
            directory.display()
        ));
    }
    // Flush a plain marker only after the exact probe result was admitted.
    let mut admitted = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(directory.join("admitted.txt"))
        .map_err(|e| e.to_string())?;
    admitted
        .write_all(b"Fixed adapter import completed; no native entrypoint was called.\n")
        .map_err(|e| e.to_string())?;
    admitted.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}
fn sync_projection(snapshot: &Value, output: &Path) -> Result<Value> {
    let mut materials = snapshot["materials"]
        .as_array()
        .ok_or("Material projection missing")?
        .clone();
    for material in &mut materials {
        if material["properties"].is_null() {
            material.as_object_mut().unwrap().remove("properties");
        }
    }
    Ok(
        json!({"schema":"metaclaw.designer-native/1","operation":"sync",
        "project_id":snapshot["project_id"],"source_revision":snapshot["revision"],
        "source_path":snapshot["binding"]["source_path"],"design_name":snapshot["binding"]["design_name"],
        "output_directory":output,"parameters":snapshot["parameters"],"bodies":snapshot["bodies"],
        "materials":materials,"baseline_facts_path":snapshot["binding"]["baseline_facts_path"],"timeout_seconds":600}),
    )
}
/// Geometry permissions come only from explicit body-to-parameter bindings.
/// Sync rebuilds the imported source, so every displacement is relative to the
/// original inspection, never the most recent UI edit or native settlement.
fn expected_effects(snapshot: &Value, facts: &Value) -> Result<Option<Value>> {
    use metaclaw_rfdesign::designer::types::{Body, EntityKind, Parameter, SemanticBinding};
    use std::collections::BTreeSet;
    let bindings: Vec<SemanticBinding> = serde_json::from_value(
        snapshot
            .get("semantic_bindings")
            .cloned()
            .unwrap_or_else(|| json!([])),
    )
    .map_err(|e| e.to_string())?;
    if !bindings
        .iter()
        .any(|b| b.target.kind == EntityKind::Body && !b.parameter_bindings.is_empty())
    {
        return Ok(None);
    }
    let parameters: Vec<Parameter> =
        serde_json::from_value(snapshot["parameters"].clone()).map_err(|e| e.to_string())?;
    // Snapshot bodies are BodyState projections: their logical label is not
    // part of native identity. Admit exactly that additive field, then decode
    // the remaining required binding through the strict core Body contract.
    let bodies: Vec<Body> = snapshot["bodies"]
        .as_array()
        .ok_or("Expected effects projected bodies missing")?
        .iter()
        .map(|value| {
            let mut value = value.clone();
            let fields = value
                .as_object_mut()
                .ok_or("Expected effects body must be an object")?;
            if fields
                .remove("label")
                .is_some_and(|label| !label.is_string())
            {
                return Err("Expected effects body label must be a string".into());
            }
            serde_json::from_value(value).map_err(|e| e.to_string())
        })
        .collect::<Result<_>>()?;
    let length_scale = |unit: &str| -> Result<f64> {
        match unit {
            "m" => Ok(1.0),
            "mm" => Ok(1e-3),
            "um" => Ok(1e-6),
            _ => Err("Expected effects require admitted length units".into()),
        }
    };
    let units = facts["model_units"]
        .as_str()
        .ok_or("Expected effects model units missing")?;
    length_scale(units)?;
    let original = facts["parameters"]
        .as_array()
        .ok_or("Original native parameters missing")?;
    let mut deltas = BTreeMap::new();
    for parameter in &parameters {
        let matches: Vec<_> = original
            .iter()
            .filter(|p| p["native_name"] == parameter.native_name)
            .collect();
        if matches.len() != 1 {
            return Err("Expected effects original parameter binding differs".into());
        }
        let before = matches[0];
        let value = before["value"]
            .as_f64()
            .ok_or("Expected effects original literal value missing")?;
        let unit = before["unit"]
            .as_str()
            .ok_or("Expected effects original parameter unit missing")?;
        if before["literal"] != true || !value.is_finite() || !parameter.value.is_finite() {
            return Err("Expected effects require finite independent original parameters".into());
        }
        let delta = if unit == "1" && parameter.unit == "1" {
            parameter.value - value
        } else {
            parameter.value * length_scale(&parameter.unit)? - value * length_scale(unit)?
        };
        if !delta.is_finite() || deltas.insert(parameter.id.clone(), delta).is_some() {
            return Err("Expected effects parameter delta is invalid".into());
        }
    }
    let mut inventory = BTreeMap::new();
    let observed = facts["bodies"]
        .as_array()
        .ok_or("Original native body inventory missing")?;
    if observed.len() > 256 {
        return Err("Expected effects body inventory exceeds scope".into());
    }
    for body in observed {
        let name = body["native_name"]
            .as_str()
            .ok_or("Original native body name missing")?;
        if inventory
            .insert(name.to_owned(), body["material_assignable"] == true)
            .is_some()
        {
            return Err("Expected effects original body names are duplicated".into());
        }
    }
    let mut mapped = BTreeSet::new();
    let mut targets = BTreeSet::new();
    let mut allowed = BTreeSet::new();
    let mut translations = Vec::new();
    for binding in &bindings {
        if binding.target.kind != EntityKind::Body || binding.parameter_bindings.is_empty() {
            continue;
        }
        if !targets.insert(&binding.target.id) {
            return Err("Duplicate expected effects body binding".into());
        }
        let body = bodies
            .iter()
            .find(|b| b.id == binding.target.id)
            .ok_or("Expected effects body is not admitted")?;
        if inventory.get(&body.native_name) != Some(&true) {
            return Err("Expected effects body is not material assignable".into());
        }
        let mut delta = [0.0; 3];
        let mut changed = false;
        let mut dimension_changed = false;
        for (property, id) in &binding.parameter_bindings {
            let parameter = parameters
                .iter()
                .find(|p| p.id == *id)
                .ok_or("Expected effects mapped parameter missing")?;
            length_scale(&parameter.unit)?;
            let change = *deltas
                .get(id)
                .ok_or("Expected effects parameter delta missing")?;
            mapped.insert(id.clone());
            changed |= change != 0.0;
            match property.as_str() {
                "position_x" => delta[0] = change,
                "position_y" => delta[1] = change,
                "position_z" => delta[2] = change,
                "length" | "width" | "thickness" => dimension_changed |= change != 0.0,
                _ => return Err("Unsupported expected effects body property".into()),
            }
        }
        if changed {
            allowed.insert(body.native_name.clone());
            if !dimension_changed {
                translations.push(json!({"native_name":body.native_name,"delta":delta,"unit":"m"}));
            }
        }
    }
    if deltas
        .iter()
        .any(|(id, delta)| *delta != 0.0 && !mapped.contains(id))
    {
        return Err("Changed native parameter has no explicit body effects binding".into());
    }
    translations.sort_by(|a, b| a["native_name"].as_str().cmp(&b["native_name"].as_str()));
    let names: Vec<_> = inventory.keys().cloned().collect();
    let preserved: Vec<_> = names
        .iter()
        .filter(|name| !allowed.contains(*name))
        .cloned()
        .collect();
    Ok(Some(
        json!({"source_revision":snapshot["revision"],"model_units":units,
        "body_inventory":names,"preserved_bodies":preserved,"allowed_changed_bodies":allowed,
        "translations":translations}),
    ))
}

/// New native reservations prove translations only. The v1 generator above is
/// retained verbatim for historical reservation replay, including its broader
/// declared-dimension permissions; it must not be reinterpreted as a v2 proof.
fn expected_effects_v2(snapshot: &Value, facts: &Value) -> Result<Option<Value>> {
    use metaclaw_rfdesign::designer::types::{EntityKind, Parameter, SemanticBinding};
    use std::collections::BTreeSet;
    let Some(mut effects) = expected_effects(snapshot, facts)? else {
        return Ok(None);
    };
    let bindings: Vec<SemanticBinding> = serde_json::from_value(snapshot["semantic_bindings"].clone())
        .map_err(|e| e.to_string())?;
    let parameters: Vec<Parameter> =
        serde_json::from_value(snapshot["parameters"].clone()).map_err(|e| e.to_string())?;
    let originals = facts["parameters"]
        .as_array()
        .ok_or("Expected effects original parameters missing")?;
    let scale = |unit: &str| -> Result<f64> {
        match unit {
            "m" => Ok(1.0),
            "mm" => Ok(1e-3),
            "um" => Ok(1e-6),
            _ => Err("Expected effects require admitted length units".into()),
        }
    };
    for binding in &bindings {
        if binding.target.kind != EntityKind::Body {
            continue;
        }
        for (property, id) in &binding.parameter_bindings {
            if !matches!(property.as_str(), "length" | "width" | "thickness") {
                continue;
            }
            let parameter = parameters
                .iter()
                .find(|p| p.id == *id)
                .ok_or("Expected effects mapped parameter missing")?;
            // v1 already establishes unique native names, literal finite values,
            // and admitted units. Use its same original-baseline delta law here.
            let original = originals
                .iter()
                .find(|p| p["native_name"] == parameter.native_name)
                .ok_or("Expected effects original parameter missing")?;
            let before = original["value"]
                .as_f64()
                .ok_or("Expected effects original literal value missing")?;
            let unit = original["unit"]
                .as_str()
                .ok_or("Expected effects original parameter unit missing")?;
            // Preserve distinct literals even if SI multiplication underflows.
            let changed = if parameter.unit == unit {
                parameter.value != before
            } else {
                parameter.value * scale(&parameter.unit)? - before * scale(unit)? != 0.0
            };
            if changed {
                return Err(format!(
                    "Native geometry effects v2 verifies translations only; changed {property} mapping for body {} is unsupported",
                    binding.target.id
                ));
            }
        }
    }
    let allowed: BTreeSet<&str> = effects["allowed_changed_bodies"]
        .as_array()
        .ok_or("Expected effects allowed bodies missing")?
        .iter()
        .map(|name| name.as_str().ok_or("Expected effects body name invalid"))
        .collect::<std::result::Result<_, _>>()?;
    let translations = effects["translations"]
        .as_array()
        .ok_or("Expected effects translations missing")?;
    let translated: BTreeSet<&str> = translations
        .iter()
        .map(|item| {
            item["native_name"]
                .as_str()
                .ok_or("Expected effects translation body missing")
        })
        .collect::<std::result::Result<_, _>>()?;
    if allowed != translated || translated.len() != translations.len() {
        return Err("Native geometry effects v2 requires exact translation coverage".into());
    }
    effects["schema"] = json!("metaclaw.designer-geometry-effects/2");
    Ok(Some(effects))
}

fn replay_sync_projection(
    reservation: &Reservation,
    snapshot: &Value,
    output: &Path,
) -> Result<Value> {
    let mut expected = sync_projection(snapshot, output)?;
    match reservation.expected_effects_version {
        None => {
            if reservation
                .adapter_request
                .get("expected_effects")
                .is_some()
            {
                return Err("Unversioned native reservation cannot assert expected effects".into());
            }
        }
        Some(1) => {
            let facts = &reservation
                .baseline_anchor
                .as_ref()
                .ok_or("Expected effects original baseline anchor missing")?
                .facts;
            expected["expected_effects"] = expected_effects(snapshot, facts)?
                .ok_or("Versioned expected effects body bindings missing")?;
        }
        Some(2) => {
            let facts = &reservation
                .baseline_anchor
                .as_ref()
                .ok_or("Expected effects original baseline anchor missing")?
                .facts;
            expected["expected_effects"] = expected_effects_v2(snapshot, facts)?
                .ok_or("Versioned expected effects body bindings missing")?;
        }
        Some(_) => return Err("Unsupported native expected effects version".into()),
    }
    Ok(expected)
}
fn settlement_state(reservation: &Reservation, settlement: &Settlement) -> Result<Value> {
    if settlement.operation_id != reservation.operation_id {
        return Err("Native settlement operation identity differs".into());
    }
    let report = &settlement.report;
    let receipt = &settlement.worker_receipt;
    let bound_report = report["schema"] == REPORT_SCHEMA
        && report["request"] == reservation.adapter_request
        && report["analyze_called"] == false;
    let native_cleanup = bound_report
        && report["cleanup"]["verified"] == true
        && report["cleanup"]["foreign_processes_preserved"] == true;
    let owned_native = report["cleanup"]["owned_processes"]
        .as_array()
        .is_some_and(|v| !v.is_empty());
    let proved_no_launch = report["launch_attempted"] == false
        && report["cleanup"]["owned_processes"]
            .as_array()
            .is_some_and(Vec::is_empty);
    let worker_bound = receipt["schema"] == "metaclaw.worker.receipt/1"
        && receipt["owner"]
            == serde_json::to_value(&reservation.worker_spec.owner).map_err(|e| e.to_string())?
        && receipt["cleanup"]["worker_reaped"] == true;
    let all_verified = native_cleanup
        && owned_native
        && worker_bound
        && receipt["exit_code"] == 0
        && receipt["output_policy_verified"] == true
        && report["status"] == "verified"
        && (reservation.expected_effects_version.is_none()
            || report["verification"]["expected_effects"] == true)
        && report["original_preserved"] == true
        && report["observed"]["schema"] == "metaclaw.designer-native-facts/1"
        && report["observed"]["model_units"].is_string()
        && report["observed"]["solution_type"].is_string()
        && ["parameters", "bodies", "materials"]
            .iter()
            .all(|key| report["observed"][*key].is_array())
        && [
            "parameters",
            "materials",
            "geometry",
            "preservation",
            "native_reopen",
        ]
        .iter()
        .all(|field| report["verification"][*field] == true)
        && report["native_output_path"]
            == json!(
                PathBuf::from(
                    reservation.adapter_request["output_directory"]
                        .as_str()
                        .ok_or("Native output binding missing")?
                )
                .join("model.aedt")
            );
    let refused_before_spawn = settlement.dispatch_refusal.as_ref().is_some_and(|refusal| {
        refusal.schema == "metaclaw.designer-runtime-dispatch-refusal/1"
            && refusal.stage == "before_owned_worker_spawn"
            && serde_json::to_value(&refusal.worker_spec).ok()
                == serde_json::to_value(&reservation.worker_spec).ok()
            && report.is_null()
            && receipt.is_null()
            && settlement.error.as_ref().is_some_and(|e| !e.is_empty())
    });
    let preflight_refusal = settlement.preflight.as_ref().is_some_and(|preflight| {
        report.is_null()
            && preflight["schema"] == "metaclaw.designer-native-preflight/1"
            && preflight["status"] == "failed"
            && preflight["stage"] == "before_helper_start"
            && preflight["request_path"]
                == json!(
                    reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("native-request.json")
                )
            && preflight["evidence_path"] == json!(reservation.report_path)
            && (preflight["request"].is_null()
                || preflight["request"] == reservation.adapter_request)
            && preflight["launch_attempted"] == false
            && preflight["helper_started"] == false
            && worker_bound
            && receipt["exit_code"] == 2
            && receipt["cleanup"]["forced_root_termination"] == false
    });
    let recovered_failure = recovery::failed_outcome(reservation, settlement);
    let status = if all_verified {
        "verified"
    } else if refused_before_spawn
        || preflight_refusal
        || recovered_failure
        || (native_cleanup
            && worker_bound
            && ((owned_native && report["original_preserved"] == true) || proved_no_launch)
            && report["status"] == "failed"
            && receipt["exit_code"] == 2
            && receipt["cleanup"]["forced_root_termination"] == false)
    {
        "failed"
    } else {
        "unknown"
    };
    let verified = if all_verified {
        json!({"source_revision":reservation.expected_revision,"physical_revision":reservation.snapshot["physical_revision"],
            "native_output_path":report["native_output_path"],"evidence_path":reservation.report_path,
            "coverage":"native_parameter_material_readback","operation_id":reservation.operation_id})
    } else {
        Value::Null
    };
    Ok(
        json!({"status":status,"physical_revision":reservation.snapshot["physical_revision"],
        "operation":reservation,"verified_binding":verified,"settlement":settlement,
        "scientific_qualification":false}),
    )
}
pub(super) fn replay_transition(prior: &Entry, entry: &Entry) -> Result<Value> {
    if entry.action == "native_reserved" {
        if outstanding(&prior.native) {
            return Err("Cannot reserve a second unresolved native operation".into());
        }
        let reservation: Reservation =
            serde_json::from_value(entry.request.clone()).map_err(|e| e.to_string())?;
        identifier(&reservation.operation_id)?;
        let snapshot = core::snapshot(&prior.project).map_err(|e| e.to_string())?;
        if reservation.schema != "metaclaw.designer-native-reservation/1"
            || reservation.snapshot != snapshot
            || snapshot["revision"] != reservation.expected_revision
            || reservation.adapter_request["project_id"] != snapshot["project_id"]
            || reservation.adapter_request["source_revision"] != snapshot["revision"]
            || reservation.adapter_request["source_path"] != snapshot["binding"]["source_path"]
            || reservation.adapter_request["design_name"] != snapshot["binding"]["design_name"]
        {
            return Err(
                "Native reservation does not bind the exact current source snapshot".into(),
            );
        }
        if reservation.adapter_request["operation"] == "sync" {
            let path = reservation.adapter_request["output_directory"]
                .as_str()
                .ok_or("Missing native output directory")?;
            let mut expected = replay_sync_projection(&reservation, &snapshot, Path::new(path))?;
            if reservation.baseline_anchor.is_some() {
                expected["baseline_facts_path"] = json!(
                    reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("journal-baseline.json")
                );
            }
            if expected != reservation.adapter_request {
                return Err("Native reservation projection differs from typed source".into());
            }
        } else if reservation.adapter_request["operation"] != "inspect"
            || snapshot["revision"] != 0
            || reservation.expected_effects_version.is_some()
        {
            return Err("Unsupported native reservation operation".into());
        }
        Ok(
            json!({"status":"pending","physical_revision":snapshot["physical_revision"],
            "operation":reservation,"verified_binding":null,"scientific_qualification":false}),
        )
    } else {
        if !outstanding(&prior.native) {
            return Err("Native settlement has no unresolved reservation".into());
        }
        let reservation: Reservation =
            serde_json::from_value(prior.native["operation"].clone()).map_err(|e| e.to_string())?;
        let settlement: Settlement =
            serde_json::from_value(entry.request.clone()).map_err(|e| e.to_string())?;
        settlement_state(&reservation, &settlement)
    }
}

impl Service {
    /// Read-only recovery of an already reserved import. The transport may have
    /// persisted its own intent before the source owner reserved native work;
    /// this entrypoint refuses that gap instead of turning recovery into launch.
    pub fn reconcile_native_import(
        &mut self,
        request: &Value,
        config: &NativeAdapterConfig,
    ) -> Result<Value> {
        self.admit_import()?;
        self.writable()?;
        let query: ImportRequest =
            serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
        identifier(&query.operation_id)?;
        let parent = self.root.join("native");
        let mut found = false;
        if parent.exists() {
            crate::field_view::no_links(&parent).map_err(|e| e.to_string())?;
            for directory in fs::read_dir(parent).map_err(|e| e.to_string())? {
                let path = directory
                    .map_err(|e| e.to_string())?
                    .path()
                    .join("import-reservation.json");
                if !path.exists() {
                    continue;
                }
                let prior: ImportReservation =
                    serde_json::from_value(read_json(&path)?).map_err(|e| e.to_string())?;
                if prior.request.operation_id == query.operation_id {
                    if prior.schema != "metaclaw.designer-native-import-reservation/1"
                        || serde_json::to_value(&prior.request).map_err(|e| e.to_string())?
                            != *request
                        || prior.reservation.adapter_config != *config
                        || found
                    {
                        return Err(
                            "Native import recovery identity differs or is duplicated".into()
                        );
                    }
                    found = true;
                }
            }
        }
        if !found {
            return Ok(
                json!({"schema":"metaclaw.designer-native-import-recovery/1",
                "operation_id":query.operation_id,"status":"not_dispatched",
                "native_dispatches":0,"automatic_redispatch":false,
                "reason":"No native import reservation exists for this transport intent. Recovery cannot launch AEDT; a new explicit operation is required."}),
            );
        }
        self.import_native(request, config)
    }
    pub(super) fn reserved_native_bytes(&self) -> Result<u64> {
        let mut reserved = 0u64;
        for current in self.projects.values() {
            if outstanding(&current.state.native) {
                reserved = reserved.saturating_add(
                    current.state.native["operation"]["settlement_reserved_bytes"]
                        .as_u64()
                        .unwrap_or(0),
                );
            }
        }
        let parent = self.root.join("native");
        if parent.exists() {
            crate::field_view::no_links(&parent).map_err(|e| e.to_string())?;
            for item in fs::read_dir(parent).map_err(|e| e.to_string())? {
                let directory = item.map_err(|e| e.to_string())?.path();
                let path = directory.join("import-reservation.json");
                if !path.exists() {
                    continue;
                }
                let prior: ImportReservation =
                    serde_json::from_value(read_json(&path)?).map_err(|e| e.to_string())?;
                if self.projects.values().any(|c| {
                    c.entries.iter().any(|e| {
                        e.action == "native_reserved"
                            && e.request["operation_id"] == prior.reservation.operation_id
                    })
                }) {
                    continue;
                }
                if import_terminal(&directory.join("import-terminal.json"), &prior.reservation)?
                    .is_some()
                {
                    continue;
                }
                reserved = reserved.saturating_add(
                    prior
                        .reservation
                        .settlement_reserved_bytes
                        .saturating_mul(3),
                );
            }
        }
        Ok(reserved)
    }
    fn ensure_native_capacity(&self, additional: u64) -> Result<()> {
        if self
            .bytes
            .saturating_add(self.reserved_native_bytes()?)
            .saturating_add(additional)
            > MAX_TOTAL
        {
            return Err(
                "Native dispatch refused: durable settlement storage is not available".into(),
            );
        }
        Ok(())
    }
    /// Inspect a real project through the configured adapter, then adopt exactly
    /// its typed observations. The durable import reservation prevents a retry
    /// from launching another AEDT process after an uncertain response.
    pub fn import_native(
        &mut self,
        request: &Value,
        config: &NativeAdapterConfig,
    ) -> Result<Value> {
        self.admit_import()?;
        self.writable()?;
        let query: ImportRequest =
            serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
        identifier(&query.operation_id)?;
        identifier(&query.project_id)?;
        if query.title.trim().is_empty()
            || query.title.len() > 512
            || query.parameter_bounds.len() > 256
        {
            return Err("Native import title or parameter bounds exceed admission".into());
        }
        config_valid(config, &query.source_path)?;
        let admitted_source =
            native_path_spelling(fs::canonicalize(&query.source_path).map_err(|e| e.to_string())?);
        let parent = self.root.join("native");
        let mut retained = None;
        if parent.exists() {
            crate::field_view::no_links(&parent).map_err(|e| e.to_string())?;
            for directory in fs::read_dir(&parent).map_err(|e| e.to_string())? {
                let directory = directory.map_err(|e| e.to_string())?.path();
                let path = directory.join("import-reservation.json");
                if !path.exists() {
                    continue;
                }
                let prior: ImportReservation =
                    serde_json::from_value(read_json(&path)?).map_err(|e| e.to_string())?;
                if prior.schema != "metaclaw.designer-native-import-reservation/1" {
                    return Err("Unsupported retained native import reservation".into());
                }
                if prior.request.operation_id == query.operation_id {
                    if serde_json::to_value(&prior.request).map_err(|e| e.to_string())? != *request
                        || prior.reservation.adapter_config != *config
                    {
                        return Err(
                            "Native import operation ID is bound to another request/configuration"
                                .into(),
                        );
                    }
                    if retained.is_some() {
                        return Err("Duplicate native import operation identity".into());
                    }
                    retained = Some(prior.reservation);
                } else if prior.request.project_id == query.project_id {
                    if import_terminal(&directory.join("import-terminal.json"), &prior.reservation)?
                        .is_some()
                    {
                        continue;
                    }
                    let outcome = Settlement {
                        recovery: None,
                        operation_id: prior.reservation.operation_id.clone(),
                        report: read_json(&prior.reservation.report_path).unwrap_or(Value::Null),
                        worker_receipt: read_json(
                            &prior.reservation.run_directory.join("receipt.json"),
                        )
                        .unwrap_or(Value::Null),
                        error: None,
                        dispatch_refusal: None,
                        error_memory: None,
                        preflight: None,
                    };
                    if settlement_state(&prior.reservation, &outcome)?["status"] != "failed" {
                        return Err("This project has a retained native import; use its exact operation ID to reconcile it instead of dispatching another import".into());
                    }
                }
            }
        }
        let (reservation, fresh) = if let Some(reservation) = retained {
            if let Some(terminal) = import_terminal(
                &reservation
                    .run_directory
                    .parent()
                    .unwrap()
                    .join("import-terminal.json"),
                &reservation,
            )? {
                return Ok(
                    json!({"schema":"metaclaw.designer-native-import-outcome/1","status":terminal.status,
                    "operation_id":terminal.operation_id,"project_imported":false,"redispatch_allowed":false,
                    "admission_error":terminal.admission_error,"report":terminal.settlement.report}),
                );
            }
            (reservation, false)
        } else {
            if self.projects.contains_key(&query.project_id)
                || self.unavailable.contains_key(&query.project_id)
            {
                return Err("Project identity already belongs to another imported source".into());
            }
            if self.projects.len() + self.unavailable.len() >= MAX_PROJECTS {
                return Err(
                    "Native import refused before dispatch: designer project allowance exhausted"
                        .into(),
                );
            }
            let source_anchor = capture_source(&admitted_source)?;
            self.ensure_native_capacity(5 * MAX_DOCUMENT)?;
            let directory = self.native_directory()?;
            let adapter_request = json!({"schema":"metaclaw.designer-native/1","operation":"inspect",
                "project_id":query.project_id,"title":query.title,"source_revision":0,
                "source_path":admitted_source,"design_name":query.design_name,
                "output_directory":directory.join("native"),"parameter_bounds":query.parameter_bounds,"timeout_seconds":600});
            let mut reservation = self.reservation(
                json!({"project_id":query.project_id,"revision":0,"physical_revision":0}),
                query.operation_id.clone(),
                adapter_request,
                &directory,
                config,
            )?;
            reservation.source_anchor = Some(source_anchor);
            reservation.settlement_reserved_bytes = SETTLEMENT_HEADROOM;
            write_import_reservation(
                &directory.join("import-reservation.json"),
                &ImportReservation {
                    schema: "metaclaw.designer-native-import-reservation/1".into(),
                    request: query.clone(),
                    reservation: reservation.clone(),
                },
            )?;
            (reservation, true)
        };
        let settlement = if fresh {
            Self::execute_native(&reservation, None)
        } else {
            if let Some(current) = self.projects.get(&query.project_id)
                && current.entries.iter().any(|e| {
                    e.action == "native_reserved" && e.request["operation_id"] == query.operation_id
                }) {
                    if outstanding(&current.last().native) {
                        return self.native_reconcile(
                            &query.project_id,
                            &json!({
                            "operation_id":query.operation_id,"expected_revision":0}),
                        );
                    }
                    return self.get(&query.project_id);
                }
            let report = read_json(&reservation.report_path).unwrap_or(Value::Null);
            let receipt_path = reservation.run_directory.join("receipt.json");
            let worker_receipt = if receipt_path.exists() {
                read_json(&receipt_path)?
            } else {
                Value::Null
            };
            let recovery = if worker_receipt.is_null() {
                recovery::observe(&reservation, &report)?
            } else {
                None
            };
            Settlement {
                recovery,
                operation_id: query.operation_id.clone(),
                report,
                worker_receipt,
                error: None,
                dispatch_refusal: None,
                error_memory: None,
                preflight: read_json(
                    &reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("native-preflight.json"),
                )
                .ok(),
            }
        };
        let settlement = bound_settlement(&reservation, settlement);
        let state = settlement_state(&reservation, &settlement)?;
        if state["status"] != "verified" {
            if state["status"] == "failed" {
                crate::atomic_json_new(
                    &reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("import-terminal.json"),
                    &ImportTerminal {
                        schema: "metaclaw.designer-native-import-terminal/1".into(),
                        operation_id: query.operation_id.clone(),
                        status: "failed".into(),
                        settlement: settlement.clone(),
                        admission_error: None,
                    },
                )
                .map_err(|e| e.to_string())?;
            }
            return Ok(
                json!({"schema":"metaclaw.designer-native-import-outcome/1","status":state["status"],
                "operation_id":query.operation_id,"report":settlement.report,"worker_receipt":settlement.worker_receipt,
                "error":settlement.error,"project_imported":false,"redispatch_allowed":false}),
            );
        }
        let genesis = &settlement.report["import"];
        let admission = (|| {
            if genesis["project_id"] != query.project_id
                || genesis["title"] != query.title
                || genesis["binding"]["source_path"] != reservation.adapter_request["source_path"]
                || genesis["binding"]["design_name"] != query.design_name
                || genesis["binding"]["evidence_path"] != json!(reservation.report_path)
            {
                return Err(
                    "Native import observations differ from the exact requested source".into(),
                );
            }
            let source_anchor = reservation
                .source_anchor
                .as_ref()
                .ok_or("Retained native import lacks a source byte anchor")?;
            if capture_source(&admitted_source)? != *source_anchor {
                return Err("Original source differs from prelaunch byte admission".into());
            }
            let inspected_source = Path::new(
                settlement.report["observed"]["source_snapshot_path"]
                    .as_str()
                    .ok_or("Inspected source snapshot is missing")?,
            );
            let expected_source = PathBuf::from(
                reservation.adapter_request["output_directory"]
                    .as_str()
                    .ok_or("Native output directory missing")?,
            )
            .join("SOURCE.aedt");
            if inspected_source != expected_source
                || capture_source(inspected_source)? != *source_anchor
            {
                return Err(
                    "Inspected source snapshot differs from prelaunch byte admission".into(),
                );
            }
            let project = core::create(genesis).map_err(|e| e.to_string())?;
            let snapshot = core::snapshot(&project).map_err(|e| e.to_string())?;
            let mut bound = reservation.clone();
            bound.snapshot = snapshot.clone();
            import_entries_fit(genesis, &bound, &settlement)?;
            Ok::<_, String>(snapshot)
        })();
        let snapshot = match admission {
            Ok(snapshot) => snapshot,
            Err(error) => {
                crate::atomic_json_new(
                    &reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("import-terminal.json"),
                    &ImportTerminal {
                        schema: "metaclaw.designer-native-import-terminal/1".into(),
                        operation_id: query.operation_id.clone(),
                        status: "admission_failed".into(),
                        settlement: settlement.clone(),
                        admission_error: Some(error.clone()),
                    },
                )
                .map_err(|e| e.to_string())?;
                return Ok(
                    json!({"schema":"metaclaw.designer-native-import-outcome/1","status":"admission_failed","operation_id":query.operation_id,
                "project_imported":false,"redispatch_allowed":false,"admission_error":error,"report":settlement.report}),
                );
            }
        };
        self.import(genesis)?;
        let mut bound = reservation;
        bound.snapshot = snapshot;
        self.reserve_native(&query.project_id, &bound)?;
        self.settle_native(&query.project_id, settlement)
    }
    fn native_directory(&self) -> Result<PathBuf> {
        let parent = self.root.join("native");
        super::super::no_links_before_create(&parent)?;
        fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
        crate::field_view::no_links(&parent).map_err(|e| e.to_string())?;
        let count = fs::read_dir(&parent).map_err(|e| e.to_string())?.count();
        if count >= 4096 {
            return Err("Native evidence operation allowance exhausted".into());
        }
        let directory = (0..4096)
            .map(|n| parent.join(format!("n{n:04}")))
            .find(|p| !p.exists())
            .ok_or("Native evidence directory allowance exhausted")?;
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        Ok(directory)
    }
    fn reservation(
        &self,
        snapshot: Value,
        operation_id: String,
        adapter_request: Value,
        directory: &Path,
        config: &NativeAdapterConfig,
    ) -> Result<Reservation> {
        let run_directory = directory.join("worker");
        let report_path = run_directory.join("native-report.json");
        let request_path = directory.join("native-request.json");
        let mut environment = BTreeMap::new();
        environment.insert(
            "PYTHONPATH".into(),
            config.python_package_root.to_string_lossy().to_string(),
        );
        // Ignore user-site customizations while allowing the fixed package root.
        environment.insert("PYTHONNOUSERSITE".into(), "1".into());
        let worker_spec = WorkerSpec {
            schema: "metaclaw.worker.request/1".into(),
            owner: OwnerIdentity {
                case_id: snapshot["project_id"]
                    .as_str()
                    .ok_or("Project ID missing")?
                    .into(),
                run_id: operation_id.clone(),
                source_id: self.namespace_id.clone(),
                output_scope_id: "native_geometry_material_readback".into(),
            },
            execution_kind: ExecutionKind::ExtractionOnly,
            executable: config.python.clone(),
            args: vec![
                "-s".into(),
                "-m".into(),
                MODULE.into(),
                "--request".into(),
                request_path.to_string_lossy().to_string(),
                "--evidence".into(),
                report_path.to_string_lossy().to_string(),
            ],
            working_directory: config.python_package_root.clone(),
            run_directory: run_directory.clone(),
            environment,
            output: JsonOutputPolicy {
                relative_path: "native-report.json".into(),
                pointer: "/schema".into(),
                expected: json!(REPORT_SCHEMA),
            },
            leaf_worker: false,
            cooperative_cancellation: false,
        };
        worker_spec.validate().map_err(|e| e.to_string())?;
        Ok(Reservation {
            schema: "metaclaw.designer-native-reservation/1".into(),
            operation_id,
            expected_revision: snapshot["revision"].as_u64().ok_or("Revision missing")?,
            snapshot,
            adapter_request,
            adapter_config: config.clone(),
            run_directory,
            report_path,
            worker_spec,
            source_anchor: None,
            baseline_anchor: None,
            expected_effects_version: None,
            settlement_reserved_bytes: 0,
        })
    }
    fn reserve_native(&mut self, project_id: &str, reservation: &Reservation) -> Result<()> {
        let current = self.current(project_id)?;
        let entry = compact_entry(
            current.entries.len(),
            "native_reserved",
            serde_json::to_value(reservation).map_err(|e| e.to_string())?,
            Value::Null,
        );
        self.commit(project_id, entry)
    }
    fn settle_native(&mut self, project_id: &str, settlement: Settlement) -> Result<Value> {
        let current = self.current(project_id)?;
        let reservation: Reservation =
            serde_json::from_value(current.state.native["operation"].clone())
                .map_err(|e| e.to_string())?;
        let settlement = bound_settlement(&reservation, settlement);
        let entry = compact_entry(
            current.entries.len(),
            "native_settled",
            serde_json::to_value(settlement).map_err(|e| e.to_string())?,
            Value::Null,
        );
        self.commit(project_id, entry)?;
        self.get(project_id)
    }
    fn execute_native(
        reservation: &Reservation,
        baseline_source: Option<&SourceAnchor>,
    ) -> Settlement {
        let mut spawn_entered = false;
        let result = (|| {
            if let Some(baseline) = reservation.baseline_anchor.as_ref() {
                let bytes =
                    anchor_bytes(baseline_source.ok_or("Missing admitted baseline bytes")?)?;
                let source_path = reservation
                    .run_directory
                    .parent()
                    .unwrap()
                    .join("journal-source.aedt");
                use std::io::Write;
                let mut source = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(source_path)
                    .map_err(|e| e.to_string())?;
                source.write_all(&bytes).map_err(|e| e.to_string())?;
                source.sync_all().map_err(|e| e.to_string())?;
                crate::atomic_json_new(
                    &reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("journal-baseline.json"),
                    &baseline.facts,
                )
                .map_err(|e| e.to_string())?;
            }
            crate::atomic_json_new(
                &reservation
                    .run_directory
                    .parent()
                    .unwrap()
                    .join("native-request.json"),
                &reservation.adapter_request,
            )
            .map_err(|e| e.to_string())?;
            probe_adapter(reservation, &mut spawn_entered)?;
            spawn_entered = true;
            let worker =
                OwnedWorker::spawn(reservation.worker_spec.clone()).map_err(|e| e.to_string())?;
            let receipt = worker.wait().map_err(|e| e.to_string())?;
            let report = read_json(&reservation.report_path)?;
            Ok::<_, String>((
                report,
                serde_json::to_value(receipt).map_err(|e| e.to_string())?,
            ))
        })();
        let settlement = match result {
            Ok((report, worker_receipt)) => Settlement {
                recovery: None,
                operation_id: reservation.operation_id.clone(),
                report,
                worker_receipt,
                error: None,
                dispatch_refusal: None,
                error_memory: None,
                preflight: None,
            },
            Err(error) => Settlement {
                recovery: None,
                error_memory: None,
                preflight: read_json(
                    &reservation
                        .run_directory
                        .parent()
                        .unwrap()
                        .join("native-preflight.json"),
                )
                .ok(),
                operation_id: reservation.operation_id.clone(),
                report: read_json(&reservation.report_path).unwrap_or(Value::Null),
                worker_receipt: read_json(&reservation.run_directory.join("receipt.json"))
                    .unwrap_or(Value::Null),
                error: Some(error),
                dispatch_refusal: if spawn_entered {
                    None
                } else {
                    Some(DispatchRefusal {
                        schema: "metaclaw.designer-runtime-dispatch-refusal/1".into(),
                        worker_spec: reservation.worker_spec.clone(),
                        stage: "before_owned_worker_spawn".into(),
                    })
                },
            },
        };
        bound_settlement(reservation, settlement)
    }
    pub fn native_sync(
        &mut self,
        project_id: &str,
        request: &Value,
        config: &NativeAdapterConfig,
    ) -> Result<Value> {
        self.writable()?;
        self.verify_retained(project_id)?;
        let request: SyncRequest =
            serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
        identifier(&request.operation_id)?;
        let current = self.current(project_id)?;
        if let Some(previous) = current.entries.iter().find(|e| {
            e.action == "native_reserved" && e.request["operation_id"] == request.operation_id
        }) {
            if previous.request["expected_revision"] != request.expected_revision
                || previous.request["adapter_config"]
                    != serde_json::to_value(config).map_err(|e| e.to_string())?
            {
                return Err("Native operation ID is bound to another request/configuration".into());
            }
            let mut value = self.get(project_id)?;
            value["status"] = json!("replayed");
            value["requested_native_operation"] = json!({"operation_id":request.operation_id,"expected_revision":request.expected_revision});
            return Ok(value); // Never redispatch a durable reservation.
        }
        if outstanding(&current.last().native) {
            return Err(
                "Native operation unresolved; reconcile exact reservation before dispatch".into(),
            );
        }
        if current.last().project["executor_version"] != 2 {
            return Err("Compatible executor1 projects are read-only; a new native sync requires an explicit executor2 import".into());
        }
        if current.entries.len().saturating_add(2) > MAX_ENTRIES {
            return Err(
                "Native dispatch requires journal slots for reservation and settlement".into(),
            );
        }
        let snapshot = current.replay.snapshot_value().map_err(|e| e.to_string())?;
        if snapshot["revision"] != request.expected_revision {
            return Err("Native sync source revision conflict".into());
        }
        let source = Path::new(
            snapshot["binding"]["source_path"]
                .as_str()
                .ok_or("Source path missing")?,
        );
        config_valid(config, source)?;
        let (inspect, mut facts) = trusted_baseline(&current.entries)?;
        let effects = expected_effects_v2(&snapshot, &facts)?;
        self.ensure_native_capacity(3 * MAX_DOCUMENT)?;
        let directory = self.native_directory()?;
        facts["source_snapshot_path"] = json!(directory.join("journal-source.aedt"));
        let mut adapter_request = sync_projection(&snapshot, &directory.join("native"))?;
        if let Some(effects) = effects.as_ref() {
            adapter_request["expected_effects"] = effects.clone();
        }
        adapter_request["baseline_facts_path"] = json!(directory.join("journal-baseline.json"));
        let mut reservation = self.reservation(
            snapshot,
            request.operation_id,
            adapter_request,
            &directory,
            config,
        )?;
        reservation.baseline_anchor = Some(BaselineAnchor {
            inspect_operation_id: inspect.operation_id,
            facts,
        });
        reservation.expected_effects_version = effects.map(|_| 2);
        reservation.settlement_reserved_bytes = SETTLEMENT_HEADROOM;
        self.reserve_native(project_id, &reservation)?;
        let settlement = Self::execute_native(&reservation, inspect.source_anchor.as_ref());
        self.settle_native(project_id, settlement)
    }
    pub fn native_reconcile(&mut self, project_id: &str, request: &Value) -> Result<Value> {
        self.writable()?;
        self.verify_retained(project_id)?;
        let query: SyncRequest =
            serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
        let current = self.current(project_id)?;
        if !outstanding(&current.last().native) {
            return Err("There is no unresolved native reservation".into());
        }
        let reservation: Reservation =
            serde_json::from_value(current.last().native["operation"].clone())
                .map_err(|e| e.to_string())?;
        if query.operation_id != reservation.operation_id
            || query.expected_revision != reservation.expected_revision
        {
            return Err(
                "Reconciliation must name the exact reserved native operation/revision".into(),
            );
        }
        let report = read_json(&reservation.report_path).unwrap_or(Value::Null);
        let receipt_path = reservation.run_directory.join("receipt.json");
        let worker_receipt = if receipt_path.exists() {
            read_json(&receipt_path)?
        } else {
            Value::Null
        };
        let recovery = if worker_receipt.is_null() {
            recovery::observe(&reservation, &report)?
        } else {
            None
        };
        if worker_receipt.is_null() && recovery.is_none() {
            let mut state = self.get(project_id)?;
            state["recovery"] = json!({
                "status":"unknown","native_dispatches":0,"automatic_redispatch":false,
                "reason":"The worker receipt is missing. Recovery requires the bound final native cleanup report and proof that its original worker has exited. No cleanup or verification is inferred from missing evidence."
            });
            return Ok(state);
        }
        let settlement = Settlement {
            recovery,
            operation_id: query.operation_id,
            report,
            worker_receipt,
            error: None,
            dispatch_refusal: None,
            error_memory: None,
            preflight: read_json(
                &reservation
                    .run_directory
                    .parent()
                    .unwrap()
                    .join("native-preflight.json"),
            )
            .ok(),
        };
        let settlement = bound_settlement(&reservation, settlement);
        if current.last().native["settlement"]
            == serde_json::to_value(&settlement).map_err(|e| e.to_string())?
        {
            return self.get(project_id);
        }
        self.settle_native(project_id, settlement)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expected_effects_replay_version_anchor_and_forgery_checks() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        let (snapshot, facts) = effects_fixture();
        reservation.snapshot = snapshot.clone();
        reservation.baseline_anchor = Some(BaselineAnchor {
            inspect_operation_id: "original".into(),
            facts,
        });
        reservation.expected_effects_version = Some(1);
        let output = Path::new("C:/fixture/new-native");
        let expected = replay_sync_projection(&reservation, &snapshot, output).unwrap();
        reservation.adapter_request = expected.clone();
        let restored: Reservation =
            serde_json::from_value(serde_json::to_value(&reservation).unwrap()).unwrap();
        assert_eq!(
            replay_sync_projection(&restored, &snapshot, output).unwrap(),
            expected
        );
        reservation.adapter_request["expected_effects"]["translations"][0]["delta"][0] = json!(0.0);
        assert_ne!(
            replay_sync_projection(&reservation, &snapshot, output).unwrap(),
            reservation.adapter_request
        );
        reservation
            .adapter_request
            .as_object_mut()
            .unwrap()
            .remove("expected_effects");
        assert_ne!(
            replay_sync_projection(&reservation, &snapshot, output).unwrap(),
            reservation.adapter_request
        );
        reservation.adapter_request = expected;
        reservation.expected_effects_version = None;
        assert!(
            replay_sync_projection(&reservation, &snapshot, output)
                .unwrap_err()
                .contains("Unversioned")
        );
        reservation.expected_effects_version = Some(3);
        assert!(
            replay_sync_projection(&reservation, &snapshot, output)
                .unwrap_err()
                .contains("Unsupported")
        );
        reservation.expected_effects_version = Some(1);
        reservation.baseline_anchor = None;
        assert!(
            replay_sync_projection(&reservation, &snapshot, output)
                .unwrap_err()
                .contains("baseline anchor missing")
        );
        reservation.expected_effects_version = None;
        reservation
            .adapter_request
            .as_object_mut()
            .unwrap()
            .remove("expected_effects");
        assert_eq!(
            replay_sync_projection(&reservation, &snapshot, output).unwrap(),
            sync_projection(&snapshot, output).unwrap()
        );
        service.close().unwrap();
    }
    fn effects_fixture() -> (Value, Value) {
        let p = |id: &str, name: &str, value: f64| json!({"id":id,"native_name":name,"value":value,"unit":"mm","min":-100.0,"max":100.0});
        let snapshot = json!({"revision":7,"project_id":"effects","binding":{},
            "parameters":[p("x","feed_pos",12.4),p("width","W",5.0)],
            "bodies":[{"id":"inner","native_name":"Inner","material_id":"pec"}],"materials":[],
            "semantic_bindings":[{"target":{"kind":"body","id":"inner"},"role":"feed","aliases":[],
                "parameter_bindings":{"position_x":"x","width":"width"}}]});
        let facts = json!({"model_units":"mm","parameters":[
            {"native_name":"feed_pos","literal":true,"value":10.8,"unit":"mm"},
            {"native_name":"W","literal":true,"value":5.0,"unit":"mm"}],
            "bodies":[{"native_name":"Air","material_assignable":true},{"native_name":"Inner","material_assignable":true},
                {"native_name":"ReferenceLine","material_assignable":false}]});
        (snapshot, facts)
    }
    #[test]
    fn expected_effects_accumulate_original_displacement_and_preserve_full_inventory() {
        let (snapshot, facts) = effects_fixture();
        let before = (snapshot.clone(), facts.clone());
        let effects = expected_effects(&snapshot, &facts).unwrap().unwrap();
        assert_eq!(effects["source_revision"], 7);
        assert_eq!(
            effects["body_inventory"],
            json!(["Air", "Inner", "ReferenceLine"])
        );
        assert_eq!(effects["preserved_bodies"], json!(["Air", "ReferenceLine"]));
        assert_eq!(effects["allowed_changed_bodies"], json!(["Inner"]));
        assert!((effects["translations"][0]["delta"][0].as_f64().unwrap() - 0.0016).abs() < 1e-15);
        assert_eq!(effects["translations"][0]["unit"], "m");
        assert_eq!((snapshot, facts), before);
    }
    #[test]
    fn expected_effects_accept_actual_labeled_snapshot_projection_only() {
        // Use the actual public snapshot producer, which adds BodyState.label;
        // a handcrafted core Body fixture alone misses this adapter boundary.
        let project = core::create(&fixture_import()).unwrap();
        let mut snapshot = core::snapshot(&project).unwrap();
        assert!(snapshot["bodies"][0]["label"].is_string());
        snapshot["parameters"][0]["value"] = json!(12.0);
        snapshot["semantic_bindings"] = json!([{
            "target":{"kind":"body","id":"patch"},"role":"patch","aliases":[],
            "parameter_bindings":{"position_x":"L"}
        }]);
        let facts = json!({"model_units":"mm",
            "parameters":[{"native_name":"L","literal":true,"value":10.0,"unit":"mm"}],
            "bodies":[{"native_name":"Patch","material_assignable":true}]});
        let effects = expected_effects(&snapshot, &facts).unwrap().unwrap();
        assert_eq!(effects["allowed_changed_bodies"], json!(["Patch"]));
        assert!((effects["translations"][0]["delta"][0].as_f64().unwrap() - 0.002).abs() < 1e-15);
        let unchanged = snapshot.clone();
        snapshot["bodies"][0]["label"] = json!(123);
        assert!(
            expected_effects(&snapshot, &facts)
                .unwrap_err()
                .contains("label must be a string")
        );
        snapshot = unchanged;
        snapshot["bodies"][0]["unadmitted"] = json!(true);
        assert!(
            expected_effects(&snapshot, &facts)
                .unwrap_err()
                .contains("unknown field")
        );
        snapshot["bodies"][0]
            .as_object_mut()
            .unwrap()
            .remove("unadmitted");
        snapshot["bodies"][0]
            .as_object_mut()
            .unwrap()
            .remove("material_id");
        assert!(
            expected_effects(&snapshot, &facts)
                .unwrap_err()
                .contains("missing field")
        );
    }
    #[test]
    fn expected_effects_undo_material_only_and_dimension_permissions() {
        let (mut snapshot, facts) = effects_fixture();
        snapshot["parameters"][0]["value"] = json!(10.8);
        let effects = expected_effects(&snapshot, &facts).unwrap().unwrap();
        assert_eq!(effects["allowed_changed_bodies"], json!([]));
        assert_eq!(effects["preserved_bodies"], effects["body_inventory"]);
        assert_eq!(effects["translations"], json!([]));
        snapshot["parameters"][1]["value"] = json!(6.0);
        let resized = expected_effects(&snapshot, &facts).unwrap().unwrap();
        assert_eq!(resized["allowed_changed_bodies"], json!(["Inner"]));
        assert_eq!(resized["translations"], json!([]));
        snapshot
            .as_object_mut()
            .unwrap()
            .remove("semantic_bindings");
        assert!(expected_effects(&snapshot, &facts).unwrap().is_none());
    }
    #[test]
    fn expected_effects_v2_refuses_dimension_changes_including_mislabeled_translation() {
        let (snapshot, facts) = effects_fixture();
        // Unchanged dimension metadata does not block an actual translation.
        let effects = expected_effects_v2(&snapshot, &facts).unwrap().unwrap();
        assert_eq!(effects["schema"], "metaclaw.designer-geometry-effects/2");
        assert_eq!(effects["allowed_changed_bodies"], json!(["Inner"]));
        assert_eq!(effects["translations"].as_array().unwrap().len(), 1);
        assert_eq!(effects["translations"][0]["native_name"], "Inner");
        // A parameter that translates the body cannot be relabeled as a width
        // permission to bypass the per-vertex translation contract.
        let mut mislabeled = snapshot.clone();
        mislabeled["semantic_bindings"][0]["parameter_bindings"] = json!({"width":"x"});
        assert!(
            expected_effects_v2(&mislabeled, &facts)
                .unwrap_err()
                .contains("changed width mapping")
        );
        for property in ["length", "width", "thickness"] {
            let mut changed = snapshot.clone();
            changed["parameters"][1]["value"] = json!(6.0);
            changed["semantic_bindings"][0]["parameter_bindings"] = json!({"position_x":"x"});
            changed["semantic_bindings"][0]["parameter_bindings"]
                .as_object_mut()
                .unwrap()
                .insert(property.into(), json!("width"));
            // Mixed resize + translation is refused, not weakened to permission.
            assert!(
                expected_effects_v2(&changed, &facts)
                    .unwrap_err()
                    .contains(&format!("changed {property} mapping"))
            );
            changed["parameters"][0]["value"] = json!(10.8);
            assert!(expected_effects_v2(&changed, &facts).is_err());
        }
        let mut tiny_snapshot = snapshot.clone();
        let mut tiny_facts = facts.clone();
        tiny_snapshot["parameters"][1]["value"] = json!(2e-320);
        tiny_facts["parameters"][1]["value"] = json!(1e-320);
        assert!(expected_effects_v2(&tiny_snapshot, &tiny_facts).is_err());
        // Retained v1 reservations still reproduce their original resize law.
        let mut legacy = snapshot.clone();
        legacy["parameters"][1]["value"] = json!(6.0);
        let legacy_effects = expected_effects(&legacy, &facts).unwrap().unwrap();
        assert!(legacy_effects.get("schema").is_none());
        assert_eq!(legacy_effects["allowed_changed_bodies"], json!(["Inner"]));
        assert_eq!(legacy_effects["translations"], json!([]));
        let mut restored = snapshot;
        restored["parameters"][0]["value"] = json!(10.8);
        let restored = expected_effects_v2(&restored, &facts).unwrap().unwrap();
        assert_eq!(restored["allowed_changed_bodies"], json!([]));
        assert_eq!(restored["preserved_bodies"], restored["body_inventory"]);
        assert_eq!(restored["translations"], json!([]));
    }
    #[test]
    fn expected_effects_v2_replay_is_pinned_and_distinct_from_v1() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        let (snapshot, facts) = effects_fixture();
        reservation.snapshot = snapshot.clone();
        reservation.baseline_anchor = Some(BaselineAnchor {
            inspect_operation_id: "original".into(),
            facts,
        });
        reservation.expected_effects_version = Some(2);
        let output = Path::new("C:/fixture/new-native-v2");
        let expected = replay_sync_projection(&reservation, &snapshot, output).unwrap();
        assert_eq!(expected["expected_effects"]["schema"], "metaclaw.designer-geometry-effects/2");
        reservation.adapter_request = expected.clone();
        let restored: Reservation =
            serde_json::from_value(serde_json::to_value(&reservation).unwrap()).unwrap();
        assert_eq!(replay_sync_projection(&restored, &snapshot, output).unwrap(), expected);
        reservation.expected_effects_version = Some(1);
        let legacy = replay_sync_projection(&reservation, &snapshot, output).unwrap();
        assert!(legacy["expected_effects"].get("schema").is_none());
        assert_ne!(legacy, expected);
        service.close().unwrap();
    }
    #[test]
    fn expected_effects_refuse_unmapped_unassignable_and_nonliteral_parameters() {
        let (snapshot, facts) = effects_fixture();
        let mut unmapped = snapshot.clone();
        unmapped["semantic_bindings"][0]["parameter_bindings"]
            .as_object_mut()
            .unwrap()
            .remove("position_x");
        assert!(
            expected_effects(&unmapped, &facts)
                .unwrap_err()
                .contains("no explicit body effects")
        );
        let mut unassignable = facts.clone();
        unassignable["bodies"][1]["material_assignable"] = json!(false);
        assert!(
            expected_effects(&snapshot, &unassignable)
                .unwrap_err()
                .contains("not material assignable")
        );
        let mut expression = facts.clone();
        expression["parameters"][0]["literal"] = json!(false);
        assert!(
            expected_effects(&snapshot, &expression)
                .unwrap_err()
                .contains("independent")
        );
        let mut duplicate = facts.clone();
        duplicate["bodies"]
            .as_array_mut()
            .unwrap()
            .push(facts["bodies"][0].clone());
        assert!(
            expected_effects(&snapshot, &duplicate)
                .unwrap_err()
                .contains("duplicated")
        );
    }
    #[cfg(windows)]
    #[test]
    fn canonical_native_root_uses_vendor_compatible_drive_and_unc_spelling() {
        assert_eq!(
            native_path_spelling(PathBuf::from(r"\\?\C:\evidence\state")),
            PathBuf::from(r"C:\evidence\state")
        );
        assert_eq!(
            native_path_spelling(PathBuf::from(r"\\?\UNC\server\share\state")),
            PathBuf::from(r"\\server\share\state")
        );
        assert_eq!(
            native_path_spelling(PathBuf::from(r"\\?\GLOBALROOT\Device\unsafe")),
            PathBuf::from(r"\\?\GLOBALROOT\Device\unsafe")
        );
        let fixture = Fixture::new();
        let source = fixture.0.join("input.aedt");
        fs::write(&source, b"path spelling fixture").unwrap();
        let ordinary = native_path_spelling(source);
        let forward = PathBuf::from(ordinary.to_str().unwrap().replace('\\', "/"));
        assert_eq!(
            native_path_spelling(fs::canonicalize(forward).unwrap()),
            ordinary
        );
        let service = Service::open(fixture.config()).unwrap();
        assert!(!service.root.to_str().unwrap().starts_with(r"\\?\"));
        service.close().unwrap();
    }
    fn fixture_import() -> Value {
        json!({"schema":"metaclaw.designer-import/1","project_id":"native-fixture","title":"Software native-state fixture",
            "binding":{"source_path":"C:/fixture/model.aedt","project_name":"model","design_name":"HFSSDesign1",
                "native_version":"2024.2","evidence_path":"C:/fixture/observed.json","coverage":"native_parameter_material_readback",
                "baseline_facts_path":"C:/fixture/baseline.json","source_revision":"0"},
            "parameters":[{"id":"L","native_name":"L","value":10.0,"unit":"mm","min":1.0,"max":20.0}],
            "materials":[{"id":"pec","native_name":"pec"}],"bodies":[{"id":"patch","native_name":"Patch","material_id":"pec"}]})
    }
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let mut bytes = [0u8; 8];
            getrandom::fill(&mut bytes).unwrap();
            let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/designer-native-tests")
                .join(id);
            fs::create_dir_all(&root).unwrap();
            Self(fs::canonicalize(root).unwrap())
        }
        fn config(&self) -> Config {
            Config {
                root: self.0.join("state"),
            }
        }
        fn adapter(&self) -> NativeAdapterConfig {
            NativeAdapterConfig {
                python: std::env::current_exe().unwrap(),
                python_package_root: self.0.clone(),
                allowed_source_roots: vec![self.0.clone()],
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                let root = fs::canonicalize(&self.0).unwrap();
                let parent = fs::canonicalize(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("../../tmp/designer-native-tests"),
                )
                .unwrap();
                assert_eq!(root.parent(), Some(parent.as_path()));
                fs::remove_dir_all(root).unwrap();
            }
        }
    }
    fn reserved(service: &mut Service, fixture: &Fixture) -> Reservation {
        service.import(&fixture_import()).unwrap();
        let snapshot =
            core::snapshot(&service.current("native-fixture").unwrap().last().project).unwrap();
        let directory = service.native_directory().unwrap();
        let request = sync_projection(&snapshot, &directory.join("native")).unwrap();
        service
            .reservation(
                snapshot,
                "sync-fixture".into(),
                request,
                &directory,
                &fixture.adapter(),
            )
            .unwrap()
    }
    fn outcome(reservation: &Reservation, status: &str) -> Settlement {
        Settlement {
            recovery: None,
            operation_id: reservation.operation_id.clone(),
            error: None,
            dispatch_refusal: None,
            error_memory: None,
            preflight: None,
            report: json!({"schema":REPORT_SCHEMA,"request":reservation.adapter_request,"status":status,
                "analyze_called":false,"launch_attempted":true,"original_preserved":true,
                "observed":{"schema":"metaclaw.designer-native-facts/1","model_units":"mm","solution_type":"Modal",
                    "parameters":[{"native_name":"L","expression":"10mm"}],
                    "bodies":[{"native_name":"Patch","material_native_name":"pec","object_type":"Solid",
                        "bounds":[0,0,0,10,1,0.1],"vertices":[[0,0,0],[10,1,0.1]],"face_count":6,"volume":1.0}],
                    "materials":[{"native_name":"pec","properties":{"conductivity_s_m":1e30}}],"settings":{}},
                "native_output_path":PathBuf::from(reservation.adapter_request["output_directory"].as_str().unwrap()).join("model.aedt"),
                "cleanup":{"verified":true,"foreign_processes_preserved":true,"owned_processes":[{"pid":123,"creation":"software fixture"}]},
                "verification":{"parameters":true,"materials":true,"geometry":true,"preservation":true,"native_reopen":true}}),
            worker_receipt: json!({"schema":"metaclaw.worker.receipt/1","owner":reservation.worker_spec.owner,
                "exit_code":if status=="verified" {0} else {2},"output_policy_verified":status=="verified",
                "cleanup":{"worker_reaped":true,"forced_root_termination":false}}),
        }
    }
    #[test]
    fn known_prelaunch_failure_is_failed_while_missing_cleanup_is_unknown() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        let mut result = outcome(&reservation, "failed");
        assert_eq!(
            settlement_state(&reservation, &result).unwrap()["status"],
            "failed"
        );
        result.report["original_preserved"] = json!(false);
        assert_eq!(
            settlement_state(&reservation, &result).unwrap()["status"],
            "unknown"
        );
        result.report["launch_attempted"] = json!(false);
        result.report["cleanup"]["owned_processes"] = json!([]);
        assert_eq!(
            settlement_state(&reservation, &result).unwrap()["status"],
            "failed"
        );
        result
            .report
            .as_object_mut()
            .unwrap()
            .remove("launch_attempted");
        assert_eq!(
            settlement_state(&reservation, &result).unwrap()["status"],
            "unknown"
        );
        result.report["launch_attempted"] = json!(false);
        result.report["cleanup"]["verified"] = json!(false);
        assert_eq!(
            settlement_state(&reservation, &result).unwrap()["status"],
            "unknown"
        );
        service.close().unwrap();
    }
    #[test]
    fn native_verification_requires_exact_projection_cleanup_and_reaped_worker() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        let good = outcome(&reservation, "verified");
        assert_eq!(
            settlement_state(&reservation, &good).unwrap()["status"],
            "verified"
        );
        for pointer in [
            "/cleanup/verified",
            "/original_preserved",
            "/verification/native_reopen",
            "/verification/materials",
        ] {
            let mut bad = good.clone();
            *bad.report.pointer_mut(pointer).unwrap() = json!(false);
            assert_eq!(
                settlement_state(&reservation, &bad).unwrap()["status"],
                "unknown"
            );
        }
        let mut bad = good.clone();
        bad.report["request"]["source_revision"] = json!(99);
        assert_eq!(
            settlement_state(&reservation, &bad).unwrap()["status"],
            "unknown"
        );
        let mut bad = good.clone();
        bad.worker_receipt["cleanup"]["worker_reaped"] = json!(false);
        assert_eq!(
            settlement_state(&reservation, &bad).unwrap()["status"],
            "unknown"
        );
        let mut bad = good;
        bad.report["cleanup"]["owned_processes"] = json!([]);
        assert_eq!(
            settlement_state(&reservation, &bad).unwrap()["status"],
            "unknown"
        );
        service.close().unwrap();
    }
    #[test]
    fn crash_after_reservation_freezes_edits_and_never_dispatches_on_retry() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        service.close().unwrap();
        let mut reopened = Service::open(fixture.config()).unwrap();
        assert_eq!(
            reopened.get("native-fixture").unwrap()["native"]["status"],
            "unknown"
        );
        let edit = json!({"event_id":"later","expected_revision":0,"origin":{"kind":"user","instruction":"Set length","source_ref":"software fixture"},
            "decision_reads":[],"operations":[{"kind":"set_parameter","parameter_id":"L","value":12.0,"unit":"mm"}]});
        assert!(reopened.transact("native-fixture", &edit).is_err());
        let query = json!({"operation_id":"sync-fixture","expected_revision":0});
        assert_eq!(
            reopened
                .native_sync("native-fixture", &query, &fixture.adapter())
                .unwrap()["status"],
            "replayed"
        );
        assert!(!reservation.run_directory.exists());
        let recovered = reopened.native_reconcile("native-fixture", &query).unwrap();
        assert_eq!(recovered["native"]["status"], "failed");
        assert!(recovered["native"]["verified_binding"].is_null());
        assert_eq!(
            recovered["native"]["settlement"]["recovery"]["stage"],
            "before_worker_spawn"
        );
        assert!(!reservation.run_directory.exists());
        reopened.transact("native-fixture", &edit).unwrap();
        reopened.close().unwrap();
        let mut replayed = Service::open(fixture.config()).unwrap();
        assert_eq!(
            replayed.get("native-fixture").unwrap()["snapshot"]["revision"],
            1
        );
        replayed.close().unwrap();
    }
    #[test]
    fn missing_receipt_with_possible_worker_stays_unknown_without_journal_growth() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        fs::create_dir(&reservation.run_directory).unwrap();
        let before = service.current("native-fixture").unwrap().entries.len();
        let query = json!({"operation_id":"sync-fixture","expected_revision":0});
        for _ in 0..70 {
            let value = service.native_reconcile("native-fixture", &query).unwrap();
            assert!(outstanding(&value["native"]));
            assert_eq!(value["recovery"]["status"], "unknown");
        }
        assert_eq!(
            service.current("native-fixture").unwrap().entries.len(),
            before
        );
        assert!(!reservation.run_directory.join("request.json").exists());
        service.close().unwrap();
    }
    #[test]
    fn recovery_cannot_qualify_or_accept_an_unbound_report() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        let proof = recovery::observe(&reservation, &Value::Null)
            .unwrap()
            .unwrap();
        let mut settlement = outcome(&reservation, "verified");
        settlement.worker_receipt = Value::Null;
        settlement.report = Value::Null;
        settlement.recovery = Some(proof);
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "failed"
        );
        settlement.recovery.as_mut().unwrap()["operation_id"] = json!("foreign-operation");
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "unknown"
        );
        fs::create_dir_all(reservation.report_path.parent().unwrap()).unwrap();
        fs::write(&reservation.report_path, b"unreadable retained report").unwrap();
        assert!(
            recovery::observe(&reservation, &Value::Null)
                .unwrap()
                .is_none()
        );
        service.close().unwrap();
    }
    #[cfg(windows)]
    #[test]
    fn exited_exact_worker_and_final_native_cleanup_recover_as_failed_and_replay() {
        use std::process::{Command, Stdio};
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        fs::create_dir(&reservation.run_directory).unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let creation = crate::native_times(&child).unwrap().0;
        let process = crate::ProcessIdentity {
            pid: child.id(),
            parent_pid: std::process::id(),
            executable: fs::canonicalize(&reservation.worker_spec.executable).unwrap(),
            spawn_unix_ms: 1,
            os_creation_time_100ns: Some(creation),
        };
        child.wait().unwrap();
        crate::atomic_json_new(
            &reservation.run_directory.join("request.json"),
            &reservation.worker_spec,
        )
        .unwrap();
        crate::atomic_json_new(
            &reservation.run_directory.join("process-started.json"),
            &process,
        )
        .unwrap();
        let mut report = outcome(&reservation, "verified").report;
        report["supervision"] = json!({"helper_exit_code":0,"foreign_processes_preserved":true});
        fs::create_dir_all(reservation.report_path.parent().unwrap()).unwrap();
        crate::atomic_json_new(&reservation.report_path, &report).unwrap();
        let mut unbound = report.clone();
        unbound["request"]["source_revision"] = json!(100);
        assert!(recovery::observe(&reservation, &unbound).unwrap().is_none());
        let mut incomplete = report.clone();
        incomplete["cleanup"]["verified"] = json!(false);
        assert!(
            recovery::observe(&reservation, &incomplete)
                .unwrap()
                .is_none()
        );
        let result = service
            .native_reconcile(
                "native-fixture",
                &json!({"operation_id":"sync-fixture","expected_revision":0}),
            )
            .unwrap();
        assert_eq!(result["native"]["status"], "failed");
        assert!(result["native"]["verified_binding"].is_null());
        assert!(result["native"]["settlement"]["worker_receipt"].is_null());
        assert_eq!(
            result["native"]["settlement"]["recovery"]["native_dispatches"],
            0
        );
        service.close().unwrap();
        let mut reopened = Service::open(fixture.config()).unwrap();
        assert_eq!(
            reopened.get("native-fixture").unwrap()["native"]["status"],
            "failed"
        );
        reopened.close().unwrap();
    }
    #[test]
    fn source_binding_cannot_be_changed_inside_a_native_reservation() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        reservation.adapter_request["parameters"][0]["value"] = json!(18.0);
        assert!(
            service
                .reserve_native("native-fixture", &reservation)
                .is_err()
        );
        assert_eq!(
            service.get("native-fixture").unwrap()["native"]["status"],
            "unverified_import"
        );
        service.close().unwrap();
    }
    #[test]
    fn context_includes_verified_geometry_until_physics_changes_and_refuses_truncation() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        let result = outcome(&reservation, "verified");
        let expected = result.report["observed"].clone();
        service.settle_native("native-fixture", result).unwrap();
        let query = json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]});
        let context = service.context("native-fixture", &query).unwrap();
        assert_eq!(context["native"]["observation_context"]["facts"], expected);
        assert_eq!(
            context["native"]["observation_context"]["status"],
            "verified_current_physics"
        );
        assert_eq!(context["native"]["pending_operation"], Value::Null);
        let measured = serde_json::to_vec(&context).unwrap().len();
        assert!(
            service
                .context(
                    "native-fixture",
                    &json!({"max_bytes":measured-1,"task_ids":[],"resource_ids":[]})
                )
                .is_err()
        );
        let metadata = json!({"event_id":"note","expected_revision":0,"origin":{"kind":"user","instruction":"Record observation","source_ref":"software fixture"},
            "decision_reads":[],"operations":[{"kind":"set_note","note_id":"observation","text":"Keep native geometry available"}]});
        service.transact("native-fixture", &metadata).unwrap();
        let context = service.context("native-fixture", &query).unwrap();
        assert_eq!(context["native"]["observation_context"]["facts"], expected);
        assert_eq!(
            context["native"]["observation_context"]["source_revision"],
            0
        );
        assert_eq!(
            context["native"]["observation_context"]["current_source_revision"],
            1
        );
        let edit = json!({"event_id":"geometry","expected_revision":1,"origin":{"kind":"user","instruction":"Set length","source_ref":"software fixture"},
            "decision_reads":[],"operations":[{"kind":"set_parameter","parameter_id":"L","value":12.0,"unit":"mm"}]});
        service.transact("native-fixture", &edit).unwrap();
        let context = service.context("native-fixture", &query).unwrap();
        assert_eq!(
            context["native"]["observation_context"]["status"],
            "unavailable"
        );
        assert_eq!(
            context["native"]["observation_context"]["facts"],
            Value::Null
        );
        service.close().unwrap();
    }
    #[test]
    fn native_attempt_memory_survives_edits_success_reconciliation_and_restart() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let first = reserved(&mut service, &fixture);
        service.reserve_native("native-fixture", &first).unwrap();
        let mut failed = outcome(&first, "failed");
        failed.report["error"] = json!({"type":"NativeGeometryChanged","message":"The admitted parameter changes an unsupported body; keep its source parameterization."});
        service.settle_native("native-fixture", failed).unwrap();
        let edit = json!({"event_id":"geometry","expected_revision":0,"origin":{"kind":"user","instruction":"Change the admitted length","source_ref":"software fixture"},
            "decision_reads":[],"operations":[{"kind":"set_parameter","parameter_id":"L","value":12.0,"unit":"mm"}]});
        service.transact("native-fixture", &edit).unwrap();
        let query = json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]});
        let after_edit = service.context("native-fixture", &query).unwrap();
        assert_eq!(after_edit["native"]["status"], "pending_source");
        assert_eq!(after_edit["native"]["attempts"][0]["status"], "failed");
        assert_eq!(after_edit["native"]["attempts"][0]["source_revision"], 0);
        let preview = service
            .preview_undo(
                "native-fixture",
                &json!({"expected_revision":1,"target_event_id":"geometry"}),
            )
            .unwrap();
        service.commit_undo("native-fixture", &json!({"event_id":"undo-geometry","expected_revision":1,"target_event_id":"geometry",
            "origin":{"kind":"user","instruction":"Restore the source parameterization","source_ref":"software fixture"},"preview":preview})).unwrap();
        assert_eq!(
            service.context("native-fixture", &query).unwrap()["native"]["attempts"][0]["status"],
            "failed"
        );
        let mut second = reserved(&mut service, &fixture);
        second.operation_id = "second-attempt".into();
        service.reserve_native("native-fixture", &second).unwrap();
        let mut unknown = outcome(&second, "unknown");
        unknown.error = Some("Worker outcome needs exact reconciliation".into());
        service.settle_native("native-fixture", unknown).unwrap();
        service
            .settle_native("native-fixture", outcome(&second, "verified"))
            .unwrap();
        let context = service.context("native-fixture", &query).unwrap();
        assert_eq!(context["native"]["status"], "verified");
        let attempts = context["native"]["attempts"].clone();
        assert_eq!(attempts.as_array().unwrap().len(), 3);
        assert_eq!(attempts[0]["error"]["native_type"], "NativeGeometryChanged");
        assert_eq!(attempts[0]["evidence_path"], json!(first.report_path));
        assert_eq!(attempts[0]["original_preserved"], true);
        assert_eq!(attempts[0]["cleanup"]["worker_reaped"], true);
        assert_eq!(attempts[1]["status"], "unknown");
        assert_eq!(
            attempts[1]["error"]["worker_message"],
            "Worker outcome needs exact reconciliation"
        );
        assert_eq!(attempts[2]["status"], "verified");
        assert_eq!(attempts[2]["source_revision"], 2);
        assert_eq!(attempts[2]["physical_revision"], 2);
        assert_eq!(
            service.history("native-fixture").unwrap()["native_attempts"],
            attempts
        );
        let maximum = serde_json::to_vec(&context).unwrap().len() - 1;
        assert!(
            service
                .context(
                    "native-fixture",
                    &json!({"max_bytes":maximum,"task_ids":[],"resource_ids":[]})
                )
                .is_err()
        );
        service.close().unwrap();
        let mut reopened = Service::open(fixture.config()).unwrap();
        assert_eq!(
            reopened.context("native-fixture", &query).unwrap()["native"]["attempts"],
            attempts
        );
        assert_eq!(
            reopened.history("native-fixture").unwrap()["native_attempts"],
            attempts
        );
        reopened.close().unwrap();
    }
    #[test]
    fn oversized_native_failure_memory_is_explicitly_bounded_and_survives_restart() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        let mut failed = outcome(&reservation, "failed");
        failed.error = Some("x".repeat(MAX_NATIVE_ERROR_BYTES + 1));
        failed.report["error"] =
            json!({"type":"NativeError","message":"y".repeat(MAX_NATIVE_ERROR_BYTES+1)});
        service.settle_native("native-fixture", failed).unwrap();
        let attempts = service.history("native-fixture").unwrap()["native_attempts"].clone();
        assert_eq!(attempts[0]["error"]["truncated"], true);
        assert_eq!(
            attempts[0]["error"]["evidence_path"],
            json!(reservation.report_path)
        );
        assert!(
            reservation
                .run_directory
                .parent()
                .unwrap()
                .join("runtime-error.json")
                .is_file()
        );
        service
            .context(
                "native-fixture",
                &json!({"max_bytes":1048576,"task_ids":[],"resource_ids":[]}),
            )
            .unwrap();
        service.close().unwrap();
        let mut service = Service::open(fixture.config()).unwrap();
        assert_eq!(
            service.history("native-fixture").unwrap()["native_attempts"],
            attempts
        );
        service
            .context(
                "native-fixture",
                &json!({"max_bytes":1048576,"task_ids":[],"resource_ids":[]}),
            )
            .unwrap();
        assert!(
            service
                .context(
                    "native-fixture",
                    &json!({"max_bytes":1024,"task_ids":[],"resource_ids":[]})
                )
                .is_err()
        );
        service.close().unwrap();
    }

    #[test]
    fn journal_anchor_rejects_rewritten_baseline_and_materializes_original_bytes() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let original = fixture.0.join("source.aedt");
        fs::write(&original, b"original admitted native source bytes").unwrap();
        let mut inspection = reserved(&mut service, &fixture);
        inspection.adapter_request["operation"] = json!("inspect");
        inspection.source_anchor = Some(capture_source(&original).unwrap());
        service
            .reserve_native("native-fixture", &inspection)
            .unwrap();
        let mut result = outcome(&inspection, "verified");
        let external_baseline = fixture.0.join("BEFORE.json");
        let external_source = fixture.0.join("SOURCE.aedt");
        result.report["observed"]["source_snapshot_path"] = json!(external_source);
        service.settle_native("native-fixture", result).unwrap();
        fs::write(&external_baseline, b"{\"forged\":true}").unwrap();
        fs::write(&external_source, b"forged source").unwrap();
        let (retained, mut facts) =
            trusted_baseline(&service.current("native-fixture").unwrap().entries).unwrap();
        let mut sync = reserved(&mut service, &fixture);
        sync.operation_id = "second-sync".into();
        let parent = sync.run_directory.parent().unwrap();
        facts["source_snapshot_path"] = json!(parent.join("journal-source.aedt"));
        sync.adapter_request["baseline_facts_path"] = json!(parent.join("journal-baseline.json"));
        sync.baseline_anchor = Some(BaselineAnchor {
            inspect_operation_id: retained.operation_id,
            facts: facts.clone(),
        });
        sync.settlement_reserved_bytes = SETTLEMENT_HEADROOM;
        let mut forged = sync.clone();
        forged.baseline_anchor.as_mut().unwrap().facts["model_units"] = json!("m");
        assert!(
            service
                .reserve_native("native-fixture", &forged)
                .unwrap_err()
                .contains("immutable inspection")
        );
        service.reserve_native("native-fixture", &sync).unwrap();
        // A create-only request collision is a known pre-spawn refusal. No test
        // executable or solver is launched, while materialized bytes are checked.
        fs::write(parent.join("native-request.json"), b"retained collision").unwrap();
        let settlement = Service::execute_native(&sync, retained.source_anchor.as_ref());
        assert_eq!(
            settlement_state(&sync, &settlement).unwrap()["status"],
            "failed"
        );
        assert_eq!(
            fs::read(parent.join("journal-source.aedt")).unwrap(),
            b"original admitted native source bytes"
        );
        assert_eq!(
            read_json(&parent.join("journal-baseline.json")).unwrap(),
            facts
        );
        service.settle_native("native-fixture", settlement).unwrap();
        assert!(
            service.get("native-fixture").unwrap()["native"]["operation"]["source_anchor"]
                .is_null()
        );
        service.close().unwrap();
        let mut reopened = Service::open(fixture.config()).unwrap();
        let (again, _) =
            trusted_baseline(&reopened.current("native-fixture").unwrap().entries).unwrap();
        assert_eq!(
            anchor_bytes(again.source_anchor.as_ref().unwrap()).unwrap(),
            b"original admitted native source bytes"
        );
        assert_eq!(
            reopened.history("native-fixture").unwrap()["native_attempts"][1]["status"],
            "failed"
        );
        reopened.close().unwrap();
    }

    #[test]
    fn native_settlement_capacity_is_reserved_before_dispatch_and_survives_other_edits() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        reservation.adapter_request["operation"] = json!("inspect");
        reservation.settlement_reserved_bytes = SETTLEMENT_HEADROOM;
        reservation.source_anchor = Some(SourceAnchor {
            encoding: "base64".into(),
            bytes: 0,
            data: String::new(),
        });
        let mut other = fixture_import();
        other["project_id"] = json!("other");
        service.import(&other).unwrap();
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        service.bytes = MAX_TOTAL - SETTLEMENT_HEADROOM;
        assert!(
            service
                .ensure_native_capacity(1)
                .unwrap_err()
                .contains("settlement storage")
        );
        let request = json!({"event_id":"memory","expected_revision":0,"origin":{"kind":"user","instruction":"Retain note","source_ref":"test"},"decision_reads":[],
            "operations":[{"kind":"set_note","note_id":"a","text":"cannot consume reserved settlement"}]});
        assert!(
            service
                .transact("other", &request)
                .unwrap_err()
                .contains("storage allowance")
        );
        assert!(!service.failed);
        assert_eq!(
            service
                .settle_native("native-fixture", outcome(&reservation, "failed"))
                .unwrap()["native"]["status"],
            "failed"
        );
        service.close().unwrap();
    }

    fn retained_inspection(
        service: &Service,
        fixture: &Fixture,
        operation_id: &str,
        invalid_genesis: bool,
        mismatched_snapshot: bool,
    ) -> Value {
        let source = fixture.0.join("input.aedt");
        fs::write(&source, b"software fixture admitted bytes").unwrap();
        fs::create_dir_all(fixture.0.join("hfss_designer")).unwrap();
        fs::write(
            fixture.0.join("hfss_designer/native.py"),
            b"# never executed software fixture",
        )
        .unwrap();
        fs::write(fixture.0.join("hfss_designer/__init__.py"), b"").unwrap();
        let source = native_path_spelling(fs::canonicalize(source).unwrap());
        let query = json!({"operation_id":operation_id,"project_id":"native-fixture","title":"Software native-state fixture","source_path":source,
            "design_name":"HFSSDesign1","parameter_bounds":[{"native_name":"L","min":1.0,"max":20.0,"unit":"mm"}]});
        let directory = service.native_directory().unwrap();
        let adapter = json!({"schema":"metaclaw.designer-native/1","operation":"inspect","project_id":"native-fixture","title":"Software native-state fixture","source_revision":0,
            "source_path":source,"design_name":"HFSSDesign1","output_directory":directory.join("native"),"parameter_bounds":query["parameter_bounds"],"timeout_seconds":600});
        let mut reservation = service
            .reservation(
                json!({"project_id":"native-fixture","revision":0,"physical_revision":0}),
                operation_id.into(),
                adapter,
                &directory,
                &fixture.adapter(),
            )
            .unwrap();
        reservation.source_anchor = Some(capture_source(&source).unwrap());
        reservation.settlement_reserved_bytes = SETTLEMENT_HEADROOM;
        crate::atomic_json_new(
            &directory.join("import-reservation.json"),
            &ImportReservation {
                schema: "metaclaw.designer-native-import-reservation/1".into(),
                request: serde_json::from_value(query.clone()).unwrap(),
                reservation: reservation.clone(),
            },
        )
        .unwrap();
        fs::create_dir_all(directory.join("native")).unwrap();
        fs::create_dir_all(&reservation.run_directory).unwrap();
        fs::write(
            directory.join("native/SOURCE.aedt"),
            if mismatched_snapshot {
                b"different bytes".as_slice()
            } else {
                b"software fixture admitted bytes".as_slice()
            },
        )
        .unwrap();
        let mut genesis = fixture_import();
        genesis["binding"]["source_path"] = json!(source);
        genesis["binding"]["evidence_path"] = json!(reservation.report_path);
        genesis["binding"]["baseline_facts_path"] = json!(directory.join("native/BEFORE.json"));
        if invalid_genesis {
            genesis["parameters"][0]["min"] = json!(25.0);
        }
        let mut settlement = outcome(&reservation, "verified");
        settlement.report["import"] = genesis;
        settlement.report["observed"]["source_snapshot_path"] =
            json!(directory.join("native/SOURCE.aedt"));
        crate::atomic_json_new(&reservation.report_path, &settlement.report).unwrap();
        crate::atomic_json_new(
            &reservation.run_directory.join("receipt.json"),
            &settlement.worker_receipt,
        )
        .unwrap();
        query
    }

    #[test]
    fn inspected_byte_mismatch_and_invalid_typed_import_are_terminal_then_correctable_without_redispatch()
     {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mismatch = retained_inspection(&service, &fixture, "mismatched-bytes", false, true);
        let failed = service
            .import_native(&mismatch, &fixture.adapter())
            .unwrap();
        assert_eq!(failed["status"], "admission_failed");
        assert!(
            failed["admission_error"]
                .as_str()
                .unwrap()
                .contains("Inspected source snapshot differs")
        );
        assert!(service.projects.is_empty());
        assert_eq!(
            service
                .import_native(&mismatch, &fixture.adapter())
                .unwrap()["status"],
            "admission_failed"
        );
        let invalid = retained_inspection(&service, &fixture, "invalid-bounds", true, false);
        assert_eq!(
            service.import_native(&invalid, &fixture.adapter()).unwrap()["status"],
            "admission_failed"
        );
        let corrected = retained_inspection(&service, &fixture, "corrected-bounds", false, false);
        let imported = service
            .import_native(&corrected, &fixture.adapter())
            .unwrap();
        assert_eq!(imported["native"]["status"], "verified");
        assert_eq!(
            imported["native"]["operation"]["source_anchor"]["data_omitted"],
            true
        );
        assert!(
            imported["native"]["operation"]["source_anchor"]
                .get("data")
                .is_none()
        );
        service.close().unwrap();
        let mut reopened = Service::open(fixture.config()).unwrap();
        assert_eq!(
            reopened
                .import_native(&corrected, &fixture.adapter())
                .unwrap()["native"]["status"],
            "verified"
        );
        reopened.close().unwrap();
    }

    #[test]
    fn anchored_import_document_overflow_refuses_before_project_adoption() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        reservation.source_anchor = Some(SourceAnchor {
            encoding: "base64".into(),
            bytes: MAX_SOURCE_BYTES,
            data: STANDARD.encode(vec![0; MAX_SOURCE_BYTES as usize]),
        });
        reservation.snapshot["oversize_software_fixture"] = json!("x".repeat(6 * 1024 * 1024));
        let settlement = outcome(&reservation, "verified");
        assert!(
            import_entries_fit(&fixture_import(), &reservation, &settlement)
                .unwrap_err()
                .contains("16 MiB")
        );
        assert_eq!(service.current("native-fixture").unwrap().entries.len(), 1);
        assert!(!reservation.run_directory.exists());
        service.close().unwrap();
    }

    #[test]
    fn oversized_prelaunch_import_reservation_never_writes_or_dispatches() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        reservation.source_anchor = Some(SourceAnchor {
            encoding: "base64".into(),
            bytes: MAX_SOURCE_BYTES,
            data: STANDARD.encode(vec![0; MAX_SOURCE_BYTES as usize]),
        });
        let bounds = vec![json!({"unadmitted_large_field":"x".repeat(3*1024*1024)})];
        reservation.adapter_request["parameter_bounds"] = json!(bounds);
        let record = ImportReservation {
            schema: "metaclaw.designer-native-import-reservation/1".into(),
            request: ImportRequest {
                operation_id: "large".into(),
                project_id: "large".into(),
                title: "Software capacity fixture".into(),
                source_path: fixture.0.join("input.aedt"),
                design_name: "HFSSDesign1".into(),
                parameter_bounds: bounds,
            },
            reservation,
        };
        let path = fixture.0.join("oversized-import-reservation.json");
        assert!(
            write_import_reservation(&path, &record)
                .unwrap_err()
                .contains("import-reservation bound")
        );
        assert!(!path.exists());
        assert!(!record.reservation.run_directory.exists());
        service.close().unwrap();
    }

    #[test]
    fn anchored_legacy_project_allows_exact_read_retry_but_refuses_new_native_sync() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let mut reservation = reserved(&mut service, &fixture);
        reservation.adapter_request["operation"] = json!("inspect");
        reservation.source_anchor = Some(SourceAnchor {
            encoding: "base64".into(),
            bytes: 0,
            data: String::new(),
        });
        service
            .reserve_native("native-fixture", &reservation)
            .unwrap();
        service
            .settle_native("native-fixture", outcome(&reservation, "verified"))
            .unwrap();
        let mut legacy_project = service
            .current("native-fixture")
            .unwrap()
            .state
            .project
            .clone();
        legacy_project["executor_version"] = json!(1);
        service.close().unwrap();
        let legacy = Entry {
            schema: LEGACY_ENTRY_SCHEMA.into(),
            sequence: 0,
            action: "import".into(),
            request: fixture_import(),
            executor_version: None,
            event: Value::Null,
            outcome: Value::Null,
            project: legacy_project,
            native: initial_native(),
        };
        fs::write(
            fixture.config().root.join("p0000/00000000.json"),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();
        let mut service = Service::open(fixture.config()).unwrap();
        trusted_baseline(&service.current("native-fixture").unwrap().entries).unwrap();
        let retry = service
            .native_sync(
                "native-fixture",
                &json!({"operation_id":reservation.operation_id,"expected_revision":0}),
                &fixture.adapter(),
            )
            .unwrap();
        assert_eq!(retry["status"], "replayed");
        assert!(
            service
                .native_sync(
                    "native-fixture",
                    &json!({"operation_id":"new-native","expected_revision":0}),
                    &fixture.adapter()
                )
                .unwrap_err()
                .contains("executor1")
        );
        service.close().unwrap();
    }

    #[test]
    fn full_project_namespace_refuses_native_import_before_evidence_or_worker_creation() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        for n in 0..MAX_PROJECTS {
            let mut import = fixture_import();
            import["project_id"] = json!(format!("project{n}"));
            service.import(&import).unwrap();
        }
        let source = fixture.0.join("input.aedt");
        fs::write(&source, b"software fixture only").unwrap();
        fs::create_dir_all(fixture.0.join("hfss_designer")).unwrap();
        fs::write(fixture.0.join("hfss_designer/native.py"), b"# no launch").unwrap();
        fs::write(fixture.0.join("hfss_designer/__init__.py"), b"").unwrap();
        let request = json!({"operation_id":"extra","project_id":"extra","title":"Full namespace","source_path":source,"design_name":"HFSSDesign1","parameter_bounds":[]});
        assert!(
            service
                .import_native(&request, &fixture.adapter())
                .unwrap_err()
                .contains("before dispatch")
        );
        assert!(!service.root.join("native").exists());
        service.close().unwrap();
    }
    #[test]
    fn import_probe_failure_reaps_owned_probe_and_never_starts_native_worker() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        fs::create_dir_all(fixture.0.join("hfss_designer")).unwrap();
        fs::write(
            fixture.0.join("hfss_designer/native.py"),
            b"# software fixture",
        )
        .unwrap();
        let settlement = Service::execute_native(&reservation, None);
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "failed"
        );
        let receipt = read_json(
            &reservation
                .run_directory
                .parent()
                .unwrap()
                .join("adapter-probe/receipt.json"),
        )
        .unwrap();
        assert_eq!(receipt["worker_reaped"], true);
        assert_eq!(receipt["native_launch_allowed"], false);
        assert!(!reservation.run_directory.exists());
        service.close().unwrap();
    }

    #[test]
    fn preflight_sidecar_requires_exact_paths_and_reaped_unforced_worker() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        let reservation = reserved(&mut service, &fixture);
        let mut settlement = outcome(&reservation, "failed");
        settlement.report = Value::Null;
        settlement.preflight = Some(
            json!({"schema":"metaclaw.designer-native-preflight/1","status":"failed","stage":"before_helper_start",
            "request_path":reservation.run_directory.parent().unwrap().join("native-request.json"),"evidence_path":reservation.report_path,
            "request":null,"launch_attempted":false,"helper_started":false,"error":{"type":"ValueError","message":"Malformed request"}}),
        );
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "failed"
        );
        settlement.report = json!({"status":"unknown"});
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "unknown"
        );
        settlement.report = Value::Null;
        settlement.preflight.as_mut().unwrap()["evidence_path"] = json!("another-report.json");
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "unknown"
        );
        settlement.preflight.as_mut().unwrap()["evidence_path"] = json!(reservation.report_path);
        settlement.worker_receipt["cleanup"]["forced_root_termination"] = json!(true);
        assert_eq!(
            settlement_state(&reservation, &settlement).unwrap()["status"],
            "unknown"
        );
        service.close().unwrap();
    }

    #[test]
    fn retained_runtime_error_marks_exact_character_prefix_truncation() {
        let fixture = Fixture::new();
        let mut service = Service::open(fixture.config()).unwrap();
        for (message, expected) in [
            ("x".repeat(3 * 1024 * 1024), true),
            ("é".repeat(1536 * 1024), false),
            ("🧪".repeat(4096), false),
        ] {
            let reservation = reserved(&mut service, &fixture);
            let mut settlement = outcome(&reservation, "failed");
            settlement.error = Some(message.clone());
            let bounded = bound_settlement(&reservation, settlement);
            assert!(bounded.error.as_ref().unwrap().len() < 2048);
            assert_eq!(
                serde_json::to_value(bound_settlement(&reservation, bounded.clone())).unwrap(),
                serde_json::to_value(&bounded).unwrap()
            );
            let details = read_json(
                &reservation
                    .run_directory
                    .parent()
                    .unwrap()
                    .join("runtime-error.json"),
            )
            .unwrap();
            assert_eq!(details["truncated"], expected);
            assert_eq!(details["original_bytes"], message.len());
            assert_eq!(
                details["message"].as_str().unwrap(),
                message
                    .chars()
                    .take(MAX_DOCUMENT as usize / 8)
                    .collect::<String>()
            );
        }
        service.close().unwrap();
    }
}
