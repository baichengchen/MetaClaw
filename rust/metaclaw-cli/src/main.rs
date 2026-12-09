//! Thin local dispatch. Solver numerical work remains in the retained workers.
#![forbid(unsafe_code)]
mod designer;
mod hfss_api;
use metaclaw_contracts::ApiError;
use metaclaw_runtime::{OwnedWorker, WorkerSpec};
use std::{fs, path::PathBuf, process::ExitCode};

fn run() -> Result<bool, ApiError> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [command, path] if command == "designer-serve" => {
            designer::serve(&PathBuf::from(path))?;
            Ok(true)
        }
        [command, path] if command == "designer" => {
            let receipt = designer::execute(&PathBuf::from(path))?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            let native_action = matches!(
                receipt["action"].as_str(),
                Some("native_sync" | "native_reconcile" | "import_native")
            );
            Ok(!native_action || receipt["result"]["native"]["status"] == "verified")
        }
        [command, path] if command == "hfss-api" => {
            let receipt = hfss_api::execute(&PathBuf::from(path))?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(receipt.succeeded())
        }
        [command, session, output] if command == "validate-session" => {
            let receipt = metaclaw_runtime::session::validate_session_to_file(
                &PathBuf::from(session),
                &PathBuf::from(output),
            )?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(true)
        }
        [command, path] if command == "run-worker" => {
            let spec: WorkerSpec = serde_json::from_slice(&fs::read(path)?)?;
            let receipt = OwnedWorker::spawn(spec)?.wait()?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(receipt.output_policy_verified && receipt.exit_code == Some(0))
        }
        [command, path] if command == "validate-worker" => {
            let spec: WorkerSpec = serde_json::from_slice(&fs::read(path)?)?;
            spec.validate()?;
            println!(
                "{{\"schema\":\"metaclaw.worker.validation/1\",\"valid\":true,\"native_execution\":false}}"
            );
            Ok(true)
        }
        [command, device, path] if command == "cuda-fence-diagnostic" => {
            let device = device
                .parse()
                .map_err(|_| ApiError::invalid("device must be an integer"))?;
            let receipt = metaclaw_cuda::driver::fence_diagnostic(device, 1024 * 1024)?;
            metaclaw_runtime::atomic_json_new(&PathBuf::from(path), &receipt)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
            Ok(true)
        }
        [command] if command == "capabilities" => {
            println!(
                "{}",
                serde_json::json!({"schema":"metaclaw.rust.capabilities/1",
                "scope":"incremental host/runtime slice","worker_runtime":true,"cuda_explicit_fence_diagnostic":true,
                "rust_harp_propagation":true,"rust_harp_entrypoint":"metaclaw-harp-worker","migrated_hfss_client":"metaclaw-hfss via explicit hfss-api backend selection","hfss_api_backends":{"schema_1":"explicit legacy Python client","schema_2":"Rust native preparation, live readback and retained-result extraction; no Analyze","schema_3":"durable shared native HfssClient; saved extraction, recovery, replay and close; no Analyze"},"explicit_session_validation":true,
                "personalized_designer":{"entrypoint":"designer REQUEST.json","schema":"metaclaw.designer.command/1","project_kind":"imported_hfss","persistent_memory":true,"typed_edits":true,"selective_undo":true,"native_executor":"trusted_operator_configuration"},"scientific_qualification":false,"publication":false})
            );
            Ok(true)
        }
        _ => Err(ApiError::invalid(
            "Usage: metaclaw-native capabilities | designer REQUEST.json | designer-serve CONFIG.json | hfss-api REQUEST.json | validate-worker SPEC.json | run-worker SPEC.json | validate-session SESSION OUTPUT.json | cuda-fence-diagnostic DEVICE OUTPUT.json",
        )),
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!(
                "{}",
                serde_json::to_string(&error).unwrap_or_else(|_| error.to_string())
            );
            ExitCode::FAILURE
        }
    }
}
