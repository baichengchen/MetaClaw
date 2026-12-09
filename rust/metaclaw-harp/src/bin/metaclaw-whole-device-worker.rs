//! Resident CPU whole-device harmonic response. The deployment config is local
//! owner input; solve messages contain only the original path-free query.
use metaclaw_harp::whole_device::protocol::{self, emit, object, pair, seconds, size, text};
use metaclaw_harp::whole_device::{
    artifact::{Binding, Limits as ArtifactLimits},
    deployment::{self, Limits as DeploymentLimits},
    native::Limits as NativeLimits,
    response::Limits as ResponseLimits,
    worker::{self, Limits as WorkerLimits, Session},
};
use serde_json::json;
use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 3 {
        return Err("usage: metaclaw-whole-device-worker CONFIG.json NEW_SESSION_DIRECTORY".into());
    }
    let config_path = PathBuf::from(&args[1]);
    let config = worker::read_configuration(&config_path)?;
    object(
        &config,
        &[
            "schema",
            "package_identity",
            "artifact_directory",
            "artifact_binding",
            "width_family",
            "limits",
        ],
    )?;
    if config["schema"] != "metaclaw.whole-device-worker-config/1"
        || !worker::safe_id(text(&config, "package_identity")?)
    {
        return Err("deployment schema/package identity".into());
    }
    let b = &config["artifact_binding"];
    object(
        b,
        &[
            "artifact_id",
            "family_id",
            "frequency_band_hz",
            "online_contract",
            "physical_input",
            "provenance",
        ],
    )?;
    let binding = Binding {
        artifact_id: text(b, "artifact_id")?,
        family_id: text(b, "family_id")?,
        frequency_band_hz: pair(&b["frequency_band_hz"])?,
        online_contract: &b["online_contract"],
        physical_input: &b["physical_input"],
        provenance: &b["provenance"],
    };
    let width = &config["width_family"];
    object(width, &["insert_id", "interval_mm"])?;
    let l = &config["limits"];
    object(
        l,
        &[
            "physical_workspace_bytes",
            "native_workspace_bytes",
            "artifact_workspace_bytes",
            "artifact_bytes",
            "response_workspace_bytes",
            "output_bytes",
            "session_seconds",
            "query_seconds",
            "maximum_queries",
        ],
    )?;
    let physical = size(l, "physical_workspace_bytes", 1 << 20, 2 << 30)?;
    let native = size(l, "native_workspace_bytes", 1 << 20, 2 << 30)?;
    let artifact = size(l, "artifact_workspace_bytes", 1 << 20, 2 << 30)?;
    let artifact_bytes = size(l, "artifact_bytes", 1 << 20, 4 << 30)?;
    let response = size(l, "response_workspace_bytes", 1 << 20, 512 << 20)?;
    let started = Instant::now();
    let session_seconds = seconds(l, "session_seconds")?;
    let admitted = deployment::load(
        &PathBuf::from(text(&config, "artifact_directory")?),
        &binding,
        text(width, "insert_id")?,
        pair(&width["interval_mm"])?,
        DeploymentLimits {
            physical_workspace_bytes: physical,
            native: NativeLimits {
                maximum_workspace_bytes: native,
                ..NativeLimits::default()
            },
            artifact: ArtifactLimits {
                maximum_workspace_bytes: artifact,
                maximum_file_bytes: artifact_bytes,
                maximum_total_bytes: artifact_bytes,
                ..ArtifactLimits::default()
            },
        },
        || started.elapsed().as_secs_f64() >= session_seconds,
    )?;
    let limits = WorkerLimits {
        response: ResponseLimits {
            maximum_workspace_bytes: response,
            ..ResponseLimits::default()
        },
        maximum_output_bytes: size(l, "output_bytes", 8192, 1 << 30)?,
        maximum_queries: size(l, "maximum_queries", 1, 1024)?,
        query_seconds: seconds(l, "query_seconds")?,
        session_seconds: (session_seconds - started.elapsed().as_secs_f64()).max(0.),
    };
    let mut session = Session::new(&admitted, &PathBuf::from(&args[2]), limits)?;
    let out = Arc::new(Mutex::new(io::stdout()));
    emit(
        &out,
        &json!({"event":"ready","worker_profile":"whole_device_rom_cpu","numerical_runtime":"rust","package_identity":config["package_identity"],"pid":std::process::id(),"family":session.description(),"admission":admitted.cost,"startup_to_ready_s":started.elapsed().as_secs_f64(),"no_full_grid_arrays_retained":true,"accuracy_qualified":false}),
    )?;
    protocol::serve(&mut session, out)
}

fn main() {
    if let Err(error) = run() {
        let _ = emit(
            &Arc::new(Mutex::new(io::stdout())),
            &json!({"event":"fatal","error":error,"accuracy_qualified":false}),
        );
        std::process::exit(1);
    }
}
