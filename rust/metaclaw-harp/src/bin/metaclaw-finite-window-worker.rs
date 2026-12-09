//! Original finite-window CPU caller. Trusted deployment selects the immutable
//! artifact/evidence; client queries remain path-free and exact-point admitted.
use metaclaw_harp::whole_device::{
    original::{Limits as ArtifactLimits, OriginalFamily},
    preparation::Limits as ModelLimits,
    protocol::{self, emit, object, seconds, size, text},
    window,
    window_evidence::WindowEvidence,
    window_worker::{Limits, Session},
    worker,
};
use serde_json::json;
use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Instant,
};
fn run() -> Result<(), String> {
    let args = std::env::args_os().collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: metaclaw-finite-window-worker CONFIG.json NEW_SESSION_DIRECTORY".into(),
        );
    }
    let started = Instant::now();
    let config = worker::read_configuration(&PathBuf::from(&args[1]))?;
    object(
        &config,
        &[
            "schema",
            "package_identity",
            "model_path",
            "bundle_path",
            "family_id",
            "mode",
            "implementation",
            "device",
            "precision",
            "limits",
        ],
    )?;
    if config["schema"] != "metaclaw.finite-window-worker-config/1"
        || !worker::safe_id(text(&config, "package_identity")?)
        || config["mode"] != "reduced"
        || config["implementation"] != "whole_device_window"
        || config["device"] != "cpu"
        || config["precision"] != "float64"
    {
        return Err(
            "only explicit reduced/whole_device_window CPU FP64 deployment is supported".into(),
        );
    }
    let limits = &config["limits"];
    object(
        limits,
        &[
            "artifact_bytes",
            "array_bytes",
            "model_workspace_bytes",
            "window_workspace_bytes",
            "maximum_rank",
            "maximum_samples",
            "output_bytes",
            "maximum_queries",
            "query_seconds",
            "session_seconds",
        ],
    )?;
    let session_seconds = seconds(limits, "session_seconds")?;
    let query_seconds = seconds(limits, "query_seconds")?;
    let numerical = window::Limits {
        maximum_workspace_bytes: size(limits, "window_workspace_bytes", 1 << 20, 512 << 20)?,
        maximum_samples: size(limits, "maximum_samples", 1, 1_000_000)?,
        ..window::Limits::default()
    };
    let artifact = ArtifactLimits {
        maximum_file_bytes: size(limits, "artifact_bytes", 1 << 20, 512 << 20)?,
        maximum_array_bytes: size(limits, "array_bytes", 1 << 20, 512 << 20)?,
        model: ModelLimits {
            maximum_owned_bytes: size(limits, "model_workspace_bytes", 1 << 20, 512 << 20)?,
            ..ModelLimits::default()
        },
    };
    let model_path = PathBuf::from(text(&config, "model_path")?);
    let bundle_path = PathBuf::from(text(&config, "bundle_path")?);
    if !model_path.is_absolute() || !bundle_path.is_absolute() {
        return Err("absolute trusted artifact paths required".into());
    }
    // Retained archive compatibility links may occur above the read-only input.
    // Record their resolved paths; original intrinsic artifact verification and
    // exact family/bundle binding still execute on the opened files.
    let model_path = model_path.canonicalize().map_err(|e| e.to_string())?;
    let bundle_path = bundle_path.canonicalize().map_err(|e| e.to_string())?;
    let model = OriginalFamily::load(&model_path, text(&config, "family_id")?, artifact)?;
    if model.coefficients().rank() > size(limits, "maximum_rank", 1, 1024)? {
        return Err("model rank exceeds deployment budget".into());
    }
    let loaded = started.elapsed().as_secs_f64();
    let evidence = WindowEvidence::load(&bundle_path, &model)?;
    let admitted = started.elapsed().as_secs_f64();
    if admitted >= session_seconds {
        return Err("session deadline exhausted by admission".into());
    }
    let admission = json!({"schema":"metaclaw.finite-window-worker-admission/1","model_path":model_path,"bundle_path":bundle_path,"model_id":model.model_id(),"family_id":model.coefficients().family_id(),"artifact_bytes":model.archive_bytes(),"model_load_s":loaded,"load_and_admission_s":admitted,"rank":model.coefficients().rank(),"electric_rank":evidence.electric_rank(),"sample_count":evidence.source().len(),"dt_s":evidence.dt(),"exact_point_policy":"validated_points","physical_convergence":"not_established","mathematical_certificate":false,"full_grid_steps":0,"gpu_calls":0});
    let mut session = Session::new(
        &model,
        &evidence,
        &PathBuf::from(&args[2]),
        Limits {
            numerical,
            maximum_output_bytes: size(limits, "output_bytes", 16384, 1 << 30)?,
            maximum_queries: size(limits, "maximum_queries", 1, 1024)?,
            query_seconds,
            session_seconds: session_seconds - admitted,
        },
        admission.clone(),
    )?;
    let out = Arc::new(Mutex::new(io::stdout()));
    emit(
        &out,
        &json!({"event":"ready","worker_profile":"finite_window_cpu","numerical_runtime":"rust","package_identity":config["package_identity"],"pid":std::process::id(),"admission":admission,"family":metaclaw_harp::whole_device::window_evaluator::describe(&model,&evidence),"no_full_grid_arrays_retained":true,"accuracy_qualified":false,"startup_to_ready_s":started.elapsed().as_secs_f64(),"actual_mode":"reduced","implementation_mode":"whole_device_window","actual_device":"cpu","precision":"float64/complex128","physical_convergence":"not_established","native_alternatives_supported":false}),
    )?;
    protocol::serve(&mut session, out)
}
fn main() {
    if let Err(error) = run() {
        let _ = emit(
            &Arc::new(Mutex::new(io::stdout())),
            &json!({"event":"fatal","error":error,"physical_convergence":"not_established"}),
        );
        std::process::exit(1);
    }
}
