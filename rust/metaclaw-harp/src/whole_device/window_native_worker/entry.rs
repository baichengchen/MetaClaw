//! Trusted fixed-query deployment entrypoint; no process or Python fallback.
use super::{Limits, Session};
use crate::{
    float64::session::Session as Native,
    scene::{float64::candidates::Candidates, modes::Policy},
    whole_device::{
        original::{Limits as ArtifactLimits, OriginalFamily},
        preparation::Limits as ModelLimits,
        protocol::{self, emit, object, seconds, size, text},
        window_evidence::WindowEvidence,
        window_native::Prepared,
        window_payload,
        worker::{self, checked, write},
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

struct Launch<'a> {
    config: &'a Value,
    physical: &'a Value,
    model: &'a OriginalFamily,
    root: &'a Path,
    out: protocol::Output,
    limits: Limits,
    start: Instant,
}
impl Launch<'_> {
    fn serve(
        &self,
        native: Native<'_>,
        qualification: Value,
        remaining: usize,
    ) -> Result<(), String> {
        let elapsed = self.start.elapsed().as_secs_f64();
        if elapsed + self.limits.query_seconds > self.limits.session_seconds {
            return Err("native preparation/qualification exhausted session budget".into());
        }
        let limits = Limits {
            session_seconds: self.limits.session_seconds - elapsed,
            maximum_output_bytes: remaining,
            ..self.limits
        };
        let admission = json!({"schema":"metaclaw.finite-window-native-admission/1","model_id":self.model.model_id(),"family_id":self.model.coefficients().family_id(),"physical":self.physical,"qualification":qualification,"load_and_admission_s":elapsed,"preparation_includes_qualification":true,"physical_convergence":"not_established"});
        let actual = native.mode().to_owned();
        let mut session = Session::new(
            native,
            &self.root.join("worker"),
            &self.config["query"],
            limits,
            admission.clone(),
        )?;
        emit(
            &self.out,
            &json!({"event":"ready","worker_profile":"finite_window_native_cpu","numerical_runtime":"rust","package_identity":self.config["package_identity"],"pid":std::process::id(),"admission":admission,"actual_mode":actual,"requested_mode":self.config["mode"],"actual_device":"cpu","precision":"float64/complex128","startup_to_ready_s":self.start.elapsed().as_secs_f64(),"query":self.config["query"],"full_grid_dynamic_state_retained":true,"physical_convergence":"not_established","whole_device_selector_supported":false}),
        )?;
        protocol::serve(&mut session, self.out.clone())
    }
}

pub fn run(configuration: &Path, root: &Path, out: protocol::Output) -> Result<(), String> {
    let start = Instant::now();
    let config = worker::read_configuration(configuration)?;
    object(
        &config,
        &[
            "schema",
            "package_identity",
            "model_path",
            "bundle_path",
            "family_id",
            "mode",
            "device",
            "precision",
            "query",
            "native_response",
            "limits",
        ],
    )?;
    if config["schema"] != "metaclaw.finite-window-native-worker-config/1"
        || !worker::safe_id(text(&config, "package_identity")?)
        || config["device"] != "cpu"
        || config["precision"] != "float64"
        || !matches!(
            config["mode"].as_str(),
            Some("direct" | "hybrid" | "hybrid_response")
        )
    {
        return Err("fixed-query CPU FP64 native deployment required".into());
    }
    let l = &config["limits"];
    object(
        l,
        &[
            "artifact_bytes",
            "array_bytes",
            "model_workspace_bytes",
            "native_host_bytes",
            "native_workspace_bytes",
            "maximum_rank",
            "output_bytes",
            "maximum_queries",
            "query_seconds",
            "session_seconds",
        ],
    )?;
    let limits = Limits {
        maximum_output_bytes: size(l, "output_bytes", 128 << 10, 1 << 30)?,
        maximum_queries: size(l, "maximum_queries", 1, 1024)?,
        query_seconds: seconds(l, "query_seconds")?,
        session_seconds: seconds(l, "session_seconds")?,
    };
    limits.validate()?;
    let workspace = size(l, "native_workspace_bytes", 1 << 20, 2usize << 30)?;
    let host = size(l, "native_host_bytes", 1 << 20, 2usize << 30)?;
    let artifact = ArtifactLimits {
        maximum_file_bytes: size(l, "artifact_bytes", 1 << 20, 512 << 20)?,
        maximum_array_bytes: size(l, "array_bytes", 1 << 20, 512 << 20)?,
        model: ModelLimits {
            maximum_owned_bytes: size(l, "model_workspace_bytes", 1 << 20, 512 << 20)?,
            ..ModelLimits::default()
        },
    };
    let resolve = |key: &str| -> Result<PathBuf, String> {
        let p = PathBuf::from(text(&config, key)?);
        if !p.is_absolute() {
            return Err("absolute immutable artifact path required".into());
        }
        p.canonicalize().map_err(|e| e.to_string())
    };
    let model_path = resolve("model_path")?;
    let bundle_path = resolve("bundle_path")?;
    let model = OriginalFamily::load(&model_path, text(&config, "family_id")?, artifact)?;
    if model.coefficients().rank() > size(l, "maximum_rank", 1, 1024)? {
        return Err("native model rank budget".into());
    }
    let evidence = WindowEvidence::load(&bundle_path, &model)?;
    if config["mode"] != "direct"
        && config["native_response"]
            != evidence
                .bundle()
                .get("native_response")
                .cloned()
                .unwrap_or(Value::Null)
    {
        return Err("native local policy differs from the immutable original bundle".into());
    }
    let physical = Prepared::new(&model, &evidence, &config["query"], host)?;
    let mut policy_input = json!({"harp_mode":config["mode"]});
    if !config["native_response"].is_null() {
        policy_input["native_response"] = config["native_response"].clone();
    }
    let policy = Policy::parse(&policy_input)?;
    checked(root.parent().ok_or("run parent")?)?;
    if !root.is_absolute()
        || root
            .file_name()
            .and_then(|v| v.to_str())
            .is_none_or(|v| !worker::safe_id(v))
    {
        return Err("safe new absolute native run root required".into());
    }
    fs::create_dir(root).map_err(|e| e.to_string())?;
    checked(root)?;
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let mut failure_budget = 16 << 10;
    let mut remaining = limits.maximum_output_bytes - failure_budget;
    let prepared = json!({"package_identity":config["package_identity"],"model_path":model_path,"bundle_path":bundle_path,"model_id":model.model_id(),"family_id":model.coefficients().family_id(),"physical_preparation":physical.receipt,"query":config["query"],"policy":policy_input,"load_and_admission_s":start.elapsed().as_secs_f64()});
    write(&root.join("PREPARED.json"), &prepared, &mut remaining)?;
    let launch = Launch {
        config: &config,
        physical: &physical.receipt,
        model: &model,
        root: &root,
        out,
        limits,
        start,
    };
    let operation = (|| -> Result<(), String> {
        if config["mode"] == "direct" {
            return launch.serve(
                Native::direct(physical.physical.config(), workspace)?,
                json!({"source":"explicit_direct","planning_solve_count":0,"reference_physical_steps":0}),
                remaining,
            );
        }
        let pool = Candidates::prepare(&physical.physical, &policy, None, workspace)?;
        let directory = root.join("qualification");
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        let mut calibration_budget = remaining;
        let qualification=pool.qualify(|mode,output|{
            let payload=window_payload::save_arrays(&directory.join(format!("{mode}.npz")),output,&mut calibration_budget)?;
            let result=write(&directory.join(format!("{mode}.json")),output,&mut calibration_budget)?;
            Ok(json!({"payload":format!("{mode}.npz"),"payload_bytes":payload,"result":format!("{mode}.json"),"result_bytes":result,"durable_readback":true}))
        },||start.elapsed().as_secs_f64()>=limits.session_seconds)?;
        // The startup calibration remains separately charged. Its arrays are
        // references; this fixed native endpoint always evaluates production
        // afresh. The future family dispatcher owns one-time planning reuse.
        let requested = text(&config, "mode")?;
        let admitted = qualification.receipt()["native_admitted_modes"].as_array();
        let actual = if qualification.receipt()["source"] == "no_executable_reduction" {
            "direct"
        } else if admitted.is_some_and(|a| a.iter().any(|v| v == requested)) {
            requested
        } else if admitted.is_some_and(|a| a.iter().any(|v| v == "hybrid")) {
            "hybrid"
        } else {
            "direct"
        };
        let receipt = qualification.receipt().clone();
        write(
            &root.join("QUALIFICATION.json"),
            &receipt,
            &mut calibration_budget,
        )?;
        // Set the remaining budget before constructing the resident owner;
        // calibration and production cannot each consume the full deployment.
        qualification.with_native_owner(actual, |native| {
            launch.serve(native, receipt, calibration_budget)
        })
    })();
    if let Err(error) = &operation {
        let failure = json!({"error":error,"elapsed_s":start.elapsed().as_secs_f64(),"owner":"native_worker_entry","physical_convergence":"not_established"});
        write(&root.join("FAILURE.json"), &failure, &mut failure_budget)
            .map_err(|e| format!("{error}; failure receipt: {e}"))?;
    }
    operation
}
