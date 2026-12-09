//! Trusted family entrypoint. Startup qualification and rejected alternatives
//! are charged once; a saved plan replays references and contains no fresh run.
use super::{Limits, Session};
use crate::float64::backend::{self, Factory};
use crate::whole_device::{
    original::{Limits as ArtifactLimits, OriginalFamily},
    preparation::Limits as ModelLimits,
    protocol::{self, emit, object, seconds, size, text},
    window,
    window_dispatcher::{self, Selected, Settings},
    window_evaluator,
    window_evidence::WindowEvidence,
    window_payload,
    window_plan::SavedPlan,
    worker::{self, checked, write},
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

struct Retention {
    remaining: usize,
    references: BTreeMap<String, Value>,
}
impl Retention {
    fn reference(&mut self, root: &Path, label: &str, output: &Value) -> Result<Value, String> {
        let name = reference_name(label)?;
        let payload = window_payload::save_arrays(
            &root.join(format!("{label}.npz")),
            output,
            &mut self.remaining,
        )?;
        let result = write(
            &root.join(format!("{label}.json")),
            output,
            &mut self.remaining,
        )?;
        if let Some(name) = name
            && self
                .references
                .insert(name.to_owned(), output.clone())
                .is_some()
        {
            return Err("duplicate calibration reference".into());
        }
        Ok(
            json!({"payload":format!("{label}.npz"),"payload_bytes":payload,"result":format!("{label}.json"),"result_bytes":result,"durable_readback":true}),
        )
    }
    fn plan(
        &mut self,
        root: &Path,
        record: &Value,
        model: &OriginalFamily,
        evidence: &WindowEvidence,
    ) -> Result<Value, String> {
        let plan = SavedPlan::admit(
            record.clone(),
            &record["identity"],
            self.references.clone(),
            model,
            evidence,
        )?;
        let receipt = plan.publish(&root.join("prepared-plan"), self.remaining)?;
        let charged = receipt["charged_bytes"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("plan charged bytes")?;
        self.remaining = self
            .remaining
            .checked_sub(charged)
            .ok_or("plan storage budget")?;
        Ok(receipt)
    }
}
fn reference_name(label: &str) -> Result<Option<&'static str>, String> {
    match label {
        "native-direct" => Ok(Some("direct")),
        "native-hybrid" => Ok(Some("hybrid")),
        "native-hybrid_response" => Ok(Some("hybrid_response")),
        "window-resident" => Ok(Some("whole_device_window")),
        "window-first" => Ok(None),
        _ => Err("unknown calibration reference label".into()),
    }
}
fn artifact_path(config: &Value, key: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(text(config, key)?);
    // Check the original path before canonicalization so a link is not hidden.
    checked(&path)?;
    path.canonicalize().map_err(|e| e.to_string())
}
struct Launch<'a> {
    config: &'a Value,
    model: &'a OriginalFamily,
    evidence: &'a WindowEvidence,
    root: &'a Path,
    out: protocol::Output,
    limits: Limits,
    start: Instant,
    retention: &'a RefCell<Retention>,
    identity: &'a Value,
}
impl Launch<'_> {
    fn serve(&self, selected: &mut Selected<'_>) -> Result<(), String> {
        let elapsed = self.start.elapsed().as_secs_f64();
        if elapsed + self.limits.query_seconds > self.limits.session_seconds {
            return Err("family planning exhausted session budget".into());
        }
        let limits = Limits {
            session_seconds: self.limits.session_seconds - elapsed,
            maximum_output_bytes: self.retention.borrow().remaining,
            ..self.limits
        };
        let descriptor = window_evaluator::describe(self.model, self.evidence);
        let admission = json!({"schema":"metaclaw.finite-window-family-admission/1","package_identity":self.config["package_identity"],"model_id":self.model.model_id(),"family_id":self.model.coefficients().family_id(),"descriptor":descriptor,"query":self.config["query"],"requested_mode":self.config["mode"],"reduction_implementation":self.config["reduction_implementation"],"selected_implementation":selected.implementation(),"plan":selected.plan(),"load_and_admission_s":elapsed,"preparation_includes_qualification":true,"physical_convergence":"not_established"});
        // The root owns startup evidence. The resident owner's data lives in a
        // fixed child directory, never in a path supplied by a protocol query.
        let actual_device = if selected.implementation() == "whole_device_window" {
            json!("cpu")
        } else {
            self.identity["device"].clone()
        };
        let mut session = Session::new(selected, &self.root.join("worker"), limits, &admission)?;
        emit(
            &self.out,
            &json!({"event":"ready","worker_profile":self.identity["worker_profile"],"runtime_identity":self.identity,"numerical_runtime":"rust","package_identity":self.config["package_identity"],"pid":std::process::id(),"admission":admission,"native_backend":self.identity["device"],"actual_device":actual_device,"precision":"float64/complex128","startup_to_ready_s":self.start.elapsed().as_secs_f64(),"query":self.config["query"],"physical_convergence":"not_established"}),
        )?;
        protocol::serve(&mut session, self.out.clone())
    }
}
pub fn run(configuration: &Path, root: &Path, out: protocol::Output) -> Result<(), String> {
    let start = Instant::now();
    let config = worker::read_configuration(configuration)?;
    let identity = super::runtime_identity(&config["package_identity"]);
    run_config(config, root, out, &backend::CPU, &identity, start)
}
/// Trusted native backend entrypoint. The CPU binary always calls `run`; a
/// separately packaged CUDA binary supplies its actual driver-bound identity.
pub fn run_with_backend(
    configuration: &Path,
    root: &Path,
    out: protocol::Output,
    backend: &dyn Factory,
    identity: &Value,
) -> Result<(), String> {
    let start = Instant::now();
    let config = worker::read_configuration(configuration)?;
    run_config(config, root, out, backend, identity, start)
}
fn run_config(
    config: Value,
    root: &Path,
    out: protocol::Output,
    backend: &dyn Factory,
    identity: &Value,
    start: Instant,
) -> Result<(), String> {
    object(
        &config,
        &[
            "schema",
            "package_identity",
            "model_path",
            "bundle_path",
            "family_id",
            "mode",
            "reduction_implementation",
            "device",
            "precision",
            "query",
            "saved_plan",
            "limits",
        ],
    )?;
    if config["schema"] != "metaclaw.finite-window-family-worker-config/1"
        || !worker::safe_id(text(&config, "package_identity")?)
        || config["device"] != backend.device()
        || config["precision"] != "float64"
        || identity["package_identity"] != config["package_identity"]
        || identity["device"] != backend.device()
        || identity["numerical_runtime"] != "rust"
        || identity["precision"] != "float64/complex128"
        || identity["worker_profile"]
            != if backend.device() == "cuda" {
                "finite_window_family_cuda"
            } else {
                "finite_window_family_cpu"
            }
    {
        return Err("trusted original family FP64 backend configuration required".into());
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
            "window_workspace_bytes",
            "maximum_samples",
            "decomposition_iterations",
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
    let artifact = ArtifactLimits {
        maximum_file_bytes: size(l, "artifact_bytes", 1 << 20, 512 << 20)?,
        maximum_array_bytes: size(l, "array_bytes", 1 << 20, 512 << 20)?,
        model: ModelLimits {
            maximum_owned_bytes: size(l, "model_workspace_bytes", 1 << 20, 512 << 20)?,
            ..ModelLimits::default()
        },
    };
    let model_path = artifact_path(&config, "model_path")?;
    let bundle_path = artifact_path(&config, "bundle_path")?;
    let model = OriginalFamily::load(&model_path, text(&config, "family_id")?, artifact)?;
    if model.coefficients().rank() > size(l, "maximum_rank", 1, 1024)? {
        return Err("family rank budget".into());
    }
    let evidence = WindowEvidence::load(&bundle_path, &model)?;
    let settings = Settings {
        logical_mode: text(&config, "mode")?,
        reduction_implementation: text(&config, "reduction_implementation")?,
        runtime_identity: identity,
        maximum_host_bytes: size(l, "native_host_bytes", 1 << 20, 2usize << 30)?,
        maximum_native_workspace_bytes: size(l, "native_workspace_bytes", 1 << 20, 2usize << 30)?,
        window: window::Limits {
            maximum_workspace_bytes: size(l, "window_workspace_bytes", 1 << 20, 2usize << 30)?,
            maximum_samples: size(l, "maximum_samples", 1, 10_000_000)?,
            decomposition_iterations: size(l, "decomposition_iterations", 1, 1_000_000)?,
        },
    };
    checked(root.parent().ok_or("family run parent")?)?;
    if !root.is_absolute()
        || root
            .file_name()
            .and_then(|v| v.to_str())
            .is_none_or(|v| !worker::safe_id(v))
    {
        return Err("safe new absolute family run directory".into());
    }
    fs::create_dir(root).map_err(|e| e.to_string())?;
    checked(root)?;
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let mut failure_budget = 16 << 10;
    let retention = RefCell::new(Retention {
        remaining: limits.maximum_output_bytes - failure_budget,
        references: BTreeMap::new(),
    });
    let launch = Launch {
        config: &config,
        model: &model,
        evidence: &evidence,
        root: &root,
        out,
        limits,
        start,
        retention: &retention,
        identity,
    };
    let operation = (|| -> Result<(), String> {
        write(
            &root.join("PREPARED.json"),
            &json!({"schema":"metaclaw.finite-window-family-prepared/1","runtime_identity":identity,"query":config["query"],"mode":config["mode"],"reduction_implementation":config["reduction_implementation"],"model_path":model_path,"bundle_path":bundle_path,"load_and_admission_s":start.elapsed().as_secs_f64(),"saved_plan":config["saved_plan"]}),
            &mut retention.borrow_mut().remaining,
        )?;
        if !config["saved_plan"].is_null() {
            let path = artifact_path(&config, "saved_plan")?;
            let expected =
                window_dispatcher::saved_identity(&model, &evidence, &config["query"], &settings)?;
            let saved = SavedPlan::load(
                &path,
                &expected,
                &model,
                &evidence,
                limits.maximum_output_bytes,
            )?;
            return window_dispatcher::with_saved_family_backend(
                &model,
                &evidence,
                &config["query"],
                &settings,
                &saved,
                backend,
                |selected| launch.serve(selected),
            );
        }
        let directory = root.join("qualification");
        fs::create_dir(&directory).map_err(|e| e.to_string())?;
        window_dispatcher::with_family_backend(
            &model,
            &evidence,
            &config["query"],
            &settings,
            backend,
            |label, output| retention.borrow_mut().reference(&directory, label, output),
            |record| {
                retention
                    .borrow_mut()
                    .plan(&root, record, &model, &evidence)
            },
            || start.elapsed().as_secs_f64() >= limits.session_seconds,
            |selected| launch.serve(selected),
        )
    })();
    if let Err(error) = &operation {
        write(&root.join("FAILURE.json"),&json!({"error":error,"elapsed_s":start.elapsed().as_secs_f64(),"owner":"family_worker_entry","physical_convergence":"not_established"}),&mut failure_budget).map_err(|e|format!("{error}; failure receipt: {e}"))?;
    }
    operation
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_reference_roster_retains_first_cost_without_calling_it_a_resident_reference() {
        assert_eq!(reference_name("window-first").unwrap(), None);
        assert_eq!(
            reference_name("window-resident").unwrap(),
            Some("whole_device_window")
        );
        assert_eq!(
            reference_name("native-hybrid_response").unwrap(),
            Some("hybrid_response")
        );
        assert!(reference_name("../direct").is_err());
        assert!(reference_name("native-reduced").is_err());
    }
}
