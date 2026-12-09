//! Direct CUDA multiport scene endpoint; existing singleton workers are unchanged.
#[path = "scene_multiport/propagation.rs"]
mod propagation;
#[path = "scene_multiport/cuda.rs"]
mod scene_cuda;
#[path = "scene_multiport/timing.rs"]
mod request_timing;
#[path = "scene_multiport/session.rs"]
mod session;
mod scene_driver {
    pub use metaclaw_cuda_driver::driver::KernelArena;
    pub fn synchronize(
        arena: &KernelArena,
        timeout: std::time::Duration,
    ) -> std::result::Result<std::time::Duration, String> {
        arena
            .synchronize_with_timeout(timeout)
            .map_err(|e| format!("{e:?}"))?;
        Ok(timeout)
    }
}
use metaclaw_harp::scene::{ScenePlan, multiport_execution::PreparedMultiportScene};
use scene_cuda::SceneCudaOwner;
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const SCHEMA: &str = "metaclaw.scene-multiport-worker/1";
type Result<T> = std::result::Result<T, String>;
#[derive(Default)]
struct Arguments {
    request: Option<PathBuf>,
    output: Option<PathBuf>,
    cancel: Option<PathBuf>,
    device: usize,
    plan: bool,
    describe: bool,
    session_receipt: Option<PathBuf>,
    idle_seconds: Option<u64>,
}
fn arguments() -> Result<Arguments> {
    let mut a = Arguments::default();
    let mut args = std::env::args_os().skip(1);
    let mut positional = Vec::<OsString>::new();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--describe") => a.describe = true,
            Some("--plan") => a.plan = true,
            Some("--session") => {
                if a.session_receipt.is_some() {
                    return Err("--session was repeated".into());
                }
                a.session_receipt = Some(args.next().map(PathBuf::from)
                    .ok_or("--session requires a new close-receipt path")?);
            }
            Some("--idle-seconds") => {
                let value = args.next().and_then(|v| v.to_str().and_then(|s| s.parse().ok()));
                a.idle_seconds = Some(value.filter(|n| (1..=86400).contains(n))
                    .ok_or("--idle-seconds requires an integer from 1 to 86400")?);
            }
            Some("--device") => {
                a.device = args
                    .next()
                    .and_then(|v| v.to_str().and_then(|s| s.parse().ok()))
                    .ok_or("--device requires a nonnegative integer")?
            }
            Some("--cancel-file") => {
                if a.cancel.is_some() {
                    return Err("--cancel-file was repeated".into());
                }
                a.cancel = Some(
                    args.next()
                        .map(PathBuf::from)
                        .ok_or("--cancel-file requires a path")?,
                );
            }
            Some(s) if s.starts_with("--") => return Err(format!("Unknown option {s}")),
            _ => positional.push(arg),
        }
    }
    if a.session_receipt.is_some() {
        if a.describe || a.plan || a.cancel.is_some() || !positional.is_empty() {
            return Err("--session accepts only --device and --idle-seconds".into());
        }
        return Ok(a);
    }
    if a.idle_seconds.is_some() {
        return Err("--idle-seconds requires --session".into());
    }
    if a.describe {
        if a.plan || !positional.is_empty() || a.cancel.is_some() {
            return Err("--describe takes no request".into());
        }
        return Ok(a);
    }
    if positional.len() != if a.plan { 1 } else { 2 } {
        return Err("Use REQUEST.json NEW_OUTPUT_DIR [--device N] [--cancel-file PATH], --plan REQUEST.json, --session NEW_CLOSE_RECEIPT.json [--device N] [--idle-seconds N], or --describe".into());
    }
    a.request = Some(PathBuf::from(positional.remove(0)));
    if !a.plan {
        a.output = Some(PathBuf::from(positional.remove(0)));
    }
    Ok(a)
}
fn save_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        return Err(format!("Output already exists: {}", path.display()));
    }
    let pending = path.with_extension("json.partial");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pending)
        .map_err(|e| format!("{}: {e}", pending.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
        .map_err(|e| e.to_string())?;
    drop(file);
    fs::rename(&pending, path).map_err(|e| format!("{}: {e}", path.display()))
}
fn save(path: &Path, value: &Value) -> Result<()> {
    save_bytes(
        path,
        &serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?,
    )
}
// Persist the immutable request independently of CUDA work, but join before
// reporting success or failure. In particular, do not serialize disk flush
// latency ahead of preparation and do not detach a writer on an error path.
fn with_persistence<T, P: Send>(
    persist: impl FnOnce() -> Result<P> + Send,
    work: impl FnOnce() -> Result<T>,
) -> Result<(T, P)> {
    std::thread::scope(|scope| {
        let writer = scope.spawn(persist);
        let result = work();
        let persisted = writer
            .join()
            .map_err(|_| "Request persistence panicked".to_string())?;
        match (result, persisted) {
            (Ok(value), Ok(receipt)) => Ok((value, receipt)),
            (Err(work), Err(write)) => Err(format!("{work}; request persistence failed: {write}")),
            (Err(error), _) | (_, Err(error)) => Err(error),
        }
    })
}
fn native_run_id(a: &Arguments) -> Result<String> {
    a.output
        .as_ref()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "Output directory requires a final run name".into())
}
fn check(a: &Arguments, start: Instant, seconds: f64) -> Result<()> {
    if a.cancel.as_ref().is_some_and(|p| p.exists()) {
        return Err("Scene multiport run cancelled by its owner".into());
    }
    if start.elapsed().as_secs_f64() >= seconds {
        return Err("Scene multiport aggregate wall budget exceeded".into());
    }
    Ok(())
}
fn describe() -> Value {
    let mixed = scene_cuda::mixed_requested();
    json!({"schema":SCHEMA,"executor":scene_cuda::executor_for_precision(if mixed {"float32"} else {"float64"}),
    "devices":["cuda:N"],"precision":if mixed {"scene-dependent"} else {"float64"},
    "port_count":{"minimum":1,"maximum":16},"reference_ohm":"positive real per port","partial_columns":true,
    "mode":"direct","graph_and_buffers_reused":true,"accuracy_qualified":false,
    "resident_session_protocol":"metaclaw.scene-multiport-session/1",
    "unsupported":["distributed_edges","field_observer","power_outputs","automatic_duration",
        "surface copper","thin-edge correction","PMC","symmetry","lumped_elements",
        "dispersive materials","port_record","radiation","field_export","surface_current"]})
}
fn plan_request(request: &Value) -> Result<ScenePlan> {
    if !request.is_object() || !request["settings"].is_object() {
        return Err("Request requires scene and settings objects".into());
    }
    let (plan, policy) = ScenePlan::from_mode_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    if policy.request() != metaclaw_harp::scene::modes::Request::Direct {
        return Err("Scene multiport execution requires Direct propagation".into());
    }
    Ok(plan)
}
fn plan_record(plan: &ScenePlan, prepared: &PreparedMultiportScene) -> Result<Value> {
    let terminals = prepared.terminals();
    let config = prepared.config(&terminals, plan.excitation_columns()[0]);
    let precision = scene_cuda::planned_precision(&config, propagation::allows_tiled_operator(plan))
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"schema":SCHEMA,"status":"planned","executor":scene_cuda::executor_for_precision(precision),"resource":plan.resource(),
        "port_ids":plan.port_ids(),"reference_ohm":plan.reference_ohms(),"excitation_columns":plan.excitation_columns(),
        "planned_forward_count":plan.forward_count(),"material_forward_count":plan.material_forward_count(),
        "required_time_steps_total":plan.steps_per_forward().checked_mul(plan.forward_count()).ok_or("Forward step count overflow")?,
        "host_numerical_bytes":prepared.estimated_host_bytes(plan)?,"device_context_reserve_bytes":metaclaw_harp::two_port::CUDA_CONTEXT_RESERVE_BYTES,
        "static_preparation_count":1,"field_precision":precision,"accuracy_qualified":false}),
    )
}
fn propagate(
    a: &Arguments,
    plan: &ScenePlan,
    prepared: &mut PreparedMultiportScene,
    owner: &mut SceneCudaOwner,
    start: Instant,
    seconds: f64,
    forwards: &mut Vec<Value>,
    phases: &mut request_timing::Phases,
) -> Result<Value> {
    let run_id = native_run_id(a)?;
    let deadline = start
        .checked_add(std::time::Duration::try_from_secs_f64(seconds).map_err(|e| e.to_string())?)
        .ok_or("Aggregate deadline overflows clock")?;
    let cancelled = || a.cancel.as_ref().is_some_and(|p| p.exists());
    let mut progress = |_: usize, _: usize| {};
    let mut control = propagation::Control {
        run_id: &run_id,
        deadline,
        cancelled: &cancelled,
        progress: &mut progress,
    };
    let mut total_steps = 0;
    propagation::run(
        plan,
        prepared,
        owner,
        &mut control,
        forwards,
        &mut total_steps,
        phases,
    )
}
fn execute(a: &Arguments, mut resident: Option<&mut scene_cuda::Resident>) -> Result<Value> {
    if a.describe {
        return Ok(describe());
    }
    let request_start = Instant::now();
    let path = a.request.as_ref().ok_or("Request path missing")?;
    if fs::metadata(path).map_err(|e| e.to_string())?.len() > 8 * 1024 * 1024 {
        return Err("Scene request exceeds 8 MiB".into());
    }
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let request: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| e.to_string())?;
    let plan = plan_request(&request)?;
    let start = Instant::now();
    let admission_s = start.duration_since(request_start).as_secs_f64();
    let mut phases = request_timing::Phases::new(start);
    let seconds = plan.effective_settings()["seconds"]
        .as_f64()
        .ok_or("Missing aggregate wall budget")?;
    check(a, start, seconds)?;
    if a.plan {
        return plan_record(&plan, &plan.prepare_multiport()?);
    }
    let directory = a.output.as_ref().ok_or("Output directory missing")?;
    let run_id = native_run_id(a)?;
    fs::create_dir(directory)
        .map_err(|e| format!("New output directory {}: {e}", directory.display()))?;
    phases.mark("request_output_setup");
    let prepared_start = Instant::now();
    let mut forwards = Vec::new();
    let mut cleanup =
        json!({"context_created":false,"context_closed":true,"completion_fence":true});
    let outcome = with_persistence(|| {
        let persist_start = Instant::now();
        save(&directory.join("REQUEST.json"), &request)?;
        Ok(persist_start.elapsed().as_secs_f64())
    }, || -> Result<Value> {
        let (binding, cached) = if let Some(session) = resident.as_deref_mut() {
            let binding = session::static_binding(&request)?;
            let cached = session.take_prepared(&binding);
            (binding, cached)
        } else {
            (Vec::new(), None)
        };
        let host_preparation_reused = cached.is_some();
        let mut prepared = match cached {
            Some(prepared) => prepared,
            None => plan.prepare_multiport()?,
        };
        let host_bytes = prepared.estimated_host_bytes(&plan)?;
        let effective = plan.effective_settings();
        if host_bytes as u64
            > effective["host_memory_bytes"]
                .as_u64()
                .ok_or("Host memory budget must be integer")?
        {
            return Err("Scene multiport host numerical storage exceeds budget".into());
        }
        check(a, start, seconds)?;
        let geometry_preparation_s = prepared_start.elapsed().as_secs_f64();
        phases.mark("geometry_preparation");
        let device_start = Instant::now();
        let cap = usize::try_from(
            effective["device_memory_bytes"]
                .as_u64()
                .ok_or("Device memory budget must be integer")?,
        )
        .map_err(|e| e.to_string())?;
        let terminals = prepared.terminals();
        cleanup = json!({"context_creation_attempted":true,"context_closed":null,"completion_fence":null});
        let config = prepared.config(&terminals, plan.excitation_columns()[0]);
        let allow_tiling = propagation::allows_tiled_operator(&plan);
        let mut standalone;
        let (owner, route) = match resident.as_deref_mut() {
            Some(session) => session.acquire_with_tiling(config, &binding, a.device, cap, allow_tiling).map_err(|e| e.to_string())?,
            None => {
                standalone = SceneCudaOwner::new_with_tiling(config, a.device, cap, allow_tiling).map_err(|e| e.to_string())?;
                (&mut standalone, "standalone")
            }
        };
        let device_preparation_s = device_start.elapsed().as_secs_f64();
        phases.mark("device_preparation");
        let propagation_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            propagate(
                a,
                &plan,
                &mut prepared,
                owner,
                start,
                seconds,
                &mut forwards,
                &mut phases,
            )
        }))
        .unwrap_or_else(|_| {
            Err("Scene multiport execution panicked; explicit cleanup was attempted".into())
        });
        let close_start = Instant::now();
        let close = if route == "standalone" {
            owner.close()
        } else {
            owner.reset_for_session(route)
        };
        cleanup = close.as_ref().cloned().unwrap_or_else(|_| owner.receipt());
        if let Some(session) = resident.as_deref_mut() {
            let keep = propagation_outcome.is_ok() && plan.material_forward_count() == 1;
            session.finish_request(binding, keep.then_some(prepared), &close);
        }
        let close_s = close_start.elapsed().as_secs_f64();
        phases.mark(if route == "standalone" { "device_teardown" } else { "device_resident_reset" });
        close.map_err(|e| format!("Scene multiport explicit close failed: {e}"))?;
        let mut result = propagation_outcome?;
        check(a, start, seconds)?;
        result["status"] = json!("completed");
        result["native_run_id"] = json!(run_id);
        result["executor"] = json!(scene_cuda::executor_for_precision(
            cleanup["field_precision"].as_str().ok_or("Missing CUDA field precision")?
        ));
        result["scene"] = plan.scene.clone();
        result["candidate"] = plan.candidate.clone();
        result["settings"] = effective;
        result["resource"] = plan.resource().clone();
        result["port_ids"] = json!(plan.port_ids());
        result["native_forwards"] = json!(forwards);
        result["cuda"] = cleanup.clone();
        phases.mark("result_metadata");
        result["timing"] = json!({"geometry_preparation_s":geometry_preparation_s,"device_preparation_s":device_preparation_s,
            "preparation_s":geometry_preparation_s+device_preparation_s,"close_s":close_s,"admission_s":admission_s,
            "wall_s":phases.snapshot()["interval_s"],"phase_table":phases.snapshot(),
            "request_completion_receipt":"REQUEST_TIMING.json"});
        if route != "standalone" {
            result["timing"]["host_preparation_reused"] = json!(host_preparation_reused);
        }
        result["static_preparation_count"] = json!(1);
        result["host_numerical_bytes"] = json!(host_bytes);
        result["accuracy_qualified"] = json!(false);
        result["field_precision"] = cleanup["field_precision"].clone();
        result["cpml_effective"] = plan.cpml_effective().clone();
        Ok(result)
    }).map(|(mut result, request_persistence_s)| {
        result["timing"]["request_persistence_s"] = json!(request_persistence_s);
        // Same request clock as before; includes the durable writer join.
        phases.mark("request_persistence_join_and_host_drop");
        let table = phases.snapshot();
        result["timing"]["wall_s"] = table["interval_s"].clone();
        result["timing"]["phase_table"] = table;
        result
    });
    let outcome = outcome.and_then(|mut result| {
        let bytes = serde_json::to_vec_pretty(&result).map_err(|e| e.to_string())?;
        if (bytes.len() + 1) as u64
            > plan.effective_settings()["storage_bytes"]
                .as_u64()
                .ok_or("Storage budget must be integer")?
        {
            return Err("Scene multiport result exceeds storage budget".into());
        }
        check(a, start, seconds)?;
        save_bytes(&directory.join("RESULT.json"), &bytes)?;
        phases.mark("result_serialization_and_write");
        let complete_table = phases.snapshot();
        let result_write_s = complete_table["phases"]
            .as_array().and_then(|rows| rows.last())
            .and_then(|row| row["seconds"].as_f64()).ok_or("Result write timing missing")?;
        let request_complete_s = admission_s + complete_table["interval_s"].as_f64().ok_or("Request timing missing")?;
        // A write cannot include its own duration in its bytes. The durable
        // result points to this completion receipt; the response also carries
        // the measured RESULT serialization/flush/rename time. The receipt's
        // own write and stdout delivery are outside request_complete_s.
        save(&directory.join("REQUEST_TIMING.json"), &json!({
            "schema":"metaclaw.scene-multiport-request-timing/1",
            "admission_s":admission_s,"phase_table":complete_table,
            "result_write_s":result_write_s,"request_complete_s":request_complete_s,
            "excluded_tail":"this timing receipt write and stdout delivery"
        }))?;
        result["timing"]["result_write_s"] = json!(result_write_s);
        result["timing"]["request_complete_s"] = json!(request_complete_s);
        Ok(result)
    });
    match outcome {
        Ok(result) => Ok(result),
        Err(message) => {
            let failure = json!({"schema":SCHEMA,"status":"failed","native_run_id":run_id,
                "message":message,"cuda":cleanup,"native_forwards":forwards,"wall_s":start.elapsed().as_secs_f64()});
            if let Err(write_error) = save(&directory.join("failure.json"), &failure) {
                return Err(format!(
                    "{message}; failure record could not be saved: {write_error}"
                ));
            }
            Err(message)
        }
    }
}
fn main() {
    let result = arguments().and_then(|a| {
        if a.session_receipt.is_some() {
            session::run(&a)
        } else {
            execute(&a, None)
        }
    });
    let (value, code) = match result {
        Ok(value) => (value, 0),
        Err(message) => (
            json!({"schema":SCHEMA,"status":"failed","message":message}),
            1,
        ),
    };
    let mut stdout = io::stdout().lock();
    if writeln!(stdout, "{value}")
        .and_then(|()| stdout.flush())
        .is_err()
    {
        std::process::exit(1);
    }
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistence_overlaps_work_and_is_joined_on_failure() {
        let (ready_send, ready_recv) = std::sync::mpsc::sync_channel(1);
        let (finish_send, finish_recv) = std::sync::mpsc::sync_channel(1);
        let finished = std::sync::atomic::AtomicBool::new(false);
        let finished_ref = &finished;
        let result: Result<((), ())> = with_persistence(
            move || {
                ready_send.send(()).map_err(|e| e.to_string())?;
                finish_recv
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .map_err(|e| e.to_string())?;
                finished_ref.store(true, std::sync::atomic::Ordering::Release);
                Ok(())
            },
            || {
                ready_recv
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .map_err(|e| e.to_string())?;
                finish_send.send(()).map_err(|e| e.to_string())?;
                Err("solver failed".into())
            },
        );
        assert_eq!(result.unwrap_err(), "solver failed");
        assert!(finished.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn persistence_failures_are_not_reported_as_success() {
        let result = with_persistence(|| Err::<(), _>("disk failed".into()), || Ok(1));
        assert_eq!(result.unwrap_err(), "disk failed");
        let result = with_persistence(
            || Err::<(), _>("disk failed".into()),
            || Err::<(), _>("solver failed".into()),
        );
        assert_eq!(
            result.unwrap_err(),
            "solver failed; request persistence failed: disk failed"
        );
        assert_eq!(with_persistence(|| Ok(2), || Ok(3)).unwrap(), (3, 2));
    }

    fn request(single_port: bool) -> Value {
        let mut scene: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/scene_multiport/two_monopoles.json"
        ))
        .unwrap();
        if single_port {
            scene["ports"].as_array_mut().unwrap().truncate(1);
        }
        json!({"scene":scene,"settings":{"duration_ns":0.02}})
    }

    #[test]
    fn tiled_scene_requires_six_pec_faces_and_static_loss() {
        let mut case = request(false);
        assert!(!propagation::allows_tiled_operator(&plan_request(&case).unwrap()));
        let mut faces = json!({});
        for face in metaclaw_harp::cpml_admission::BOUNDARY_FACES {
            faces[face] = json!("pec");
        }
        case["scene"]["boundary"] = json!({"type":"faces","faces":faces,"padding_m":0.004});
        assert!(propagation::allows_tiled_operator(&plan_request(&case).unwrap()));
        case["scene"]["materials"][0]["loss"] =
            json!({"kind":"loss_tangent","tan_delta":0.02,"model":"per_frequency"});
        assert!(!propagation::allows_tiled_operator(&plan_request(&case).unwrap()));
    }

    #[test]
    fn standalone_accepts_only_direct_requests() {
        for single_port in [false, true] {
            let mut request = request(single_port);
            assert!(plan_request(&request).is_ok());
            request["settings"]["harp_mode"] = json!("direct");
            assert!(plan_request(&request).is_ok());
            for mode in [
                "hybrid",
                "hybrid_response",
                "adaptive",
                "reduced",
                "whole_device_rom",
                "unknown",
            ] {
                request["settings"]["harp_mode"] = json!(mode);
                assert!(
                    plan_request(&request).is_err(),
                    "{mode} on singleton={single_port}"
                );
            }
        }
    }
}
