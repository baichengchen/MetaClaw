//! One original T1 DC/28-AC trial in a private hard-limited Windows Job.
//! The controller commits a ledger reservation before this worker can start.
use super::{Result, ledger, store::Store};
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::{
    raw,
    t1::{campaign, circuit, protocol::*, records},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
pub(super) const MEMORY: u64 = 1 << 30;
pub(super) const ARTIFACT: u64 = 32 << 20;
const LIBRARIES: [&str; 4] = [
    "cornerHBT.lib",
    "sg13g2_hbt_mod.lib",
    "sg13g2_hbt_mod_mismatch.lib",
    "sg13g2_hbt_stat.lib",
];
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub worker_executable: PathBuf,
    pub ngspice_executable: PathBuf,
    pub expected_version: String,
}
#[derive(Debug)]
pub struct Execution {
    pub receipt: Value,
    pub outcome: Option<Value>,
    pub error: Option<String>,
    pub cancelled: bool,
    pub cleanup_verified: bool,
}
#[cfg(windows)]
fn natural_close(process: &mut crate::lens_process::LensProcess) -> Result<Value> {
    // Windows can signal the worker handle before Job accounting reflects its
    // exit. Wait for the same owned Job to drain; never infer descendant exit.
    let began = Instant::now();
    loop {
        if process.exited().map_err(|e| e.to_string())?
            && process.resources().map_err(|e| e.to_string())?["active_job_processes"] == 0
        {
            return process.finish().map_err(|e| e.to_string());
        }
        if began.elapsed() >= Duration::from_secs(1) {
            return process
                .terminate_and_wait(Duration::from_secs(5))
                .map_err(|e| e.to_string());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}
pub(super) fn regular(path: &Path) -> Result<()> {
    if !path.is_absolute() {
        return Err("Explicit absolute T1 path required".into());
    }
    files::bytes(path, 128 << 20)?;
    Ok(())
}
pub(super) fn model_files(root: &Path) -> Result<Vec<(PathBuf, String)>> {
    files::safe(root)?;
    let mut fileset = vec![];
    let mut actual = vec![];
    for e in fs::read_dir(root.join("ngspice")).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        files::safe(&p)?;
        if p.extension().is_some_and(|e| e == "lib") {
            actual.push(
                p.file_name()
                    .and_then(|s| s.to_str())
                    .ok_or("Invalid model name")?
                    .to_owned(),
            );
        }
    }
    actual.sort();
    let mut expected = LIBRARIES.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    expected.sort();
    if actual != expected {
        return Err("Captured T1 model library roster differs from the admitted bundle".into());
    }
    for name in LIBRARIES {
        let p = root.join("ngspice").join(name);
        files::bytes(&p, 1 << 20)?;
        fileset.push((p, format!("models/{name}")));
    }
    let model = files::bytes(&root.join("ngspice/sg13g2_hbt_mod.lib"), 1 << 20)?;
    let model = String::from_utf8_lossy(&model);
    if !model.contains(".subckt npn13G2 c b e bn") || !model.contains("level = 9") {
        return Err("Captured model lacks the original VBIC terminal interface".into());
    }
    for (source, destination) in [
        ("LICENSE", "models/LICENSE"),
        ("academy/input_matching.sch", "source/input_matching.sch"),
        ("academy/LICENSE", "source/LICENSE"),
    ] {
        let p = root.join(source);
        files::bytes(&p, 1 << 20)?;
        fileset.push((p, destination.into()));
    }
    Ok(fileset)
}
fn request(path: &Path) -> Result<Value> {
    let v = files::json(path, 128 << 10)?;
    closed(
        &v,
        &[
            "schema",
            "config",
            "campaign_root",
            "trial",
            "execution",
            "model_snapshot",
            "timeout_seconds",
        ],
    )?;
    if v["schema"] != "metaclaw.rfic-t1-native-worker/1" {
        return Err("Invalid T1 worker request schema".into());
    }
    let root = Path::new(text(&v["campaign_root"])?);
    let trial = &v["trial"];
    records::trial(trial)?;
    if trial["status"] != "reserved" {
        return Err("Worker requires reserved trial".into());
    }
    files::safe(root)?;
    let dir = root.join(text(&trial["run_directory"])?);
    if !root.is_absolute()
        || path != dir.join("worker-request.json")
        || v["model_snapshot"] != json!(root.join("snapshot/models"))
        || v["execution"]["case"] != trial["id"]
        || v["execution"]["campaign_id"] != trial["campaign_id"]
        || v["execution"]["status"] != "running"
        || v["execution"]["family"] != "t1_trial"
        || v["execution"]["timeout_seconds"] != v["timeout_seconds"]
    {
        return Err("Worker request differs from its frozen owner/reservation".into());
    }
    positive(&v["timeout_seconds"], 600)?;
    Ok(v)
}
fn native_command(exe: &Path, dir: &Path) -> Command {
    let mut c = Command::new(exe);
    c.current_dir(dir).stdin(Stdio::null());
    for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"] {
        c.env(key, "2");
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
    crate::filter_designer_service::process::remove_withheld(&mut c);
    c
}
fn cancelled(dir: &Path) -> Result<()> {
    if dir.join("cancel.requested").exists() {
        files::save(
            &dir.join("cancel.observed"),
            b"Cancellation observed by owned T1 worker\n",
            false,
        )
        .or_else(|e| {
            if dir.join("cancel.observed").is_file() {
                Ok(())
            } else {
                Err(e)
            }
        })?;
        return Err("T1 native operation cancelled".into());
    }
    Ok(())
}
fn version(config: &Config, dir: &Path) -> Result<String> {
    let output = File::create(dir.join("version.stdout")).map_err(|e| e.to_string())?;
    let error = File::create(dir.join("version.stderr")).map_err(|e| e.to_string())?;
    let mut child = native_command(&config.ngspice_executable, dir)
        .arg("-v")
        .stdout(output)
        .stderr(error)
        .spawn()
        .map_err(|e| e.to_string())?;
    let clock = Instant::now();
    let result = (|| -> Result<()> {
        loop {
            cancelled(dir)?;
            if let Some(exit) = child.try_wait().map_err(|e| e.to_string())? {
                if !exit.success() {
                    return Err("Native version probe exited unsuccessfully".into());
                }
                break;
            }
            if clock.elapsed() > Duration::from_secs(10) || files::tree_bytes(dir)? > ARTIFACT {
                return Err("Native version probe exceeded bounds".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    child
        .wait()
        .map_err(|e| format!("Version probe cleanup failed: {e}"))?;
    result?;
    let b = [
        files::bytes(&dir.join("version.stdout"), 64 << 10)?,
        files::bytes(&dir.join("version.stderr"), 64 << 10)?,
    ]
    .concat();
    let text = String::from_utf8_lossy(&b);
    let version = text
        .lines()
        .map(|s| s.trim_matches(['*', ' ']).trim())
        .find(|s| s.starts_with("ngspice-"))
        .ok_or("Native executable did not identify as ngspice")?;
    if version != config.expected_version {
        return Err("Native version differs from explicit qualified version".into());
    }
    Ok(version.into())
}
/// Version-only child command; the caller still owns this worker's Windows Job.
pub fn probe_worker(path: &Path) -> Result<()> {
    let v = files::json(path, 16 << 10)?;
    closed(&v, &["schema", "config"])?;
    if v["schema"] != "metaclaw.rfic-t1-native-probe/1" {
        return Err("Invalid T1 probe request".into());
    }
    let config: Config = serde_json::from_value(v["config"].clone()).map_err(|e| e.to_string())?;
    regular(&config.ngspice_executable)?;
    let dir = path.parent().ok_or("Probe directory absent")?;
    let version = version(&config, dir)?;
    files::new(
        &dir.join("probe-result.json"),
        &json!({"executable":config.ngspice_executable,"version":version,"native_simulations":0,"model_calls":0}),
    )
}
/// A retained, bounded process identity probe, not a simulation qualification.
#[cfg(windows)]
pub fn probe(config: &Config, dir: &Path) -> Result<Value> {
    regular(&config.worker_executable)?;
    regular(&config.ngspice_executable)?;
    files::safe(dir)?;
    let request = dir.join("probe-request.json");
    files::new(
        &request,
        &json!({"schema":"metaclaw.rfic-t1-native-probe/1","config":config}),
    )?;
    let mut process = crate::lens_process::LensProcess::spawn(
        &config.worker_executable,
        &["--probe".into(), request.to_string_lossy().into()],
        dir,
        MEMORY,
    )
    .map_err(|e| e.to_string())?;
    let began = Instant::now();
    let checked = (|| -> Result<()> {
        files::new(&dir.join("probe-owner.json"), process.identity())?;
        while !process.exited().map_err(|e| e.to_string())? {
            if began.elapsed() >= Duration::from_secs(15) || files::tree_bytes(dir)? > 1 << 20 {
                return Err("T1 version probe exceeded its bound".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok(())
    })();
    let closed = if checked.is_ok() {
        natural_close(&mut process)
    } else {
        process
            .terminate_and_wait(Duration::from_secs(5))
            .map_err(|e| e.to_string())
    }
    .map_err(|e| format!("T1 probe cleanup unverified: {e}"))?;
    files::new(&dir.join("probe-close.json"), &closed)?;
    if closed["child_exited"] != true || closed["active_job_processes"] != 0 {
        return Err("T1 probe cleanup unverified".into());
    }
    checked?;
    if closed["exit_code"] != 0 || closed["forced_owned_job_termination"] == true {
        return Err("T1 native identity probe failed".into());
    }
    let v = files::json(&dir.join("probe-result.json"), 16 << 10)?;
    if v["executable"] != json!(config.ngspice_executable)
        || v["version"] != config.expected_version
    {
        return Err("Native identity probe differs from frozen configuration".into());
    }
    Ok(
        json!({"executable":v["executable"],"version":v["version"],"identity_basis":"version string and executable path only","native_simulations":0,"model_inference_requested":false,"cleanup_verified":true,"process_close":closed}),
    )
}
/// The executable does not read an arbitrary deck; it compiles the closed lattice
/// point and consumes only the campaign's captured model files.
pub fn worker_run(path: &Path) -> Result<()> {
    let v = request(path)?;
    let config: Config = serde_json::from_value(v["config"].clone()).map_err(|e| e.to_string())?;
    let dir = path.parent().ok_or("Worker directory absent")?;
    let models = Path::new(text(&v["model_snapshot"])?);
    worker_prepared(
        Prepared {
            config: &config,
            dir,
            models,
            execution: &v["execution"],
            timeout: finite(&v["timeout_seconds"])?,
            deck: circuit::deck(&v["trial"]["indices"])?,
        },
        || readback(dir, models, &v["trial"]),
    )
}
pub(super) struct Prepared<'a> {
    pub config: &'a Config,
    pub dir: &'a Path,
    pub models: &'a Path,
    pub execution: &'a Value,
    pub timeout: f64,
    pub deck: String,
}
/// Shared owned fixed-deck execution. Callers validate their closed request
/// before supplying the generated deck and exact native readback.
pub(super) fn worker_prepared(p: Prepared<'_>, read: impl FnOnce() -> Result<Value>) -> Result<()> {
    let (config, dir, models) = (p.config, p.dir, p.models);
    regular(&config.ngspice_executable)?;
    cancelled(dir)?;
    let roster = model_files(models)?;
    for (source, dest) in roster {
        let dest = dir.join(dest);
        files::directory(dest.parent().unwrap())?;
        files::save(&dest, &files::bytes(&source, 1 << 20)?, false)?;
    }
    files::save(&dir.join("circuit.cir"), p.deck.as_bytes(), false)?;
    let version = version(config, dir)?;
    cancelled(dir)?;
    let mut child = native_command(&config.ngspice_executable, dir)
        .args(["-n", "-b", "-o", "native.log", "circuit.cir"])
        .stdout(File::create(dir.join("stdout.log")).map_err(|e| e.to_string())?)
        .stderr(File::create(dir.join("stderr.log")).map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let result = (|| -> Result<()> {
        files::new(
            &dir.join("native-owner.json"),
            &json!({"native_pid":child.id(),"executable":config.ngspice_executable,"execution_id":p.execution["id"],"threads":2}),
        )?;
        loop {
            cancelled(dir)?;
            if start.elapsed().as_secs_f64() > p.timeout || files::tree_bytes(dir)? > ARTIFACT {
                return Err("T1 native time/artifact ceiling exceeded".into());
            }
            if let Some(exit) = child.try_wait().map_err(|e| e.to_string())? {
                if !exit.success() {
                    return Err("T1 native process failed; inspect retained log".into());
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        cancelled(dir)?;
        let log = files::bytes(&dir.join("native.log"), 4 << 20)?;
        let log = String::from_utf8_lossy(&log).to_lowercase();
        if [
            "fatal error",
            "unknown parameter",
            "unrecognized parameter",
            "unknown device",
            "unknown model",
            "could not find a valid model",
            "timestep too small",
            "doanalyses:",
            "error on line",
            "syntax error",
            "no such vector",
            "simulation interrupted",
        ]
        .iter()
        .any(|s| log.contains(s))
        {
            return Err("T1 native model/analysis failure; inspect retained log".into());
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let exit = child
        .wait()
        .map_err(|e| format!("Native process wait failed: {e}"))?;
    files::new(
        &dir.join("native-process.json"),
        &json!({"execution_id":p.execution["id"],"engine_version":version,"exit_code":exit.code(),"child_exited":true,"error":result.as_ref().err()}),
    )?;
    result?;
    let outcome = read()?;
    cancelled(dir)?;
    files::new(&dir.join("outcome.json"), &outcome)?;
    Ok(())
}
pub fn readback(dir: &Path, models: &Path, trial: &Value) -> Result<Value> {
    records::trial(trial)?;
    files::safe(dir)?;
    if !deck_bytes_match(
        &files::bytes(&dir.join("circuit.cir"), 128 << 10)?,
        &circuit::deck(&trial["indices"])?,
    ) {
        return Err("Retained deck differs from exact trial lattice point".into());
    }
    for (source, dest) in model_files(models)? {
        if files::bytes(&source, 1 << 20)? != files::bytes(&dir.join(dest), 1 << 20)? {
            return Err("Consumed model/source bytes differ from captured campaign inputs".into());
        }
    }
    let read = |name: &str| -> Result<raw::Raw> {
        let bytes = files::bytes(&dir.join(name), 1 << 20)?;
        raw::parse(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
    };
    circuit::finish(&trial["indices"], &read("op.raw")?, |i, col| {
        read(&format!("reference_{i}_{col}.raw"))
    })
}
fn deck_bytes_match(saved: &[u8], expected: &str) -> bool {
    // Original Python text writes on Windows used CRLF. Both encodings must
    // match every deck character; mixed endings and other changes still refuse.
    saved == expected.as_bytes() || saved == expected.replace('\n', "\r\n").as_bytes()
}
/// Blocking only on the dedicated T1 controller thread. The shared HTTP loop
/// must remain free to deliver cancellation and truthful unknown ownership.
#[cfg(windows)]
pub fn execute(
    store: &mut Store,
    root: &Path,
    campaign: &Value,
    trial: &Value,
    config: &Config,
    cancel: &AtomicBool,
) -> Result<Execution> {
    campaign::validate(campaign)?;
    if ledger::snapshot(store)?["allocation"] != campaign["allocation"] {
        return Err("Native campaign allocation differs from its durable owner".into());
    }
    execute_owned(
        store,
        root,
        trial,
        config,
        cancel,
        Owner {
            campaign_id: &campaign["id"],
            arm: &campaign["arm"],
            version: &campaign["source_identity"]["ngspice_version"],
            executable: &campaign["source_identity"]["ngspice_executable"],
            timeout: positive(&campaign["native"]["per_trial_timeout_seconds"], 600)?,
        },
    )
}
/// A fixed pilot point consumes the independent three-attempt stage allocation.
/// It shares only the existing bounded process/deck/readback implementation.
#[cfg(windows)]
pub fn execute_pilot(
    store: &mut Store,
    root: &Path,
    plan: &Value,
    trial: &Value,
    config: &Config,
    cancel: &AtomicBool,
) -> Result<Execution> {
    use metaclaw_amplifier::t1::pilot;
    pilot::validate_plan(plan)?;
    if files::yaml(&root.join("smoke-plan.yaml"), 1 << 20)? != *plan
        || ledger::snapshot(store)?["allocation"] != plan["allocation"]
    {
        return Err("Pilot plan differs from its durable stage owner".into());
    }
    let point = pilot::points()?
        .into_iter()
        .find(|(label, _, _)| trial["candidate_id"] == format!("t1smk_{label}"))
        .ok_or("Unknown fixed pilot point")?;
    if trial["indices"] != point.2 || trial["purpose"] != "smoke" || trial["sequence"] != 1 {
        return Err("Pilot native request differs from its original fixed point".into());
    }
    execute_owned(
        store,
        root,
        trial,
        config,
        cancel,
        Owner {
            campaign_id: &plan["smoke_id"],
            arm: &json!("smoke"),
            version: &plan["ngspice_version"],
            executable: &plan["ngspice_executable"],
            timeout: 120,
        },
    )
}
#[cfg(windows)]
struct Owner<'a> {
    campaign_id: &'a Value,
    arm: &'a Value,
    version: &'a Value,
    executable: &'a Value,
    timeout: u64,
}
#[cfg(windows)]
fn execute_owned(
    store: &mut Store,
    root: &Path,
    trial: &Value,
    config: &Config,
    cancel: &AtomicBool,
    owner: Owner<'_>,
) -> Result<Execution> {
    records::checked_trial(trial)?;
    if trial["status"] != "reserved"
        || trial["campaign_id"] != *owner.campaign_id
        || trial["arm"] != *owner.arm
        || store.get(text(&trial["id"])?, None)?.as_ref() != Some(trial)
    {
        return Err("Native execution requires the exact durable reserved trial".into());
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("T1 cancelled before charge/launch".into());
    }
    regular(&config.worker_executable)?;
    regular(&config.ngspice_executable)?;
    if !config.expected_version.starts_with("ngspice-")
        || config.expected_version.len() > 128
        || *owner.version != config.expected_version
        || *owner.executable != json!(config.ngspice_executable)
    {
        return Err("Explicit qualified ngspice version required".into());
    }
    files::safe(root)?;
    let models = root.join("snapshot/models");
    model_files(&models)?;
    let dir = root.join(text(&trial["run_directory"])?);
    files::directory(dir.parent().ok_or("Trial parent absent")?)?;
    fs::create_dir(&dir).map_err(|e| format!("Fresh trial directory required: {e}"))?;
    files::safe(&dir)?;
    let timeout = owner.timeout;
    let receipt = ledger::reserve(
        store,
        ledger::Request {
            family: "t1_trial",
            case: text(&trial["id"])?,
            engine: "ngspice",
            timeout,
            heavy: false,
            resources: &json!({"native_launches":1,"threads":2,"memory_bytes":MEMORY,"artifact_bytes":ARTIFACT,"hard_process_memory_limit":true}),
            at: &files::now()?,
        },
    )?;
    let request = json!({"schema":"metaclaw.rfic-t1-native-worker/1","config":config,"campaign_root":root,"trial":trial,"execution":receipt,"model_snapshot":models,"timeout_seconds":timeout});
    dispatch(
        store,
        Dispatch {
            argument: "--request",
            dir: &dir,
            config,
            receipt,
            request,
            timeout,
            cancel,
        },
        || readback(&dir, &models, trial),
    )
}
#[cfg(windows)]
pub(super) struct Dispatch<'a> {
    pub argument: &'static str,
    pub dir: &'a Path,
    pub config: &'a Config,
    pub receipt: Value,
    pub request: Value,
    pub timeout: u64,
    pub cancel: &'a AtomicBool,
}
/// Reserve/validate in the controller first, then use one process lifecycle for
/// trials and the separately allocated fixed verification requests.
#[cfg(windows)]
pub(super) fn dispatch(
    store: &mut Store,
    d: Dispatch<'_>,
    replay: impl FnOnce() -> Result<Value>,
) -> Result<Execution> {
    let (dir, config, receipt, timeout, cancel) = (d.dir, d.config, d.receipt, d.timeout, d.cancel);
    if receipt
        .get("run_directory")
        .is_some_and(|p| *p != json!(dir))
    {
        return Err("Dispatch directory differs from its durable reservation".into());
    }
    let start = Instant::now();
    let mut cleanup = true;
    let mut cancelled = false;
    let mut close = Value::Null;
    let result = (|| -> Result<Value> {
        let path = dir.join("worker-request.json");
        files::new(&path, &d.request)?;
        let mut process = crate::lens_process::LensProcess::spawn(
            &config.worker_executable,
            &[d.argument.into(), path.to_string_lossy().into()],
            dir,
            MEMORY,
        )
        .map_err(|e| {
            if e.code == metaclaw_contracts::ErrorCode::CleanupFailed {
                cleanup = false;
            }
            e.to_string()
        })?;
        cleanup = false;
        let observation = (|| -> Result<()> {
            files::new(&dir.join("worker-owner.json"), process.identity())?;
            loop {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    return Err("T1 cancelled".into());
                }
                if start.elapsed() >= Duration::from_secs(timeout) {
                    return Err("T1 per-trial timeout exceeded".into());
                }
                if files::tree_bytes(dir)? > ARTIFACT {
                    return Err("T1 per-trial artifact ceiling exceeded".into());
                }
                if process.exited().map_err(|e| e.to_string())? {
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Ok(())
        })();
        if observation.is_err() {
            let _ = files::save(
                &dir.join("cancel.requested"),
                b"Stop requested by owned T1 controller\n",
                false,
            );
        }
        close = if observation.is_ok() {
            natural_close(&mut process)?
        } else {
            process
                .terminate_and_wait(Duration::from_secs(5))
                .map_err(|e| e.to_string())?
        };
        cleanup = close["child_exited"] == true && close["active_job_processes"] == 0;
        files::new(&dir.join("worker-close.json"), &close)?;
        observation?;
        if close["exit_code"] != 0 || close["forced_owned_job_termination"] == true {
            return Err("T1 worker failed; retained log/output must be inspected".into());
        }
        let outcome = files::json(&dir.join("outcome.json"), 1 << 20)?;
        let actual = replay()?;
        if outcome != actual {
            return Err("Worker result differs from exact retained native replay".into());
        }
        Ok(outcome)
    })();
    let status = if !cleanup {
        "completion_unknown"
    } else if result.is_ok() {
        "process_completed"
    } else {
        "failed_or_interrupted"
    };
    let mut details = json!({"engine_version":config.expected_version,"peak_rss_bytes":null,"artifact_bytes":files::tree_bytes(dir).ok(),"exit_code":close["exit_code"],"cleanup_verified":cleanup,"owned_process_close":close,"error":result.as_ref().err()});
    if receipt.get("run_directory").is_none() {
        details["run_directory"] = json!(dir);
    }
    let receipt = ledger::finish(
        store,
        &receipt,
        &details,
        status,
        start.elapsed().as_secs_f64(),
        &files::now()?,
    )?;
    files::save_yaml(&dir.join("native-receipt.yaml"), &receipt, false)?;
    Ok(Execution {
        receipt,
        outcome: result.as_ref().ok().cloned(),
        error: result.err(),
        cancelled,
        cleanup_verified: cleanup,
    })
}

#[cfg(test)]
mod deck_compatibility {
    use super::deck_bytes_match;
    #[test]
    fn exact_windows_text_encoding_only() {
        assert!(deck_bytes_match(b"V1 a 0 1\n.end\n", "V1 a 0 1\n.end\n"));
        assert!(deck_bytes_match(
            b"V1 a 0 1\r\n.end\r\n",
            "V1 a 0 1\n.end\n"
        ));
        assert!(!deck_bytes_match(b"V1 a 0 1\r\n.end\n", "V1 a 0 1\n.end\n"));
        assert!(!deck_bytes_match(
            b"V1 a 0 2\r\n.end\r\n",
            "V1 a 0 1\n.end\n"
        ));
    }
}
