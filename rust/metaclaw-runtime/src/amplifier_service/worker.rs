use super::{Config, Result, policy, storage};
use metaclaw_amplifier::{contract, deck, raw, readback, source};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
const MODEL_NAMES: [&str; 4] = [
    "cornerHBT.lib",
    "sg13g2_hbt_mod.lib",
    "sg13g2_hbt_mod_mismatch.lib",
    "sg13g2_hbt_stat.lib",
];
pub fn validate_paths(c: &Config) -> Result<()> {
    for (p, dir) in [
        (&c.worker_executable, false),
        (&c.ngspice_executable, false),
        (&c.model_root, true),
        (&c.qualification_root, true),
        (&c.allocation_plan, false),
        (&c.allocation_ledger, true),
    ] {
        if !p.is_absolute() {
            return Err("Amplifier configuration requires explicit absolute paths".into());
        }
        storage::safe(p)?;
        if if dir { !p.is_dir() } else { !p.is_file() } {
            return Err("Configured amplifier dependency is unavailable".into());
        }
    }
    policy::plan(c)?;
    Ok(())
}
fn models(c: &Config) -> Result<Vec<(PathBuf, String)>> {
    let mut paths = vec![];
    for name in MODEL_NAMES {
        let p = c.model_root.join("ngspice").join(name);
        storage::bytes(&p, 1 << 20)?;
        paths.push((p, format!("models/{name}")));
    }
    let model = storage::bytes(&c.model_root.join("ngspice/sg13g2_hbt_mod.lib"), 1 << 20)?;
    let model = String::from_utf8_lossy(&model);
    if !model.contains(".subckt npn13G2 c b e bn") || !model.contains("level = 9") {
        return Err("Model no longer exposes the reviewed four-terminal VBIC interface".into());
    }
    for (p, dest) in [
        ("LICENSE", "models/LICENSE"),
        ("academy/input_matching.sch", "source/input_matching.sch"),
        ("academy/LICENSE", "source/LICENSE"),
    ] {
        let p = c.model_root.join(p);
        storage::bytes(&p, 1 << 20)?;
        paths.push((p, dest.into()));
    }
    Ok(paths)
}
fn command(exe: &Path, dir: &Path) -> Command {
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
fn version(c: &Config, dir: &Path) -> Result<String> {
    let out = File::create(dir.join("version.stdout")).map_err(|e| e.to_string())?;
    let err = File::create(dir.join("version.stderr")).map_err(|e| e.to_string())?;
    let mut p = command(&c.ngspice_executable, dir)
        .arg("-v")
        .stdout(out)
        .stderr(err)
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = Instant::now();
    let result = (|| {
        loop {
            if let Some(status) = p.try_wait().map_err(|e| e.to_string())? {
                if !status.success() {
                    return Err("ngspice version probe failed".into());
                }
                break;
            }
            if start.elapsed() > Duration::from_secs(10) || storage::tree_bytes(dir)? > 16 << 20 {
                return Err("ngspice version probe exceeded bounds".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let data = [
            storage::bytes(&dir.join("version.stdout"), 64 << 10)?,
            storage::bytes(&dir.join("version.stderr"), 64 << 10)?,
        ]
        .concat();
        String::from_utf8_lossy(&data)
            .lines()
            .map(|l| l.trim_matches(['*', ' ']).trim())
            .find(|l| l.starts_with("ngspice-"))
            .map(str::to_owned)
            .ok_or("Native executable did not identify itself as ngspice".into())
    })();
    if result.is_err() {
        let _ = p.kill();
        p.wait()
            .map_err(|e| format!("Version probe cleanup failed: {e}"))?;
    }
    result
}
pub fn profile(c: &Config, version: &str) -> Result<Value> {
    models(c)?;
    let admitted = storage::yaml(
        &c.qualification_root.join("circuit/model-admission.yaml"),
        128 << 10,
    )?;
    let numerical = storage::yaml(
        &c.qualification_root
            .join("circuit/numerical-qualification.yaml"),
        1 << 20,
    )?;
    let model_revision = &source::reference()["project"]["model_revision"];
    let model_ok = admitted["native_model_load_passed"] == true
        && admitted["model_revision"] == *model_revision
        && admitted["solver_version"] == version;
    let qualified = numerical["model_revision"] == *model_revision
        && numerical["solver"]["engine"] == "ngspice"
        && numerical["solver"]["version"] == version;
    let allowance = policy::remaining(c)?;
    let mut caps = serde_json::Map::new();
    for (kind, family) in [("dc_ac", "circuit"), ("nonlinear", "nonlinear")] {
        let reason = if !model_ok {
            "Native model interface/version qualification differs"
        } else if !qualified || numerical[format!("{kind}_passed")] != true {
            "Native numerical qualification is unavailable"
        } else if allowance["families"][family]["allowed"] != true {
            "Explicit native amplifier allocation is exhausted; saved results remain available"
        } else {
            ""
        };
        caps.insert(
            kind.into(),
            json!({"ready":reason.is_empty(),"reason":reason}),
        );
    }
    for kind in ["passive_em", "fields"] {
        caps.insert(kind.into(),json!({"ready":false,"reason":"No qualified die-core extraction and complex field basis"}));
    }
    Ok(
        json!({"capabilities":caps,"solver":{"engine":"ngspice","version":version},"run_allowance":allowance,"readiness":{"source_available":true,"native_model_load":model_ok}}),
    )
}
/// Field readiness for exactly this project and, only when ready, the retained
/// overlay. The record is embedded evidence, so it does not depend on the native
/// ngspice probe; any other die or setting carries the refusal and no artifact.
pub fn fields(project: &Value) -> (Value, Option<&'static Value>) {
    match source::field_overlay_for(project) {
        Ok(overlay) => (json!({"ready":true,"reason":""}), Some(overlay)),
        Err(reason) => (json!({"ready":false,"reason":reason}), None),
    }
}
pub fn model(project: &Value, profile: &Value) -> Result<Value> {
    source::validate_project(project)?;
    let r = source::reference();
    let layout = source::resolve_layout(project)?;
    let mut admitted = r["admitted_settings"].clone();
    if source::routed_die(project) {
        // One fixed geometry: no physical edit is offered on the routed die.
        admitted
            .as_object_mut()
            .ok_or("Invalid admitted amplifier settings")?
            .retain(|key, _| !key.starts_with("physical_parameters."));
    }
    let mut capabilities = profile["capabilities"].clone();
    let (capability, overlay) = fields(project);
    capabilities["fields"] = capability;
    let mut model = json!({"schema":"metahz.rfic-amplifier-model/v1","project":project,"admitted_settings":admitted,"capabilities":capabilities,
        "solver":profile["solver"],"sources":r["sources"],"circuit":{"instances":r["instances"],"nets":r["nets"]},"readiness":profile["readiness"],
        "run_allowance":profile["run_allowance"],"coverage":layout["coverage"],"layout":layout,
        "limitations":["Circuit-only matching with fixed series-loss Q approximation at 50 GHz.","Full physical layout, extraction and coupled fields have separate readiness.","Model validity excursions are reported, never treated as validated performance."]});
    if let Some(overlay) = overlay {
        model["field_overlay"] = overlay.clone();
    }
    Ok(model)
}
fn cancelled(dir: &Path) -> Result<()> {
    if dir.join("cancel.requested").exists() {
        Err("Native amplifier analysis cancelled".into())
    } else {
        Ok(())
    }
}
fn execute(c: &Config, dir: &Path, project: &Value, version: &str) -> Result<Value> {
    cancelled(dir)?;
    for (p, dest) in models(c)? {
        let dest = dir.join(dest);
        storage::directory(dest.parent().unwrap())?;
        storage::save(&dest, &storage::bytes(&p, 1 << 20)?, false)?;
    }
    let r = source::reference();
    storage::save_yaml(
        &dir.join("source/mapping.yaml"),
        &json!({"model_revision":project["model_revision"],"sources":r["sources"],"instances":r["instances"],
        "adaptations":["Fixed series loss at Q=13 and 50 GHz for CQ1/LQ1.","Separate admitted supply/bias parameters; original tutorial values retained in profile.","Electrically neutral zero-volt terminal and RF-port current probes."]}),
        false,
    )?;
    storage::save(
        &dir.join("circuit.cir"),
        deck::compile(project, false)?.as_bytes(),
        false,
    )?;
    storage::save_yaml(&dir.join("project.yaml"), project, false)?;
    let family = if project["analysis"]["kind"] == "nonlinear" {
        "nonlinear"
    } else {
        "circuit"
    };
    let (ledger_path, mut receipt) = policy::reserve(c, family, dir)?;
    storage::new(
        &dir.join("native-ledger.json"),
        &json!({"ledger_id":receipt["ledger_id"],"run_directory":dir}),
    )?;
    let start = Instant::now();
    let process = (|| {
        let out = File::create(dir.join("stdout.log")).map_err(|e| e.to_string())?;
        let err = File::create(dir.join("stderr.log")).map_err(|e| e.to_string())?;
        command(&c.ngspice_executable, dir)
            .args(["-n", "-b", "-o", "native.log", "circuit.cir"])
            .stdout(out)
            .stderr(err)
            .spawn()
            .map_err(|e| e.to_string())
    })();
    let mut child = match process {
        Ok(p) => p,
        Err(e) => {
            receipt["error"] = json!(e);
            receipt["native_spawn_failed"] = json!(true);
            receipt["status"] = json!("failed_or_interrupted");
            storage::save_yaml(&ledger_path, &receipt, true)?;
            return Err(e);
        }
    };
    receipt["native_pid"] = json!(child.id());
    #[cfg(windows)]
    {
        receipt["creation_filetime_100ns"] = json!(crate::native_times(&child).map(|t| t.0));
    }
    receipt["engine_version"] = json!(version);
    let result: Result<()> = (|| {
        storage::save_yaml(&ledger_path, &receipt, true)?;
        loop {
            cancelled(dir)?;
            if start.elapsed().as_secs_f64() > receipt["timeout_seconds"].as_f64().unwrap() {
                return Err("Native circuit timeout reached".into());
            }
            if storage::tree_bytes(dir)? > receipt["limits"]["artifact_bytes"].as_u64().unwrap() {
                return Err("Native circuit artifact limit reached".into());
            }
            if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
                receipt["exit_code"] = json!(status.code());
                if !status.success() {
                    return Err("Native circuit exited unsuccessfully; inspect native.log".into());
                }
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        cancelled(dir)?;
        let log = storage::bytes(&dir.join("native.log"), 4 << 20)?;
        let log = String::from_utf8_lossy(&log).to_lowercase();
        let failures = [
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
        ];
        if failures.iter().any(|s| log.contains(s)) {
            return Err(
                "Native circuit reported a model/analysis error; inspect native.log".into(),
            );
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = child.kill();
    }
    let exit = child
        .wait()
        .map_err(|e| format!("Native child wait failed: {e}"))?;
    receipt["exit_code"] = json!(exit.code());
    receipt["elapsed_seconds"] = json!(start.elapsed().as_secs_f64());
    receipt["finished_at"] = json!(storage::now()?);
    receipt["status"] = json!(if result.is_ok() {
        "process_completed"
    } else {
        "failed_or_interrupted"
    });
    receipt["child_exited"] = json!(true); // Host verifies the entire Job before releasing time.
    if let Err(e) = &result {
        receipt["error"] = json!(e);
    }
    storage::save_yaml(&ledger_path, &receipt, true)?;
    result?;
    Ok(
        json!({"engine":"ngspice","version":version,"exit_code":exit.code(),"elapsed_seconds":start.elapsed().as_secs_f64()}),
    )
}
pub fn run(path: &Path) -> Result<()> {
    let request = storage::json(path, 128 << 10)?;
    let c: Config = serde_json::from_value(request["config"].clone()).map_err(|e| e.to_string())?;
    validate_paths(&c)?;
    let dir = path
        .parent()
        .ok_or("Worker request lacks owner directory")?;
    storage::safe(dir)?;
    if request["schema"] != "metaclaw.amplifier-worker/1"
        || !contract::run_id(dir.file_name().and_then(|s| s.to_str()).unwrap_or_default())
        || dir.canonicalize().map_err(|e| e.to_string())?.parent()
            != Some(
                c.root
                    .canonicalize()
                    .map_err(|e| e.to_string())?
                    .join(if request["command"] == "probe" {
                        "probes"
                    } else {
                        "jobs"
                    })
                    .as_path(),
            )
    {
        return Err("Worker request is outside its configured owner".into());
    }
    let version = version(&c, dir)?;
    let profile = profile(&c, &version)?;
    if request["command"] == "probe" {
        return storage::new(&dir.join("probe.json"), &profile);
    }
    if request["command"] != "evaluate"
        || request["run_id"].as_str() != dir.file_name().and_then(|s| s.to_str())
        || !contract::run_id(request["input_id"].as_str().unwrap_or_default())
    {
        return Err("Invalid amplifier worker command/identity".into());
    }
    let project = &request["project"];
    source::validate_project(project)?;
    let kind = project["analysis"]["kind"].as_str().unwrap();
    if profile["capabilities"][kind]["ready"] != true {
        return Err(profile["capabilities"][kind]["reason"]
            .as_str()
            .unwrap_or("Native analysis unavailable")
            .into());
    }
    // The canonical imported layout exceeds the small block encoder's node
    // budget. JSON is an exact YAML 1.2 subset accepted by the original bounded
    // yaml_io reader; keep the original artifact name and model document.
    let snapshot =
        serde_json::to_vec_pretty(&model(project, &profile)?).map_err(|e| e.to_string())?;
    if snapshot.len() as u64 > storage::DOCUMENT {
        return Err("Amplifier model snapshot exceeds 16 MiB".into());
    }
    storage::save(&dir.join("model-snapshot.yaml"), &snapshot, false)?;
    let solver = execute(&c, dir, project, &version)?;
    let read = |name: &str| -> Result<raw::Raw> {
        cancelled(dir)?;
        let b = storage::bytes(&dir.join(name), storage::ARTIFACT)?;
        raw::parse(std::str::from_utf8(&b).map_err(|e| e.to_string())?)
    };
    let mut result = readback::calculate(
        project,
        &read("op.raw")?,
        &read("ac1.raw")?,
        &read("ac2.raw")?,
        false,
        |i| read(&format!("tran{i}.raw")),
    )?;
    result["schema"] = json!(contract::RESULT_SCHEMA);
    result["run_id"] = request["run_id"].clone();
    result["input_id"] = request["input_id"].clone();
    result["project"] = project.clone();
    result["created_at"] = json!(storage::now()?);
    result["solver"] = solver;
    result["validation"]["native_executed"] = json!(true);
    let mut artifacts = serde_json::Map::new();
    let mut native_paths = vec![];
    for sub in ["models", "source"] {
        for e in fs::read_dir(dir.join(sub)).map_err(|e| e.to_string())? {
            native_paths.push(e.map_err(|e| e.to_string())?.path());
        }
    }
    native_paths.sort();
    for (i, p) in native_paths.into_iter().enumerate() {
        let name = format!("native-{i:03}-{}", p.file_name().unwrap().to_string_lossy());
        storage::save(&dir.join(&name), &storage::bytes(&p, 1 << 20)?, false)?;
    }
    for e in fs::read_dir(dir).map_err(|e| e.to_string())? {
        let p = e.map_err(|e| e.to_string())?.path();
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        if [
            "circuit.cir",
            "native.log",
            "op.raw",
            "ac1.raw",
            "ac2.raw",
            "stdout.log",
            "stderr.log",
            "project.yaml",
            "input.yaml",
            "model-snapshot.yaml",
        ]
        .contains(&name.as_str())
            || name.starts_with("native-") && !name.ends_with(".json")
            || name.starts_with("tran") && name.ends_with(".raw")
        {
            storage::safe(&p)?;
            let m = fs::metadata(&p).map_err(|e| e.to_string())?;
            if !m.is_file() || m.len() > storage::ARTIFACT {
                return Err("Invalid native artifact".into());
            }
            artifacts.insert(name.clone(), json!({"path":name,"bytes":m.len()}));
        }
    }
    result["artifacts"] = json!(artifacts);
    cancelled(dir)?;
    contract::validate_result(
        &result,
        project,
        request["run_id"].as_str().unwrap(),
        request["input_id"].as_str().unwrap(),
    )?;
    storage::save_yaml(&dir.join("result.yaml"), &result, false)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Value {
        json!({"capabilities":{"dc_ac":{"ready":true,"reason":""},"nonlinear":{"ready":true,"reason":""},
            "passive_em":{"ready":false,"reason":"none"},"fields":{"ready":false,"reason":"none"}},
            "solver":{"engine":"ngspice","version":"fixture"},"readiness":{},"run_allowance":{}})
    }
    fn coupled_point() -> Value {
        let mut p = source::reference()["project"].clone();
        p["layout_revision"] = source::candidate()["source"]["revision_id"].clone();
        p["parameters"]["collector_supply_V"] = json!(1.3);
        p["parameters"]["base_bias_supply_V"] = json!(1.1);
        p["source"]["available_power_dBm"] = json!(-20.0);
        p
    }
    #[test]
    fn field_overlay_is_ready_only_on_the_routed_die_at_the_coupled_point() {
        let p = coupled_point();
        assert_eq!(p["analysis"]["frequency_Hz"], 50e9);
        assert_eq!(p["analysis"]["temperature_C"], 27.0);
        assert_eq!(p["physical_parameters"]["access_widening_um"], 0.0);
        let m = model(&p, &profile()).unwrap();
        assert_eq!(m["project"], p);
        assert_eq!(
            m["capabilities"]["fields"],
            json!({"ready":true,"reason":""})
        );
        assert_eq!(m["capabilities"]["passive_em"]["ready"], false);
        let overlay = &m["field_overlay"];
        assert_eq!(overlay["schema"], "metahz.rfic-amplifier-field-overlay/v1");
        assert_eq!(overlay["sample_count"], 2668);
        assert_eq!(
            overlay["binding"]["geometry_revision"],
            source::ROUTED_FIELD_DIE
        );
        assert_eq!(
            overlay["binding"]["port_order"].as_array().unwrap().len(),
            9
        );
        for key in ["x_um", "y_um", "z_um"] {
            assert_eq!(overlay[key].as_array().unwrap().len(), 2668);
        }
        for field in ["E_rms_V_m", "H_rms_A_m"] {
            for axis in ["x", "y", "z"] {
                for part in ["re", "im"] {
                    let samples = overlay[field][axis][part].as_array().unwrap();
                    assert_eq!(samples.len(), 2668);
                    assert!(
                        samples
                            .iter()
                            .all(|v| v.as_f64().is_some_and(f64::is_finite))
                    );
                }
            }
        }
        // The model the page validates: routed layout, its revision, no physical edit.
        assert_eq!(m["layout"]["source"]["revision_id"], p["layout_revision"]);
        assert_eq!(
            m["layout"]["variant"]["geometry_revision"],
            source::ROUTED_FIELD_DIE
        );
        assert_eq!(m["layout"]["parameters"], p["physical_parameters"]);
        assert_eq!(
            m["layout"]["flattened_shapes"].as_array().unwrap().len(),
            3105
        );
        assert!(
            m["admitted_settings"]
                .get("physical_parameters.access_widening_um")
                .is_none()
        );
        assert!(
            m["admitted_settings"]
                .get("parameters.collector_supply_V")
                .is_some()
        );
    }
    #[test]
    fn any_other_bias_drive_frequency_or_die_has_a_reason_and_no_artifact() {
        let edits: [(&str, &str, Value); 7] = [
            ("parameters", "collector_supply_V", json!(1.5)),
            ("parameters", "collector_supply_V", json!(1.2)),
            ("parameters", "base_bias_supply_V", json!(1.15)),
            ("source", "available_power_dBm", json!(-30.0)),
            ("source", "available_power_dBm", json!(-20.5)),
            ("analysis", "frequency_Hz", json!(51e9)),
            ("source", "enabled", json!(false)),
        ];
        for (section, key, value) in edits {
            let mut p = coupled_point();
            p[section][key] = value;
            let m = model(&p, &profile()).unwrap();
            assert_eq!(m["capabilities"]["fields"]["ready"], false, "{key}");
            let reason = m["capabilities"]["fields"]["reason"].as_str().unwrap();
            assert!(
                reason.contains("different bias, drive, temperature or frequency"),
                "{reason}"
            );
            assert!(m.get("field_overlay").is_none(), "{key}");
            assert_eq!(
                m["layout"]["flattened_shapes"].as_array().unwrap().len(),
                3105
            );
        }
        // The same coupled settings on the source core, and the unchanged preset.
        let mut core = coupled_point();
        core["layout_revision"] = source::reference()["project"]["layout_revision"].clone();
        for p in [core, source::reference()["project"].clone()] {
            let m = model(&p, &profile()).unwrap();
            assert_eq!(m["capabilities"]["fields"]["ready"], false);
            let reason = m["capabilities"]["fields"]["reason"].as_str().unwrap();
            assert!(reason.contains(source::ROUTED_FIELD_DIE), "{reason}");
            assert!(m.get("field_overlay").is_none());
            assert_eq!(
                m["layout"]["flattened_shapes"].as_array().unwrap().len(),
                2881
            );
            assert!(
                m["admitted_settings"]
                    .get("physical_parameters.access_widening_um")
                    .is_some()
            );
        }
        // A physical edit of the routed die and an unknown die are refused outright.
        let mut widened = coupled_point();
        widened["physical_parameters"]["access_widening_um"] = json!(0.5);
        assert!(model(&widened, &profile()).is_err());
        let mut unknown = coupled_point();
        unknown["layout_revision"] = json!("ihp-sg13g2-another-die");
        assert!(model(&unknown, &profile()).is_err());
    }
}
