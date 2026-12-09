//! Library entry points equivalent to the legacy `harp` CLI (`worker.py`):
//! `describe`, `plan`, `run`, `resume` and `cancel`, plus the artifact
//! boundary (`fields.npz`, `observations.npz`, `result.json`, `job.json`).
//! Passive execution never calls an external EM engine. Python writes YAML
//! manifests; the Rust boundary writes JSON with the same keys and NumPy
//! artifacts with the same member names. The Python-only `qualify`,
//! `benchmark` and `report` commands drive Python benchmark suites and are
//! not part of this route.
use super::compiler::{CompiledStudy, case_precision, compile_case};
use super::contract::{
    self, BACKEND_ID, DISPLAY_NAME, IMPLEMENTATION_REVISION, MODES, TECHNICAL_NAME, validate_case,
};
use super::error::{GenericError, GenericResult};
use super::executor::{
    PassiveResult, PreparedStudy, RunOptions, prepare, prepare_checkpoint, resolve_checkpoint,
    run_passive,
};
use super::npz::{self, Array};
use super::store::{timestamp, unique_id};
use crate::local_coupling::scalar::Real;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Generic-route capability record (`capabilities.describe()` subset that
/// this owner implements; the physical antenna route is a different owner).
pub fn describe() -> Value {
    json!({
        "schema": "metahz.harp-capabilities/1", "backend_id": BACKEND_ID,
        "display_name": DISPLAY_NAME, "technical_name": TECHNICAL_NAME,
        "rust_module": "metaclaw_harp::generic", "implementation_revision": IMPLEMENTATION_REVISION,
        "modes": MODES.iter().map(|m| (m.to_string(), json!({"status": "experimental", "qualification": "See current HARP evidence"})))
            .collect::<serde_json::Map<_, _>>(),
        "independent_passive_execution": true,
        "devices": ["cpu"], "cuda": "not ported to the Rust generic route",
        "legacy_discrete_fixture_envelope": "validate_case retains PEC/periodic numerical fixtures",
        "boundaries": ["pec", "periodic"], "materials": ["positive_isotropic_epsilon_mu", "nonnegative_ohmic_sigma"],
        "active_rfic_qualified": false, "full_die_qualified": false,
        "absorbing_boundary_qualified": false, "nonconforming_refinement_qualified": false,
        "website_published": false, "installed_runtime_delivered": false
    })
}

/// `cancel --job`: request cancellation at the next chunk boundary.
pub fn cancel(job: &Path) -> GenericResult<()> {
    if !job.join("job.json").is_file() {
        return Err(GenericError::value("Unknown HARP job directory"));
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(job.join("cancel.requested"))?;
    Ok(())
}

fn write_new(path: &Path, value: &Value) -> GenericResult<()> {
    if path.exists() {
        return Err(GenericError::io(format!(
            "{} already exists",
            path.display()
        )));
    }
    std::fs::write(
        path,
        serde_json::to_string_pretty(value).map_err(|e| GenericError::io(e.to_string()))?,
    )?;
    Ok(())
}

/// `_write_result`: field and observation artifacts plus `result.json`.
pub fn write_result<T: Real>(
    result: &PassiveResult<T>,
    directory: &Path,
    case: &Value,
    compiled: &CompiledStudy<T>,
) -> GenericResult<Value> {
    let started = Instant::now();
    std::fs::create_dir_all(directory)?;
    let mut record = result.record.clone();
    let mesh = &compiled.mesh;
    if let Some(fields) = &result.final_fields {
        let path = directory.join("fields.npz");
        let lanes = fields.lanes;
        let shape = |rows: usize| {
            if lanes == 1 {
                vec![rows]
            } else {
                vec![rows, lanes]
            }
        };
        let mut arrays = BTreeMap::new();
        arrays.insert(
            "electric_v_m".to_string(),
            Array::real(&fields.electric_v_m, &shape(mesh.ne())),
        );
        arrays.insert(
            "magnetic_a_m".to_string(),
            Array::real(&fields.magnetic_a_m, &shape(mesh.nh())),
        );
        let exyz: Vec<f64> = mesh
            .electric_coordinates_m
            .iter()
            .flatten()
            .copied()
            .collect();
        let hxyz: Vec<f64> = mesh
            .magnetic_coordinates_m
            .iter()
            .flatten()
            .copied()
            .collect();
        arrays.insert(
            "electric_coordinates_m".to_string(),
            Array::f64(&exyz, &[mesh.ne(), 3]),
        );
        arrays.insert(
            "magnetic_coordinates_m".to_string(),
            Array::f64(&hxyz, &[mesh.nh(), 3]),
        );
        arrays.insert(
            "electric_components".to_string(),
            Array::i8(&mesh.electric_components, &[mesh.ne()]),
        );
        arrays.insert(
            "magnetic_components".to_string(),
            Array::i8(&mesh.magnetic_components, &[mesh.nh()]),
        );
        npz::save(&path, &arrays)?;
        record.insert("fields_artifact".into(), json!(path.to_string_lossy()));
    }
    let path = directory.join("observations.npz");
    let [f, m, l] = result.monitor_shape;
    let (re, im): (Vec<f64>, Vec<f64>) = (
        result
            .monitor_dft
            .iter()
            .step_by(2)
            .map(|x| x.to_f64())
            .collect(),
        result
            .monitor_dft
            .iter()
            .skip(1)
            .step_by(2)
            .map(|x| x.to_f64())
            .collect(),
    );
    let mut arrays = BTreeMap::new();
    let real_of = |v: &[f64]| {
        if T::BYTES == 4 {
            Array::f32(&v.iter().map(|&x| x as f32).collect::<Vec<_>>(), &[f, m, l])
        } else {
            Array::f64(v, &[f, m, l])
        }
    };
    arrays.insert("dft_real".to_string(), real_of(&re));
    arrays.insert("dft_imag".to_string(), real_of(&im));
    let frequencies = contract::f64_list(case, "frequencies_hz");
    arrays.insert(
        "frequencies_hz".to_string(),
        Array::f64(&frequencies, &[frequencies.len()]),
    );
    let history_shape = result
        .monitor_history
        .as_ref()
        .map(|h| vec![h.len() / (m * l).max(1), m, l]);
    if let (Some(h), Some(shape)) = (&result.monitor_history, &history_shape) {
        arrays.insert("history".to_string(), Array::real(h, shape));
    }
    npz::save(&path, &arrays)?;
    record.insert(
        "monitor_dft".into(),
        json!({"artifact": path.to_string_lossy(), "shape": [f, m, l],
               "dtype": T::NAME, "frequencies_hz": frequencies,
               "convention": super::observations::CONVENTION, "history_shape": history_shape}),
    );
    record.insert(
        "observations_artifact".into(),
        json!(path.to_string_lossy()),
    );
    record.insert("recorded_at".into(), json!(timestamp()));
    record.insert("external_em_imports_disabled".into(), json!(true));
    record.insert("input_case".into(), case.clone());
    let export = started.elapsed().as_secs_f64();
    record.insert("field_export_seconds".into(), json!(export));
    let total = record
        .get("total_seconds")
        .and_then(Value::as_f64)
        .unwrap_or(0.)
        + export;
    record.insert("total_seconds".into(), json!(total));
    let scope = record
        .get("timing_scope")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    record.insert(
        "timing_scope".into(),
        json!(format!("{scope}; field artifact compilation/export included, final JSON manifest write excluded; parent process timing includes startup and all writes")),
    );
    let value = Value::Object(record);
    write_new(&directory.join("result.json"), &value)?;
    Ok(value)
}

fn plan_typed<T: Real>(case: &Value, out: &Path, mode: &str) -> GenericResult<Value> {
    let compiled = compile_case::<T>(case, mode)?;
    let prepared = prepare(compiled, mode)?;
    std::fs::create_dir_all(out)?;
    let value = json!({
        "schema": "metahz.harp-plan/1", "case": case, "requested_mode": mode,
        "selected_mode": prepared.selected_mode, "region_mode_map": prepared.stepper.region_modes(),
        "decisions": prepared.decision_log, "prepare_seconds": prepared.prepare_seconds,
        "implementation_revision": IMPLEMENTATION_REVISION
    });
    write_new(&out.join("plan.json"), &value)?;
    Ok(value)
}

/// `plan --project --out --mode`: prepare (including qualification) and
/// record the frozen representation without propagating.
pub fn plan(project: &Value, out: &Path, mode: &str) -> GenericResult<Value> {
    let case = validate_case(project)?;
    match case_precision(&case) {
        "float32" => plan_typed::<f32>(&case, out, mode),
        _ => plan_typed::<f64>(&case, out, mode),
    }
}

fn execute<T: Real>(
    mut prepared: PreparedStudy<T>,
    case: &Value,
    out: &Path,
    resume: Option<&Path>,
    started: Instant,
) -> GenericResult<Value> {
    std::fs::create_dir_all(out)?;
    let job = out.join("job.json");
    if job.exists() {
        return Err(GenericError::io(
            "Use a new output directory; prior job evidence is immutable",
        ));
    }
    write_new(
        &job,
        &json!({"schema": "metahz.harp-job/1", "id": format!("harp_{}", &unique_id().replace('-', "")[..12]),
                "created_at": timestamp(), "case": case, "mode": prepared.requested_mode,
                "resume_from": resume.map(|p| p.to_string_lossy().to_string())}),
    )?;
    let cancel_file = out.join("cancel.requested");
    let mut cancel = move || cancel_file.exists();
    let compiled = prepared.compiled.clone();
    let mut result = run_passive(
        &mut prepared,
        RunOptions {
            cancel: Some(&mut cancel),
            checkpoint_dir: Some(out.join("checkpoints")),
            resume_record: resume.map(Path::to_path_buf),
        },
    )?;
    result.record.insert(
        "total_seconds".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    result.record.insert(
        "timing_scope".into(),
        json!("Complete worker pipeline from input load through compile, preparation, propagation and field reconstruction"),
    );
    write_result(&result, out, case, &compiled)
}

/// `run --project --out --mode`. Returns the written result record; its
/// `status` is `completed` or `cancelled`.
pub fn run(project: &Value, out: &Path, mode: &str) -> GenericResult<Value> {
    let started = Instant::now();
    let case = validate_case(project)?;
    macro_rules! go {
        ($t:ty) => {{
            let compiled = compile_case::<$t>(&case, mode)?;
            let prepared = prepare(compiled, mode)?;
            execute(prepared, &case, out, None, started)
        }};
    }
    match case_precision(&case) {
        "float32" => go!(f32),
        _ => go!(f64),
    }
}

/// `resume --job --out`: a job directory (its `checkpoints/current.json`)
/// or a checkpoint record.
pub fn resume(job: &Path, out: &Path) -> GenericResult<Value> {
    let started = Instant::now();
    let record_path = resolve_checkpoint(job)?;
    let text = std::fs::read_to_string(&record_path)?;
    let record: Value =
        serde_json::from_str(&text).map_err(|e| GenericError::value(e.to_string()))?;
    let case = validate_case(&record["case"])?;
    let mode = record["selected_mode"]
        .as_str()
        .unwrap_or("direct")
        .to_string();
    macro_rules! go {
        ($t:ty) => {{
            let compiled = compile_case::<$t>(&case, &mode)?;
            let prepared = prepare_checkpoint(compiled, &record_path)?;
            execute(prepared, &case, out, Some(&record_path), started)
        }};
    }
    match case_precision(&case) {
        "float32" => go!(f32),
        _ => go!(f64),
    }
}
