//! File-bound aperture-tiles worker: one request, one new output directory.
use super::{CudaTileExecutor, HostTileExecutor};
use metaclaw_harp::aperture_tiles::Complex64;
use metaclaw_harp::aperture_tiles::exec::TileExecutor;
use metaclaw_harp::aperture_tiles::plan::run_pass;
use metaclaw_harp::aperture_tiles::request::{
    MAX_REQUEST_BYTES, Parsed, complex_bytes, gradient_bytes, parse, result_json,
};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

/// File name of the PTX module next to the worker executable.
pub const PTX_FILE: &str = "metaclaw_aperture_tile.ptx";
/// Environment variable naming the PTX module.
pub const PTX_ENV: &str = "METACLAW_APERTURE_TILE_PTX";

/// Worker failure with its process exit code (2 = refusal, 1 = run failure).
#[derive(Debug)]
pub struct WorkerError {
    pub exit_code: i32,
    pub message: String,
}

fn refuse(message: String) -> WorkerError {
    WorkerError {
        exit_code: 2,
        message,
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn json_bytes(v: &Value) -> Vec<u8> {
    let mut out = serde_json::to_vec_pretty(v).unwrap_or_default();
    out.push(b'\n');
    out
}

/// PTX module path: the explicit argument, then [`PTX_ENV`], then
/// [`PTX_FILE`] beside the executable.
pub fn ptx_path(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if let Some(path) = std::env::var_os(PTX_ENV) {
        return Ok(PathBuf::from(path));
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the worker: {e}"))?;
    Ok(exe.with_file_name(PTX_FILE))
}

/// Executor for `parsed.device`.
pub fn executor(parsed: &Parsed, ptx: Option<&Path>) -> Result<Box<dyn TileExecutor>, String> {
    if parsed.device == "cpu" {
        return Ok(Box::new(HostTileExecutor::new(parsed.threads)));
    }
    let ordinal: i32 = parsed
        .device
        .strip_prefix("cuda:")
        .and_then(|n| n.parse().ok())
        .ok_or("device: expected \"cpu\" or \"cuda:N\"")?;
    let path = ptx_path(ptx)?;
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("cannot read the PTX module {}: {e}", path.display()))?;
    Ok(Box::new(CudaTileExecutor::new(ordinal, text)?))
}

fn run(
    parsed: &Parsed,
    ptx: Option<&Path>,
    output: &Path,
    progress: &mut dyn FnMut(&str),
) -> Result<Value, String> {
    let started = Instant::now();
    let mut exec = executor(parsed, ptx)?;
    let mut reference = HostTileExecutor::new(1);
    let result = run_pass(
        &parsed.setup,
        parsed.tiles.as_deref(),
        exec.as_mut(),
        &mut reference,
        progress,
    )?;
    let finite = |blocks: &[Vec<_>]| {
        blocks
            .iter()
            .flatten()
            .all(|v: &Complex64| v.re.is_finite() && v.im.is_finite())
    };
    if !(finite(&result.cells)
        && finite(&result.gradient_up)
        && finite(&result.gradient_down)
        && result.ideal_sum.is_finite())
    {
        return Err("result: a cell contribution or gradient is non-finite".into());
    }
    write_new(&output.join("cells.f64"), &complex_bytes(&result.cells))?;
    if parsed.setup.adjoint {
        write_new(&output.join("gradient.f64"), &gradient_bytes(&result))?;
    }
    let document = result_json(
        parsed,
        &result,
        exec.name(),
        started.elapsed().as_secs_f64(),
    );
    write_new(&output.join("result.json"), &json_bytes(&document))?;
    Ok(document)
}

/// Read `request`, refuse or create `output`, run the pass and write
/// `request.json`, `cells.f64`, optional `gradient.f64` and `result.json`.
pub fn run_worker(
    request: &Path,
    output: &Path,
    ptx: Option<&Path>,
    progress: &mut dyn FnMut(&str),
) -> Result<Value, WorkerError> {
    let size = fs::metadata(request)
        .map_err(|e| refuse(format!("cannot read request {}: {e}", request.display())))?
        .len();
    if size > MAX_REQUEST_BYTES {
        return Err(refuse(format!("request exceeds {MAX_REQUEST_BYTES} bytes")));
    }
    let bytes = fs::read(request)
        .map_err(|e| refuse(format!("cannot read request {}: {e}", request.display())))?;
    let base = request.parent().unwrap_or(Path::new("."));
    let parsed = parse(&bytes, base).map_err(refuse)?;
    if output.exists() {
        return Err(refuse(format!(
            "output directory {} already exists",
            output.display()
        )));
    }
    fs::create_dir(output).map_err(|e| {
        refuse(format!(
            "cannot create output directory {}: {e}",
            output.display()
        ))
    })?;
    let fail = |message: String| -> WorkerError {
        let _ = write_new(
            &output.join("error.json"),
            &json_bytes(
                &json!({"schema": "metaclaw.harp-aperture-tiles-error/1", "error": message}),
            ),
        );
        WorkerError {
            exit_code: 1,
            message,
        }
    };
    write_new(&output.join("request.json"), &bytes).map_err(fail)?;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run(&parsed, ptx, output, progress)
    }))
    .unwrap_or_else(|payload| {
        let what = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        Err(format!("internal error: the run panicked: {what}"))
    })
    .map_err(fail)
}
