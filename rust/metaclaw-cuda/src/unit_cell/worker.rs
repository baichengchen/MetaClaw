//! File-bound unit-cell worker: one or more `(REQUEST.json,
//! NEW_OUTPUT_DIRECTORY)` pairs solved in order by one process, so the CUDA
//! context and the loaded module are created once per job.
use super::{CudaCellExecutor, HostCellExecutor};
use metaclaw_harp::unit_cell::request::{MAX_REQUEST_BYTES, Request, parse};
use metaclaw_harp::unit_cell::run::CellExecutor;
use metaclaw_harp::unit_cell::solve::solve;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

/// File name of the PTX module next to the worker executable.
pub const PTX_FILE: &str = "metaclaw_unit_cell.ptx";
/// Environment variable naming the PTX module.
pub const PTX_ENV: &str = "METACLAW_UNIT_CELL_PTX";
/// Error document schema.
pub const ERROR_SCHEMA: &str = "metaclaw.harp-unit-cell-error/1";

/// Outcome of one state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    /// Refused before any output directory was created (exit code 2).
    Refused,
    /// Failed after the output directory existed (exit code 1).
    Failed,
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

/// Executors of one worker process, created on first use and kept.
pub struct Executors {
    ptx: Option<PathBuf>,
    cuda: Option<CudaCellExecutor>,
    cpu: Option<HostCellExecutor>,
}

impl Executors {
    pub fn new(ptx: Option<&Path>) -> Self {
        Self {
            ptx: ptx.map(Path::to_path_buf),
            cuda: None,
            cpu: None,
        }
    }

    /// The executor for `device` (`cuda:N` or `cpu`).
    pub fn get(&mut self, device: &str) -> Result<&mut dyn CellExecutor, String> {
        if device == "cpu" {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
            return Ok(self
                .cpu
                .get_or_insert_with(|| HostCellExecutor::new(threads)));
        }
        let ordinal: i32 = device
            .strip_prefix("cuda:")
            .and_then(|n| n.parse().ok())
            .ok_or("The device must be \"cuda:N\" or \"cpu\".")?;
        if self.cuda.as_ref().is_some_and(|c| c.device != ordinal) {
            if let Some(old) = self.cuda.take() {
                old.close()?;
            }
        }
        if self.cuda.is_none() {
            let path = ptx_path(self.ptx.as_deref())?;
            let text = fs::read_to_string(&path)
                .map_err(|e| format!("cannot read the PTX module {}: {e}", path.display()))?;
            self.cuda = Some(CudaCellExecutor::new(ordinal, &text)?);
        }
        Ok(self.cuda.as_mut().unwrap())
    }

    /// Fence and release every device context.
    pub fn close(mut self) -> Result<(), String> {
        match self.cuda.take() {
            Some(c) => c.close(),
            None => Ok(()),
        }
    }
}

fn read_request(path: &Path, device: Option<&str>) -> Result<(Vec<u8>, Request), String> {
    let size = fs::metadata(path)
        .map_err(|e| format!("cannot read request {}: {e}", path.display()))?
        .len();
    if size > MAX_REQUEST_BYTES {
        return Err(format!("The request exceeds {MAX_REQUEST_BYTES} bytes."));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("cannot read request {}: {e}", path.display()))?;
    let mut request = parse(&bytes)?;
    if let Some(device) = device {
        request.device = device.to_string();
    }
    Ok((bytes, request))
}

/// Solve one state. `emit` receives JSON-line events.
pub fn run_state(
    executors: &mut Executors,
    state: usize,
    request_path: &Path,
    output: &Path,
    device: Option<&str>,
    emit: &mut dyn FnMut(Value),
) -> Outcome {
    let refused = |emit: &mut dyn FnMut(Value), message: String| {
        emit(json!({"event": "refused", "state": state, "error": message}));
        Outcome::Refused
    };
    let (bytes, request) = match read_request(request_path, device) {
        Ok(v) => v,
        Err(e) => return refused(emit, e),
    };
    if output.exists() {
        return refused(
            emit,
            format!("The output directory {} already exists.", output.display()),
        );
    }
    if let Err(e) = fs::create_dir(output) {
        return refused(
            emit,
            format!("cannot create output directory {}: {e}", output.display()),
        );
    }
    let failed = |emit: &mut dyn FnMut(Value), message: String| {
        let _ = write_new(
            &output.join("error.json"),
            &json_bytes(&json!({"schema": ERROR_SCHEMA, "error": message})),
        );
        emit(json!({"event": "failed", "state": state, "error": message}));
        Outcome::Failed
    };
    if let Err(e) = write_new(&output.join("request.json"), &bytes) {
        return failed(emit, e);
    }
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let exec = executors.get(&request.device)?;
        solve(&request, exec, &mut |fraction, text| {
            emit(json!({
                "event": "progress", "state": state,
                "fraction": (fraction * 1000.0).round() / 1000.0, "text": text,
            }))
        })
    }))
    .unwrap_or_else(|payload| {
        let what = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        Err(format!("internal error: the run panicked: {what}"))
    });
    match outcome {
        Ok(document) => {
            let path = output.join("result.json");
            match write_new(&path, &json_bytes(&document)) {
                Ok(()) => {
                    emit(json!({
                        "event": "completed", "state": state,
                        "result": path.display().to_string(),
                    }));
                    Outcome::Completed
                }
                Err(e) => failed(emit, e),
            }
        }
        Err(e) => failed(emit, e),
    }
}
