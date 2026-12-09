//! Planar two-port worker: one Filter Designer compiled request in, one JSON
//! line out. Executes `two_port::run_in_directory` (the Rust CPU Direct port
//! of `planar_two_port.py`) into a create-new run directory.
//!
//! ```text
//! metaclaw-two-port-worker [COMPILED.json|-] [--output-dir DIR] [--root DIR]
//!                          [--cancel-file PATH] [--cancel-on-stdin-eof]
//! metaclaw-two-port-worker --describe
//! ```
//!
//! The request is the mapping `planar_two_port.run` receives, from the file
//! argument or stdin (`-` or no argument). `--output-dir` replaces
//! `settings.output_dir`; the run directory must be a new child below
//! `--root` (default: the run directory's parent).
//!
//! stdout carries exactly one JSON line: `{"schema", "ok": true, "record"}`
//! with the `planar_two_port.run` record (complex values as `[re, im]`), or
//! `{"schema", "ok": false, "kind", "message"}` where `kind` is
//! `TwoPortError::kind()` or `usage`/`input`/`internal`. stderr carries
//! `{"event": "progress", "phase", "fraction"}` lines and free-form text.
//! Exit status: 0 completed, 1 evaluation failure (including `cancelled`),
//! 2 usage error or unreadable request.
//!
//! Cancellation is polled before preparation and between bounded native
//! chunks: the cancel file appearing, or, with `--cancel-on-stdin-eof`, stdin
//! reaching end of file (the parent closed it or exited). With that flag and
//! stdin input, the request is the first JSON value on stdin and the stream
//! then stays open as the cancellation channel.
use metaclaw_harp::two_port::{self, Control, TwoPortError};
use serde_json::{Value, json};
use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const SCHEMA: &str = "metaclaw.two-port-worker/1";
const USAGE: &str = "usage: metaclaw-two-port-worker [COMPILED.json|-] [--output-dir DIR] \
                     [--root DIR] [--cancel-file PATH] [--cancel-on-stdin-eof] | --describe";

struct Failure {
    kind: &'static str,
    message: String,
    code: i32,
}

impl From<TwoPortError> for Failure {
    fn from(error: TwoPortError) -> Self {
        Self {
            kind: error.kind(),
            message: error.message().to_string(),
            code: 1,
        }
    }
}

fn usage(message: impl Into<String>) -> Failure {
    Failure {
        kind: "usage",
        message: format!("{}; {USAGE}", message.into()),
        code: 2,
    }
}

fn input(message: impl Into<String>) -> Failure {
    Failure {
        kind: "input",
        message: message.into(),
        code: 2,
    }
}

#[derive(Default)]
struct Arguments {
    /// `None` reads the request from stdin.
    input: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    root: Option<PathBuf>,
    cancel_file: Option<PathBuf>,
    stdin_eof: bool,
    describe: bool,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Arguments, Failure> {
    let mut parsed = Arguments::default();
    let mut positional = Vec::new();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--describe") => parsed.describe = true,
            Some("--cancel-on-stdin-eof") => parsed.stdin_eof = true,
            Some(flag @ ("--output-dir" | "--root" | "--cancel-file")) => {
                let value = args
                    .next()
                    .map(PathBuf::from)
                    .ok_or_else(|| usage(format!("{flag} requires a value")))?;
                let slot = match flag {
                    "--output-dir" => &mut parsed.output_dir,
                    "--root" => &mut parsed.root,
                    _ => &mut parsed.cancel_file,
                };
                if slot.replace(value).is_some() {
                    return Err(usage(format!("{flag} given twice")));
                }
            }
            Some(other) if other.starts_with("--") => {
                return Err(usage(format!("unknown option {other}")));
            }
            _ => positional.push(arg),
        }
    }
    if positional.len() > 1 {
        return Err(usage("at most one compiled request argument"));
    }
    parsed.input = positional
        .pop()
        .filter(|p| p.as_os_str() != "-")
        .map(PathBuf::from);
    Ok(parsed)
}

fn describe() -> Value {
    json!({
        "backend_id": "harp_v1",
        "implementation_revision": two_port::IMPLEMENTATION,
        "executor": two_port::EXECUTOR,
        "worker_schema": SCHEMA,
        "worker_version": env!("CARGO_PKG_VERSION"),
        "available": true,
        "native_available": true,
        "two_port_cpu": true,
        "two_port_cuda": false,
        "devices": ["cpu"],
        "modes": ["direct"],
        "precisions": ["float32", "float64"],
        "executions": ["batched_native", "scalar_reference"],
        "port_representation": two_port::LEGACY,
        "physical_qualification": false,
        "deembedding": false,
        "surface_flux_diagnostic": "not ported (CUDA-only in the Python solver)",
        "cpu_threads": "explicit executor threads, 1..56",
        "cancellation": "between bounded native chunks, 1..256 steps: cancel file or stdin end of file",
        "reasons": [],
    })
}

fn read_request(arguments: &Arguments) -> Result<Value, Failure> {
    let parsed = match &arguments.input {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| input(format!("{}: {e}", path.display())))?;
            serde_json::from_str(text.trim_start_matches('\u{feff}'))
        }
        // Parse only the first value: the open stream is the cancel channel.
        None if arguments.stdin_eof => {
            let mut stdin = io::stdin().lock();
            serde_json::Deserializer::from_reader(&mut stdin)
                .into_iter::<Value>()
                .next()
                .ok_or_else(|| input("stdin closed before a compiled request"))?
        }
        None => {
            let mut text = String::new();
            io::stdin()
                .read_to_string(&mut text)
                .map_err(|e| input(format!("stdin: {e}")))?;
            serde_json::from_str(text.trim_start_matches('\u{feff}'))
        }
    };
    parsed.map_err(|e| input(format!("compiled request is not valid JSON: {e}")))
}

/// Set `flag` once stdin reaches end of file or fails.
fn watch_stdin(flag: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let mut buffer = [0u8; 4096];
        loop {
            match io::stdin().lock().read(&mut buffer) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        flag.store(true, Ordering::SeqCst);
    });
}

fn emit(value: &Value) -> bool {
    let mut out = io::stdout().lock();
    writeln!(out, "{value}").and_then(|()| out.flush()).is_ok()
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "worker panicked".into())
}

fn run() -> Result<(), Failure> {
    let arguments = parse(std::env::args_os().skip(1))?;
    if arguments.describe {
        let reply = json!({"schema": SCHEMA, "ok": true, "describe": describe()});
        return if emit(&reply) {
            Ok(())
        } else {
            Err(input("stdout closed"))
        };
    }
    let mut compiled = read_request(&arguments)?;
    if let Some(output) = &arguments.output_dir {
        let Some(object) = compiled.as_object_mut() else {
            return Err(
                TwoPortError::Rejected("A compiled two-port mapping is required".into()).into(),
            );
        };
        let settings = object
            .entry("settings")
            .or_insert_with(|| Value::Object(Default::default()));
        let Some(settings) = settings.as_object_mut() else {
            return Err(TwoPortError::Rejected("settings must be a mapping".into()).into());
        };
        settings.insert("output_dir".into(), json!(output.to_string_lossy()));
    }
    // Admission rejects a missing output_dir before the root is consulted.
    let root = arguments.root.clone().unwrap_or_else(|| {
        compiled
            .pointer("/settings/output_dir")
            .and_then(Value::as_str)
            .and_then(|out| Path::new(out).parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from("."))
    });
    let stdin_closed = Arc::new(AtomicBool::new(false));
    if arguments.stdin_eof {
        watch_stdin(Arc::clone(&stdin_closed));
    }
    let cancel_file = arguments.cancel_file.clone();
    let cancel = move || {
        stdin_closed.load(Ordering::SeqCst) || cancel_file.as_deref().is_some_and(Path::exists)
    };
    let mut progress = |phase: &str, fraction: f64| {
        let line = json!({"event": "progress", "phase": phase, "fraction": fraction});
        let _ = writeln!(io::stderr().lock(), "{line}");
    };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let control = Control {
            progress: Some(&mut progress),
            cancel: Some(&cancel),
        };
        two_port::run_in_directory(&compiled, &root, control)
    }));
    let record = match outcome {
        Ok(result) => result?,
        Err(payload) => {
            return Err(Failure {
                kind: "internal",
                message: panic_text(payload.as_ref()),
                code: 1,
            });
        }
    };
    if emit(&json!({"schema": SCHEMA, "ok": true, "record": record})) {
        Ok(())
    } else {
        Err(Failure {
            kind: "io",
            message: "stdout closed before the result was written".into(),
            code: 1,
        })
    }
}

fn main() {
    let code = match run() {
        Ok(()) => 0,
        Err(failure) => {
            emit(&json!({"schema": SCHEMA, "ok": false, "kind": failure.kind,
                          "message": failure.message}));
            failure.code
        }
    };
    std::process::exit(code);
}
