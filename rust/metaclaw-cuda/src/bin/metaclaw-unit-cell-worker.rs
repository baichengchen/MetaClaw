//! HARP unit-cell worker:
//! `metaclaw-unit-cell-worker [--ptx FILE] [--device cuda:N|cpu] REQUEST.json NEW_OUTPUT_DIRECTORY [REQUEST.json NEW_OUTPUT_DIRECTORY ...]`.
//!
//! JSON lines on stdout (`progress`, `completed`, `refused`, `failed`); each
//! state writes `request.json` and `result.json` (or `error.json`) in its new
//! output directory. Several pairs share one CUDA context. Exit code 0 only
//! when every state wrote its `result.json`; 2 when a state was refused and
//! none failed; 1 when a state failed.
use metaclaw_cuda::unit_cell::worker::{Executors, Outcome, run_state};
use std::io::Write;
use std::path::PathBuf;

fn usage() -> ! {
    eprintln!(
        "usage: metaclaw-unit-cell-worker [--ptx FILE] [--device cuda:N|cpu] REQUEST.json NEW_OUTPUT_DIRECTORY [REQUEST.json NEW_OUTPUT_DIRECTORY ...]"
    );
    std::process::exit(2);
}

fn main() {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let mut take = |flag: &str| -> Option<std::ffi::OsString> {
        let at = args.iter().position(|a| a == flag)?;
        if at + 1 >= args.len() {
            usage();
        }
        let value = args.remove(at + 1);
        args.remove(at);
        Some(value)
    };
    let ptx = take("--ptx").map(PathBuf::from);
    let device = take("--device").map(|d| d.to_string_lossy().into_owned());
    if args.is_empty() || !args.len().is_multiple_of(2) {
        usage();
    }
    let mut executors = Executors::new(ptx.as_deref());
    let stdout = std::io::stdout();
    let mut emit = |v: serde_json::Value| {
        let mut out = stdout.lock();
        let _ = writeln!(out, "{v}");
        let _ = out.flush();
    };
    let mut refused = false;
    let mut failed = false;
    for (state, pair) in args.chunks(2).enumerate() {
        let request = PathBuf::from(&pair[0]);
        let output = PathBuf::from(&pair[1]);
        match run_state(
            &mut executors,
            state,
            &request,
            &output,
            device.as_deref(),
            &mut emit,
        ) {
            Outcome::Completed => {}
            Outcome::Refused => refused = true,
            Outcome::Failed => failed = true,
        }
    }
    if let Err(e) = executors.close() {
        emit(serde_json::json!({"event": "failed", "error": format!("device release: {e}")}));
        failed = true;
    }
    std::process::exit(if failed {
        1
    } else if refused {
        2
    } else {
        0
    });
}
