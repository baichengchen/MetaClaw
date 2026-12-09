//! Case clock/grid compiler worker for external-comparator requests (WiTwin, PNGF).
//!
//! Usage: `harp_case_compile REQUEST_JSON NEW_RESULT_JSON`. Prints `{"ok": true}`
//! or `{"refused": {"type", "code", "message"}}` (exit status 2) on stdout.
use metaclaw_harp::case_compile::{CaseError, compile_request};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::Path,
};

const REQUEST_LIMIT: u64 = 64 * 1024 * 1024;

fn run(request: &Path, output: &Path) -> Result<(), CaseError> {
    let io = |error: std::io::Error| CaseError::Value(format!("I/O: {error}"));
    let mut bytes = Vec::new();
    File::open(request)
        .map_err(io)?
        .take(REQUEST_LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() as u64 > REQUEST_LIMIT {
        return Err(CaseError::Value("Request exceeds 64 MiB".into()));
    }
    let request: Value =
        serde_json::from_slice(&bytes).map_err(|error| CaseError::Value(error.to_string()))?;
    let case = compile_request(&request)?;
    let mut file = BufWriter::new(File::create_new(output).map_err(io)?);
    serde_json::to_writer(&mut file, &case).map_err(|error| CaseError::Value(error.to_string()))?;
    file.flush().map_err(io)
}

fn main() {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let result = match args.as_slice() {
        [request, output] => run(Path::new(request), Path::new(output)),
        _ => Err(CaseError::Value(
            "Usage: harp_case_compile REQUEST_JSON NEW_RESULT_JSON".into(),
        )),
    };
    match result {
        Ok(()) => println!("{}", json!({"ok": true})),
        Err(error) => {
            println!("{}", json!({"refused": error.to_json()}));
            std::process::exit(2);
        }
    }
}
