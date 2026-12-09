//! Generic closed-box/periodic HARP worker (legacy route L): the Rust
//! replacement for `python -m metaclaw_solvers.harp.worker`, driving
//! [`metaclaw_harp::generic::worker`].
//!
//! ```text
//! metaclaw-harp-generic-worker describe
//! metaclaw-harp-generic-worker plan   --project CASE.json --out DIR [--mode MODE]
//! metaclaw-harp-generic-worker run    --project CASE.json --out DIR [--mode MODE]
//! metaclaw-harp-generic-worker resume --job DIR|CHECKPOINT.json --out DIR
//! metaclaw-harp-generic-worker cancel --job DIR
//! ```
//!
//! The verbs and flags are those of the Python CLI; `--mode` is one of
//! `direct` (default), `hybrid`, `hybrid_response` or `adaptive`. Differences
//! from the Python CLI: the project file is JSON (YAML is not parsed; a JSON
//! document is also valid YAML), the manifests are `plan.json`, `job.json`
//! and `result.json` with the Python keys, and `describe` prints JSON. The
//! Python-only `qualify`, `benchmark` and `report` drivers are refused.
//!
//! Exit status follows the Python CLI: 0 for a completed run or a successful
//! command, 2 for a run that ended cancelled or a usage error, 1 for a
//! refusal or failure (its `ValueError:`/`MemoryError:`/... line on stderr).
use metaclaw_harp::generic::contract::MODES;
use metaclaw_harp::generic::worker;
use serde_json::Value;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: metaclaw-harp-generic-worker describe | \
    {run,plan} --project CASE.json --out DIR [--mode {direct,hybrid,hybrid_response,adaptive}] | \
    resume --job JOB --out DIR | cancel --job JOB";
/// Bound on the JSON project document read into memory.
const MAX_PROJECT_BYTES: u64 = 64 * 1024 * 1024;

enum Outcome {
    Usage(String),
    Failed(String),
    Exit(i32),
}

struct Flags {
    project: Option<PathBuf>,
    out: Option<PathBuf>,
    job: Option<PathBuf>,
    mode: String,
}

fn parse(command: &str, rest: &[String]) -> Result<Flags, Outcome> {
    let allowed: &[&str] = match command {
        "run" | "plan" => &["--project", "--out", "--mode"],
        "resume" => &["--job", "--out"],
        "cancel" => &["--job"],
        _ => &[],
    };
    let mut flags = Flags {
        project: None,
        out: None,
        job: None,
        mode: "direct".into(),
    };
    let mut seen = Vec::new();
    let mut index = 0;
    while index < rest.len() {
        let (name, inline) = match rest[index].split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
            _ => (rest[index].as_str(), None),
        };
        if !allowed.contains(&name) {
            return Err(Outcome::Usage(format!("unrecognized argument {name}")));
        }
        if seen.contains(&name) {
            return Err(Outcome::Usage(format!("{name} given more than once")));
        }
        seen.push(name);
        let value = match inline {
            Some(value) => value,
            None => {
                index += 1;
                rest.get(index)
                    .cloned()
                    .ok_or_else(|| Outcome::Usage(format!("{name} requires a value")))?
            }
        };
        match name {
            "--project" => flags.project = Some(PathBuf::from(value)),
            "--out" => flags.out = Some(PathBuf::from(value)),
            "--job" => flags.job = Some(PathBuf::from(value)),
            _ => {
                if !MODES.contains(&value.as_str()) {
                    return Err(Outcome::Usage(format!("invalid --mode {value:?}")));
                }
                flags.mode = value;
            }
        }
        index += 1;
    }
    for required in allowed.iter().filter(|name| **name != "--mode") {
        if !seen.contains(required) {
            return Err(Outcome::Usage(format!("{required} is required")));
        }
    }
    Ok(flags)
}

fn required(value: &Option<PathBuf>) -> &Path {
    value.as_deref().unwrap_or_else(|| Path::new(""))
}

fn read_project(path: &Path) -> Result<Value, Outcome> {
    let failed = |message: String| Outcome::Failed(format!("OSError: {}: {message}", path.display()));
    let size = std::fs::metadata(path)
        .map_err(|e| failed(e.to_string()))?
        .len();
    if size > MAX_PROJECT_BYTES {
        return Err(failed(format!(
            "project exceeds {MAX_PROJECT_BYTES} bytes"
        )));
    }
    let text = std::fs::read_to_string(path).map_err(|e| failed(e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| {
        Outcome::Failed(format!(
            "ValueError: {} is not a JSON HARP case ({e}); the Rust worker reads JSON projects only",
            path.display()
        ))
    })
}

fn execute(arguments: &[String]) -> Outcome {
    let Some(command) = arguments.first().map(String::as_str) else {
        return Outcome::Usage("a command is required".into());
    };
    let rest = &arguments[1..];
    match command {
        "describe" => {
            if !rest.is_empty() {
                return Outcome::Usage("describe takes no arguments".into());
            }
            match serde_json::to_string_pretty(&worker::describe()) {
                Ok(text) => {
                    println!("{text}");
                    Outcome::Exit(0)
                }
                Err(e) => Outcome::Failed(format!("OSError: {e}")),
            }
        }
        "qualify" | "benchmark" | "report" => Outcome::Usage(format!(
            "{command} drives the Python benchmark suites and is not part of the Rust generic worker"
        )),
        "run" | "plan" | "resume" | "cancel" => {
            let flags = match parse(command, rest) {
                Ok(flags) => flags,
                Err(outcome) => return outcome,
            };
            let out = required(&flags.out);
            let job = required(&flags.job);
            let result = match command {
                "cancel" => worker::cancel(job).map(|()| {
                    println!("Cancellation requested");
                    0
                }),
                "resume" => worker::resume(job, out).map(|record| finished(&record, out)),
                _ => {
                    let project = match read_project(required(&flags.project)) {
                        Ok(project) => project,
                        Err(outcome) => return outcome,
                    };
                    if command == "plan" {
                        worker::plan(&project, out, &flags.mode).map(|_| {
                            println!("Plan prepared: {}", out.join("plan.json").display());
                            0
                        })
                    } else {
                        worker::run(&project, out, &flags.mode)
                            .map(|record| finished(&record, out))
                    }
                }
            };
            match result {
                Ok(code) => Outcome::Exit(code),
                Err(error) => Outcome::Failed(error.to_string()),
            }
        }
        "-h" | "--help" => {
            println!("{USAGE}");
            Outcome::Exit(0)
        }
        other => Outcome::Usage(format!("invalid command {other:?}")),
    }
}

/// Python parity: exit 0 only for a completed run, 2 otherwise (cancelled).
fn finished(record: &Value, out: &Path) -> i32 {
    let status = record["status"].as_str().unwrap_or("unknown");
    println!("HARP {status}: {}", out.join("result.json").display());
    if status == "completed" { 0 } else { 2 }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let outcome = catch_unwind(AssertUnwindSafe(|| execute(&arguments)))
        .unwrap_or_else(|_| Outcome::Failed("internal error: worker panicked".into()));
    let code = match outcome {
        Outcome::Exit(code) => code,
        Outcome::Usage(message) => {
            eprintln!("{USAGE}\nerror: {message}");
            2
        }
        Outcome::Failed(message) => {
            eprintln!("{message}");
            1
        }
    };
    std::process::exit(code);
}
