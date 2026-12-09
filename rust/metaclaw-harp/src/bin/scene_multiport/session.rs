//! File-backed JSONL requests on one thread-owned CUDA session.
use super::{Arguments, Result, execute, save, scene_cuda::Resident};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    time::Duration,
};

const SCHEMA: &str = "metaclaw.scene-multiport-session/1";
const MAX_FRAME: usize = 64 * 1024;

enum Command {
    Solve {
        request: PathBuf,
        output: PathBuf,
        cancel_file: Option<PathBuf>,
    },
    Close,
}

impl Command {
    fn parse(frame: &[u8]) -> Result<Self> {
        let value: Value = serde_json::from_slice(frame).map_err(|e| e.to_string())?;
        let object = value
            .as_object()
            .ok_or("Session command must be an object")?;
        match object.get("command").and_then(Value::as_str) {
            Some("close") if object.len() == 1 => Ok(Self::Close),
            Some("solve")
                if object.keys().all(|k| {
                    matches!(k.as_str(), "command" | "request" | "output" | "cancel_file")
                }) =>
            {
                let path = |name: &str| {
                    object
                        .get(name)
                        .and_then(Value::as_str)
                        .filter(|p| !p.is_empty())
                        .map(PathBuf::from)
                        .ok_or_else(|| format!("Session solve requires a nonempty {name} path"))
                };
                Ok(Self::Solve {
                    request: path("request")?,
                    output: path("output")?,
                    cancel_file: object
                        .get("cancel_file")
                        .filter(|v| !v.is_null())
                        .map(|_| path("cancel_file"))
                        .transpose()?,
                })
            }
            _ => Err("Invalid multiport session command".into()),
        }
    }
}

// Selection changes collection and source activation only. The serialized
// key preserves the input floats (including a signed zero) and omits no other
// settings that might affect the static device binding.
pub(super) fn static_binding(request: &Value) -> Result<Vec<u8>> {
    let mut key = request.clone();
    key["settings"]
        .as_object_mut()
        .ok_or("Missing settings object")?
        .remove("excitation_port_ids");
    serde_json::to_vec(&key).map_err(|e| e.to_string())
}

fn read_commands() -> Result<Receiver<Result<Vec<u8>>>> {
    let (send, receive) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("multiport-session-input".into())
        .spawn(move || {
            let mut input = io::stdin().lock();
            loop {
                let mut frame = Vec::new();
                match (&mut input)
                    .take((MAX_FRAME + 1) as u64)
                    .read_until(b'\n', &mut frame)
                {
                    Ok(0) => break,
                    Ok(n) if n <= MAX_FRAME => {
                        if send.send(Ok(frame)).is_err() {
                            break;
                        }
                    }
                    Ok(_) => {
                        let _ = send.send(Err("Session input frame exceeds 64 KiB".into()));
                        break;
                    }
                    Err(error) => {
                        let _ = send.send(Err(error.to_string()));
                        break;
                    }
                }
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(receive)
}

fn emit(value: &Value) -> Result<()> {
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "{value}")
        .and_then(|()| stdout.flush())
        .map_err(|e| e.to_string())
}

fn failure(message: &str) -> Value {
    json!({"schema":SCHEMA,"event":"failed","status":"failed","message":message})
}

fn run_requests(
    args: &Arguments,
    resident: &mut Resident,
    commands: Receiver<Result<Vec<u8>>>,
) -> Result<&'static str> {
    let idle = Duration::from_secs(args.idle_seconds.unwrap_or(300));
    emit(
        &json!({"schema":SCHEMA,"event":"ready","device_ordinal":args.device,
        "idle_seconds":idle.as_secs()}),
    )?;
    loop {
        let frame = match commands.recv_timeout(idle) {
            Ok(frame) => frame?,
            Err(RecvTimeoutError::Timeout) => return Ok("idle_timeout"),
            Err(RecvTimeoutError::Disconnected) => return Ok("eof"),
        };
        let command = match Command::parse(&frame) {
            Ok(command) => command,
            Err(error) => {
                emit(&failure(&error.to_string()))?;
                continue;
            }
        };
        match command {
            Command::Close => return Ok("close"),
            Command::Solve {
                request,
                output,
                cancel_file,
            } => {
                let request = Arguments {
                    request: Some(request),
                    output: Some(output),
                    cancel: cancel_file,
                    device: args.device,
                    ..Arguments::default()
                };
                match execute(&request, Some(resident)) {
                    Ok(mut result) => {
                        result["event"] = json!("result");
                        emit(&result)?;
                    }
                    Err(error) => emit(&failure(&error))?,
                }
                if resident.fatal() {
                    return Ok("cuda_failure");
                }
            }
        }
    }
}

pub(super) fn run(args: &Arguments) -> Result<Value> {
    let path = args.session_receipt.as_ref().expect("session argument");
    if path.exists() || path.with_extension("json.partial").exists() {
        return Err(format!(
            "Session close output already exists: {}",
            path.display()
        ));
    }
    let mut resident = Resident::default();
    let commands = read_commands()?;
    let stop = run_requests(args, &mut resident, commands);
    let mut receipt = resident.close(stop.as_ref().copied().unwrap_or("protocol_failure"));
    if let Err(error) = stop {
        receipt["protocol_error"] = json!(error);
        receipt["status"] = json!("failed");
    }
    receipt["event"] = json!("closed");
    save(path, &receipt)?;
    if receipt["status"] != "closed" {
        emit(&receipt)?;
        return Err("Multiport session failed; see its close receipt".into());
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_changes_with_inputs_except_column_selection() {
        let full = json!({"scene":{},"settings":{"source":0.0}});
        let selected = json!({"scene":{},"settings":{"source":0.0,"excitation_port_ids":["P2"]}});
        let edit = json!({"scene":{},"settings":{"source":-0.0}});
        assert_eq!(
            static_binding(&full).unwrap(),
            static_binding(&selected).unwrap()
        );
        assert_ne!(
            static_binding(&full).unwrap(),
            static_binding(&edit).unwrap()
        );
        assert!(Command::parse(br#"{"command":"close","output":"new"}"#).is_err());
    }
}
