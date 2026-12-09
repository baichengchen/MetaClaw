//! Shared bounded JSONL ownership for resident CPU reduced solvers.
//! Numerical sessions own their independent model and output contracts.
use super::worker;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
pub type Output = Arc<Mutex<io::Stdout>>;
pub trait Session {
    fn deadline_reached(&self) -> bool;
    fn fresh_solve_count(&self) -> u64;
    fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        cancel: impl FnMut() -> bool,
    ) -> Result<Value, String>;
    fn close(&mut self, reason: &str) -> Result<Value, String>;
}
pub fn emit(out: &Output, v: &Value) -> Result<(), String> {
    let mut out = out.lock().map_err(|_| "output lock")?;
    serde_json::to_writer(&mut *out, v).map_err(|e| e.to_string())?;
    out.write_all(b"\n")
        .and_then(|()| out.flush())
        .map_err(|e| e.to_string())
}
pub fn object(v: &Value, keys: &[&str]) -> Result<(), String> {
    let o = v.as_object().ok_or("object required")?;
    if o.len() != keys.len() || keys.iter().any(|k| !o.contains_key(*k)) {
        Err("unknown or missing configuration/message field".into())
    } else {
        Ok(())
    }
}
pub fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v[key].as_str().ok_or(format!("string {key} required"))
}
pub fn size(v: &Value, key: &str, lo: usize, hi: usize) -> Result<usize, String> {
    let n = v[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(format!("integer {key} required"))?;
    if n < lo || n > hi {
        Err(format!("{key} outside explicit bounds"))
    } else {
        Ok(n)
    }
}
pub fn pair(v: &Value) -> Result<[f64; 2], String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("two-number array")?;
    Ok([
        a[0].as_f64().ok_or("finite number")?,
        a[1].as_f64().ok_or("finite number")?,
    ])
}
pub fn seconds(v: &Value, key: &str) -> Result<f64, String> {
    v[key]
        .as_f64()
        .filter(|n| n.is_finite() && *n > 0. && *n <= 86400.)
        .ok_or(format!("positive bounded {key}"))
}
pub fn line(reader: &mut impl BufRead) -> Result<Option<Vec<u8>>, String> {
    let mut result = Vec::new();
    loop {
        let block = reader.fill_buf().map_err(|e| e.to_string())?;
        if block.is_empty() {
            return if result.is_empty() {
                Ok(None)
            } else {
                Err("unterminated command at EOF".into())
            };
        }
        let n = block
            .iter()
            .position(|b| *b == b'\n')
            .map_or(block.len(), |i| i + 1);
        if result.len() + n > 256 << 10 {
            return Err("command exceeds 256KiB".into());
        }
        let end = block[n - 1] == b'\n';
        result.extend_from_slice(&block[..n]);
        reader.consume(n);
        if end {
            return Ok(Some(result));
        }
    }
}
struct Solve {
    id: String,
    query: Value,
}
pub fn serve(session: &mut impl Session, out: Output) -> Result<(), String> {
    let (sender, receiver) = mpsc::sync_channel::<Solve>(1);
    let cancel = Arc::new(AtomicBool::new(false));
    let closing = Arc::new(AtomicBool::new(false));
    let explicit = Arc::new(AtomicBool::new(false));
    let active = Arc::new(Mutex::new(None::<String>));
    let input_thread = {
        let (cancel, closing, explicit, active, out) = (
            cancel.clone(),
            closing.clone(),
            explicit.clone(),
            active.clone(),
            out.clone(),
        );
        std::thread::spawn(move || {
            let mut reader = io::stdin().lock();
            let mut read = || -> Result<(), String> {
                loop {
                    let Some(raw) = line(&mut reader)? else {
                        return Ok(());
                    };
                    let v: Value =
                        serde_json::from_slice(&raw).map_err(|e| format!("invalid JSON: {e}"))?;
                    match v["command"].as_str() {
                        Some("close") => {
                            object(&v, &["command"])?;
                            explicit.store(true, Ordering::SeqCst);
                            return Ok(());
                        }
                        Some("cancel") => {
                            object(&v, &["command", "request_id"])?;
                            let id = text(&v, "request_id")?;
                            let a = active.lock().map_err(|_| "active owner lock")?;
                            if a.as_deref() == Some(id) {
                                cancel.store(true, Ordering::SeqCst);
                                emit(&out, &json!({"event":"cancel_requested","request_id":id}))?;
                            } else {
                                emit(
                                    &out,
                                    &json!({"event":"refused","error":"cancel identity does not own an active request"}),
                                )?;
                            }
                        }
                        Some("solve") => {
                            object(&v, &["command", "request_id", "query"])?;
                            let id = text(&v, "request_id")?;
                            if !worker::safe_id(id) {
                                return Err("unsafe request identity".into());
                            }
                            let mut a = active.lock().map_err(|_| "active owner lock")?;
                            if a.is_some() {
                                emit(
                                    &out,
                                    &json!({"event":"refused","request_id":id,"error":"one active request only"}),
                                )?;
                                continue;
                            }
                            cancel.store(false, Ordering::SeqCst);
                            *a = Some(id.into());
                            sender
                                .try_send(Solve {
                                    id: id.into(),
                                    query: v["query"].clone(),
                                })
                                .map_err(|_| "worker channel unavailable")?;
                        }
                        _ => return Err("unknown command".into()),
                    }
                }
            };
            if let Err(e) = read() {
                let _ = emit(&out, &json!({"event":"protocol_error","error":e}));
            }
            cancel.store(true, Ordering::SeqCst);
            closing.store(true, Ordering::SeqCst);
        })
    };
    loop {
        if closing.load(Ordering::SeqCst) || session.deadline_reached() {
            break;
        }
        match receiver.recv_timeout(Duration::from_millis(50)) {
            Ok(job) => {
                let event = match session.evaluate(&job.id, &job.query, || {
                    cancel.load(Ordering::SeqCst) || closing.load(Ordering::SeqCst)
                }) {
                    Ok(v) => v,
                    Err(e) => {
                        json!({"event":"refused","request_id":job.id,"error":e,"fresh_solve_count":session.fresh_solve_count()})
                    }
                };
                // Release the command owner before writing its terminal event,
                // so a coordinator that sees completion may submit the next job.
                *active.lock().map_err(|_| "active owner lock")? = None;
                emit(&out, &event)?;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let reason = if explicit.load(Ordering::SeqCst) {
        "explicit"
    } else if session.deadline_reached() {
        "deadline"
    } else {
        "stdin_eof_or_protocol_failure"
    };
    let closed = session.close(reason)?;
    emit(&out, &closed)?;
    // Explicit close/EOF has already ended the reader. On an idle deadline the
    // blocked stdin thread is process-owned and exits with this process; it is
    // never represented as an externally detached worker.
    if input_thread.is_finished() {
        input_thread.join().map_err(|_| "input thread panic")?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_protocol_reader() {
        assert_eq!(line(&mut &b"{}\n"[..]).unwrap(), Some(b"{}\n".to_vec()));
        assert!(line(&mut &b"{}"[..]).is_err());
        assert!(line(&mut &vec![b'x'; (256 << 10) + 1][..]).is_err());
        assert!(line(&mut &b""[..]).unwrap().is_none());
    }
    #[test]
    fn strict_owner_config() {
        assert!(worker::safe_id("fresh-01"));
        assert!(!worker::safe_id("../foreign"));
        assert!(object(&json!({"command":"close","extra":true}), &["command"]).is_err());
        assert!(size(&json!({"n":u64::MAX}), "n", 1, 256).is_err());
    }
}
