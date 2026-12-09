//! Standalone Rust native worker. Line protocol keeps one private GPU owner.
use metaclaw_cuda::{artifact::write_json, patch::NativePatch};
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};
fn emit(v: Value) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{v}");
    let _ = out.flush();
}
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 4 {
        return Err(
            "usage: metaclaw-harp-worker PROFILES_DIRECTORY PTX_FILE NEW_SESSION_DIRECTORY".into(),
        );
    }
    let profiles = PathBuf::from(&a[1]).canonicalize()?;
    let kernel_path = PathBuf::from(&a[2]).canonicalize()?;
    let ptx = std::fs::read_to_string(&kernel_path)?;
    let session = PathBuf::from(&a[3]);
    std::fs::create_dir(&session)?;
    let mut models = std::collections::BTreeMap::new();
    for id in ["D0", "C01", "C07", "C03", "C12", "C18"] {
        models.insert(
            id.to_string(),
            serde_json::from_slice::<Value>(&std::fs::read(profiles.join(format!("{id}.json")))?)?,
        );
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let c = cancel.clone();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            if line.len() > 8 * 1024 * 1024 {
                emit(json!({"event":"refused","reason":"request exceeds limit"}));
                continue;
            }
            match serde_json::from_str::<Value>(&line) {
                Ok(v) => {
                    if v["command"] == "cancel" {
                        c.store(true, Ordering::Release);
                        emit(json!({"event":"cancel_requested"}));
                    } else if tx.send(v).is_err() {
                        break;
                    }
                }
                Err(_) => emit(json!({"event":"refused","reason":"invalid JSON"})),
            }
        }
        c.store(true, Ordering::Release);
    });
    let mut active: Option<(String, NativePatch)> = None;
    let mut session_solves = 0u64;
    emit(
        json!({"event":"ready","schema":"metaclaw.rust-harp-worker/1","pid":std::process::id(),"executable":std::env::current_exe()?,"kernel":kernel_path,"profile_directory":profiles,"worker_version":env!("CARGO_PKG_VERSION"),"implementation_revision":"rust-direct-surface-20261012-r4-compact-cpml","profiles":models.keys().collect::<Vec<_>>(),"numerical_runtime":"rust","default_changed":false}),
    );
    for v in rx {
        if v["command"] == "close" {
            if let Some((_, engine)) = active.take() {
                engine.close()?;
            }
            emit(
                json!({"event":"closed","gpu_fence_verified":true,"owned_resources_released":true}),
            );
            return Ok(());
        }
        let started = Instant::now();
        let work = (|| -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
            if v["command"] != "solve" {
                return Err("unknown command".into());
            }
            let id = v["design_id"].as_str().ok_or("design missing")?;
            let model = models.get(id).ok_or("design outside frozen profile")?;
            let run = v["request_id"]
                .as_str()
                .filter(|s| {
                    !s.is_empty()
                        && s.len() <= 96
                        && s.bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                })
                .ok_or("invalid request owner")?;
            if v["model"] != *model {
                return Err("exact absolute physical model required".into());
            }
            let out = session.join(run);
            if out.exists() {
                return Err("request already exists; no replay".into());
            }
            cancel.store(false, Ordering::Release);
            let reused = active.as_ref().is_some_and(|(name, _)| name == id);
            if !reused {
                if let Some((_, engine)) = active.take() {
                    engine.close()?;
                }
                emit(json!({"event":"preparing","request_id":run,"design_id":id}));
                active = Some((id.to_string(), NativePatch::new(model.clone(), &ptx, 0)?));
            }
            let engine = &mut active.as_mut().ok_or("missing engine")?.1;
            let prep = if reused { 0. } else { engine.preparation_s };
            let mut result = engine.evaluate(&out, run, &cancel, |steps| {
                if steps % 2048 == 0 || steps == 23766 {
                    emit(json!({"event":"progress","request_id":run,"completed_steps":steps}));
                }
            })?;
            if result["status"] == "completed" {
                session_solves += 1;
            }
            result["session_solve_counter"] = json!(session_solves);
            result["physical_and_execution_preparation_s"] = json!(prep);
            result["request_to_verified_output_s"] = json!(started.elapsed().as_secs_f64());
            result["reused_preparation"] = json!(reused);
            write_json(&out.join("DELIVERY.json"), &result)?;
            Ok(result)
        })();
        match work {
            Ok(r) => emit(json!({"event":"result","result":r})),
            Err(e) => {
                let cleanup = if let Some((_, engine)) = active.take() {
                    engine.close().is_ok()
                } else {
                    true
                };
                emit(
                    json!({"event":"failed","request_id":v["request_id"],"reason":e.to_string(),"gpu_cleanup_verified":cleanup}),
                );
                if !cleanup {
                    return Err("unknown native completion; worker quarantined".into());
                }
            }
        }
    }
    if let Some((_, engine)) = active.take() {
        engine.close()?;
    }
    Ok(())
}
