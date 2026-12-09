//! Dedicated inert-native test harness. Only accepts the named test executable.
use metaclaw_amplifier::t1::{campaign, search};
use metaclaw_runtime::t1_service::{
    Result,
    journal::Journal,
    ledger,
    native::{self, Config},
    store::Store,
};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
fn main() -> Result<()> {
    let mut bytes = vec![];
    std::io::stdin()
        .take(1 << 20)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let root = Path::new(v["root"].as_str().ok_or("Root required")?);
    let config: Config = serde_json::from_value(v["config"].clone()).map_err(|e| e.to_string())?;
    if config
        .ngspice_executable
        .file_name()
        .and_then(|s| s.to_str())
        != Some("t1_ngspice_fixture.exe")
    {
        return Err("This harness admits only the inert T1 test executable".into());
    }
    let c = &v["campaign"];
    campaign::validate(c)?;
    let mut store = Store::open(root, true, false)?;
    ledger::initialize(&mut store, &c["allocation"])?;
    let candidate = search::fixed("control", "baseline")?;
    let raw = search::reserve(
        c,
        &candidate,
        &candidate["parameters"]["indices"],
        1,
        1,
        None,
        c["created_at"].as_str().unwrap(),
    )?;
    let trial = Journal::new(&mut store, c["id"].as_str().unwrap(), "control")?
        .reserve(&raw, c["created_at"].as_str().unwrap())?;
    let cancel = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let thread = if v["cancel"] == true {
        let dir = root.join(trial["run_directory"].as_str().unwrap());
        let cancel = cancel.clone();
        let done = done.clone();
        Some(std::thread::spawn(move || {
            let start = Instant::now();
            while !done.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(10) {
                if dir.join("fixture-started.txt").exists() {
                    cancel.store(true, Ordering::SeqCst);
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }))
    } else {
        None
    };
    let result = native::execute(&mut store, root, c, &trial, &config, &cancel);
    done.store(true, Ordering::SeqCst);
    if let Some(t) = thread {
        t.join().map_err(|_| "Cancellation helper panicked")?;
    }
    let output = match result {
        Ok(e) => {
            json!({"receipt":e.receipt,"outcome":e.outcome,"error":e.error,"cancelled":e.cancelled,"cleanup_verified":e.cleanup_verified})
        }
        Err(e) => json!({"error":e}),
    };
    let usage = ledger::snapshot(&store)?;
    store.close()?;
    std::io::stdout()
        .write_all(
            &serde_json::to_vec(&json!({"execution":output,"usage":usage,"closed":true}))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
}
