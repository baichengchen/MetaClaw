//! Explicit inert-native whole-controller boundary fixture, never real ngspice.
use metaclaw_runtime::t1_service::{
    Result, domain, guard::Guard, ledger, native::Config, runtime_boundary::RuntimeBoundary,
    store::Store,
};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::PathBuf,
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
    let root = PathBuf::from(v["root"].as_str().ok_or("Root required")?);
    let config: Config = serde_json::from_value(v["config"].clone()).map_err(|e| e.to_string())?;
    if config
        .ngspice_executable
        .file_name()
        .and_then(|s| s.to_str())
        != Some("t1_ngspice_fixture.exe")
        || v["campaign"]["arm"] != "control"
    {
        return Err("Harness admits only inert control-arm fixture".into());
    }
    let campaign = v["campaign"].clone();
    let mut store = Store::open(&root, true, false)?;
    ledger::initialize(&mut store, &campaign["allocation"])?;
    let cancel = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let guard = Guard::open(
        root.clone(),
        campaign.clone(),
        root.join("snapshot/source"),
        root.join("snapshot/models"),
        cancel.clone(),
    )?;
    let boundary = RuntimeBoundary::new(guard, config)?;
    let watched = root.join("trials/t1ctl_r01_t01_a1/fixture-started.txt");
    let cancellation = cancel.clone();
    let finished = done.clone();
    let helper = std::thread::spawn(move || {
        let t = Instant::now();
        while !finished.load(Ordering::SeqCst) && t.elapsed() < Duration::from_secs(40) {
            if watched.is_file() {
                cancellation.store(true, Ordering::SeqCst);
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let result = domain::run(store, &campaign, boundary);
    done.store(true, Ordering::SeqCst);
    helper.join().map_err(|_| "Cancel observer failed")?;
    let (store, boundary, result) = result?;
    let state = store.get(campaign["id"].as_str().unwrap(), None)?;
    let first = ledger::snapshot(&store)?;
    let close = boundary.close_receipt(&store)?;
    let (mut store, boundary, reopen) = domain::run(store, &campaign, boundary)?;
    let usage = ledger::snapshot(&store)?;
    if first != usage {
        return Err("Reopen changed execution ledger".into());
    }
    let close2 = boundary.close_receipt(&store)?;
    store.close()?;
    std::io::stdout().write_all(&serde_json::to_vec(&json!({"result":result,"state":state,"reopen":reopen,"usage":usage,"close":close,"reopen_close":close2,"closed":true,"real_ngspice_calls":0,"model_calls":0})).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}
