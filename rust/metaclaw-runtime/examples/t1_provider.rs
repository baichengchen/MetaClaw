//! Inert-provider test harness, refuses real model names.
use metaclaw_runtime::t1_service::{Result, ledger, provider, store::Store};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
fn main() -> Result<()> {
    let mut bytes = vec![];
    std::io::stdin()
        .take(4 << 20)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let c = &v["campaign"];
    if c["planner"]["model"] != "inert-t1-fixture" {
        return Err("Fixture harness refuses real inference model names".into());
    }
    let root = Path::new(v["root"].as_str().ok_or("Root required")?);
    let at = "2026-10-13T00:00:00.000Z";
    let mut store = Store::open(root, true, false)?;
    ledger::initialize(&mut store, &c["allocation"])?;
    for trial in v["trials"].as_array().ok_or("Trials required")? {
        let receipt = ledger::reserve(
            &mut store,
            ledger::Request {
                family: "t1_trial",
                case: trial["id"].as_str().ok_or("Trial id required")?,
                engine: "software retained replay only",
                timeout: 120,
                heavy: false,
                resources: &json!({"software_fixture":true}),
                at,
            },
        )?;
        ledger::finish(
            &mut store,
            &receipt,
            &json!({"software_fixture":true}),
            "process_completed",
            0.1,
            at,
        )?;
    }
    let mut state = v["state"].clone();
    state.as_object_mut().unwrap().remove("revision");
    state.as_object_mut().unwrap().remove("updated_at");
    state["campaign"] = c.clone();
    state["pending"] = json!({"kind":"model","round":1,"attempt":1});
    let state = store.save(
        "domain_campaign",
        &state,
        None,
        "software_model_reserved",
        at,
        &Default::default(),
    )?;
    let cancel = Arc::new(AtomicBool::new(false));
    let helper = if v["cancel"] == true {
        let cancel = cancel.clone();
        Some(std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(250));
            cancel.store(true, Ordering::SeqCst);
        }))
    } else {
        None
    };
    let mut replies = vec![];
    for _ in 0..if v["repeat"] == true { 2 } else { 1 } {
        let r = provider::propose(
            &mut store,
            provider::Request {
                root,
                campaign: c,
                state: &state,
                parent: v["parent"].as_str().ok_or("Parent required")?,
                round: 1,
                trials: v["trials"].as_array().unwrap(),
                repair: None,
                timeout: 2,
                cancel: &cancel,
            },
        );
        replies.push(match r {
            Ok((proposal, receipt)) => json!({"proposal":proposal,"receipt":receipt}),
            Err(e) => json!({"error":e}),
        });
    }
    if let Some(t) = helper {
        t.join().map_err(|_| "Cancellation fixture failed")?;
    }
    let usage = ledger::snapshot(&store)?;
    store.close()?;
    std::io::stdout()
        .write_all(
            &serde_json::to_vec(&json!({"replies":replies,"usage":usage,"closed":true}))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
}
