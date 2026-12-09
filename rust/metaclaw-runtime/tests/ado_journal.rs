use metaclaw_ado::{
    budget::{Change, Event, Kind, State, Status},
    command::Command,
};
use metaclaw_runtime::ado_service::journal::Journal;
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static SERIAL: AtomicU64 = AtomicU64::new(0);
fn root(name: &str) -> PathBuf {
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let p = repo.join("tmp/ado-journal-tests").join(format!(
        "{}-{}-{}",
        name,
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&p).unwrap();
    p
}
fn command() -> Command {
    serde_json::from_value(json!({"schema":"metaclaw.scene-discovery-command/1","preset_id":"metamaterial-antenna","goal_text":"Software journal fixture only","input":{"scene":{},"candidate":{},"settings":{},"solver":"harp_v1"},"objective":{"targets":[{"id":"target","frequency_hz":2450000000u64,"threshold_db":-10.0}],"sample_tolerance_hz":0,"min_improvement_db":0.1},"budget":{"max_design_evaluations":4,"max_native_forwards":484,"max_model_calls":8,"max_active_seconds":2400.0,"verification_designs":1,"verification_native_forwards":121,"verification_reserve_seconds":600.0,"evaluation_timeout_seconds":600.0,"verification_timeout_seconds":600.0,"model_timeout_seconds":120.0},"search":{"beam_width":2,"max_rounds":64,"max_experiments_per_parent":4096,"max_prompt_experiments":24,"stagnant_rounds":8,"stop_when_targets_met":true},"model":{"name":"software-fixture","master_seed":42,"repair_attempts":1,"unavailable_policy":"stop"}})).unwrap()
}
#[test]
fn durable_charge_exclusive_owner_and_exact_reopen() {
    let p = root("owner");
    let c = command();
    let mut j = Journal::open(&p, &c).unwrap();
    assert!(Journal::open(&p, &c).is_err());
    let e = j
        .state()
        .plan(
            &c.budget,
            Kind::Evaluation,
            "request-1".into(),
            c.input.clone(),
            121,
        )
        .unwrap();
    let op = j
        .append(
            Some(e),
            json!({"candidate":"initial","phase":"dispatch_pending"}),
        )
        .unwrap()
        .unwrap();
    assert_eq!(op.payload, c.input);
    assert_eq!(j.state().native_forwards, 121);
    j.close().unwrap();
    let mut j = Journal::open(&p, &c).unwrap();
    assert_eq!(j.state().pending.as_ref().unwrap().operation, op);
    assert_eq!(j.record()["candidate"], "initial");
    let unknown = Event {
        expected_revision: j.state().revision,
        change: Change::Unknown {
            request_id: "request-1".into(),
        },
    };
    assert!(
        j.append(Some(unknown), json!({"phase":"manual_reconciliation"}))
            .unwrap()
            .is_none()
    );
    j.close().unwrap();
    let j = Journal::open(&p, &c).unwrap();
    assert_eq!(j.state().status, Status::ManualReconciliation);
    assert_eq!(j.state().charged_seconds, 600.0);
    j.close().unwrap();
    let mut changed = c.clone();
    changed.input["settings"]["duration_ns"] = json!(21);
    assert!(Journal::open(&p, &changed).is_err());
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn failed_durable_write_cannot_release_dispatch_or_advance_memory() {
    let p = root("write-failure");
    let c = command();
    let mut j = Journal::open(&p, &c).unwrap();
    // An existing partial simulates an interrupted/no-replace write without
    // changing the host's filesystem permissions or filling its real disk.
    fs::write(p.join("e-0000001.json.partial"), b"retained fault").unwrap();
    let event = j
        .state()
        .plan(
            &c.budget,
            Kind::Evaluation,
            "request-1".into(),
            c.input.clone(),
            121,
        )
        .unwrap();
    assert!(j.append(Some(event.clone()), json!({})).is_err());
    assert_eq!(j.state(), &State::default());
    assert_eq!(j.sequence(), 0);
    assert!(j.append(Some(event), json!({})).is_err());
    j.close().unwrap();
    assert!(Journal::open(&p, &c).is_err());
    assert_eq!(
        fs::read(p.join("e-0000001.json.partial")).unwrap(),
        b"retained fault"
    );
    fs::remove_dir_all(p).unwrap();
}
#[test]
fn replay_refuses_tampered_budget_gap_and_unexpected_inventory() {
    for fault in ["budget", "gap", "foreign"] {
        let p = root(fault);
        let c = command();
        let mut j = Journal::open(&p, &c).unwrap();
        j.append(None, json!({"phase":"created"})).unwrap();
        j.close().unwrap();
        match fault {
            "budget" => {
                let path = p.join("e-0000001.json");
                let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
                v["budget_state"]["native_forwards"] = json!(121);
                fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
            }
            "gap" => fs::rename(p.join("e-0000001.json"), p.join("e-0000002.json")).unwrap(),
            _ => fs::write(p.join("unowned.json"), b"{}").unwrap(),
        }
        assert!(Journal::open(&p, &c).is_err(), "{fault}");
        fs::remove_dir_all(p).unwrap();
    }
}
#[test]
fn oversized_record_refuses_before_file_or_dispatch() {
    let p = root("bound");
    let c = command();
    let mut j = Journal::open(&p, &c).unwrap();
    let event = j
        .state()
        .plan(
            &c.budget,
            Kind::Evaluation,
            "request-1".into(),
            c.input.clone(),
            121,
        )
        .unwrap();
    assert!(
        j.append(Some(event), json!({"oversized":"x".repeat(8*1024*1024)}))
            .is_err()
    );
    assert_eq!(j.state(), &State::default());
    assert!(!p.join("e-0000001.json").exists());
    j.close().unwrap();
    fs::remove_dir_all(p).unwrap();
}

#[test]
fn compact_growth_is_linear_for_128_designs_and_replays_exactly() {
    let p = root("128-designs");
    let mut c = command();
    c.budget.max_design_evaluations = 129;
    c.budget.max_native_forwards = 129 * 121;
    c.budget.max_active_seconds = 100000.0;
    let mut j = Journal::open(&p, &c).unwrap();
    let mut record = json!({"candidates":[],"decisions":[],"phase":"ready"});
    let mut halves = [0u64; 2];
    for i in 0..128 {
        let id = format!("eval-{i}");
        let payload = json!({"candidate":i,"frozen_geometry":"g".repeat(100_000)});
        let charge = j
            .state()
            .plan(&c.budget, Kind::Evaluation, id.clone(), payload, 121)
            .unwrap();
        record["budget"] =
            serde_json::to_value(j.state().fold(&c.budget, &charge).unwrap().0).unwrap();
        record["candidates"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id":i,"status":"pending"}));
        j.append(Some(charge), record.clone()).unwrap();
        record["candidates"][i]["status"] = json!("evaluated");
        record["candidates"][i]["feedback"] = json!("f".repeat(2048));
        record["decisions"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id":i,"exact_prompt":"p".repeat(9000),"actual_reply":"accepted"}));
        let done = Event {
            expected_revision: j.state().revision,
            change: Change::Complete {
                request_id: id,
                reported_seconds: 1.0,
                observed_seconds: 1.0,
                actual_native_forwards: 121,
            },
        };
        record["budget"] =
            serde_json::to_value(j.state().fold(&c.budget, &done).unwrap().0).unwrap();
        j.append(Some(done), record.clone()).unwrap();
        // Several unchanged publications must not repeat prior model history.
        for _ in 0..3 {
            j.append(None, record.clone()).unwrap();
        }
        let files = fs::read_dir(&p)
            .unwrap()
            .map(|x| x.unwrap())
            .filter(|x| x.file_name().to_string_lossy().starts_with("e-"))
            .map(|x| x.metadata().unwrap().len())
            .sum::<u64>();
        if i == 63 {
            halves[0] = files;
        }
        if i == 127 {
            halves[1] = files - halves[0];
        }
    }
    assert!(
        halves[1] < halves[0] * 12 / 10,
        "growth must follow new history, not repeated snapshots: {halves:?}"
    );
    assert!(
        halves.iter().sum::<u64>() < 24 * 1024 * 1024,
        "bounded representative 128-design history"
    );
    let state = j.state().clone();
    j.close().unwrap();
    let j = Journal::open(&p, &c).unwrap();
    assert_eq!(j.state(), &state);
    assert_eq!(j.record(), &record);
    assert_eq!(j.state().design_evaluations, 128);
    println!(
        "128-design journal bytes: first64={},second64={}",
        halves[0], halves[1]
    );
    j.close().unwrap();
    fs::remove_dir_all(p).unwrap();
}

#[test]
fn legacy_snapshot_then_compact_delta_preserves_old_file_and_full_history() {
    let p = root("legacy-v2");
    let c = command();
    let j = Journal::open(&p, &c).unwrap();
    j.close().unwrap();
    let legacy = json!({"schema":"metaclaw.rust-ado-journal/1","sequence":1,"event":null,"budget_state":State::default(),"record":{"candidates":[{"id":"old","status":"pending"}],"decisions":[{"raw":"kept"}]}});
    let original = serde_json::to_vec_pretty(&legacy).unwrap();
    fs::write(p.join("e-0000001.json"), &original).unwrap();
    let mut j = Journal::open(&p, &c).unwrap();
    let mut next = legacy["record"].clone();
    next["candidates"][0]["status"] = json!("evaluated");
    next["decisions"]
        .as_array_mut()
        .unwrap()
        .push(json!({"raw":"new"}));
    j.append(None, next.clone()).unwrap();
    j.close().unwrap();
    let j = Journal::open(&p, &c).unwrap();
    assert_eq!(j.record(), &next);
    assert_eq!(j.records().unwrap(), vec![legacy["record"].clone(), next]);
    assert_eq!(fs::read(p.join("e-0000001.json")).unwrap(), original);
    j.close().unwrap();
    fs::remove_dir_all(p).unwrap();
}

#[test]
fn reconstructed_history_can_exceed_one_delta_without_relaxing_entry_bound() {
    let p = root("record-versus-entry");
    let c = command();
    let mut journal = Journal::open(&p, &c).unwrap();
    let mut record = json!({"retained_payloads":[]});
    for index in 0..10 {
        record["retained_payloads"].as_array_mut().unwrap()
            .push(json!({"index":index,"retained":"x".repeat(1<<20)}));
        journal.append(None, record.clone()).unwrap();
    }
    assert!(serde_json::to_vec(&record).unwrap().len() > 8<<20);
    let sequence=journal.sequence();
    // A bigger reconstructed checkpoint must not permit an oversized delta.
    let mut oversized_delta=record.clone();
    oversized_delta["retained_payloads"].as_array_mut().unwrap()
        .push(json!("y".repeat(8<<20)));
    assert!(journal.append(None,oversized_delta).unwrap_err().contains("storage allowance"));
    assert_eq!(journal.sequence(),sequence);
    assert_eq!(journal.record(),&record);
    // The full-record limit is still enforced independently of disk/event bounds.
    assert!(journal.append(None,json!({"oversized":"z".repeat(64<<20)}))
        .unwrap_err().contains("sixty-four MiB"));
    assert_eq!(journal.sequence(),sequence);
    journal.close().unwrap();
    let reopened=Journal::open(&p,&c).unwrap();
    assert_eq!(reopened.record(),&record);
    assert_eq!(reopened.state(),&State::default());
    reopened.close().unwrap();
    assert_eq!(fs::read_dir(&p).unwrap().filter_map(Result::ok)
        .filter(|entry|entry.file_name().to_string_lossy().starts_with("e-")).count(),10);
    fs::remove_dir_all(p).unwrap();
}

#[test]
fn compact_delta_refuses_wrong_base_sequence_shape_and_prior_value() {
    for fault in ["base", "shape", "prior"] {
        let p = root(fault);
        let c = command();
        let mut j = Journal::open(&p, &c).unwrap();
        j.append(None, json!({"items":[{"value":1}]})).unwrap();
        j.append(None, json!({"items":[{"value":2}]})).unwrap();
        j.close().unwrap();
        let path = p.join("e-0000002.json");
        let mut v: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        match fault {
            "base" => v["base_sequence"] = json!(0),
            "shape" => v["record_delta"]["changed"]["items"]["before_len"] = json!(2),
            _ => {
                v["record_delta"]["changed"]["items"]["changed"]["0"]["changed"]["value"]["before"] =
                    json!(99)
            }
        };
        fs::write(path, serde_json::to_vec(&v).unwrap()).unwrap();
        assert!(Journal::open(&p, &c).is_err(), "{fault}");
        fs::remove_dir_all(p).unwrap();
    }
}
