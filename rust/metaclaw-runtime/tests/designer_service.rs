use metaclaw_runtime::rfic_service::designer::{
    ActorMode, Config, NativeAdapterConfig, Service, decode_json,
};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
struct Fixture(PathBuf);
impl Fixture {
    fn new(name: &str) -> Self {
        let mut bytes = [0u8; 8];
        getrandom::fill(&mut bytes).unwrap();
        let id = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let parent =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/designer-service-tests");
        fs::create_dir_all(&parent).unwrap();
        let root = parent.join(format!("{name}-{id}"));
        fs::create_dir(&root).unwrap();
        Self(fs::canonicalize(root).unwrap())
    }
    fn config(&self) -> Config {
        Config {
            root: self.0.join("state"),
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let root = fs::canonicalize(&self.0).unwrap();
            let parent = fs::canonicalize(
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/designer-service-tests"),
            )
            .unwrap();
            assert_eq!(root.parent(), Some(parent.as_path()));
            fs::remove_dir_all(root).unwrap();
        }
    }
}
fn import() -> Value {
    json!({"schema":"metaclaw.designer-import/1","project_id":"example","title":"Software fixture",
        "binding":{"source_path":"C:/example/source.aedt","project_name":"source","design_name":"HFSSDesign1",
            "native_version":"2024.2","evidence_path":"C:/example/observed.json","coverage":"native_parameter_material_readback",
            "baseline_facts_path":"C:/example/facts.json","source_revision":"0"},
        "parameters":[{"id":"length","native_name":"L","value":10.0,"unit":"mm","min":1.0,"max":30.0}],
        "materials":[{"id":"copper","native_name":"copper","editable_scalar":true,
            "properties":{"relative_permittivity":1.0,"conductivity_s_m":58000000.0,"loss_tangent":0.0}},
            {"id":"fr4","native_name":"FR4_epoxy","editable_scalar":true,
            "properties":{"relative_permittivity":4.4,"conductivity_s_m":0.0,"loss_tangent":0.02}}],
        "bodies":[{"id":"patch","native_name":"Patch","material_id":"copper"}]})
}
fn edit(id: &str, revision: u64, operations: Value) -> Value {
    json!({"event_id":id,"expected_revision":revision,"origin":{"kind":"user","instruction":"Explicit typed edit","source_ref":"test-user"},
        "decision_reads":[],"operations":operations})
}
fn length(id: &str, revision: u64, value: f64) -> Value {
    edit(
        id,
        revision,
        json!([{"kind":"set_parameter","parameter_id":"length","value":value,"unit":"mm"}]),
    )
}
#[test]
fn exclusive_owner_and_fresh_restart_keep_project_task_memory() {
    let fixture = Fixture::new("restart");
    let mut service = Service::open(fixture.config()).unwrap();
    assert!(Service::open(fixture.config()).is_err());
    service.import(&import()).unwrap();
    let request = edit(
        "memory",
        0,
        json!([
            {"kind":"set_brief","text":"Keep the top open and preserve the feed."},
            {"kind":"put_task","task":{"id":"verify","title":"Verify the new geometry","goal":"Observe actual HFSS geometry",
                "status":"in_progress","execution_completed":false,"goal_achieved":false,"acceptance":["Owned native readback agrees"],
                "depends_on":["parameter:length:value"],"next_action":"Run native sync","evidence":[]}}
        ]),
    );
    service.transact("example", &request).unwrap();
    let before = service.get("example").unwrap();
    assert_eq!(before["native"]["status"], "unverified_import");
    assert_eq!(service.close().unwrap()["lease_released"], true);
    let mut reopened = Service::open(fixture.config()).unwrap();
    assert_eq!(reopened.get("example").unwrap(), before);
    let context = reopened
        .context(
            "example",
            &json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]}),
        )
        .unwrap();
    assert_eq!(context["native"]["status"], "unverified_import");
    assert!(
        serde_json::to_string(&context)
            .unwrap()
            .contains("Keep the top open")
    );
    assert!(
        serde_json::to_string(&context)
            .unwrap()
            .contains("Run native sync")
    );
    assert_eq!(
        reopened.transact("example", &request).unwrap()["status"],
        "replayed"
    );
    reopened.close().unwrap();
}
#[test]
fn selective_undo_retains_independent_label_and_material() {
    let fixture = Fixture::new("undo");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    service.transact("example", &length("A", 0, 12.0)).unwrap();
    service
        .transact(
            "example",
            &edit(
                "B",
                1,
                json!([{"kind":"set_label","body_id":"patch","label":"Retained label"}]),
            ),
        )
        .unwrap();
    service
        .transact(
            "example",
            &edit(
                "C",
                2,
                json!([{"kind":"assign_material","body_id":"patch","material_id":"fr4"}]),
            ),
        )
        .unwrap();
    let mut dependent = edit(
        "D",
        3,
        json!([{"kind":"set_note","note_id":"reason","text":"Reason based on A"}]),
    );
    dependent["decision_reads"] = json!(["parameter:length:value"]);
    service.transact("example", &dependent).unwrap();
    let preview = service
        .preview_undo(
            "example",
            &json!({"expected_revision":4,"target_event_id":"A"}),
        )
        .unwrap();
    assert_eq!(preview["removed_event_ids"], json!(["A", "D"]));
    let undo = json!({"event_id":"undoA","expected_revision":4,"target_event_id":"A",
        "origin":{"kind":"user","instruction":"Undo A and its dependent reasoning","source_ref":"test-user"},"preview":preview});
    let value = service.commit_undo("example", &undo).unwrap();
    assert_eq!(value["snapshot"]["parameters"][0]["value"], 10.0);
    assert_eq!(value["snapshot"]["bodies"][0]["label"], "Retained label");
    assert_eq!(value["snapshot"]["bodies"][0]["material_id"], "fr4");
    assert!(value["snapshot"]["notes"]["reason"].is_null());
    let before = service.get("example").unwrap();
    service.close().unwrap();
    let mut reopened = Service::open(fixture.config()).unwrap();
    assert_eq!(reopened.get("example").unwrap(), before);
    assert_eq!(
        reopened.commit_undo("example", &undo).unwrap()["status"],
        "replayed"
    );
    reopened.close().unwrap();
}
#[test]
fn duplicates_stale_revisions_and_invalid_types_never_append() {
    let fixture = Fixture::new("refusals");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    let a = length("A", 0, 12.0);
    service.transact("example", &a).unwrap();
    let count = service.history("example").unwrap()["journal"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(
        service.transact("example", &a).unwrap()["status"],
        "replayed"
    );
    assert!(service.transact("example", &length("A", 0, 13.0)).is_err());
    assert!(
        service
            .transact("example", &length("stale", 0, 13.0))
            .is_err()
    );
    let mut wrong = length("wrong", 1, 13.0);
    wrong["operations"][0]["unit"] = json!("GHz");
    assert!(service.transact("example", &wrong).is_err());
    assert_eq!(
        service.history("example").unwrap()["journal"]
            .as_array()
            .unwrap()
            .len(),
        count
    );
    service.close().unwrap();
}
#[test]
fn interrupted_write_preserves_files_and_freezes_mutation_on_restart() {
    let fixture = Fixture::new("partial");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    service.close().unwrap();
    let path = fixture.config().root.join("p0000/00000001.json.partial");
    fs::write(&path, b"incomplete retained bytes").unwrap();
    let mut reopened = Service::open(fixture.config()).unwrap();
    assert_eq!(reopened.capabilities()["available"], false);
    assert!(reopened.transact("example", &length("A", 0, 12.0)).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"incomplete retained bytes");
    reopened.close().unwrap();
}
#[test]
fn corrupt_immutable_replay_and_live_external_change_refuse() {
    let fixture = Fixture::new("corrupt");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    service.transact("example", &length("A", 0, 12.0)).unwrap();
    let path = fixture.config().root.join("p0000/00000001.json");
    let mut entry: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    entry["event"]["request"]["operations"][0]["value"] = json!(13.0);
    fs::write(&path, serde_json::to_vec(&entry).unwrap()).unwrap();
    assert!(service.get("example").is_err());
    assert!(
        service
            .context(
                "example",
                &json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]})
            )
            .is_err()
    );
    assert_eq!(service.capabilities()["available"], false);
    service.close().unwrap();
    let before = fs::read(&path).unwrap();
    assert!(Service::open(fixture.config()).is_err());
    assert_eq!(before, fs::read(path).unwrap());
}

#[test]
fn desktop_metadata_is_ignored_but_unknown_artifacts_are_refused() {
    let fixture = Fixture::new("metadata");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    fs::write(
        fixture.config().root.join("desktop.ini"),
        b"[.ShellClassInfo]\n",
    )
    .unwrap();
    fs::write(
        fixture.config().root.join("p0000/Desktop.ini"),
        b"[.ShellClassInfo]\n",
    )
    .unwrap();
    service.get("example").unwrap();
    service.close().unwrap();
    Service::open(fixture.config()).unwrap().close().unwrap();
    fs::write(fixture.config().root.join("unexpected.json"), b"{}").unwrap();
    assert!(Service::open(fixture.config()).is_err());
}

#[test]
fn legacy_full_prefix_journal_replays_read_only_without_silent_migration() {
    let fixture = Fixture::new("legacy");
    let mut service = Service::open(fixture.config()).unwrap();
    let initial = service.import(&import()).unwrap();
    let request = length("A", 0, 12.0);
    let edited = service.transact("example", &request).unwrap();
    service.close().unwrap();
    for (n, request, value, action) in [
        (0, import(), initial, "import"),
        (1, request, edited, "transact"),
    ] {
        let mut project = value["project"].clone();
        project["executor_version"] = json!(1);
        let record = json!({"schema":"metaclaw.designer-source-entry/1","sequence":n,"action":action,"request":request,"project":project,"native":value["native"]});
        fs::write(
            fixture.config().root.join(format!("p0000/{n:08}.json")),
            serde_json::to_vec_pretty(&record).unwrap(),
        )
        .unwrap();
    }
    let mut service = Service::open(fixture.config()).unwrap();
    assert_eq!(
        service.get("example").unwrap()["snapshot"]["parameters"][0]["value"],
        12.0
    );
    assert!(
        service
            .transact("example", &length("B", 1, 13.0))
            .unwrap_err()
            .contains("executor1")
    );
    service.close().unwrap();
}

#[test]
fn compact_journal_stores_one_genesis_and_only_new_events_at_measured_capacity() {
    use std::time::Instant;
    let fixture = Fixture::new("compact-capacity");
    let mut source = import();
    source["bodies"]=json!((0..128).map(|n|json!({"id":format!("body{n}"),"native_name":format!("Body{n}"),"material_id":"copper"})).collect::<Vec<_>>());
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&source).unwrap();
    let began = Instant::now();
    for n in 0..128 {
        let mut request = edit(
            &format!("memory{n}"),
            n,
            json!([{"kind":"set_note","note_id":"working","text":format!("Retained design decision {n}")} ]),
        );
        request["origin"]["kind"] = json!("agent");
        service.transact("example", &request).unwrap();
    }
    let append_ms = began.elapsed().as_millis();
    let expected = service.get("example").unwrap();
    service.close().unwrap();
    let mut total = 0;
    let mut largest = 0;
    for n in 0..=128 {
        let bytes = fs::read(fixture.config().root.join(format!("p0000/{n:08}.json"))).unwrap();
        total += bytes.len();
        largest = largest.max(bytes.len());
        let record: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(record["schema"], "metaclaw.designer-source-entry/2");
        assert!(record.get("project").is_none() && record.get("native").is_none());
        if n > 0 {
            assert!(record["request"].is_null());
            assert!(record["event"].is_object());
        }
    }
    assert!(
        total < 8 * 1024 * 1024,
        "measured profile grew beyond its explicit bound"
    );
    let reopen = Instant::now();
    let mut service = Service::open(fixture.config()).unwrap();
    let reopen_ms = reopen.elapsed().as_millis();
    assert_eq!(service.get("example").unwrap(), expected);
    println!(
        "DESIGNER_CAPACITY bodies=128 agent_events=128 journal_bytes={total} largest_entry_bytes={largest} append_ms={append_ms} reopen_ms={reopen_ms}"
    );
    service.close().unwrap();
}

#[test]
fn incompatible_legacy_project_is_unavailable_without_blocking_other_projects() {
    let fixture = Fixture::new("legacy-isolation");
    let mut service = Service::open(fixture.config()).unwrap();
    let initial = service.import(&import()).unwrap();
    let request = length("assert-length", 0, 10.0);
    let edited = service.transact("example", &request).unwrap();
    let mut healthy = import();
    healthy["project_id"] = json!("healthy");
    service.import(&healthy).unwrap();
    service.close().unwrap();
    for (n, request, value, action) in [
        (0, import(), initial, "import"),
        (1, request, edited, "transact"),
    ] {
        let mut project = value["project"].clone();
        project["executor_version"] = json!(1);
        if n == 1 {
            project["events"][0]["effects"]["reads"] = json!({});
        }
        let record = json!({"schema":"metaclaw.designer-source-entry/1","sequence":n,"action":action,"request":request,"project":project,"native":value["native"]});
        fs::write(
            fixture.config().root.join(format!("p0000/{n:08}.json")),
            serde_json::to_vec_pretty(&record).unwrap(),
        )
        .unwrap();
    }
    let original = fs::read(fixture.config().root.join("p0000/00000001.json")).unwrap();
    let mut service = Service::open(fixture.config()).unwrap();
    let list = service.list().unwrap();
    let unavailable = list
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["project_id"] == "example")
        .unwrap();
    assert_eq!(unavailable["availability"], "unavailable");
    assert!(
        unavailable["reason"]
            .as_str()
            .unwrap()
            .contains("LEGACY_EXECUTOR_INCOMPATIBLE")
    );
    assert!(service.get("example").unwrap_err().contains("unavailable"));
    assert!(service.import(&import()).unwrap_err().contains("reserved"));
    service.transact("healthy", &length("B", 0, 12.0)).unwrap();
    service
        .context(
            "healthy",
            &json!({"max_bytes":1048576,"task_ids":[],"resource_ids":[]}),
        )
        .unwrap();
    assert_eq!(
        fs::read(fixture.config().root.join("p0000/00000001.json")).unwrap(),
        original
    );
    service.close().unwrap();
    let mut service = Service::open(fixture.config()).unwrap();
    assert_eq!(service.get("healthy").unwrap()["snapshot"]["revision"], 1);
    assert!(service.get("example").unwrap_err().contains("unavailable"));
    service.close().unwrap();
}
#[test]
fn array_namespace_cannot_be_adopted_as_imported_hfss() {
    let fixture = Fixture::new("namespace");
    let array =
        metaclaw_runtime::rfic_service::Service::open(metaclaw_runtime::rfic_service::Config {
            root: fixture.config().root,
        })
        .unwrap();
    array.close().unwrap();
    assert!(Service::open(fixture.config()).is_err());
}
#[test]
fn strict_json_rejects_nested_duplicate_keys_and_excessive_depth() {
    assert!(decode_json(br#"{"a":{"id":1,"id":2}}"#).is_err());
    assert!(decode_json(br#"{"a":1,"\u0061":2}"#).is_err());
    assert!(decode_json(format!("{}0{}", "[".repeat(66), "]".repeat(66)).as_bytes()).is_err());
    assert_eq!(
        decode_json(br#"{"a":[1,true,null,1.5]}"#).unwrap(),
        json!({"a":[1,true,null,1.5]})
    );
}
#[test]
fn context_never_silently_drops_required_native_status() {
    let fixture = Fixture::new("context");
    let mut service = Service::open(fixture.config()).unwrap();
    service.import(&import()).unwrap();
    service.transact("example", &length("A", 0, 12.0)).unwrap();
    let context = service
        .context(
            "example",
            &json!({"max_bytes":65536,"task_ids":[],"resource_ids":[]}),
        )
        .unwrap();
    assert_eq!(context["native"]["status"], "pending_source");
    assert!(
        service
            .context(
                "example",
                &json!({"max_bytes":1024,"task_ids":[],"resource_ids":[]})
            )
            .is_err()
    );
    service.close().unwrap();
}

#[test]
fn trusted_agent_actor_refuses_spoofed_origin_and_retains_conservative_dependencies() {
    let fixture = Fixture::new("actor");
    let mut operator = Service::open(fixture.config()).unwrap();
    operator.import(&import()).unwrap();
    operator.transact("example", &length("A", 0, 12.0)).unwrap();
    operator.close().unwrap();
    let mut agent = Service::open_with_actor(fixture.config(), ActorMode::Agent).unwrap();
    assert_eq!(agent.capabilities()["actor_mode"], "agent");
    assert!(
        agent
            .import(&import())
            .unwrap_err()
            .contains("operator must admit")
    );
    let unconfigured = NativeAdapterConfig {
        python: PathBuf::from("missing-python"),
        python_package_root: PathBuf::from("missing-package"),
        allowed_source_roots: vec![],
    };
    assert!(
        agent
            .import_native(&Value::Null, &unconfigured)
            .unwrap_err()
            .contains("operator must admit")
    );
    assert!(!fixture.config().root.join("native").exists());
    let mut note = edit(
        "B",
        1,
        json!([{"kind":"set_note","note_id":"decision","text":"Native geometry informs this decision"}]),
    );
    assert!(agent.preview_transaction("example", &note).is_err());
    assert!(agent.transact("example", &note).is_err());
    note["origin"]["kind"] = json!("rule");
    assert!(agent.transact("example", &note).is_err());
    note["origin"]["kind"] = json!("agent");
    agent.preview_transaction("example", &note).unwrap();
    agent.transact("example", &note).unwrap();
    let preview = agent
        .preview_undo(
            "example",
            &json!({"expected_revision":2,"target_event_id":"A"}),
        )
        .unwrap();
    assert_eq!(preview["removed_event_ids"], json!(["A", "B"]));
    let mut undo = json!({"event_id":"undo-A","expected_revision":2,"target_event_id":"A",
        "origin":{"kind":"user","instruction":"Undo A and decisions based on A","source_ref":"fixture"},"preview":preview});
    assert!(agent.commit_undo("example", &undo).is_err());
    undo["origin"]["kind"] = json!("agent");
    agent.commit_undo("example", &undo).unwrap();
    assert_eq!(agent.get("example").unwrap()["snapshot"]["revision"], 3);
    agent.close().unwrap();
}
