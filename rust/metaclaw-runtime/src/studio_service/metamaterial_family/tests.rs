use super::*;

fn temporary() -> PathBuf {
    let path = std::env::current_dir()
        .unwrap()
        .join("tmp")
        .join(format!("family-api-{}", super::super::id().unwrap()));
    fs::create_dir_all(&path).unwrap();
    path
}
fn reservation(family: &Family) -> Reservation {
    Reservation {
        schema: RECORD.into(),
        family_id: family.manifest()["family_id"].as_str().unwrap().into(),
        client_request_id: "0123456789abcdef0123456789abcdef".into(),
        origin: "https://metahz.ai".into(),
        request: family.request(&baseline(family)).unwrap(),
    }
}

#[test]
fn descriptor_uses_packaged_physical_preset_and_frozen_original_source() {
    let family = family().unwrap();
    let value = descriptor(&family).unwrap();
    assert_eq!(value["schema"], DESCRIPTOR);
    assert_eq!(value["settings"]["source_frequency_hz"], 4e9);
    assert_eq!(value["settings"]["source_width_hz"], 6e9);
    assert_eq!(
        value["scene"]["frequencies_hz"],
        json!([2.45e9, 5.5e9, 6.5e9])
    );
    assert_eq!(value["settings"]["harp_mode"], "hybrid_response");
    assert_eq!(value["execution"]["full_grid_retained"], true);
    assert_eq!(
        value["family_contract"]["physical_convergence_qualified"],
        false
    );
    assert_eq!(value["max_changed_tiles"], 16);
    assert!(value["editable_conductor_ids"].as_array().unwrap().len() > 100);
    let mut original = antenna_presets::seed(antenna_presets::METAMATERIAL)
        .unwrap()
        .scene;
    original["frequencies_hz"] = value["scene"]["frequencies_hz"].clone();
    assert!(same_data(&original, &value["scene"]));
    let mut invalid = value["baseline_candidate"].clone();
    invalid["conductor_ids"] = json!(["undeclared-tile"]);
    assert!(family.request(&invalid).is_err());
    let selected = value["editable_conductor_ids"].as_array().unwrap()[..20].to_vec();
    invalid["conductor_ids"] = json!(selected);
    assert!(family.request(&invalid).is_err());
}

#[test]
fn old_worker_capability_and_missing_reuse_evidence_refuse_without_substitution() {
    let mut identity = json!({"worker_profile":"general_pec_modes"});
    assert!(require_reuse_capability(&identity).is_err());
    identity["metamaterial_factor_reuse_protocol"] = json!(1);
    require_reuse_capability(&identity).unwrap();
    let mut result = json!({"evidence":{"actual_mode":"hybrid_response"},"fresh_solve_performed":true,
        "dynamic_state_reset":true,"frequencies_hz":[2.45e9],"mode_plan":{"qualification":{"local_preparation":[{
            "factor_storage_reused_from_previous_design":false,"factor_preparation_origin_native_run_id":null}]}},
        "native_forwards":[{"dynamic_state_reset":true,"gpu_fence_verified":true,"fresh_solve_counter":1,"fresh_solve_counter_before":0}]});
    require_reuse_result(&result).unwrap();
    let original = result.clone();
    result["mode_plan"]["qualification"]["local_preparation"][0]
        .as_object_mut()
        .unwrap()
        .remove("factor_storage_reused_from_previous_design");
    assert!(require_reuse_result(&result).is_err());
    result = original.clone();
    result["evidence"]["actual_mode"] = json!("direct");
    assert!(require_reuse_result(&result).is_err());
    result = original.clone();
    result["native_forwards"][0]["fresh_solve_counter"] = json!(0);
    assert!(require_reuse_result(&result).is_err());
    result = original;
    result["mode_plan"]["qualification"]["local_preparation"][0]["factor_storage_reused_from_previous_design"] =
        json!(true);
    assert!(require_reuse_result(&result).is_err());
    result["mode_plan"]["qualification"]["local_preparation"][0]["factor_preparation_origin_native_run_id"] =
        json!("1".repeat(32));
    require_reuse_result(&result).unwrap();
}

#[test]
fn durable_reservation_replays_exact_owner_and_refuses_changed_or_truncated_input() {
    let root = temporary();
    let family = family().unwrap();
    let store = Store::new(&root, None).unwrap();
    let record = reservation(&family);
    record.validate(&family).unwrap();
    store.reserve(&record).unwrap();
    store.reserve(&record).unwrap();
    assert_eq!(store.owned(&record.origin).unwrap().records.len(), 1);
    assert!(
        store
            .owned("https://another.example")
            .unwrap()
            .records
            .is_empty()
    );
    let mut other = record.clone();
    other.origin = "https://another.example".into();
    assert!(store.reserve(&other).is_err());
    let mut changed = record.clone();
    changed.request["settings"]["duration_ns"] = json!(19.);
    assert!(changed.validate(&family).is_err());
    assert!(store.reserve(&changed).is_err());
    fs::write(
        store.path(&record.client_request_id).unwrap(),
        b"{\"schema\":",
    )
    .unwrap();
    assert!(store.read(&record.client_request_id).is_err());
    assert!(store.reserve(&record).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn installed_history_survives_session_change_and_refuses_foreign_session_paths() {
    let root = temporary();
    let first = root
        .join("session-0123456789abcdef0123456789abcdef")
        .join("jobs");
    let second = root
        .join("session-1123456789abcdef0123456789abcdef")
        .join("jobs");
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(&second).unwrap();
    let family = family().unwrap();
    let record = reservation(&family);
    Store::new(&first, Some(&root))
        .unwrap()
        .reserve(&record)
        .unwrap();
    let recovered = Store::new(&second, Some(&root))
        .unwrap()
        .read(&record.client_request_id)
        .unwrap()
        .unwrap();
    recovered.validate(&family).unwrap();
    assert!(same_data(&recovered.request, &record.request));
    assert!(Store::new(&root, Some(&root)).is_err());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn family_tag_requires_exact_original_candidate_scene_and_settings() {
    let family = family().unwrap();
    let record = reservation(&family);
    let job = json!({"id":"1123456789abcdef0123456789abcdef","status":"queued","algorithm":"evaluate",
        "scene":record.request["scene"],"solver":"harp_v1","settings":record.request["settings"],
        "requested_candidate":record.request["candidate"],"candidates":[],"best_candidate_id":null,"started_unix_ms":1000});
    assert_eq!(
        record.tag(job.clone()).unwrap()["prepared_family_id"],
        record.family_id
    );
    let mut wrong = job.clone();
    wrong["requested_candidate"]["id"] = json!("other");
    assert!(record.tag(wrong).is_err());
    let mut wrong = job.clone();
    wrong["settings"]["harp_mode"] = json!("direct");
    assert!(record.tag(wrong).is_err());
    let mut wrong = job;
    wrong["scene"]["frequencies_hz"] = json!([60e9]);
    assert!(record.tag(wrong).is_err());
}

fn state(root: &Path) -> State {
    let mut state = super::super::tests::lifecycle_fixture(root.to_path_buf());
    let config:super::super::Config=serde_json::from_value(json!({"port":18071,"static_root":root,
        "jobs_root":root,"defer_antenna_start":true,"worker":"unused-software-fixture","token_env":"TEST_UNUSED"})).unwrap();
    state.worker = super::super::worker_slot::Slot::new(&config);
    state
}
fn keyed(root: &Path, record: &Reservation, job_id: &str, origin: &str, request: &Value) {
    fs::create_dir_all(root.join("evaluation-requests")).unwrap();
    fs::write(root.join("evaluation-requests").join(format!("{}.json",record.client_request_id)),
        serde_json::to_vec(&json!({"schema":"metaclaw.antenna-evaluation-request/1","client_request_id":record.client_request_id,
            "job_id":job_id,"origin":origin,"profile":super::super::SCENE_MODES_PROFILE,"session":"","request":request})).unwrap()).unwrap();
}

#[test]
fn colliding_native_request_refuses_before_creating_family_marker() {
    for foreign_origin in [false, true] {
        let root = temporary();
        let family = family().unwrap();
        let record = reservation(&family);
        let mut other = record.request.clone();
        other["settings"]["duration_ns"] = json!(19.);
        keyed(
            &root,
            &record,
            &"1".repeat(32),
            if foreign_origin {
                "https://other.example"
            } else {
                &record.origin
            },
            &other,
        );
        let mut state = state(&root);
        assert!(state.metamaterial_family_api(&format!("{PREFIX}/evaluate"),true,
            json!({"client_request_id":record.client_request_id,"family_id":record.family_id,"candidate":baseline(&family)}),&record.origin).is_err());
        assert!(
            !Store::new(&root, None)
                .unwrap()
                .path(&record.client_request_id)
                .unwrap()
                .exists()
        );
        assert!(state.active.is_none());
        assert!(state.jobs.is_empty());
        fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn corrupt_stale_and_conflicting_records_preserve_valid_history_get_and_cancel_routing() {
    let root = temporary();
    let family = family().unwrap();
    let mut good = reservation(&family);
    good.client_request_id = "f".repeat(32);
    let store = Store::new(&root, None).unwrap();
    store.reserve(&good).unwrap();
    let corrupt_path = store.path(&"0".repeat(32)).unwrap();
    fs::write(&corrupt_path, b"").unwrap();
    let mut stale = good.clone();
    stale.client_request_id = "1".repeat(32);
    stale.request["settings"]["duration_ns"] = json!(19.);
    store.reserve(&stale).unwrap();
    let mut conflict = good.clone();
    conflict.client_request_id = "2".repeat(32);
    store.reserve(&conflict).unwrap();
    let mut differing = conflict.request.clone();
    differing["settings"]["duration_ns"] = json!(18.);
    keyed(
        &root,
        &conflict,
        &"a".repeat(32),
        &conflict.origin,
        &differing,
    );
    let job_id = "b".repeat(32);
    keyed(&root, &good, &job_id, &good.origin, &good.request);
    let job = json!({"id":job_id,"status":"queued","algorithm":"evaluate","scene":good.request["scene"],
        "solver":"harp_v1","settings":good.request["settings"],"requested_candidate":good.request["candidate"],
        "candidates":[],"best_candidate_id":null,"started_unix_ms":1000});
    let mut state = state(&root);
    state.jobs.insert(job_id.clone(), job);
    state.active = Some(job_id.clone());
    let history = state
        .metamaterial_family_api(&format!("{PREFIX}/jobs"), false, Value::Null, &good.origin)
        .unwrap();
    assert_eq!(history["jobs"].as_array().unwrap().len(), 1);
    assert_eq!(history["unavailable_entries"].as_array().unwrap().len(), 3);
    assert_eq!(history["jobs"][0]["id"], job_id);
    assert!(
        history["unavailable_entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["id"].is_null() && v["reason_code"] == "record_unreadable")
    );
    let reopened = state
        .metamaterial_family_api(
            &format!("{PREFIX}/jobs/{job_id}"),
            false,
            Value::Null,
            &good.origin,
        )
        .unwrap();
    assert_eq!(reopened["prepared_family_id"], good.family_id);
    // Software fixture has no running worker. Reaching this precise refusal
    // proves unrelated tombstones did not block the bound cancellation route.
    let error = state
        .metamaterial_family_api(
            &format!("{PREFIX}/jobs/{job_id}/cancel"),
            true,
            json!({}),
            &good.origin,
        )
        .unwrap_err()
        .to_string();
    assert!(error.contains("Numerical worker is not running"), "{error}");
    assert!(corrupt_path.exists());
    assert_eq!(fs::metadata(corrupt_path).unwrap().len(), 0);
    assert!(
        state
            .metamaterial_family_api(
                &format!("{PREFIX}/jobs/{job_id}/cancel"),
                true,
                json!({}),
                "https://other.example"
            )
            .is_err()
    );
    fs::remove_dir_all(root).unwrap();
}
