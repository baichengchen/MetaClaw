use super::*;
fn job() -> Value {
    let r = json!({"project":contract::project(contract::Model::Wire),"state_index":15,"frequencies_hz":[1e9,2.4e9,4e9],"operation":"sweep"});
    let mut j = json!({"run_id":"aaaaaaaaaaaa","operation":"sweep","project":r["project"],"status":"queued","phase":"queued","worker_active":false,"qualified":false,"solver_progress":null});
    initialize(&mut j, &r).unwrap();
    j
}
fn sample_at(j: &Value, index: usize) -> Value {
    // A passive50-ohm algebra fixture, never represented as a native solve.
    let raw = json!({"voltage_v":[10.,0.],"current_a":[0.2,0.],"z_in_ohm":[50.,0.],"s11":[0.,0.],"accepted_power_w":1.,"true_relative_residual":1e-14,"diagnostics":{"frequency_hz":j["frequencies_hz"][index],"curvature_m_inv":0.,"postprocessing":"port_only","fields_computed":false,"radiation_computed":false}});
    sample(j, index, &raw, 0.01).unwrap()
}
#[test]
fn sweep_request_keeps_original_fixed_project_and_separate_frequency_axis() {
    let j = job();
    let mut b = physical(&j);
    b["client_request_id"] = json!("a".repeat(32));
    request(&b).unwrap();
    for f in [
        json!([2e9]),
        json!([1e9, 1e9]),
        json!([1e9, 4e9 + 1.]),
        json!([2e9, 1e9]),
    ] {
        let mut bad = b.clone();
        bad["frequencies_hz"] = f;
        assert!(request(&bad).is_err());
    }
    b["project"]["frequency_hz"] = json!(1e9);
    assert!(request(&b).is_err());
}
#[test]
fn sweep_sample_checks_exact_policy_power_and_original_normalization() {
    let j = job();
    let s = sample_at(&j, 0);
    validate_sample(&s, &physical(&j), 0).unwrap();
    for (key, v) in [
        ("accepted_power_w", json!(0.5)),
        ("true_relative_residual", json!(1e-7)),
        ("voltage_v", json!([5., 0.])),
        ("s11_db", json!(0.)),
        ("point_index", json!(1)),
        ("status", json!("qualified")),
    ] {
        let mut x = s.clone();
        x[key] = v;
        assert!(validate_sample(&x, &physical(&j), 0).is_err(), "{key}");
    }
    let mut x = s;
    x["solver_policy"]["parameters"]["max_step_m"] = json!(0.001);
    assert!(validate_sample(&x, &physical(&j), 0).is_err());
}
#[test]
fn sweep_durable_prefix_recovers_before_status_and_rejects_gap_or_changed_source() {
    let root = std::env::temp_dir().join(format!("metaclaw-sweep-{}", id(12).unwrap()));
    std::fs::create_dir(&root).unwrap();
    let mut j = job();
    let a = point(&j, &sample_at(&j, 0), "aaaaaaaaaaaa");
    store::save(&root.join("point-00.json"), &a, false).unwrap();
    assert_eq!(durable_points(&root, &j).unwrap().len(), 1);
    absorb(&mut j, &a, 0).unwrap();
    validate_job(&j).unwrap();
    let c = point(&j, &sample_at(&j, 2), "aaaaaaaaaaaa");
    store::save(&root.join("point-02.json"), &c, false).unwrap();
    assert!(durable_points(&root, &j).is_err());
    std::fs::remove_file(root.join("point-02.json")).unwrap();
    let mut changed = a.clone();
    changed["numerical_source_run_id"] = json!("bbbbbbbbbbbb");
    store::save(&root.join("point-00.json"), &changed, true).unwrap();
    assert!(durable_points(&root, &j).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
#[test]
fn sweep_summary_uses_only_solved_points_and_not_complete_until_roster_full() {
    let mut j = job();
    for n in 0..3 {
        let p = point(&j, &sample_at(&j, n), "aaaaaaaaaaaa");
        absorb(&mut j, &p, n).unwrap();
        validate_job(&j).unwrap();
        assert_eq!(j["summary"]["complete"], n == 2);
    }
    assert_eq!(j["summary"]["sample_count"], 3);
    assert_eq!(
        j["summary"]["reactance_zero_crossings"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    j["samples"][1]["sample_id"] = j["samples"][0]["sample_id"].clone();
    assert!(validate_job(&j).is_err());
}
#[test]
#[ignore = "requires exact retained native raw directory and new output; zero solves"]
fn retained_native_sweep_protocol_replay() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_SWEEP_REPLAY_INPUT").unwrap());
    let out = std::path::PathBuf::from(std::env::var("METACLAW_SWEEP_REPLAY_OUTPUT").unwrap());
    assert!(root.is_absolute() && out.is_absolute());
    std::fs::create_dir(&out).unwrap();
    let mut j = job();
    j["created_at"] = json!("2026-10-14T02:55:10.000Z");
    j["updated_at"] = j["created_at"].clone();
    j["error"] = Value::Null;
    j["resumed_from_run_id"] = Value::Null;
    for index in 0..3 {
        let raw = store::json(&root.join(format!("rust-{index}.json")), store::SMALL).unwrap();
        let sample = sample(
            &j,
            index,
            &raw,
            raw["diagnostics"]["total_s"].as_f64().unwrap(),
        )
        .unwrap();
        let point = point(&j, &sample, "aaaaaaaaaaaa");
        store::save(&out.join(format!("point-{index:02}.json")), &point, false).unwrap();
        absorb(&mut j, &point, index).unwrap();
    }
    j["status"] = json!("success");
    j["phase"] = json!("complete");
    validate_job(&j).unwrap();
    store::save(&out.join("SWEEP.json"), &j, false).unwrap();
}
#[test]
fn complete_prefix_uses_sweep_limit_while_fixed_input_keeps_original_bound() {
    let out = std::env::temp_dir().join(format!("metaclaw-sweep-prefix-{}", id(12).unwrap()));
    std::fs::create_dir(&out).unwrap();
    let mut j = job();
    j["frequencies_hz"] = json!((0..41).map(|i| 1e9 + i as f64 * 75e6).collect::<Vec<_>>());
    j["summary"] = summary(&[], 41);
    for index in 0..41 {
        let mut s = sample_at(&j, index);
        s["diagnostics"]["retained_detail"] = json!("x".repeat(4096));
        let p = point(&j, &s, "aaaaaaaaaaaa");
        absorb(&mut j, &p, index).unwrap();
    }
    j["status"] = json!("success");
    j["phase"] = json!("complete");
    validate_job(&j).unwrap();
    let path = out.join("input.json");
    let mut input = json!({"schema":"metaclaw.flexible-worker-input/1","job":j});
    store::save(&path, &input, false).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() > store::SMALL);
    assert_eq!(store::input(&path).unwrap(), input);
    input["job"]["operation"] = json!("flat");
    store::save(&path, &input, true).unwrap();
    assert!(store::input(&path).is_err());
    std::fs::remove_dir_all(out).unwrap();
}
