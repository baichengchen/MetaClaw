use metaclaw_studio::{antenna_fields as f, antenna_presets as p};
use serde_json::{Value, json};
fn fixture() -> (Value, Value) {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let observer = f::demo_observer(&w.scene).unwrap();
    let values = vec![vec![vec![json!([0.2, -0.1]); 3]; 6]; 49];
    let observations = json!({"schema":"metaclaw.antenna-field-observations/1","observer":observer,"values":values,"source_voltage_dft":[[1.,0.],[1.,0.],[1.,0.]],"source_valid":[true,true,true],"sample_count":32,"native_run_id":"contract-fixture-not-native","metadata":{"scope":"unit test only"}});
    let settings = json!({"field_observer":observer});
    let candidate = json!({"id":"initial","conductor_ids":[]});
    let job = json!({"status":"succeeded","id":"fixture-job","scene":w.scene,"settings":settings,"best_candidate_id":"initial","candidates":[{"candidate":candidate,"result":{"evidence":{"native_run_id":"contract-fixture-not-native"}}}]});
    let view = json!({"schema":"metaclaw.rust-scene-field-view/1","job_id":"fixture-job","scene_ref":{"id":w.scene["id"],"revision":0},"settings":settings,"candidate":candidate,"observations":observations,"fresh_solve_performed":false});
    (view, job)
}
#[test]
fn explicit_demo_sampling_preserves_complete_physics_and_rf_roster() {
    for (id, z) in [(p::METAMATERIAL, 0.008), (p::METARAYBAN, 0.004268)] {
        let mut w = p::seed(id).unwrap();
        let scene = w.scene.clone();
        let before = w.request().unwrap();
        let o = f::demo_observer(&scene).unwrap();
        assert_eq!(o["points"].as_array().unwrap().len(), 49);
        assert_eq!(o["points"][0]["position_m"][2], z);
        assert_eq!(o["components"], json!(f::COMPONENTS));
        w.settings["field_observer"] = o;
        w.request().unwrap();
        assert_eq!(w.scene, scene);
        assert_eq!(w.request().unwrap()["candidate"], before["candidate"]);
        assert_eq!(w.settings["duration_ns"], before["settings"]["duration_ns"]);
        w.settings["field_observer"]["frequencies_hz"] = json!([60e9]);
        assert!(w.request().is_err());
    }
}
#[test]
fn exact_owner_source_dimensions_and_pml_admission() {
    let (v, job) = fixture();
    f::validate_view(&v, &job).unwrap();
    for (pointer, value) in [
        ("/job_id", json!("old")),
        ("/candidate/id", json!("other")),
        ("/scene_ref/revision", json!(1)),
        ("/settings/field_observer/available_power_w", json!(2)),
        ("/observations/native_run_id", json!("wrong")),
        ("/observations/source_valid/1", json!(false)),
        ("/observations/source_voltage_dft/1", json!([0., 0.])),
        ("/observations/sample_count", json!(0)),
        ("/fresh_solve_performed", json!(true)),
        ("/observations/values/0/0", json!([[0., 0.]])),
    ] {
        let mut bad = v.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(f::validate_view(&bad, &job).is_err(), "{pointer}");
    }
    let mut observer = v["observations"]["observer"].clone();
    observer["points"][0]["position_m"][0] = job["scene"]["mesh"]["axes_m"]["x"][0].clone();
    assert!(f::validate_observer(&observer, &job["scene"]).is_err());
    let mut observer = v["observations"]["observer"].clone();
    observer["max_accumulator_bytes"] = json!(1);
    assert!(f::validate_observer(&observer, &job["scene"]).is_err());
    let csv = f::csv(&v["observations"]).unwrap();
    assert_eq!(csv.lines().count(), 883);
    assert!(csv.contains("contract-fixture-not-native"));
    let html = f::render(&v["observations"], 2);
    assert_eq!(html.matches("<circle ").count(), 98);
    assert!(html.contains("Recorded H point samples"));
}
#[test]
fn independent_automatic_field_counts_require_matching_frequency_coverage() {
    let (mut view, mut job) = fixture();
    job["settings"]["automatic_duration"] = json!({});
    view["settings"] = job["settings"].clone();
    let counts = json!([32, 40, 24]);
    view["observations"]["sample_count"] = counts.clone();
    view["observations"]["metadata"]["coverage"] = json!({
        "complete":true,"expected_samples_per_observation":counts,
        "samples_per_frequency":counts,"frequencies_hz":view["observations"]["observer"]["frequencies_hz"],
        "observed_min":24,"observed_max":40,
        "scope":"actual completed trajectory per observed frequency; unexecuted allocation excluded"});
    f::validate_view(&view, &job).unwrap();
    for (pointer, value) in [
        ("/observations/sample_count", json!([32, 40])),
        ("/observations/sample_count", json!([32, 40, 0])),
        ("/observations/sample_count", json!([32, 40, 24.5])),
        (
            "/observations/metadata/coverage/samples_per_frequency",
            json!([24, 40, 32]),
        ),
        (
            "/observations/metadata/coverage/frequencies_hz",
            json!([1e9, 7e9, 4e9]),
        ),
        ("/observations/metadata/coverage/observed_min", json!(32)),
        ("/observations/metadata/coverage/complete", json!(false)),
    ] {
        let mut bad = view.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        assert!(f::validate_view(&bad, &job).is_err(), "{pointer}");
    }
    job["settings"]
        .as_object_mut()
        .unwrap()
        .remove("automatic_duration");
    view["settings"] = job["settings"].clone();
    assert!(f::validate_view(&view, &job).is_err());
}
#[test]
fn target_sampling_is_explicit_and_missing_old_fields_cannot_be_promoted() {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let old = f::demo_observer(&w.scene).unwrap();
    let target = f::target_observer(&w.scene).unwrap();
    assert!(metaclaw_studio::model::same_data(
        &old["frequencies_hz"],
        &json!([1e9, 4e9, 7e9])
    ));
    assert_eq!(target["frequencies_hz"], json!([2.45e9, 5.5e9, 6.5e9]));
    for k in [
        "points",
        "components",
        "available_power_w",
        "source_floor_abs_v_s",
        "source_floor_relative",
        "max_accumulator_bytes",
    ] {
        assert_eq!(old[k], target[k]);
    }
    assert_eq!(w.scene["frequencies_hz"].as_array().unwrap().len(), 121);
    assert!(f::target_observer(&p::seed(p::METARAYBAN).unwrap().scene).is_err());
    let (mut v, job) = fixture();
    let missing = f::render_bound(&v["observations"], &job["scene"], "unit-candidate", 0);
    assert!(missing.contains("data-field-status=\"missing-target-samples\""));
    assert!(missing.contains("data-observer-complete-count=\"3\""));
    assert!(missing.contains("data-target-complete-count=\"0\""));
    v["observations"]["observer"] = target;
    let complete = f::render_bound(&v["observations"], &job["scene"], "unit-candidate", 1);
    assert!(complete.contains("data-field-status=\"valid\""));
    assert!(complete.contains("data-field-row-count=\"147\""));
    assert!(complete.contains("data-field-complete-count=\"3\""));
    assert_eq!(
        complete
            .matches("data-evidence-id=\"fe:unit-candidate:")
            .count(),
        49
    );
    assert_eq!(
        complete
            .matches("data-frequency-hz=\"5500000000.0\"")
            .count(),
        49
    );
}

#[test]
fn band_field_observers_are_complete_without_single_frequency_targets() {
    let (mut v, mut job) = fixture();
    job["scene"] = p::seed(p::METARAYBAN).unwrap().scene;
    v["observations"]["observer"] = f::demo_observer(&job["scene"]).unwrap();
    let html = f::render_bound(&v["observations"], &job["scene"], "initial", 1);
    for value in [
        "data-field-status=\"valid\"",
        "data-field-row-count=\"147\"",
        "data-observer-frequency-count=\"3\"",
        "data-observer-complete-count=\"3\"",
        "data-target-count=\"0\"",
        "data-target-coverage=\"not-applicable\"",
        "3/3 requested observer frequencies",
        "at each of 49 points",
    ] {
        assert!(html.contains(value), "{value}");
    }
    assert!(!html.contains("missing-target-samples"));
    assert!(!html.contains("0/0 target frequencies"));
    assert_eq!(html.matches("data-evidence-id=\"fe:initial:").count(), 49);
}

#[test]
fn observer_display_refuses_missing_series_components_and_source() {
    let (mut v, job) = fixture();
    v["observations"]["observer"] = f::target_observer(&job["scene"]).unwrap();
    let original = v["observations"].clone();
    for (pointer, value) in [
        ("/values/0/0", json!([[1., 0.], [1., 0.]])),
        ("/source_voltage_dft", json!([[1., 0.], [1., 0.]])),
        ("/source_valid/1", json!(false)),
        ("/source_voltage_dft/1", json!([0., 0.])),
    ] {
        let mut bad = original.clone();
        *bad.pointer_mut(pointer).unwrap() = value;
        let html = f::render_bound(&bad, &job["scene"], "initial", 0);
        assert!(html.contains("data-field-status=\"invalid-observations\""));
        assert!(!html.contains("<svg"));
    }
    let mut partial = original;
    partial["observer"]["components"]
        .as_array_mut()
        .unwrap()
        .pop();
    for row in partial["values"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    let html = f::render_bound(&partial, &job["scene"], "initial", 0);
    assert!(html.contains("data-field-status=\"missing-components\""));
    assert!(html.contains("data-observer-complete-count=\"0\""));
    assert!(!html.contains("data-field-status=\"valid\""));
}

/// Rendering retained results is not native execution or a fresh solve.
#[test]
#[ignore = "requires the explicitly supplied retained installed native02 directory"]
fn retained_native_antenna_field_rendering_preserves_sample_ownership() {
    let root = std::path::PathBuf::from(std::env::var("METACLAW_FIELD_RENDER_FIXTURES").unwrap());
    let output = std::path::PathBuf::from(std::env::var("METACLAW_FIELD_RENDER_OUTPUT").unwrap());
    std::fs::create_dir(&output).unwrap();
    for (name, targets) in [("c000000", 3), ("c000001", 3), ("MRB", 0)] {
        let job: Value =
            serde_json::from_slice(&std::fs::read(root.join(name).join("JOB.json")).unwrap())
                .unwrap();
        let fields: Value =
            serde_json::from_slice(&std::fs::read(root.join(name).join("FIELDS.json")).unwrap())
                .unwrap();
        f::validate_view(&fields, &job).unwrap();
        let observations = &fields["observations"];
        let frozen = observations.clone();
        let native = observations["native_run_id"].as_str().unwrap();
        let candidate = fields["candidate"]["id"].as_str().unwrap();
        for selected in 0..3 {
            let html = f::render_bound(observations, &job["scene"], candidate, selected);
            for attr in [
                "data-field-status=\"valid\"".to_string(),
                "data-field-row-count=\"147\"".to_string(),
                "data-observer-complete-count=\"3\"".to_string(),
                format!("data-target-count=\"{targets}\""),
                format!("data-target-complete-count=\"{targets}\""),
                format!("data-native-run-id=\"{native}\""),
                format!("data-candidate-id=\"{candidate}\""),
            ] {
                assert!(html.contains(&attr), "{name}: {attr}");
            }
            assert_eq!(html.matches("data-evidence-id=").count(), 49);
            assert_eq!(
                html.matches(&format!("data-native-run-id=\"{native}\""))
                    .count(),
                50
            );
            assert_eq!(html.matches("<circle ").count(), 98);
            std::fs::write(output.join(format!("{name}-{selected}.html")), html).unwrap();
        }
        assert_eq!(*observations, frozen);
    }
}
