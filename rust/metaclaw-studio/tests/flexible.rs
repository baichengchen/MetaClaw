use flexible::{Model, frame, project, scene};
use metaclaw_studio::flexible;
use serde_json::{Value, json};
#[test]
fn physical_lowering_refuses_substitution_and_has_original_playback() {
    let printed = project(Model::Printed);
    let scene = scene::harp_scene(&printed, 15).unwrap();
    assert_eq!(scene["ports"][0]["reference_ohm"], 50);
    assert_eq!(scene["excitations"][0]["amplitude_v"], 20);
    // HARP-027 (owner decision 2026-11-29): seven boundary cells on the
    // unchanged 64 x 32 x 32 grid; the exterior rule admits it
    // (metaclaw-harp tests/harp027_preset_exterior.rs).
    assert_eq!(scene["mesh"]["pml_cells"], 7);
    assert_eq!(
        ["x", "y", "z"].map(|axis| scene["mesh"]["axes_m"][axis].as_array().unwrap().len() - 1),
        [64, 32, 32]
    );
    assert_eq!(
        scene["conductors"][0]["bounds_m"][4],
        scene["conductors"][0]["bounds_m"][5]
    );
    for state in 0..31 {
        if state != 15 {
            assert!(scene::harp_scene(&printed, state).is_err());
        }
        assert!(scene::harp_scene(&project(Model::Wire), state).is_err());
    }
    let playback = flexible::playback();
    assert_eq!(playback.len(), 61);
    assert_eq!(
        (playback[0], playback[15], playback[45], playback[60]),
        (15, 30, 0, 15)
    );
    let mut bad = printed.clone();
    bad["epsilon_r"] = json!(2.3);
    assert!(flexible::validate_project(&bad).is_err());
    if let Ok(out) = std::env::var("FLEXIBLE_TEST_OUTPUT") {
        std::fs::create_dir_all(&out).unwrap();
        std::fs::write(
            format!("{out}/scene.json"),
            serde_json::to_vec_pretty(&scene).unwrap(),
        )
        .unwrap();
    }
}
#[test]
#[ignore = "Reads explicitly selected retained native artifacts; no solver execution"]
fn actual_retained_frames_and_corrupt_owners() {
    let paths = std::env::var_os("FLEXIBLE_FRAME_INPUTS").expect("Retained native paths required");
    let mut records = Vec::new();
    for path in std::env::split_paths(&paths) {
        let value: Value =
            serde_yaml_ng::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let state = value["state_index"].as_u64().unwrap() as usize;
        let decoded = frame::admit(&value, &value["project"], state, None)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(decoded.valid.len(), 16641);
        assert_eq!(decoded.e.len(), 99846);
        assert_eq!(decoded.h.len(), 99846);
        for key in [
            "solution_id",
            "geometry_solution_id",
            "field_solution_id",
            "run_id",
        ] {
            let mut bad = value.clone();
            bad[key] = json!("mismatched");
            assert!(
                frame::admit(&bad, &value["project"], state, None).is_err(),
                "{key}"
            );
        }
        let mut bad = value.clone();
        bad["port"]["voltage_peak_v"][0] = json!(1234);
        assert!(frame::admit(&bad, &value["project"], state, None).is_err());
        bad = value.clone();
        bad["field_scale_v_per_m"] = json!(123456);
        assert!(frame::admit(&bad, &value["project"], state, None).is_err());
        let mut samples = Vec::new();
        for field in ["e", "h"] {
            for (phase, instantaneous) in [(0., false), (60., true), (180., true)] {
                for (x, z) in [(0, 0), (33, 31), (64, 64), (100, 115)] {
                    let display = flexible::Display {
                        field: field.into(),
                        phase,
                        instantaneous,
                        ..Default::default()
                    };
                    samples
                        .push(flexible::samples::field(&value, &decoded, x, z, &display).unwrap());
                }
            }
        }
        let mut currents = serde_json::Map::new();
        for layer in ["conductor", "electric", "magnetic"] {
            if value["project"]["model"] == "wire" && layer != "conductor" {
                continue;
            }
            let c = flexible::samples::currents(&value, &decoded, layer).unwrap();
            let rms = c.magnitudes(0., false);
            let inst = c.magnitudes(60., true);
            let indices: Vec<usize> = (0..17).map(|i| i * (c.mask.len() - 1) / 16).collect();
            currents.insert(layer.into(),json!({"indices":indices,"components":c.components,"units":c.units,"rms_max":rms.iter().copied().fold(0.0_f64,f64::max),"rms":indices.iter().map(|i|rms[*i]).collect::<Vec<_>>(),"instantaneous":indices.iter().map(|i|inst[*i]).collect::<Vec<_>>()}));
        }
        records.push(json!({"path":path,"model":value["project"]["model"],"state":state,"run_id":value["run_id"],"solution_id":value["solution_id"],"status":value["status"],"vertices":decoded.vertices.len()/3,"native_jobs":0,"samples":samples,"currents":currents}));
    }
    let out = std::env::var("FLEXIBLE_TEST_OUTPUT").unwrap();
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(
        format!("{out}/RETAINED.json"),
        serde_json::to_vec_pretty(&records).unwrap(),
    )
    .unwrap();
}
#[test]
fn independent_model_display_state_and_missing_results_are_preserved() {
    let mut s = flexible::Session::default();
    s.printed.display.position = 22;
    s.wire.display.position = 38;
    s.solver = "native".into();
    let before = s.persist().unwrap();
    let mut bad = json!({"schema":"metaclaw.flexible-project-file/1","project":project(Model::Printed),"frames":[]});
    assert!(s.open(bad.clone()).is_err());
    assert_eq!(s.persist().unwrap(), before);
    let restored = flexible::Session::restore(&s.metadata().unwrap()).unwrap();
    assert_eq!(restored.printed.display.position, 22);
    assert_eq!(restored.wire.display.position, 38);
    bad["project"] = project(Model::Wire);
    assert!(s.open(bad).is_err());
    let html = flexible::view::render(&s, "", "", false, false);
    assert!(!html.contains("type=\"file\""));
    // TEST-016: the legacy unavailable notice was a copy defect (see
    // flexible-native-browser.mjs); without a catalog the native reason asks for an admission check.
    assert!(!html.contains("integral-equation job and frequency-sweep backend is unavailable"));
    assert!(html.contains("Check the native runtime to read its physical model admission."));
    assert!(html.contains("geometry, material and source parameters below are fixed"));
}
