//! Retained historical readback values plus explicitly synthetic current-route metadata.
//! No vendor launches; native14's Hybrid solution is deliberately rejected.
use metaclaw_hfss::{
    HfssClient,
    native::{self, patch, retained, session},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
const RAW: &str = include_str!("fixtures/patch_native14_selected_settings.txt");
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "patch_read_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn input(&self) -> retained::Inspection {
        retained::Inspection {
            schema: retained::SCHEMA.into(),
            run_root: self.0.join("copy"),
            source_project: self.0.join("source.aedt"),
            design_name: "HFSSDesign1".into(),
            expected_solution_type: native::V242_MODAL_SOLUTION.into(),
            expected_units: "mm".into(),
            detailed_readback: true,
            saved_outputs: None,
            network_outputs: None,
            grid_outputs: None,
            far_field_outputs: None,
            power_outputs: None,
            canonical_outputs: None,
            expected_scene: Some(
                serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap(),
            ),
        }
    }
    fn prepare(&self) -> (retained::Inspection, Value) {
        let input = self.input();
        let p = input.patch_preparation().unwrap();
        fs::create_dir(&input.run_root).unwrap();
        // This replacement is a software fixture, not a corrected native HFSS project.
        let synthetic = RAW.replace("HFSS Hybrid Modal Network", native::V242_MODAL_SOLUTION);
        fs::write(&input.source_project, &synthetic).unwrap();
        fs::write(input.copy_path(), synthetic).unwrap();
        let data: Value = serde_json::from_str(include_str!(
            "fixtures/patch_native14_selected_readback.json"
        ))
        .unwrap();
        assert_eq!(data["provenance"]["complete_standard_modal_gate"], false);
        let mut e = data["observed"].clone();
        e["synthetic_current_route_metadata"] = json!(true);
        e["read_only"] = json!(true);
        e["project"] = json!(p.project_path());
        e["solution_type"] = json!(native::V242_MODAL_SOLUTION);
        e["units"] = json!("mm");
        e["plan"] = json!(p.plan().unwrap());
        e["source_after"] = e["source"].clone();
        e["boundaries"] = json!(["open_radiation", "Radiation"]);
        e["excitations"] = json!(["P1:1", "Lumped Port"]);
        e["construction_calls"] = json!(0);
        e["analyze_calls"] = json!(0);
        e["native_solid_roster"] = json!(
            e["objects"]
                .as_array()
                .unwrap()
                .iter()
                .map(|o| o["name"].clone())
                .collect::<Vec<_>>()
        );
        e["native_sheet_roster"] = json!(["port_aperture"]);
        e["extra_geometry"] = json!({"Lines":[],"Unclassified":[]});
        e["native_solve_executed"] = json!(false);
        (input, e)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let p = self.0.canonicalize().unwrap();
            assert!(
                p.starts_with(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                        .join("../../tmp")
                        .canonicalize()
                        .unwrap()
                )
            );
            fs::remove_dir_all(p).unwrap();
        }
    }
}
#[test]
fn historical_hybrid_family_is_not_alias_and_saved_flags_are_scoped() {
    assert!(patch::readback::verify_saved_scope(RAW, "HFSSDesign1").is_err());
    let saved = RAW.replace("HFSS Hybrid Modal Network", native::V242_MODAL_SOLUTION);
    patch::readback::verify_saved_scope(&saved, "HFSSDesign1").unwrap();
    for (from, to) in [
        ("MinimumPasses=5", "MinimumPasses=4"),
        ("SaveRadFields=true", "SaveRadFields=false"),
        ("UseIntLine=true", "UseIntLine=false"),
        ("DoDeembed=false", "DoDeembed=true"),
    ] {
        let changed = saved.replace(from, to) + "\n" + from + "\n";
        assert!(patch::readback::verify_saved_scope(&changed, "HFSSDesign1").is_err());
    }
    assert!(patch::readback::verify_saved_scope(&saved, "OtherDesign").is_err());
    assert!(patch::readback::verify_saved_scope(&(saved.clone() + &saved), "HFSSDesign1").is_err());
}
#[test]
fn complete_selected_historical_values_are_rechecked_under_synthetic_current_scope() {
    let f = Fixture::new();
    let (i, e) = f.prepare();
    let p = i.patch_preparation().unwrap();
    patch::readback::verify_recorded(&p, &e).unwrap();
    assert!(i.scene_preparation().is_none() && i.rfic_preparation().is_none());
    i.validate().unwrap();
    for change in 0..16 {
        let mut bad = e.clone();
        match change {
            0 => bad["solution_type"] = json!("HFSS Hybrid Modal Network"),
            1 => bad["source_after"]["phases"] = json!(["10deg"]),
            2 => bad["copper_unions"][1]["members"][0] = json!("different"),
            3 => bad["copper_unions"][1]["native_volume_mm3"] = json!(0.1),
            4 => bad["copper_unions"][1]["native_face_areas_mm2"][0] = json!(0.),
            5 => bad["objects"][0]["material"] = json!("pec"),
            6 => bad["objects"][1]["native_bounds"][0] = json!(999.),
            7 => bad["boundary_assignments"][0]["native_assignment"] = json!([9999]),
            8 => bad["port_sheet_edge_ids"] = json!([9999]),
            9 => bad["ordered_port_endpoints"][0]["native_midpoint_mm"][2] = json!(0.1),
            10 => bad["excitations"] = json!(["P1:2", "Lumped Port"]),
            11 => bad["construction_calls"] = json!(1),
            12 => bad["detailed_readback"]["materials"] = json!({}),
            13 => bad["native_solid_roster"] = json!(["Extra"]),
            14 => bad["native_sheet_roster"] = json!(["port_aperture", "Extra"]),
            _ => bad["extra_geometry"]["Lines"] = json!(["unaccounted"]),
        }
        assert!(
            patch::readback::verify_recorded(&p, &bad).is_err(),
            "change {change}"
        );
    }
}
#[test]
fn source_copy_and_full_recorded_patch_readback_bind_expected_scene() {
    let f = Fixture::new();
    let (i, e) = f.prepare();
    let native = json!({"readback":{"source_project":i.source_project,"copy_project":i.copy_path(),"source_byte_identical_after_readback":true,"construction_calls":0,"scene_readback":e}});
    i.verify_saved_scene(&native).unwrap();
    let mut bad = native.clone();
    bad["readback"]["scene_readback"]["copper_unions"] = json!([]);
    assert!(i.verify_saved_scene(&bad).is_err());
    fs::write(&i.source_project, "changed").unwrap();
    assert!(i.verify_saved_scene(&native).is_err());
}
#[test]
fn saved_patch_plan_real_worker_and_permission_gate_preserve_scope() {
    let f = Fixture::new();
    let i = f.input();
    let payload = f.0.join("inspection.json");
    fs::write(&payload, serde_json::to_vec(&i).unwrap()).unwrap();
    let mut client = HfssClient::open_native(session::Config {
        native_worker: env!("CARGO_BIN_EXE_metaclaw-hfss-native").into(),
        session_root: f.0.join("session"),
    })
    .unwrap();
    let out = client
        .execute(
            "plan",
            session::SavedOperation::Plan {
                payload_file: payload.clone(),
            },
            false,
        )
        .unwrap();
    assert!(out.receipt.succeeded);
    assert!(!out.receipt.native_analysis_requested);
    assert!(
        client
            .execute(
                "inspect",
                session::SavedOperation::Inspect {
                    payload_file: payload
                },
                false
            )
            .is_err()
    );
    assert!(!i.run_root.exists());
    assert!(client.close().unwrap().cleanup_verified);
    let mut bad = i.clone();
    bad.detailed_readback = false;
    assert!(bad.validate().is_err());
    let mut bad = i.clone();
    bad.expected_units = "meter".into();
    assert!(bad.validate().is_err());
    let mut bad = i.clone();
    bad.expected_scene.as_mut().unwrap()["metadata"]["canonical_design"]["request"]["candidate"]
        ["id"] = json!("Other");
    assert!(bad.validate().is_err());
    let mut mixed = serde_json::to_value(i).unwrap();
    mixed["network_outputs"] = json!({"unexpected":true});
    assert!(serde_json::from_value::<retained::Inspection>(mixed).is_err());
}
