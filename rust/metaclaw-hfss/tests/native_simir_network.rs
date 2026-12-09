//! Original procedural output lowering; synthetic/no vendor execution.
use metaclaw_hfss::{
    HfssClient,
    native::{self, extract, scene, session, simir_network},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};
struct Fixture(PathBuf);
static FIXTURE_SEQUENCE: AtomicU64 = AtomicU64::new(0);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "hfss-simir-network-{}-{}-{}",
                std::process::id(),
                FIXTURE_SEQUENCE.fetch_add(1, Ordering::Relaxed),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn preparation(&self, file: &str) -> scene::Preparation {
        let simir: Value = serde_json::from_slice(
            &fs::read(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/fixtures")
                    .join(file),
            )
            .unwrap(),
        )
        .unwrap();
        scene::Preparation {
            schema: scene::SCHEMA.into(),
            run_root: self.0.join("native"),
            project_name: "RetainedCopy".into(),
            design_name: "Design1".into(),
            simir,
        }
    }
    fn request(&self) -> simir_network::Request {
        fs::write(
            self.0.join("simir.json"),
            serde_json::to_vec(&self.preparation("microstrip_scene.json").simir).unwrap(),
        )
        .unwrap();
        simir_network::Request {
            simir_file: self.0.join("simir.json"),
            run_root: self.0.join("native"),
            source_project: self.0.join("original.aedt"),
            design_name: "Design1".into(),
            original_solve_id: "prior-solve1".into(),
            output_index: 0,
            output_scope: "network_only".into(),
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
#[test]
fn original_eight_family_output_specs_and_sources_are_preserved() {
    let f = Fixture::new();
    let original: Value =
        serde_json::from_str(include_str!("fixtures/simir_network_original.json")).unwrap();
    assert_eq!(original["cases"].as_array().unwrap().len(), 8);
    for row in original["cases"].as_array().unwrap() {
        let prep = f.preparation(row["fixture"].as_str().unwrap());
        let r = simir_network::from_scene(
            &prep,
            "prior1",
            row["output_index"].as_u64().unwrap() as usize,
        )
        .unwrap();
        assert_eq!(json!(r.setup_name), row["setup"]);
        assert_eq!(json!(r.output_file), row["output_file"]);
        assert_eq!(json!(r.sweep_name), row["original_spec"]["sweep"]);
        assert_eq!(
            r.port_names.len(),
            row["original_spec"]["port_count"].as_u64().unwrap() as usize
        );
        assert_eq!(json!(r.port_names), row["source_ids"]);
        assert_eq!(
            json!(r.sources.iter().map(|s| s.power_w).collect::<Vec<_>>()),
            row["source_power_w"]
        );
        assert_eq!(
            json!(r.sources.iter().map(|s| s.phase_deg).collect::<Vec<_>>()),
            row["source_phase_deg"]
        );
        assert_eq!(r.include_port_post_processing, Some(false));
        let sw = &prep.simir["studies"][0]["sweeps"][0];
        assert_eq!(
            r.frequencies_hz.len(),
            sw["points"].as_u64().unwrap() as usize
        );
        assert_eq!(
            r.frequencies_hz[0],
            sw["start"]["value"].as_f64().unwrap() * 1e9
        );
        assert_eq!(
            *r.frequencies_hz.last().unwrap(),
            sw["stop"]["value"].as_f64().unwrap() * 1e9
        );
        simir_network::verify_request(&prep, &r).unwrap();
    }
}
#[test]
fn selected_source_and_network_scope_are_retained_in_canonical_extract() {
    let f = Fixture::new();
    let r = f.request();
    let x = r.lower().unwrap();
    assert_eq!(x.schema, extract::NETWORK_SCHEMA);
    assert!(x.inspection.detailed_readback);
    assert!(x.inspection.saved_outputs.is_none());
    assert_eq!(
        x.inspection.expected_scene.as_ref().unwrap(),
        &f.preparation("microstrip_scene.json").simir
    );
    assert_eq!(
        x.inspection.expected_scene.as_ref().unwrap()["studies"][0]["outputs"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    native::extract::require_scope(&native::Request::Extract(Box::new(x.clone())), true).unwrap();
    assert!(native::extract::require_scope(&native::Request::Extract(Box::new(x)), false).is_err());
}
#[test]
fn changes_to_requested_frequency_port_source_output_and_variations_refuse() {
    let f = Fixture::new();
    let r = f.request();
    let base = r.lower().unwrap();
    for mutate in 0..7 {
        let mut x = base.clone();
        let n = x.inspection.network_outputs.as_mut().unwrap();
        match mutate {
            0 => n.frequencies_hz = vec![60e9],
            1 => n.port_names.reverse(),
            2 => n.sources[0].power_w = 2.,
            3 => n.output_file = "different.s2p".into(),
            4 => n.sweep_name = "Other".into(),
            5 => n.include_port_post_processing = Some(true),
            _ => n
                .nominal_variations
                .push(native::network_export::Variation {
                    name: "length".into(),
                    value: "1mm".into(),
                }),
        };
        assert!(x.validate().is_err(), "mutation {mutate}");
    }
    for index in [1, usize::MAX] {
        let mut bad = r.clone();
        bad.output_index = index;
        assert!(bad.lower().is_err());
    }
    let mut bad = r;
    bad.output_scope = "complete".into();
    assert!(bad.lower().is_err());
}
#[test]
fn floquet_and_unknown_output_settings_refuse_before_native_dispatch() {
    let f = Fixture::new();
    let p = f.preparation("ceramic_post_scene.json");
    assert!(simir_network::from_scene(&p, "p1", 0).is_err());
    let mut p = f.preparation("microstrip_scene.json");
    p.simir["studies"][0]["outputs"][0]["properties"]["renormalize"] = json!(true);
    assert!(simir_network::from_scene(&p, "p1", 0).is_err());
}
#[test]
fn shared_client_refuses_unpermitted_original_input_without_operation_reservation() {
    let f = Fixture::new();
    let request = f.request();
    let mut client = HfssClient::open_native(session::Config {
        native_worker: std::env::current_exe().unwrap(),
        session_root: f.0.join("session"),
    })
    .unwrap();
    assert!(
        client
            .start(
                "refused",
                session::SavedOperation::ExtractSimirNetwork { request },
                false
            )
            .is_err()
    );
    assert!(!f.0.join("native").exists());
    assert!(!f.0.join("session/operations/refused").exists());
    assert!(client.close().unwrap().cleanup_verified);
}
