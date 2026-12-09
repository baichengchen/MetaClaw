//! Actual shared Prepare/Plan caller and strict model-only scope. No AEDT launch.
use metaclaw_hfss::{
    HfssClient,
    native::{
        generic_scene,
        session::{self, SavedOperation},
    },
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "h38_{}_{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn preparation(&self) -> generic_scene::Preparation {
        generic_scene::Preparation {
            schema: generic_scene::SCHEMA.into(),
            run_root: self.0.join("model"),
            project_name: "PrimitiveModel".into(),
            design_name: "Design1".into(),
            simir: source(),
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
fn source() -> Value {
    let em = |sigma: f64| json!({"relative_permittivity":{"kind":"constant","value":2.57,"unit":"1"},"relative_permeability":{"kind":"constant","value":1.,"unit":"1"},"conductivity":{"kind":"constant","value":sigma,"unit":"S/m"},"loss_tangent":{"kind":"constant","value":0.015,"unit":"1"}});
    json!({"units":{"length":"mm"},"parameters":[{"id":"Width","dimension":"length","unit":"mm","value":4.,"backend_names":{"hfss":"W"}}],"studies":[],"boundaries":[],"excitations":[],"mesh":[],"relations":[],"frames":[{"id":"world","parent":null,"transform":{"translation":[0,0,0],"scale":[1,1,1],"rotation":{"kind":"euler_xyz","value":[0,0,0]}}}],"materials":[{"id":"finite_copper","backend_names":{"hfss":"FiniteCopper"},"domains":{"em":em(58e6)}},{"id":"lossy_dielectric","backend_names":{"hfss":"LossyDielectric"},"domains":{"em":em(0.)}}],"nodes":[{"id":"CopperBall","frame":"world","geometry":{"kind":"sphere","parameters":{"radius":1}},"material_slots":[{"slot":"body","material_id":"finite_copper"}]},{"id":"DielectricBox","frame":"world","geometry":{"kind":"box","parameters":{"size":[{"parameter_id":"Width"},2,3]}},"material_slots":[{"slot":"body","material_id":"lossy_dielectric"}]}]})
}
#[test]
fn original_finite_materials_and_parameters_are_not_replaced() {
    let f = Fixture::new();
    let p = f.preparation();
    let plan = p.plan().unwrap();
    assert_eq!(plan.materials[0].conductivity_s_m, 58e6);
    assert!(!plan.bindings[0].solve_inside);
    assert!(plan.bindings[1].solve_inside);
    assert_eq!(plan.geometry.parameters[0].expression, "4mm");
    assert_eq!(plan.geometry.nodes[0].primitive.kind(), "sphere");
    let value = serde_json::to_value(p).unwrap();
    let round: metaclaw_hfss::native::Request = serde_json::from_value(value).unwrap();
    assert!(matches!(
        round,
        metaclaw_hfss::native::Request::GenericModel(_)
    ));
}
#[test]
fn partial_physics_or_unbound_material_cannot_be_hidden_in_model_preparation() {
    let f = Fixture::new();
    let p = f.preparation();
    for field in ["studies", "excitations", "boundaries", "mesh", "relations"] {
        let mut changed = p.clone();
        changed.simir[field] = json!([{"id":"requested"}]);
        assert!(changed.plan().is_err(), "{field}");
    }
    let mut changed = p.clone();
    changed.simir["materials"][0]["backend_names"]["hfss"] = json!("pec");
    assert!(changed.plan().is_err());
    let mut changed = p.clone();
    changed.simir["nodes"][0]["material_slots"] = json!([]);
    assert!(changed.plan().is_err());
    let mut changed = p;
    changed.simir["materials"][0]["domains"]["em"]["conductivity"]["unit"] = json!("S/mm");
    assert!(changed.plan().is_err());
}
#[test]
fn actual_shared_client_plan_and_prepare_refusal_preserve_source_without_vendor() {
    let f = Fixture::new();
    let p = f.preparation();
    let path = f.0.join("input.json");
    fs::write(&path, serde_json::to_vec(&p).unwrap()).unwrap();
    let config = session::Config {
        native_worker: PathBuf::from(env!("CARGO_BIN_EXE_metaclaw-hfss-native")),
        session_root: f.0.join("session"),
    };
    let mut c = HfssClient::open_native(config.clone()).unwrap();
    let op = SavedOperation::Plan {
        payload_file: path.clone(),
    };
    let out = c.execute("generic-model", op.clone(), false).unwrap();
    assert!(!out.replayed);
    let value = serde_json::to_value(&out).unwrap();
    let native = &value["receipt"]["reply"]["payload"]["native_worker_result"];
    assert_eq!(native["vendor_launched"], false);
    assert_eq!(native["geometry_only"], true);
    assert_eq!(native["complete_physical_outputs"], false);
    assert_eq!(native["plan"]["geometry"]["source_simir"], p.simir);
    assert!(
        c.execute(
            "prepare-not-authorized",
            SavedOperation::Prepare {
                payload_file: path.clone()
            },
            false
        )
        .is_err()
    );
    assert!(!p.run_root.exists());
    assert!(c.close().unwrap().cleanup_verified);
    let mut resumed = HfssClient::resume_native(config).unwrap();
    assert!(
        resumed
            .execute("generic-model", op, false)
            .unwrap()
            .replayed
    );
    assert!(resumed.close().unwrap().cleanup_verified);
}
