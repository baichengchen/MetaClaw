use metaclaw_studio::{model::Workspace, objects};
use serde_json::json;

fn material(id: &str) -> serde_json::Value {
    json!({"id":id,"epsilon_r":1.,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":58e6}})
}

#[test]
fn create_duplicate_remove_is_atomic_and_persistent() {
    let mut w = Workspace::default();
    objects::add(&mut w, "materials", material("copper")).unwrap();
    objects::add(
        &mut w,
        "conductors",
        objects::solid(
            "pad",
            "copper",
            [0., 0.0002, 0.001, 0.0012, 0.001, 0.001018],
            true,
        ),
    )
    .unwrap();
    objects::duplicate(&mut w, "conductors", "pad", "pad2", [0.0004, 0., 0.]).unwrap();
    assert_eq!(w.scene["revision"], 3);
    let before = w.persist().unwrap();
    assert!(objects::duplicate(&mut w, "conductors", "pad", "overlap", [0.; 3]).is_err());
    assert_eq!(w.persist().unwrap(), before);
    assert!(objects::remove(&mut w, "materials", "copper").is_err());
    assert_eq!(w.persist().unwrap(), before);
    objects::remove(&mut w, "conductors", "pad").unwrap();
    objects::remove(&mut w, "conductors", "pad2").unwrap();
    objects::remove(&mut w, "materials", "copper").unwrap();
    assert_eq!(w.scene["revision"], 6);
    let saved = w.persist().unwrap();
    assert_eq!(
        Workspace::restore(&saved).unwrap().persist().unwrap(),
        saved
    );
}

#[test]
fn references_scope_and_pending_request_are_protected() {
    let mut w = Workspace::default();
    let original = w.persist().unwrap();
    assert!(
        objects::remove(&mut w, "conductors", "signal")
            .unwrap_err()
            .contains("port terminal")
    );
    assert!(
        objects::remove(&mut w, "materials", "PLA")
            .unwrap_err()
            .contains("assigned")
    );
    assert!(objects::remove(&mut w, "ports", "port1").is_err());
    assert!(objects::add(&mut w, "materials", material("signal")).is_err());
    assert!(objects::add(&mut w, "materials", material("source")).is_err());
    assert!(
        objects::add(
            &mut w,
            "dielectrics",
            objects::solid("outside", "PLA", [5., 6., 5., 6., 5., 6.], false)
        )
        .is_err()
    );
    assert_eq!(w.persist().unwrap(), original);
    w.unknown_submission = true;
    let before = w.persist().unwrap();
    assert!(objects::add(&mut w, "materials", material("copper")).is_err());
    assert_eq!(w.persist().unwrap(), before);
}

#[test]
fn copied_material_and_dielectric_keep_physics_and_fail_on_invalid_translation() {
    let mut w = Workspace::default();
    objects::duplicate(&mut w, "materials", "PLA", "PLA_copy", [0.; 3]).unwrap();
    assert_eq!(
        w.scene["materials"][1]["loss"],
        w.scene["materials"][0]["loss"]
    );
    objects::duplicate(
        &mut w,
        "dielectrics",
        "substrate",
        "upper_slab",
        [0., 0., 0.001],
    )
    .unwrap();
    assert_eq!(w.scene["dielectrics"][1]["material_id"], "PLA");
    let before = w.persist().unwrap();
    assert!(objects::duplicate(&mut w, "materials", "PLA", "bad", [1., 0., 0.]).is_err());
    assert!(
        objects::duplicate(
            &mut w,
            "dielectrics",
            "substrate",
            "bad",
            [f64::NAN, 0., 0.]
        )
        .is_err()
    );
    assert_eq!(w.persist().unwrap(), before);
}
