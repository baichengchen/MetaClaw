use metaclaw_studio::{
    antenna_presets::{self as p, Session},
    model::{same_data, validate_scene},
};
use serde_json::json;

#[test]
fn original_complete_inputs_are_preserved_and_unsolved() {
    for (id, conductors, dielectrics, frequencies, cells) in [
        (p::METAMATERIAL, 498, 7, 121, 105000),
        (p::METARAYBAN, 1581, 2, 11, 506910),
    ] {
        let w = p::seed(id).unwrap();
        validate_scene(&w.scene).unwrap();
        assert_eq!(w.scene["conductors"].as_array().unwrap().len(), conductors);
        assert_eq!(
            w.scene["dielectrics"].as_array().unwrap().len(),
            dielectrics
        );
        assert_eq!(
            w.scene["frequencies_hz"].as_array().unwrap().len(),
            frequencies
        );
        assert_eq!(
            ["x", "y", "z"]
                .iter()
                .map(|a| w.scene["mesh"]["axes_m"][a].as_array().unwrap().len() - 1)
                .product::<usize>(),
            cells
        );
        assert_eq!(
            w.request().unwrap()["candidate"],
            json!({"id":"initial","conductor_ids":[]})
        );
        assert_eq!(w.settings["time_steps"], 500000);
        assert_eq!(w.settings["duration_ns"], 20);
        assert!(w.job.is_none());
        assert!(w.submitted.is_none());
        assert_eq!(w.scene["ports"][0]["reference_ohm"], 50);
        assert!(
            w.scene["materials"]
                .as_array()
                .unwrap()
                .iter()
                .all(|m| m["loss"]["kind"] == "loss_tangent")
        );
    }
    assert_eq!(p::seed(p::METARAYBAN).unwrap().scene["id"], "studio-design");
}

#[test]
fn named_reset_is_exact_idempotent_and_preserves_other_slot() {
    let mut s = Session::default();
    assert!(s.select("metarayban:custom").is_err());
    assert!(s.reset(p::CUSTOM).is_err());
    s.select(p::METARAYBAN).unwrap();
    s.slots.get_mut(p::METARAYBAN).unwrap().drafts.insert(
        "materials:sf230".into(),
        [("epsilon_r".into(), "2e".into())].into(),
    );
    let other = serde_json::to_value(&s.slots[p::METARAYBAN]).unwrap();
    s.select(p::METAMATERIAL).unwrap();
    let old = s.owner().unwrap();
    let slot = s.slots.get_mut(p::METAMATERIAL).unwrap();
    slot.workspace.pane = "results".into();
    slot.workspace.scene["revision"] = json!(8);
    slot.drafts.insert(
        "materials:pla".into(),
        [("epsilon_r".into(), "invalid".into())].into(),
    );
    assert!(s.reset(p::METAMATERIAL).unwrap());
    assert!(s.check_owner(&old).is_err());
    let fresh = s.owner().unwrap();
    assert!(s.check_owner(&fresh).is_ok());
    assert_eq!(s.slots[p::METAMATERIAL].workspace.pane, "results");
    assert!(s.slots[p::METAMATERIAL].workspace.job.is_none());
    assert_eq!(
        serde_json::to_value(&s.slots[p::METARAYBAN]).unwrap(),
        other
    );
    let once = s.persist().unwrap();
    assert!(!s.reset(p::METAMATERIAL).unwrap());
    assert_eq!(s.persist().unwrap(), once);
    assert!(Session::restore(&once).is_ok());
    let w = &mut s.slots.get_mut(p::METAMATERIAL).unwrap().workspace;
    let request = w.request().unwrap();
    let queued = json!({"id":"0123456789abcdef0123456789abcdef","status":"queued","algorithm":"evaluate","scene":request["scene"],"requested_candidate":request["candidate"],"solver":"harp_v1","settings":request["settings"],"candidates":[],"best_candidate_id":null});
    w.accept_job(queued, &request, None).unwrap();
    assert!(s.check_owner(&fresh).is_ok());
    assert!(s.check_owner(&old).is_err());
    assert!(s.reset(p::METAMATERIAL).is_err());
    let mut forged = serde_json::to_value(&s).unwrap();
    forged["slots"]["metarayban:custom"] = forged["slots"][p::METARAYBAN].clone();
    assert!(Session::restore(&forged.to_string()).is_err());
}

#[test]
fn uncertain_reset_refuses_without_mutation_and_drafts_restore() {
    let mut s = Session::default();
    s.select(p::METAMATERIAL).unwrap();
    let slot = s.slots.get_mut(p::METAMATERIAL).unwrap();
    slot.workspace.unknown_submission = true;
    slot.drafts.insert(
        "setup:setup".into(),
        [("duration_ns".into(), "1e".into())].into(),
    );
    let before = s.persist().unwrap();
    assert!(s.reset(p::METAMATERIAL).is_err());
    assert_eq!(s.persist().unwrap(), before);
    let restored = Session::restore(&before).unwrap();
    assert_eq!(
        restored.slots[p::METAMATERIAL].drafts["setup:setup"]["duration_ns"],
        "1e"
    );
}

#[test]
fn shell_edits_commit_complete_partition_without_changing_source_mesh_or_loss() {
    let initial = p::seed(p::METAMATERIAL).unwrap();
    for (choice, count) in [("solid", 2), ("0.5", 7), ("1", 7), ("1.5", 7), ("2", 7)] {
        let mut w = initial.clone();
        p::support(&mut w, choice).unwrap();
        assert_eq!(w.scene["dielectrics"].as_array().unwrap().len(), count);
        for field in [
            "ports",
            "conductors",
            "frequencies_hz",
            "mesh",
            "materials",
            "initial_conductor_ids",
            "targets",
            "boundary",
        ] {
            assert!(
                same_data(&w.scene[field], &initial.scene[field]),
                "{choice}: {field}"
            );
        }
        assert_eq!(w.settings, initial.settings);
        validate_scene(&w.scene).unwrap();
    }
    let mut w = initial.clone();
    assert!(p::support(&mut w, "0.7").is_err());
    assert_eq!(w.scene, initial.scene);
    let mut w = initial.clone();
    w.scene["dielectrics"][1]["bounds_m"][0] = json!(-0.0024);
    let before = w.scene.clone();
    assert!(p::support(&mut w, "2").is_err());
    assert_eq!(w.scene, before);
}
