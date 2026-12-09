use metaclaw_studio::{antenna_presets as p, discovery};
use serde_json::json;

#[test]
fn review_preserves_exact_scene_candidate_settings_and_constant_loss() {
    let mut w = p::seed(p::METAMATERIAL).unwrap();
    w.settings["field_observer"] =
        metaclaw_studio::antenna_fields::demo_observer(&w.scene).unwrap();
    let input = w.request().unwrap();
    let mut draft = discovery::defaults();
    draft.insert("ado_model".into(), "explicit-runtime-model".into());
    let c = discovery::command(&w, Some(&draft)).unwrap();
    assert_eq!(c.input, input);
    assert_eq!(
        c.input["scene"]["frequencies_hz"].as_array().unwrap().len(),
        121
    );
    assert_eq!(c.budget.max_native_forwards, 484);
    let raw = serde_json::to_string(&c).unwrap();
    assert!(raw.contains("loss_tangent"));
    assert!(!raw.contains("conductivity_anchor"));
    assert_eq!(c.model.unavailable_policy, "stop");
    assert_eq!(c.model.invalid_reply_policy, "stop");
    assert_eq!(w.request().unwrap(), input);
}

#[test]
fn explicit_rejection_policy_and_legacy_default_remain_distinct() {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let mut draft = discovery::defaults();
    draft.insert("ado_model".into(), "configured".into());
    draft.insert(
        "ado_invalid_reply_policy".into(),
        "deterministic_fallback".into(),
    );
    let command = discovery::command(&w, Some(&draft)).unwrap();
    assert_eq!(command.model.invalid_reply_policy, "deterministic_fallback");
    let mut legacy = serde_json::to_value(command).unwrap();
    legacy["model"]
        .as_object_mut()
        .unwrap()
        .remove("invalid_reply_policy");
    let restored: metaclaw_ado::command::Command = serde_json::from_value(legacy).unwrap();
    assert_eq!(
        restored.model.invalid_reply_policy,
        "deterministic_fallback"
    );
    draft.insert(
        "ado_invalid_reply_policy".into(),
        "silent substitute".into(),
    );
    assert!(discovery::command(&w, Some(&draft)).is_err());
}
#[test]
fn invalid_review_retains_partial_draft_and_never_changes_request() {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let input = w.request().unwrap();
    let mut draft = discovery::defaults();
    assert!(
        discovery::command(&w, Some(&draft))
            .unwrap_err()
            .contains("model")
    );
    draft.insert("ado_model".into(), "configured".into());
    draft.insert("ado_designs".into(), "2e".into());
    let raw = draft.clone();
    assert!(discovery::command(&w, Some(&draft)).is_err());
    assert_eq!(draft, raw);
    assert_eq!(w.request().unwrap(), input);
    draft.insert("ado_designs".into(), "4".into());
    draft.insert("ado_target1_hz".into(), "2450000001".into());
    assert!(
        discovery::command(&w, Some(&draft))
            .unwrap_err()
            .contains("no requested RF sample")
    );
    assert!(discovery::command(&p::seed(p::METARAYBAN).unwrap(), Some(&draft)).is_err());
}
#[test]
fn insufficient_forward_allowance_refuses_without_reducing_roster() {
    let w = p::seed(p::METAMATERIAL).unwrap();
    let mut draft = discovery::defaults();
    draft.insert("ado_model".into(), "configured".into());
    draft.insert("ado_forwards".into(), "100".into());
    draft.insert("ado_verify_forwards".into(), "0".into());
    draft.insert("ado_verify_designs".into(), "0".into());
    assert!(
        discovery::command(&w, Some(&draft))
            .unwrap_err()
            .contains("full declared RF sweep")
    );
    assert_eq!(w.scene["frequencies_hz"].as_array().unwrap().len(), 121);
    let mut command = serde_json::to_value(
        discovery::command(
            &w,
            Some(&{
                let mut d = discovery::defaults();
                d.insert("ado_model".into(), "configured".into());
                d
            }),
        )
        .unwrap(),
    )
    .unwrap();
    command["unsafe_fallback"] = json!(true);
    assert!(serde_json::from_value::<metaclaw_ado::command::Command>(command).is_err());
}
