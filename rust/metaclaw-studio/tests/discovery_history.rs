use metaclaw_studio::{antenna_presets as p, discovery, discovery_state::Saved};
use serde_json::{Value, json};

fn fixture() -> (metaclaw_studio::model::Workspace, Value, Value, Value) {
    let workspace = p::seed(p::METAMATERIAL).unwrap();
    let mut draft = discovery::defaults();
    draft.insert("ado_model".into(), "retained-provider-model".into());
    let command = discovery::command(&workspace, Some(&draft)).unwrap();
    let id = "a".repeat(32);
    let history = json!({"schema":"metaclaw.rust-ado-history/1","new_evaluations_started":0,"runs":[{"id":id,"status":"completed"}]});
    let input = json!({"id":id,"command":command});
    let status = json!({"schema":"metaclaw.rust-ado-run/1","id":id,"status":"completed","qualification":"not_performed","field_selection":"no_parent_regional_field_evidence","candidates":[{"id":"c000001","conductor_ids":[],"handle":{"job_id":"b".repeat(32)},"status":"evaluated","score":{"objective":1.}}],"beam":["c000001"],"decisions":[]});
    (workspace, history, input, status)
}

#[test]
fn saved_history_opens_exact_runtime_input_without_changing_draft_or_model_review() {
    let (workspace, history, input, status) = fixture();
    let before = workspace.request().unwrap();
    let saved = Saved::from_history(
        &"a".repeat(32),
        "http://127.0.0.1:8517".into(),
        9,
        &workspace,
        &history,
        &input,
        &status,
    )
    .unwrap();
    assert_eq!(workspace.request().unwrap(), before);
    assert_eq!(saved.command.model.name, "retained-provider-model");
    assert!(!saved.unknown);
    assert_eq!(saved.selected_native().unwrap().0, "b".repeat(32));
    let restored: Saved = serde_json::from_value(serde_json::to_value(&saved).unwrap()).unwrap();
    restored.validate(9).unwrap();
    assert!(restored.validate(8).is_err());
    let mut changed = input.clone();
    changed["command"]["goal_text"] = json!("another recorded command");
    assert!(restored.exact_input(&changed).is_err());
}

#[test]
fn saved_history_refuses_missing_duplicate_foreign_and_unknown_owners() {
    let (workspace, history, input, status) = fixture();
    let read = |h: &Value, i: &Value, s: &Value| {
        Saved::from_history(
            &"a".repeat(32),
            "http://127.0.0.1:8517".into(),
            0,
            &workspace,
            h,
            i,
            s,
        )
    };
    let mut changed = history.clone();
    changed["runs"] = json!([]);
    assert!(read(&changed, &input, &status).is_err());
    changed["runs"] = json!([history["runs"][0], history["runs"][0]]);
    assert!(read(&changed, &input, &status).is_err());
    changed = history.clone();
    changed["new_evaluations_started"] = json!(1);
    assert!(read(&changed, &input, &status).is_err());
    let mut foreign = input.clone();
    foreign["id"] = json!("c".repeat(32));
    assert!(read(&history, &foreign, &status).is_err());
    let mut unknown = status.clone();
    unknown["status"] = json!("unknown_new_state");
    assert!(read(&history, &input, &unknown).is_err());
    unknown = status.clone();
    unknown["id"] = json!("c".repeat(32));
    assert!(read(&history, &input, &unknown).is_err());
    assert!(
        Saved::from_history(
            "../foreign",
            "http://127.0.0.1:8517".into(),
            0,
            &workspace,
            &history,
            &input,
            &status
        )
        .is_err()
    );
}

#[test]
fn saved_history_refuses_changed_physics_settings_and_other_named_preset() {
    let (workspace, history, input, status) = fixture();
    for changed in [
        {
            let mut w = workspace.clone();
            w.settings["duration_ns"] = json!(91.);
            w
        },
        {
            let mut w = workspace.clone();
            w.scene["revision"] = json!(42);
            w
        },
        p::seed(p::METARAYBAN).unwrap(),
    ] {
        let before = changed.request().unwrap();
        assert!(
            Saved::from_history(
                &"a".repeat(32),
                "http://127.0.0.1:8517".into(),
                0,
                &changed,
                &history,
                &input,
                &status
            )
            .is_err()
        );
        assert_eq!(changed.request().unwrap(), before);
    }
}
