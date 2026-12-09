use metaclaw_studio::prepared_family_setup::{SCHEMA, State, render};
use serde_json::{Value, json};

fn reply(revision: u64, families: Value) -> Value {
    let rows:Vec<_>=families.as_object().unwrap().iter().map(|(id,path)|json!({"id":id,"deployment_path":path,"structurally_valid":true,"error":null,"kind":"metaclaw.whole-device-worker-config/1","resources":{"max_memory_bytes":1048576},"qualification_scope":"Declared original family only"})).collect();
    json!({"schema":SCHEMA,"revision":revision,"settings":{"families":families},"package_present":true,"configured":!rows.is_empty(),"valid":true,"admitted":false,"restart_required":true,"execution_started":false,"families":rows,"settings_error":null})
}
fn loaded() -> State {
    let mut s = State::default();
    s.observe(reply(4, json!({})), "http://127.0.0.1:8530", "secret-pair")
        .unwrap();
    s
}
#[test]
fn invalid_json_paths_duplicate_ids_and_limits_keep_raw_draft() {
    let mut s = loaded();
    for raw in [
        "{",
        r#"{"x":"relative.json"}"#,
        r#"{"../x":"C:/x.json"}"#,
        r#"{"x":"C:/a.json","x":"C:/b.json"}"#,
        r#"{"x":5}"#,
    ] {
        s.input(raw.into()).unwrap();
        assert!(s.request("validate").is_err());
        assert_eq!(s.text, raw);
        assert!(s.dirty);
    }
    s.input(
        json!(
            (0..9)
                .map(|i| (format!("f{i}"), "C:/family.json"))
                .collect::<std::collections::BTreeMap<_, _>>()
        )
        .to_string(),
    )
    .unwrap();
    assert!(s.body().is_err());
    s.input(format!("{{\"x\":\"C:/{}\"}}", "a".repeat(4100)))
        .unwrap();
    assert!(s.body().is_err());
    s.input("{}".into()).unwrap();
    assert_eq!(s.body().unwrap(), json!({"revision":4,"families":{}}));
}
#[test]
fn validation_and_save_bind_exact_paths_revision_and_preserve_failed_checks() {
    let mut s = loaded();
    let paths = json!({"fixture:one":"C:/owned/family.json"});
    s.input(paths.to_string()).unwrap();
    let body = s.request("validate").unwrap();
    assert!(s.request("save").is_err());
    let mut bad = reply(4, paths.clone());
    bad["valid"] = json!(false);
    bad["families"] = json!([]);
    bad["settings_error"] = json!("Missing retained array");
    s.validation(bad, &body).unwrap();
    assert!(render(&s, false).contains("Missing retained array"));
    assert!(s.request("save").is_err());
    assert!(s.validation(reply(5, paths.clone()), &body).is_err());
    assert!(
        s.validation(reply(4, json!({"fixture:one":"C:/different.json"})), &body)
            .is_err()
    );
    s.validation(reply(4, paths.clone()), &body).unwrap();
    s.begin_save(&body).unwrap();
    assert!(s.saved(reply(6, paths.clone()), &body).is_err());
    assert_eq!(s.text, paths.to_string());
    assert!(s.request("save").is_err());
    s.saved(reply(5, paths), &body).unwrap();
    assert!(!s.dirty);
    assert_eq!(s.revision, 5);
    let html = render(&s, false);
    assert!(html.contains("Restart MetaClaw Runtime"));
    assert!(!html.contains("secret-pair"));
}
#[test]
fn read_preserves_dirty_revision_and_recovers_exact_uncertain_save_without_resubmit() {
    let mut s = loaded();
    let paths = json!({"f":"C:/f.json"});
    s.input(paths.to_string()).unwrap();
    let body = s.body().unwrap();
    s.validation(reply(4, paths.clone()), &body).unwrap();
    s.begin_save(&body).unwrap();
    assert!(s.input("{}".into()).is_err());
    assert!(s.request("save").is_err());
    assert!(
        s.observe(reply(5, paths), "http://127.0.0.1:8530", "secret-pair")
            .unwrap()
    );
    assert!(!s.dirty);
    assert_eq!(s.revision, 5);
    s.input("{".into()).unwrap();
    s.observe(reply(7, json!({})), "http://127.0.0.1:8530", "secret-pair")
        .unwrap();
    assert_eq!(s.text, "{");
    assert_eq!(s.revision, 5);
    assert!(render(&s, false).contains("runtime revision changed"));
    s.revert().unwrap();
    assert_eq!(s.revision, 7);
    assert_eq!(s.text, "{}");
}
#[test]
fn connection_and_reply_contract_refuse_wrong_owner_and_false_admission() {
    let mut s = loaded();
    s.input("{}".into()).unwrap();
    assert!(
        s.guard("save", "http://127.0.0.1:8531", "secret-pair")
            .is_err()
    );
    assert!(
        s.guard("validate", "http://127.0.0.1:8530", "renewed")
            .is_err()
    );
    assert!(
        s.observe(reply(0, json!({})), "http://127.0.0.1:8531", "other")
            .is_err()
    );
    assert_eq!(s.revision, 4);
    s.revert().unwrap();
    s.observe(reply(0, json!({})), "http://127.0.0.1:8531", "other")
        .unwrap();
    for key in ["admitted", "execution_started"] {
        let mut v = reply(0, json!({}));
        v[key] = json!(true);
        assert!(s.observe(v, "http://127.0.0.1:8531", "other").is_err());
    }
    let mut v = reply(1, json!({"f":"C:/f.json"}));
    v["families"][0]["deployment_path"] = json!("C:/other.json");
    assert!(s.observe(v, "http://127.0.0.1:8531", "other").is_err());
    assert_eq!(s.revision, 0);
}
