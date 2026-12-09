use metaclaw_studio::circuit_t1::{self as t1, Owner, Pending, Session, Work, contract};
use serde_json::{Value, json};

fn caps() -> Value {
    json!({"schema":"metaclaw.rfic-t1-capabilities/1","available":true,"namespace_id":"abcdef012345","supports_client_request_id":true,"native_execution":"owned_windows_job_process","hard_process_memory_limit":true,"external_native":"ngspice","operations":["init","status","run","reconcile","smoke","compare"]})
}
#[test]
fn portable_draft_and_pending_owner_are_distinct_and_retained() {
    let mut s = Session::default();
    s.bind("http://127.0.0.1:8523", &caps()).unwrap();
    s.model_draft = "gemma4:e4b".into();
    s.apply_model().unwrap();
    assert_eq!(s.work.draft.revision, 1);
    s.model_draft = "model:new".into();
    s.apply_model().unwrap();
    assert_eq!(s.work.draft.revision, 2);
    let raw = s.work.portable().unwrap();
    assert_eq!(Work::parse(&raw).unwrap().draft, s.work.draft);
    s.readiness = Some(json!({"ready":true}));
    s.begin("init", None, &"a".repeat(32)).unwrap();
    let raw = s.persist().unwrap();
    let mut loaded = Session::restore(&raw).unwrap();
    assert_eq!(
        loaded.pending.as_ref().unwrap().body,
        s.pending.as_ref().unwrap().body
    );
    assert!(loaded.begin("init", None, &"b".repeat(32)).is_err());
    assert!(loaded.import(&Work::default().portable().unwrap()).is_err());
    let mut foreign = caps();
    foreign["namespace_id"] = json!("012345abcdef");
    assert!(loaded.bind("http://127.0.0.1:8523", &foreign).is_err());
    assert!(loaded.bind("http://127.0.0.1:9999", &caps()).is_err());
    assert_eq!(loaded.persist().unwrap(), raw);
    let blocked = t1::view::render(&Session::default(), "retained", "", true, true, false, true);
    assert!(blocked.contains("data-action=\"t1-copy-retained\" >"));
    assert!(blocked.contains("data-action=\"t1-import\" >"));
    assert!(blocked.contains("data-action=\"t1-create\" disabled"));
}
#[test]
fn malformed_portable_references_and_operation_shapes_refuse() {
    let mut v = json!(Work::default());
    v["job_references"] = json!([{"run_id":"0".repeat(12),"pair_id":"t1pair_20261013t123456789_012abc","operation":"status","arm":"control"}]);
    assert!(Work::parse(&v.to_string()).is_ok());
    let duplicate = v["job_references"][0].clone();
    v["job_references"].as_array_mut().unwrap().push(duplicate);
    assert!(Work::parse(&v.to_string()).is_err());
    for body in [
        json!({"schema":"metahz.rfic-circuit-t1-submit/1","client_request_id":"a".repeat(32),"pair_id":"t1pair_20261013t123456789_012abc","operation":"run"}),
        json!({"schema":"metahz.rfic-circuit-t1-submit/1","client_request_id":"a".repeat(32),"pair_id":"t1pair_20261013t123456789_012abc","operation":"reconcile","arm":"ado","reason":""}),
    ] {
        assert!(contract::submission(&body, false).is_err());
    }
    for base in [
        "https://evil.invalid",
        "http://127.0.0.1:8523/other",
        "http://127.0.0.1.evil.invalid",
    ] {
        assert!(
            Owner {
                base: base.into(),
                namespace: "a".repeat(12)
            }
            .validate()
            .is_err()
        );
    }
}

#[test]
#[ignore = "requires explicit original retained public document roster; no runtime calls"]
fn original_public_readback_and_result_binding() {
    let paths: Vec<String> =
        serde_json::from_str(&std::env::var("METACLAW_T1_PUBLIC").unwrap()).unwrap();
    let mut records = vec![];
    let mut count = 0;
    for path in paths {
        let values: Vec<Value> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        for v in values {
            match t1::text(&v["schema"]) {
                "metahz.rfic-circuit-t1-runtime-readiness/1" => contract::readiness(&v).unwrap(),
                "metahz.rfic-circuit-t1-pair/1" => contract::pair(&v).unwrap(),
                "metahz.rfic-circuit-t1-job/1" => contract::job(&v).unwrap(),
                "metahz.rfic-circuit-t1-job-record/1" => {
                    contract::record(&v).unwrap();
                    records.push(v.clone())
                }
                "metahz.rfic-circuit-t1-comparison-record/1" => {}
                _ => panic!("Unknown public fixture schema"),
            }
            count += 1;
        }
    }
    assert!(count >= 20 && records.len() >= 5);
    let record = records
        .iter()
        .find(|v| v["job"]["operation"] == "compare" && v["outcome"] == "completed")
        .unwrap();
    let mut s = Session::default();
    s.bind("http://127.0.0.1:8523", &caps()).unwrap();
    let body = json!({"schema":"metahz.rfic-circuit-t1-submit/1","pair_id":record["job"]["pair_id"],"operation":"compare","client_request_id":"a".repeat(32)});
    s.pending = Some(Pending {
        owner: s.owner.clone().unwrap(),
        body: body.clone(),
        create: false,
    });
    let original = s.persist().unwrap();
    let mut wrong = body.clone();
    wrong["client_request_id"] = json!("b".repeat(32));
    assert!(s.admit_job(record["job"].clone(), wrong).is_err());
    assert_eq!(s.persist().unwrap(), original);
    s.admit_job(record["job"].clone(), body).unwrap();
    s.admit_record(record.clone()).unwrap();
    let saved = s.persist().unwrap();
    let mut restored = Session::restore(&saved).unwrap();
    assert_eq!(restored.record, Some(record.clone()));
    let html = t1::view::render(&restored, "", "", false, false, false, false);
    assert!(html.contains("Original comparison gates"));
    assert!(html.contains(t1::text(&record["job"]["run_id"])));
    assert!(!html.contains("Rust"));
    let mut corrupt = record.clone();
    corrupt["report"]["primary_endpoint"]["gates"][0]["passed"] = json!(false);
    assert!(restored.admit_record(corrupt).is_err());
    assert_eq!(restored.persist().unwrap(), saved);
    restored.model_draft = "next:1".into();
    restored.apply_model().unwrap();
    assert_eq!(restored.record, Some(record.clone()));
    assert_eq!(restored.pane, "draft");
}
