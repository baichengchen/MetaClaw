//! Filter Studio desktop state, ownership and exact-design binding. Numerical engine
//! parity is covered by `metaclaw-rfdesign`; these tests use its outputs only as data.
use metaclaw_studio::filter_studio::{self as fs, ExportPlan, Session, contract, engine, view};
use serde_json::{Value, json};

const NAMESPACE: &str = "0123456789abcdef0123456789abcdef";
const BASE: &str = "http://127.0.0.1:8517";

fn small_cascade() -> Value {
    json!({"schema": engine::SPEC_SCHEMA, "f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 61,
           "topology": {"kind": "cascade", "resonators_per_path": [3]},
           "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                    "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}})
}
fn cascade_session() -> Session {
    let mut s = Session::default();
    s.import(&small_cascade().to_string()).unwrap();
    s
}
fn caps() -> Value {
    json!({"schema": contract::CAPABILITIES_SCHEMA, "available": true, "namespace_id": NAMESPACE,
           "supports_client_request_id": true, "engine": {"model": engine::MODEL_ID},
           "search": {"available": true, "reason": null}, "history": true,
           "exports": ["s2p", "yaml", "svg", "dxf"], "full_wave": false})
}
fn html(s: &Session) -> String {
    view::render(s, "", "", false, false, true, false)
}

#[test]
fn default_draft_is_the_engine_headline_and_results_are_never_persisted() {
    let s = Session::default();
    assert_eq!(s.work.draft.preset.as_deref(), Some(fs::HEADLINE));
    assert!(s.preset_for(&s.work.draft.spec).is_some());
    let mut s = cascade_session();
    s.evaluate_seed().unwrap();
    s.set_report_input("mc.samples", "2".into()).unwrap();
    let raw = s.persist().unwrap();
    let saved: Value = serde_json::from_str(&raw).unwrap();
    for field in ["local", "report", "job", "observed", "samples", "verification"] {
        assert!(saved.get(field).is_none(), "Transient result field persisted: {field}");
    }
    fn no_response_arrays(value: &Value) {
        match value {
            Value::Object(fields) => {
                for (name, value) in fields {
                    assert!(!matches!(name.as_str(), "frequencies_hz" | "s21_db" | "s11_db"), "Response array persisted: {name}");
                    no_response_arrays(value);
                }
            }
            Value::Array(values) => values.iter().for_each(no_response_arrays),
            _ => {}
        }
    }
    no_response_arrays(&saved);
    assert_eq!(saved["work"]["draft"]["spec"]["mask"]["stopbands"][0]["max_s21_db"], -20.0);
    let restored = Session::restore(&raw).unwrap();
    assert!(restored.local.is_none() && restored.report.is_none() && restored.job.is_none());
    assert_eq!(restored.report_inputs["mc.samples"], "2");
    assert_eq!(restored.persist().unwrap(), raw);
    assert!(Session::restore(&raw.replace(fs::SCHEMA, "other/1")).is_err());
}

#[test]
fn pending_fields_commit_together_and_refuse_without_partial_change() {
    let mut s = cascade_session();
    let (revision, spec) = (s.work.revision, s.work.draft.spec.clone());
    s.set_pending("points", "61.5".into()).unwrap();
    assert!(s.apply_pending().is_err());
    assert_eq!((s.work.revision, &s.work.draft.spec), (revision, &spec));
    s.discard_pending();
    s.set_pending("pass.7.min_s21_db", "-2".into()).unwrap();
    assert!(s.apply_pending().unwrap_err().contains("pass.7.min_s21_db"));
    s.discard_pending();
    assert!(s.set_pending("not.a.field", "1".into()).is_err());
    s.set_pending("points", "81".into()).unwrap();
    s.set_pending("pass.0.min_s21_db", "-2.5".into()).unwrap();
    s.apply_pending().unwrap();
    assert_eq!(s.work.revision, revision + 1);
    assert_eq!(s.work.draft.spec["points"], 81);
    assert_eq!(s.work.draft.spec["mask"]["passbands"][0]["min_s21_db"], -2.5);
    assert!(s.pending.is_empty());
    s.structure("add-stop", None).unwrap();
    assert_eq!(s.work.draft.spec["mask"]["stopbands"].as_array().unwrap().len(), 2);
    s.swap_previous().unwrap();
    assert_eq!(s.work.draft.preset.as_deref(), Some(fs::HEADLINE));
    s.swap_previous().unwrap();
    assert_eq!(s.work.draft.spec["topology"]["kind"], "cascade");
}

#[test]
fn plots_belong_to_the_exact_spec_and_design_and_hide_when_the_draft_changes() {
    let mut s = cascade_session();
    assert!(!html(&s).contains("data-filter-plot=\"response\""));
    s.evaluate_seed().unwrap();
    let shown = s.shown().unwrap();
    assert_eq!((shown.tag, fs::text(&shown.candidate["id"])), ("seed", "seed-0"));
    let design = fs::key(&shown.candidate["design"]);
    let page = html(&s);
    assert!(page.contains("data-filter-candidate=\"seed-0\""));
    assert!(page.contains(&format!("data-filter-design=\"{design}\"")));
    assert!(page.contains("Quasi-static microstrip network solved from the drawn dimensions"));
    assert!(page.contains("full-wave validation not run"));
    s.set_pending("points", "81".into()).unwrap();
    s.apply_pending().unwrap();
    assert!(s.bound_local().is_none() && s.shown().is_none());
    let page = html(&s);
    assert!(!page.contains("data-filter-plot=\"response\""));
    assert!(page.contains("data-action=\"filter-restore-local-spec\""));
    s.restore_local_spec().unwrap();
    assert_eq!(fs::key(&s.shown().unwrap().candidate["design"]), design);
}

#[test]
fn edited_designs_commit_only_when_the_engine_accepts_them() {
    let mut s = cascade_session();
    s.evaluate_seed().unwrap();
    s.adopt("seed-0").unwrap();
    let design = s.work.draft.design.clone().unwrap();
    let (name, value) = design.as_object().unwrap().iter().find(|(k, _)| k.ends_with("gap_mm")).map(|(k, v)| (k.clone(), v.as_f64().unwrap())).unwrap();
    let revision = s.work.revision;
    s.set_design_pending(&name, "99".into()).unwrap();
    assert!(s.evaluate_design().is_err());
    assert_eq!((s.work.revision, s.work.draft.design.as_ref()), (revision, Some(&design)));
    assert!(s.set_design_pending("unknown.param_mm", "1".into()).is_err());
    s.set_design_pending(&name, (value * 1.01).to_string()).unwrap();
    s.evaluate_design().unwrap();
    assert_eq!(s.work.revision, revision + 1);
    let shown = s.shown().unwrap();
    assert_eq!(shown.tag, "manual");
    assert_eq!(shown.candidate["design"][&name], s.work.draft.design.as_ref().unwrap()[&name]);
    assert!(s.design_pending.is_empty());
}

#[test]
fn reports_are_explicit_bounded_bound_to_the_candidate_and_cleared_by_input_changes() {
    let mut s = cascade_session();
    s.evaluate_seed().unwrap();
    assert!(s.report.is_none() && !html(&s).contains("data-filter-report="));
    s.set_report_input("mc.samples", "1000".into()).unwrap();
    assert!(s.run_report("monte_carlo").is_err());
    assert!(s.set_report_input("mc.unknown", "1".into()).is_err());
    s.set_report_input("mc.samples", "2".into()).unwrap();
    s.set_report_input("mc.length_errors", "0.05".into()).unwrap();
    s.run_report("monte_carlo").unwrap();
    let report = s.bound_report().unwrap();
    assert_eq!((report.kind.as_str(), report.candidate.as_deref()), ("monte_carlo", Some("seed-0")));
    assert_eq!(report.params["samples"], 2);
    assert!(html(&s).contains("data-filter-report=\"monte_carlo\""));
    s.run_report("conditions").unwrap();
    assert_eq!(s.bound_report().unwrap().kind, "conditions");
    s.set_pending("points", "81".into()).unwrap();
    s.apply_pending().unwrap();
    assert!(s.report.is_none());
}

#[test]
fn local_exports_and_pasted_cad_readback_use_the_engine_operations() {
    let mut s = cascade_session();
    s.evaluate_seed().unwrap();
    for format in ["s2p", "svg", "dxf", "yaml"] {
        let ExportPlan::Local(export) = s.export_plan(format).unwrap() else { panic!("local export expected") };
        assert!(export.name.ends_with(&format!(".{format}")) && !export.text.is_empty());
    }
    let ExportPlan::Local(yaml) = s.export_plan("yaml").unwrap() else { panic!("local export expected") };
    let feasible = s.shown().unwrap().candidate["geometry"]["layout_feasible"] != false;
    match s.readback("yaml", &yaml.text) {
        Ok(_) => {
            assert!(feasible);
            let report = s.report.clone().unwrap();
            assert_eq!(report.kind, "readback");
            assert_eq!(report.design, fs::fingerprint(&yaml.text));
            let keys: Vec<String> = s.shown().unwrap().candidate["design"].as_object().unwrap().keys().cloned().collect();
            s.adopt_readback().unwrap();
            let adopted: Vec<String> = s.work.draft.design.as_ref().unwrap().as_object().unwrap().keys().cloned().collect();
            assert_eq!(adopted, keys);
            assert!(s.report.is_none());
        }
        Err(e) => assert!(!feasible, "{e}"),
    }
    assert!(s.readback("step", "x").is_err());
    assert!(s.readback("dxf", "   ").is_err());
}

#[test]
fn search_requests_are_durable_before_post_and_reconciled_by_identity() {
    let mut s = cascade_session();
    assert!(s.begin_search(&"a".repeat(32)).is_err());
    assert!(s.bind(BASE, &caps()).unwrap() && s.search_ready());
    let id = "a".repeat(32);
    let body = s.begin_search(&id).unwrap();
    assert_eq!(body["client_request_id"], id.as_str());
    let raw = s.persist().unwrap();
    let mut s = Session::restore(&raw).unwrap();
    assert!(s.locked() && s.set_pending("points", "81".into()).is_err());
    assert!(s.begin_search(&"b".repeat(32)).is_err());
    let lookup = |found: bool, body: &Value| {
        json!({"schema": contract::REQUEST_SCHEMA, "namespace_id": NAMESPACE, "client_request_id": id,
               "found": found, "job_id": "0123456789abcdef", "status": "running", "body": body})
    };
    assert_eq!(s.lookup(&json!({"schema": contract::REQUEST_SCHEMA, "namespace_id": NAMESPACE, "client_request_id": id, "found": false})).unwrap(), None);
    let mut other = body.clone();
    other["search"]["seed"] = json!(44);
    assert!(s.lookup(&lookup(true, &other)).is_err());
    assert!(s.request.is_some() && s.run.is_none());
    assert_eq!(s.lookup(&lookup(true, &body)).unwrap().as_deref(), Some("0123456789abcdef"));
    assert!(s.request.is_none() && s.running() && s.locked());
    let mut foreign = caps();
    foreign["namespace_id"] = json!("fedcba9876543210fedcba9876543210");
    assert!(s.bind(BASE, &foreign).is_err());
    let job = |spec: &Value| {
        json!({"job_id": "0123456789abcdef", "status": "stopped", "progress": null, "best": null, "result": null,
               "error": "Stopped before a candidate was recorded", "spec": spec, "search": body["search"],
               "created_at": 1.0, "finished_at": 2.0, "persistence_error": null})
    };
    let mut changed = body["spec"].clone();
    changed["points"] = json!(81);
    assert!(s.admit_job(job(&changed)).is_err());
    assert!(s.running());
    s.admit_job(job(&body["spec"])).unwrap();
    assert!(!s.locked() && s.run.as_ref().unwrap().status == "stopped");
    assert!(html(&s).contains("data-filter-status=\"stopped\""));
    assert!(s.mark_gone().contains("0123456789abcdef"));
    assert!(s.run.is_none());
}

#[test]
fn start_acknowledgment_requires_exact_client_request_id_without_releasing_pending_owner() {
    let mut s = cascade_session();
    s.bind(BASE, &caps()).unwrap();
    let id = "a".repeat(32);
    let body = s.begin_search(&id).unwrap();
    let pending = s.persist().unwrap();
    let mut ack = json!({"job_id":"0123456789abcdef", "status":"running"});
    assert!(s.accept_start(&ack).is_err());
    assert_eq!(s.persist().unwrap(), pending);
    assert!(s.locked() && s.run.is_none() && s.request.as_ref().unwrap().body == body);
    ack["client_request_id"] = json!("b".repeat(32));
    assert!(s.accept_start(&ack).is_err());
    assert_eq!(s.persist().unwrap(), pending);
    ack["client_request_id"] = json!(id);
    s.accept_start(&ack).unwrap();
    assert!(s.request.is_none() && s.running() && s.locked());
    assert_eq!(s.run.as_ref().unwrap().client_request_id.as_deref(), Some(id.as_str()));
}

#[test]
fn unconfigured_runtime_is_never_ready() {
    let mut s = cascade_session();
    let unavailable = json!({"schema": contract::CAPABILITIES_SCHEMA, "available": false, "reason": "Filter service is not installed"});
    assert!(!s.bind(BASE, &unavailable).unwrap());
    assert!(!s.search_ready() && s.owner.is_none());
    assert!(s.start_problems().iter().any(|p| p.contains("Filter service is not installed")));
    assert!(s.begin_search(&"c".repeat(32)).is_err());
    let mut incomplete = caps();
    incomplete["supports_client_request_id"] = json!(false);
    assert!(s.bind(BASE, &incomplete).is_err());
    assert!(html(&s).contains("data-action=\"filter-start\" disabled"));
}

#[test]
fn pasted_documents_open_as_drafts_without_importing_results() {
    let mut s = cascade_session();
    let portable = s.work.portable().unwrap();
    let mut other = Session::default();
    other.import(&portable).unwrap();
    assert_eq!(other.work.draft, s.work.draft);
    assert!(other.work.previous.is_some());
    s.evaluate_seed().unwrap();
    let candidate = s.shown().unwrap().candidate.clone();
    let mut fresh = Session::default();
    fresh.import(&json!({"spec": small_cascade(), "candidate": candidate}).to_string()).unwrap();
    assert_eq!(fresh.work.draft.design.as_ref(), Some(&candidate["design"]));
    assert!(fresh.local.is_none() && fresh.shown().is_none());
    assert!(fresh.import("not: [a, filter document").is_err());
    assert!(fresh.import(&json!({"spec": small_cascade(), "unknown": 1}).to_string()).is_err());
}
