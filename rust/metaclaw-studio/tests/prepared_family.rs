use metaclaw_studio::prepared_family::{self as pf, Pending, Session};
use serde_json::{Value, json};

const BASE: &str = "http://127.0.0.1:8520";
const NS: &str = "prepared-test-owner";
fn catalogue() -> Value {
    json!({"schema":"metaclaw.harp-whole-device-families/1","namespace_id":NS,"request_identity":"client_request_id/1","families":[{"family_id":"fixture","query_schema":pf::WINDOW,"available":true,"width_bounds_mm":[1,20],"rank":2,"full_dimension":3,"frequencies_hz":[1e9,2e9],"geometry":{},"device":"cpu","accuracy_scope":{}}]})
}
fn session() -> Session { let mut s=Session::default();s.admit_catalog_for(catalogue(),BASE).unwrap();s }
fn pending() -> Session {
    let mut s=session();let id="1".repeat(32);let mut request=s.request().unwrap();request["client_request_id"]=json!(id);
    s.pending=Some(Pending{id,base:BASE.into(),namespace:NS.into(),request,missing:false});s
}
#[test]
fn pending_ownership_is_durable_exact_and_never_implicitly_replaced() {
    let mut s=pending();let raw=s.persist().unwrap();let restored=Session::restore(&raw).unwrap();assert!(restored.locked());
    assert!(s.edit("width","12".into()).is_err());assert!(s.admit_catalog_for(catalogue(),"http://127.0.0.1:9999").is_err());
    let mut wrong=catalogue();wrong["namespace_id"]=json!("other");assert!(s.admit_catalog_for(wrong,BASE).is_err());
    assert_eq!(s.persist().unwrap(),raw);
    for kind in 0..5 {let mut bad=serde_json::from_str::<Value>(&raw).unwrap();match kind{0=>bad["pending"]["request"]["query"]["width_mm"]=json!(12),1=>bad["pending"]["id"]=json!("2".repeat(32)),2=>bad["owner_base"]=json!("elsewhere"),3=>bad["pending"]["request"]["settings"]["seconds"]=json!(10),_=>bad["pending"]["namespace"]=json!("")};assert!(Session::restore(&bad.to_string()).is_err());}
}
#[test]
fn catalog_history_and_input_edits_are_atomic() {
    let mut s=session();let raw=s.persist().unwrap();let mut invalid=catalogue();invalid["families"][0]["width_bounds_mm"]=json!([2,1]);assert!(s.admit_catalog_for(invalid,BASE).is_err());assert_eq!(s.persist().unwrap(),raw);
    let row=json!({"id":"2".repeat(32),"status":"failed","query":s.request().unwrap()["query"],"created_at":"2026-10-14T00:00:00.000Z","namespace_id":NS});
    s.admit_history(json!({"namespace_id":NS,"jobs":[row.clone()]}),BASE).unwrap();let saved=s.persist().unwrap();
    assert!(s.admit_history(json!({"namespace_id":NS,"jobs":[row.clone(),row.clone()]}),BASE).is_err());assert_eq!(s.persist().unwrap(),saved);
    assert!(s.admit_history(json!({"namespace_id":"foreign","jobs":[]}),BASE).is_err());
    s.edit("width","-".into()).unwrap();assert!(s.request().is_err());assert_eq!(Session::restore(&s.persist().unwrap()).unwrap().width,"-");
    s.admit_catalog_for(catalogue(),"http://127.0.0.1:9999").unwrap();assert!(s.history.is_empty());assert_eq!(s.width,"-");
}
#[test]
fn cancelling_remains_locked_and_requires_exact_acknowledgement() {
    let mut s=pending();let p=s.pending.clone().unwrap();let mut j=json!({"id":p.id,"client_request_id":p.id,"namespace_id":NS,"status":"cancelling","query":p.request["query"],"settings":p.request["settings"]});
    let raw=s.persist().unwrap();j["client_request_id"]=json!("0".repeat(32));assert!(s.admit_job(j.clone(),BASE,false).is_err());assert_eq!(s.persist().unwrap(),raw);
    j["client_request_id"]=json!(p.id);s.admit_job(j,BASE,false).unwrap();assert!(s.locked());assert!(s.pending.is_none());assert!(s.edit("mode","direct".into()).is_err());assert!(Session::restore(&s.persist().unwrap()).unwrap().locked());
}
// Explicit retained-data gate. Paths are supplied by the owning campaign; this
// test never launches a runtime or numerical worker.
#[test]
#[ignore = "requires retained original harmonic and finite-window job JSON paths"]
fn retained_original_jobs_reopen_exact_spectra_and_response_geometry() {
    for name in ["PREPARED_HARMONIC_JOB","PREPARED_WINDOW_JOB"] {
        let path=std::env::var(name).expect(name);let value:Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();let job=value.get("job").unwrap_or(&value).clone();pf::job(&job).unwrap();
        let ns=job["namespace_id"].as_str().unwrap();let mut s=Session::default();s.admit_catalog_for(json!({"schema":"metaclaw.harp-whole-device-families/1","namespace_id":ns,"families":[]}),BASE).unwrap();
        s.admit_job(job.clone(),BASE,true).unwrap();let raw=s.persist().unwrap();let reopened=Session::restore(&raw).unwrap();assert_eq!(reopened.job.as_ref().unwrap(),&job);
        let html=pf::render(&reopened,false,"",false);assert!(html.contains("data-family-recorded-geometry"));assert!(html.contains("Complex S11"));assert!(html.contains("Impedance"));
        for field in ["s11","impedance_ohm","frequencies_hz"] {assert_eq!(reopened.job.as_ref().unwrap()["result"][field],job["result"][field]);}
        let mut bad=job.clone();bad["result"]["query"]["width_mm"]=json!(123.);assert!(pf::job(&bad).is_err());
        let mut edited=reopened;edited.edit("width","11".into()).unwrap();assert!(edited.job.is_none());assert!(!pf::render(&edited,false,"",false).contains("data-family-recorded-geometry"));
    }
}
