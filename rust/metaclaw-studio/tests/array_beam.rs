use metaclaw_studio::array4x4::{
    Session,
    beam::{self, Pending, Record},
};
use serde_json::{Value, json};
fn completed(s: &mut Session) -> Record {
    let w = s.work_mut();
    let req = beam::make_request(w, "fixture-request", "evaluate_word", 30.0, -20.0, 60.0).unwrap();
    let mut result=metaclaw_rfdesign::beam::evaluate_beam_analytical(w.project(),&json!({"target":{"theta_rad":req["request"]["theta_rad"],"phi_rad":req["request"]["phi_rad"]},"frequency_hz":req["request"]["frequency_hz"],"phase_bits":req["phase_bits"]})).unwrap();
    result["job_id"] = json!("123456abcdef");
    result["result_id"] = json!("result_123456abcdef");
    result["created_at"] = json!("2026-10-14T00:00:00.000Z");
    let record = Record {
        project: w.project().clone(),
        result,
    };
    record.validate().unwrap();
    let job = json!({"job_id":"123456abcdef","run_id":"123456abcdef","design_id":w.id(),"design_revision_id":w.revision(),"operation":"beam","job_kind":"beam","state":"succeeded","status":"succeeded"});
    w.beam.pending = Some(Pending {
        runtime_base: "http://127.0.0.1:8530".into(),
        namespace_id: "0123456789abcdef0123456789abcdef".into(),
        design_id: w.id().into(),
        request: req,
        job: Some(job),
    });
    record
}
#[test]
fn exact_record_drafts_reload_and_historical_word_are_independent() {
    let mut s = Session::default();
    s.work_mut()
        .record_input("beam:theta_deg".into(), "30.0".into());
    let record = completed(&mut s);
    let p = s.work().project().clone();
    let source = s.work().source.clone();
    s.work_mut().beam.accept(record.clone()).unwrap();
    s.work_mut().bits[3] = 1;
    let raw = s.persist().unwrap();
    let mut reopened = Session::restore(&raw).unwrap();
    assert_eq!(reopened.work().beam.draft["theta_deg"], "30.0");
    assert_eq!(
        reopened.work().beam.selected().unwrap().result,
        record.result
    );
    assert_eq!(reopened.work().project(), &p);
    assert_eq!(reopened.work().bits[3], 1);
    reopened
        .work_mut()
        .bind(
            "http://127.0.0.1:8530",
            "0123456789abcdef0123456789abcdef",
            &source,
        )
        .unwrap();
    reopened
        .work_mut()
        .adopt_current(
            "http://127.0.0.1:8530",
            "0123456789abcdef0123456789abcdef",
            &source,
        )
        .unwrap();
    assert_eq!(reopened.work().beam.records.len(), 1);
    let book = beam::codebook(reopened.work().project(), &reopened.work().beam).unwrap();
    assert_eq!(book["entries"][0]["physical_rf_evidence"], false);
    assert_eq!(book["entries"][0]["word"], 0);
    assert_eq!(
        book["entries"][0]["bit_table"].as_array().unwrap().len(),
        16
    );
    let csv = beam::pattern_csv(&record, "x_cut").unwrap();
    assert_eq!(csv.lines().count(), 186);
    assert!(csv.contains("not physical RF"));
    if let Ok(out) = std::env::var("METACLAW_BEAM_UI_OUTPUT") {
        let out = std::path::Path::new(&out);
        std::fs::create_dir_all(out).unwrap();
        for (name, value) in [
            ("project.json", p),
            ("result.json", record.result),
            ("codebook.json", book),
            ("physical.json", reopened.work().physical().clone()),
        ] {
            std::fs::write(out.join(name), serde_json::to_vec(&value).unwrap()).unwrap();
        }
        std::fs::write(out.join("cut.csv"), csv).unwrap();
    }
}
#[test]
fn mismatched_native_claim_and_request_are_refused_without_replacing_drafts() {
    let mut s = Session::default();
    let mut record = completed(&mut s);
    let before = s.persist().unwrap();
    record.result["physical_rf_evidence"] = json!(true);
    assert!(s.work_mut().beam.accept(record).is_err());
    assert_eq!(s.persist().unwrap(), before);
    let mut record = completed(&mut s);
    record.result["requested"]["theta_rad"] = json!(0.6);
    assert!(s.work_mut().beam.accept(record).is_err());
    assert_eq!(s.work().beam.records.len(), 0);
    let raw = s.persist().unwrap();
    let mut altered: Value = serde_json::from_str(&raw).unwrap();
    let id = s.selected_design.clone();
    altered["designs"][&id]["beam"]["pending"]["job"]["design_revision_id"] = json!("rev_9999");
    assert!(Session::restore(&altered.to_string()).is_err());
}
