use metaclaw_contracts::hemisphere as contract;
use metaclaw_studio::{
    hemisphere::{self, Session, Workspace},
    metasurface::Draft,
};
use serde_json::{Value, json};

fn edit(path: &str, value: &str) -> Draft {
    [(path.into(), value.into())].into()
}
fn record() -> Value {
    let mut scene = contract::default_scene();
    scene["shell"]["inner_radius_m"] = json!(0.02);
    scene["shell"]["nominal_pitch_m"] = json!(0.002);
    let count = contract::layout(&scene).unwrap().patches;
    let points: Vec<_> = scene["observation"]["offsets_m"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1, 2].map(|i| scene["target_m"][i].as_f64().unwrap() + p[i].as_f64().unwrap()))
        .collect();
    let n = points.len();
    json!({"schema":contract::RESULT_SCHEMA,"run_id":"recorded_01","candidate_id":"candidate-1","scene":scene,"source_scene":scene,
        "fidelity":"analytical","requested_solver":"analytical","action":"evaluate",
        "candidate":{"schema":contract::CANDIDATE_SCHEMA,"id":"candidate-1","representation":"quantized_hemisphere_shell_height_function","control":"design","coefficients_rad":scene["design"]["coefficients_rad"]},
        "evaluation":{"physical_patch_count":count,"evaluated_patch_count":count,"full_surface_evaluated":true,"full_wave":false,"surface_rule":"spherical_ring_exact_area_midpoint","elapsed_seconds":0.,"probe_count":n},
        "observation":{"points_m":points,"bare":{"real":vec![1.;n],"imag":vec![0.;n]},"lens":{"real":vec![1.;n],"imag":vec![1.;n]}},
        "metrics":{"target_intensity":2.,"bare_target_intensity":1.,"local_slab_transmission_fraction":0.5,"target_enhancement_dB":3.01029995664},
        "geometry_preview":contract::geometry_preview(&scene,3,4).unwrap(),
        "provenance":{"scientific_validation":false,"calibrated":false,"method":"Synthetic contract fixture, no solver"},
        "limitations":["Synthetic values; no physical qualification"],"artifacts":["result.yaml","fields.csv"]})
}

fn runtime_job(scene: &Value, status: &str) -> (Value, Value) {
    let input = json!({"client_request_id":"00112233445566778899aabbccddeeff","run_id":"recorded_01","scene":scene,"action":"evaluate","solver":"analytical","search_mode":"ado","dispatch_counter":1,"source_binding":{"declared_candidate":"test-only"}});
    let job = json!({"run_id":"recorded_01","status":status,"scene_revision":scene["revision"],"created_at":"2026-10-13T00:00:00.000Z","action":"evaluate","solver":"analytical","search_mode":"ado","dispatch_counter":1,"source_binding":input["source_binding"],"thread_joined":(["succeeded","cancelled","failed"].contains(&status)),"outputs_verified":status=="succeeded"});
    (job, input)
}

#[test]
fn runtime_uncertainty_survives_storage_and_requires_exact_input() {
    let mut s = Session::default();
    s.begin("http://127.0.0.1:8520", "00112233445566778899aabbccddeeff")
        .unwrap();
    assert!(s.editable().is_err());
    let raw = serde_json::to_string(&s).unwrap();
    let mut s: Session = serde_json::from_str(&raw).unwrap();
    s.validate().unwrap();
    assert_eq!(
        s.pending_request("http://127.0.0.1:8520").unwrap()["client_request_id"],
        "00112233445566778899aabbccddeeff"
    );
    assert!(s.pending_request("http://127.0.0.1:8521").is_err());
    let (job, mut input) = runtime_job(&s.workspace.draft, "running");
    input["scene"]["name"] = json!("Wrong saved input");
    assert!(
        s.accept("http://127.0.0.1:8520", job.clone(), &input)
            .is_err()
    );
    assert!(s.owner.as_ref().unwrap().awaiting_acceptance);
    input["scene"] = s.workspace.draft.clone();
    input["client_request_id"] = json!("ffffffffffffffffffffffffffffffff");
    assert!(
        s.accept("http://127.0.0.1:8520", job.clone(), &input)
            .is_err()
    );
    input["client_request_id"] = json!("00112233445566778899aabbccddeeff");
    assert!(
        s.accept("http://127.0.0.1:8521", job.clone(), &input)
            .is_err()
    );
    s.accept("http://127.0.0.1:8520", job, &input).unwrap();
    assert!(!s.owner.as_ref().unwrap().awaiting_acceptance);
    assert!(s.pending_request("http://127.0.0.1:8520").is_err());
    assert!(s.editable().is_err());
}

#[test]
fn runtime_result_requires_owner_completion_and_keeps_draft_independent() {
    let result = record();
    let mut s = Session {
        workspace: Workspace {
            draft: result["source_scene"].clone(),
            ..Default::default()
        },
        ..Default::default()
    };
    s.begin("http://localhost:8520", "00112233445566778899aabbccddeeff")
        .unwrap();
    let (job, input) = runtime_job(&s.workspace.draft, "running");
    s.accept("http://localhost:8520", job, &input).unwrap();
    assert!(s.admit_result(result.clone()).is_err());
    let (job, input) = runtime_job(&s.workspace.draft, "succeeded");
    s.accept("http://localhost:8520", job, &input).unwrap();
    let mut wrong = result.clone();
    wrong["run_id"] = json!("other_run");
    assert!(s.admit_result(wrong).is_err());
    s.admit_result(result.clone()).unwrap();
    assert_eq!(s.workspace.selected_result, Some(result));
    s.workspace
        .apply(&edit("/design/coefficients_rad/0", "0.1"))
        .unwrap();
    assert!(!s.workspace.current());
    s.validate().unwrap();
}

#[test]
fn runtime_cancellation_and_interruption_do_not_imply_completion() {
    let mut s = Session::default();
    s.begin("http://localhost:8520", "00112233445566778899aabbccddeeff")
        .unwrap();
    for status in ["running", "cancelling", "interrupted", "cancelled"] {
        let (job, input) = runtime_job(&s.workspace.draft, status);
        s.accept("http://localhost:8520", job, &input).unwrap();
        assert_eq!(s.editable().is_ok(), status == "cancelled");
    }
    let mut retained = Session::default();
    let (job, mut input) = runtime_job(&retained.workspace.draft, "running");
    retained.workspace.job = Some(job.clone());
    let mut other = job;
    other["run_id"] = json!("another_job");
    input["run_id"] = json!("another_job");
    assert!(
        retained
            .accept("http://localhost:8520", other, &input)
            .is_err()
    );
}

#[test]
fn runtime_readiness_requires_original_family_and_analytical_contract() {
    use metaclaw_studio::hemisphere_jobs::capability;
    let mut caps = json!({"schema":"metahz.lens-capabilities/v1","ready":true,"hemisphere_radome":{"supported":true,"scene_schema":contract::SCHEMA,"result_schema":contract::RESULT_SCHEMA,"full_wave":false},"solvers":{"analytical":{"supported":true}}});
    capability(&caps).unwrap();
    assert!(metaclaw_studio::hemisphere_jobs::submission_capability(&caps).is_err());
    caps["supports_client_request_id"] = json!(true);
    metaclaw_studio::hemisphere_jobs::submission_capability(&caps).unwrap();
    caps["ready"] = json!(false);
    caps["available"] = json!(true);
    assert!(capability(&caps).is_err());
    caps["ready"] = json!(true);
    caps["hemisphere_radome"]["full_wave"] = json!(true);
    assert!(capability(&caps).is_err());
}

#[test]
fn default_contract_and_bounded_geometry_are_shared_with_runtime() {
    let w = Workspace::default();
    w.validate().unwrap();
    let l = contract::layout(&w.draft).unwrap();
    assert_eq!((l.rings, l.patches), (6262, 99_860_316));
    let html = hemisphere::render(&Session::default(), "", "", false);
    assert!(html.contains("99860316 physical patches"));
    assert!(html.contains("Target direction; distance 3000.000000 m"));
    assert!(html.contains("Compact phase and shell design"));
    assert!(html.len() < 200_000);
    let csv = hemisphere::geometry_csv(&w, false).unwrap();
    assert!(csv.lines().count() <= 545);
    let first = csv.lines().nth(1).unwrap().split(',').collect::<Vec<_>>();
    let patch = contract::patch_samples(&w.draft, &[first[0].parse().unwrap()])
        .unwrap()
        .remove(0);
    assert_eq!(first[12].parse::<f64>().unwrap(), patch.phase_rad);
    assert_eq!(first[13].parse::<f64>().unwrap(), patch.thickness_m);
}

#[test]
fn physical_and_phase_edits_commit_atomically_or_retain_input() {
    let mut w = Workspace::default();
    let before = w.export().unwrap();
    let mut pending = edit("/name", "Retained phase draft");
    pending.insert("/design/coefficients_rad/0".into(), "0.05".into());
    assert!(w.apply(&pending).is_err());
    assert_eq!(w.export().unwrap(), before);
    pending.insert("/design/coefficients_rad/0".into(), "0.1".into());
    w.apply(&pending).unwrap();
    assert_eq!(w.draft["revision"], 2);
    assert_eq!(w.draft["design"]["coefficients_rad"][0], 0.1);
    assert!(!w.apply(&pending).unwrap());
    for (p, v) in [
        ("/source_m", "0,0,2.49"),
        ("/shell/nominal_pitch_m", "0.000001"),
        ("/design/bounds_rad/0/0", "1.0"),
        ("/optimization/max_memory_mb", "12"),
        ("/solver/fidelity", "full_wave"),
    ] {
        let before = w.export().unwrap();
        assert!(w.apply(&edit(p, v)).is_err(), "{p}");
        assert_eq!(w.export().unwrap(), before);
    }
    w.apply(&edit("/frequency_Hz", "61000000000")).unwrap();
    assert_eq!(
        w.draft["material"]["reference_frequency_Hz"],
        w.draft["frequency_Hz"]
    );
}

#[test]
fn named_presets_keep_edits_on_same_selection_switch_and_copy() {
    let mut w = Workspace::default();
    w.save_preset("First").unwrap();
    let first = w.selected_preset_id.clone();
    w.apply(&edit("/design/coefficients_rad/0", "0.1")).unwrap();
    let revision = w.draft["revision"].clone();
    w.select_preset(&first).unwrap();
    assert_eq!(w.draft["revision"], revision);
    assert_eq!(w.draft["design"]["coefficients_rad"][0], 0.1);
    w.save_preset("Second").unwrap();
    w.apply(&edit("/design/coefficients_rad/0", "0.2")).unwrap();
    let second = w.selected_preset_id.clone();
    w.select_preset(&first).unwrap();
    assert_eq!(w.draft["design"]["coefficients_rad"][0], 0.1);
    w.select_preset(&second).unwrap();
    assert_eq!(w.draft["design"]["coefficients_rad"][0], 0.2);
    w.select_preset(hemisphere::PRESET).unwrap();
    w.apply(&edit("/name", "Edited built-in")).unwrap();
    assert!(w.select_preset(&first).unwrap_err().contains("Save"));
    assert_eq!(w.draft["name"], "Edited built-in");
    let reopened = Workspace::import(&w.export().unwrap()).unwrap();
    assert_eq!(reopened.draft, w.draft);
    assert_eq!(
        reopened.presets[1].scene["design"]["coefficients_rad"][0],
        0.2
    );
}

#[test]
fn results_retain_exact_owner_fields_phase_and_portable_bytes() {
    let r = record();
    let mut w = Workspace::import(&r.to_string()).unwrap();
    assert!(w.current());
    w.apply(&edit("/design/coefficients_rad/0", "0.1")).unwrap();
    assert!(!w.current());
    assert_eq!(w.selected_result.as_ref().unwrap(), &r);
    let reopened = Workspace::import(&w.export().unwrap()).unwrap();
    assert_eq!(reopened.selected_result.as_ref().unwrap(), &r);
    let html = hemisphere::render(
        &Session {
            workspace: reopened,
            pane: "results".into(),
            ..Default::default()
        },
        "",
        "",
        false,
    );
    assert!(html.contains("0.785398163"));
    assert!(html.contains("editable draft differs"));
    assert!(html.contains("full wave: no"));
    let csv = hemisphere::csv(&w).unwrap();
    assert_eq!(csv.lines().count(), 8);
    assert!(csv.lines().nth(1).unwrap().ends_with(",1.0,0.0,1.0,1.0"));
    assert_ne!(
        hemisphere::geometry_csv(&w, false).unwrap(),
        hemisphere::geometry_csv(&w, true).unwrap()
    );
}

#[test]
fn partial_mislabeled_or_cross_bound_records_refuse() {
    for (p, v) in [
        ("/run_id", json!("../other")),
        ("/candidate_id", json!("wrong")),
        ("/source_scene/revision", json!(2)),
        ("/evaluation/evaluated_patch_count", json!(1)),
        ("/evaluation/full_wave", json!(true)),
        ("/observation/lens/real", json!([1.])),
        ("/metrics/target_intensity", json!(9.)),
        ("/provenance/scientific_validation", json!(true)),
    ] {
        let mut r = record();
        *r.pointer_mut(p).unwrap() = v;
        assert!(Workspace::import(&r.to_string()).is_err(), "{p}");
    }
    let mut w = Workspace::import(&record().to_string()).unwrap();
    w.selected_run_id = Some("another_owner".into());
    assert!(w.validate().is_err());
}

#[test]
fn active_job_guards_and_both_families_pending_drafts_survive_reload() {
    // The general lens workspace was retired (TEST-016); a saved envelope's
    // lens fields are carried through reload unchanged beside the hemisphere.
    let mut session = metaclaw_studio::metasurface::Session::default();
    session.retired.insert(
        "pending".into(),
        json!({"/tx/counts/0": "invalid general input"}),
    );
    session.hemisphere.pending = edit("/design/coefficients_rad/0", "0.05");
    session.hemisphere.section = "phase".into();
    session.hemisphere.pane = "results".into();
    session.hemisphere.workspace.job = Some(json!({"run_id":"unresolved_01","status":"running"}));
    let hemisphere_before = serde_json::to_value(&session.hemisphere).unwrap();
    let reopened =
        metaclaw_studio::metasurface::Session::restore(&session.persist().unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(&reopened.hemisphere).unwrap(),
        hemisphere_before
    );
    assert_eq!(reopened.retired, session.retired);
    let mut unknown = serde_json::to_value(&session).unwrap();
    unknown["not_a_lens_field"] = json!(1);
    assert!(metaclaw_studio::metasurface::Session::restore(&unknown.to_string()).is_err());
    assert_eq!(reopened.hemisphere.pending, session.hemisphere.pending);
    let mut w = reopened.hemisphere.workspace;
    let before = w.export().unwrap();
    assert!(
        w.apply(&edit("/name", "changed"))
            .unwrap_err()
            .contains("owner readback")
    );
    assert!(w.save_preset("changed").is_err());
    assert!(w.select_preset(hemisphere::PRESET).is_err());
    assert_eq!(w.export().unwrap(), before);
}

#[test]
fn text_is_escaped_in_html_and_formula_safe_in_csv() {
    let mut r = record();
    r["candidate_id"] = json!("=cmd,<script>alert(1)</script>");
    r["candidate"]["id"] = r["candidate_id"].clone();
    let w = Workspace::import(&r.to_string()).unwrap();
    assert!(hemisphere::csv(&w).unwrap().contains("\"'=cmd,"));
    let html = hemisphere::render(
        &Session {
            workspace: w,
            pane: "results".into(),
            ..Default::default()
        },
        "</textarea><script>x</script>",
        "",
        false,
    );
    assert!(!html.contains("<script>"));
    assert!(html.contains("&lt;script&gt;"));
}
