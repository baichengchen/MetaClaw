use metaclaw_amplifier::t1::{campaign, circuit, metrics, protocol, records};
use serde_json::{Value, json};
fn input() -> Value {
    json!({"arm":"ado","campaign_id":"t1ado_test","pair_id":"pair_test","created_at":"2026-10-13T00:00:00.000Z","native_timeout_seconds":120,"model":"gemma4:e4b","endpoint":"http://127.0.0.1:11434","source_identity":{"contract_revision":protocol::REVISION,"model_revision":protocol::MODEL_REVISION,"ngspice_version":"ngspice-47","ngspice_executable":"C:/tools/ngspice.exe","study60_schema":"metahz.rfic-60ghz-circuit-study/1","proposal_bounds":{"cq_ff":[25.0,60.0],"lq_ph":[50.0,130.0],"vcc_v":[1.2,1.5],"vbias_v":[1.05,1.15]}},"snapshot":{"directory":"snapshot","comparison":"direct_byte_equality","maximum_bytes":67108864,"sources":["src/t1.rs"],"models":["ngspice/cornerHBT.lib"]}})
}
#[test]
fn campaign_refuses_rebudgeting_aliases_and_unsafe_snapshot() {
    let v = campaign::create(&input()).unwrap();
    assert_eq!(campaign::budget(&v).unwrap()["native_seconds"], 4560);
    for (path, x) in [
        (vec!["native", "attempt_limit"], json!(39)),
        (vec!["allocation", "families", "model"], json!(19)),
        (
            vec!["planner", "endpoint"],
            json!("http://example.com:11434"),
        ),
        (vec!["snapshot", "sources"], json!(["../foreign.rs"])),
        (vec!["id"], json!("t1ado_b00_foreign")),
        (vec!["created_at"], json!("2026-02-30T00:00:00.000Z")),
    ] {
        let mut c = v.clone();
        let mut t = &mut c;
        for p in path {
            t = &mut t[p];
        }
        *t = x;
        assert!(campaign::validate(&c).is_err());
    }
    let mut x = input();
    x["native_timeout_seconds"] = json!(600);
    assert!(campaign::create(&x).is_err());
    let mut x = v.clone();
    x["model_boundary"]["fixed_fixtures"]["R1_ohm"] = json!(5000);
    assert!(campaign::validate(&x).is_err());
}
#[test]
fn calendar_and_absolute_paths_are_checked_without_panics() {
    for s in [
        "",
        "a",
        "é",
        "2026-02-29T00:00:00.000Z",
        "2024-02-29T00:00:00.00Z",
        "2024-02-29T00:00:00.000+24:00",
    ] {
        assert!(campaign::timestamp(s).is_err(), "{s}");
    }
    for s in ["2024-02-29T23:59:59.999Z", "2026-10-13T00:00:00.000-07:00"] {
        campaign::timestamp(s).unwrap();
    }
    assert!(!campaign::absolute("C:relative.exe"));
    assert!(campaign::absolute("C:\\tools\\ngspice.exe"));
}
#[test]
fn undefined_stability_never_competes_and_metric_tampering_refuses() {
    let zero = json!(
        (0..14)
            .map(|_| vec![vec![json!({"re":0.0,"im":0.0}); 2]; 2])
            .collect::<Vec<_>>()
    );
    let m = metrics::from_network(&metrics::network(&zero).unwrap(), 0.02).unwrap();
    assert_eq!(m["stability_defined"], false);
    assert_eq!(m["feasible"], false);
    assert!(metrics::rank(&m).is_err());
    assert_eq!(
        metrics::classify(&json!([]), &m).unwrap(),
        "stability_undefined"
    );
    assert_eq!(
        metrics::classify(&json!(["invalid DC"]), &m).unwrap(),
        "model_limit_violation"
    );
    let mut changed = m.clone();
    changed["worst_normalized_violation"] = json!(0.);
    assert!(metrics::recheck(&changed).is_err());
}
#[test]
fn complete_native_deck_and_failure_precedence() {
    let d = circuit::deck(&json!({"cq_ff":40,"lq_ph":46,"vcc_v":30,"vbias_v":10})).unwrap();
    assert_eq!(d.matches("ac lin 1").count(), 28);
    assert!(d.contains("write reference_13_1.raw all"));
    assert_eq!(
        circuit::log_outcome("gmin stepping failed"),
        "native_nonconvergence"
    );
    assert_eq!(
        circuit::log_outcome("gmin stepping failed; unknown model"),
        "fatal"
    );
    assert_eq!(circuit::log_outcome("doAnalyses:"), "fatal");
}
#[test]
fn incomplete_comparison_cannot_claim_a_verdict() {
    assert!(records::comparison(&json!({"status":"completed"})).is_err());
    assert!(records::trial(&json!({"status":"completed"})).is_err());
}
