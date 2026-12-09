use metaclaw_amplifier::t1::protocol as p;
use serde_json::{Value, json};
#[test]
fn exact_lattice_endpoints_and_declarations() {
    let baseline = json!({"cq_ff":40,"lq_ph":46,"vcc_v":30,"vbias_v":10});
    assert_eq!(
        p::point(&baseline).unwrap(),
        json!({"cq_ff":45.,"lq_ph":96.,"vcc_v":1.5,"vbias_v":1.1})
    );
    assert_eq!(p::indices(&p::point(&baseline).unwrap()).unwrap(), baseline);
    let mut altered = p::point(&baseline).unwrap();
    altered["vcc_v"] = json!(1.5000000000000002);
    assert!(p::indices(&altered).is_err());
    assert_eq!(
        p::point_key(&baseline).unwrap(),
        "cq_ff=450;lq_ph=960;vcc_v=1500;vbias_v=1100"
    );
    assert_eq!(p::FREQUENCIES.len(), 14);
    assert_eq!(
        p::frozen("ado", 120).unwrap()["native"]["attempt_limit"],
        38
    );
    assert_eq!(
        p::frozen("control", 120).unwrap()["model_compute"]["service"],
        "none"
    );
}
#[test]
fn charged_whole_program_and_stage_storage_are_distinct() {
    let ado = p::allocation("ado", "t1ado_fixture", "2026-10-13T00:00:00.000Z", 120).unwrap();
    assert_eq!(ado["families"], json!({"t1_trial":38,"model":18}));
    assert_eq!(ado["total_seconds"], 6180);
    assert_eq!(
        p::program_arithmetic(120).unwrap()["native_attempt_total"],
        89
    );
    assert_eq!(
        p::stage_allocation("verify", "verify", "time").unwrap()["families"],
        json!({"t1_verify":2,"qualification":8})
    );
    let cap = 2_147_483_648 - 33_554_432 - 67_108_864;
    assert!(p::launch_storage_admissible(cap));
    assert!(!p::launch_storage_admissible(cap + 1));
    assert!(!p::launch_storage_admissible(u64::MAX));
}
#[test]
fn plan_selects_only_offered_own_arm_experiments_not_electrical_values() {
    let v = json!({"schema":p::PLAN_SCHEMA,"parent_candidate_id":"parent","start_trial_id":"own_trial","controls":["vbias_v","cq_ff"],"initial_step":4,"hypothesis":"Inspect input match"});
    let offered = vec!["own_trial".into()];
    assert_eq!(
        p::parse_plan(&v, "parent", &offered).unwrap()["controls"],
        json!(["cq_ff", "vbias_v"])
    );
    for (key, val) in [
        ("start_trial_id", json!("other_arm")),
        ("initial_step", json!(4.)),
        ("initial_step", json!(3)),
        ("controls", json!(["cq_ff", "cq_ff"])),
        ("hypothesis", json!("line\nfeed")),
    ] {
        let mut b = v.clone();
        b[key] = val;
        assert!(p::parse_plan(&b, "parent", &offered).is_err(), "{key}");
    }
    let mut b = v.clone();
    b["cq_ff"] = json!(45.);
    assert!(p::parse_plan(&b, "parent", &offered).is_err());
    assert!(p::parse_plan(&v, "stale", &offered).is_err());
}
#[test]
#[ignore = "Reads original Python contract output, no native or model execution"]
fn original_protocol_fixture() {
    let path = std::env::var("METACLAW_T1_PROTOCOL_ORACLE").expect("oracle path");
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for a in ["ado", "control"] {
        for t in [1, 90, 120, 180, 600] {
            let key = format!("{a}-{t}");
            assert_eq!(p::frozen(a, t).unwrap(), v["frozen"][&key]);
            assert_eq!(
                p::allocation(a, "campaign", "2026-10-13T00:00:00.000Z", t).unwrap(),
                v["allocation"][&key]
            );
        }
    }
    assert_eq!(p::storage_arithmetic(), v["storage"]);
    assert_eq!(p::program_arithmetic(120).unwrap(), v["program"]);
    for row in v["points"].as_array().unwrap() {
        assert_eq!(p::point(&row["indices"]).unwrap(), row["point"]);
        assert_eq!(p::point_key(&row["indices"]).unwrap(), row["key"]);
        assert_eq!(p::indices(&row["point"]).unwrap(), row["indices"]);
    }
    assert_eq!(
        p::plan_schema("parent", &["trial".into()]).unwrap(),
        v["plan_schema"]
    );
}
