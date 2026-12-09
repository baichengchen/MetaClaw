//! Admission and protobuf conformance tests. These tests never start AEDT.
use metaclaw_hfss::native::{PREPARATION_SCHEMA, Preparation, wire as w};
use prost::Message;
use serde_json::json;

fn input() -> Preparation {
    serde_json::from_value(json!({"schema":PREPARATION_SCHEMA,"run_root":std::env::current_dir().unwrap().join("tmp/native-test-only"),
        "project_name":"OwnedProject","design_name":"HFSS","solution_type":"DrivenModal",
        "objects":[{"name":"Block","origin_m":[0.,0.,0.],"size_m":[0.001,0.002,0.003],"material":"copper","solve_inside":true}]})).unwrap()
}
#[test]
fn valid_explicit_si_request() {
    input().validate().unwrap();
}
#[test]
fn rejects_arbitrary_material_without_substitution() {
    let mut x = input();
    x.objects[0].material = "pla".into();
    assert!(x.validate().is_err());
}
#[test]
fn rejects_duplicate_names() {
    let mut x = input();
    x.objects.push(x.objects[0].clone());
    assert!(x.validate().is_err());
}
#[test]
fn rejects_nonfinite_origin() {
    let mut x = input();
    x.objects[0].origin_m[0] = f64::NAN;
    assert!(x.validate().is_err());
}
#[test]
fn rejects_nonpositive_size() {
    for n in [0., -1., f64::INFINITY] {
        let mut x = input();
        x.objects[0].size_m[0] = n;
        assert!(x.validate().is_err());
    }
}
#[test]
fn rejects_path_traversal() {
    let mut x = input();
    x.run_root = x.run_root.join("../escape");
    assert!(x.validate().is_err());
}
#[test]
fn rejects_relative_path() {
    let mut x = input();
    x.run_root = "tmp/relative".into();
    assert!(x.validate().is_err());
}
#[test]
fn rejects_path_budget() {
    let mut x = input();
    x.run_root = x.run_root.join("a".repeat(220));
    assert!(x.validate().is_err());
}
#[test]
fn rejects_unknown_fields() {
    let mut x = serde_json::to_value(input()).unwrap();
    x["analyze"] = json!(true);
    assert!(serde_json::from_value::<Preparation>(x).is_err());
}
#[test]
fn rejects_non_driven_modal() {
    let mut x = input();
    x.solution_type = "Eigenmode".into();
    assert!(x.validate().is_err());
}
#[test]
fn exact_string_and_bool_vendor_tags() {
    assert_eq!(w::value(json!("x")).unwrap().encode_to_vec(), [26, 1, 120]);
    assert_eq!(w::value(json!(true)).unwrap().encode_to_vec(), [32, 1]);
}
#[test]
fn nested_variant_roundtrip() {
    let v = json!(["NAME:Box", true, 0.125, ["copper", false]]);
    assert_eq!(w::json_value(&w::value(v.clone()).unwrap()).unwrap(), v);
}
#[test]
fn nonfinite_vendor_data_refused() {
    assert!(
        w::json_value(&w::AnValue {
            kind: Some(w::an_value::Kind::Number(f64::NAN))
        })
        .is_err()
    );
}
#[test]
fn arbitrary_json_objects_refused() {
    assert!(w::value(json!({"method":"Analyze"})).is_err());
}
#[test]
fn service_binding_exact() {
    let s = w::desktop();
    let r = w::Returned {
        value: Some(w::Variant {
            kind: Some(w::variant::Kind::Service(s)),
        }),
    };
    assert!(r.clone().service("wrong").is_err());
    assert!(r.service("aedt.desktop.DesktopIDL").is_ok());
}
#[test]
fn desktop_context_preserves_negative_ids() {
    let s = w::desktop();
    let c = s.context.unwrap();
    assert_eq!((c.project, c.design, c.extra_id), (-1, -1, -1));
    let bytes = c.encode_to_vec();
    assert_eq!(w::Context::decode(&*bytes).unwrap(), c);
}
#[test]
fn solve_is_refused_by_worker_before_opening_payload_or_launching_aedt() {
    use metaclaw_hfss::{Command, Operation};
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join(format!(
            "refuse-solve-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    std::fs::create_dir_all(&root).unwrap();
    let mut command = Command::new(Operation::SolveFresh, "request", "operation", "session");
    command.payload_ref = Some("payload-that-does-not-exist.json".into());
    command.expected_model_sha256 = Some("1".repeat(64));
    command.expected_source_sha256 = Some("2".repeat(64));
    command.output_scope_sha256 = Some("3".repeat(64));
    let input = root.join("command.json");
    let reply = root.join("reply.json");
    std::fs::write(&input, serde_json::to_vec(&command).unwrap()).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_metaclaw-hfss-native"))
        .arg("run")
        .arg(&input)
        .arg(&reply)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let result =
        metaclaw_hfss::decode_reply(&std::fs::read(&reply).unwrap(), Some(&command)).unwrap();
    assert_eq!(result.native_status, metaclaw_hfss::NativeStatus::NotRun);
    assert!(
        result
            .error
            .unwrap()
            .message
            .contains("separate explicit Analyze permission")
    );
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 2);
    std::fs::remove_dir_all(root).unwrap();
}
