//! Original-reader differential data and saved-file admission. No AEDT launch.
use metaclaw_hfss::native::touchstone::{MAX_BYTES, ReadRequest, parse, parse_with_ports};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "network-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn request(&self) -> ReadRequest {
        ReadRequest {
            exports_root: self.0.clone(),
            relative_file: "network.s1p".into(),
            expected_port_count: 1,
            expected_port_names: None,
            expected_frequencies_hz: vec![60e9],
            require_native_medium_rows: false,
            declared_original_solve_id: "retained-source".into(),
            declared_solution: "Setup : Sweep".into(),
        }
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            fs::remove_dir_all(&self.0).unwrap();
        }
    }
}
const ONE: &str = "# GHz S RI R 50\n60 .25 -.5\n";

fn equivalent(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!(
                (a - b).abs() <= 2e-14 * b.abs().max(1.),
                "{path}: {a} versus {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                equivalent(a, b, &format!("{path}/{i}"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (k, b) in b {
                equivalent(
                    a.get(k).unwrap_or_else(|| panic!("missing {path}/{k}")),
                    b,
                    &format!("{path}/{k}"),
                );
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

#[test]
fn original_production_reader_differential_six_cases() {
    let cases: Value =
        serde_json::from_str(include_str!("fixtures/touchstone_original.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let network = parse(case["text"].as_str().unwrap()).unwrap();
        equivalent(
            &serde_json::to_value(network).unwrap(),
            &case["expected"],
            case["name"].as_str().unwrap(),
        );
    }
    let n = parse("# Hz S RI R 50\n1e9 1 2 3 4 5 6 7 8\n").unwrap();
    assert_eq!(
        n.s_pairs[0],
        vec![vec![[1., 2.], [5., 6.]], vec![[3., 4.], [7., 8.]]]
    );
}

#[test]
fn explicit_nport_rows_match_installed_network_writer_for_ri_ma_db() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/touchstone_nport_original.json")).unwrap();
    for row in fixture["cases"].as_array().unwrap() {
        let ports = row["port_count"].as_u64().unwrap() as usize;
        let text = row["text"].as_str().unwrap();
        let actual = parse_with_ports(text, ports).unwrap();
        equivalent(&json!(actual.s_pairs), &row["s_pairs"], "matrix");
        assert_eq!(json!(actual.port_names), row["port_names"]);
        equivalent(
            &json!(actual.frequencies_ghz),
            &row["frequencies_ghz"],
            "frequency",
        );
        assert_eq!(actual.format, row["format"]);
        assert!(
            parse(text).is_err(),
            "Legacy reader must not infer an unbound N-port matrix"
        );
    }
}

#[test]
fn nport_rejects_incomplete_matrices_extra_frequency_bad_rows_and_unbound_names() {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/touchstone_nport_original.json")).unwrap();
    let row = &fixture["cases"][3]; // four-port RI, two frequencies
    let text = row["text"].as_str().unwrap();
    let numeric: Vec<_> = text
        .lines()
        .filter(|s| !s.starts_with(['!', '#']) && !s.trim().is_empty())
        .collect();
    assert_eq!(numeric.len(), 8);
    for bad in [
        text.replacen(numeric[1], "", 1),
        text.replacen(numeric[1], &format!("60 {}", numeric[1]), 1),
        text.replacen(numeric[1], "NaN 0 0 0 0 0 0 0", 1),
        text.replacen(numeric[1], "! Gamma 0 1 0 1 0 1 0 1", 1),
        text.replacen(numeric[7], "", 1),
    ] {
        assert!(parse_with_ports(&bad, 4).is_err());
    }
    assert!(parse_with_ports(text, 3).is_err());
    assert!(parse_with_ports(text, 0).is_err());
    assert!(parse_with_ports(text, 33).is_err());
    let f = Fixture::new();
    fs::write(f.0.join("network.s4p"), text).unwrap();
    let mut request = f.request();
    request.relative_file = "network.s4p".into();
    request.expected_port_count = 4;
    request.expected_port_names = Some(vec!["P1".into(), "P2".into(), "P3".into(), "P4".into()]);
    request.expected_frequencies_hz = vec![59e9, 60e9];
    assert!(request.read().is_ok());
    let mut bad = request.clone();
    bad.expected_port_names = None;
    assert!(bad.read().is_err());
    let mut bad = request.clone();
    bad.expected_frequencies_hz = vec![60e9];
    assert!(bad.read().is_err());
    let mut bad = request.clone();
    bad.expected_port_names.as_mut().unwrap().swap(0, 1);
    assert!(bad.read().is_err());
    request.require_native_medium_rows = true;
    assert!(request.read().is_err());
}

#[test]
fn malformed_or_ambiguous_networks_refuse() {
    for text in [
        "",
        "60 0 0",
        "# GHz Z RI R 50\n60 0 0",
        "# GHz S RI R\n60 0 0",
        "# GHz S RI R 0\n60 0 0",
        "# GHz S RI R NaN\n60 0 0",
        "# GHz S RI R 50\n60 inf 0",
        "# GHz S DB R 50\n60 1e308 0",
        "# GHz S RI R 50\n60 0 0\n60 0 0",
        "# GHz S RI R 50\n0 0 0",
        "# GHz S RI R 50\n60 0 0\n# GHz S RI R 50",
        "# GHz S RI R 50\n60 0 0 0 0",
        "# GHz S RI R 50\n! Port[1] = A\n! Port[1] = B\n60 0 0",
        "# GHz S RI R 50\n! Port[2] = A\n60 0 0",
        "# GHz S RI R 50\n! Gamma 0 1\n60 0 0",
        "# GHz S RI R 50\n60 0 0\n! Gamma 0 1\n! Gamma 0 1",
        "# GHz S RI R 50\n60 0 0\n! Gamma 0 1\n61 0 0",
        "# GHz S RI R 50\n60 0 0\n! Port Impedance 50 0 50 0",
        "# GHz S RI R 50\n! Port[1] = A\n60 0 0 0 0 0 0 0 0",
    ] {
        assert!(parse(text).is_err(), "unexpected admission {text}");
    }
    assert!(parse(&" ".repeat(MAX_BYTES + 1)).is_err());
    assert_eq!(
        parse(&format!("\u{feff}{ONE}")).unwrap().frequencies_ghz,
        vec![60.]
    );
}

#[test]
fn explicit_saved_binding_checks_ports_frequencies_medium_and_local_path() {
    let f = Fixture::new();
    fs::write(f.0.join("network.s1p"), ONE).unwrap();
    let r = f.request();
    let (n, text) = r.read().unwrap();
    assert_eq!(text, ONE);
    assert!(!n.port_names_declared);
    assert_eq!(n.s_pairs[0][0][0], [0.25, -0.5]);
    for mutate in [0, 1, 2, 3, 4, 5, 6] {
        let mut bad = r.clone();
        match mutate {
            0 => bad.expected_frequencies_hz = vec![61e9],
            1 => bad.expected_port_names = Some(vec!["P1".into()]),
            2 => bad.require_native_medium_rows = true,
            3 => bad.relative_file = "../network.s1p".into(),
            4 => bad.relative_file = "network.s1p:stream".into(),
            5 => bad.expected_port_count = 2,
            _ => bad.declared_original_solve_id = "../foreign".into(),
        }
        assert!(bad.read().is_err(), "case {mutate}");
    }
    fs::write(
        f.0.join("network.s1p"),
        "# GHz S RI R 50\n! Port[1] = P1\n60 .25 -.5\n! Gamma\t0 5\n! Port Impedance\t50 0\n",
    )
    .unwrap();
    let mut bound = r;
    bound.expected_port_names = Some(vec!["P1".into()]);
    bound.require_native_medium_rows = true;
    assert!(bound.read().is_ok());
    fs::write(f.0.join("network.s1p"), [0xff, 0xfe]).unwrap();
    assert!(bound.read().is_err());
    assert!(serde_json::from_value::<ReadRequest>(json!({"unknown":true})).is_err());
}

#[cfg(windows)]
#[test]
fn junction_export_root_is_refused_without_following_other_output() {
    let f = Fixture::new();
    let target = f.0.join("other-output");
    let link = f.0.join("exports");
    fs::create_dir(&target).unwrap();
    fs::write(target.join("network.s1p"), ONE).unwrap();
    let creation = std::process::Command::new("cmd.exe")
        .args(["/c", "mklink", "/J"])
        .arg(&link)
        .arg(&target)
        .output()
        .unwrap();
    assert!(
        creation.status.success(),
        "junction fixture creation failed: {creation:?}"
    );
    let mut request = f.request();
    request.exports_root = link.clone();
    let rejected = request.read().is_err();
    fs::remove_dir(&link).unwrap();
    assert!(rejected);
    assert_eq!(fs::read_to_string(target.join("network.s1p")).unwrap(), ONE);
}
