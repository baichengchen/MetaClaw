use metaclaw_amplifier::{analysis, contract, raw, readback, transient};
use serde_json::Value;
use std::path::Path;

// Numerical reduction order differs from NumPy. This tolerance is for source
// differential readback only; it does not qualify a solver or alter admission.
fn compare(actual: &Value, expected: &Value, path: &str, count: &mut usize) {
    *count += 1;
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            // Settling subtracts nearly identical half-window phasors before
            // normalization; its absolute reduction error is cancellation-led.
            let absolute = if path.ends_with("settling_relative_change") {
                1e-12
            } else {
                3e-15
            };
            assert!(
                (a - b).abs() <= absolute + 3e-11 * b.abs(),
                "{path}: {a} != {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                compare(a, b, &format!("{path}/{i}"), count);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "{path}"
            );
            for (k, v) in a {
                compare(v, &b[k], &format!("{path}/{k}"), count);
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}
#[test]
#[ignore = "requires retained native evidence, read-only; no solver starts"]
fn original_retained_dc_ac_and_transient_readback() {
    let root = std::env::var("METACLAW_AMPLIFIER_READBACK").unwrap();
    let oracle: Value =
        serde_json::from_slice(&std::fs::read(Path::new(&root).join("oracle.json")).unwrap())
            .unwrap();
    let mut count = 0;
    let mut outputs = vec![];
    for case in oracle.as_array().unwrap() {
        let root = Path::new(case["root"].as_str().unwrap());
        let read =
            |name: &str| raw::parse(&std::fs::read_to_string(root.join(name)).unwrap()).unwrap();
        let project = &case["project"];
        let dc = analysis::dc(&read("op.raw")).unwrap();
        compare(&dc, &case["dc"], "dc", &mut count);
        let mut signal =
            analysis::small_signal(&read("ac1.raw"), &read("ac2.raw"), project).unwrap();
        if project["analysis"]["kind"] == "dc_ac" {
            analysis::linearized_limits(&dc, &mut signal).unwrap();
        }
        compare(&signal, &case["small_signal"], "small_signal", &mut count);
        let mut transients = vec![];
        for (i, point) in case["points"].as_array().unwrap().iter().enumerate() {
            let actual = transient::summarize(
                &read(&format!("tran{i}.raw")),
                project,
                point["power"].as_f64().unwrap(),
            )
            .unwrap();
            compare(
                &actual,
                &point["expected"],
                &format!("transient/{i}"),
                &mut count,
            );
            transients.push(actual);
        }
        let result = &case["saved_result"];
        contract::validate_result(
            result,
            project,
            case["run_id"].as_str().unwrap(),
            result["input_id"].as_str().unwrap(),
        )
        .unwrap();
        if !case["aggregate"].is_null() {
            let actual = readback::calculate(
                project,
                &read("op.raw"),
                &read("ac1.raw"),
                &read("ac2.raw"),
                false,
                |i| Ok(read(&format!("tran{i}.raw"))),
            )
            .unwrap();
            for key in ["dc", "small_signal", "nonlinear", "coverage"] {
                compare(&actual[key], &case["aggregate"][key], key, &mut count);
            }
            let mut expected = case["aggregate"]["validation"].clone();
            expected.as_object_mut().unwrap().remove("native_executed");
            compare(&actual["validation"], &expected, "validation", &mut count);
        }
        outputs.push(serde_json::json!({"run_id":case["run_id"],"dc":dc,"small_signal":signal,"transients":transients}));
    }
    std::fs::write(
        Path::new(&std::env::var("METACLAW_AMPLIFIER_READBACK").unwrap())
            .join("rust-readback.json"),
        serde_json::to_vec(&outputs).unwrap(),
    )
    .unwrap();
    println!("Compared {count} retained readback values; new native processes: 0");
}
