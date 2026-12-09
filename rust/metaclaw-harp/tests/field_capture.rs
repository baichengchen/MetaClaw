//! File format, Yee coordinates and pre-propagation capture admission.
use metaclaw_harp::{
    layout_em,
    two_port::{
        self,
        capture::{CaptureOutput, CaptureSpec},
    },
};
use serde_json::{Value, json};
#[allow(dead_code)]
#[path = "fixtures/layout_em_h2.rs"]
mod h2;

#[test]
fn three_port_capture_drives_p3_and_refuses_an_absent_port() {
    let source = h2::tee(20.);
    let compiled = layout_em::compile(&source, 1., &h2::frequencies(&source)).unwrap();
    let value = json!({"component":"ez","frames":3,"mesh_level":"base",
        "excitation":{"port":"P3","waveform":"cw","frequency_hz":0.5e9,
            "ramp_periods":0.01,"duration_ns":0.1}});
    let spec = CaptureSpec::from_json(&value, 5.).unwrap();
    let plan = two_port::capture::preflight(&compiled.native, &spec).unwrap();
    assert_eq!(plan.header()["excitation"]["port"], "P3");
    let result =
        two_port::capture::run_capture(&compiled.native, &plan, two_port::Control::default())
            .unwrap();
    assert_eq!(result.header["excitation"]["port"], "P3");
    assert!(result.frames.iter().any(|v| *v != 0.));
    let mut absent = spec;
    absent.port = "P4".into();
    assert!(two_port::capture::preflight(&compiled.native, &absent).is_err());
}

fn native() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/layout_em_requests/pilot-request.json");
    let request: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut input = request["input"].clone();
    input["settings"]["memory_limit_mb"] = json!(0);
    input["settings"]["device"] = json!("cpu");
    let frequencies: Vec<_> = input["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    layout_em::compile(&input, 1., &frequencies).unwrap().native
}
fn spec(component: &str) -> CaptureSpec {
    CaptureSpec::from_json(&json!({"component":component,"frames":3,
        "excitation":{"port":"P1","waveform":"cw","frequency_hz":20e9,"ramp_periods":0.1,"duration_periods":1.}}),0.127).unwrap()
}

#[test]
fn plane_coordinates_and_clocks_follow_each_yee_component() {
    let compiled = native();
    let axes = &compiled["cases"][0]["scene"]["mesh"]["axes_m"];
    for (component, c, electric) in [
        ("ex", 0, true),
        ("ey", 1, true),
        ("ez", 2, true),
        ("hx", 0, false),
        ("hy", 1, false),
    ] {
        let plan = two_port::capture::preflight(&compiled, &spec(component)).unwrap();
        let h = &plan.header();
        for (a, key) in ["x", "y"].into_iter().enumerate() {
            let p: Vec<f64> = axes[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let expected: Vec<f64> = if electric == (a == c) {
                p.windows(2)
                    .map(|w| (w[0] + (w[1] - w[0]) * 0.5) * 1e3)
                    .collect()
            } else if electric {
                p[1..p.len() - 1].iter().map(|v| v * 1e3).collect()
            } else {
                p.iter().map(|v| v * 1e3).collect()
            };
            assert_eq!(h[format!("{key}_mm")], json!(expected), "{component}/{key}");
        }
        let dt = h["dt_seconds"].as_f64().unwrap();
        for (step, t) in h["frame_steps"]
            .as_array()
            .unwrap()
            .iter()
            .zip(h["times_seconds"].as_array().unwrap())
        {
            assert_eq!(
                t.as_f64().unwrap(),
                (step.as_u64().unwrap() as f64 - if electric { 0. } else { 0.5 }) * dt
            );
        }
        assert_eq!(h["units"], if electric { "V/m" } else { "A/m" });
        assert_eq!(h["frame_steps"][0], 1);
        assert_eq!(h["frame_steps"][2], h["time_steps"]);
    }
}

#[test]
fn capture_window_interval_limits_and_source_binding_are_enforced() {
    let compiled = native();
    // Parse the alternate interval without changing its frame clock semantics.
    let mut v = json!({"every_steps":7,"window_mm":[-1000.,1000.,-1000.,1000.],
        "excitation":{"port":"P2","waveform":"cw","frequency_hz":20e9,"ramp_periods":0.1,"duration_periods":1.}});
    let interval = CaptureSpec::from_json(&v, 0.127).unwrap();
    let plan = two_port::capture::preflight(&compiled, &interval).unwrap();
    for (i, step) in plan.header()["frame_steps"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(step.as_u64().unwrap(), (i as u64 + 1) * 7);
    }
    v["window_mm"] = json!([900., 901., 900., 901.]);
    let s = CaptureSpec::from_json(&v, 0.127).unwrap();
    assert!(
        two_port::capture::preflight(&compiled, &s)
            .unwrap_err()
            .message()
            .contains("no Yee samples")
    );
    let plan = two_port::capture::preflight(&compiled, &spec("ez")).unwrap();
    let mut changed = compiled;
    changed["cases"][0]["settings"]["source_amplitude"] = json!(2.);
    assert!(
        two_port::capture::run_capture(&changed, &plan, two_port::Control::default())
            .unwrap_err()
            .message()
            .contains("no longer matches")
    );
}

#[test]
fn typed_capture_spec_refuses_invalid_values_without_panicking() {
    let compiled = native();
    for edit in 0..5 {
        let mut value = spec("ez");
        match edit {
            0 => {
                value.frames = None;
                value.every_steps = Some(0);
            }
            1 => value.frames = Some(0),
            2 => value.component = "hz".into(),
            3 => value.height_mm = f64::NAN,
            _ => value.window_mm = Some([0., f64::INFINITY, 0., 1.]),
        }
        assert!(two_port::capture::preflight(&compiled, &value).is_err());
    }
}

#[test]
fn binary_capture_roundtrips_little_endian_without_overwriting() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/board-kit-harp/wbf1")
        .join(format!("format-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let output = CaptureOutput {
        header: json!({"schema":"metahz.field-capture/1","shape":[1,1,3],"data_bytes":12,"peak_abs_value":3.25,"units":"V/m","mesh_level":"base","z_mm":0.127,"dt_seconds":1e-14}),
        frames: vec![1., -3.25, 0.],
    };
    let metadata = output.write(&dir).unwrap();
    let raw = std::fs::read(dir.join("field_capture.bin")).unwrap();
    assert_eq!(raw.len(), 12);
    let values: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(values, output.frames);
    let header: Value =
        serde_json::from_slice(&std::fs::read(dir.join("field_capture.json")).unwrap()).unwrap();
    assert_eq!(header, output.header);
    assert_eq!(
        metadata["total_bytes"].as_u64().unwrap(),
        12 + metadata["header_bytes"].as_u64().unwrap()
    );
    assert!(output.write(&dir).is_err());
    assert_eq!(std::fs::read(dir.join("field_capture.bin")).unwrap(), raw);
    std::fs::remove_dir_all(dir).unwrap();
}
