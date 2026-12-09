//! HARP-033 item 2c: the Rust case clock/grid compiler against values retained
//! from the archived Python `compile_case`/`forward_scene` (lane harp033d,
//! PROTOCOL-B frozen before the reference table). This test never runs Python.
use metaclaw_harp::case_compile::{REQUEST_SCHEMA, compile_request};
use serde_json::{Value, json};

const FIXTURE: &str = include_str!("fixtures/case_compile/patch_d0_reference.json");
/// PROTOCOL-B: dt relative difference <= 1e-15; everything else exact.
const DT_RELATIVE_GATE: f64 = 1e-15;

fn rows() -> (Value, Vec<Value>) {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let rows = fixture["rows"].as_array().unwrap().clone();
    (fixture, rows)
}

fn request(fixture: &Value, row: &Value) -> Value {
    let mut request = json!({
        "schema": REQUEST_SCHEMA,
        "scene": fixture["scene"],
        "forward_frequency_hz": fixture["forward_frequency_hz"],
        "settings": row["settings"],
    });
    for (key, value) in row["route"].as_object().unwrap() {
        request[key] = value.clone();
    }
    request
}

#[test]
fn patch_d0_rows_match_the_archived_compiler() {
    let (fixture, rows) = rows();
    assert_eq!(rows.len(), 9);
    for row in &rows {
        let id = row["id"].as_str().unwrap();
        let result = compile_request(&request(&fixture, row));
        if let Some(refused) = row.get("refused") {
            let error = result.expect_err(id);
            assert_eq!(error.class(), refused["type"], "{id}: {error:?}");
            assert_eq!(
                error.code().map(str::to_string),
                refused["code"].as_str().map(str::to_string),
                "{id}"
            );
            continue;
        }
        let case = result.unwrap_or_else(|e| panic!("{id}: {e:?}"));
        let expected = &row["expected"];
        assert_eq!(case["settings"], expected["settings"], "{id} settings");
        assert_eq!(case["route"], expected["route"], "{id} route");
        assert_eq!(
            case["numerical_boundary"], expected["numerical_boundary"],
            "{id} boundary"
        );
        assert_eq!(
            case["scene"]["materials"], expected["materials"],
            "{id} materials"
        );
        assert_eq!(
            case["scene"]["targets"], expected["targets"],
            "{id} targets"
        );
        assert_eq!(
            case["scene"]["frequencies_hz"], expected["frequencies_hz"],
            "{id} frequencies"
        );
        assert_eq!(
            case["scene"], case["forward_scene"],
            "{id} compiled scene is the forward scene"
        );
        let (got, want) = (&case["resource"], &expected["resource"]);
        for key in [
            "grid_cells",
            "required_time_steps_per_forward",
            "duration_ns",
            "minimum_spacing_m",
        ] {
            assert_eq!(got[key], want[key], "{id} {key}");
        }
        assert_eq!(got["axis_lengths"], expected["axis_lengths"], "{id} axes");
        let (dt, reference) = (
            got["dt_seconds"].as_f64().unwrap(),
            want["dt_seconds"].as_f64().unwrap(),
        );
        assert!(
            (dt - reference).abs() / reference <= DT_RELATIVE_GATE,
            "{id} dt {dt:e} vs {reference:e}"
        );
    }
}

#[test]
fn compiled_scene_keeps_geometry_and_only_lowers_the_loss_law() {
    let (fixture, rows) = rows();
    let case = compile_request(&request(&fixture, &rows[0])).unwrap();
    let mut original = fixture["scene"].clone();
    let mut lowered = case["forward_scene"].clone();
    for scene in [&mut original, &mut lowered] {
        let object = scene.as_object_mut().unwrap();
        for key in ["materials", "frequencies_hz", "targets"] {
            object.remove(key);
        }
    }
    assert_eq!(original, lowered);
}

#[test]
fn request_contract_refuses_unknown_keys_and_schema() {
    let (fixture, rows) = rows();
    let mut extra = request(&fixture, &rows[0]);
    extra["threads"] = json!(4);
    assert_eq!(compile_request(&extra).unwrap_err().class(), "ValueError");
    let mut schema = request(&fixture, &rows[0]);
    schema["schema"] = json!("other/1");
    assert_eq!(compile_request(&schema).unwrap_err().class(), "ValueError");
}
