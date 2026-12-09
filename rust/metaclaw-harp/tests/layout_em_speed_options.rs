//! Host-only checks of the opt-in speed settings of the board route
//! (HARP-048): `sampling`, `kernels`, `window_cells`.
//! No field propagation runs here.
use metaclaw_harp::layout_em::{self, Compiled};
use serde_json::{Value, json};

const FIXTURES: [(&str, &str); 2] = [
    (
        "r05",
        include_str!("fixtures/viahfss/mesh_line_merge/r05.json"),
    ),
    (
        "o10",
        include_str!("fixtures/viahfss/mesh_line_merge/o10.json"),
    ),
];

fn input(raw: &str) -> Value {
    let mut input = serde_json::from_str::<Value>(raw).unwrap()["input"].clone();
    input["settings"]["mesh_line_merge"] = json!("helper_lines_v1");
    input
}

fn compile(input: &Value) -> layout_em::Result<Compiled> {
    let frequencies: Vec<_> = input["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    layout_em::compile(input, 1., &frequencies)
}

fn records(built: &Compiled) -> Vec<u8> {
    serde_json::to_vec(&json!({"native": built.native, "mesh": built.mesh})).unwrap()
}

fn axis(built: &Compiled, name: &str) -> Vec<f64> {
    built.native["cases"][0]["scene"]["mesh"]["axes_m"][name]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

#[test]
fn sampling_and_lean_kernels_change_only_the_native_settings() {
    let (_, raw) = FIXTURES[0];
    let mut input = input(raw);
    input["settings"]["device"] = json!("cuda:0");
    let plain = compile(&input).unwrap();
    assert!(plain.native["settings"].get("sampling").is_none());
    assert!(plain.native["settings"].get("kernels").is_none());

    input["settings"]["sampling"] = json!("device_energy_v1");
    input["settings"]["kernels"] = json!("lean_v1");
    let mut fast = compile(&input).unwrap();
    assert_eq!(fast.native["settings"]["sampling"], "device_energy_v1");
    assert_eq!(fast.native["settings"]["kernels"], "lean_v1");
    // The mesh, the clock, the horizon and the scenes are the same.
    assert_eq!(plain.mesh, fast.mesh);
    let settings = fast.native["settings"].as_object_mut().unwrap();
    settings.remove("sampling");
    settings.remove("kernels");
    assert!(records(&plain) == records(&fast));
}

#[test]
fn speed_settings_reject_wrong_values_and_the_cpu_device() {
    let (_, raw) = FIXTURES[0];
    let base = input(raw);
    for (key, value) in [
        ("sampling", json!("host")),
        ("sampling", json!(true)),
        ("kernels", json!("fast")),
        ("stop_energy_ratio", json!(1e-4)),
        ("window_cells", json!("round")),
    ] {
        let mut input = base.clone();
        input["settings"]["device"] = json!("cuda:0");
        input["settings"][key] = value.clone();
        assert!(compile(&input).is_err(), "{key}={value}");
    }
    for (key, value) in [
        ("sampling", json!("device_energy_v1")),
        ("kernels", json!("lean_v1")),
    ] {
        let mut input = base.clone();
        input["settings"]["device"] = json!("cpu");
        input["settings"][key] = value;
        let error = compile(&input).err().unwrap();
        assert!(error.contains("requires a CUDA device"), "{key}: {error}");
    }
}

#[test]
fn nearest_window_cells_keep_authored_lines_and_do_not_shorten_the_step() {
    for (name, raw) in FIXTURES {
        let mut input = input(raw);
        let ceiling = compile(&input).unwrap_or_else(|e| panic!("{name}: {e}"));
        input["settings"]["window_cells"] = json!("nearest_v1");
        let nearest = compile(&input).unwrap_or_else(|e| panic!("{name}: {e}"));
        let rule = nearest.mesh["mesh_rule"].as_str().unwrap();
        assert!(rule.ends_with("+window-nearest/1"), "{name}: {rule}");
        assert!(
            !ceiling.mesh["mesh_rule"]
                .as_str()
                .unwrap()
                .contains("window-nearest")
        );
        let number = |built: &Compiled, key: &str| built.mesh[key].as_f64().unwrap();
        assert!(number(&nearest, "cells") <= number(&ceiling, "cells"), "{name}");
        assert!(
            number(&nearest, "minimum_cell_mm") >= number(&ceiling, "minimum_cell_mm"),
            "{name}"
        );
        assert!(
            number(&nearest, "dt_seconds") >= number(&ceiling, "dt_seconds") * (1. - 1e-12),
            "{name}"
        );
        assert!(number(&nearest, "largest_interior_neighbor_ratio") <= 1.5 * (1. + 1e-9));
        // Every authored polygon corner stays on a mesh line.
        for polygon in input["polygons"].as_array().unwrap() {
            for point in polygon["points_mm"].as_array().unwrap() {
                for (index, axis_name) in ["x", "y"].into_iter().enumerate() {
                    let authored = point[index].as_f64().unwrap() * 1e-3;
                    assert!(
                        axis(&nearest, axis_name)
                            .iter()
                            .any(|line| (line - authored).abs() < 1e-12),
                        "{name}: {} {axis_name}={authored}",
                        polygon["id"]
                    );
                }
            }
        }
        // The z axis is not changed by the rule.
        assert_eq!(axis(&ceiling, "z"), axis(&nearest, "z"), "{name}");
    }
}
