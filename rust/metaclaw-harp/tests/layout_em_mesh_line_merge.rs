use metaclaw_harp::{
    layout_em::{self, Compiled},
    two_port,
};
use serde_json::{Value, json};

const MERGE: &str = "helper_lines_v1";
const GAP: &str = "Minimum supported planar feature/gap is 0.01 mm";
const REJECTED: [(&str, &str); 3] = [
    (
        "o10",
        include_str!("fixtures/viahfss/mesh_line_merge/o10.json"),
    ),
    (
        "o11",
        include_str!("fixtures/viahfss/mesh_line_merge/o11.json"),
    ),
    (
        "o20",
        include_str!("fixtures/viahfss/mesh_line_merge/o20.json"),
    ),
];
const ACCEPTED: [(&str, &str); 2] = [
    (
        "r05",
        include_str!("fixtures/viahfss/mesh_line_merge/r05.json"),
    ),
    (
        "r08",
        include_str!("fixtures/viahfss/mesh_line_merge/r08.json"),
    ),
];

fn input(raw: &str) -> Value {
    serde_json::from_str::<Value>(raw).unwrap()["input"].clone()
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

fn records(built: Compiled) -> Vec<u8> {
    serde_json::to_vec(&json!({"native": built.native, "mesh": built.mesh})).unwrap()
}

#[test]
fn band_collisions_merge_only_with_opt_in() {
    for (name, raw) in REJECTED {
        let mut input = input(raw);
        assert_eq!(compile(&input).err().as_deref(), Some(GAP), "{name}");
        input["settings"]["mesh_line_merge"] = json!(MERGE);
        let built = compile(&input).unwrap_or_else(|e| panic!("{name}: {e}"));
        let report = &built.mesh["mesh_line_merge"];
        assert_eq!(report["method"], MERGE);
        assert_eq!(report["count"], 2);
        println!("{name}: {report}");
        let axes = &built.native["cases"][0]["scene"]["mesh"]["axes_m"];
        let foreign_pad = input["polygons"]
            .as_array()
            .unwrap()
            .iter()
            .find(|polygon| polygon["id"] == "ForeignPad")
            .unwrap();
        for point in foreign_pad["points_mm"].as_array().unwrap() {
            for (index, axis) in ["x", "y"].into_iter().enumerate() {
                let authored = point[index].as_f64().unwrap() * 1e-3;
                assert!(
                    axes[axis]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|line| { (line.as_f64().unwrap() - authored).abs() < 1e-12 })
                );
            }
        }
        for line in report["lines"].as_array().unwrap() {
            let axis = line["axis"].as_str().unwrap();
            let to = line["to_mm"].as_f64().unwrap() * 1e-3;
            assert!(
                axes[axis]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_f64() == Some(to))
            );
        }
    }
}

#[test]
fn accepted_meshes_preserve_native_and_mesh_bytes() {
    for (name, raw) in ACCEPTED {
        let mut input = input(raw);
        let absent = records(compile(&input).unwrap());
        if let Some(dir) = std::env::var_os("VIAHFSS_MESH_LINE_BASELINE") {
            let path = std::path::Path::new(&dir).join(format!("{name}.json"));
            assert!(
                absent == std::fs::read(path).unwrap(),
                "{name} baseline changed"
            );
        }
        input["settings"]["mesh_line_merge"] = json!(MERGE);
        assert!(
            absent == records(compile(&input).unwrap()),
            "{name} no-op changed"
        );
    }
}

#[test]
fn true_geometry_collision_still_refuses() {
    let mut input = input(ACCEPTED[0].1);
    // X=0.005 is close to the trace polygon at x=0. Both are required.
    input["polygons"].as_array_mut().unwrap().push(json!({
        "id":"TrueCollision", "layer_id":"L0", "holes_mm":[],
        "points_mm":[[0.005, 4.], [0.25, 4.], [0.25, 4.25], [0.005, 4.25]],
    }));
    for setting in [None, Some(MERGE)] {
        if let Some(setting) = setting {
            input["settings"]["mesh_line_merge"] = json!(setting);
        }
        assert_eq!(compile(&input).err().as_deref(), Some(GAP));
    }
}

#[test]
fn unrecognized_setting_refuses() {
    let mut input = input(ACCEPTED[0].1);
    input["settings"]["mesh_line_merge"] = json!("other");
    assert_eq!(
        compile(&input).err().as_deref(),
        Some("settings.mesh_line_merge must be helper_lines_v1")
    );
}

#[test]
fn audit_repaired_board_meshes_at_both_caps() {
    for (name, raw) in REJECTED {
        for cap in [0.125, 0.0625] {
            let mut input = input(raw);
            let settings = &mut input["settings"];
            settings["max_cell_mm"] = json!(cap);
            settings["edge_correction"] = json!("singular_hodge_v2");
            settings["z_layer_grading"] = json!("copper_quarter_v1");
            settings["port_representation"] = json!("uniform_tangential_electric_mode_v1");
            settings["mesh_line_merge"] = json!(MERGE);
            let built = compile(&input).unwrap_or_else(|e| panic!("{name} {cap}: {e}"));
            let mesh = &built.mesh;
            let omega_dt = mesh["conductor_edges"]["omega_dt"].as_f64().unwrap();
            assert!(omega_dt > 0. && omega_dt < 2.);
            assert_eq!(mesh["mesh_line_merge"]["count"], 2);
            println!(
                "{name} {cap} cells_xyz={} cells={} omega_dt={omega_dt:.17} dt_scale={} dt_seconds={}",
                mesh["cells_xyz"],
                mesh["cells"],
                mesh["conductor_edges"]["dt_scale"],
                mesh["dt_seconds"],
            );
            for via in mesh["via_models"].as_array().unwrap() {
                let residual = via["calibration"]["residual"].as_f64().unwrap();
                assert!(residual.abs() <= 1e-6);
            }
            let admitted = two_port::admit(&built.native).unwrap();
            two_port::construct(&admitted).unwrap_or_else(|error| panic!("{name} {cap}: {error}"));
        }
    }
}
