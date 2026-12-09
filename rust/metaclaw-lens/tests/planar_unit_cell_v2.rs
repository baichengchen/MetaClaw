//! Unit-cell table v2 (docs/unit-cell/CONTRACTS.md section 3): a transmissive
//! v2 table is consumed exactly like the same v1 data, a reflective table is
//! refused for lens use with the plain reason, v1 is unchanged and malformed
//! v2 blocks are refused.
use metaclaw_contracts::ApiError;
use metaclaw_lens::planar_candidate::compile_candidate;
use metaclaw_lens::planar_contract::{
    REFLECTIVE_UNIT_CELL_TABLE_REASON, presets, validate_scene, validate_unit_cell_table,
};
use serde_json::{Value, json};

fn fixture_scene() -> Value {
    presets().unwrap()["transmitarray_development_fixture"].clone()
}

fn v1_table() -> Value {
    fixture_scene()["lenses"][0]["cell_table"].clone()
}

fn v2_table(kind: &str) -> Value {
    let mut table = v1_table();
    let states = table["states"].as_array().unwrap().len();
    table["schema"] = json!("metahz.lens-unit-cell-table/v2");
    table["kind"] = json!(kind);
    table["provenance"]["engine"] = Value::Null;
    table["swept_variable"] = json!({"name": "patch_width", "unit": "mm",
        "values": (0..states).map(|i| 0.8 + 0.12 * i as f64).collect::<Vec<_>>()});
    table["project"] = json!({"template": "blank",
        "variables": [{"name": "patch_width", "value": 0.8, "unit": "mm"}],
        "materials": [{"id": "laminate", "kind": "dielectric", "eps_r": 1.0, "loss_tangent": 0}],
        "parts": [{"id": "substrate", "shape": "box", "material": "laminate",
                   "center": [0, 0, 0.3], "size": [2.5, 2.5, 0.564]}]});
    table["reference_planes_m"] = json!({"reflection": 0.0006, "transmission": 0.0});
    if kind == "reflective" {
        for state in table["states"].as_array_mut().unwrap() {
            state.as_object_mut().unwrap().remove("transmission");
        }
    }
    table
}

fn compile(scene: &Value) -> Value {
    let scene = validate_scene(scene).unwrap();
    compile_candidate(
        &scene,
        None,
        "lens-candidate-v2",
        &mut || -> Result<(), ApiError> { Ok(()) },
    )
    .unwrap()
}

fn refusal(table: &Value) -> String {
    validate_unit_cell_table(table).unwrap_err().message
}

#[test]
fn v2_transmissive_is_consumed_like_the_same_v1_data() {
    let v1 = v1_table();
    assert_eq!(validate_unit_cell_table(&v1).unwrap(), v1);
    let v2 = v2_table("transmissive");
    assert_eq!(
        validate_unit_cell_table(&v2).unwrap()["schema"],
        "metahz.lens-unit-cell-table/v2"
    );
    let first = fixture_scene();
    let mut second = fixture_scene();
    second["lenses"][0]["cell_table"] = v2;
    let (a, b) = (compile(&first), compile(&second));
    assert!(
        a["lenses"][0]["state_index"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
    );
    assert_eq!(a["lenses"][0]["state_index"], b["lenses"][0]["state_index"]);
    assert_eq!(a["lenses"][0]["phase_rad"], b["lenses"][0]["phase_rad"]);
}

#[test]
fn v2_reflective_is_refused_with_the_plain_reason() {
    let table = v2_table("reflective");
    assert_eq!(refusal(&table), REFLECTIVE_UNIT_CELL_TABLE_REASON);
    assert_eq!(
        REFLECTIVE_UNIT_CELL_TABLE_REASON,
        "A reflective unit-cell profile is for the Metasurface Designer; Lens Studio accepts transmissive profiles only."
    );
    let mut scene = fixture_scene();
    scene["lenses"][0]["cell_table"] = table;
    assert_eq!(
        validate_scene(&scene).unwrap_err().message,
        REFLECTIVE_UNIT_CELL_TABLE_REASON
    );
}

#[test]
fn malformed_v2_blocks_are_refused() {
    let cases: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
        (
            "kind",
            Box::new(|t| t["kind"] = json!("mirror")),
            "kind must be",
        ),
        (
            "values",
            Box::new(|t| {
                t["swept_variable"]["values"].as_array_mut().unwrap().pop();
            }),
            "one value per state",
        ),
        (
            "name",
            Box::new(|t| t["swept_variable"]["name"] = Value::Null),
            "swept_variable needs",
        ),
        (
            "project",
            Box::new(|t| t["project"] = Value::Null),
            "project block",
        ),
        (
            "parts",
            Box::new(|t| t["project"]["parts"] = json!(vec![json!({"id": "p"}); 257])),
            "project.parts",
        ),
        (
            "planes",
            Box::new(|t| t["reference_planes_m"]["transmission"] = json!("z = 0")),
            "Finite number",
        ),
        (
            "solver",
            Box::new(|t| {
                t["provenance"]["synthetic"] = json!(false);
                t["status"] = json!("characterized_unqualified");
                t["provenance"]["solver"] = json!("openems");
            }),
            "provenance.solver",
        ),
        (
            "qualified",
            Box::new(|t| {
                t["provenance"] =
                    json!({"source": "Unit Cell Designer", "synthetic": false, "solver": "harp"});
                t["status"] = json!("qualified");
                t["qualification"] = json!({"campaign_id": "c", "solver": "harp", "evidence": "e"});
            }),
            "never qualified",
        ),
        (
            "transmission",
            Box::new(|t| {
                t["states"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("transmission");
            }),
            "Array length",
        ),
    ];
    for (name, edit, expected) in cases {
        let mut table = v2_table("transmissive");
        edit(&mut table);
        let message = refusal(&table);
        assert!(message.contains(expected), "{name}: {message}");
    }
}
