use metaclaw_rfdesign::{design, products, records::*, system, technology, units};
use serde_json::{Value, json};
fn seed(aip: bool) -> Value {
    serde_json::from_str(if aip {
        include_str!("../src/assets/single_die_aip.json")
    } else {
        include_str!("../src/assets/monolithic_on_die.json")
    })
    .unwrap()
}
#[test]
fn both_original_development_documents_validate() {
    for aip in [false, true] {
        let p = seed(aip);
        let a = s(&p["architecture"]);
        technology::validate_technology(&p["technology"], a, "technology").unwrap();
        design::validate_design(&p["design"], a, "design").unwrap();
        assert!(
            system::validate_spec(&p["system_spec"]).is_empty(),
            "{:?}",
            system::validate_spec(&p["system_spec"])
        );
    }
}
#[test]
fn unit_kinds_bounds_and_integer_models_do_not_coerce() {
    assert_eq!(
        units::validate_quantity(&json!({"value":250,"unit":"um"}), "q", Some("length")).unwrap(),
        json!({"value":250e-6,"unit":"m","quantity_kind":"length"})
    );
    assert_eq!(
        units::validate_quantity(&json!({"value":1,"unit":"1"}), "q", None)
            .unwrap_err()
            .code,
        "MISSING_QUANTITY_KIND"
    );
    assert_eq!(
        units::validate_quantity(&json!({"value":true,"unit":"m"}), "q", Some("length"))
            .unwrap_err()
            .code,
        "INVALID_TYPE"
    );
    let mut p = seed(false);
    design::bind_component_model(&mut p,&json!({"op":"bind_component_model","entity_id":"master_phase_cell_placeholder","model_variant":"ihp_sg13g2_compact_fixture"}),"op").unwrap();
    design::validate_design(&p["design"], "monolithic_on_die", "design").unwrap();
    let v = design::variable_for(
        &p["design"],
        "master_phase_cell_placeholder",
        "series_fingers",
    )
    .unwrap();
    assert_eq!(
        design::check_value(
            v,
            &json!({"value":2.5,"unit":"1","quantity_kind":"count"}),
            "v"
        )
        .unwrap_err()
        .code,
        "NONINTEGER_PARAMETER"
    );
}
#[test]
fn real_stack_edit_repositions_later_layers_and_retains_source() {
    let source = seed(true);
    let mut p = source.clone();
    let old = p["technology"]["layers"].clone();
    technology::apply_technology_operation(
        &mut p,
        &json!({"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12e-6}),
        "op",
    )
    .unwrap();
    technology::validate_technology(&p["technology"], "single_die_aip", "technology").unwrap();
    for i in 3..rows(&old).len() {
        assert!(
            (number(&p["technology"]["layers"][i]["z_bottom_m"], "z").unwrap()
                - number(&old[i]["z_bottom_m"], "z").unwrap()
                - 2e-6)
                .abs()
                < 1e-18
        );
    }
    assert_eq!(source["technology"]["layers"], old);
    assert!(
        technology::apply_technology_operation(
            &mut p,
            &json!({"op":"set_layer_thickness","layer_id":"die_ild","thickness_m":12.001e-6}),
            "op"
        )
        .is_err()
    );
}
#[test]
fn geometry_and_operating_state_have_distinct_dependencies() {
    let p = seed(false);
    let mut q = p.clone();
    q["design"]["masters"]["master_radiator"]["name"] = json!("named");
    assert!(products::changed(&p, &q).is_empty());
    q = p.clone();
    q["operating_state"]["phase_bits"][0] = json!(1);
    assert_eq!(
        products::changed(&p, &q),
        [
            "analytical_beam_preview",
            "loaded_state_solution",
            "requirements_evaluation"
        ]
    );
    q = p.clone();
    q["design"]["masters"]["master_radiator"]["parameters"]["patch_length"]["value"] = json!(0.001);
    let c = products::changed(&p, &q);
    assert!(
        c.contains(&"physical_model".into())
            && c.contains(&"port_map".into())
            && !c.contains(&"analytical_beam_preview".into())
    );
}
#[test]
fn whole_system_refuses_unsampled_band_edges_and_weakened_user_constraints() {
    let mut p = seed(false);
    p["system_spec"]["frequency"]["initial_samples_hz"] = json!([59.5e9, 60e9, 60.5e9]);
    assert!(
        system::validate_spec(&p["system_spec"])
            .iter()
            .any(|i| i["code"] == "BAND_EDGE_UNSAMPLED")
    );
    p = seed(false);
    p["system_spec"]["requirements"][0]["role"] = json!("reported_only");
    assert!(
        system::validate_spec(&p["system_spec"])
            .iter()
            .any(|i| i["code"] == "USER_REQUIREMENT_WEAKENED")
    );
}
