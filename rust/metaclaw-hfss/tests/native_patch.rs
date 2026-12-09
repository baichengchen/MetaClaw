use metaclaw_hfss::native::patch::{Preparation, SCHEMA};
use serde_json::{Value, json};
fn fixture() -> Preparation {
    Preparation {
        schema: SCHEMA.into(),
        run_root: std::env::temp_dir().join("metaclaw-rust-patch-plan"),
        project_name: "CanonicalDesign".into(),
        design_name: "HFSSDesign1".into(),
        simir: serde_json::from_str(include_str!("fixtures/frozen_patch_c03.json")).unwrap(),
    }
}
#[test]
fn retained_c03_lowers_without_native_dispatch() {
    let p = fixture();
    let plan = p.plan().unwrap();
    assert_eq!(plan.candidate, "C03");
    assert_eq!(plan.bodies.len(), 40);
    assert_eq!(plan.copper_components.len(), 2);
    assert_eq!(plan.copper_components[1].len(), 38);
    assert_eq!(plan.analyze_calls, 0);
    assert_eq!(plan.integration_line_mm, [[0., -2.5, 0.2], [0., -2.5, 0.]]);
    assert_eq!(plan.bodies[0].material, "mat_antenna_material_0");
}
#[test]
fn incompatible_physics_refused_before_aedt() {
    for (ptr, bad) in [
        (
            "/materials/0/domains/em/relative_permittivity/value",
            json!(2.56),
        ),
        ("/materials/2/domains/em/conductivity/value", json!(0)),
        ("/excitations/0/power/value", json!(2)),
        ("/excitations/0/waveform/deembed", json!(true)),
        (
            "/metadata/canonical_design/request/hfss_setup/minimum_passes",
            json!(1),
        ),
        ("/nodes/0/geometry/parameters/size/0", json!(8)),
    ] {
        let mut p = fixture();
        *p.simir.pointer_mut(ptr).unwrap() = bad;
        assert!(p.plan().is_err(), "{ptr}");
    }
}
#[test]
fn lossless_full_simir_roundtrip_and_native_request_admission() {
    let p = fixture();
    let value = serde_json::to_value(&p).unwrap();
    let request: metaclaw_hfss::native::Request = serde_json::from_value(value.clone()).unwrap();
    request.validate().unwrap();
    assert_eq!(serde_json::to_value(request).unwrap(), value);
    assert_eq!(
        value["simir"]["metadata"]["canonical_design"]["request"]["hfss_numerics"]["field_samples"]
            ["points_m"]
            .as_array()
            .unwrap()
            .len(),
        5038
    );
}
#[test]
fn unsupported_geometry_and_reference_settings_refused() {
    let mut p = fixture();
    p.simir["nodes"][0]["geometry"]["kind"] = json!("cylinder");
    assert!(p.plan().is_err());
    let mut p = fixture();
    p.simir["metadata"]["canonical_design"]["request"]["hfss_numerics"]["radiation_padding_m"] =
        json!(0.006);
    assert!(p.plan().is_err());
    let _: Value = json!(null);
}

#[test]
fn native_boundary_assignment_accepts_only_exact_object_or_all_faces() {
    use metaclaw_hfss::native::patch::assignment_matches;
    assert!(assignment_matches(&json!(["1146"]), &json!(1136), &json!(["1146"])).unwrap());
    assert!(assignment_matches(&json!([1136]), &json!(1136), &json!([1146])).unwrap());
    assert!(!assignment_matches(&json!([1145]), &json!(1136), &json!([1146])).unwrap());
    assert!(!assignment_matches(&json!([1146]), &json!(1136), &json!([1146, 1147])).unwrap());
    assert!(assignment_matches(&json!([1146, 1146]), &json!(1136), &json!([1146, 1147])).is_err());
}
#[test]
fn saved_port_line_is_ordered_and_attachment_bound() {
    use metaclaw_hfss::native::patch::saved_port_endpoints;
    let header = "$begin 'P1'\n$begin 'Modes'\n$begin 'Mode1'\n$begin 'IntLine'\n";
    let endpoint = |z| {
        format!(
            "$begin 'GeometryPosition'\nIsAttachedToEntity=true\nPositionType='EdgeCenter'\nEntityID=22\nXPosition='0'\nYPosition='-2.5'\nZPosition='{z}'\n$end 'GeometryPosition'\n"
        )
    };
    let s = format!(
        "{header}{}{}$end 'IntLine'\n$end 'Mode1'\n$end 'Modes'\n$end 'P1'\n",
        endpoint(0.2),
        endpoint(0.)
    );
    assert_eq!(
        saved_port_endpoints(&s).unwrap(),
        vec![(22, [0., -2.5, 0.2]), (22, [0., -2.5, 0.])]
    );
    assert!(
        saved_port_endpoints(&s.replace("IsAttachedToEntity=true", "IsAttachedToEntity=false"))
            .is_err()
    );
    assert!(saved_port_endpoints(&s.replace("$end 'Mode1'", "$end 'Other'")).is_err());
}
