//! Differential source fixtures invoke the original Python builders. These
//! tests make no claim of native construction, field normalization or solves.
use metaclaw_hfss::native::rfic_geometry::{Request, current_spec, physical};
use serde_json::{Value, json};
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/rfic_geometry_original.json")).unwrap()
}
fn close(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!(
                (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1.),
                "{a} != {b}"
            );
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                close(a, b);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
            for (k, v) in a {
                close(v, &b[k]);
            }
        }
        _ => assert_eq!(a, b),
    }
}
#[test]
fn original_rfic_array_and_current_geometry_lowering_preserves_the_physical_contract() {
    for row in fixture()["cases"].as_array().unwrap() {
        let request = Request {
            simir: row["simir"].clone(),
        };
        let plan = request
            .plan()
            .unwrap_or_else(|e| panic!("{}: {e}", row["label"]));
        assert_eq!(
            plan.objects.len(),
            row["simir"]["nodes"].as_array().unwrap().len()
        );
        assert_eq!(plan.study, row["simir"]["studies"][0]);
        assert_eq!(plan.boundaries, row["simir"]["boundaries"]);
        assert!(
            plan.source_geometry_lowered
                && !plan.native_construction_admitted
                && !plan.native_execution_verified
                && !plan.scientific_qualification
        );
        if !row["geometry"].is_null() {
            close(&plan.physical_geometry_manifest.unwrap(), &row["geometry"]);
        }
        if !row["current_specs"].is_null() {
            close(&json!(plan.current_sheets), &row["current_specs"]);
            assert!(plan.ports.is_empty());
        }
        if plan.family == "rfic_array" {
            assert!(
                plan.ports
                    .iter()
                    .all(|p| p["canonical_path_reversed"] == true && p["renormalize"] == false)
            );
        } else {
            assert!(
                plan.objects
                    .iter()
                    .filter(|o| o["kind"] == "box")
                    .all(|o| o["solve_inside"] == true)
            );
        }
    }
}
#[test]
fn exact_scanline_and_rigid_port_math_matches_original_without_bounding_approximation() {
    let data = fixture();
    for p in data["polygons"].as_array().unwrap() {
        let result = physical::rectilinear_prisms(
            &p["outer"],
            &p["holes"],
            p["z"].as_f64().unwrap(),
            p["thickness"].as_f64().unwrap(),
        )
        .unwrap();
        close(&json!(result), &p["expected"]);
    }
    for p in data["rectangles"].as_array().unwrap() {
        close(
            &physical::planar_rectangle(&p["aperture"], &p["plane"], &p["line"]).unwrap(),
            &p["expected"],
        );
        let mut bad = p["line"].clone();
        bad[0][0] = json!(1000.);
        assert!(physical::planar_rectangle(&p["aperture"], &p["plane"], &bad).is_err());
    }
    assert!(
        physical::rectilinear_prisms(&json!([[0, 0], [2, 0], [1, 2]]), &json!([]), 0., 1.).is_err()
    );
    assert!(
        physical::rectilinear_prisms(
            &json!([[0, 0], [10, 0], [10, 10], [0, 10]]),
            &json!([[[0, 2], [2, 2], [2, 4], [0, 4]]]),
            0.,
            1.
        )
        .is_err()
    );
    assert!(
        physical::rectilinear_prisms(
            &json!([[0, 0], [10, 0], [10, 10], [0, 10]]),
            &json!([[[20, 2], [22, 2], [22, 4], [20, 4]]]),
            0.,
            1.
        )
        .is_err()
    );
    let difference = physical::subtract_box([0., 0., 0., 3., 3., 3.], [1., 1., 1., 2., 2., 2.]);
    assert_eq!(difference.len(), 6);
    assert_eq!(
        difference
            .iter()
            .map(|b| (0..3).map(|k| b[k + 3] - b[k]).product::<f64>())
            .sum::<f64>(),
        26.
    );
}
#[test]
fn material_geometry_contact_and_source_changes_are_not_silently_substituted() {
    let data = fixture();
    let original = &data["cases"][0]["simir"];
    for pointer in [
        "/nodes/0/geometry/parameters/size/0",
        "/materials/0/domains/em/conductivity/value",
        "/excitations/0/waveform/integration_line/start/1",
    ] {
        let mut s = original.clone();
        *s.pointer_mut(pointer).unwrap() = json!(123.);
        assert!(Request { simir: s }.plan().is_err(), "{pointer}");
    }
    let mut s = original.clone();
    s["metadata"]["rfic60"]["finite_volume_material_policy"]["solve_inside"] = json!(false);
    assert!(Request { simir: s }.plan().is_err());
    let mut s = original.clone();
    s["metadata"]["rfic60"]["background_union"] = json!({"enabled":true});
    assert!(Request { simir: s }.plan().is_err());
    let s = &data["cases"][5]["simir"];
    let mut changed = s.clone();
    changed["metadata"]["rfic60"]["current_fixture"]["copper"]["conductivity_S_m"] = json!(100.);
    assert!(Request { simir: changed }.plan().is_err());
    let mut changed = s.clone();
    changed["nodes"][0]["geometry"]["parameters"]["size"][0] = json!(3.);
    assert!(Request { simir: changed }.plan().is_err());
    let mut e = s["excitations"][0].clone();
    e["waveform"]["direction_um"][1][0] = json!(1.);
    assert!(current_spec(s, &e).is_err());
    let mut e = s["excitations"][0].clone();
    e["waveform"]["native_current_A"] = json!(-1.);
    assert!(current_spec(s, &e).is_err());
}
#[test]
fn native_geometry_comparison_rejects_lost_material_thickness_volume_and_inventory() {
    let data = fixture();
    let m = &data["cases"][0]["geometry"];
    let original = m["objects"].clone();
    let r = physical::check_native_geometry(m, &original, 1e-5, 1e-5).unwrap();
    assert_eq!(r["passed"], true);
    assert_eq!(r["native_execution_verified"], false);
    for pointer in [
        "/0/bounds_um/5",
        "/0/volume_um3",
        "/0/material/conductivity_S_m",
    ] {
        let mut rows = original.clone();
        *rows.pointer_mut(pointer).unwrap() = json!(123.);
        assert_eq!(
            physical::check_native_geometry(m, &rows, 1e-5, 1e-5).unwrap()["passed"],
            false
        );
    }
    let mut duplicate = original.clone();
    duplicate[1] = duplicate[0].clone();
    assert!(physical::check_native_geometry(m, &duplicate, 1e-5, 1e-5).is_err());
    let mut missing = original.clone();
    missing.as_array_mut().unwrap().pop();
    assert!(physical::check_native_geometry(m, &missing, 1e-5, 1e-5).is_err());
}
