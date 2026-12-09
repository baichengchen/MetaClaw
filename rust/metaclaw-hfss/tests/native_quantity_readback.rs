//! Offline normalization/regression checks. Historical native fixtures remain
//! unchanged; these alternate spellings are explicitly synthetic observations.
use metaclaw_hfss::native::{self, materials::Material, patch, radiation};
use serde_json::json;

#[test]
fn saved_frozen_patch_accepts_equivalent_frequency_units_but_not_changed_values() {
    let saved = include_str!("fixtures/patch_native14_selected_settings.txt")
        .replace("HFSS Hybrid Modal Network", native::V242_MODAL_SOLUTION);
    patch::readback::verify_saved_scope(&saved, "HFSSDesign1").unwrap();
    let equivalent = saved
        .replace("'60000000000Hz'", "' 6.00000000000000e1 GHz '")
        .replace("MinimumPasses=5", "MinimumPasses=5.000e0");
    patch::readback::verify_saved_scope(&equivalent, "HFSSDesign1").unwrap();
    for bad in ["'60.01GHz'", "'NaNGHz'", "'1e999GHz'", "'60mm'"] {
        assert!(patch::readback::verify_saved_scope(
            &saved.replace("'60000000000Hz'", bad),
            "HFSSDesign1"
        )
        .is_err());
    }
    assert!(patch::readback::verify_saved_scope(
        &saved.replace("MinimumPasses=5", "MinimumPasses=5.00000000001"),
        "HFSSDesign1"
    )
    .is_err());
    assert!(patch::readback::verify_saved_scope(
        &saved.replace("HFSSDesign1", "AnotherDesign"),
        "HFSSDesign1"
    )
    .is_err());
}

#[test]
fn saved_sphere_angles_normalize_without_normalizing_enum_or_coordinate_identity() {
    let sphere = radiation::Sphere {
        name: "FarFieldSphere".into(),
        theta_deg: [0., 180., 5.],
        phi_deg: [-180., 180., 5.],
    };
    let saved = include_str!("fixtures/printed_patch_v242_sphere.txt");
    let alternate = saved
        .replace("'180deg'", "' 1.80000000000000e2 deg '")
        .replace("'-180deg'", "'-3.141592653589793rad'")
        .replace("'0deg'", "'-0.000deg'");
    radiation::verify_saved(&alternate, std::slice::from_ref(&sphere)).unwrap();
    for (old, new) in [
        ("'180deg'", "'180.001deg'"),
        ("'0deg'", "'1e-320deg'"),
        ("'0deg'", "'NaNdeg'"),
        ("'Global'", "'global'"),
        ("'Linear'", "'linear'"),
    ] {
        assert!(
            radiation::verify_saved(&saved.replace(old, new), std::slice::from_ref(&sphere))
                .is_err()
        );
    }
}

#[test]
fn material_readback_retains_existing_numeric_threshold_and_solve_inside_classification() {
    let mut material = Material {
        name: "CustomMaterial".into(),
        relative_permittivity: 2.57,
        relative_permeability: 1.,
        conductivity_s_m: 10.,
        dielectric_loss_tangent: 0.015,
    };
    let mut raw = json!([
        "NAME:CustomMaterial",
        "permittivity:=",
        " 2.570000000000000e0 ",
        "permeability:=",
        "+1.000",
        "conductivity:=",
        "1.0e1 S/m",
        "dielectric_loss_tangent:=",
        "1.50e-2"
    ]);
    material.verify(&raw).unwrap();
    raw[2] = json!(2.570001);
    assert!(material.verify(&raw).is_err());
    raw[2] = json!(2.57);
    material.conductivity_s_m = 100000.;
    raw[6] = json!(100000.);
    material.verify(&raw).unwrap();
    raw[6] = json!(99999.99999999999_f64);
    assert!(material.verify(&raw).is_err());
    raw[6] = json!("NaNS/m");
    assert!(material.verify(&raw).is_err());
}

#[test]
fn frozen_source_values_accept_literal_format_changes_without_any_numeric_allowance() {
    use native::saved_outputs::{source_readback_equal, validate_source};
    let saved = json!({"sources":["P1"], "modes":["1"], "magnitudes":["1W"],
        "phases":["0deg"], "port_post_processing":false});
    let mut observed = saved.clone();
    observed["magnitudes"] = json!([" +1.00000000000000e0 W "]);
    observed["phases"] = json!(["'-0.000e0 deg'"]);
    validate_source(&observed).unwrap();
    assert!(source_readback_equal(&observed, &saved));
    for (key, raw) in [
        ("magnitudes", "1.0000000000000002W"),
        ("magnitudes", "1000mW"),
        ("magnitudes", "NaNW"),
        ("magnitudes", "Power"),
        ("magnitudes", "1mm"),
        ("phases", "1e-320deg"),
        ("phases", "1e-999deg"),
        ("phases", "Infdeg"),
        ("phases", "Phase"),
    ] {
        let mut bad = observed.clone();
        bad[key] = json!([raw]);
        assert!(validate_source(&bad).is_err(), "{key}={raw}");
        assert!(!source_readback_equal(&bad, &saved), "{key}={raw}");
    }
    for (key, value) in [
        ("sources", json!(["p1"])),
        ("modes", json!(["1.0"])),
        ("port_post_processing", json!(0)),
        ("magnitudes", json!(["1W", "0W"])),
    ] {
        let mut bad = observed.clone();
        bad[key] = value;
        assert!(!source_readback_equal(&bad, &saved), "{key}");
    }
    assert!(!source_readback_equal(&json!({}), &json!({})));

    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/network_export_original.json")).unwrap();
    let request: native::network_export::Request =
        serde_json::from_value(fixture["cases"][1]["request"].clone()).unwrap();
    let original = json!({"sources":["port1","port2"], "modes":["1","1"],
        "magnitudes":["1W","0W"], "phases":["0deg","0deg"], "port_post_processing":0.});
    let mut alternate = original.clone();
    alternate["magnitudes"] = json!(["1.000e0 W", "-0.0W"]);
    alternate["phases"] = json!(["0.00deg", " -0.0 deg "]);
    request.validate_source(&alternate).unwrap();
    assert!(source_readback_equal(&alternate, &original));
    alternate["magnitudes"][0] = json!("1.0000000000000002W");
    assert!(request.validate_source(&alternate).is_err());
    assert!(!source_readback_equal(&alternate, &original));
}

#[test]
fn native_coordinates_accept_whitespace_without_units_expressions_or_new_tolerances() {
    assert_eq!(
        native::unitcell::native_point(&json!([" +1.234e0 ", "-0.0", "2e-3"])).unwrap(),
        [1.234, -0., 0.002]
    );
    for raw in ["1mm", "Height", "NaN", "Inf", "1e999", "1e-999"] {
        assert!(
            native::unitcell::native_point(&json!([raw, "0", "0"])).is_err(),
            "{raw}"
        );
    }
}
