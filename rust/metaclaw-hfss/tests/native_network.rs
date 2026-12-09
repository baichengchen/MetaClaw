use metaclaw_hfss::native::{network, saved_outputs::Scope};
use serde_json::json;
use std::path::Path;

#[test]
fn export_keeps_native_z_and_s_as_distinct_vendor_requests() {
    let s =
        network::export_arguments(Path::new("s.s1p"), "study_design : DesignSweep", "S").unwrap();
    let z =
        network::export_arguments(Path::new("z.tab"), "study_design : DesignSweep", "Z").unwrap();
    assert_eq!(s.0[2], json!(3));
    assert_eq!(z.0[2], json!(2));
    assert_eq!(z.0[4], json!([60e9]));
    assert_eq!(z.0[6], json!(50.));
    assert_eq!(z.0[7], json!("Z"));
    assert_eq!(s.0[7], json!("S"));
    assert_eq!(z.0[9], json!(1));
    assert!(network::export_arguments(Path::new("x"), "Other : LastAdaptive", "Z").is_err());
    assert!(network::export_arguments(Path::new("x"), "study_design : DesignSweep", "Y").is_err());
}

#[test]
fn real_imaginary_ohms_are_read_without_normalizing_by_fifty() {
    let text = "Freq [GHz]\tRe(Z(P1,P1)) [ohm]\tIm(Z(P1,P1)) [ohm]\n60\t36.86\t-58.08\n";
    assert_eq!(network::parse_z_tab(text).unwrap(), [36.86, -58.08]);
    for replacement in ["mOhm", "S", "", "degree"] {
        assert!(network::parse_z_tab(&text.replace("ohm", replacement)).is_err());
    }
    assert!(network::parse_z_tab(&text.replace("P1", "P2")).is_err());
    assert!(network::parse_z_tab(&text.replace("60\t", "59\t")).is_err());
    assert!(network::parse_z_tab(&text.replace("36.86", "NaN")).is_err());
    assert!(network::parse_z_tab(&(text.to_owned() + "61 1 2\n")).is_err());
}

#[test]
fn source_derived_impedance_preserves_retained_c03_values() {
    // Retained native08 SAVED_OUTPUTS.json, not an independent Z fixture.
    let z = network::from_s([0.2044725088121708, -0.5319829495300556]).unwrap();
    let retained = [36.8603211554472, -58.08499436821177];
    assert!((z[0] - retained[0]).hypot(z[1] - retained[1]) < 1e-12);
    assert_eq!(network::from_s([0., 0.]).unwrap(), [50., 0.]);
    assert!(network::from_s([1., 0.]).is_err());
    assert!(network::from_s([f64::NAN, 0.]).is_err());
}

#[test]
fn disagreement_is_retained_and_fails_without_changing_native_value() {
    let result = network::comparison([36.86, -58.08], [36.86, -58.]);
    assert_eq!(result["passed"], json!(false));
    assert!((result["absolute_delta_ohm"].as_f64().unwrap() - 0.08).abs() < 1e-12);
}

#[test]
fn output_subset_is_explicit_and_unknown_scope_is_refused() {
    assert_eq!(Scope::default(), Scope::Complete);
    assert_eq!(
        serde_json::from_value::<Scope>(json!("network_only")).unwrap(),
        Scope::NetworkOnly
    );
    assert!(serde_json::from_value::<Scope>(json!("skip_required_outputs")).is_err());
}

#[test]
fn retained_native_z_is_differentially_checked_against_separate_native_s() {
    let readback =
        network::read_z_tab(include_str!("fixtures/native_v242_c03_impedance.tab")).unwrap();
    let s = metaclaw_hfss::native::saved_outputs::parse_touchstone(include_str!(
        "fixtures/native_v242_c03_network.s1p"
    ))
    .unwrap();
    let derived = network::from_s(s).unwrap();
    let comparison = network::comparison(readback.impedance_ohm, derived);
    assert_eq!(comparison["passed"], json!(true));
    assert!(comparison["absolute_delta_ohm"].as_f64().unwrap() < 1e-12);
    assert_eq!(readback.frequency_ulp_distance, 1);
    assert_eq!(
        readback.impedance_ohm,
        [36.8603211554472, -58.084994368211774]
    );
    println!(
        "{}",
        json!({"schema":"metaclaw.hfss.native-z-offline-verification/1",
        "native_attempt":"native15","native_worker_attempt_passed":false,
        "corrected_rust_parser_passed":true,"s11":s,"zin_s_derived_ohm":derived,
        "native_z_readback":readback,"comparison":comparison,"fresh_solve":false,
        "independent_reference_qualified":false,"corrected_worker_native_rerun":false})
    );
}

#[test]
fn native_vendor_header_binds_mode_port_columns_and_frequency_without_guessing() {
    let text = include_str!("fixtures/native_v242_c03_impedance.tab");
    for changed in [
        text.replace("Port(P1)", "Port(P2)"),
        text.replace("Mode(1)", "Mode(2)"),
        text.replace("Z[1,1]_Re", "Z[2,1]_Re"),
        text.replace("Z[1,1]_Im", "Z[1,1]_Magnitude"),
        text.replace("5.99999999999999924E+10", "5.999E+10"),
    ] {
        assert!(network::read_z_tab(&changed).is_err());
    }
}
