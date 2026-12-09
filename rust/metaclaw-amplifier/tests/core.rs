use metaclaw_amplifier::{deck, raw, source, validation};
use nalgebra::Matrix2;
use num_complex::Complex64 as C;
use serde_json::Value;
#[test]
fn canonical_layout_and_deck_are_closed() {
    let p = source::reference()["project"].clone();
    source::validate_project(&p).unwrap();
    assert!(
        deck::compile(&p, false)
            .unwrap()
            .contains("Xnpn13G3 COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10")
    );
    let mut bad = p.clone();
    bad["parameters"]["caller_spice"] = Value::String(".include evil".into());
    assert!(deck::compile(&bad, false).is_err());
    let layout = source::resolve_layout(&p).unwrap();
    assert_eq!(layout["flattened_shapes"].as_array().unwrap().len(), 2881);
}
fn coupled_point() -> Value {
    let mut p = source::reference()["project"].clone();
    p["layout_revision"] = source::candidate()["source"]["revision_id"].clone();
    p["parameters"]["collector_supply_V"] = 1.3.into();
    p["parameters"]["base_bias_supply_V"] = 1.1.into();
    p["source"]["available_power_dBm"] = (-20.0).into();
    p
}
#[test]
fn routed_die_is_one_fixed_geometry_with_the_same_circuit() {
    let p = coupled_point();
    source::validate_project(&p).unwrap();
    let layout = source::resolve_layout(&p).unwrap();
    assert_eq!(layout["flattened_shapes"].as_array().unwrap().len(), 3105);
    assert_eq!(
        layout["variant"]["geometry_revision"],
        source::ROUTED_FIELD_DIE
    );
    assert_eq!(layout["parameters"], p["physical_parameters"]);
    let mut core = p.clone();
    core["layout_revision"] = source::reference()["project"]["layout_revision"].clone();
    assert_eq!(
        deck::compile(&p, false).unwrap(),
        deck::compile(&core, false).unwrap()
    );
    let mut widened = p.clone();
    widened["physical_parameters"]["access_widening_um"] = 0.5.into();
    assert!(
        source::validate_project(&widened)
            .unwrap_err()
            .contains("fixed")
    );
    let mut unknown = p.clone();
    unknown["layout_revision"] = "some-other-die".into();
    assert!(source::validate_project(&unknown).is_err());
}
#[test]
fn retained_field_overlay_is_bound_to_its_die_and_coupled_point() {
    let p = coupled_point();
    let overlay = source::field_overlay_for(&p).unwrap();
    assert_eq!(overlay["sample_count"], 2668);
    assert_eq!(
        overlay["binding"]["port_order"].as_array().unwrap().len(),
        9
    );
    assert_eq!(
        overlay["E_rms_V_m"]["z"]["im"].as_array().unwrap().len(),
        2668
    );
    assert_eq!(
        overlay["H_rms_A_m"]["x"]["re"].as_array().unwrap().len(),
        2668
    );
    // An equivalent number format is the same operating point.
    let mut integer = p.clone();
    integer["source"]["available_power_dBm"] = (-20).into();
    integer["analysis"]["frequency_Hz"] = 50_000_000_000u64.into();
    assert!(source::field_overlay_for(&integer).is_ok());
    for (section, key, value) in [
        ("parameters", "collector_supply_V", 1.5),
        ("parameters", "collector_supply_V", 1.3000001),
        ("parameters", "base_bias_supply_V", 1.05),
        ("source", "available_power_dBm", -30.),
        ("analysis", "frequency_Hz", 51e9),
    ] {
        let mut other = p.clone();
        other[section][key] = value.into();
        let reason = source::field_overlay_for(&other).unwrap_err();
        assert!(reason.contains("different bias, drive"), "{key}: {reason}");
    }
    let mut off = p.clone();
    off["source"]["enabled"] = false.into();
    assert!(source::field_overlay_for(&off).is_err());
    let mut core = p.clone();
    core["layout_revision"] = source::reference()["project"]["layout_revision"].clone();
    let reason = source::field_overlay_for(&core).unwrap_err();
    assert!(reason.contains(source::ROUTED_FIELD_DIE) && reason.contains("ihp-academy-core"));
    assert!(source::field_overlay_for(&source::reference()["project"]).is_err());
}
#[test]
fn incomplete_repeated_nonfinite_and_oversized_raw_refuse() {
    let valid = "Title: Test\nNo. Variables: 2\nNo. Points: 2\nVariables:\n 0 frequency frequency\n 1 v(out) voltage\nValues:\n0 1e9\n 1.2,0.4\n1 2e9\n 1.3,0.5\n";
    let r = raw::parse(valid).unwrap();
    assert_eq!(r["v(out)"][1], C::new(1.3, 0.5));
    for bad in [
        valid.replace("1.3,0.5", "NaN"),
        valid.replace("1 v(out)", "1 frequency"),
        valid.replace("No. Points: 2", "No. Points: 2000000000"),
        valid.replace("1 2e9\n 1.3,0.5\n", ""),
    ] {
        assert!(raw::parse(&bad).is_err());
    }
}
#[test]
fn degenerate_waves_and_compact_model_limits_remain_explicit() {
    assert!(validation::matrix(&Matrix2::zeros(), &Matrix2::zeros()).is_err());
    assert!(validation::limits(0.8, 1.5, 0.01).unwrap().is_empty());
    assert_eq!(validation::limits(0.5, 1.7, 0.03).unwrap().len(), 3);
    let s = validation::stability(&[Matrix2::zeros()]);
    assert!(s["k_factor"][0].is_null());
    assert_eq!(s["unconditionally_stable"][0], false);
}
#[test]
#[ignore = "requires original source-only Python oracle path"]
fn original_decks_and_complex_wave_readback() {
    let root = std::env::var("METACLAW_AMPLIFIER_ORACLE").unwrap();
    let v: Value = serde_json::from_slice(
        &std::fs::read(std::path::Path::new(&root).join("oracle.json")).unwrap(),
    )
    .unwrap();
    for (i, c) in v["decks"].as_array().unwrap().iter().enumerate() {
        assert_eq!(
            deck::compile(&c["project"], c["refined"].as_bool().unwrap()).unwrap(),
            c["deck"].as_str().unwrap(),
            "deck {i}"
        );
    }
    let matrix = |v: &Value| {
        Matrix2::from_fn(|r, c| {
            C::new(
                v[r][c]["re"].as_f64().unwrap(),
                v[r][c]["im"].as_f64().unwrap(),
            )
        })
    };
    for c in v["waves"].as_array().unwrap() {
        let s = validation::matrix(&matrix(&c["voltage"]), &matrix(&c["current"])).unwrap();
        let expected = matrix(&c["s"]);
        assert!((s - expected).norm() < 2e-14);
        let st = validation::stability(&[s]);
        for k in ["k_factor", "delta_magnitude"] {
            assert!(
                (st[k][0].as_f64().unwrap() - c["stability"][k][0].as_f64().unwrap()).abs() < 2e-12
            );
        }
        assert_eq!(
            st["unconditionally_stable"],
            c["stability"]["unconditionally_stable"]
        );
    }
}
