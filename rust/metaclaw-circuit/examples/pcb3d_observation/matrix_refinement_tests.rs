use super::*;
fn measured(diagonal: [f64; 2], cross: C, design: &BalancedLossDesign) -> M {
    let b = design.beta;
    let w = design.weaker_common_differential_index;
    let cross = if w == 0 { cross } else { cross.conj() };
    let middle = diagonal[w] + b * b * diagonal[1 - w];
    let norm = 1. + b * b;
    M {
        common_w: diagonal[0],
        differential_w: diagonal[1],
        real_plus_w: (middle + 2. * b * cross.re) / norm,
        real_minus_w: (middle - 2. * b * cross.re) / norm,
        imaginary_plus_w: (middle - 2. * b * cross.im) / norm,
        imaginary_minus_w: (middle + 2. * b * cross.im) / norm,
    }
}
fn input() -> Input {
    let design = balanced_loss_sources(0.25, 0.38, 1e-20).unwrap();
    let cu = measured([0.2, 0.3], C::new(0.01, 0.02), &design);
    let sub = measured([0.05, 0.08], C::new(0.003, -0.004), &design);
    let rad = measured([0.03, 0.06], C::new(0.005, 0.002), &design);
    let scattering = [Fourier::default(); 4];
    let v = real_reference_voltage_basis(&scattering, [50., 50.]).unwrap();
    Input {
        frequency_hz: 2e9,
        scattering,
        actual_drives: design.drives,
        native_copper: cu.clone(),
        native_substrate: sub.clone(),
        levels: COUNTS.map(|count| Level {
            count,
            measured_voltage_basis: v.clone().try_into().unwrap(),
            copper: cu.clone(),
            substrate: sub.clone(),
            radiation: rad.clone(),
        }),
        temperature_k: 300.15,
    }
}
#[test]
fn converged_full_matrices_require_all_baths_bases_levels_and_fixed_witnesses() {
    let v = compare(&input()).unwrap();
    assert_eq!(v["accepted"], true);
    assert_eq!(v["selected_passing_basis"], false);
    let families = v["basis_families"].as_array().unwrap();
    assert_eq!(families.len(), 2);
    for family in families {
        assert_eq!(family["levels"].as_array().unwrap().len(), 4);
        let pairs = family["adjacent_full_matrix_refinements"]
            .as_array()
            .unwrap();
        assert_eq!(pairs.len(), 3);
        for pair in pairs {
            for bath in pair["partitions"].as_array().unwrap() {
                assert_eq!(bath["result"]["directions"].as_array().unwrap().len(), 5);
                assert_eq!(bath["result"]["independent_DUT_transfer"], false);
            }
        }
    }
}
#[test]
fn scalar_material_passes_do_not_hide_radiation_or_unresolved_zero_bath() {
    let mut i = input();
    for level in &mut i.levels[2..] {
        let mut a = values(&level.radiation);
        for x in &mut a {
            *x *= 1.04;
        }
        level.radiation = from_values(a);
    }
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    assert_eq!(
        v["basis_families"][0]["adjacent_full_matrix_refinements"][1]["partitions"][2]["accepted"],
        false
    );
    let mut i = input();
    for level in &mut i.levels {
        level.radiation = from_values([0.; 6]);
    }
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    assert!(
        v["basis_families"][0]["levels"][0]["partitions"][2]["refusal"]
            .as_str()
            .unwrap()
            .contains("no null authority")
    );
}
#[test]
fn scalar_changes_below_one_percent_can_hide_large_weak_or_cross_matrix_changes() {
    let mut i = input();
    let material = sum(&i.native_copper, &i.native_substrate);
    let design = balanced_loss_sources(material.common_w, material.differential_w, 1e-20).unwrap();
    let r = (0.2_f64 * 0.3).sqrt();
    let old = measured(
        [0.2, 0.3],
        C::from_polar(r * 0.999, std::f64::consts::FRAC_PI_4),
        &design,
    );
    let weak = measured(
        [0.2, 0.3],
        C::from_polar(r * 0.998, std::f64::consts::FRAC_PI_4),
        &design,
    );
    assert!(
        values(&old)
            .iter()
            .zip(values(&weak))
            .all(|(a, b)| (a - b).abs() / a.abs().max(b.abs()) < 0.01)
    );
    i.native_copper = old.clone();
    for (n, level) in i.levels.iter_mut().enumerate() {
        level.copper = if n < 2 { old.clone() } else { weak.clone() };
    }
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    let cross = measured(
        [0.2, 0.3],
        C::from_polar(r * 0.999, std::f64::consts::FRAC_PI_4 + 0.002),
        &design,
    );
    assert!(
        values(&old)
            .iter()
            .zip(values(&cross))
            .all(|(a, b)| (a - b).abs() / a.abs().max(b.abs()) < 0.01)
    );
    for level in &mut i.levels[2..] {
        level.copper = cross.clone();
    }
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    let metric = &v["basis_families"][0]["adjacent_full_matrix_refinements"][1]["partitions"][0]["result"]
        ["directions"][0]["comparison"];
    assert!(metric["weak_eigenvalue_relative"].as_f64().unwrap() < 1e-9);
    assert!(metric["full_matrix_whitened_relative"].as_f64().unwrap() > 0.01);
}
#[test]
fn expected_scattering_basis_cannot_be_selected_to_hide_measured_basis_mismatch() {
    let mut i = input();
    for level in &mut i.levels {
        for v in &mut level.measured_voltage_basis {
            v.re *= 1.02;
            v.im *= 1.02;
        }
    }
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    assert_eq!(
        v["basis_families"][1]["both_final_refinements_accepted"],
        true
    );
    assert_eq!(v["voltage_normalizations"][3]["accepted"], false);
}
#[test]
fn psd_inconsistent_powers_wrong_source_and_changed_temperature_refuse() {
    let mut i = input();
    i.levels[3].radiation.real_plus_w = 0.;
    i.levels[3].radiation.real_minus_w = 0.;
    i.levels[3].radiation.imaginary_plus_w = 0.;
    i.levels[3].radiation.imaginary_minus_w = 0.;
    let v = compare(&i).unwrap();
    assert_eq!(v["accepted"], false);
    assert!(
        v["basis_families"][0]["levels"][3]["partitions"][2]["refusal"]
            .as_str()
            .unwrap()
            .contains("six-power")
    );
    let mut i = input();
    i.actual_drives[3].port_phases_deg[0] += 1.;
    assert_eq!(compare(&i).unwrap()["accepted"], false);
    let mut i = input();
    i.temperature_k = 300.;
    assert!(compare(&i).is_err());
}
