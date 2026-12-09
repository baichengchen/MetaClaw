//! Gamma reader contracts only; synthetic values are never native evidence.
use metaclaw_circuit::coupling::{
    Binding,
    coax::{NativePortGamma, NativePortSpectrum, UniformCoax, compare_native_port_spectrum},
    extraction::{Provenance, SourceKind},
};

#[test]
fn complete_six_mode_source_binding_and_evanescence_are_required() {
    let geometry = UniformCoax {
        inner_radius_m: 0.0002,
        outer_bore_radius_m: 0.0006980685914923684,
        outer_radius_m: 0.0008980685914923685,
        length_m: 0.001,
        conductivity_s_m: 58e6,
        dielectric_relative_permittivity: 2.25,
        reference_ohms: 50.,
    };
    let reference = geometry.response(14.01e9, 256).unwrap().propagation_per_m;
    let mut modes = Vec::new();
    for port in ["P1", "P2"] {
        for mode in 1..=3 {
            modes.push(NativePortGamma {
                port: port.into(),
                mode,
                native_expression: format!("Gamma({port}:{mode})"),
                alpha_per_m: if mode == 1 { reference.re } else { 1000. },
                beta_rad_per_m: if mode == 1 { reference.im } else { 1. },
            });
        }
    }
    let spectrum = NativePortSpectrum {
        geometry: geometry.clone(),
        frequency_hz: 14.01e9,
        unit_context: "alpha:Np/m;beta:rad/m;time:+jwt".into(),
        modes,
        binding: Binding {
            geometry_id: "unit-project-not-native".into(),
            extraction_id: "unit-run-not-native".into(),
            circuit_id: "independent-port-diagnostic".into(),
            port_names: vec!["P1".into(), "P2".into()],
            reference_planes: vec![
                "actual-annular-face:z=0m".into(),
                "actual-annular-face:z=0.001m".into(),
            ],
            reference_ohms: vec![50., 50.],
            wave_convention: "power-rms:+jwt".into(),
        },
        provenance: Provenance {
            source_kind: SourceKind::NativeOutput,
            native_run_id: Some("unit-run-not-native".into()),
            geometry_artifact: "unit-project-not-native".into(),
            network_artifact: "synthetic-six-row-gamma".into(),
            material_ids: vec!["copper58MSm".into(), "dielectric-er2p25".into()],
            limitations: vec!["This test did not execute a native eigensolve".into()],
        },
    };
    let report = compare_native_port_spectrum(&geometry, &spectrum).unwrap();
    assert!(report.numerical_checks_accepted);
    assert!(!report.physical_qualified && !report.cutoff_frequency_inferred);
    assert_eq!(report.higher_mode_decay_lengths_m.len(), 4);
    let mut coarse = spectrum.clone();
    coarse.modes[1].beta_rad_per_m = 0.;
    let mut fine = coarse.clone();
    fine.provenance.native_run_id = Some("independent-fine-run".into());
    fine.binding.extraction_id = "independent-fine-run".into();
    fine.provenance.geometry_artifact = "independent-fine-project".into();
    fine.binding.geometry_id = "independent-fine-project".into();
    fine.provenance.network_artifact = "independent-fine-gamma".into();
    fine.modes[1].beta_rad_per_m = 1e-12;
    let refined =
        metaclaw_circuit::coupling::coax::compare_native_port_spectra(&geometry, &coarse, &fine)
            .unwrap();
    assert!(refined.numerical_checks_accepted && !refined.physical_qualified);
    assert!(refined.rows[1].beta_floor_dominated);
    assert_eq!(refined.rows[1].beta_absolute_difference_rad_per_m, 1e-12);
    fine.modes[1].beta_rad_per_m = 1e-11;
    let refined =
        metaclaw_circuit::coupling::coax::compare_native_port_spectra(&geometry, &coarse, &fine)
            .unwrap();
    assert!(refined.rows[1].complex_indicator < 0.005);
    assert!(!refined.rows[1].indicators_accepted);
    assert!(!refined.numerical_checks_accepted);
    assert!(
        metaclaw_circuit::coupling::coax::compare_native_port_spectra(&geometry, &coarse, &coarse)
            .is_err()
    );
    let mut equivalent = spectrum.clone();
    equivalent.geometry.outer_radius_m = f64::from_bits(geometry.outer_radius_m.to_bits() + 1);
    assert!(
        compare_native_port_spectrum(&geometry, &equivalent)
            .unwrap()
            .numerical_checks_accepted
    );
    for alpha in [0., -1.] {
        let mut changed = spectrum.clone();
        changed.modes[1].alpha_per_m = alpha;
        let report = compare_native_port_spectrum(&geometry, &changed).unwrap();
        assert!(!report.numerical_checks_accepted);
        assert!(report.higher_mode_decay_lengths_m[0].2.is_none());
    }
    let mut changed = spectrum.clone();
    changed.modes[4].beta_rad_per_m = 1000.;
    assert!(
        !compare_native_port_spectrum(&geometry, &changed)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut changed = spectrum.clone();
    changed.modes[0].beta_rad_per_m *= 1.1;
    assert!(
        !compare_native_port_spectrum(&geometry, &changed)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut changed = spectrum.clone();
    changed.modes.pop();
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    let mut changed = spectrum.clone();
    changed.modes[1] = changed.modes[0].clone();
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    let mut changed = spectrum.clone();
    changed.modes[0].native_expression = "Gamma(P2:1)".into();
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    let mut changed = spectrum.clone();
    changed.binding.extraction_id = "other-run".into();
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    let mut changed = spectrum.clone();
    changed.unit_context = "unitless".into();
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    let mut changed = spectrum.clone();
    changed.geometry.conductivity_s_m = 57e6;
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    for invalid in [f64::NAN, f64::INFINITY] {
        let mut changed = spectrum.clone();
        changed.modes[3].alpha_per_m = invalid;
        assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
    }
    let mut changed = spectrum.clone();
    changed.modes[1].alpha_per_m = f64::from_bits(1);
    assert!(compare_native_port_spectrum(&geometry, &changed).is_err());
}
