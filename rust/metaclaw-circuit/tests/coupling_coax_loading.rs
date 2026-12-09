//! Numerical format/rejection fixtures only; no native simulation is performed.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            DutLoadingControls, DutPortHarmonic, PlanarCoaxControls, UniformCoax,
            audit_native_dut_loading, reduce_planar_coax,
        },
        extraction::{AdmittanceSample, ExtractionSamples, Provenance, SourceKind},
    },
    hb::Fourier,
};
#[test]
fn actual_port_current_and_loss_gates_cannot_be_replaced_by_matrix_bound() {
    let g = UniformCoax {
        inner_radius_m: 0.0002,
        outer_bore_radius_m: 0.0006980685914923684,
        outer_radius_m: 0.0008980685914923685,
        length_m: 0.001,
        conductivity_s_m: 58e6,
        dielectric_relative_permittivity: 2.25,
        reference_ohms: 50.,
    };
    let controls = PlanarCoaxControls {
        spectral_terms: 16384,
        projection_shifts_hz: vec![1e8, 2.7e8, 7.3e8, 1.98e9, 5.27e9, 14.01e9],
        sections: 2,
        minimum_hz: 1e8,
        maximum_hz: 14.01e9,
        plan_identity: "unit-only-planar".into(),
    };
    let model = reduce_planar_coax(&g, &controls).unwrap().model;
    let native = ExtractionSamples {
        binding: Binding {
            geometry_id: "unit-geometry".into(),
            extraction_id: "unit-run-NOT-native-evidence".into(),
            circuit_id: "unit".into(),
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
            native_run_id: Some("unit-run-NOT-native-evidence".into()),
            geometry_artifact: "unit-geometry".into(),
            network_artifact: "unit-fixture".into(),
            material_ids: vec!["unit-Cu".into()],
            limitations: vec!["Synthetic API fixture, no native evidence".into()],
        },
        samples: [2e9, 4e9, 6e9]
            .iter()
            .map(|&f| AdmittanceSample {
                frequency_hz: f,
                admittance_s: model
                    .admittance(f)
                    .unwrap()
                    .iter()
                    .copied()
                    .map(Fourier::from)
                    .collect(),
            })
            .collect(),
    };
    let mut harmonics = vec![DutPortHarmonic {
        harmonic: 0,
        frequency_hz: 0.,
        rms_voltages_v: [Fourier::default(); 2],
    }];
    for h in 1..=2 {
        let f = h as f64 * 2e9;
        let response = g.planar_completion_response(f).unwrap();
        harmonics.push(DutPortHarmonic {
            harmonic: h,
            frequency_hz: f,
            rms_voltages_v: [
                g.rms_voltage_current(&response, 0.).unwrap().0.into(),
                g.rms_voltage_current(&response, g.length_m)
                    .unwrap()
                    .0
                    .into(),
            ],
        });
    }
    let c = DutLoadingControls {
        plan_identity: "frozen-unit-current-power".into(),
        fundamental_hz: 2e9,
        maximum_harmonic: 2,
        current_floor_a: 2e-12,
        power_floor_w: 2e-22,
        maximum_entry_y_error_s: 0.001,
        maximum_current_normalized_error: 0.01,
        maximum_power_normalized_error: 0.03,
    };
    let result = audit_native_dut_loading(&g, &model, &native, &harmonics, &c).unwrap();
    assert!(result.numerical_checks_accepted && result.rows[0].current_floor_dominated);
    assert!(
        !result.physical_qualified
            && !result.independent_native_nonlinear_resolve
            && !result.response_perturbation_bound
    );
    let mut changed = native.clone();
    changed.samples[0].admittance_s[0].im += 0.0005;
    let report = audit_native_dut_loading(&g, &model, &changed, &harmonics, &c).unwrap();
    assert!(report.rows[1].y_accepted && !report.rows[1].current_accepted);
    assert!(report.rows[1].current_normalized_error < 0.1 && !report.numerical_checks_accepted);
    let mut changed = native.clone();
    changed.samples[0].admittance_s[0].re += 0.0001;
    let report = audit_native_dut_loading(&g, &model, &changed, &harmonics, &c).unwrap();
    assert!(
        report.rows[1].y_accepted
            && !report.rows[1].power_accepted
            && !report.numerical_checks_accepted
    );
    let mut changed = harmonics.clone();
    changed[1].frequency_hz += 1.;
    assert!(audit_native_dut_loading(&g, &model, &native, &changed, &c).is_err());
    let mut changed = harmonics.clone();
    changed[1].rms_voltages_v[0].re = f64::NAN;
    assert!(audit_native_dut_loading(&g, &model, &native, &changed, &c).is_err());
    let mut changed = c.clone();
    changed.maximum_current_normalized_error = 0.1;
    assert!(audit_native_dut_loading(&g, &model, &native, &harmonics, &changed).is_err());
    let mut changed = c.clone();
    changed.power_floor_w = 1e-10;
    assert!(audit_native_dut_loading(&g, &model, &native, &harmonics, &changed).is_err());
    let mut changed = native.clone();
    changed.samples.remove(0);
    assert!(audit_native_dut_loading(&g, &model, &changed, &harmonics, &c).is_err());
}
