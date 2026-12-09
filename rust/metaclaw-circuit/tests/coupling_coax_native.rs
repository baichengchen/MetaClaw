//! Format/normalization/integral regressions; these are not native solve evidence.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::{
            CoaxValidationControls, NativeCoaxObservation, NativeQuadratureGroup, UniformCoax,
            compare_model_native_coax, compare_native_coax, compare_native_coax_meshes,
            compare_native_sweeps,
        },
        extraction::{AdmittanceSample, ExtractionSamples, Provenance, SourceKind},
    },
    hb::Fourier,
};

#[test]
fn independent_quadratures_and_peak_rms_contract_refuse_source_field_loss_drift() {
    let g = UniformCoax {
        inner_radius_m: 0.0002,
        outer_bore_radius_m: 0.0006980685914923684,
        outer_radius_m: 0.0008980685914923685,
        length_m: 0.001,
        conductivity_s_m: 58e6,
        dielectric_relative_permittivity: 2.25,
        reference_ohms: 50.,
    };
    let frequencies = vec![1e8, 2e9, 4.001e9, 14.01e9];
    let network = ExtractionSamples {
        binding: Binding {
            geometry_id: "explicit-unit-fixture".into(),
            extraction_id: "unit-format-only".into(),
            circuit_id: "none".into(),
            port_names: vec!["P1".into(), "P2".into()],
            reference_planes: vec!["z0".into(), "zL".into()],
            reference_ohms: vec![50., 50.],
            wave_convention: "power-rms:+jwt".into(),
        },
        provenance: Provenance {
            source_kind: SourceKind::NativeOutput,
            native_run_id: Some("unit-regression-not-native-evidence".into()),
            geometry_artifact: "unit-fixture".into(),
            network_artifact: "unit-fixture".into(),
            material_ids: vec!["copper58MSm".into()],
            limitations: vec!["No solver was launched by this test".into()],
        },
        samples: frequencies
            .iter()
            .map(|&f| AdmittanceSample {
                frequency_hz: f,
                admittance_s: g.response(f, 256).unwrap().admittance_s,
            })
            .collect(),
    };
    let response = g.response(2e9, 256).unwrap();
    let direct = network.clone();
    let sweep = compare_native_sweeps(&network, &direct, &frequencies, 0.001).unwrap();
    assert!(sweep.numerical_checks_accepted);
    assert!(!sweep.physical_qualified);
    let mut changed = direct.clone();
    changed.provenance.native_run_id = Some("different-run".into());
    assert!(compare_native_sweeps(&network, &changed, &frequencies, 0.001).is_err());
    let mut changed = direct.clone();
    changed.samples[1].admittance_s[0].re += 0.01;
    assert!(
        !compare_native_sweeps(&network, &changed, &frequencies, 0.001)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut points = Vec::new();
    let mut groups = Vec::new();
    for count in [32, 64] {
        for z in [g.length_m * 0.25, g.length_m * 0.5, g.length_m * 0.75] {
            let start = points.len();
            let radius = (g.inner_radius_m + g.outer_bore_radius_m) / 2.;
            for j in 0..count {
                let t = std::f64::consts::TAU * (j as f64 + 0.5) / count as f64;
                points.push([radius * t.cos(), radius * t.sin(), z]);
            }
            groups.push(NativeQuadratureGroup {
                kind: "ampere_circle".into(),
                count,
                start,
                z_m: z,
            });
            let start = points.len();
            for j in 0..count {
                points.push([
                    g.inner_radius_m
                        + (g.outer_bore_radius_m - g.inner_radius_m) * (j as f64 + 0.5)
                            / count as f64,
                    0.,
                    z,
                ]);
            }
            groups.push(NativeQuadratureGroup {
                kind: "voltage_radial_line".into(),
                count,
                start,
                z_m: z,
            });
        }
    }
    let fields: Vec<_> = points
        .iter()
        .map(|&p| g.rms_fields(&response, p).unwrap())
        .collect();
    let power = 1.
        - num_complex::Complex64::from(response.scattering[0]).norm_sqr()
        - num_complex::Complex64::from(response.scattering[2]).norm_sqr();
    let native = NativeCoaxObservation {
        frequency_hz: 2e9,
        points_m: points,
        electric_peak: fields
            .iter()
            .map(|v| v.0.map(|x| Fourier::from(x * 2_f64.sqrt())))
            .collect(),
        magnetic_peak: fields
            .iter()
            .map(|v| v.1.map(|x| Fourier::from(x * 2_f64.sqrt())))
            .collect(),
        quadrature_groups: groups,
        copper_loss_w: [power * 0.75, power * 0.25],
        field_convention: "HFSS-FieldsCalculator-peak:+jwt".into(),
        incident_powers_w: [1., 0.],
    };
    let controls = CoaxValidationControls {
        reference_law: Default::default(),
        required_rf_frequencies_hz: frequencies.clone(),
        required_observation_frequencies_hz: vec![2e9],
        reference_radial_cells: 256,
        complex_s_relative: 0.03,
        copper_loss_relative: 0.03,
        voltage_current_relative: 0.03,
        fields_relative: 0.03,
        quadrature_relative: 0.003,
        power_closure_incident_relative: 0.005,
        plan_identity: "frozen-unit-contract".into(),
    };
    let result =
        compare_native_coax(&g, &network, std::slice::from_ref(&native), &controls).unwrap();
    assert!(result.numerical_checks_accepted);
    assert!(!result.physical_qualified);
    assert!(result.maximum_quadrature_relative < 0.003);
    // Two supplied copies of one solved mesh cannot establish refinement.
    let observations = std::slice::from_ref(&native);
    let mut coarse = network.clone();
    coarse.binding.extraction_id = "format-only-coarse-run".into();
    coarse.provenance.native_run_id = Some(coarse.binding.extraction_id.clone());
    coarse.binding.geometry_id = coarse.provenance.geometry_artifact.clone();
    let mut fine = coarse.clone();
    fine.binding.extraction_id = "format-only-fine-run".into();
    fine.provenance.native_run_id = Some(fine.binding.extraction_id.clone());
    fine.provenance.network_artifact = "format-only-fine-network".into();
    assert!(
        compare_native_coax_meshes(
            &g,
            (&coarse, observations),
            (&fine, observations),
            &controls
        )
        .unwrap()
        .numerical_checks_accepted
    );
    for repeated in [&coarse, &network] {
        assert!(
            compare_native_coax_meshes(
                &g,
                (repeated, observations),
                (repeated, observations),
                &controls,
            )
            .is_err()
        );
    }
    let mut changed = fine.clone();
    changed.provenance.network_artifact = coarse.provenance.network_artifact.clone();
    assert!(
        compare_native_coax_meshes(
            &g,
            (&coarse, observations),
            (&changed, observations),
            &controls
        )
        .is_err()
    );
    let mut changed = fine.clone();
    changed.binding.reference_planes.reverse();
    assert!(
        compare_native_coax_meshes(
            &g,
            (&coarse, observations),
            (&changed, observations),
            &controls
        )
        .is_err()
    );
    let mut changed = fine.clone();
    changed.provenance.material_ids[0] = "different-copper".into();
    assert!(
        compare_native_coax_meshes(
            &g,
            (&coarse, observations),
            (&changed, observations),
            &controls
        )
        .is_err()
    );
    // Same native decimal frequency expressed in GHz acquires one binary64
    // conversion ULP; the shared literal policy permits that serialization.
    let mut touchstone = String::from("# GHz S RI R 50\n");
    for row in &network.samples {
        let s = metaclaw_circuit::coupling::coax::sample_scattering(&row.admittance_s).unwrap();
        let f = if row.frequency_hz == 4.001e9 {
            "4.001".into()
        } else {
            format!("{}", row.frequency_hz / 1e9)
        };
        touchstone.push_str(&format!(
            "{f} {} {} {} {} {} {} {} {}\n",
            s[0].re, s[0].im, s[2].re, s[2].im, s[1].re, s[1].im, s[3].re, s[3].im
        ));
    }
    let converted = metaclaw_circuit::coupling::extraction::parse_touchstone_2port(
        &touchstone,
        network.binding.clone(),
        network.provenance.clone(),
    )
    .unwrap();
    assert_ne!(converted.samples[2].frequency_hz, frequencies[2]);
    assert!(
        compare_native_coax(&g, &converted, std::slice::from_ref(&native), &controls)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut changed = converted.clone();
    changed.samples[2].frequency_hz = frequencies[2] + 1.;
    assert!(compare_native_coax(&g, &changed, std::slice::from_ref(&native), &controls).is_err());
    for bad in ["nan", "1e-999"] {
        let raw = touchstone.replace("4.001 ", &format!("{bad} "));
        assert!(
            metaclaw_circuit::coupling::extraction::parse_touchstone_2port(
                &raw,
                network.binding.clone(),
                network.provenance.clone()
            )
            .is_err()
        );
    }
    // Exact-network agreement cannot waive independently observed loss. This
    // synthetic resistor fixture only exercises admission, never native proof.
    use metaclaw_circuit::coupling::foster::{
        Coverage, FosterBasis, FosterTerm, synthesize_foster,
    };
    let model = synthesize_foster(
        2,
        &[FosterTerm {
            basis: FosterBasis::Conductance,
            coefficient_s: vec![0.01, 0., 0., 0.01],
        }],
        &Coverage {
            minimum_hz: 0.,
            maximum_hz: 14.01e9,
            dc_valid: true,
        },
    )
    .unwrap();
    let mut resistor_network = network.clone();
    for row in &mut resistor_network.samples {
        row.admittance_s = model
            .admittance(row.frequency_hz)
            .unwrap()
            .into_iter()
            .map(Fourier::from)
            .collect();
    }
    let mut resistor_observation = native.clone();
    resistor_observation.copper_loss_w = [4. / 9., 4. / 9.];
    let comparison = compare_model_native_coax(
        &model,
        &resistor_network,
        std::slice::from_ref(&resistor_observation),
        &controls,
    )
    .unwrap();
    assert!(comparison.numerical_checks_accepted);
    resistor_observation.copper_loss_w = [0.8, 1.2];
    let comparison = compare_model_native_coax(
        &model,
        &resistor_network,
        &[resistor_observation],
        &controls,
    )
    .unwrap();
    assert_eq!(comparison.maximum_absolute_admittance_error_s, 0.);
    assert!(!comparison.numerical_checks_accepted);
    let mut changed = native.clone();
    changed.incident_powers_w = [0., 1.];
    assert!(compare_native_coax(&g, &network, &[changed], &controls).is_err());
    let mut changed = native.clone();
    for value in changed.electric_peak.iter_mut().flatten() {
        value.re *= 2.;
        value.im *= 2.;
    }
    assert!(
        !compare_native_coax(&g, &network, &[changed], &controls)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut changed = native.clone();
    changed.copper_loss_w = [0., 0.];
    assert!(
        !compare_native_coax(&g, &network, &[changed], &controls)
            .unwrap()
            .numerical_checks_accepted
    );
    let mut changed = native;
    changed.points_m[0][2] += 1e-5;
    assert!(compare_native_coax(&g, &network, &[changed], &controls).is_err());
}
