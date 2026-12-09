//! Analytic576-point peak/RMS fixture; no native execution or authority.
use metaclaw_circuit::{
    coupling::{
        Binding,
        coax::*,
        extraction::{AdmittanceSample, ExtractionSamples, Provenance, SourceKind},
    },
    hb::Fourier,
};

fn fixture() -> (
    UniformCoax,
    ExtractionSamples,
    Vec<NativeCoaxObservation>,
    CoaxValidationControls,
) {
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
            geometry_id: "analytic-fixture".into(),
            extraction_id: "analytic-run-not-native".into(),
            circuit_id: "none".into(),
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
            native_run_id: Some("analytic-run-not-native".into()),
            geometry_artifact: "analytic-fixture".into(),
            network_artifact: "analytic-fixture.s2p".into(),
            material_ids: vec!["copper58MSm".into()],
            limitations: vec!["Synthetic normalization fixture, no native authority".into()],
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
    let observations = vec![NativeCoaxObservation {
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
    }];
    let controls = CoaxValidationControls {
        reference_law: Default::default(),
        required_rf_frequencies_hz: frequencies,
        required_observation_frequencies_hz: vec![2e9],
        reference_radial_cells: 256,
        complex_s_relative: 0.03,
        copper_loss_relative: 0.03,
        voltage_current_relative: 0.03,
        fields_relative: 0.03,
        quadrature_relative: 0.003,
        power_closure_incident_relative: 0.005,
        plan_identity: "frozen-pre-extraction-field-comparison".into(),
    };
    (g, network, observations, controls)
}

#[test]
fn accepted_production_comparison_matches_pre_extraction_golden() {
    let (g, network, observations, controls) = fixture();
    let original = compare_native_coax(&g, &network, &observations, &controls).unwrap();
    assert!(original.numerical_checks_accepted);
    assert_eq!(
        serde_json::to_string(&original).unwrap(),
        include_str!("fixtures/coax-field-comparison-before-extraction.json").trim()
    );
    let raw = diagnose_native_coax_fields(
        &g,
        &network.binding,
        &network.provenance,
        &raw_samples(&network),
        &observations,
        &controls,
    )
    .unwrap();
    assert_eq!(
        raw.maximum_quadrature_relative.to_bits(),
        original.maximum_quadrature_relative.to_bits()
    );
    assert_eq!(
        serde_json::to_vec(&raw.observations).unwrap(),
        serde_json::to_vec(&original.observations).unwrap()
    );
    let json = serde_json::to_value(raw).unwrap();
    assert_eq!(json["status"], "raw_unqualified");
    assert!(json.get("numerical_checks_accepted").is_none());
    assert!(json.get("network").is_none());
}

fn raw_samples(network: &ExtractionSamples) -> Vec<RawCoaxIncidentScattering> {
    network
        .samples
        .iter()
        .map(|s| RawCoaxIncidentScattering {
            frequency_hz: s.frequency_hz,
            scattering: sample_scattering(&s.admittance_s)
                .unwrap()
                .map(Fourier::from),
        })
        .collect()
}

#[test]
fn active_raw_s_changes_only_incident_power_indicator_and_remains_unqualified() {
    use metaclaw_circuit::coupling::extraction::parse_touchstone_2port;
    let (g, network, observations, controls) = fixture();
    let mut raw = raw_samples(&network);
    for row in &mut raw {
        row.scattering = [
            Fourier {
                re: 1. + 1e-8,
                im: 0.,
            },
            Fourier::default(),
            Fourier::default(),
            Fourier::default(),
        ];
    }
    let mut text = String::from("# Hz S RI R 50\n");
    for row in &raw {
        text.push_str(&format!(
            "{} {:.17e} 0 0 0 0 0 0 0\n",
            row.frequency_hz, row.scattering[0].re
        ));
    }
    assert!(
        parse_touchstone_2port(&text, network.binding.clone(), network.provenance.clone()).is_err()
    );
    let result = diagnose_native_coax_fields(
        &g,
        &network.binding,
        &network.provenance,
        &raw,
        &observations,
        &controls,
    )
    .unwrap();
    let original = compare_native_coax(&g, &network, &observations, &controls).unwrap();
    let mut actual = serde_json::to_value(&result.observations).unwrap();
    let mut expected = serde_json::to_value(&original.observations).unwrap();
    let gain = 1. + 1e-8;
    assert_eq!(
        result.observations[0].power_closure_incident_relative,
        (1. - gain * gain - observations[0].copper_loss_w.iter().sum::<f64>()).abs()
    );
    actual[0]
        .as_object_mut()
        .unwrap()
        .remove("power_closure_incident_relative");
    expected[0]
        .as_object_mut()
        .unwrap()
        .remove("power_closure_incident_relative");
    assert_eq!(actual, expected);
    assert_eq!(
        serde_json::to_value(result).unwrap()["status"],
        "raw_unqualified"
    );
}

#[test]
fn raw_field_source_plane_roster_and_finite_contracts_refuse() {
    let (g, network, observations, controls) = fixture();
    let raw = raw_samples(&network);
    let mutations: [fn(&mut Binding); 4] = [
        |b| b.reference_planes.reverse(),
        |b| b.port_names.reverse(),
        |b| b.geometry_id = "another-project".into(),
        |b| b.reference_ohms[0] = 75.,
    ];
    for mutate in mutations {
        let mut b = network.binding.clone();
        mutate(&mut b);
        assert!(
            diagnose_native_coax_fields(
                &g,
                &b,
                &network.provenance,
                &raw,
                &observations,
                &controls
            )
            .is_err()
        );
    }
    let mut p = network.provenance.clone();
    p.native_run_id = Some("different-run".into());
    assert!(
        diagnose_native_coax_fields(&g, &network.binding, &p, &raw, &observations, &controls)
            .is_err()
    );
    for mutate in [
        |r: &mut Vec<RawCoaxIncidentScattering>| r[0].scattering[0].re = f64::NAN,
        |r: &mut Vec<RawCoaxIncidentScattering>| r[0].frequency_hz = f64::INFINITY,
        |r: &mut Vec<RawCoaxIncidentScattering>| r.swap(0, 1),
        |r: &mut Vec<RawCoaxIncidentScattering>| {
            r.pop();
        },
    ] {
        let mut r = raw.clone();
        mutate(&mut r);
        assert!(
            diagnose_native_coax_fields(
                &g,
                &network.binding,
                &network.provenance,
                &r,
                &observations,
                &controls
            )
            .is_err()
        );
    }
    let mutations: [fn(&mut NativeCoaxObservation); 7] = [
        |o| o.points_m[0][0] = f64::NAN,
        |o| o.electric_peak[0][0].im = f64::INFINITY,
        |o| o.points_m[0][2] += 1e-5,
        |o| o.incident_powers_w = [0., 1.],
        |o| o.copper_loss_w[0] = -1.,
        |o| {
            o.quadrature_groups.pop();
        },
        |o| o.quadrature_groups[1].start = 0,
    ];
    for mutate in mutations {
        let mut obs = observations.clone();
        mutate(&mut obs[0]);
        assert!(
            diagnose_native_coax_fields(
                &g,
                &network.binding,
                &network.provenance,
                &raw,
                &obs,
                &controls
            )
            .is_err()
        );
    }
}
