//! Independent complex RC/TEM-shaped fields and strict four-level convergence.
use metaclaw_circuit::{
    coupling::coax::{
        BalancedLossMeasurements, CoherentLossDrive, CoherentPortPlaneFields, FieldLossControls,
        TerminalRefinementInput, TerminalRefinementModel, UniformCoax, coherent_port_plane_roster,
        coherent_port_plane_roster_with_counts, compare_terminal_integral_refinements,
        integrate_coherent_port_planes_with_counts,
    },
    hb::Fourier,
};
use num_complex::Complex64 as C;
use serde_json::Value;

fn number(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}
fn matrix(v: &Value) -> Vec<C> {
    v.as_array()
        .unwrap()
        .iter()
        .flat_map(|r| r.as_array().unwrap())
        .map(|z| C::new(number(&z["re"]), number(&z["im"])))
        .collect()
}
fn fixture() -> (UniformCoax, Value) {
    let modal: Value = serde_json::from_str(include_str!(
        "fixtures/coax-planar-modal/golden-subset.json"
    ))
    .unwrap();
    (
        serde_json::from_value(modal["geometry"].clone()).unwrap(),
        serde_json::from_str(include_str!("fixtures/balanced-field-loss/reference.json")).unwrap(),
    )
}
fn source(role: &str) -> CoherentLossDrive {
    let r = 1. / 2_f64.sqrt();
    let wave = match role {
        "P1_only" => [C::new(1., 0.), C::default()],
        "P2_only" => [C::default(), C::new(1., 0.)],
        "common" => [C::new(r, 0.), C::new(r, 0.)],
        "differential" => [C::new(r, 0.), C::new(-r, 0.)],
        _ => panic!("known test source"),
    };
    CoherentLossDrive {
        role: role.into(),
        incident_wave_sqrt_w: wave.map(Fourier::from),
        port_powers_w: wave.map(|v| v.norm_sqr()),
        port_phases_deg: wave.map(|v| {
            if v == C::default() {
                0.
            } else {
                v.arg().to_degrees()
            }
        }),
    }
}
fn fields(
    g: &UniformCoax,
    f: &Value,
    source: CoherentLossDrive,
    counts: &[usize],
) -> CoherentPortPlaneFields {
    let a = source.incident_wave_sqrt_w.map(C::from);
    let av = matrix(&f["A_RMS_V_per_sqrt_W"]);
    let y = matrix(&f["known_Y_Siemens"]);
    let v = [av[0] * a[0] + av[1] * a[1], av[2] * a[0] + av[3] * a[1]];
    let i = [y[0] * v[0] + y[1] * v[1], y[2] * v[0] + y[3] * v[1]];
    let roster = coherent_port_plane_roster_with_counts(g, counts).unwrap();
    let mut electric = Vec::new();
    let mut magnetic = Vec::new();
    for p in &roster.points_m {
        let port = usize::from(p[2] == g.length_m);
        let r = p[0].hypot(p[1]);
        let e = 2_f64.sqrt() * v[port] / (r * (g.outer_bore_radius_m / g.inner_radius_m).ln());
        let sign = if port == 0 { 1. } else { -1. };
        let h = sign * 2_f64.sqrt() * i[port] / (std::f64::consts::TAU * r);
        electric.push([e * p[0] / r, e * p[1] / r, C::default()].map(Fourier::from));
        magnetic.push([-h * p[1] / r, h * p[0] / r, C::default()].map(Fourier::from));
    }
    CoherentPortPlaneFields {
        frequency_hz: 2e9,
        source,
        points_m: roster.points_m,
        groups: roster.groups,
        electric_peak: electric,
        magnetic_peak: magnetic,
        field_convention: "HFSS-FieldsCalculator-peak:+jwt".into(),
    }
}
fn input() -> TerminalRefinementInput {
    let (g, f) = fixture();
    let s = matrix(&f["S_at_real_50ohm_references"])
        .into_iter()
        .map(Fourier::from)
        .collect::<Vec<_>>();
    let counts = [64, 128, 256, 512];
    let patterns = ["P1_only", "P2_only", "common", "differential"]
        .into_iter()
        .map(|role| {
            integrate_coherent_port_planes_with_counts(
                &g,
                &s,
                &fields(&g, &f, source(role), &counts),
                &counts,
            )
            .unwrap()
        })
        .collect();
    let loss = |name: &str| {
        number(
            &f["coherent_sources"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["id"] == name)
                .unwrap()["surface_loss_W"],
        )
    };
    TerminalRefinementInput {
        scattering: s,
        patterns,
        measurements: BalancedLossMeasurements {
            common_w: loss("common_direct"),
            differential_w: loss("differential_direct"),
            real_plus_w: loss("balanced_plus"),
            real_minus_w: loss("balanced_minus"),
            imaginary_plus_w: loss("balanced_plus_j"),
            imaginary_minus_w: loss("balanced_minus_j"),
        },
        controls: FieldLossControls {
            reference_ohms: [50., 50.],
            temperature_k: 300.,
            minimum_resolved_direct_loss_w: 1e-20,
            maximum_voltage_basis_condition: 1e8,
            maximum_relative_solve_residual: 1e-10,
        },
        model: TerminalRefinementModel {
            admittance_s: matrix(&f["known_Y_Siemens"])
                .into_iter()
                .map(Fourier::from)
                .collect(),
            port_transfer_v_per_a: vec![Fourier { re: 10., im: 0. }; 2],
            // Independent100Gohm shunts; branchRC carries no common current.
            passive_output_noise_v2_hz: 2. * 1.380649e-23 * 300. * 2. * 1e-11 * 100.,
        },
    }
}

#[test]
fn opt_in_rosters_are_bounded_and_legacy_coordinates_are_identical() {
    let (g, _) = fixture();
    assert_eq!(
        serde_json::to_value(coherent_port_plane_roster(&g).unwrap()).unwrap(),
        serde_json::to_value(coherent_port_plane_roster_with_counts(&g, &[32, 64]).unwrap())
            .unwrap()
    );
    let fine = coherent_port_plane_roster_with_counts(&g, &[64, 128, 256, 512]).unwrap();
    assert_eq!(fine.points_m.len(), 3840);
    assert_eq!(fine.groups.len(), 16);
    for counts in [
        vec![],
        vec![64],
        vec![64, 32],
        vec![64, 256],
        vec![32, 64, 128, 256, 512],
        vec![256, 512, 1024],
        vec![63, 126],
    ] {
        assert!(coherent_port_plane_roster_with_counts(&g, &counts).is_err());
    }
}

#[test]
fn analytic_log_voltage_and_ampere_integrals_converge_with_complex_four_source_fields() {
    // Optional no-native wire-codec fixture for the Python orchestration replay.
    // The reference fields are generated here, in Rust, from the independent RC.
    if let Some(path) = std::env::var_os("METACLAW_TERMINAL_WIRE_FIXTURE") {
        let (g, f) = fixture();
        let mut patterns = serde_json::Map::new();
        for role in ["P1_only", "P2_only", "common", "differential"] {
            patterns.insert(
                role.into(),
                serde_json::to_value(fields(&g, &f, source(role), &[64, 128, 256, 512])).unwrap(),
            );
        }
        let value = serde_json::json!({"native_evidence":false,"geometry":g,
            "roster":coherent_port_plane_roster_with_counts(&g,&[64,128,256,512]).unwrap(),
            "scattering":matrix(&f["S_at_real_50ohm_references"]).into_iter().map(Fourier::from).collect::<Vec<_>>(),
            "patterns":patterns});
        std::fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
    }
    let data = input();
    for pattern in &data.patterns {
        assert!(pattern.all_level_calibrations_accepted);
        for pair in pattern.levels.windows(2) {
            let ratio = pair[0].voltage_normalized_error / pair[1].voltage_normalized_error;
            assert!((3.95..4.05).contains(&ratio));
        }
        assert!(
            pattern
                .levels
                .iter()
                .all(|v| v.current_normalized_error < 1e-10)
        );
    }
    let result = compare_terminal_integral_refinements(&data).unwrap();
    assert!(
        result.numerical_reference_accepted
            && !result.physical_qualified
            && !result.selected_passing_basis
    );
    assert!(result.both_families_final_two_matrix_refinements_accepted);
    assert!(
        result
            .basis_families
            .iter()
            .all(|f| f.levels.len() == 4 && f.adjacent_matrix_refinements.len() == 3)
    );
}

#[test]
fn late_common_column_error_cannot_select_earlier_pairs_or_the_other_passing_family() {
    let mut data = input();
    let common = data
        .patterns
        .iter_mut()
        .find(|p| p.source.role == "common")
        .unwrap();
    common.levels[3].voltage_rms_v[0].re *= 1.0001;
    // The supplied flags remaintrue; the API recomputes actual conditions.
    let result = compare_terminal_integral_refinements(&data).unwrap();
    let direct = &result.basis_families[0];
    let independent = &result.basis_families[1];
    assert!(
        direct.adjacent_matrix_refinements[..2]
            .iter()
            .all(|v| v.numerical_refinement_accepted)
    );
    assert!(!direct.adjacent_matrix_refinements[2].numerical_refinement_accepted);
    assert!(independent.final_two_matrix_refinements_accepted);
    assert!(!result.numerical_reference_accepted && !result.selected_passing_basis);
}

#[test]
fn changed_phase_peak_rms_port_sign_roster_and_underflow_source_are_rejected() {
    let (g, f) = fixture();
    let counts = [64, 128, 256, 512];
    let s = matrix(&f["S_at_real_50ohm_references"])
        .into_iter()
        .map(Fourier::from)
        .collect::<Vec<_>>();
    let original = fields(&g, &f, source("common"), &counts);
    let mut wrong = original.clone();
    wrong.source.port_phases_deg[0] = 1.;
    assert!(integrate_coherent_port_planes_with_counts(&g, &s, &wrong, &counts).is_err());
    let mut wrong = original.clone();
    wrong.field_convention = "RMS".into();
    assert!(integrate_coherent_port_planes_with_counts(&g, &s, &wrong, &counts).is_err());
    let mut wrong = original.clone();
    wrong.points_m[0][2] = g.length_m / 2.;
    assert!(integrate_coherent_port_planes_with_counts(&g, &s, &wrong, &counts).is_err());
    let mut wrong = original.clone();
    for (p, h) in wrong.points_m.iter().zip(&mut wrong.magnetic_peak) {
        if p[2] == g.length_m {
            for z in h {
                z.re = -z.re;
                z.im = -z.im;
            }
        }
    }
    assert!(
        !integrate_coherent_port_planes_with_counts(&g, &s, &wrong, &counts)
            .unwrap()
            .all_level_calibrations_accepted
    );
    let mut data = input();
    data.patterns[0].source.port_powers_w[1] = f64::from_bits(1);
    assert!(compare_terminal_integral_refinements(&data).is_err());
    let mut data = input();
    data.patterns[0].levels.pop();
    assert!(compare_terminal_integral_refinements(&data).is_err());
    let mut data = input();
    data.patterns[1].source.role = "P1_only".into();
    assert!(compare_terminal_integral_refinements(&data).is_err());
}

#[test]
fn matrix_refinement_cannot_override_the_underlying_reference_acceptance() {
    let mut data = input();
    data.controls.maximum_relative_solve_residual = 1e-30;
    let result = compare_terminal_integral_refinements(&data).unwrap();
    // The analytic fixture still has small interlevel changes, but the caller's
    // stricter declared reference residual is not satisfied. No earlier pair
    // or good metric vector may turn that failed reference into convergence.
    assert!(
        result
            .basis_families
            .iter()
            .flat_map(|f| &f.adjacent_matrix_refinements)
            .all(|p| p.weak_eigenvalue_relative.is_some_and(|v| v < 0.01))
    );
    assert!(!result.both_families_final_two_matrix_refinements_accepted);
    assert!(!result.numerical_reference_accepted);
}
