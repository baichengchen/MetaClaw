use metaclaw_circuit::{
    DaeModel,
    devices::vbic::standard::*,
    network::{Element, Network},
};
use serde::Deserialize;
use std::collections::BTreeMap;

fn model(profile: ThermalProfile) -> StandardVbicParameters {
    StandardVbicParameters::bfq790_2015(profile)
}
fn state() -> [f64; 14] {
    [
        0.2, 0.75, 0., 0., 0.2, 0.2, 0.75, 0.75, 0., 0.2, 0., 0.001, 0.001, 0.,
    ]
}
#[test]
fn complete_defaults_are_standard_and_no_ihp_wrapper_is_present() {
    let p = model(ThermalProfile::Isothermal);
    let audit = p.parameter_audit().unwrap();
    assert_eq!(audit.len(), 108);
    let v = |name: &str| audit.iter().find(|v| v.name == name).unwrap();
    assert_eq!(v("RCX").resolved, 0.02559);
    assert_eq!(v("RBP").resolved, 0.001);
    assert_eq!(v("ISRR").resolved, 1.);
    assert!(!v("ISRR").explicitly_provided);
    assert_eq!(v("EAP").resolved, 1.12);
    assert_eq!(v("NKF").resolved, 0.5);
    assert_eq!(v("XRCI").resolved, 0.);
    assert_eq!(v("XRBI").resolved, 0.);
    assert_eq!(v("IBBE").resolved, 1e-6);
    assert!(v("IBBE").disposition.contains("dormant"));
    let e = p.evaluate(&state(), 298.15).unwrap();
    assert_eq!(e.current.len(), 14);
    assert_eq!(e.charge.len(), 14);
    assert_eq!(e.noise.len(), 12);
    assert!(e.noise.iter().all(|n| !n.name.contains("wrapper")));
    assert_eq!(e.current[13], 0.);
    assert_eq!(e.current_jacobian[13][13], 1.);
    assert!(e.charge_jacobian[13].iter().all(|v| *v == 0.));
}
#[test]
fn exact_package_graph_and_public_network_json_are_bound() {
    let package = Bfq790Package::historical_2015();
    assert_eq!(package.parts.len(), 13);
    assert_eq!(
        package
            .parts
            .iter()
            .filter(|p| matches!(p, PackagePart::Inductor { .. }))
            .count(),
        5
    );
    assert_eq!(
        package
            .parts
            .iter()
            .filter(|p| matches!(p, PackagePart::Capacitor { .. }))
            .count(),
        5
    );
    assert_eq!(
        package
            .parts
            .iter()
            .filter(|p| matches!(p, PackagePart::Resistor { .. }))
            .count(),
        3
    );
    for grounded in [false, true] {
        let network = package
            .network(model(ThermalProfile::Isothermal), 298.15, grounded)
            .unwrap();
        assert_eq!(network.dimension(), if grounded { 25 } else { 26 });
        let json = serde_json::to_value(&network).unwrap();
        assert_eq!(json["elements"][13]["kind"], "standard_vbic");
        assert!(json.to_string().find("substrate_wrapper").is_none());
        let restored: Network = serde_json::from_value(json.clone()).unwrap();
        restored.validate().unwrap();
        assert_eq!(serde_json::to_value(&restored).unwrap(), json);
        let seed = restored
            .initial_state(&vec![0.; network.node_count])
            .unwrap();
        let j = restored.analytic_jacobian(&seed).unwrap().unwrap();
        assert_eq!(j.dimension, network.dimension());
        let mut q = vec![0.; seed.len()];
        let mut f = q.clone();
        restored.charge(&seed, &mut q).unwrap();
        restored.current(&seed, &mut f).unwrap();
        assert!(f.iter().all(|x| x.abs() < 1e-16));
        let request = metaclaw_circuit::job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network: restored,
            state_scales: vec![1.; seed.len()],
            equation_scales: vec![1.; seed.len()],
            em: None,
            analysis: metaclaw_circuit::job::Analysis::Dc {
                maximum_states: 128,
                source: vec![0.; seed.len()],
                initial: seed,
                backend: Default::default(),
                options: Default::default(),
            },
        };
        let serialized = serde_json::to_value(&request).unwrap();
        let restored: metaclaw_circuit::job::Request =
            serde_json::from_value(serialized.clone()).unwrap();
        assert_eq!(serde_json::to_value(restored).unwrap(), serialized);
        // Serialization is a source-interface test; no physical DC job runs.
    }
}

#[test]
fn standard_network_scatter_and_common_shift_conserve_actual_full_operators() {
    let p = model(ThermalProfile::Isothermal);
    let x = state();
    let direct = p.evaluate(&x, 298.15).unwrap();
    let n = Network {
        node_count: 4,
        elements: vec![Element::StandardVbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(p.clone()),
            ambient_temperature_k: 298.15,
        }],
    };
    let mut current = vec![0.; 14];
    let mut charge = current.clone();
    n.current(&x, &mut current).unwrap();
    n.charge(&x, &mut charge).unwrap();
    assert_eq!(current, direct.current);
    assert_eq!(charge, direct.charge);
    let jac = n.analytic_jacobian(&x).unwrap().unwrap();
    let mut g = vec![vec![0.; 14]; 14];
    let mut c = g.clone();
    for (r, j, v) in jac.current {
        g[r][j] += v;
    }
    for (r, j, v) in jac.charge {
        c[r][j] += v;
    }
    assert_eq!(g, direct.current_jacobian);
    assert_eq!(c, direct.charge_jacobian);
    let mut shifted = x;
    for v in &mut shifted[..11] {
        *v += 0.25;
    }
    let moved = p.evaluate(&shifted, 298.15).unwrap();
    for (a, b) in direct
        .current
        .iter()
        .chain(&direct.charge)
        .zip(moved.current.iter().chain(&moved.charge))
    {
        assert!((a - b).abs() < 1e-13 + 1e-11 * a.abs().max(b.abs()));
    }
    for matrix in [&direct.current_jacobian, &direct.charge_jacobian] {
        for (j, _) in matrix[0].iter().enumerate() {
            let sum = (0..11).map(|r| matrix[r][j]).sum::<f64>();
            let scale = (0..11).map(|r| matrix[r][j].abs()).sum::<f64>();
            assert!(sum.abs() < 1e-13 * scale + 1e-27);
        }
    }
    let mut increment = vec![0.; 14];
    n.charge_increment(&x, &shifted, &mut increment).unwrap();
    let direct_increment = p.charge_increment(&x, &shifted, 298.15).unwrap();
    assert_eq!(increment, direct_increment);
}
#[test]
fn unsupported_active_extensions_unknowns_alias_conflicts_and_zero_topologies_refuse() {
    let base = parse_model_parameters(BFQ790_CARD).unwrap();
    for (field, value) in [
        ("VBBE", 1.),
        ("VERS", 1.3),
        ("VREV", 1.),
        ("RCX", 0.),
        ("RBP", 0.),
        ("TD", 0.),
        ("UNIMPLEMENTED", 1.),
    ] {
        let mut parameters = base.clone();
        parameters.insert(field.into(), value);
        let p = StandardVbicParameters {
            card: StandardCard::Literal {
                identity: "explicit unqualified test".into(),
                parameters,
            },
            thermal_profile: ThermalProfile::Isothermal,
            numerical_region: None,
        };
        assert!(p.validate().is_err(), "{field}");
    }
    let mut parameters = base;
    parameters.insert("XRBX".into(), 0.);
    let p = StandardVbicParameters {
        card: StandardCard::Literal {
            identity: "alias conflict".into(),
            parameters,
        },
        thermal_profile: ThermalProfile::Isothermal,
        numerical_region: None,
    };
    assert!(p.validate().is_err());
    assert!(parse_model_parameters("+ IS=1e-15 IS=2e-15").is_err());
    assert!(parse_model_parameters("+ IS=NaN").is_err());
    assert!(parse_model_parameters("+ IS=1e-999").is_err());
    assert!(parse_model_parameters(".MODEL p PNP Level=4(\n+ IS=1e-15").is_err());
    let mut value = serde_json::to_value(model(ThermalProfile::Isothermal)).unwrap();
    value["qualified"] = true.into();
    assert!(serde_json::from_value::<StandardVbicParameters>(value).is_err());
}
#[test]
fn explicit_region_signed_current_and_every_spectral_frequency_are_checked() {
    let mut p = model(ThermalProfile::Isothermal);
    assert!(
        !p.stress(&state(), 298.15, None)
            .unwrap()
            .within_numerical_region
    );
    p.numerical_region = Some(ProspectiveNumericalRegion {
        name: "manufactured finite source-unit region".into(),
        provenance: "source-unit contract test only; no circuit or silicon qualification".into(),
        external_vbe_v: [-1., 1.],
        external_vce_v: [-1., 2.],
        junction_temperature_k: [290., 310.],
        signed_total_collector_current_a: [-0.5, 0.5],
        maximum_frequency_hz: 6e9,
    });
    let report = p.stress(&state(), 298.15, Some(-0.01)).unwrap();
    assert!(report.within_numerical_region);
    assert!(report.manufacturer_fit_box.is_none());
    assert!(!report.native_qualified && !report.silicon_qualified);
    assert!(
        !p.stress(&state(), 298.15, Some(0.51))
            .unwrap()
            .within_numerical_region
    );
    let n = Network {
        node_count: 4,
        elements: vec![Element::StandardVbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(p),
            ambient_temperature_k: 298.15,
        }],
    };
    n.admit_frequencies(&[-6e9, 0., 5.1e9]).unwrap();
    assert!(n.admit_frequencies(&[6e9 + 1.]).is_err());
    n.admit_envelope_band(&[5.9e9], &[1e8]).unwrap();
    assert!(n.admit_envelope_band(&[5.9e9], &[1e8 + 1.]).is_err());
    assert!(n.admit_time_domain().is_err());
    assert!(n.admit_envelope().is_err());
}
#[test]
fn cth_zero_rank_and_noise_channels_keep_actual_algebraic_constraints() {
    for profile in [
        ThermalProfile::Isothermal,
        ThermalProfile::SelfHeatingCard2015,
    ] {
        let p = model(profile);
        let x = state();
        let e = p.evaluate(&x, 298.15).unwrap();
        assert!(e.charge_jacobian[13].iter().all(|v| *v == 0.));
        assert_eq!(e.charge_jacobian[11][11], 1e-15);
        assert_eq!(e.charge_jacobian[12][12], 1e-15 / 3.);
        let mut c = nalgebra::DMatrix::from_fn(14, 14, |r, c| e.charge_jacobian[r][c]);
        for r in 0..14 {
            let scale = (0..14).map(|j| c[(r, j)].abs()).fold(0., f64::max);
            if scale > 0. {
                for j in 0..14 {
                    c[(r, j)] /= scale;
                }
            }
        }
        let singular = c.svd(false, false).singular_values;
        assert_eq!(
            singular.iter().filter(|v| **v > 1e-9).count(),
            9,
            "{singular:?}"
        );
        let noise = p.noise_injection(&x, 298.15, 1e6).unwrap();
        assert_eq!(noise.len(), 14);
        assert_eq!(noise[0].len(), 15);
        assert!(noise[13].iter().all(|z| z.norm() == 0.));
        for (j, _) in noise[0].iter().enumerate() {
            assert!(
                (0..11)
                    .map(|r| noise[r][j])
                    .sum::<num_complex::Complex64>()
                    .norm()
                    < 1e-20
            );
        }
    }
}

#[derive(Deserialize)]
struct Vector {
    id: String,
    profile: String,
    ambient_k: f64,
    state: Vec<f64>,
    parameters_array: Vec<f64>,
    q: Vec<f64>,
    f: Vec<f64>,
    charge_jacobian: Vec<Vec<f64>>,
    current_jacobian: Vec<Vec<f64>>,
}
#[derive(Deserialize)]
struct Name {
    name: String,
}
/// The private original committee-C fixture must be supplied explicitly; this
/// test never generates expected values using the implementation under test.
#[test]
#[ignore = "requires separately frozen independent committee-C fixture directory"]
fn independent_committee_c_full_current_charge_and_derivatives() {
    let root = std::path::PathBuf::from(
        std::env::var("BFQ_REFERENCE_ROOT").expect("explicit original reference root"),
    );
    compare_reference_files(
        &root,
        &[
            root.join("vectors/REFERENCE_VECTORS.json"),
            root.join("vectors/mechanisms/REFERENCE_VECTORS.json"),
        ],
        Bfq790CompatibilityProfile::LiteralCommittee12,
        62,
    );
}
#[test]
#[ignore = "requires separately frozen independent directed-interval exact-math reference"]
fn independent_exact_interval_reference_uses_unchanged_strict_gates() {
    let root = std::path::PathBuf::from(
        std::env::var("BFQ_REFERENCE_ROOT").expect("explicit original default table root"),
    );
    let file = std::path::PathBuf::from(
        std::env::var("BFQ_EXACT_REFERENCE_FILE").expect("explicit frozen exact reference file"),
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for row in metadata.as_array().unwrap() {
        assert_eq!(row["schema"], "metaclaw.vbic12-exact-derivative-vector/3");
        assert_eq!(
            row["coordinate_order"],
            serde_json::to_value(CORE_STATE_NAMES).unwrap()
        );
        assert_eq!(row["enclosures"]["bits"], 256);
        assert_eq!(row["physical_qualified"], false);
        assert_eq!(row["circuit_solved"], false);
    }
    compare_reference_files(
        &root,
        &[file],
        Bfq790CompatibilityProfile::LiteralCommittee12,
        62,
    );
}
fn compare_reference_files(
    root: &std::path::Path,
    files: &[std::path::PathBuf],
    compatibility: Bfq790CompatibilityProfile,
    expected_cases: usize,
) {
    let names: Vec<Name> =
        serde_json::from_slice(&std::fs::read(root.join("DEFAULTS108.json")).unwrap()).unwrap();
    let mut failures = Vec::new();
    let mut count = 0usize;
    let mut checked_entries = 0usize;
    let mut maximum_normalized_error = 0f64;
    for file in files {
        let rows: Vec<Vector> = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        for row in rows {
            let parameters: BTreeMap<_, _> = names
                .iter()
                .zip(&row.parameters_array)
                .map(|(n, v)| (n.name.clone(), *v))
                .collect();
            let p = StandardVbicParameters {
                card: StandardCard::Literal {
                    identity: format!("independent reference/{}", row.id),
                    parameters,
                },
                thermal_profile: if row.profile == "isothermal" {
                    ThermalProfile::Isothermal
                } else {
                    ThermalProfile::SelfHeatingCard2015
                },
                numerical_region: None,
            };
            let e = p.evaluate(&row.state, row.ambient_k).unwrap();
            if compatibility == Bfq790CompatibilityProfile::Ngspice44EffectiveV1
                || row.id.starts_with("iso-")
                || row.id.starts_with("sh-")
            {
                let card = compatibility.parameters(p.thermal_profile);
                let literal = card.parameter_audit().unwrap();
                for (name, expected) in names.iter().zip(&row.parameters_array) {
                    assert_eq!(
                        literal
                            .iter()
                            .find(|r| r.name == name.name)
                            .unwrap()
                            .resolved,
                        *expected,
                        "{} {}",
                        row.id,
                        name.name
                    );
                }
                assert_eq!(
                    serde_json::to_value(card.evaluate(&row.state, row.ambient_k).unwrap())
                        .unwrap(),
                    serde_json::to_value(&e).unwrap(),
                    "registered card vs independent literal{}",
                    row.id
                );
            }
            let mut check = |label: &str, a: f64, b: f64, relative: f64, absolute: f64| {
                checked_entries += 1;
                let tolerance = absolute + relative * a.abs().max(b.abs());
                maximum_normalized_error = maximum_normalized_error.max((a - b).abs() / tolerance);
                if (a - b).abs() > tolerance {
                    failures.push(format!(
                        "{} {label}: Rust={a:e} C={b:e} delta={:e}",
                        row.id,
                        (a - b).abs()
                    ));
                }
            };
            for r in 0..14 {
                check(&format!("q[{r}]"), e.charge[r], row.q[r], 2e-11, 1e-27);
                check(
                    &format!("f[{r}]"),
                    e.current[r],
                    row.f[r],
                    2e-11,
                    if r == 13 { 1e-14 } else { 1e-16 },
                );
                for c in 0..14 {
                    check(
                        &format!("C[{r},{c}]"),
                        e.charge_jacobian[r][c],
                        row.charge_jacobian[r][c],
                        if c == 13 { 2e-7 } else { 1e-9 },
                        if c == 13 { 1e-25 } else { 1e-24 },
                    );
                    check(
                        &format!("G[{r},{c}]"),
                        e.current_jacobian[r][c],
                        row.current_jacobian[r][c],
                        if c == 13 { 2e-7 } else { 1e-9 },
                        if c == 13 { 1e-15 } else { 1e-13 },
                    );
                }
            }
            count += 1;
        }
    }
    assert_eq!(count, expected_cases);
    if let Ok(path) = std::env::var("BFQ_COMPARISON_REPORT") {
        std::fs::write(path,serde_json::to_vec_pretty(&serde_json::json!({"vectors":count,"checked_entries":checked_entries,"maximum_normalized_error":maximum_normalized_error,"failed_entries":failures.len(),"failures":failures})).unwrap()).unwrap();
    }
    assert!(
        failures.is_empty(),
        "{} failed entries: {}",
        failures.len(),
        failures
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
#[ignore = "requires independent historical package13 fixture"]
fn independent_original_package_all_names_nodes_and_values_match() {
    let root = std::path::PathBuf::from(std::env::var("BFQ_REFERENCE_ROOT").unwrap());
    let expected: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(root.join("PACKAGE13.json")).unwrap()).unwrap();
    let actual = Bfq790Package::historical_2015();
    assert_eq!(expected.len(), actual.parts.len());
    for (part, expected) in actual.parts.iter().zip(expected) {
        let (kind, name, nodes, value) = match part {
            PackagePart::Resistor { name, nodes, ohms } => ("R", name, nodes, *ohms),
            PackagePart::Capacitor {
                name,
                nodes,
                farads,
            } => ("C", name, nodes, *farads),
            PackagePart::Inductor {
                name,
                nodes,
                henries,
            } => ("L", name, nodes, *henries),
        };
        assert_eq!(kind, expected["kind"].as_str().unwrap());
        assert_eq!(name, expected["name"].as_str().unwrap());
        assert_eq!(nodes[0].to_string(), expected["positive"].as_str().unwrap());
        assert_eq!(nodes[1].to_string(), expected["negative"].as_str().unwrap());
        assert_eq!(value, expected["value"].as_f64().unwrap());
    }
}

#[test]
fn named_effective_profile_changes_exactly_two_values_and_refuses_noise() {
    for thermal in [
        ThermalProfile::Isothermal,
        ThermalProfile::SelfHeatingCard2015,
    ] {
        let literal = StandardVbicParameters::bfq790_2015(thermal);
        let effective = StandardVbicParameters::bfq790_ngspice44_effective(thermal);
        let a = literal.parameter_audit().unwrap();
        let audit = effective.compatibility_audit().unwrap();
        assert_eq!(audit.parameters.len(), 108);
        assert_eq!(audit.overrides.len(), 2);
        assert!(!audit.native_executed && !audit.native_noise_supported);
        let differences = a
            .iter()
            .zip(&audit.parameters)
            .filter(|(a, b)| a.resolved != b.resolved)
            .map(|(_, b)| b.name.as_str())
            .collect::<Vec<_>>();
        assert_eq!(differences, ["CTH", "RBP"]);
        assert_eq!(
            audit
                .parameters
                .iter()
                .find(|p| p.name == "RBP")
                .unwrap()
                .resolved,
            0.01
        );
        assert_eq!(
            audit
                .parameters
                .iter()
                .find(|p| p.name == "CTH")
                .unwrap()
                .resolved,
            1e-12
        );
        assert!(effective.noise_injection(&state(), 298.15, 1e6).is_err());
    }
    assert_eq!(
        serde_json::to_value(StandardVbicParameters::bfq790_2015(
            ThermalProfile::Isothermal
        ))
        .unwrap(),
        serde_json::json!({"card":{"kind":"bfq790_june2015"},"thermal_profile":"isothermal"})
    );
}
#[test]
#[ignore = "requires separately frozen independent ngspice44-effective two-parameter reference"]
fn independent_effective_profile_reference_uses_unchanged_strict_gates() {
    let root = std::path::PathBuf::from(std::env::var("BFQ_REFERENCE_ROOT").unwrap());
    let file = std::path::PathBuf::from(std::env::var("BFQ_EFFECTIVE_REFERENCE_FILE").unwrap());
    let values: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    for row in values.as_array().unwrap() {
        assert_eq!(row["schema"], "metaclaw.vbic12-exact-derivative-vector/4");
    }
    compare_reference_files(
        &root,
        &[file],
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        48,
    );
}
