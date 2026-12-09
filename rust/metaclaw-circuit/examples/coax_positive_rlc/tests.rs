use super::*;
use metaclaw_circuit::coupling::coax::{
    PlanarCoaxControls, UniformCoax, reduce_planar_coax_with_limits,
};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use std::{collections::BTreeMap, sync::OnceLock};

pub(super) fn fixture() -> &'static PlanarCoaxReduction {
    static SOURCE: OnceLock<PlanarCoaxReduction> = OnceLock::new();
    SOURCE.get_or_init(|| {
        reduce_planar_coax_with_limits(
            &UniformCoax {
                inner_radius_m: 0.0002,
                outer_bore_radius_m: 0.0006980685914923684,
                outer_radius_m: 0.0008980685914923685,
                length_m: 0.001,
                conductivity_s_m: 58e6,
                dielectric_relative_permittivity: 2.25,
                reference_ohms: 50.,
            },
            &PlanarCoaxControls {
                spectral_terms: 64,
                projection_shifts_hz: vec![1e8, 2.7e8, 7.3e8, 1.98e9, 5.27e9, 14.01e9],
                sections: 8,
                minimum_hz: 1e8,
                maximum_hz: 14.01e9,
                plan_identity: "coax-planar-eight-sections-01".into(),
            },
            &LIMITS,
        )
        .unwrap()
    })
}

#[test]
fn intrinsic_targets_bind_actual_coupled_original_provider_names() {
    use metaclaw_circuit::{
        coupling::{Binding, CoupledModel, TerminalPair},
        devices::vbic::{AmplifierCircuit, IhpRecipe},
        network::Element,
        periodic::{NetworkNoise, NoiseModel},
    };
    let amp =
        AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.).unwrap();
    let (mut network, _) = amp.network.with_added_nodes(1).unwrap();
    for port in [2, 7] {
        network.elements.push(Element::Resistor {
            positive: Some(port),
            negative: None,
            ohms: 50.,
        });
    }
    let binding = Binding {
        geometry_id: "test".into(),
        extraction_id: "test".into(),
        circuit_id: "test".into(),
        port_names: vec!["P1".into(), "P2".into()],
        reference_planes: vec!["z0".into(), "z1".into()],
        reference_ohms: vec![50., 50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let coupled = CoupledModel::new_with_limits(
        network.clone(),
        fixture().model.clone(),
        vec![
            TerminalPair {
                positive: 5,
                negative: None,
            },
            TerminalPair {
                positive: 7,
                negative: None,
            },
        ],
        binding,
        &[0., 1e8],
        LIMITS,
    )
    .unwrap();
    let inner = NetworkNoise::new(&network, 300.).unwrap();
    let noise = coupled.noise_with_channel_limit(&inner, 300., 256).unwrap();
    let names = noise.channel_names();
    let inner_count = inner.channel_names().len();
    let mapping = reference::intrinsic_indices(&names, inner_count).unwrap();
    assert_eq!(mapping.len(), 15);
    assert_eq!(
        names[mapping[13].1],
        "inner/element0/vbic/parasitic-transport-shot"
    );
    assert_eq!(names[mapping[14].1], "inner/element0/vbic/rs-thermal");
    assert!(
        !mapping
            .iter()
            .any(|(_, j)| names[*j].ends_with("wrapper-substrate-thermal"))
    );
    let mut bad = names;
    bad[mapping[13].1] = "omitted-parasitic-source".into();
    assert!(reference::intrinsic_indices(&bad, inner_count).is_err());
}

#[test]
fn positive_topology_state_and_roundtrip_literal_rosters() {
    let r = Rlc::from_reduction(fixture()).unwrap();
    assert_eq!(r.em_resistors().len(), 208);
    assert_eq!(r.noise_roster().len(), 216);
    let text = r.subcircuit();
    let rows = text
        .lines()
        .filter(|s| !s.starts_with('*') && !s.starts_with('.'))
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 417);
    for (row, part) in rows.iter().zip(&r.parts) {
        let w = row.split_whitespace().collect::<Vec<_>>();
        assert_eq!(w[0], part.name);
        assert_eq!(w[1], part.positive);
        assert_eq!(w[2], part.negative);
        assert_eq!(
            w[3].parse::<f64>().unwrap().to_bits(),
            part.value_si.to_bits()
        );
        assert_eq!(
            w.get(4).copied(),
            (part.kind == Kind::R).then_some("TEMP=26.85")
        );
    }
    let noise = r.noise_deck();
    assert_eq!(
        noise.lines().filter(|s| s.starts_with("+ DNO(")).count(),
        231
    );
    assert!(noise.contains("+ DNO(XQ:Rt)"));
    assert!(noise.contains("RCC vcc cc 0.001 TEMP=26.85"));
    assert!(noise.contains("RBB vbb bb 0.001 TEMP=26.85"));
    assert!(!noise.contains("BRCC"));
    assert!(noise.contains(".NOISE V(load) VSIG DATA=FROZEN_RF"));
    for port in 0..2 {
        let deck = r.ac_deck(port);
        assert_eq!(deck.matches("+ IR(").count(), 200);
        assert_eq!(deck.matches("+ VR(XEM:").count(), 7);
        assert!(deck.contains(".OP\n"));
        assert!(deck.contains(".AC DATA=FROZEN_RF"));
    }
}

/// Independent nine-node circuit solve, without the normalized state matrix.
/// Then recover every physical inductor current and node voltage from KVL.
#[test]
fn all_states_and_terminal_operators_match_independent_rlc_network() {
    let r = Rlc::from_reduction(fixture()).unwrap();
    let refs = reference::passive(&fixture().model).unwrap();
    for row in refs {
        let s = C::new(0., std::f64::consts::TAU * row.frequency_hz);
        let impedance = C::new(r.bulk_ohms.iter().sum(), 0.)
            + s * r.main_h
            + (0..TERMS)
                .map(|j| r.skin_ohms[j] * s * r.skin_h[j] / (r.skin_ohms[j] + s * r.skin_h[j]))
                .sum::<C>();
        let g = 1. / impedance;
        for port in 0..2 {
            let mut matrix = DMatrix::<C>::zeros(7, 7);
            let mut rhs = DVector::<C>::zeros(7);
            for i in 0..7 {
                matrix[(i, i)] = 2. * g + s * r.cell_f;
                if i > 0 {
                    matrix[(i, i - 1)] = -g;
                } else if port == 0 {
                    rhs[i] = g;
                }
                if i < 6 {
                    matrix[(i, i + 1)] = -g;
                } else if port == 1 {
                    rhs[i] = g;
                }
            }
            let internal = matrix.lu().solve(&rhs).unwrap();
            let mut voltage = vec![C::new(f64::from(port == 0), 0.)];
            voltage.extend(internal.iter());
            voltage.push(C::new(f64::from(port == 1), 0.));
            let currents = (0..8)
                .map(|k| (voltage[k] - voltage[k + 1]) / impedance)
                .collect::<Vec<_>>();
            let mut z = vec![C::default(); STATES];
            for k in 0..8 {
                z[25 * k] = r.main_h.sqrt() * currents[k];
                for j in 0..TERMS {
                    z[25 * k + 1 + j] = r.skin_h[j].sqrt() * currents[k] * r.skin_ohms[j]
                        / (r.skin_ohms[j] + s * r.skin_h[j]);
                }
            }
            for i in 0..7 {
                z[200 + i] = r.cell_f.sqrt() * internal[i];
            }
            for (a, b) in z.iter().zip(&row.columns[port].state) {
                assert!((*a - C::from(*b)).norm() <= 1e-9 * C::from(*b).norm().max(1e-16));
            }
            let y = [
                currents[0] + s * r.cell_f / 2. * voltage[0],
                -currents[7] + s * r.cell_f / 2. * voltage[8],
            ];
            for (a, b) in y.iter().zip(&row.columns[port].entering_current_a) {
                assert!((*a - C::from(*b)).norm() / C::from(*b).norm() < 1e-10);
            }
            assert!(
                reference::residual(&fixture().model, &z, port, row.frequency_hz).unwrap() < 1e-10
            );
        }
    }
}

#[test]
fn all208_physical_resistors_give200_rank_kyp_noise_without_omission() {
    let r = Rlc::from_reduction(fixture()).unwrap();
    let mut dissipation = DMatrix::<f64>::zeros(STATES, STATES);
    let mut resistor_count = 0;
    for k in 0..8 {
        let main = 25 * k;
        for bulk in r.bulk_ohms {
            dissipation[(main, main)] += 2. * bulk / r.main_h;
            resistor_count += 1;
        }
        for j in 0..TERMS {
            let u = [
                (main, 1. / r.main_h.sqrt()),
                (main + 1 + j, -1. / r.skin_h[j].sqrt()),
            ];
            for (i, a) in u {
                for (l, b) in u {
                    dissipation[(i, l)] += 2. * r.skin_ohms[j] * a * b;
                }
            }
            resistor_count += 1;
        }
    }
    assert_eq!(resistor_count, 208);
    let a = &fixture().model.a;
    for i in 0..STATES {
        for j in 0..STATES {
            let expected = -a[i * STATES + j] - a[j * STATES + i];
            assert!((dissipation[(i, j)] - expected).abs() <= 2e-15 * expected.abs().max(1.));
        }
    }
    let scale = dissipation.iter().copied().fold(0_f64, f64::max);
    let eigen = SymmetricEigen::new(dissipation / scale).eigenvalues;
    assert_eq!(eigen.iter().filter(|v| **v > 1e-12).count(), 200);
    assert!(eigen.iter().all(|v| *v >= -1e-12));
    // Multiplying this identity by k*T gives the full two-sided FDT matrix.
    assert_eq!(
        (4. * 1.3806226e-23 * 300.) / (2. * 1.380649e-23 * 300.),
        2. * K_RATIO
    );
}

#[test]
fn changed_source_active_storage_domain_nonfinite_and_bad_parts_refused() {
    let r = Rlc::from_reduction(fixture()).unwrap();
    for field in ["a", "b", "storage", "domain", "coefficient", "nonfinite"] {
        let mut source = fixture().clone();
        match field {
            "a" => source.model.a[0] = 1.,
            "b" => source.model.b[0] *= -1.,
            "storage" => source.model.storage[0] = 2.,
            "domain" => source.model.minimum_hz = 0.,
            "coefficient" => source.inner.terms[0].resistance_ohm_m *= 1.01,
            _ => source.inner.terms[0].pole_rad_s = f64::INFINITY,
        }
        assert!(Rlc::from_reduction(&source).is_err(), "{field}");
    }
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        let mut x = r.clone();
        x.parts[0].value_si = bad;
        assert!(x.validate_roster().is_err());
    }
    let mut x = r.clone();
    x.parts[0].temperature_c = None;
    assert!(x.validate_roster().is_err());
    let mut x = r.clone();
    x.parts[1].name = x.parts[0].name.clone();
    assert!(x.validate_roster().is_err());
    let mut x = r;
    x.states[1].index = 0;
    assert!(x.validate_roster().is_err());
}

pub(super) fn noise_fixture() -> (References, Vec<BTreeMap<String, f64>>) {
    let r = Rlc::from_reduction(fixture()).unwrap();
    let noise = FREQUENCIES
        .map(|frequency_hz| NoiseRow {
            frequency_hz,
            total_two_sided_v2_hz: 1e-18,
            em_two_sided_v2_hz: 2e-19,
            gain: Fourier { re: 2., im: 1. },
            intrinsic_two_sided_v2_hz: check::INTRINSIC_TYPES
                .iter()
                .map(|s| (s.to_string(), 1e-20))
                .collect(),
        })
        .to_vec();
    let refs = References {
        passive: vec![],
        noise,
        dc_state: vec![],
        state_scales: vec![],
        dc_residual: 0.,
        source_model: fixture().model.clone(),
        rlc: r.clone(),
    };
    let mut rows = Vec::new();
    for f in FREQUENCIES {
        let mut row = BTreeMap::new();
        row.insert("FREQ".into(), f);
        row.insert("ONOISE".into(), 2e-18);
        row.insert("INOISE".into(), 4e-19);
        row.insert("VR(LOAD)".into(), 2.);
        row.insert("VI(LOAD)".into(), 1.);
        for name in r.noise_roster() {
            row.insert(format!("DNO({name})").to_ascii_uppercase(), 0.);
        }
        for name in r.em_resistors() {
            row.insert(
                format!("DNO({name})").to_ascii_uppercase(),
                4e-19 * K_RATIO / 208.,
            );
        }
        row.insert("DNO(XQ:RT)".into(), 2e-26);
        row.insert("DNO(XQ:QNPN13G2)".into(), 3e-19);
        for primitive in check::INTRINSIC_TYPES {
            row.insert(
                format!("DNO(XQ:Qnpn13G2,{primitive})").to_ascii_uppercase(),
                2e-20,
            );
        }
        row.insert(
            "DNO(RSOURCE)".into(),
            2e-18 - 4e-19 * K_RATIO - 2e-26 - 3e-19,
        );
        rows.push(row);
    }
    (refs, rows)
}
#[test]
fn raw_total_rt_and_noise_gates_are_independent_and_fail_closed() {
    let (refs, rows) = noise_fixture();
    assert_eq!(check::noise_check(&rows, &refs).unwrap()["passed"], true);
    let mut x = rows.clone();
    x[0].insert("DNO(XQ:RT)".into(), 2e-22);
    *x[0].get_mut("DNO(RSOURCE)").unwrap() -= 2e-22 - 2e-26;
    let report = check::noise_check(&x, &refs).unwrap();
    assert_eq!(report["passed"], false);
    assert!(
        report["rows"][0]["DNO_sum_relative_error"]
            .as_f64()
            .unwrap()
            < 1e-10
    );
    assert!(report["rows"][0]["total_relative_error"].as_f64().unwrap() < 1e-10);
    let mut x = rows.clone();
    let key = |i| format!("DNO(XQ:Qnpn13G2,{})", check::INTRINSIC_TYPES[i]).to_ascii_uppercase();
    *x[0].get_mut(&key(0)).unwrap() += 1e-21;
    *x[0].get_mut(&key(1)).unwrap() -= 1e-21;
    let report = check::noise_check(&x, &refs).unwrap();
    assert_eq!(report["passed"], false);
    assert!(
        report["rows"][0]["intrinsic_primitive_sum_relative_error"]
            .as_f64()
            .unwrap()
            < 1e-10
    );
    let mut x = rows.clone();
    x[0].remove(&key(0));
    assert!(check::noise_check(&x, &refs).is_err());
    for key in ["ONOISE", "INOISE", "VR(LOAD)", "DNO(XEM:RDI00)"] {
        let mut x = rows.clone();
        *x[0].get_mut(key).unwrap() *= 1.1;
        assert_eq!(
            check::noise_check(&x, &refs).unwrap()["passed"],
            false,
            "{key}"
        );
    }
    let mut x = rows;
    x[0].insert("DNO(XQ:RT)".into(), -1e-30);
    assert!(check::noise_check(&x, &refs).is_err());
}

#[test]
fn fixed_table_frequency_roster_and_original_noise_inventory_refusals() {
    let r = Rlc::from_reduction(fixture()).unwrap();
    let required = ["ONOISE".to_string()].into_iter().collect();
    let text = format!(
        "FREQ ONOISE\n{}",
        FREQUENCIES
            .iter()
            .map(|f| format!("{f} 1e-18\n"))
            .collect::<String>()
    );
    assert_eq!(check::table(&text, &required).unwrap().len(), 8);
    for bad in [
        text.replacen("100000000 ", "200000000 ", 1),
        text.replacen("1e-18", "NaN", 1),
        text.replace("FREQ ONOISE", "FREQ ONOISE ONOISE"),
        text.lines().take(8).collect::<Vec<_>>().join("\n"),
    ] {
        assert!(check::table(&bad, &required).is_err());
    }
    let mut names =
        String::from("Valid DNO() and DNI() operators for this netlist.\ndeviceName noiseType\n");
    for name in r.noise_roster() {
        names += &format!("{name}\n");
    }
    for source in check::INTRINSIC_TYPES {
        names += &format!("Q:XQ:Qnpn13G2 {source}\n");
    }
    assert!(check::inventory(&names, &r).is_ok());
    assert!(
        check::inventory(
            &names.replace(check::INTRINSIC_TYPES[0], "invented_source"),
            &r
        )
        .is_err()
    );
    assert!(
        check::inventory(
            &names.replace(
                check::INTRINSIC_TYPES[0],
                &(check::INTRINSIC_TYPES[0].to_string() + "_0")
            ),
            &r
        )
        .is_err()
    );
    assert!(check::inventory(&names.replace("XQ:Rt\n", ""), &r).is_err());
    assert!(check::inventory(&(names.clone() + "XQ:Rt\n"), &r).is_err());
    assert!(check::inventory(&(names + "UNKNOWN\n"), &r).is_err());
}

#[test]
fn selected_original_card_closure_keeps_inactive_sections_but_rejects_external_includes() {
    let corner = ".LIB hbt_typ\n.include sg13g2_hbt_mod.lib\n.ENDL hbt_typ\n.LIB hbt_typ_stat\n.include missing_inactive_stat.lib\n.ENDL hbt_typ_stat\n";
    let model = ".subckt npn13G2 c b e bn\nQnpn13G2 c b e s1 t model\n+ level = 12\nRt t 0 R = 1e9\n.ends\n";
    assert!(validate_card_closure(corner, model).is_ok());
    assert!(
        validate_card_closure(
            &corner.replace(
                ".include sg13g2_hbt_mod.lib",
                ".include ../sg13g2_hbt_mod.lib"
            ),
            model
        )
        .is_err()
    );
    assert!(validate_card_closure(&(corner.to_string() + corner), model).is_err());
    assert!(
        validate_card_closure(corner, &(model.to_string() + ".include foreign.lib\n")).is_err()
    );
    assert!(validate_card_closure(corner, &model.replace("R = 1e9", "R = 1e6")).is_err());
}
