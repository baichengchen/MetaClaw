use super::*;
use nalgebra::{DMatrix, DVector};
use std::collections::BTreeMap;

fn rlc() -> Rlc {
    Rlc::from_reduction(tests::fixture()).unwrap()
}

fn binding(rlc: &Rlc) -> Value {
    let core = [
        "v(b)",
        "v(c)",
        "v(nin)",
        "v(vcc)",
        "v(vbb)",
        "v(out)",
        "v(e)",
        "v(load)",
        "n(q:xq:npn13g2_cx)",
        "n(q:xq:npn13g2_ci)",
        "n(q:xq:npn13g2_bx)",
        "n(q:xq:npn13g2_bi)",
        "n(q:xq:npn13g2_ei)",
        "n(q:xq:npn13g2_bp)",
        "n(q:xq:npn13g2_si)",
        "n(q:xq:npn13g2_xf1)",
        "n(q:xq:npn13g2_xf2)",
        "v(xq:t)",
        "v(xq:s1)",
        "i(lbb)",
        "i(lcc)",
        "i(vcc)",
        "i(vbb)",
    ];
    let rows = core
        .iter()
        .map(|e| json!({"native_column":e}))
        .chain(
            rlc.states
                .iter()
                .map(|p| json!({"native_column":p.expression})),
        )
        .collect::<Vec<_>>();
    json!({"dimension":230,"rows":rows})
}

fn assert_coefficients(actual: &DMatrix<f64>, expected: &DMatrix<f64>) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, b) in actual.iter().zip(expected.iter()) {
        if *b == 0. {
            assert_eq!(*a, 0.);
        } else {
            assert!((a - b).abs() / b.abs() < 1e-12, "{a} != {b}");
        }
    }
}

/// Parse the emitted first physical cell and stamp its159-node MNA independently.
/// Static Schur elimination recovers25 physical currents and all26 R noise terms.
fn cell_schur(text: &str, rlc: &Rlc) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let physical = rlc.parts[..51]
        .iter()
        .map(|p| p.name.clone())
        .collect::<BTreeSet<_>>();
    let mut rows = text
        .lines()
        .filter_map(|line| {
            let w = line
                .split_whitespace()
                .map(str::to_string)
                .collect::<Vec<_>>();
            let first = w.first()?;
            let name = first
                .strip_prefix("VS_")
                .or_else(|| first.strip_prefix("E_"))
                .or_else(|| first.strip_prefix("F_"))
                .unwrap_or(first);
            physical.contains(name).then_some(w)
        })
        .collect::<Vec<_>>();
    rows.extend(
        ["VA P1 0 0", "VB N01 0 0"].map(|s| s.split_whitespace().map(str::to_string).collect()),
    );
    let mut labels = BTreeSet::new();
    for w in &rows {
        for value in &w[1..3] {
            if value != "0" {
                labels.insert(value.clone());
            }
        }
        if w[0].starts_with('E') {
            for value in &w[3..5] {
                if value != "0" {
                    labels.insert(value.clone());
                }
            }
        }
        if matches!(w[0].as_bytes()[0], b'V' | b'E' | b'L') {
            labels.insert(w[0].clone());
        }
    }
    assert_eq!(labels.len(), 159);
    let index = labels
        .into_iter()
        .enumerate()
        .map(|(i, n)| (n, i))
        .collect::<BTreeMap<_, _>>();
    let mut g = DMatrix::<f64>::zeros(159, 159);
    let node = |s: &str| (s != "0").then(|| index[s]);
    for w in &rows {
        let a = node(&w[1]);
        let b = node(&w[2]);
        let mut add = |r: Option<usize>, c: Option<usize>, v: f64| {
            if let (Some(r), Some(c)) = (r, c) {
                g[(r, c)] += v;
            }
        };
        match w[0].as_bytes()[0] {
            b'R' => {
                let v = 1. / w[3].parse::<f64>().unwrap();
                for (i, j, s) in [(a, a, 1.), (a, b, -1.), (b, a, -1.), (b, b, 1.)] {
                    add(i, j, s * v);
                }
            }
            b'F' => {
                assert!(w[3].starts_with("VS_"));
                let k = Some(index[&w[3]]);
                let gain = w[4].parse::<f64>().unwrap();
                add(a, k, gain);
                add(b, k, -gain);
            }
            kind => {
                let k = Some(index[&w[0]]);
                add(a, k, 1.);
                add(b, k, -1.);
                let sign = if kind == b'L' { -1. } else { 1. };
                add(k, a, sign);
                add(k, b, -sign);
                if kind == b'E' {
                    let gain = w[5].parse::<f64>().unwrap();
                    add(k, node(&w[3]), -gain);
                    add(k, node(&w[4]), gain);
                }
            }
        }
    }
    let p = rlc.states[..25]
        .iter()
        .map(|s| {
            index[s.expression[2..s.expression.len() - 1]
                .split_once(':')
                .unwrap()
                .1]
        })
        .collect::<Vec<_>>();
    let ports = [index["P1"], index["N01"]];
    let excluded = p
        .iter()
        .copied()
        .chain(ports)
        .chain([index["VA"], index["VB"]])
        .collect::<BTreeSet<_>>();
    let a = (0..159)
        .filter(|i| !excluded.contains(i))
        .collect::<Vec<_>>();
    assert_eq!(a.len(), 130);
    let block =
        |r: &[usize], c: &[usize]| DMatrix::from_fn(r.len(), c.len(), |i, j| g[(r[i], c[j])]);
    let aa = block(&a, &a).lu();
    let pa = block(&p, &a);
    let h = block(&p, &p) - &pa * aa.solve(&block(&a, &p)).unwrap();
    let bv = block(&p, &ports) - &pa * aa.solve(&block(&a, &ports)).unwrap();
    let scales = rlc.states[..25]
        .iter()
        .map(|s| s.scale_sqrt_j_per_si)
        .collect::<Vec<_>>();
    let normalized = DMatrix::from_fn(25, 25, |i, j| -h[(i, j)] / (scales[i] * scales[j]));
    let input = DMatrix::from_fn(25, 2, |i, j| -bv[(i, j)] / scales[i]);
    let resistors = rlc.parts[..51]
        .iter()
        .filter(|p| p.kind == Kind::R)
        .collect::<Vec<_>>();
    assert_eq!(resistors.len(), 26);
    let mut forcing = DMatrix::<f64>::zeros(a.len(), 26);
    for (j, r) in resistors.iter().enumerate() {
        forcing[(
            a.iter()
                .position(|i| *i == index[&format!("T_{}", r.name)])
                .unwrap(),
            j,
        )] = 1.;
    }
    let noise = &pa * aa.solve(&forcing).unwrap();
    let noise = DMatrix::from_fn(25, 26, |i, j| noise[(i, j)] / scales[i]);
    let intensity = DMatrix::from_diagonal(&DVector::from_iterator(
        26,
        resistors.iter().map(|r| 2. / r.value_si),
    ));
    let covariance = &noise * intensity * noise.transpose();
    (normalized, input, covariance)
}

#[test]
fn emitted_transformers_reconstruct_all207_coefficients_and208_noise_terms() {
    let r = rlc();
    let text = transformer::subcircuit(&r).unwrap();
    let (cell, b, noise) = cell_schur(&text, &r);
    let mut a = DMatrix::<f64>::zeros(207, 207);
    let mut q = DMatrix::<f64>::zeros(207, 207);
    for k in 0..8 {
        for i in 0..25 {
            for j in 0..25 {
                a[(25 * k + i, 25 * k + j)] = cell[(i, j)];
                q[(25 * k + i, 25 * k + j)] = noise[(i, j)];
            }
        }
    }
    let coupling = 1. / (r.main_h * r.cell_f).sqrt();
    for k in 0..8 {
        if k > 0 {
            a[(25 * k, 199 + k)] = coupling;
            a[(199 + k, 25 * k)] = -coupling;
        }
        if k < 7 {
            a[(25 * k, 200 + k)] = -coupling;
            a[(200 + k, 25 * k)] = coupling;
        }
    }
    let original = DMatrix::from_row_slice(207, 207, &tests::fixture().model.a);
    assert_coefficients(&a, &original);
    assert_coefficients(&q, &(-&original - original.transpose()));
    assert_eq!(b[(0, 0)], 1. / r.main_h.sqrt());
    assert_eq!(b[(0, 1)], -1. / r.main_h.sqrt());
    assert!(b.rows(1, 24).iter().all(|v| *v == 0.));
    // A gain sign error is observable in the independently eliminated native MNA.
    let broken = text.replacen(
        "F_RDI00 0 T_RDI00 VS_RDI00 1",
        "F_RDI00 0 T_RDI00 VS_RDI00 -1",
        1,
    );
    assert_ne!(cell_schur(&broken, &r).0, cell);
}

#[test]
fn grounded_native_roster_is_explicit_and_cannot_expand_legacy_names() {
    let r = rlc();
    let expected = transformer::name_roster(&r, &binding(&r)).unwrap();
    assert_eq!(
        expected["passive_native_names"].as_array().unwrap().len(),
        1251
    );
    let names = expected["coupled_native_names"].as_array().unwrap();
    let text = String::from("HEADER\n")
        + &names
            .iter()
            .enumerate()
            .map(|(i, n)| format!("{i}\t{}\n", n.as_str().unwrap()))
            .collect::<String>();
    assert!(transformer::check_native_names(&text, &expected).is_ok());
    for bad in [
        text.replacen("0\t", "1280\t", 1),
        text.replacen("e:xem:_rdi00_branch", "v:xem:_rdi00_branch", 1),
        text.lines().take(1280).collect::<Vec<_>>().join("\n"),
        text.clone() + "0 unexpected\n",
    ] {
        assert!(transformer::check_native_names(&bad, &expected).is_err());
    }
    assert!(transformer::check_native_names("HEADER\n0 p1\n", &expected).is_err());
    let direct = physical_files(&r, &binding(&r), Representation::DirectRlc).unwrap();
    assert_eq!(direct.len(), 5);
    assert_eq!(
        direct.iter().find(|(n, _)| n == "em-rlc.inc").unwrap().1,
        r.subcircuit().as_bytes()
    );
}

fn manifest() -> Value {
    json!({"schema":"metaclaw.grounded-transformer-native-preparation/1","representation_profile":transformer::PROFILE,
        "native_go":false,"states":207,"core_states":23,"total_states":230,"rust_noise_channels":221,
        "em_parts":{"R":208,"L":200,"C":9},"native_topology_preflight":{"native_unknowns_ceiling":1280,
            "coupled_unknowns_predicted":1280,"passive_unknowns_predicted":1251},
        "gates":check::gates(),"transformer_proof":transformer::metadata(),
        "noise_primitive_accounting":transformer::noise_accounting()})
}

#[test]
fn grounded_prepared_decks_bind_profile_controls_states_and_old_numerical_gates() {
    let r = rlc();
    let binding = binding(&r);
    let parent = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tmp");
    let dir = parent.join(format!(
        "grounded-rlc-regression-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let files = physical_files(&r, &binding, Representation::GroundedTransformer).unwrap();
    for (name, bytes) in &files {
        write_new(&dir.join(name), bytes).unwrap();
    }
    write_new(
        &dir.join("FULL230_STATE_READBACK_BINDING.json"),
        &serde_json::to_vec_pretty(&binding).unwrap(),
    )
    .unwrap();
    write_new(
        &dir.join("PREPARATION.json"),
        &serde_json::to_vec_pretty(&manifest()).unwrap(),
    )
    .unwrap();
    assert!(
        check::physical_preparation(&dir, &r, &binding, Representation::GroundedTransformer)
            .is_ok()
    );
    assert!(check::physical_preparation(&dir, &r, &binding, Representation::DirectRlc).is_err());
    assert_eq!(
        transformer::noise_accounting()["Rt"]["stochastic_channel_modeled"],
        false
    );
    assert_eq!(
        transformer::noise_accounting()["native"]["independent_primitives"],
        230
    );
    assert_eq!(
        transformer::noise_accounting()["Rust"]["represented_native_primitive_covariance_count"],
        229
    );
    for (name, from, to) in [
        ("em-rlc.inc", "VS_RDI00 1", "E_RDI00 1"),
        (
            "em-rlc.inc",
            "F_RDI00 0 T_RDI00 VS_RDI00 1",
            "F_RDI00 0 T_RDI00 VS_RDI00 -1",
        ),
        ("coupled-noise.cir", "RCC vcc cc 0.001", "RCC vcc cc 0.002"),
        ("FULL230_STATE_READBACK_BINDING.json", "v(b)", "v(c)"),
    ] {
        let original = fs::read_to_string(dir.join(name)).unwrap();
        let changed = original.replacen(from, to, 1);
        assert_ne!(changed, original);
        fs::write(dir.join(name), changed).unwrap();
        assert!(
            check::physical_preparation(&dir, &r, &binding, Representation::GroundedTransformer)
                .is_err()
        );
        fs::write(dir.join(name), original).unwrap();
    }
    let mut changed = manifest();
    changed["native_topology_preflight"]["native_unknowns_ceiling"] = json!(1281);
    fs::write(
        dir.join("PREPARATION.json"),
        serde_json::to_vec(&changed).unwrap(),
    )
    .unwrap();
    assert!(
        check::physical_preparation(&dir, &r, &binding, Representation::GroundedTransformer)
            .is_err()
    );
    assert!(
        dir.canonicalize()
            .unwrap()
            .starts_with(parent.canonicalize().unwrap())
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn grounded_readback_keeps_full207_state_and_original_rhs_refusals() {
    let r = rlc();
    let (mut refs, _) = tests::noise_fixture();
    refs.passive = reference::passive(&tests::fixture().model).unwrap();
    for port in 0..2 {
        let mut rows = Vec::new();
        for f in FREQUENCIES {
            // Independent seven-node physical circuit, not the207-state operator.
            let s = C::new(0., std::f64::consts::TAU * f);
            let impedance = C::new(r.bulk_ohms.iter().sum(), 0.)
                + s * r.main_h
                + (0..24)
                    .map(|j| r.skin_ohms[j] * s * r.skin_h[j] / (r.skin_ohms[j] + s * r.skin_h[j]))
                    .sum::<C>();
            let y = 1. / impedance;
            let mut a = DMatrix::<C>::zeros(7, 7);
            let mut rhs = DVector::<C>::zeros(7);
            for i in 0..7 {
                a[(i, i)] = 2. * y + s * r.cell_f;
                if i > 0 {
                    a[(i, i - 1)] = -y;
                } else if port == 0 {
                    rhs[i] = y;
                }
                if i < 6 {
                    a[(i, i + 1)] = -y;
                } else if port == 1 {
                    rhs[i] = y;
                }
            }
            let v = a.lu().solve(&rhs).unwrap();
            let mut boundary = vec![C::new(f64::from(port == 0), 0.)];
            boundary.extend(v.iter());
            boundary.push(C::new(f64::from(port == 1), 0.));
            let main = (0..8)
                .map(|k| (boundary[k] - boundary[k + 1]) / impedance)
                .collect::<Vec<_>>();
            let mut row = BTreeMap::from([("FREQ".into(), f)]);
            let mut insert = |expression: &str, value: C| {
                row.insert(
                    format!("{}R{}", &expression[..1], &expression[1..]).to_ascii_uppercase(),
                    value.re,
                );
                row.insert(
                    format!("{}I{}", &expression[..1], &expression[1..]).to_ascii_uppercase(),
                    value.im,
                );
            };
            for p in 0..2 {
                insert(&format!("V(P{})", p + 1), boundary[8 * p]);
                let entering = if p == 0 {
                    main[0] + s * r.cell_f / 2. * boundary[0]
                } else {
                    -main[7] + s * r.cell_f / 2. * boundary[8]
                };
                insert(&format!("I(VP{})", p + 1), -entering);
            }
            for k in 0..8 {
                insert(&format!("I(XEM:LMAIN{k:02})"), main[k]);
                for j in 0..24 {
                    insert(
                        &r.states[25 * k + 1 + j].expression,
                        main[k] * r.skin_ohms[j] / (r.skin_ohms[j] + s * r.skin_h[j]),
                    );
                }
            }
            for (i, value) in v.iter().enumerate() {
                insert(&format!("V(XEM:N{:02})", i + 1), *value);
            }
            rows.push(row);
        }
        assert_eq!(
            check::passive_check(&rows, &refs, port).unwrap()["passed"],
            true
        );
        // Tiny physical current error passes coordinate/terminal gates but violates
        // the original charge equation. It must remain refused for the opt-in too.
        *rows[0].get_mut("IR(XEM:LMAIN00)").unwrap() += 1e-9;
        let report = check::passive_check(&rows, &refs, port).unwrap();
        assert_eq!(report["passed"], false);
        assert!(
            report["rows"][0]["maximum_each_state_relative_error"]
                .as_f64()
                .unwrap()
                < 1e-5
        );
        assert!(
            report["rows"][0]["maximum_operator_column_relative_error"]
                .as_f64()
                .unwrap()
                < 1e-5
        );
        assert!(
            report["rows"][0]["original_equation_RHS_relative_residual"]
                .as_f64()
                .unwrap()
                > 1e-10
        );
    }
}
