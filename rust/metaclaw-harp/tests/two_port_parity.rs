//! Parity of the Rust planar two-port port against the original Python
//! `planar_two_port.run` (CPU batched native C++ terminal loop).
//!
//! Fixtures are produced by tools/gen_two_port_fixtures.py; this test never
//! runs Python. Construction arrays (layout, port indices/weights, PEC count,
//! native CPML/width rows, clock) must be identical. Spectra and S use the
//! tolerances justified at `S_TOLERANCE`.
use metaclaw_harp::two_port::{
    self, Control, Precision, TwoPortError, TwoPortRun, admit, construct,
};
use serde_json::{Value, json};

const FIXTURES: [(&str, &str); 2] = [
    (
        "through_line_f32",
        include_str!("fixtures/two_port/through_line_f32.json"),
    ),
    (
        "lossy_line_f64",
        include_str!("fixtures/two_port/lossy_line_f64.json"),
    ),
];

/// Allowed max |complex difference| of S, by field precision.
///
/// The Rust cell/terminal arithmetic replays the native C++ operation order
/// (/fp:strict, no contraction), so with identical inputs the field
/// trajectories are expected to agree bit-for-bit. What legitimately differs
/// is FP64 bookkeeping outside the field loop: libm exp/cos in the pulse and
/// CPML decay (<=1 ulp), and the summation order of the Fourier dot products
/// (NumPy/BLAS vs sequential), ~1e-16 relative. A single-ulp change of an FP64
/// source sample can flip one FP32 rounding of a field write; such a
/// perturbation of relative size u32 = 2^-24 ~ 6e-8 per affected value grows
/// at most like sqrt(N) over N = 420 steps (~1.2e-6), so 1e-5 bounds FP32 S
/// with margin while still catching any operator, terminal, clock or sign
/// error (those move S by >=1e-3 on this line). FP64 fields carry the same
/// argument at u64 = 1.1e-16, giving 1e-12.
fn s_tolerance(precision: Precision) -> f64 {
    match precision {
        Precision::Float32 => 1e-5,
        Precision::Float64 => 1e-12,
    }
}

fn fixture(name: &str) -> Value {
    let text = FIXTURES.iter().find(|(n, _)| *n == name).unwrap().1;
    serde_json::from_str(text).unwrap()
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
fn complex(v: &Value) -> (f64, f64) {
    (v[0].as_f64().unwrap(), v[1].as_f64().unwrap())
}
fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// Max complex distance between two equally shaped nested `[re, im]` arrays.
fn max_complex_difference(actual: &Value, expected: &Value) -> f64 {
    match (actual, expected) {
        (Value::Array(a), Value::Array(b))
            if a.len() == 2 && a[0].is_number() && b.len() == 2 && b[0].is_number() =>
        {
            distance(complex(actual), complex(expected))
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "shape mismatch");
            a.iter()
                .zip(b)
                .map(|(x, y)| max_complex_difference(x, y))
                .fold(0., f64::max)
        }
        _ => panic!("not a complex array: {actual} vs {expected}"),
    }
}
fn max_complex_magnitude(value: &Value) -> f64 {
    match value {
        Value::Array(a) if a.len() == 2 && a[0].is_number() => {
            let (re, im) = complex(value);
            re.hypot(im)
        }
        Value::Array(a) => a.iter().map(max_complex_magnitude).fold(0., f64::max),
        _ => panic!("not a complex array"),
    }
}

fn run(compiled: &Value) -> TwoPortRun {
    two_port::run(compiled, Control::default()).unwrap()
}

#[test]
fn multi_terminal_admits_one_terminal_and_refuses_an_empty_roster() {
    use metaclaw_harp::two_port::{FieldCoefficients, MultiTerminal, MultiTerminalConfig, Terminal};

    let fixture = fixture(FIXTURES[0].0);
    let admitted = admit(&fixture["compiled"]).unwrap();
    let problem = construct(&admitted).unwrap();
    let owned = problem.coefficients::<f64>();
    let coefficients = FieldCoefficients {
        widths: &owned.widths,
        sh: &owned.sh,
        ie: &owned.ie,
        ca: &owned.ca,
        cb: &owned.cb,
        profiles: &owned.profiles,
        pec: &problem.mesh.pec,
    };
    let g = problem.ports[0].g_native::<f64>();
    let terminals = [Terminal {
        indices: &problem.ports[0].indices,
        g: &g,
    }];
    let executor = |terminals, resistances| {
        MultiTerminal::<f64>::new(MultiTerminalConfig {
            layout: problem.mesh.layout,
            coefficients,
            dt: problem.dt,
            pulse: &problem.pulses[0],
            terminals,
            resistances,
            driven: 0,
            threads: 1,
        })
    };
    assert!(executor(&[], &[]).is_err());
    let mut single = executor(&terminals, &problem.reference_ohms[..1]).unwrap();
    single.advance(8).unwrap();
    assert_eq!(single.history().len(), 8);
    assert!(single.history().iter().all(|row| {
        row.len() == 1 && row[0].iter().all(|value| value.is_finite())
    }));
    assert_eq!(single.states()[0][4], 8.0);
}

/// H2 N=2 statement: on both retained fixtures (FP32 and FP64), the N-port
/// run (MultiTerminal executor, spectra_n, extract_scattering_n) reproduces
/// the original two-terminal route bit for bit: every terminal history
/// sample of both excitations, and every S entry.
#[test]
fn nport_route_is_bit_identical_to_the_original_two_terminal_route_at_n_two() {
    use metaclaw_harp::two_port::{
        FieldCoefficients, MultiTerminal, MultiTerminalConfig, Real, Terminal, TwoTerminal,
        TwoTerminalConfig, extract_scattering, spectra,
    };
    fn original<R: Real>(problem: &two_port::Problem, threads: usize) -> Vec<Vec<[[f64; 3]; 2]>> {
        let owned = problem.coefficients::<R>();
        let coefficients = FieldCoefficients {
            widths: &owned.widths,
            sh: &owned.sh,
            ie: &owned.ie,
            ca: &owned.ca,
            cb: &owned.cb,
            profiles: &owned.profiles,
            pec: &problem.mesh.pec,
        };
        let g = [
            problem.ports[0].g_native::<R>(),
            problem.ports[1].g_native::<R>(),
        ];
        (0..2)
            .map(|driven| {
                let passive = 1 - driven;
                let mut executor = TwoTerminal::new(TwoTerminalConfig {
                    layout: problem.mesh.layout,
                    coefficients,
                    dt: problem.dt,
                    pulse: &problem.pulses[driven],
                    resistance: two_port::RESISTANCE_OHM,
                    driven: Terminal {
                        indices: &problem.ports[driven].indices,
                        g: &g[driven],
                    },
                    passive: Terminal {
                        indices: &problem.ports[passive].indices,
                        g: &g[passive],
                    },
                    threads,
                })
                .unwrap();
                executor.advance(problem.steps).unwrap();
                // The original route stored histories in P1/P2 order.
                executor
                    .into_history()
                    .into_iter()
                    .map(|r| if driven == 0 { r } else { [r[1], r[0]] })
                    .collect()
            })
            .collect()
    }
    fn nport<R: Real>(problem: &two_port::Problem, threads: usize) -> Vec<Vec<Vec<[f64; 3]>>> {
        let owned = problem.coefficients::<R>();
        let coefficients = FieldCoefficients {
            widths: &owned.widths,
            sh: &owned.sh,
            ie: &owned.ie,
            ca: &owned.ca,
            cb: &owned.cb,
            profiles: &owned.profiles,
            pec: &problem.mesh.pec,
        };
        let g: Vec<_> = problem.ports.iter().map(|p| p.g_native::<R>()).collect();
        let terminals: Vec<_> = problem
            .ports
            .iter()
            .zip(&g)
            .map(|(p, g)| Terminal {
                indices: &p.indices,
                g,
            })
            .collect();
        (0..2)
            .map(|driven| {
                let mut executor = MultiTerminal::new(MultiTerminalConfig {
                    layout: problem.mesh.layout,
                    coefficients,
                    dt: problem.dt,
                    pulse: &problem.pulses[driven],
                    terminals: &terminals,
                    resistances: &problem.reference_ohms,
                    driven,
                    threads,
                })
                .unwrap();
                executor.advance(problem.steps).unwrap();
                executor.into_history()
            })
            .collect()
    }
    for (name, _) in FIXTURES {
        let f = fixture(name);
        let admitted = admit(&f["compiled"]).unwrap();
        assert_eq!(admitted.reference_ohms, [50., 50.]);
        let problem = construct(&admitted).unwrap();
        assert_eq!(problem.reference_ohms, [50., 50.]);
        let threads = admitted.settings.cpu_threads;
        let (old, new) = match admitted.settings.precision {
            Precision::Float32 => (
                original::<f32>(&problem, threads),
                nport::<f32>(&problem, threads),
            ),
            Precision::Float64 => (
                original::<f64>(&problem, threads),
                nport::<f64>(&problem, threads),
            ),
        };
        let bits = |r: &[[f64; 3]]| r.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        for driven in 0..2 {
            assert_eq!(old[driven].len(), new[driven].len());
            for (a, b) in old[driven].iter().zip(&new[driven]) {
                assert_eq!(bits(a), bits(b), "{name}: P{} history differs", driven + 1);
            }
        }
        // Spectra and full scattering from those histories, both routes.
        let nf = problem.frequencies.len();
        let zero = [[metaclaw_harp::observe::Complex64::default(); 2]; 2];
        let (mut v_old, mut i_old) = (vec![zero; nf], vec![zero; nf]);
        let mut v_new = vec![vec![vec![metaclaw_harp::observe::Complex64::default(); 2]; 2]; nf];
        let mut i_new = v_new.clone();
        for driven in 0..2 {
            let (v, i) = spectra(&old[driven], driven, &problem.frequencies, problem.dt, 50.);
            let (vn, inn) =
                two_port::spectra_n(&new[driven], driven, &problem.frequencies, problem.dt, 50.);
            for f in 0..nf {
                for p in 0..2 {
                    v_old[f][p][driven] = v[f][p];
                    v_new[f][p][driven] = vn[f][p];
                }
                i_old[f][driven][driven] = i[f];
                i_new[f][driven][driven] = inn[f];
            }
        }
        let s_old = extract_scattering(&v_old, &i_old, [50., 50.], 1e12)
            .unwrap()
            .s;
        let s_new = two_port::extract_scattering_n(&v_new, &i_new, &[50., 50.], 1e12)
            .unwrap()
            .s;
        for (a, b) in s_old.iter().zip(&s_new) {
            for p in 0..2 {
                for k in 0..2 {
                    assert_eq!(a[p][k].re.to_bits(), b[p][k].re.to_bits(), "{name}");
                    assert_eq!(a[p][k].im.to_bits(), b[p][k].im.to_bits(), "{name}");
                }
            }
        }
        // The production run (now on the N-port route) returns the same S bits.
        let produced = run(&f["compiled"]).scattering.unwrap().s;
        for (a, b) in s_old.iter().zip(&produced) {
            for p in 0..2 {
                for k in 0..2 {
                    assert_eq!(a[p][k].re.to_bits(), b[p][k].re.to_bits(), "{name}");
                    assert_eq!(a[p][k].im.to_bits(), b[p][k].im.to_bits(), "{name}");
                }
            }
        }
    }
}

#[test]
fn nport_two_port_dispatch_is_bit_identical_to_the_original_extraction() {
    use metaclaw_harp::observe::Complex64;
    let c = |re, im| Complex64 { re, im };
    let voltages = vec![
        [[c(1., 0.2), c(0.3, -0.1)], [c(0.25, -0.05), c(0.8, 0.3)]],
        [[c(-0.5, 0.4), c(0.1, 0.2)], [c(0.2, 0.1), c(1.2, -0.3)]],
    ];
    let sources = vec![
        [[c(0.08, 0.01), c(0., 0.)], [c(0., 0.), c(0.04, -0.01)]],
        [[c(0.06, -0.02), c(0., 0.)], [c(0., 0.), c(0.05, 0.015)]],
    ];
    let dynamic = |values: &Vec<[[Complex64; 2]; 2]>| {
        values
            .iter()
            .map(|m| m.iter().map(|r| r.to_vec()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    for references in [[50., 50.], [25., 75.]] {
        let old = two_port::extract_scattering(&voltages, &sources, references, 1e12).unwrap();
        let new = two_port::extract_scattering_n(
            &dynamic(&voltages),
            &dynamic(&sources),
            &references,
            1e12,
        )
        .unwrap();
        for (left, right) in [
            (&old.s, &new.s),
            (&old.incident, &new.incident),
            (&old.reflected, &new.reflected),
            (&old.current_into, &new.current_into),
        ] {
            for (left, right) in left.iter().zip(right) {
                for p in 0..2 {
                    for k in 0..2 {
                        assert_eq!(left[p][k].re.to_bits(), right[p][k].re.to_bits());
                        assert_eq!(left[p][k].im.to_bits(), right[p][k].im.to_bits());
                    }
                }
            }
        }
        assert_eq!(
            old.incident_condition
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            new.incident_condition
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            old.power_identity_absolute_error.to_bits(),
            new.power_identity_absolute_error.to_bits()
        );
    }
    let history: Vec<[[f64; 3]; 2]> = (0..9)
        .map(|i| {
            let x = i as f64;
            [
                [x.sin(), x.cos(), x / 10.],
                [(x + 1.).cos(), -x.sin(), x / 7.],
            ]
        })
        .collect();
    let dynamic_history: Vec<_> = history.iter().map(|r| r.to_vec()).collect();
    for driven in 0..2 {
        let (old_v, old_i) = two_port::spectra(&history, driven, &[0.3e9, 1e9], 1e-11, 50.);
        let (new_v, new_i) =
            two_port::spectra_n(&dynamic_history, driven, &[0.3e9, 1e9], 1e-11, 50.);
        for (left, right) in old_v.iter().zip(new_v) {
            for p in 0..2 {
                assert_eq!(left[p].re.to_bits(), right[p].re.to_bits());
                assert_eq!(left[p].im.to_bits(), right[p].im.to_bits());
            }
        }
        for (left, right) in old_i.iter().zip(new_i) {
            assert_eq!(left.re.to_bits(), right.re.to_bits());
            assert_eq!(left.im.to_bits(), right.im.to_bits());
        }
    }
}

#[test]
fn nport_power_waves_use_each_terminal_reference_and_current_into_the_network() {
    use metaclaw_harp::observe::Complex64;
    let reference = [25., 50., 75.];
    let conductance: f64 = reference.iter().map(|r| 1. / r).sum();
    let source = [
        Complex64 { re: 1., im: 0.2 },
        Complex64 { re: 0.7, im: -0.1 },
        Complex64 { re: 1.2, im: 0.4 },
    ];
    // Independent Norton current into one common ideal lossless tee node.
    // KCL gives V_i,k = I_source,k / sum_j(1/R_j), for every terminal i.
    let voltage = vec![
        (0..3)
            .map(|_| {
                source
                    .iter()
                    .map(|q| Complex64 {
                        re: q.re / conductance,
                        im: q.im / conductance,
                    })
                    .collect()
            })
            .collect(),
    ];
    let current = vec![
        (0..3)
            .map(|i| {
                (0..3)
                    .map(|k| {
                        if i == k {
                            source[k]
                        } else {
                            Complex64::default()
                        }
                    })
                    .collect()
            })
            .collect(),
    ];
    let extracted = two_port::extract_scattering_n(&voltage, &current, &reference, 1e12).unwrap();
    for i in 0..3 {
        for k in 0..3 {
            let expected = 2. / (reference[i] * reference[k]).sqrt() / conductance
                - if i == k { 1. } else { 0. };
            assert!((extracted.s[0][i][k].re - expected).abs() < 1e-12);
            assert!(extracted.s[0][i][k].im.abs() < 1e-12);
            assert!((extracted.s[0][i][k].re - extracted.s[0][k][i].re).abs() < 1e-12);
        }
    }
    assert!(extracted.power_identity_absolute_error < 1e-12);
}

#[test]
fn construction_arrays_equal_python_exactly() {
    for (name, _) in FIXTURES {
        let f = fixture(name);
        let c = &f["construction"];
        let admitted = admit(&f["compiled"]).unwrap();
        let problem = construct(&admitted).unwrap();
        let layout: Vec<usize> = problem.mesh.layout.v.iter().map(|&v| v as usize).collect();
        assert_eq!(layout, usizes(&c["layout"]), "{name} layout");
        assert_eq!(
            problem.mesh.layout.count(true),
            c["ne"].as_u64().unwrap() as usize
        );
        assert_eq!(
            problem.mesh.layout.count(false),
            c["nh"].as_u64().unwrap() as usize
        );
        assert_eq!(
            problem.dt.to_bits(),
            c["dt"].as_f64().unwrap().to_bits(),
            "{name} dt"
        );
        assert_eq!(problem.steps, c["steps"].as_u64().unwrap() as usize);
        let pec = problem.mesh.pec.iter().filter(|&&p| p != 0).count();
        assert_eq!(pec, c["pec_count"].as_u64().unwrap() as usize, "{name} PEC");
        for (port, expected) in problem.ports.iter().zip(c["ports"].as_array().unwrap()) {
            assert_eq!(port.id, expected["id"].as_str().unwrap());
            assert_eq!(
                port.indices,
                usizes(&expected["indices"]),
                "{name} {} indices",
                port.id
            );
            let g = f64s(&expected["g"]);
            assert_eq!(port.g.len(), g.len());
            for (j, (a, b)) in port.g.iter().zip(&g).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name} {} g[{j}]: {a:e} != {b:e}",
                    port.id
                );
            }
            let native = f64s(&expected["g_native"]);
            let ours: Vec<f64> = match admitted.settings.precision {
                Precision::Float32 => port.g_native::<f32>().into_iter().map(f64::from).collect(),
                Precision::Float64 => port.g_native::<f64>(),
            };
            assert_eq!(ours, native, "{name} {} native g", port.id);
            let mass: Vec<f64> = port.indices.iter().map(|&i| problem.mesh.mass[i]).collect();
            assert_eq!(
                mass,
                f64s(&expected["mass"]),
                "{name} {} port mass",
                port.id
            );
        }
        let (profiles, widths): (Vec<f64>, Vec<f64>) = match admitted.settings.precision {
            Precision::Float32 => {
                let o = problem.coefficients::<f32>();
                (
                    o.profiles.into_iter().map(f64::from).collect(),
                    o.widths.into_iter().map(f64::from).collect(),
                )
            }
            Precision::Float64 => {
                let o = problem.coefficients::<f64>();
                (o.profiles, o.widths)
            }
        };
        assert_eq!(widths, f64s(&c["widths"]), "{name} widths");
        let expected = f64s(&c["profiles"]);
        let profile_ulps = profiles
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(profile_ulps, 0, "{name} CPML profile rows differ");
        let pulse = f64s(&c["pulse"]);
        assert_eq!(problem.pulses[0].len(), pulse.len());
        assert_eq!(problem.pulses[0], problem.pulses[1]);
        let peak = pulse.iter().fold(0f64, |m, x| m.max(x.abs()));
        let pulse_error = problem.pulses[0]
            .iter()
            .zip(&pulse)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        // libm exp/cos may differ by one FP64 ulp.
        assert!(
            pulse_error <= 4. * f64::EPSILON * peak,
            "{name} pulse {pulse_error:e}"
        );
        let cpml = &c["effective_cpml"];
        assert_eq!(
            problem.cpml.grading_order,
            cpml["grading_order"].as_f64().unwrap()
        );
        assert_eq!(problem.cpml.kappa, cpml["kappa_max"].as_f64().unwrap());
        assert_eq!(
            problem.cpml.alpha_rate,
            cpml["alpha_rate_per_s"].as_f64().unwrap()
        );
        assert_eq!(
            problem.cpml.reflection,
            cpml["reflection"].as_f64().unwrap()
        );
        // Full-grid arrays: FP64 aggregates of the native-precision values.
        let sums = &c["coefficient_sums"];
        let check = |label: &str, ours: f64| {
            let theirs = sums[label].as_f64().unwrap();
            assert!(
                (ours - theirs).abs() <= 1e-12 * theirs.abs(),
                "{name} sum {label}: {ours:e} != {theirs:e}"
            );
        };
        match admitted.settings.precision {
            Precision::Float32 => {
                let o = problem.coefficients::<f32>();
                for (label, a) in [("ca", &o.ca), ("cb", &o.cb), ("ie", &o.ie), ("sh", &o.sh)] {
                    check(label, a.iter().map(|&x| f64::from(x)).sum());
                }
            }
            Precision::Float64 => {
                let o = problem.coefficients::<f64>();
                for (label, a) in [("ca", &o.ca), ("cb", &o.cb), ("ie", &o.ie), ("sh", &o.sh)] {
                    check(label, a.iter().sum());
                }
            }
        }
        let loss: f64 = problem.mesh.loss.iter().sum();
        let expected_loss = c["loss_sum"].as_f64().unwrap();
        assert!((loss - expected_loss).abs() <= 1e-12 * expected_loss.abs().max(1e-300));
    }
}

/// Max |difference| of terminal histories relative to each column's peak.
fn history_difference(run: &TwoPortRun, expected: &Value) -> (f64, usize) {
    let mut worst = 0f64;
    let mut unequal = 0;
    for (x, e) in run.excitations.iter().zip(expected.as_array().unwrap()) {
        assert_eq!(x.port, e["port"].as_str().unwrap());
        let rows = e["history"].as_array().unwrap();
        assert_eq!(rows.len(), x.history.len());
        for column in 0..6 {
            let theirs: Vec<f64> = rows.iter().map(|r| r[column].as_f64().unwrap()).collect();
            let ours: Vec<f64> = x
                .history
                .iter()
                .map(|r| r[column / 3][column % 3])
                .collect();
            let peak = theirs.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (a, b) in ours.iter().zip(&theirs) {
                if a.to_bits() != b.to_bits() {
                    unequal += 1;
                }
                if peak > 0. {
                    worst = worst.max((a - b).abs() / peak);
                }
            }
        }
    }
    (worst, unequal)
}

#[test]
fn terminal_histories_and_scattering_match_python() {
    for (name, _) in FIXTURES {
        let f = fixture(name);
        let compiled = &f["compiled"];
        let precision = admit(compiled).unwrap().settings.precision;
        let tolerance = s_tolerance(precision);
        let result = run(compiled);
        let (history, unequal) = history_difference(&result, &f["excitations"]);
        let record = result.to_json();
        let expected = &f["result"];
        let mut report = vec![format!(
            "{name}: history max rel {history:e} ({unequal} unequal samples)"
        )];
        let difference = max_complex_difference(&record["S"], &expected["S"]);
        report.push(format!("S max |d| {difference:e}"));
        assert!(
            difference <= tolerance,
            "{name} S: {difference:e} > {tolerance:e}"
        );
        for key in ["voltage", "source_current", "incident", "reflected"] {
            let difference = max_complex_difference(&record[key], &expected[key]);
            let relative = difference / max_complex_magnitude(&expected[key]);
            report.push(format!("{key} max rel {relative:e}"));
            assert!(relative <= tolerance, "{name} {key}: {relative:e}");
        }
        assert!(history <= tolerance, "{name} history {history:e}");
        assert_eq!(record["source_valid"], expected["source_valid"]);
        assert_eq!(record["status"], "unqualified");
        for key in [
            "reciprocity_observed",
            "passivity_max_singular_value",
            "power_identity_absolute_error",
        ] {
            let (a, b) = (
                record[key].as_f64().unwrap(),
                expected[key].as_f64().unwrap(),
            );
            report.push(format!("{key} {a:e} vs {b:e}"));
            assert!((a - b).abs() <= tolerance, "{name} {key}: {a:e} vs {b:e}");
        }
        for (a, b) in f64s(&record["incident_condition"])
            .iter()
            .zip(f64s(&expected["incident_condition"]))
        {
            assert!(
                (a - b).abs() <= tolerance * b,
                "{name} condition {a} vs {b}"
            );
        }
        for (x, e) in result
            .excitations
            .iter()
            .zip(f["excitations"].as_array().unwrap())
        {
            let energy = &e["endpoint_energy"];
            for (ours, key) in [
                (x.electric_energy_j, "electric_j"),
                (x.magnetic_energy_j, "magnetic_j"),
            ] {
                let theirs = energy[key].as_f64().unwrap();
                // Python reduces FP32 fields with an FP32 BLAS dot; Rust in FP64.
                assert!(
                    (ours - theirs).abs() <= 1e-4 * theirs.abs(),
                    "{name} {key} {ours:e} vs {theirs:e}"
                );
            }
        }
        println!("{}", report.join("; "));
    }
}

#[test]
fn single_column_and_threads_reproduce_the_full_trajectory() {
    let f = fixture("through_line_f32");
    let full = run(&f["compiled"]);
    let mut column = f["compiled"].clone();
    column["settings"]["excitation_ports"] = json!(["P1"]);
    column["settings"]["cpu_threads"] = json!(4);
    let partial = run(&column);
    assert!(
        partial.threads_used > 1,
        "fixture grid must exercise threading"
    );
    assert_eq!(partial.excitations.len(), 1);
    assert_eq!(partial.excitations[0].history, full.excitations[0].history);
    let record = partial.to_json();
    assert!(record.get("S").is_none());
    assert_eq!(record["complete_two_port"], false);
    assert_eq!(record["reciprocity_observed"], Value::Null);
    let s = full.scattering.as_ref().unwrap();
    for (f_index, row) in record["S_column"].as_array().unwrap().iter().enumerate() {
        for p in 0..2 {
            let expected = s.s[f_index][p][0];
            let difference = distance(complex(&row[p]), (expected.re, expected.im));
            assert!(
                difference <= 1e-12,
                "column [{f_index}][{p}] {difference:e}"
            );
        }
    }
}

#[test]
fn admission_refuses_contradictions_and_unported_routes() {
    let f = fixture("through_line_f32");
    let base = &f["compiled"];
    let rejected = |mutate: &dyn Fn(&mut Value)| {
        let mut c = base.clone();
        mutate(&mut c);
        match two_port::run(&c, Control::default()) {
            Err(e) => e,
            Ok(_) => panic!("admitted a contradictory request"),
        }
    };
    let kind = |e: TwoPortError| e.kind();
    assert_eq!(
        kind(rejected(&|c| c["settings"]["device"] = json!("cuda"))),
        "unsupported"
    );
    assert_eq!(
        kind(rejected(
            &|c| c["settings"]["surface_flux_diagnostic"] = json!(true)
        )),
        "unsupported"
    );
    for ports in [json!([]), json!(["P2"]), json!(["P2", "P1"]), json!("P1")] {
        let e = rejected(&|c| c["settings"]["excitation_ports"] = ports.clone());
        assert!(e.message().contains("excitation_ports"), "{e}");
    }
    let e = rejected(&|c| c["cases"][1]["scene"]["materials"][0]["epsilon_r"] = json!(4.));
    assert!(e.message().contains("identical physical"), "{e}");
    let e = rejected(&|c| {
        let n = c["cases"][1]["resource"]["required_time_steps_per_forward"]
            .as_u64()
            .unwrap();
        c["cases"][1]["resource"]["required_time_steps_per_forward"] = json!(n + 1);
    });
    assert!(e.message().contains("identical grid"), "{e}");
    let e = rejected(&|c| {
        c["cases"][1]["scene"]["ports"][0]["representation"] =
            json!("single_mode_tangential_trace_v1")
    });
    assert!(e.message().contains("legacy current-profile"), "{e}");
    let e = rejected(&|c| c["settings"]["precision"] = json!("mixed"));
    assert!(e.message().contains("precision"), "{e}");
    let e = rejected(&|c| c["settings"]["memory_limit_bytes"] = json!(1.));
    assert!(e.message().contains("memory budget"), "{e}");
    let e = rejected(&|c| c["settings"]["cpu_threads"] = json!(57));
    assert!(e.message().contains("cpu_threads"), "{e}");
    let e = rejected(&|c| {
        for case in c["cases"].as_array_mut().unwrap() {
            case["finite_conductor"] = json!({"model": "surface"});
        }
    });
    assert!(e.message().contains("finite_conductor"), "{e}");
    let e = rejected(&|c| c["cases"][1]["scene"]["ports"][0]["id"] = json!("P1"));
    assert!(e.message().contains("identities must differ"), "{e}");
    // Cancellation before preparation returns no response.
    let cancel = || true;
    let control = Control {
        progress: None,
        cancel: Some(&cancel),
    };
    assert!(matches!(
        two_port::run(base, control),
        Err(TwoPortError::Cancelled(_))
    ));
}

#[test]
fn run_directory_is_create_exclusive_and_records_failures() {
    let f = fixture("through_line_f32");
    let root = std::env::temp_dir().join(format!(
        "metaclaw-two-port-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut compiled = f["compiled"].clone();
    compiled["settings"]["excitation_ports"] = json!(["P1"]);
    compiled["settings"]["output_dir"] = json!(root.join("run").to_string_lossy());
    let mut phases = Vec::new();
    let mut progress = |phase: &str, fraction: f64| phases.push((phase.to_string(), fraction));
    let control = Control {
        progress: Some(&mut progress),
        cancel: None,
    };
    let record = two_port::run_in_directory(&compiled, &root, control).unwrap();
    assert!(root.join("run/result.json").is_file() && root.join("run/P1.json").is_file());
    assert_eq!(
        record["artifacts"]["P1"],
        json!(root.join("run").join("P1.json"))
    );
    assert_eq!(phases.first().unwrap().0, "prepare");
    assert_eq!(phases.last().unwrap(), &("completed".to_string(), 1.));
    // A second run into the same directory is refused, not overwritten.
    assert!(matches!(
        two_port::run_in_directory(&compiled, &root, Control::default()),
        Err(TwoPortError::Io(_))
    ));
    // Escaping the root is refused before any directory is created.
    let mut escape = compiled.clone();
    escape["settings"]["output_dir"] = json!(root.join("..").join("escape").to_string_lossy());
    assert!(matches!(
        two_port::run_in_directory(&escape, &root, Control::default()),
        Err(TwoPortError::Rejected(_))
    ));
    // Cancellation between chunks writes failure.json and no result.
    let mut cancelled = compiled.clone();
    cancelled["settings"]["output_dir"] = json!(root.join("cancelled").to_string_lossy());
    let calls = std::cell::Cell::new(0);
    let cancel = || {
        calls.set(calls.get() + 1);
        calls.get() > 3
    };
    let control = Control {
        progress: None,
        cancel: Some(&cancel),
    };
    assert!(matches!(
        two_port::run_in_directory(&cancelled, &root, control),
        Err(TwoPortError::Cancelled(_))
    ));
    let failure: Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("cancelled/failure.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(failure["status"], "cancelled");
    assert!(!root.join("cancelled/result.json").exists());
    std::fs::remove_dir_all(&root).unwrap();
}
