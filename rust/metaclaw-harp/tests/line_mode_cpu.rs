//! CPU line-mode port (HARP-044): the per-step observer of the CPU executor.
//!
//! The ordinary tests run a few hundred steps on a ~6 mm fixture; they prove
//! the observer's arithmetic, clock and refusals, not convergence. The one
//! complete CPU solve is `#[ignore]`: it is a first-principles reference on a
//! tiny line, never a board gate (board solves stay on the GPU worker).
use metaclaw_harp::Error;
use metaclaw_harp::layout_em;
use metaclaw_harp::two_port::{
    self, FieldCoefficients, MultiTerminal, MultiTerminalConfig, Terminal,
};
use serde_json::{Value, json};

/// A straight 1 mm microstrip, 6 mm long, with a line-mode plane at each end.
fn line_board(duration_ns: f64) -> Value {
    json!({
        "schema":"metahz.layout-em-input/2", "project_id":"line_mode_cpu", "project_revision":0,
        "conductor_model":"pec",
        "polygons":[
            {"id":"line","layer":"signal","holes_mm":[],"points_mm":[[0.,-0.5],[6.,-0.5],[6.,0.5],[0.,0.5]]},
            {"id":"ground","layer":"ground","holes_mm":[],"points_mm":[[-0.25,-1.],[6.25,-1.],[6.25,1.],[-0.25,1.]]}
        ],
        "substrate":{"epsilon_r":3.8,"loss_tangent":0.,"thickness_mm":0.5,"bounds_mm":[-0.5,6.5,-1.5,1.5]},
        "vias":[],
        "ports":[
            {"id":"P1","kind":"edge_gap","polygon_id":"line","at_mm":[0.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.,"line_mode":{"plane_offset_mm":1.5,"probe_spacing_mm":0.5}},
            {"id":"P2","kind":"edge_gap","polygon_id":"line","at_mm":[6.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.,"line_mode":{"plane_offset_mm":1.5,"probe_spacing_mm":0.5}}
        ],
        "frequencies_hz":[8e9,10e9,12e9],
        "settings":{"device":"cuda:0","max_cell_mm":0.25,"duration_ns":duration_ns,"air_padding_mm":0.5,"pml_cells":4,"cpu_threads":1,"max_wall_s":600.,"memory_limit_mb":1024}
    })
}

/// The layout compiler admits line-mode ports for a CUDA device only. The CPU
/// reference route is explicit: compile, then name the CPU device on the
/// compiled request. Nothing falls back to it.
fn cpu_native(duration_ns: f64) -> Value {
    let source = line_board(duration_ns);
    let frequencies: Vec<f64> = source["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_f64().unwrap())
        .collect();
    let mut native = layout_em::compile(&source, 1., &frequencies)
        .unwrap()
        .native;
    assert_eq!(native["line_mode_probes"].as_array().unwrap().len(), 2);
    native["settings"]["device"] = json!("cpu");
    native
}

/// Bind `$config` to a single-thread FP64 executor configuration driving P1.
macro_rules! executor_config {
    ($problem:expr, $config:ident) => {
        let owned = $problem.coefficients::<f64>();
        let coefficients = FieldCoefficients {
            widths: &owned.widths,
            sh: &owned.sh,
            ie: &owned.ie,
            ca: &owned.ca,
            cb: &owned.cb,
            profiles: &owned.profiles,
            pec: &$problem.mesh.pec,
        };
        let terminals: Vec<_> = $problem
            .ports
            .iter()
            .map(|p| Terminal {
                indices: &p.indices,
                g: &p.g,
            })
            .collect();
        let $config = MultiTerminalConfig {
            layout: $problem.mesh.layout,
            coefficients,
            dt: $problem.dt,
            pulse: &$problem.pulses[0],
            terminals: &terminals,
            resistances: &$problem.reference_ohms,
            driven: 0,
            threads: 1,
        };
    };
}

#[test]
fn layout_compiler_still_refuses_line_mode_on_the_cpu_device() {
    let mut source = line_board(0.1);
    for device in [Some("cpu"), None] {
        match device {
            Some(name) => source["settings"]["device"] = json!(name),
            None => {
                source["settings"].as_object_mut().unwrap().remove("device");
            }
        }
        let error = layout_em::compile(&source, 1., &[10e9]).err().unwrap();
        assert!(error.contains("no CPU fallback"), "{error}");
    }
}

/// The CPU reference runs only when the compiled request names `cpu` itself:
/// a request whose device is absent (the two-port default) is refused.
#[test]
fn native_admission_refuses_line_mode_without_an_explicit_cpu_device() {
    let mut native = cpu_native(0.1);
    assert!(two_port::admit(&native).is_ok());
    native["settings"].as_object_mut().unwrap().remove("device");
    let error = two_port::admit(&native).err().unwrap();
    assert!(
        format!("{error:?}").contains("explicit device \\\"cpu\\\"; no CPU fallback"),
        "{error:?}"
    );
}

#[test]
fn cpu_observer_records_exact_rows_and_leaves_the_trajectory_unchanged() {
    let native = cpu_native(0.1);
    let admitted = two_port::admit(&native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    let channels = layout_em::mode::channels(&native, &problem.mesh).unwrap();
    assert_eq!(channels.len(), 18, "3 voltages and 6 H loops per plane");
    let modes = problem.uniform_terminals();
    executor_config!(problem, config);
    let mut plain = MultiTerminal::new_with_modes(config, &modes).unwrap();
    let mut observed = MultiTerminal::new_with_modes(config, &modes).unwrap();
    assert!(plain.line_probe_history().is_none());
    assert!(plain.take_line_probe_history().is_none());
    observed.prepare_line_probes(&channels).unwrap();
    assert_eq!(observed.line_probe_history().unwrap().len(), 0);
    for step in 0..problem.steps {
        plain.advance(1).unwrap();
        observed.advance(1).unwrap();
        // The observer reads fields; it never writes them.
        assert_eq!(
            plain.history()[step],
            observed.history()[step],
            "step {step}"
        );
        let rows = observed.line_probe_history().unwrap();
        assert_eq!(rows.len(), step + 1);
        // E after the terminal update of this step, H of this step's half
        // step: exactly the fields the executor holds now.
        for (channel, value) in channels.iter().zip(&rows[step]) {
            let expected = channel
                .iter()
                .map(|&(electric, index, weight)| {
                    weight
                        * if electric {
                            observed.electric()[index]
                        } else {
                            observed.magnetic()[index]
                        }
                })
                .sum::<f64>();
            assert_eq!(value.to_bits(), expected.to_bits(), "step {step}");
        }
    }
    assert_eq!(plain.electric(), observed.electric());
    assert_eq!(plain.magnetic(), observed.magnetic());
    let rows = observed.take_line_probe_history().unwrap();
    assert_eq!(rows.len(), problem.steps);
    assert!(rows.iter().all(|row| row.len() == 18));
    assert!(rows.iter().flatten().all(|value| value.is_finite()));
    // Causality of the Yee stencil: the far plane is many cells from the
    // driven gap, so its first sample is exactly zero.
    assert!(rows[0][9..].iter().all(|value| *value == 0.));
    // The driven plane is 1 mm from the gap and does see the launch.
    assert!(
        rows.iter().any(|row| row[..3].iter().any(|v| *v != 0.)),
        "the driven-side voltage sections never left zero"
    );
    // Taking the history leaves the observer registered and empty.
    assert_eq!(observed.line_probe_history().unwrap().len(), 0);
}

#[test]
fn cpu_observer_refuses_malformed_or_late_rosters() {
    let native = cpu_native(0.1);
    let admitted = two_port::admit(&native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    let channels = layout_em::mode::channels(&native, &problem.mesh).unwrap();
    let modes = problem.uniform_terminals();
    let (ne, nh) = (
        problem.mesh.layout.count(true),
        problem.mesh.layout.count(false),
    );
    executor_config!(problem, config);
    let fresh = || MultiTerminal::new_with_modes(config, &modes).unwrap();
    type Channels = Vec<Vec<(bool, usize, f64)>>;
    let cases: Vec<(&str, Channels, Error)> = vec![
        ("empty roster", vec![], Error::Shape),
        (
            "empty channel",
            vec![vec![(true, 0, 1.)], vec![]],
            Error::Shape,
        ),
        (
            "E and H in one integral",
            vec![vec![(true, 0, 1.), (false, 0, 1.)]],
            Error::UnsupportedCombination,
        ),
        (
            "E index past the field",
            vec![vec![(true, ne, 1.)]],
            Error::InvalidIndex,
        ),
        (
            "H index past the field",
            vec![vec![(false, nh, 1.)]],
            Error::InvalidIndex,
        ),
        (
            "NaN weight",
            vec![vec![(true, 0, f64::NAN)]],
            Error::NonFinite,
        ),
        (
            "infinite weight",
            vec![vec![(false, 0, f64::INFINITY)]],
            Error::NonFinite,
        ),
    ];
    for (name, roster, expected) in cases {
        let mut executor = fresh();
        assert_eq!(
            executor.prepare_line_probes(&roster),
            Err(expected),
            "{name}"
        );
        // A refused roster registers nothing and records nothing.
        assert!(executor.line_probe_history().is_none(), "{name}");
        executor.advance(1).unwrap();
        assert!(executor.line_probe_history().is_none(), "{name}");
    }
    let mut twice = fresh();
    twice.prepare_line_probes(&channels).unwrap();
    assert_eq!(
        twice.prepare_line_probes(&channels),
        Err(Error::InvalidClock)
    );
    let mut late = fresh();
    late.advance(1).unwrap();
    assert_eq!(
        late.prepare_line_probes(&channels),
        Err(Error::InvalidClock)
    );
    assert!(late.line_probe_history().is_none());
}

#[test]
fn degenerate_port_geometry_refuses_before_any_solve() {
    let frequencies = [10e9];
    let refuse = |edit: &dyn Fn(&mut Value)| {
        let mut source = line_board(0.1);
        edit(&mut source);
        layout_em::compile(&source, 1., &frequencies).err()
    };
    // Plane offset not beyond the probe spacing: the first section would sit
    // on or behind the launch.
    assert!(
        refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["plane_offset_mm"] = json!(0.5))
            .is_some()
    );
    // Zero, negative, nonnumeric and unknown declarations.
    assert!(
        refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["probe_spacing_mm"] = json!(0.))
            .is_some()
    );
    assert!(
        refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["plane_offset_mm"] = json!(-1.5))
            .is_some()
    );
    assert!(
        refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["probe_spacing_mm"] = json!("0.5"))
            .is_some()
    );
    assert!(refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["mode"] = json!("tem")).is_some());
    // The three sections and their margin run off the 6 mm trace.
    assert!(
        refuse(&|s: &mut Value| s["ports"][0]["line_mode"]["plane_offset_mm"] = json!(7.))
            .is_some()
    );
    // A width step inside the sampled run is not one uniform line.
    assert!(
        refuse(&|s: &mut Value| {
            s["polygons"].as_array_mut().unwrap().push(json!(
                {"id":"stub","layer":"signal","holes_mm":[],"points_mm":[[1.,0.5],[1.5,0.5],[1.5,0.9],[1.,0.9]]}
            ))
        })
        .is_some()
    );
    // No reference copper under the sampled run.
    assert!(
        refuse(&|s: &mut Value| {
            s["polygons"][1]["points_mm"] = json!([[3., -1.], [6.25, -1.], [6.25, 1.], [3., 1.]])
        })
        .is_some()
    );
    // A compiled plan whose section is not an authored Yee plane refuses in
    // the probe compiler instead of snapping to a neighbouring cell.
    let mut native = cpu_native(0.1);
    native["line_mode_probes"][0]["probe_spacing_mm"] = json!(0.4999);
    let admitted = two_port::admit(&native).unwrap();
    let problem = two_port::construct(&admitted).unwrap();
    let error = layout_em::mode::channels(&native, &problem.mesh)
        .err()
        .unwrap();
    assert!(error.contains("authored Yee plane"), "{error}");
    // The CPU run refuses the same request instead of ignoring its observer.
    let error = two_port::run(&native, two_port::Control::default())
        .err()
        .unwrap();
    assert!(error.to_string().contains("authored Yee plane"), "{error}");
}

fn magnitude(z: metaclaw_harp::observe::Complex64) -> f64 {
    z.re.hypot(z.im)
}

/// First-principles CPU reference on the 6 mm line. Not run by default: its
/// limits below are stated before any run and have not been measured yet.
/// Run it once, single file, and record every number it prints:
/// `cargo test -p metaclaw-harp --test line_mode_cpu -- --ignored --nocapture`
#[test]
#[ignore = "complete CPU FDTD reference solve (minutes); thresholds unmeasured until its first run"]
fn cpu_line_mode_port_refers_a_uniform_line_to_its_own_mode() {
    let native = cpu_native(1.5);
    let run = two_port::run(&native, two_port::Control::default()).unwrap();
    for excitation in &run.excitations {
        let rows = excitation.line_mode_history.as_ref().expect("CPU history");
        assert_eq!(rows.len(), run.steps);
        assert!(excitation.line_mode_spectra.is_none(), "device DFT on CPU");
    }
    let (s, conditions, basis) = layout_em::mode::extract(&native, &run, 1.).unwrap();
    let (short, _, _) = layout_em::mode::extract(&native, &run, 0.75).unwrap();
    let quasi_static = |f: f64| std::f64::consts::TAU * f * (2.4f64).sqrt() / 299_792_458.;
    for (f, frequency) in run.frequencies.iter().enumerate() {
        let (s11, s12, s21, s22) = (s[f][0][0], s[f][0][1], s[f][1][0], s[f][1][1]);
        println!(
            "f={frequency:e} S11={s11:?} S21={s21:?} S12={s12:?} S22={s22:?} cond={}",
            conditions[f]
        );
        // Mode normalisation: a uniform line referred to its own mode is
        // matched, and the lumped launch drops out.
        assert!(magnitude(s11) <= 0.1 && magnitude(s22) <= 0.1);
        assert!((magnitude(s21) - 1.).abs() <= 0.1);
        // Reciprocity and symmetry of the mirror-symmetric fixture.
        assert!((s12.re - s21.re).hypot(s12.im - s21.im) <= 0.02);
        assert!((s11.re - s22.re).hypot(s11.im - s22.im) <= 0.05);
        // Passivity: the largest singular value of a 2x2 S, from S^H S.
        let a = magnitude(s11).powi(2) + magnitude(s21).powi(2);
        let d = magnitude(s12).powi(2) + magnitude(s22).powi(2);
        let b = ((s11.re * s12.re + s11.im * s12.im) + (s21.re * s22.re + s21.im * s22.im))
            .hypot((s11.re * s12.im - s11.im * s12.re) + (s21.re * s22.im - s21.im * s22.re));
        let sigma = ((a + d) / 2. + (((a - d) / 2.).powi(2) + b * b).sqrt()).sqrt();
        println!("  sigma_max={sigma}");
        assert!(sigma <= 1.02, "sigma_max={sigma}");
        // Observation-window stability of the mixed-basis S.
        for i in 0..2 {
            for j in 0..2 {
                let delta =
                    (s[f][i][j].re - short[f][i][j].re).hypot(s[f][i][j].im - short[f][i][j].im);
                assert!(delta <= 0.02, "window delta {delta} at S{}{}", i + 1, j + 1);
            }
        }
        for port in 0..2 {
            let gamma = &basis[port]["gamma_per_m"][f];
            let zc = &basis[port]["zc_ohm"][f];
            println!("  P{} gamma={gamma} zc={zc}", port + 1);
            assert_eq!(basis[port]["kind"], "line_mode");
            // Voltage/current extraction: a 1 mm trace on 0.5 mm of
            // epsilon 3.8 is a 40-60 ohm line with a nearly real impedance.
            let (re, im) = (zc["re"].as_f64().unwrap(), zc["im"].as_f64().unwrap());
            assert!((30. ..=80.).contains(&re) && im.abs() <= 0.1 * re);
            let beta = gamma["im"].as_f64().unwrap();
            let expected = quasi_static(*frequency);
            assert!(
                (beta / expected - 1.).abs() <= 0.25,
                "beta={beta}, hint={expected}"
            );
        }
        // G5 of the frozen gate: the two ends measure the same line.
        let delta = (basis[0]["gamma_per_m"][f]["re"].as_f64().unwrap()
            - basis[1]["gamma_per_m"][f]["re"].as_f64().unwrap())
        .hypot(
            basis[0]["gamma_per_m"][f]["im"].as_f64().unwrap()
                - basis[1]["gamma_per_m"][f]["im"].as_f64().unwrap(),
        );
        println!("  |delta gamma| * 3 mm = {}", delta * 3e-3);
        assert!(delta * 3e-3 <= 0.02);
    }
}
