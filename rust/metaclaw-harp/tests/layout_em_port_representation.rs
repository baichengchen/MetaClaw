//! Compile-only board checks and a 12³ lossless two-sheet executor fixture.
use metaclaw_harp::{
    layout_em::{self, Compiled},
    port,
    port_models::{LEGACY, UNIFORM_E},
    two_port::{
        self, Control, FieldCoefficients, MultiTerminal, MultiTerminalConfig, Problem, Real,
        Terminal, TerminalKind, TwoTerminal, TwoTerminalConfig,
    },
};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

#[cfg(feature = "canonical-cuda")]
#[path = "../src/two_port/cuda_owner.rs"]
mod cuda_owner;

fn line05() -> Value {
    serde_json::from_str::<Value>(include_str!("fixtures/viahfss/line05.json")).unwrap()["input"]
        .clone()
}

fn candidate05() -> Value {
    serde_json::from_str::<Value>(include_str!("fixtures/viahfss/candidate05.json")).unwrap()["input"]
        .clone()
}

fn compile(input: &Value) -> Compiled {
    let frequencies: Vec<_> = input["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    layout_em::compile(input, 1., &frequencies).unwrap()
}

#[test]
#[ignore = "requires the retained phase 2 lowering records; run explicitly without the GPU test"]
fn p1_legacy_and_absent_match_phase2_bytes() {
    let baseline = std::env::var_os("VIAHFSS_PORT_BASELINE").unwrap();
    for (name, source) in [("line05", line05()), ("candidate05", candidate05())] {
        for variant in ["absent", "v1", "v2", "v2-graded"] {
            let mut input = source.clone();
            if variant == "v1" {
                input["settings"]["edge_correction"] = json!("singular_hodge_v1");
            } else if variant.starts_with("v2") {
                input["settings"]["edge_correction"] = json!("singular_hodge_v2");
            }
            if variant == "v2-graded" {
                input["settings"]["z_layer_grading"] = json!("copper_quarter_v1");
            }
            let path = std::path::Path::new(&baseline).join(format!("{name}-{variant}.json"));
            let expected = std::fs::read(path).unwrap();
            for setting in [None, Some(LEGACY)] {
                if let Some(setting) = setting {
                    input["settings"]["port_representation"] = json!(setting);
                }
                let built = compile(&input);
                let actual =
                    serde_json::to_vec(&json!({"native":built.native,"mesh":built.mesh})).unwrap();
                assert!(actual == expected, "{name}, {variant}, {setting:?} changed");
            }
        }
    }
}

#[test]
fn p2_line05_lowers_and_compiles_both_corrected_modes() {
    let mut input = line05();
    input["settings"]["edge_correction"] = json!("singular_hodge_v2");
    let original = compile(&input);
    input["settings"]["port_representation"] = json!(UNIFORM_E);
    let built = compile(&input);
    assert_eq!(built.mesh["port_representation"], UNIFORM_E);
    assert_eq!(
        built.native["compiler_version"],
        "metaclaw-layout-em-planar-pec/5"
    );
    assert_eq!(
        built.mesh["conductor_edges"],
        original.mesh["conductor_edges"]
    );
    for (current, old) in built.native["cases"]
        .as_array()
        .unwrap()
        .iter()
        .zip(original.native["cases"].as_array().unwrap())
    {
        let port = &current["scene"]["ports"][0];
        assert_eq!(port["representation"], UNIFORM_E);
        for key in ["sheet_bounds_m", "integration_line_m"] {
            assert_eq!(port[key], old["scene"]["ports"][0][key]);
        }
        assert_eq!(current["resource"], old["resource"]);
    }
    let problem = two_port::construct(&two_port::admit(&built.native).unwrap()).unwrap();
    for terminal in &problem.ports {
        let TerminalKind::Uniform { u, metric } = &terminal.kind else {
            panic!("missing uniform mode")
        };
        let normalization: f64 = terminal.g.iter().zip(u).map(|(g, u)| g * u).sum();
        println!(
            "{}: support={}, g.u={normalization:.17}, metric={metric}",
            terminal.id,
            u.len()
        );
        assert!((normalization - 1.).abs() <= 2e-12);
        assert!(metric.is_finite() && *metric > 0.);
    }
}

fn tiny_request() -> Value {
    // Exactly uniform Yee widths keep the per-step relative check meaningful
    // even when the sheet voltage crosses very close to zero.
    let axis: Vec<_> = (0..=12).map(|i| f64::from(i) / 1024.).collect();
    let z = |i| axis[i];
    let frequencies = [8e9, 12e9, 16e9];
    let targets: Vec<_> = frequencies.into_iter().enumerate()
        .map(|(i, f)| json!({"id":format!("f{i}"),"start_hz":f,"stop_hz":f,"max_s11_db":-1.,"weight":1.}))
        .collect();
    let conductor = |id, level| {
        json!({"id":id,"kind":"sheet","role":"fixed",
        "bounds_m":[z(2),z(10),z(3),z(9),z(level),z(level)]})
    };
    let scene = json!({
        "schema":"metaclaw.antenna-scene/1","id":"uniform_fixture","revision":0,
        "name":"Lossless two-sheet terminal fixture","units":"m",
        "provenance":{"source_schema":layout_em::BOARD_INPUT_SCHEMA,"layout_input_schema":layout_em::STACK_INPUT_SCHEMA},
        "materials":[{"id":"vacuum","epsilon_r":1.,"mu_r":1.,
            "loss":{"kind":"conductivity","sigma_s_m":0.}}],
        "dielectrics":[{"id":"vacuum_box","material_id":"vacuum",
            "bounds_m":[z(2),z(10),z(2),z(10),z(2),z(10)]}],
        "conductors":[conductor("top",9),conductor("bottom",3)],"initial_conductor_ids":[],
        "frequencies_hz":frequencies,"targets":targets,
        "mesh":{"axes_m":{"x":axis,"y":axis,"z":axis},"pml_cells":1},
        "boundary":{"type":"faces","padding_m":0.001,"faces":{
            "x_low":"pec","x_high":"pec","y_low":"pec","y_high":"pec","z_low":"pec","z_high":"pec"}}
    });
    let cases: Vec<_> = [4, 8].into_iter().enumerate().map(|(i, plane)| {
        let mut view = scene.clone();
        let x = z(plane);
        view["ports"] = json!([{"id":format!("P{}",i+1),"type":"lumped","reference_ohm":50.,
            "positive_conductor_ids":["top"],"negative_conductor_ids":["bottom"],
            "sheet_bounds_m":[x,x,z(4),z(8),z(3),z(9)],"integration_line_m":[[x,z(6),z(9)],[x,z(6),z(3)]],
            "deembed_m":0.,"representation":UNIFORM_E}]);
        json!({"scene":view,"candidate":{"id":"drawn","conductor_ids":[]},
            "settings":{"source_frequency_hz":12e9,"source_width_hz":8e9,"source_amplitude":1.},
            "resource":{"dt_seconds":1e-12,"required_time_steps_per_forward":768}})
    }).collect();
    json!({"cases":cases,"design_revision":"uniform_fixture:0",
        "compiler_version":"metaclaw-layout-em-planar-pec/5","frequencies_hz":frequencies,
        "settings":{"device":"cpu","mode":"direct","precision":"float64","cpu_threads":1,
            "chunk_steps":64,"max_wall_s":120.,"memory_limit_bytes":536870912,"output_dir":"uniform-port-fixture"}})
}

fn invariant(problem: &Problem, c: &FieldCoefficients<'_, f64>, e: &[f64], h: &[f64]) -> f64 {
    // The lossless staggered Yee invariant uses the two adjacent H clocks.
    let electric = e.iter().map(|x| x * x).sum::<f64>();
    let magnetic = h
        .iter()
        .enumerate()
        .map(|(i, &old)| {
            let (next, _) =
                <f64 as Real>::h_cell(i, &problem.mesh.layout, problem.dt, c, e, old, [0.; 2]);
            old * next
        })
        .sum::<f64>();
    (electric + magnetic) / 2.
}

#[test]
fn p3_uniform_fields_and_energy_on_each_tiny_step() {
    let request = tiny_request();
    let problem = two_port::construct(&two_port::admit(&request).unwrap()).unwrap();
    assert!(problem.mesh.layout.v[..3].iter().all(|&n| n <= 16));
    assert_eq!(problem.layers, [[0; 2]; 3]);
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
    let terminals: Vec<_> = problem
        .ports
        .iter()
        .map(|p| Terminal {
            indices: &p.indices,
            g: &p.g,
        })
        .collect();
    let modes = problem.uniform_terminals();
    let config = MultiTerminalConfig {
        layout: problem.mesh.layout,
        coefficients,
        dt: problem.dt,
        pulse: &problem.pulses[0],
        terminals: &terminals,
        resistances: &problem.reference_ohms,
        driven: 0,
        threads: 1,
    };
    let mut many = MultiTerminal::new_with_modes(config, &modes).unwrap();
    let mut pair = TwoTerminal::new_with_modes(
        TwoTerminalConfig {
            layout: config.layout,
            coefficients,
            dt: config.dt,
            pulse: config.pulse,
            resistance: config.resistances[0],
            driven: terminals[0],
            passive: terminals[1],
            threads: 1,
        },
        &modes,
    )
    .unwrap();
    let mut old = vec![0.; config.layout.count(true)];
    let mut legacy = MultiTerminal::new(config).unwrap();
    let (mut source_work, mut dissipation, mut work_scale) = (0., 0., 0.);
    let (mut field_error, mut energy_error, mut reduction_error): (f64, f64, f64) = (0., 0., 0.);
    let (mut uniform_wall, mut legacy_wall) = (Duration::ZERO, Duration::ZERO);
    for step in 0..problem.steps {
        old.copy_from_slice(many.electric());
        let start = Instant::now();
        many.advance(1).unwrap();
        uniform_wall += start.elapsed();
        let start = Instant::now();
        legacy.advance(1).unwrap();
        legacy_wall += start.elapsed();
        pair.advance(1).unwrap();
        assert_eq!(many.electric(), pair.electric());
        assert_eq!(
            many.states(),
            &[*pair.driven_state(), *pair.passive_state()]
        );
        for (i, terminal) in terminals.iter().enumerate() {
            let fields: Vec<_> = terminal
                .indices
                .iter()
                .map(|&e| many.electric()[e] * coefficients.ie[e])
                .collect();
            let scale = fields
                .iter()
                .fold(0_f64, |a, v| a.max(v.abs()))
                .max(f64::MIN_POSITIVE);
            for &v in &fields {
                field_error = field_error.max((v - fields[0]).abs() / scale);
            }
            let state = many.states()[i];
            let [v, current, source] = [state[1], state[2], state[3]];
            let supplied = problem.dt * source * current;
            source_work += supplied;
            work_scale += supplied.abs();
            dissipation += problem.dt * problem.reference_ohms[i] * current * current;

            // Replay the device's lane assignment and binary tree on the
            // same free-E inputs; P5 executes the actual device kernels.
            let mut partial = [0.; 256];
            for (j, &edge) in terminal.indices.iter().enumerate() {
                let (free, _) = <f64 as Real>::e_cell(
                    edge,
                    &config.layout,
                    &coefficients,
                    many.magnetic(),
                    old[edge],
                    [0.; 2],
                );
                partial[j % 256] +=
                    port::uniform_term_f64(modes[i].u[j], old[edge], free, coefficients.cb[edge]);
            }
            let replay_v = port::uniform_voltage(
                source,
                config.resistances[i],
                port::reduce_256(&mut partial),
                modes[i].metric,
            );
            reduction_error = reduction_error.max((replay_v - v).abs());
        }
        let field = invariant(&problem, &coefficients, many.electric(), many.magnetic());
        let residual =
            (field + dissipation - source_work).abs() / work_scale.max(f64::MIN_POSITIVE);
        energy_error = energy_error.max(residual);
        assert!(
            field_error <= 1e-12,
            "step {step}: physical E error {field_error}"
        );
        assert!(
            energy_error <= 1e-10,
            "step {step}: energy balance error {energy_error}"
        );
    }
    assert!(source_work > 0. && dissipation > 0.);
    println!(
        "P3 max relative E error {field_error:e}, max relative energy error {energy_error:e}, CUDA256 replay |dV| {reduction_error:e} V"
    );
    println!(
        "P3 shared-host CPU {steps} steps, uniform {uniform_ns:.1} ns/step, legacy {legacy_ns:.1} ns/step",
        steps = problem.steps,
        uniform_ns = uniform_wall.as_secs_f64() * 1e9 / problem.steps as f64,
        legacy_ns = legacy_wall.as_secs_f64() * 1e9 / problem.steps as f64
    );
    assert!(reduction_error <= 1e-12);
}

#[test]
fn p4_tiny_cpu_scattering_is_reciprocal() {
    let result = two_port::run(&tiny_request(), Control::default()).unwrap();
    let scattering = result.scattering.unwrap();
    let mut maximum = 0_f64;
    let mut coupling = 0_f64;
    for matrix in &scattering.s {
        let (s12, s21) = (matrix[0][1], matrix[1][0]);
        maximum = maximum.max((s12.re - s21.re).hypot(s12.im - s21.im));
        coupling = coupling.max(s21.re.hypot(s21.im));
    }
    println!("P4 max |S21-S12| {maximum:e}, max |S21| {coupling:e}");
    assert!(maximum <= 1e-9 && coupling > 1e-4);
}

#[cfg(feature = "canonical-cuda")]
#[test]
#[ignore = "GPU qualification is coordinator-owned; pass the rebuilt PTX and an admitted CUDA ordinal"]
fn p5_tiny_cuda_fp64_matches_cpu() {
    cuda_owner::register().unwrap();
    let mut request = tiny_request();
    let cpu = two_port::run(&request, Control::default())
        .unwrap()
        .scattering
        .unwrap();
    let device =
        std::env::var("VIAHFSS_P5_DEVICE").expect("explicitly select the admitted CUDA device");
    assert!(device.starts_with("cuda:"));
    request["settings"]["device"] = json!(device);
    request["settings"]["device_memory_limit_bytes"] = json!(4_u64 * 1024 * 1024 * 1024);
    let gpu = two_port::run(&request, Control::default())
        .unwrap()
        .scattering
        .unwrap();
    let max = cpu
        .s
        .iter()
        .flatten()
        .flatten()
        .zip(gpu.s.iter().flatten().flatten())
        .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
        .fold(0., f64::max);
    println!("P5 FP64 CUDA versus CPU max complex scattering difference {max:e}");
    assert_eq!(cpu.s.len(), gpu.s.len());
    assert!(max <= 1e-10);
}

#[test]
fn p6_mixed_nonboard_and_partial_lines_are_refused() {
    let mut input = line05();
    input["settings"]["port_representation"] = json!("unknown");
    assert!(
        layout_em::compile(&input, 1., &[20e9])
            .err()
            .unwrap()
            .contains("settings.port_representation")
    );
    let mut mixed = tiny_request();
    mixed["cases"][1]["scene"]["ports"][0]["representation"] = json!(LEGACY);
    assert!(
        two_port::admit(&mixed)
            .err()
            .unwrap()
            .message()
            .contains("same port representation")
    );
    let mut nonboard = tiny_request();
    for case in nonboard["cases"].as_array_mut().unwrap() {
        case["scene"]["provenance"] = json!({});
    }
    assert!(two_port::admit(&nonboard).is_err());
    let mut partial = tiny_request();
    partial["cases"][0]["scene"]["ports"][0]["integration_line_m"][1][2] = json!(4. / 1024.);
    assert!(two_port::construct(&two_port::admit(&partial).unwrap()).is_err());
}
