//! Actual two-device cross-coupled LC oscillator; no prescribed RF forcing.
//! Numerical evidence remains distinct from model-domain/native qualification.
use metaclaw_circuit::{
    DaeModel, Result,
    devices::vbic::IhpRecipe,
    job::{self, Analysis, AutonomousRfRequest, PeriodicOutput},
    linear,
    network::{Element, Network, ScaledModel},
    numerics::NewtonOptions,
    periodic::{self, IntegrationMethod, ShootingOptions},
};
use serde_json::json;
use std::{fs, io::Write, path::Path, time::Instant};

fn write(
    path: &Path,
    value: &impl serde::Serialize,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut file = std::io::BufWriter::new(fs::File::create(path)?);
    serde_json::to_writer(&mut file, value)?;
    file.flush()?;
    Ok(())
}
fn run() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(2..=3).contains(&args.len())
        || args
            .get(2)
            .is_some_and(|v| v != "--tail" && v != "--tail-damped")
    {
        return Err(
            "usage: vbic-autonomous-closure NEW_DIRECTORY TANK_LOSS_OHMS [--tail|--tail-damped]"
                .into(),
        );
    }
    let tail = args.len() == 3;
    let damped = args.get(2).is_some_and(|v| v == "--tail-damped");
    let root = Path::new(&args[0]);
    fs::create_dir(root)?;
    let resistance: f64 = args[1].parse()?;
    if !resistance.is_finite() || !(1.0..=1000.0).contains(&resistance) {
        return Err("prospective oscillator tank loss1..1000Ohm".into());
    }
    let parameters = IhpRecipe::default().resolve()?;
    let mut network = Network {
        node_count: 8,
        elements: Vec::new(),
    };
    for terminals in [
        [Some(0), Some(2), Some(4), None],
        [Some(1), Some(3), Some(if tail { 4 } else { 5 }), None],
    ] {
        network.elements.push(Element::Vbic {
            terminals,
            parameters: Box::new(parameters.clone()),
            ambient_temperature_k: 300.15,
        });
    }
    for (a, b, farads) in [
        (1, Some(2), 2e-12),
        (0, Some(3), 2e-12),
        (0, None, 1e-12),
        (1, None, 1e-12),
    ] {
        network.elements.push(Element::Capacitor {
            positive: Some(a),
            negative: b,
            farads,
        });
    }
    for (a, b, henries, series_ohms) in [
        (6, 0, 1e-8, 0.3),
        (6, 1, 1e-8, 0.3),
        (7, 2, 1e-7, 0.001),
        (7, 3, 1e-7, 0.001),
    ] {
        network.elements.push(Element::Inductor {
            positive: Some(a),
            negative: Some(b),
            henries,
            series_ohms,
        });
    }
    if tail {
        network.elements.push(Element::Resistor {
            positive: Some(4),
            negative: Some(5),
            ohms: 250.,
        });
        network.elements.push(Element::Resistor {
            positive: Some(0),
            negative: Some(1),
            ohms: resistance,
        });
        if damped {
            for node in [0, 1] {
                network.elements.push(Element::Resistor {
                    positive: Some(node),
                    negative: Some(6),
                    ohms: 200.,
                });
            }
        }
    } else {
        for (node, ohms) in [(4, 100.), (5, 100.), (0, resistance), (1, resistance)] {
            network.elements.push(Element::Resistor {
                positive: Some(node),
                negative: None,
                ohms,
            });
        }
    }
    let vcc_element = network.elements.len();
    network.elements.push(Element::VoltageSource {
        positive: Some(6),
        negative: None,
    });
    let vbb_element = network.elements.len();
    network.elements.push(Element::VoltageSource {
        positive: Some(7),
        negative: None,
    });
    let tail_element = tail.then_some(network.elements.len());
    if tail {
        network.elements.push(Element::VoltageSource {
            positive: Some(5),
            negative: None,
        });
    }
    network.validate()?;
    let n = network.dimension();
    let mut state_scales = vec![1.; n];
    let mut equation_scales = vec![0.001; n];
    for element in [0, 1] {
        let range = network.internal_state_range(element)?;
        state_scales[range.start + 7] = 0.003;
        state_scales[range.start + 8] = 0.003;
        state_scales[range.start + 9] = 10.;
    }
    for element in [6, 7, 8, 9, vcc_element, vbb_element]
        .into_iter()
        .chain(tail_element)
    {
        let row = network.branch_equation(element)?;
        state_scales[row] = 0.001;
        equation_scales[row] = 1.;
    }
    let mut dc_source = vec![0.; n];
    dc_source[network.branch_equation(vcc_element)?] = 1.2;
    dc_source[network.branch_equation(vbb_element)?] = 1.16;
    if let Some(element) = tail_element {
        dc_source[network.branch_equation(element)?] = -1.2;
    }
    let seed = network.initial_state(&[
        1.2,
        1.2,
        1.16,
        1.16,
        0.3,
        if tail { -1.2 } else { 0.3 },
        1.2,
        1.16,
    ])?;
    let model = ScaledModel {
        model: network.clone(),
        state_scales: state_scales.clone(),
        equation_scales: equation_scales.clone(),
    };
    let dc = model.scale_source(&dc_source)?;
    let dc_options = NewtonOptions {
        absolute_tolerance: 1e-12,
        relative_tolerance: 0.,
        max_iterations: 150,
        ..Default::default()
    };
    let point = linear::operating_point(
        &model,
        &dc,
        &seed
            .iter()
            .zip(&state_scales)
            .map(|(x, s)| x / s)
            .collect::<Vec<_>>(),
        &dc_options,
    )?;
    let mut options = ShootingOptions::with_scales(vec![1.; n]);
    options.time.method = IntegrationMethod::ConstrainedTrBdf2;
    options.time.maximum_steps = 32768;
    options.time.maximum_saved_values = 4_194_304;
    options.time.newton.absolute_tolerance = 1e-9;
    options.time.newton.relative_tolerance = 0.;
    options.time.newton.max_iterations = 60;
    options.newton.absolute_tolerance = 1e-9;
    options.newton.relative_tolerance = 0.;
    options.newton.max_iterations = 60;
    options.closure_tolerance = 1e-7;
    options.continuation_tolerance = 1e-6;
    // Symbolic independent output directions. A spanning forest removes only
    // redundant incidence vectors; every original charge equation is retained.
    let mut parent = (0..=n).collect::<Vec<_>>();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            x = parent[x];
        }
        x
    }
    let mut add_edge = |a: Option<usize>, b: Option<usize>| {
        let a = a.unwrap_or(n);
        let b = b.unwrap_or(n);
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
            let mut row = vec![0.; n];
            if a < n {
                row[a] += 1. / equation_scales[a];
            }
            if b < n {
                row[b] -= 1. / equation_scales[b];
            }
            options.time.charge_row_basis.push(row);
        }
    };
    for (element, terminals) in [
        (0, [Some(0), Some(2), Some(4), None]),
        (1, [Some(1), Some(3), Some(if tail { 4 } else { 5 }), None]),
    ] {
        let range = network.internal_state_range(element)?;
        let map = |local: usize| {
            if local < 4 {
                terminals[local]
            } else {
                Some(range.start + local - 4)
            }
        };
        for (a, b) in [
            (7, 8),
            (7, 5),
            (7, 4),
            (6, 9),
            (10, 9),
            (1, 2),
            (1, 0),
            (14, 3),
        ] {
            add_edge(map(a), map(b));
        }
    }
    for (a, b) in [(1, Some(2)), (0, Some(3)), (0, None), (1, None)] {
        add_edge(Some(a), b);
    }
    for element in [0, 1] {
        let range = network.internal_state_range(element)?;
        for row in [range.start + 7, range.start + 8, range.start + 9] {
            let mut direction = vec![0.; n];
            direction[row] = 1. / equation_scales[row];
            options.time.charge_row_basis.push(direction);
        }
    }
    for element in [6, 7, 8, 9] {
        let row = network.branch_equation(element)?;
        let mut direction = vec![0.; n];
        direction[row] = 1. / equation_scales[row];
        options.time.charge_row_basis.push(direction);
    }
    options.time.charge_rank = Some(options.time.charge_row_basis.len());
    write(
        &root.join("PLAN.json"),
        &json!({"circuit":"originalIHP Nx4 pair crosscoupled through2pF,1pF/10nH tanks,VBB1.16,VCC1.2,noRFsource","shared_emitter_tail":tail,"tail_bias":if tail {Some(json!({"rail_v":-1.2,"ohms":250.,"tank_loss":"differential resistor; zero symmetric DC loading"}))}else{None},"common_mode_collector_damping_ohms":if damped{Some(200.)}else{None},"tank_loss_ohms":resistance,"network":network,"state_scales":state_scales,"equation_scales":equation_scales,"dc_source":dc_source,"options":options,"dc_state":point.state,"pilot_steps":16384,"pilot_duration_s":80e-9,"state_refinement_gate":0.005,"period_refinement_gate":0.001,"physical_qualified":false}),
    )?;
    let mut initial = point.state.clone();
    initial[0] += 0.001;
    initial[1] -= 0.001;
    let forcing = |_: f64, out: &mut [f64]| -> Result<()> {
        out.copy_from_slice(&dc);
        Ok(())
    };
    let tic = Instant::now();
    let trajectory =
        periodic::transient(&model, &forcing, &initial, 0., 80e-9, 16384, &options.time)?;
    let values = trajectory
        .states
        .iter()
        .map(|x| x[0] - x[1])
        .collect::<Vec<_>>();
    let lo = values[values.len() / 2..]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let hi = values[values.len() / 2..]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let crossings = values
        .windows(2)
        .enumerate()
        .filter(|(i, v)| *i > values.len() / 2 && v[0] < 0. && v[1] >= 0.)
        .map(|(i, v)| ((i as f64 - v[0] / (v[1] - v[0])) * trajectory.step_s, i + 1))
        .collect::<Vec<_>>();
    write(
        &root.join("pilot-summary.json"),
        &json!({"wall_s":tic.elapsed().as_secs_f64(),"range_v":[lo,hi],"crossings":crossings,"maximum_step_residual":trajectory.maximum_step_equation_residual}),
    )?;
    write(&root.join("pilot-trajectory.json"), &trajectory)?;
    if hi - lo < 0.01 || crossings.len() < 3 {
        return Err("no resolved autonomous oscillation in frozen pilot".into());
    }
    let count = crossings.len();
    let period = crossings[count - 1].0 - crossings[count - 2].0;
    let physical_initial = model.physical_state(&trajectory.states[crossings[count - 1].1])?;
    let mut physical_options = options.clone();
    physical_options.state_scales = state_scales.clone();
    physical_options.time.state_scales = state_scales.clone();
    physical_options.time.equation_scales = equation_scales.clone();
    for row in &mut physical_options.time.charge_row_basis {
        for (x, s) in row.iter_mut().zip(&equation_scales) {
            *x *= s;
        }
    }
    let mut normal = vec![0.; n];
    normal[0] = 1.;
    normal[1] = -1.;
    let request = job::Request {
        schema: "metaclaw.circuit-request/1".into(),
        require_operating_limits: false,
        network,
        state_scales,
        equation_scales,
        em: None,
        analysis: Analysis::AutonomousRf {
            request: AutonomousRfRequest {
                dc_source,
                initial: physical_initial.clone(),
                initial_period_s: period,
                period_bounds_s: [0.25e-9, 2e-9],
                phase_reference: physical_initial,
                phase_normal: normal,
                steps_per_period: 128,
                options: physical_options,
                phase_noise: None,
                state_refinement_tolerance: 0.005,
                period_refinement_tolerance: 0.001,
                noise_refinement_tolerance: 0.005,
                require_model_limits: true,
                output: Some(PeriodicOutput {
                    state_indices: vec![0, 1, 2, 3, 4, 5],
                    maximum_saved_intervals: 512,
                }),
            },
        },
    };
    write(&root.join("autonomous-request.json"), &request)?;
    println!(
        "{}",
        json!({"pilot_wall_s":tic.elapsed().as_secs_f64(),"range_v":[lo,hi],"period_s":period,"request":root.join("autonomous-request.json")})
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
