//! Actual unchanged IHP amplifier: independent AFT/order and native RF readback.
use metaclaw_circuit::{
    DaeModel,
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    hb, linear,
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
};
use num_complex::Complex64;
use serde_json::json;
use std::{fs, path::PathBuf, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if !(2..=3).contains(&args.len()) {
        return Err(
            "usage: vbic-hb-closure NEW_OUTPUT_DIRECTORY NATIVE_K13_HB_FD.prn [FULL_STATE_DC.json]"
                .into(),
        );
    }
    let output = PathBuf::from(&args[0]);
    fs::create_dir(&output)?;
    let started = Instant::now();
    fs::write(
        output.join("plan.json"),
        serde_json::to_vec_pretty(
            &json!({"model":"original IHP npn13G2 Nx4 typical27C","vbb_v":1.16,"vcc_v":1.4,"emitter_ohms":100.,"source_ohms":50.,"load_ohms":50.,"carrier_hz":2e9,"source_open_peak_v":0.2,"orders":[9,9,19,19],"oversampling":[2,4,2,4],"native_order":13,"significant_floor_dbc":-60.,"magnitude_tolerance_db":0.1,"complex_relative_tolerance":0.01,"physical_qualified":false}),
        )?,
    )?;
    let recipe = IhpRecipe::default();
    let mut circuit = AmplifierCircuit::ihp_emitter_degenerated(&recipe, 1.16, 1.4, 100.)?;
    for port in [&circuit.source_port, &circuit.load_port] {
        circuit.network.elements.push(Element::Resistor {
            positive: Some(port.positive),
            negative: port.negative,
            ohms: 50.,
        });
    }
    let scaled = ScaledModel {
        model: circuit.network.clone(),
        state_scales: circuit.state_scales.clone(),
        equation_scales: circuit.equation_scales.clone(),
    };
    let options = NewtonOptions {
        absolute_tolerance: 1e-11,
        relative_tolerance: 0.,
        max_iterations: 100,
        ..Default::default()
    };
    let dc = scaled.scale_source(&circuit.dc_source)?;
    let initial = circuit
        .initial_state
        .iter()
        .zip(&scaled.state_scales)
        .map(|(v, s)| v / s)
        .collect::<Vec<_>>();
    let point = linear::operating_point(&scaled, &dc, &initial, &options)?;
    let options = hb::AcceleratedOptions {
        newton: options,
        ..Default::default()
    };
    let mut records = Vec::new();
    let mut previous: Option<(hb::Lattice, hb::Spectrum)> = None;
    for (order, oversampling) in [(9, 2), (9, 4), (19, 2), (19, 4)] {
        let lattice =
            hb::Lattice::new_accelerated(vec![2e9], vec![order], oversampling, &options.limits)?;
        let mut source =
            hb::Spectrum::zeros_accelerated(scaled.dimension(), &lattice, &options.limits)?;
        for (i, value) in dc.iter().enumerate() {
            source.set_accelerated(
                &lattice,
                &options.limits,
                i,
                &[0],
                hb::Fourier { re: *value, im: 0. },
            )?;
        }
        source.set_accelerated(
            &lattice,
            &options.limits,
            circuit.source_port.positive,
            &[1],
            hb::Fourier {
                re: 0.2 / (2. * 50.) / scaled.equation_scales[circuit.source_port.positive],
                im: 0.,
            },
        )?;
        let mut seed =
            hb::Spectrum::zeros_accelerated(scaled.dimension(), &lattice, &options.limits)?;
        if let Some((old, state)) = &previous {
            let modes = old.modes_accelerated(&options.limits)?;
            for (i, mode) in modes.iter().enumerate() {
                for row in 0..scaled.dimension() {
                    seed.set_accelerated(
                        &lattice,
                        &options.limits,
                        row,
                        mode,
                        state.coefficients[row * modes.len() + i],
                    )?;
                }
            }
        } else {
            for (i, value) in point.state.iter().enumerate() {
                seed.set_accelerated(
                    &lattice,
                    &options.limits,
                    i,
                    &[0],
                    hb::Fourier { re: *value, im: 0. },
                )?;
            }
        }
        let report = hb::solve_accelerated(&scaled, &lattice, &source, &options, Some(&seed))?;
        fs::write(
            output.join(format!("k{order}-os{oversampling}.json")),
            serde_json::to_vec_pretty(&json!({"lattice":lattice,"report":report}))?,
        )?;
        let state = report
            .solution
            .as_ref()
            .ok_or("actual amplifier HB failed; raw receipt retained")?
            .spectrum
            .clone();
        println!(
            "HB_STAGE {}",
            json!({"order":order,"oversampling":oversampling,"residual":report.solution.as_ref().unwrap().residual_norm,"wall_s":started.elapsed().as_secs_f64()})
        );
        records.push((lattice.clone(), state.clone()));
        previous = Some((lattice, state));
    }
    let get = |index: usize, row: usize, k: i32| -> Result<Complex64, Box<dyn std::error::Error>> {
        let (lattice, state) = &records[index];
        Ok(
            Complex64::from(state.get_accelerated(lattice, &options.limits, row, &[k])?)
                * scaled.state_scales[row],
        )
    };
    let mut refinement = Vec::new();
    let mut passed = true;
    for (a, b) in [(0, 1), (2, 3), (1, 3)] {
        let maximum = records[b].0.orders[0] as i32;
        let peak = (1..=maximum)
            .map(|k| get(b, 5, k).map(|v| v.norm()))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .fold(0f64, f64::max);
        let mut db = 0f64;
        let mut complex = 0f64;
        let mut count = 0;
        for k in 1..=maximum {
            let vb = get(b, 5, k)?;
            let va = if k <= records[a].0.orders[0] as i32 {
                get(a, 5, k)?
            } else {
                Complex64::default()
            };
            if va.norm().max(vb.norm()) < peak * 0.001 {
                continue;
            }
            count += 1;
            let delta = if va.norm() == 0. || vb.norm() == 0. {
                f64::MAX
            } else {
                20. * (va.norm() / vb.norm()).log10().abs()
            };
            db = db.max(delta);
            complex = complex.max((va - vb).norm() / va.norm().max(vb.norm()));
        }
        passed &= db <= 0.1 && complex <= 0.01;
        refinement.push(json!({"pair":[a,b],"significant_modes":count,"maximum_db":db,"maximum_complex_relative":complex}));
    }
    let text = fs::read_to_string(&args[1])?;
    let mut lines = text.lines();
    let columns = lines
        .next()
        .ok_or("native HB header absent")?
        .split_whitespace()
        .collect::<Vec<_>>();
    let index = |name: &str| {
        columns
            .iter()
            .position(|c| *c == name)
            .ok_or_else(|| format!("native column absent: {name}"))
    };
    let mut comparison = Vec::new();
    let mut native_max = 0f64;
    let n = scaled.model.internal_state_range(0)?;
    let trow = n.start + 9;
    let mut nodes = [
        ("V(B)", 0),
        ("V(E)", 6),
        ("V(C)", 1),
        ("V(OUT)", 5),
        ("V(NIN)", 2),
        ("I(VCC)", scaled.model.branch_equation(5)?),
        ("I(VBB)", scaled.model.branch_equation(6)?),
        ("V(XQ:T)", trow),
    ]
    .into_iter()
    .map(|(name, row)| (name.to_string(), row))
    .collect::<Vec<_>>();
    let mut dc_comparison = Vec::new();
    let native_tolerance = if args.len() == 3 { 0.001 } else { 0.01 };
    if args.len() == 3 {
        let binding: serde_json::Value = serde_json::from_slice(&fs::read(&args[2])?)?;
        let native_scales: Vec<f64> = serde_json::from_value(binding["state_scales"].clone())?;
        let names: Vec<String> = serde_json::from_value(binding["native_columns"].clone())?;
        let native_dc: Vec<f64> = serde_json::from_value(binding["state"].clone())?;
        if native_scales != scaled.state_scales
            || names.len() != scaled.dimension()
            || native_dc.len() != scaled.dimension()
        {
            return Err("native full-state binding dimension/scales".into());
        }
        let physical_dc = scaled.physical_state(&point.state)?;
        for (row, (rust, native)) in physical_dc.iter().zip(native_dc).enumerate() {
            let error = (rust - native).abs() / scaled.state_scales[row];
            passed &= error <= 1e-6;
            dc_comparison.push(json!({"row":row,"name":names[row],"rust":rust,"native":native,"scaled_absolute_error":error}));
        }
        nodes = names
            .into_iter()
            .enumerate()
            .map(|(row, name)| (name.to_uppercase(), row))
            .collect();
        fs::write(
            output.join("full-state-binding.json"),
            serde_json::to_vec_pretty(&binding)?,
        )?;
    }
    let frequency = index("FREQ")?;
    let mut found = std::collections::BTreeSet::new();
    for line in lines {
        let values = line.split_whitespace().collect::<Vec<_>>();
        if values.first().is_none_or(|v| v.parse::<usize>().is_err()) {
            continue;
        }
        if values.len() != columns.len() {
            return Err("native HB data shape".into());
        }
        let f = values[frequency].parse::<f64>()?;
        if f < 0. {
            continue;
        }
        let k = (f / 2e9).round() as i32;
        if (f - k as f64 * 2e9).abs() > 1. {
            return Err("native HB off-roster frequency".into());
        }
        if !found.insert(k) {
            return Err("duplicate native HB harmonic".into());
        }
        for (name, row) in &nodes {
            let native = Complex64::new(
                values[index(&format!("Re({name})"))?].parse()?,
                values[index(&format!("Im({name})"))?].parse()?,
            );
            let row = *row;
            let rust = get(3, row, k)?;
            let reference = if k == 0 {
                native.norm().max(scaled.state_scales[row] * 1e-9)
            } else {
                get(3, row, 1)?.norm().max(scaled.state_scales[row] * 1e-9)
            };
            let significant = native.norm().max(rust.norm()) >= reference * 0.001;
            let relative = (rust - native).norm() / native.norm().max(reference * 0.001);
            if significant {
                native_max = native_max.max(relative);
                passed &= relative <= native_tolerance;
            }
            comparison.push(json!({"quantity":name,"harmonic":k,"native":hb::Fourier::from(native),"rust":hb::Fourier::from(rust),"significant":significant,"relative_error":relative}));
        }
    }
    if found != (0..=13).collect() {
        return Err("incomplete native HB frequency roster".into());
    }
    let result = json!({"completed":true,"passed":passed,"refinement":refinement,"native_complex_tolerance":native_tolerance,"native_maximum_significant_complex_relative":native_max,"native_comparison":comparison,"dc_comparison":dc_comparison,"full_state_bound":args.len()==3,"complete_wall_s":started.elapsed().as_secs_f64(),"physical_qualified":false});
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&result)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    if !passed {
        return Err("actual amplifier AFT/order/native gate failed; records retained".into());
    }
    Ok(())
}
