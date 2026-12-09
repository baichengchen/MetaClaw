//! Saved actual torus-HB seeds versus full-common-period, full-state shooting.
//! This validation executable never substitutes a spectral solution for a flow.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result as CircuitResult, hb, job,
    network::ScaledModel,
    periodic::{self, PeriodicOrbit, ShootingOptions},
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::{
    cell::Cell,
    f64::consts::TAU,
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
struct Counted<M> {
    model: M,
    calls: Cell<[usize; 4]>,
    started: Instant,
}
impl<M> Counted<M> {
    fn tick(&self, slot: usize) {
        let mut calls = self.calls.get();
        calls[slot] += 1;
        self.calls.set(calls);
        if calls.iter().sum::<usize>().is_multiple_of(262_144) {
            eprintln!(
                "observed full-model API calls {calls:?}, elapsed {:.3}s",
                self.started.elapsed().as_secs_f64()
            );
        }
    }
}
impl<M: DaeModel> DaeModel for Counted<M> {
    fn linear_state_probes(&self) -> CircuitResult<Vec<metaclaw_circuit::LinearStateProbe>> {
        self.model.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick(1);
        self.model.current_with_probes(x, probes, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> CircuitResult<Option<JacobianEntries>> {
        self.tick(2);
        self.model.analytic_jacobian_with_probes(x, probes)
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick(0);
        self.model.charge(x, out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick(1);
        self.model.current(x, out)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> CircuitResult<Option<JacobianEntries>> {
        self.tick(2);
        self.model.analytic_jacobian(x)
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick(3);
        self.model.charge_increment(a, b, out)
    }
    fn nonlinear_charge_remainder(
        &self,
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
    ) -> CircuitResult<bool> {
        self.model.nonlinear_charge_remainder(a, b, out)
    }
    fn operating_limits(
        &self,
        x: &[f64],
        derivative: &[f64],
    ) -> CircuitResult<Vec<OperatingLimit>> {
        self.model.operating_limits(x, derivative)
    }
    fn admit_frequencies(&self, f: &[f64]) -> CircuitResult<()> {
        self.model.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> CircuitResult<()> {
        self.model.admit_time_domain()
    }
    fn admit_envelope(&self) -> CircuitResult<()> {
        self.model.admit_envelope()
    }
    fn admit_envelope_band(&self, f: &[f64], offsets: &[f64]) -> CircuitResult<()> {
        self.model.admit_envelope_band(f, offsets)
    }
}
fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
fn save(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer(&mut writer, value)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    Ok(())
}
fn grid_error(a: &PeriodicOrbit, b: &PeriodicOrbit) -> Result<f64> {
    if b.trajectory.states.len() != 2 * (a.trajectory.states.len() - 1) + 1 {
        return Err("consecutive independently solved grids required".into());
    }
    Ok(a.trajectory
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, x)| {
            x.iter()
                .zip(&b.trajectory.states[2 * i])
                .map(|(x, y)| (x - y).abs())
        })
        .fold(0f64, f64::max))
}
fn sampled_domain(model: &impl DaeModel, orbit: &PeriodicOrbit) -> Result<Value> {
    let gamma = 2. - 2_f64.sqrt();
    let beta = (1. - gamma) / (2. - gamma);
    let r = (1. - gamma).powi(2) / (gamma * (2. - gamma));
    let h = orbit.trajectory.step_s;
    let mut checks = 0;
    let mut max_temperature = 0_f64;
    let mut check = |x: &[f64], dx: &[f64]| -> Result<()> {
        let limits = model.operating_limits(x, dx)?;
        if limits.is_empty() {
            return Err("actual model-domain contract absent".into());
        }
        for limit in limits {
            checks += 1;
            if !limit.within_model_domain {
                return Err(
                    format!("original device stress refusal: {}", limit.observations).into(),
                );
            }
            max_temperature = max_temperature.max(
                limit.observations["junction_temperature_k"]
                    .as_f64()
                    .ok_or("original device temperature observation")?,
            );
        }
        Ok(())
    };
    for (i, z) in orbit.trajectory.stage_states.iter().enumerate() {
        let a = &orbit.trajectory.states[i];
        let b = &orbit.trajectory.states[i + 1];
        let stage_derivative = a
            .iter()
            .zip(z)
            .zip(b)
            .map(|((a, z), b)| {
                ((2. * gamma - 1.) / (gamma * (gamma - 1.)) * (z - a)
                    + gamma / (1. - gamma) * (b - a))
                    / h
            })
            .collect::<Vec<_>>();
        let endpoint_derivative = a
            .iter()
            .zip(z)
            .zip(b)
            .map(|((a, z), b)| ((b - z) - r * (z - a)) / (beta * h))
            .collect::<Vec<_>>();
        check(z, &stage_derivative)?;
        check(b, &endpoint_derivative)?;
    }
    Ok(
        json!({"within_original_model_domain":true,"actual_stage_and_endpoint_device_checks":checks,"maximum_junction_temperature_k":max_temperature,"derivative_estimate":"second-order quadratic derivative from actual endpoint/intermediate states; sampled stress check, not a continuous bound"}),
    )
}
fn projections(orbit: &PeriodicOrbit, frequencies: &[f64]) -> Vec<Vec<Complex64>> {
    let count = orbit.trajectory.states.len() - 1;
    let n = orbit.trajectory.states[0].len();
    let mut means = vec![0.; n];
    for (i, state) in orbit.trajectory.states.iter().enumerate() {
        let weight = if i == 0 || i == count { 0.5 } else { 1. } / count as f64;
        for (mean, x) in means.iter_mut().zip(state) {
            *mean += weight * x;
        }
    }
    let mut result = vec![vec![Complex64::new(0., 0.); frequencies.len()]; n];
    let mut correction = result.clone();
    for (i, state) in orbit.trajectory.states.iter().enumerate() {
        let weight = if i == 0 || i == count { 0.5 } else { 1. } / count as f64;
        for (bin, frequency) in frequencies.iter().enumerate() {
            let wave = Complex64::from_polar(
                weight,
                -TAU * frequency * i as f64 * orbit.trajectory.step_s,
            );
            for row in 0..n {
                // Remove the DC pedestal and use compensated complex sums so
                // a weak IM3 cannot be fabricated by a DC/trigonometric sum.
                let value = (state[row] - means[row]) * wave - correction[row][bin];
                let sum = result[row][bin] + value;
                correction[row][bin] = (sum - result[row][bin]) - value;
                result[row][bin] = sum;
            }
        }
    }
    result
}
fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 5 {
        return Err("usage: vbic-two-tone-periodic HB_REQUEST HB_RESULT NORMALIZED_SHOOTING_CONTROLS NEW_OUT INPUT_DBM".into());
    }
    let request_value: Value = read(Path::new(&args[0]))?;
    let request: job::Request = serde_json::from_value(request_value.clone())?;
    let result: Value = read(Path::new(&args[1]))?;
    let controls: Value = read(Path::new(&args[2]))?;
    let root = Path::new(&args[3]);
    std::fs::create_dir(root)?;
    let input_dbm: f64 = args[4].parse()?;
    let started = Instant::now();
    if request.em.is_some()
        || request.network.dimension() != 22
        || result["status"] != "numerical_converged"
        || result["result"]["observations"]["accepted"] != true
    {
        return Err("saved original full22-state admitted HB family required".into());
    }
    let lattice: hb::Lattice =
        serde_json::from_value(result["result"]["numerical"]["lattice"].clone())?;
    if lattice.fundamentals_hz != [2e9, 2.01e9]
        || lattice.orders != [7, 7]
        || lattice.oversample != 6
    {
        return Err("frozen actual two-tone seed grid mismatch".into());
    }
    let spectrum: hb::Spectrum =
        serde_json::from_value(result["result"]["physical_state_spectrum"].clone())?;
    let limits = hb::AcceleratedLimits::default();
    let modes = lattice.modes_accelerated(&limits)?;
    let n = request.network.dimension();
    if spectrum.dimension != n || spectrum.coefficients.len() != n * modes.len() {
        return Err("full internal-state spectrum required".into());
    }
    let scales = request.state_scales.clone();
    let equations = request.equation_scales.clone();
    let mut initial = (0..n)
        .map(|row| {
            spectrum.coefficients[row * modes.len()..(row + 1) * modes.len()]
                .iter()
                .map(|z| z.re)
                .sum::<f64>()
                / scales[row]
        })
        .collect::<Vec<_>>();
    let source_terms: Vec<job::Coefficient> =
        serde_json::from_value(request_value["analysis"]["source"].clone())?;
    let mut source = job::Waveform {
        dc: vec![0.; n],
        cosines: vec![],
        rf_turn_on: None,
    };
    for term in source_terms {
        let f = term
            .mode
            .iter()
            .zip(&lattice.fundamentals_hz)
            .map(|(k, f)| *k as f64 * f)
            .sum::<f64>();
        if f == 0. {
            source.dc[term.equation] += term.re / equations[term.equation];
        } else {
            let value = Complex64::new(term.re, term.im) / equations[term.equation];
            source.cosines.push(job::Cosine {
                equation: term.equation,
                frequency_hz: f,
                peak: 2. * value.norm(),
                phase_rad: value.arg(),
            });
        }
    }
    let model = ScaledModel {
        model: request.network,
        state_scales: scales.clone(),
        equation_scales: equations,
    };
    model.validate()?;
    let model = Counted {
        model,
        calls: Cell::new([0; 4]),
        started: Instant::now(),
    };
    let mut shooting: ShootingOptions = serde_json::from_value(controls["shooting"].clone())?;
    shooting.time.maximum_steps = 32768;
    shooting.time.maximum_saved_values = 4_194_304;
    shooting.time.maximum_linear_workspace_bytes = 128 * 1024 * 1024;
    save(
        &root.join("input.json"),
        &json!({"hb_request":request_value,"hb_result_path":args[1],"hb_spectrum":spectrum,"lattice":lattice,"shooting":shooting,"scaled_source":source,"normalized_initial_from_all_hb_states":initial,"input_per_tone_dbm":input_dbm,"period_s":1e-7,"grids":[8192,16384,32768],"frozen_state_grid_gate":0.005,"frozen_complex_spectrum_gate":0.01,"frozen_magnitude_db_gate":0.1,"significant_coefficient_relative_floor":0.001,"im3_absolute_floor_v":1e-13,"physical_qualified":false}),
    )?;
    let positive = modes
        .iter()
        .enumerate()
        .filter_map(|(bin, mode)| {
            let f = mode
                .iter()
                .zip(&lattice.fundamentals_hz)
                .map(|(k, f)| *k as f64 * f)
                .sum::<f64>();
            (f > 0.).then_some((bin, f))
        })
        .collect::<Vec<_>>();
    let frequencies = positive.iter().map(|(_, f)| *f).collect::<Vec<_>>();
    let mut orbits = Vec::new();
    let mut spectra = Vec::new();
    let mut statistics = Vec::new();
    let mut stability_radii = Vec::new();
    for steps in [8192, 16384, 32768] {
        let grid_started = Instant::now();
        println!("starting input {input_dbm} dBm grid {steps}");
        std::io::stdout().flush()?;
        let orbit = periodic::driven_pss(&model, &source, &initial, 1e-7, steps, &shooting)?;
        save(&root.join(format!("orbit-{steps}.json")), &orbit)?;
        println!(
            "checkpoint orbit {steps} at {:.3}s",
            started.elapsed().as_secs_f64()
        );
        std::io::stdout().flush()?;
        periodic::validate_periodic_orbit(&model, &orbit, &shooting.time)?;
        save(
            &root.join(format!("sampled-device-domain-{steps}.json")),
            &sampled_domain(&model, &orbit)?,
        )?;
        let floquet = periodic::floquet(&model, &orbit, &shooting.time)?;
        let radius = floquet.maximum_multiplier_magnitude;
        save(
            &root.join(format!("floquet-{steps}.json")),
            &json!({"maximum_magnitude":radius,"multipliers":floquet.multipliers.iter().copied().map(hb::Fourier::from).collect::<Vec<_>>()}),
        )?;
        stability_radii.push(radius);
        spectra.push(projections(&orbit, &frequencies));
        initial.clone_from(&orbit.trajectory.states[0]);
        statistics.push(json!({"steps":steps,"wall_s":grid_started.elapsed().as_secs_f64(),"shooting_iterations":orbit.shooting_iterations,"accepted_trajectory_nonlinear_iterations":orbit.trajectory.nonlinear_iterations,"cumulative_full_model_api_calls":{"charge":model.calls.get()[0],"current":model.calls.get()[1],"analytic_jacobian":model.calls.get()[2],"charge_increment":model.calls.get()[3]},"maximum_step_equation_residual":orbit.trajectory.maximum_step_equation_residual,"closure_norm":orbit.closure_norm,"continuation_norm":orbit.continuation_norm,"floquet_radius":radius}));
        save(
            &root.join(format!("work-{steps}.json")),
            statistics.last().unwrap(),
        )?;
        orbits.push(orbit);
    }
    let state_errors = [
        grid_error(&orbits[0], &orbits[1])?,
        grid_error(&orbits[1], &orbits[2])?,
    ];
    let mut comparisons = Vec::new();
    let mut significant_passed = true;
    let mut im3_passed = true;
    for row in 0..n {
        let largest = positive
            .iter()
            .map(|(bin, _)| {
                Complex64::from(spectrum.coefficients[row * modes.len() + bin]).norm() / scales[row]
            })
            .fold(0f64, f64::max);
        for (j, (bin, f)) in positive.iter().enumerate() {
            let mode = &modes[*bin];
            let expected_physical = Complex64::from(spectrum.coefficients[row * modes.len() + bin]);
            let expected = expected_physical / scales[row];
            let significant = expected.norm() > 1e-12 && expected.norm() >= largest * 0.001;
            let im3 = row == 5 && (*mode == [2, -1] || *mode == [-1, 2]);
            if !significant && !im3 {
                continue;
            }
            let resolved = !im3 || expected_physical.norm() > 1e-13;
            let relative = (spectra[2][row][j] - expected).norm() / expected.norm().max(1e-300);
            let magnitude_db =
                20. * (spectra[2][row][j].norm() / expected.norm().max(1e-300)).log10();
            let refinement =
                (spectra[2][row][j] - spectra[1][row][j]).norm() / expected.norm().max(1e-300);
            let passed =
                resolved && relative <= 0.01 && magnitude_db.abs() <= 0.1 && refinement <= 0.005;
            if significant {
                significant_passed &= passed;
            }
            if im3 {
                im3_passed &= passed;
            }
            comparisons.push(json!({"state":row,"mode":mode,"frequency_hz":f,"significant":significant,"output_im3":im3,"resolved":resolved,"expected_physical_coefficient":hb::Fourier::from(expected_physical),"actual_physical_coefficient":hb::Fourier::from(spectra[2][row][j] * scales[row]),"complex_relative_error":relative,"magnitude_error_db":magnitude_db,"last_grid_relative_change":refinement,"passed":passed}));
        }
    }
    let stable = stability_radii
        .iter()
        .all(|r| r.is_finite() && *r < 1. - 1e-6);
    let stability_refined = (stability_radii[1] - stability_radii[0]).abs() <= 0.005
        && (stability_radii[2] - stability_radii[1]).abs() <= 0.005;
    let completed = state_errors.iter().all(|e| *e <= 0.005)
        && stable
        && stability_refined
        && significant_passed
        && im3_passed;
    save(
        &root.join("RESULT.json"),
        &json!({"completed":completed,"input_per_tone_dbm":input_dbm,"full_state_grid_errors":state_errors,"floquet_radii":stability_radii,"stable":stable,"floquet_refined":stability_refined,"significant_spectra_passed":significant_passed,"resolved_im3_passed":im3_passed,"comparisons":comparisons,"work":statistics,"wall_s":started.elapsed().as_secs_f64(),"physical_qualified":false,"native_mixing_correlated":false}),
    )?;
    if !completed {
        return Err(
            "frozen actual common-period validation gates failed; retained full evidence".into(),
        );
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
