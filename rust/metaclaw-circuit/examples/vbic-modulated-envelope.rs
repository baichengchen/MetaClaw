//! Actual full-state IHP envelope versus separately initialized RF transient.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result as CircuitResult,
    envelope::{self, BandlimitedDrive, BandlimitedOptions, BandlimitedReport, SlowTerm},
    hb,
    network::{Network, ScaledModel},
    periodic::{self, ShootingOptions, Trajectory},
    rf,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::{
    cell::Cell,
    f64::consts::TAU,
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn save(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    serde_json::to_writer(&mut w, value)?;
    w.flush()?;
    Ok(())
}
fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
struct Counted<'a, M> {
    model: &'a M,
    queries: Cell<usize>,
    started: Instant,
}
impl<M> DaeModel for Counted<'_, M>
where
    M: DaeModel,
{
    fn linear_state_probes(&self) -> CircuitResult<Vec<metaclaw_circuit::LinearStateProbe>> {
        self.model.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick();
        self.model.current_with_probes(x, probes, out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> CircuitResult<Option<JacobianEntries>> {
        self.tick();
        self.model.analytic_jacobian_with_probes(x, probes)
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick();
        self.model.charge(x, out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick();
        self.model.current(x, out)
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.tick();
        self.model.charge_increment(a, b, out)
    }
    fn nonlinear_charge_remainder(
        &self,
        a: &[f64],
        b: &[f64],
        out: &mut [f64],
    ) -> CircuitResult<bool> {
        self.tick();
        self.model.nonlinear_charge_remainder(a, b, out)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> CircuitResult<Option<JacobianEntries>> {
        self.tick();
        self.model.analytic_jacobian(x)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> CircuitResult<Vec<OperatingLimit>> {
        self.model.operating_limits(x, dx)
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
    fn admit_envelope_band(&self, c: &[f64], o: &[f64]) -> CircuitResult<()> {
        self.model.admit_envelope_band(c, o)
    }
}
impl<M> Counted<'_, M> {
    fn tick(&self) {
        let q = self.queries.get() + 1;
        self.queries.set(q);
        if q.is_multiple_of(100000) {
            println!(
                "ACTUAL_ENVELOPE_PROGRESS {}",
                json!({"public_equation_queries":q,"wall_s":self.started.elapsed().as_secs_f64()})
            );
        }
    }
}
fn full_error(a: &Trajectory, b: &Trajectory, stride: usize) -> f64 {
    let mut d = 0_f64;
    let mut r = 0_f64;
    for (x, y) in a.states.iter().zip(b.states.iter().step_by(stride)) {
        for (x, y) in x.iter().zip(y) {
            d = d.hypot(x - y);
            r = r.hypot(*y);
        }
    }
    d / r.max(f64::MIN_POSITIVE)
}
fn domain_summary(model: &ScaledModel<Network>, trajectory: &Trajectory) -> Result<Value> {
    let n = trajectory.states.len();
    let mut checks = 0usize;
    let mut maximum_temperature = 0_f64;
    let mut maximum_current = 0_f64;
    let mut minimum_current = f64::INFINITY;
    for (i, x) in trajectory.states.iter().enumerate() {
        let (a, b) = if i == 0 {
            (0, 1)
        } else if i + 1 == n {
            (n - 2, n - 1)
        } else {
            (i - 1, i + 1)
        };
        let dx = trajectory.states[b]
            .iter()
            .zip(&trajectory.states[a])
            .map(|(new, old)| (new - old) / ((b - a) as f64 * trajectory.step_s))
            .collect::<Vec<_>>();
        let reports = model.operating_limits(x, &dx)?;
        if reports.is_empty() {
            return Err("actual device model limits absent".into());
        }
        for report in reports {
            checks += 1;
            if !report.within_model_domain {
                return Err(format!(
                    "actual RF trajectory violates original device domain at sample{i}: {}",
                    report.observations
                )
                .into());
            }
            maximum_temperature = maximum_temperature.max(
                report.observations["junction_temperature_k"]
                    .as_f64()
                    .ok_or("temperature observation")?,
            );
            let current = report.observations["collector_current_a"]
                .as_f64()
                .ok_or("collector-current observation")?;
            minimum_current = minimum_current.min(current);
            maximum_current = maximum_current.max(current);
        }
    }
    Ok(
        json!({"all_samples_within_original_model_domain":true,"device_checks":checks,"maximum_junction_temperature_k":maximum_temperature,"minimum_total_collector_current_a":minimum_current,"maximum_total_collector_current_a":maximum_current,"derivative":"actual carrier-resolved state central differences, one-sided endpoints","physical_qualified":false}),
    )
}
struct Fixture {
    model: ScaledModel<Network>,
    initial: Vec<f64>,
    drive: BandlimitedDrive,
    lattice: hb::Lattice,
    options: BandlimitedOptions,
}
fn source_setup(input: &Value) -> Result<Fixture> {
    let network: Network = serde_json::from_value(input["network"].clone())?;
    let model = ScaledModel {
        model: network,
        state_scales: serde_json::from_value(input["state_scales"].clone())?,
        equation_scales: serde_json::from_value(input["equation_scales"].clone())?,
    };
    let initial: Vec<f64> = serde_json::from_value(input["dc_state"].clone())?;
    let dc: Vec<f64> = serde_json::from_value(input["scaled_source"].clone())?;
    let n = model.dimension();
    let carrier = 2e9;
    let modulation = 1e7;
    let peak = 0.0004 / model.equation_scales[2];
    let mut terms = dc
        .into_iter()
        .enumerate()
        .filter(|(_, s)| *s != 0.)
        .map(|(equation, s)| SlowTerm {
            equation,
            carrier_mode: vec![0],
            slow_order: 0,
            value: hb::Fourier { re: s, im: 0. },
        })
        .collect::<Vec<_>>();
    for (order, factor) in [(0, 0.5), (1, 0.075), (-1, 0.025)] {
        terms.push(SlowTerm {
            equation: 2,
            carrier_mode: vec![1],
            slow_order: order,
            value: hb::Fourier {
                re: peak * factor,
                im: 0.,
            },
        });
    }
    let drive = BandlimitedDrive {
        dimension: n,
        slow_fundamental_hz: modulation,
        terms,
    };
    let lattice = hb::Lattice::new(vec![carrier], vec![3], 4)?;
    let mut options = BandlimitedOptions::for_dimension(n);
    options.steps_per_period = 512;
    options.periods = 4;
    options.retained_slow_order = 5;
    options.initial_state = Some(initial.clone());
    options.absolute_tolerance = 1e-8;
    options.relative_tolerance = 0.005;
    options.tail_relative_tolerance = 0.005;
    options.aft_relative_tolerance = 0.001;
    options.harmonic_relative_tolerance = 0.001;
    options.envelope.maximum_steps = 4096;
    options.envelope.maximum_slow_step_s = 1. / modulation / 256.;
    options.envelope.maximum_relative_source_step = 0.02;
    options.envelope.harmonic_balance.newton.absolute_tolerance = 1e-11;
    options.envelope.harmonic_balance.newton.relative_tolerance = 0.;
    options.envelope.harmonic_balance.newton.max_iterations = 80;
    Ok(Fixture {
        model,
        initial,
        drive,
        lattice,
        options,
    })
}
fn envelope_run(
    model: &ScaledModel<Network>,
    drive: &BandlimitedDrive,
    lattice: &hb::Lattice,
    options: &BandlimitedOptions,
    out: &Path,
) -> Result<()> {
    let counted = Counted {
        model,
        queries: Cell::new(0),
        started: Instant::now(),
    };
    let report = envelope::solve_bandlimited(&counted, lattice, drive, options)?;
    save(&out.join("envelope-report.json"), &report)?;
    let result = json!({"completed":report.completed,"failure":report.failure,"wall_s":report.complete_wall_s,"public_equation_queries":counted.queries.get(),"grid_error":report.grid_refinement_error_norm,"AFT_error":report.aft_refinement_error_norm,"harmonic_error":report.harmonic_refinement_error_norm,"tail":report.refined_tail_relative_rms,"physical_qualified":false});
    save(&out.join("envelope-summary.json"), &result)?;
    println!("ACTUAL_ENVELOPE_RESULT {result}");
    if !report.completed {
        return Err("actual device envelope failed frozen four-run gates".into());
    }
    let accepted = report.accepted_lattice.as_ref().ok_or("accepted lattice")?;
    let limits = &options.envelope.harmonic_balance.limits;
    let zero = vec![0];
    let mut statics = Vec::new();
    for phase in [0.25, 0.75] {
        let source = drive.spectrum_at(accepted, phase / drive.slow_fundamental_hz, limits)?;
        let dc = (0..model.dimension())
            .map(|i| {
                source
                    .get_accelerated(accepted, limits, i, &zero)
                    .map(|z| z.re)
            })
            .collect::<CircuitResult<Vec<_>>>()?;
        let point = metaclaw_circuit::linear::operating_point(
            model,
            &dc,
            options.initial_state.as_ref().ok_or("initial state")?,
            &options.envelope.harmonic_balance.newton,
        )?;
        let mut seed = hb::Spectrum::zeros_accelerated(model.dimension(), accepted, limits)?;
        for (i, x) in point.state.iter().enumerate() {
            seed.set_accelerated(accepted, limits, i, &zero, hb::Fourier { re: *x, im: 0. })?;
        }
        let solved = hb::solve_accelerated(
            model,
            accepted,
            &source,
            &options.envelope.harmonic_balance,
            Some(&seed),
        )?;
        save(&out.join(format!("quasistatic-{phase}.json")), &solved)?;
        let solution = solved
            .solution
            .as_ref()
            .ok_or("quasistatic actual HB failed")?;
        statics.push(json!({"slow_phase":phase,"mean_temperature_rise_k":solution.spectrum.get_accelerated(accepted,limits,16,&zero)?.re*model.state_scales[16],"residual":solution.residual_norm}));
    }
    save(
        &out.join("quasistatic-memory.json"),
        &json!({"points":statics}),
    )?;
    Ok(())
}
fn transient_run(
    model: &ScaledModel<Network>,
    initial: &[f64],
    drive: &BandlimitedDrive,
    lattice: &hb::Lattice,
    raw: &Path,
    out: &Path,
) -> Result<()> {
    let started = Instant::now();
    let controls: Value = read(&raw.join("controls.json"))?;
    let mut options: ShootingOptions = serde_json::from_value(controls["shooting"].clone())?;
    options.time.maximum_steps = 65536;
    options.time.maximum_saved_values = 4_194_304;
    let period = 1. / drive.slow_fundamental_hz;
    let count = 25600;
    let source = |t: f64, out: &mut [f64]| drive.physical_value(lattice, t, out);
    let mut state = initial.to_vec();
    let mut previous = None;
    let mut before_last = Vec::new();
    let mut last = None;
    let mut settlement = 0.;
    for index in 0..6 {
        before_last = state.clone();
        let trajectory = periodic::transient(
            model,
            &source,
            &state,
            index as f64 * period,
            period,
            count,
            &options.time,
        )?;
        save(
            &out.join(format!("transient-coarse-{index}.json")),
            &trajectory,
        )?;
        if let Some(old) = &previous {
            settlement = full_error(old, &trajectory, 1);
        }
        state = trajectory.states.last().unwrap().clone();
        previous = Some(trajectory.clone());
        last = Some(trajectory);
        println!(
            "ACTUAL_TRANSIENT_PROGRESS {}",
            json!({"period":index+1,"steps":count,"last_two_period_error":settlement,"wall_s":started.elapsed().as_secs_f64()})
        );
    }
    let coarse = last.unwrap();
    let mut state = before_last;
    let mut fine_first = None;
    let mut fine_last = None;
    let mut refinement = 0.;
    for index in 0..2 {
        let trajectory = periodic::transient(
            model,
            &source,
            &state,
            (5 + index) as f64 * period,
            period,
            count * 2,
            &options.time,
        )?;
        save(
            &out.join(format!("transient-fine-{index}.json")),
            &trajectory,
        )?;
        if index == 0 {
            refinement = full_error(&coarse, &trajectory, 2);
            fine_first = Some(trajectory.clone());
        }
        state = trajectory.states.last().unwrap().clone();
        fine_last = Some(trajectory);
        println!(
            "ACTUAL_TRANSIENT_PROGRESS {}",
            json!({"fine_period":index+1,"steps":count*2,"coarse_fine_error":refinement,"wall_s":started.elapsed().as_secs_f64()})
        );
    }
    let fine_last = fine_last.unwrap();
    let domain = domain_summary(model, &fine_last)?;
    save(&out.join("transient-device-domain.json"), &domain)?;
    let fine_settlement = full_error(fine_first.as_ref().unwrap(), &fine_last, 1);
    let completed = settlement < 0.005 && fine_settlement < 0.005 && refinement < 0.001;
    let result = json!({"completed":completed,"coarse_periods":6,"fine_periods":2,"coarse_steps_per_modulation_period":count,"fine_steps_per_modulation_period":count*2,"coarse_settlement_error":settlement,"fine_settlement_error":fine_settlement,"grid_refinement_error":refinement,"complete_wall_s":started.elapsed().as_secs_f64(),"independent_dc_initialized":true,"physical_qualified":false});
    save(&out.join("transient-summary.json"), &result)?;
    println!("ACTUAL_TRANSIENT_RESULT {result}");
    if !completed {
        return Err(
            "independent actual RF transient failed frozen settling/refinement gates".into(),
        );
    }
    Ok(())
}
fn complex_samples(values: &[Complex64]) -> Vec<[f64; 2]> {
    values.iter().map(|z| [z.re, z.im]).collect()
}
fn compare(
    model: &ScaledModel<Network>,
    drive: &BandlimitedDrive,
    options: &BandlimitedOptions,
    out: &Path,
) -> Result<()> {
    let report: BandlimitedReport = read(&out.join("envelope-report.json"))?;
    let accepted = report.accepted_report().ok_or("envelope not admitted")?;
    let lattice = report
        .accepted_lattice
        .as_ref()
        .ok_or("accepted lattice absent")?;
    let modes = lattice.modes_accelerated(&options.envelope.harmonic_balance.limits)?;
    let m = modes.len();
    let fast = modes
        .iter()
        .position(|k| k == &vec![1])
        .ok_or("carrier mode")?;
    let dc = modes.iter().position(|k| k == &vec![0]).ok_or("DC mode")?;
    let transient: Trajectory = read(&out.join("transient-fine-1.json"))?;
    let samples = options.steps_per_period * 2;
    let start = (options.periods - 1) * samples;
    let mut envelope_iq = Vec::new();
    let mut input_iq = Vec::new();
    let mut temperature = Vec::new();
    let mut full_difference = vec![0_f64; model.dimension()];
    let mut full_reference = vec![0_f64; model.dimension()];
    let physical_samples = transient.states.len() - 1;
    let stride = physical_samples / samples;
    assert_eq!(stride * samples, physical_samples);
    for phase in 0..samples {
        let point = &accepted.points[start + phase - 1];
        let x = &point.spectrum.coefficients;
        let time = point.time_s;
        envelope_iq.push(
            Complex64::new(x[5 * m + fast].re, x[5 * m + fast].im) * 2. * model.state_scales[5],
        );
        temperature.push(x[16 * m + dc].re * model.state_scales[16]);
        let angle = TAU * phase as f64 / samples as f64;
        input_iq.push(Complex64::new(1. + 0.2 * angle.cos(), 0.1 * angle.sin()));
        for row in 0..model.dimension() {
            let reconstructed = modes
                .iter()
                .enumerate()
                .map(|(bin, k)| {
                    let z = x[row * m + bin];
                    let angle = TAU * k[0] as f64 * lattice.fundamentals_hz[0] * time;
                    z.re * angle.cos() - z.im * angle.sin()
                })
                .sum::<f64>();
            let actual = transient.states[phase * stride][row];
            full_difference[row] = full_difference[row].hypot(reconstructed - actual);
            full_reference[row] = full_reference[row].hypot(actual);
        }
    }
    let mut transient_coefficients = Vec::new();
    for order in -5..=5 {
        let frequency = lattice.fundamentals_hz[0] + order as f64 * drive.slow_fundamental_hz;
        let mut sum = Complex64::default();
        for (i, x) in transient.states.iter().enumerate() {
            let t = transient.start_time_s + i as f64 * transient.step_s;
            let weight = if i == 0 || i == physical_samples {
                0.5
            } else {
                1.
            };
            sum += Complex64::from_polar(
                2. * weight * x[5] * model.state_scales[5] / physical_samples as f64,
                -TAU * frequency * t,
            );
        }
        transient_coefficients.push(sum);
    }
    let transient_iq = (0..samples)
        .map(|i| {
            (-5..=5)
                .zip(&transient_coefficients)
                .map(|(k, z)| {
                    *z * Complex64::from_polar(1., TAU * k as f64 * i as f64 / samples as f64)
                })
                .sum::<Complex64>()
        })
        .collect::<Vec<_>>();
    let mut temperature_coefficients = Vec::new();
    for order in -5..=5 {
        let mut sum = Complex64::default();
        for (i, x) in transient.states.iter().enumerate() {
            let t = transient.start_time_s + i as f64 * transient.step_s;
            let weight = if i == 0 || i == physical_samples {
                0.5
            } else {
                1.
            };
            sum += Complex64::from_polar(
                weight * x[16] * model.state_scales[16] / physical_samples as f64,
                -TAU * order as f64 * drive.slow_fundamental_hz * t,
            );
        }
        temperature_coefficients.push(sum);
    }
    let transient_temperature = (0..samples)
        .map(|i| {
            (-5..=5)
                .zip(&temperature_coefficients)
                .map(|(k, z)| {
                    *z * Complex64::from_polar(1., TAU * k as f64 * i as f64 / samples as f64)
                })
                .sum::<Complex64>()
                .re
        })
        .collect::<Vec<_>>();
    let mean_env = temperature.iter().sum::<f64>() / samples as f64;
    let mean_rf = transient_temperature.iter().sum::<f64>() / samples as f64;
    let thermal_difference = temperature
        .iter()
        .zip(&transient_temperature)
        .fold(0_f64, |d, (a, b)| d.hypot((a - mean_env) - (b - mean_rf)));
    let thermal_reference = transient_temperature
        .iter()
        .fold(0_f64, |d, x| d.hypot(x - mean_rf));
    let thermal_ac_error = thermal_difference / thermal_reference.max(1e-12);
    let comparison = rf::evm(&transient_iq, &envelope_iq, rf::Alignment::None)?;
    let signal_evm = rf::evm(&input_iq, &envelope_iq, rf::Alignment::ComplexGain)?;
    let transient_signal_evm = rf::evm(&input_iq, &transient_iq, rf::Alignment::ComplexGain)?;
    let fm = drive.slow_fundamental_hz;
    let bands = [
        rf::Band {
            lower_hz: -1.5 * fm,
            upper_hz: 1.5 * fm,
        },
        rf::Band {
            lower_hz: -3.5 * fm,
            upper_hz: -1.5 * fm,
        },
        rf::Band {
            lower_hz: 1.5 * fm,
            upper_hz: 3.5 * fm,
        },
    ];
    let normalize = |x: &[Complex64]| x.iter().map(|x| *x / 100f64.sqrt()).collect::<Vec<_>>();
    let p_env = rf::channel_power(&normalize(&envelope_iq), samples as f64 * fm, &bands)?;
    let p_rf = rf::channel_power(&normalize(&transient_iq), samples as f64 * fm, &bands)?;
    let adjacent_env = [
        rf::adjacent_channel_ratio_db(&p_env[0], &p_env[1])?.ok_or("zero adjacent power")?,
        rf::adjacent_channel_ratio_db(&p_env[0], &p_env[2])?.ok_or("zero adjacent power")?,
    ];
    let adjacent_rf = [
        rf::adjacent_channel_ratio_db(&p_rf[0], &p_rf[1])?.ok_or("zero RF adjacent power")?,
        rf::adjacent_channel_ratio_db(&p_rf[0], &p_rf[2])?.ok_or("zero RF adjacent power")?,
    ];
    let adjacent_errors = [
        (adjacent_env[0] - adjacent_rf[0]).abs(),
        (adjacent_env[1] - adjacent_rf[1]).abs(),
    ];
    if p_env[1..]
        .iter()
        .chain(&p_rf[1..])
        .any(|p| p.power_w < 1e-24)
    {
        return Err("unresolved adjacent-channel power below frozen1e-24W floor".into());
    }
    let errors = full_difference
        .iter()
        .zip(&full_reference)
        .map(|(d, r)| d / r.max(1e-12))
        .collect::<Vec<_>>();
    let mut result = json!({"completed":comparison.rms_fraction<0.005&&adjacent_errors.iter().all(|x|*x<0.1)&&errors.iter().all(|x|*x<0.005),"comparison_EVM":comparison,"gain_aligned_signal_EVM":signal_evm,"independent_transient_signal_EVM":transient_signal_evm,"all_state_waveform_relative_errors":errors,"adjacent_over_main_dbc_envelope":adjacent_env,"adjacent_over_main_dbc_transient":adjacent_rf,"adjacent_ratio_difference_db":adjacent_errors,"load_ohms":50.,"channel_power_envelope":p_env,"channel_power_transient":p_rf,"actual_device":true,"physical_qualified":false,"standards_receiver_qualified":false});
    // Thermal hysteresis at equal input magnitude on rising/falling modulation.
    let hysteresis = (temperature[samples / 4] - temperature[3 * samples / 4]).abs();
    let rf_hysteresis =
        (transient_temperature[samples / 4] - transient_temperature[3 * samples / 4]).abs();
    let hysteresis_error = (hysteresis - rf_hysteresis).abs() / rf_hysteresis.max(1e-12);
    let quasi: Value = read(&out.join("quasistatic-memory.json"))?;
    let static_difference = (quasi["points"][0]["mean_temperature_rise_k"]
        .as_f64()
        .ok_or("static temperature")?
        - quasi["points"][1]["mean_temperature_rise_k"]
            .as_f64()
            .ok_or("static temperature")?)
    .abs();
    let domain: Value = read(&out.join("transient-device-domain.json"))?;
    result["completed"] = json!(
        result["completed"] == true
            && thermal_ac_error < 0.005
            && hysteresis > 1e-8
            && hysteresis_error < 0.02
            && static_difference < 1e-7
            && domain["all_samples_within_original_model_domain"] == true
    );
    result["thermal_hysteresis_k"] = json!(hysteresis);
    result["transient_thermal_hysteresis_k"] = json!(rf_hysteresis);
    result["thermal_ac_waveform_relative_error"] = json!(thermal_ac_error);
    result["thermal_hysteresis_relative_error"] = json!(hysteresis_error);
    result["quasistatic_equal_input_power_temperature_difference_k"] = json!(static_difference);
    result["device_domain"] = domain;
    save(&out.join("comparison-result.json"), &result)?;
    save(
        &out.join("aligned-waveforms.json"),
        &json!({"envelope_iq_v":complex_samples(&envelope_iq),"transient_iq_v":complex_samples(&transient_iq),"input_iq":complex_samples(&input_iq),"available_source_power_w":input_iq.iter().map(|z|z.norm_sqr()*0.0004_f64.powi(2)*50./8.).collect::<Vec<_>>(),"envelope_mean_temperature_rise_k":temperature,"transient_mean_temperature_rise_k":transient_temperature,"slow_sample_rate_hz":samples as f64*fm}),
    )?;
    println!("ACTUAL_MODULATED_COMPARISON {result}");
    if result["completed"] != true {
        return Err("actual envelope/transient frozen metric gates failed".into());
    }
    Ok(())
}
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    let raw = PathBuf::from(args.get(1).ok_or("raw source directory")?);
    let out = PathBuf::from(args.get(2).ok_or("output directory")?);
    let mode = args.get(3).map(String::as_str).unwrap_or("compare");
    std::fs::create_dir_all(&out)?;
    let input: Value = read(&raw.join("model-dc-input.json"))?;
    let Fixture {
        model,
        initial,
        drive,
        lattice,
        options,
    } = source_setup(&input)?;
    save(
        &out.join(format!("inputs-{mode}.json")),
        &json!({"source_model_path":raw,"drive":drive,"lattice":lattice,"options":options,"physical_model":input,"modulation":"finite analytic20percentAM+10percentquadrature,10MHz;carrier2GHz"}),
    )?;
    match mode {
        "envelope" => envelope_run(&model, &drive, &lattice, &options, &out),
        "transient" => transient_run(&model, &initial, &drive, &lattice, &raw, &out),
        "compare" => compare(&model, &drive, &options, &out),
        _ => Err("mode must be envelope, transient, or compare".into()),
    }
}
