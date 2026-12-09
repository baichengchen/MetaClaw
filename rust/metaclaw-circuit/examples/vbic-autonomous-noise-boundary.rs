//! Saved-orbit, fresh-model audit of the exact periodic injection boundary.
//! No transient, PSS or noise spectrum is solved by this diagnostic.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result as CircuitResult, job,
    network::Network,
    periodic::{self, NetworkNoise, NoiseModel, PeriodicOrbit},
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(p)?))?)
}
fn save(p: &Path, x: &impl serde::Serialize) -> Result<()> {
    let mut w = BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(p)?,
    );
    serde_json::to_writer(&mut w, x)?;
    w.flush()?;
    Ok(())
}
struct Biased<'a> {
    network: &'a Network,
    source: &'a [f64],
}
impl DaeModel for Biased<'_> {
    fn linear_state_probes(&self) -> CircuitResult<Vec<metaclaw_circuit::LinearStateProbe>> {
        self.network.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.network.current_with_probes(x, probes, out)?;
        for (value, bias) in out.iter_mut().zip(self.source) {
            *value -= bias;
        }
        Ok(())
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> CircuitResult<Option<JacobianEntries>> {
        self.network.analytic_jacobian_with_probes(x, probes)
    }

    fn dimension(&self) -> usize {
        self.network.dimension()
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> CircuitResult<()> {
        self.network.charge(x, q)
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> CircuitResult<()> {
        self.network.current(x, f)?;
        for (a, b) in f.iter_mut().zip(self.source) {
            *a -= b;
        }
        Ok(())
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], q: &mut [f64]) -> CircuitResult<()> {
        self.network.charge_increment(a, b, q)
    }
    fn nonlinear_charge_remainder(
        &self,
        a: &[f64],
        b: &[f64],
        q: &mut [f64],
    ) -> CircuitResult<bool> {
        self.network.nonlinear_charge_remainder(a, b, q)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> CircuitResult<Option<JacobianEntries>> {
        self.network.analytic_jacobian(x)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> CircuitResult<Vec<OperatingLimit>> {
        self.network.operating_limits(x, dx)
    }
    fn admit_time_domain(&self) -> CircuitResult<()> {
        self.network.admit_time_domain()
    }
}
fn gap(a: &[Vec<Complex64>], b: &[Vec<Complex64>], column: usize) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a[column] - b[column]).norm_sqr())
        .sum::<f64>()
        .sqrt()
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: vbic-autonomous-noise-boundary REQUEST FAILURE_OR_RESULT NEW_OUT".into(),
        );
    }
    let request: job::Request = read(Path::new(&args[0]))?;
    let value: Value = read(Path::new(&args[1]))?;
    let job::Analysis::AutonomousRf { request: spec } = &request.analysis else {
        return Err("autonomous request required".into());
    };
    if request.em.is_some() {
        return Err("this audit requires the exact lumped target".into());
    }
    let partial = if value["status"] == "failed" {
        &value["numerical_receipt"]["partial"]
    } else {
        &value["result"]
    };
    let orbits: Vec<PeriodicOrbit> = serde_json::from_value(partial["orbits"].clone())?;
    let root = Path::new(&args[2]);
    std::fs::create_dir(root)?;
    let begun = Instant::now();
    let controls = spec.phase_noise.as_ref().ok_or("noise controls absent")?;
    let model = Biased {
        network: &request.network,
        source: &spec.dc_source,
    };
    let noise = NetworkNoise::with_channel_limit(
        &request.network,
        controls.passive_temperature_k,
        spec.options.time.maximum_noise_channels,
    )?;
    let names = noise.channel_names();
    let n = model.dimension();
    let mut audits = Vec::new();
    let mut first_failure = None;
    for (grid, orbit) in orbits.iter().enumerate() {
        periodic::validate_periodic_orbit(&model, orbit, &spec.options.time)?;
        let states = &orbit.trajectory.states;
        let x0 = &states[0];
        let last = states.last().ok_or("empty orbit")?;
        let mut f0 = vec![0.; n];
        let mut f1 = f0.clone();
        request.network.current(x0, &mut f0)?;
        request.network.current(last, &mut f1)?;
        let mut charge = vec![0.; n];
        request.network.charge_increment(x0, last, &mut charge)?;
        let mut channels = Vec::new();
        let mut failed = None;
        'frequencies: for &offset in &controls.offsets_hz {
            for &order in &controls.refined_input_orders {
                let frequency = offset + order as f64 / orbit.period_s;
                let covariance = noise.stationary_covariance(frequency)?;
                if covariance.iter().enumerate().any(|(i, row)| {
                    row.iter()
                        .enumerate()
                        .any(|(j, v)| *v != Complex64::new(f64::from(i == j), 0.))
                }) {
                    return Err(
                        "audit requires original independent network-channel covariance".into(),
                    );
                }
                let start = noise.coupling(0., x0, frequency)?;
                let end = noise.coupling(orbit.period_s, last, frequency)?;
                let same = noise.coupling(orbit.period_s, x0, frequency)?;
                let mut scales = vec![0f64; names.len()];
                for (i, x) in states.iter().enumerate() {
                    let b = noise.coupling(i as f64 * orbit.trajectory.step_s, x, frequency)?;
                    for row in b {
                        for (j, v) in row.iter().enumerate() {
                            scales[j] = scales[j].max(v.norm());
                        }
                    }
                }
                for (column, name) in names.iter().enumerate() {
                    let difference = gap(&start, &end, column);
                    let time_gap = gap(&start, &same, column);
                    let ratio = difference / scales[column].max(f64::MIN_POSITIVE);
                    let record = json!({"grid":grid,"intervals":states.len()-1,"offset_hz":offset,"input_order":order,"input_frequency_hz":frequency,"channel":column,"channel_name":name,
                    "endpoint_l2_gap":difference,"same_state_explicit_time_gap":time_gap,"maximum_endpoint_profile_component":scales[column],"exact_prepared_guard_ratio":ratio,"required_ratio_max":1e-10,"fails_guard":ratio>1e-10});
                    if ratio > 1e-10 && failed.is_none() {
                        failed = Some(record.clone());
                    }
                    channels.push(record);
                }
                if failed.is_some() {
                    break 'frequencies;
                }
            }
        }
        let state_gap = x0
            .iter()
            .zip(last)
            .zip(&request.state_scales)
            .map(|((a, b), s)| ((a - b) / s).abs())
            .fold(0f64, f64::max);
        let current_gap = f0
            .iter()
            .zip(&f1)
            .zip(&request.equation_scales)
            .map(|((a, b), s)| ((a - b) / s).abs())
            .fold(0f64, f64::max);
        let charge_rate_gap = charge
            .iter()
            .zip(&request.equation_scales)
            .map(|(q, s)| (q / (orbit.period_s * s)).abs())
            .fold(0f64, f64::max);
        if first_failure.is_none() {
            first_failure = failed.clone();
        }
        let audit = json!({"grid":grid,"period_s":orbit.period_s,"state_scaled_infinity_gap":state_gap,"network_current_equation_scaled_infinity_gap":current_gap,"charge_over_period_equation_scaled_infinity_gap":charge_rate_gap,"first_failing_profile":failed,"channels":channels});
        save(&root.join(format!("grid-{grid}.json")), &audit)?;
        audits.push(audit);
    }
    let finest = orbits.last().ok_or("orbits absent")?;
    let tr = &finest.trajectory;
    let gamma = 2. - 2_f64.sqrt();
    let h = tr.step_s;
    let derivative = tr.states[0]
        .iter()
        .zip(&tr.stage_states[0])
        .zip(&tr.states[1])
        .map(|((a, z), b)| ((z - a) / (gamma * (1. - gamma)) - gamma / (1. - gamma) * (b - a)) / h)
        .collect::<Vec<_>>();
    let total = model.operating_limits(&tr.states[0], &derivative)?;
    save(
        &root.join("initial-derivative-and-device-total-currents.json"),
        &json!({"state_physical":tr.states[0],"derivative_physical_per_s":derivative,"period_s":finest.period_s,"convention":"one-sided quadratic from actual x0,xgamma,x1; approximate continuous derivative","device_total_current_and_stress_observations":total}),
    )?;
    save(
        &root.join("RESULT.json"),
        &json!({"completed":true,"diagnostic_only":true,"no_actual_flows_executed":true,"no_periodicity_threshold_or_state_changed":true,"first_failing_profile":first_failure,"grids":audits,"wall_s":begun.elapsed().as_secs_f64()}),
    )?;
    println!("{}", root.display());
    Ok(())
}
