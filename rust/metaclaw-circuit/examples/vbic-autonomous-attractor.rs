//! Independent nonlinear-flow check of one saved actual-device Floquet mode.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, OperatingLimit, Result as CircuitResult, job,
    network::Network,
    periodic::{self, PeriodicOrbit, Trajectory},
};
use nalgebra::{DMatrix, DVector};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
fn save(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let mut out = BufWriter::new(
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?,
    );
    serde_json::to_writer(&mut out, value)?;
    out.flush()?;
    Ok(())
}
struct Biased<'a> {
    network: &'a Network,
    bias: &'a [f64],
}
impl DaeModel for Biased<'_> {
    fn linear_state_probes(&self) -> CircuitResult<Vec<metaclaw_circuit::LinearStateProbe>> {
        self.network.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.network.current_with_probes(x, probes, out)?;
        for (value, bias) in out.iter_mut().zip(self.bias) {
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
    fn charge(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.network.charge(x, out)
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.network.charge_increment(a, b, out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> CircuitResult<()> {
        self.network.current(x, out)?;
        for (v, b) in out.iter_mut().zip(self.bias) {
            *v -= b;
        }
        Ok(())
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
fn inspect(model: &Biased<'_>, trajectory: &Trajectory, equation_scales: &[f64]) -> Result<Value> {
    let g = 2. - 2_f64.sqrt();
    let beta = (1. - g) / (2. - g);
    let r = (1. - g).powi(2) / (g * (2. - g));
    let h = trajectory.step_s;
    let n = model.dimension();
    let mut checked = 0;
    let mut maximum = 0f64;
    let mut check = |x: &[f64], dx: Vec<f64>| -> Result<()> {
        for limit in model.operating_limits(x, &dx)? {
            checked += 1;
            if !limit.within_model_domain {
                return Err(format!(
                    "physical perturbation left model domain: {}",
                    limit.observations
                )
                .into());
            }
        }
        Ok(())
    };
    let a = &trajectory.states[0];
    let z = &trajectory.stage_states[0];
    let b = &trajectory.states[1];
    check(
        a,
        (0..n)
            .map(|j| ((z[j] - a[j]) / (g * (1. - g)) - g / (1. - g) * (b[j] - a[j])) / h)
            .collect(),
    )?;
    for (i, z) in trajectory.stage_states.iter().enumerate() {
        let a = &trajectory.states[i];
        let b = &trajectory.states[i + 1];
        check(
            z,
            (0..n)
                .map(|j| {
                    ((2. * g - 1.) / (g * (g - 1.)) * (z[j] - a[j]) + g / (1. - g) * (b[j] - a[j]))
                        / h
                })
                .collect(),
        )?;
        check(
            b,
            (0..n)
                .map(|j| ((b[j] - z[j]) - r * (z[j] - a[j])) / (beta * h))
                .collect(),
        )?;
        let mut qa = vec![0.; n];
        let mut qb = qa.clone();
        let mut fa = qa.clone();
        let mut fz = qa.clone();
        let mut fb = qa.clone();
        model.charge_increment(a, z, &mut qa)?;
        model.charge_increment(z, b, &mut qb)?;
        model.current(a, &mut fa)?;
        model.current(z, &mut fz)?;
        model.current(b, &mut fb)?;
        for j in 0..n {
            maximum =
                maximum.max(((qa[j] / (g * h) + 0.5 * (fa[j] + fz[j])) / equation_scales[j]).abs());
            maximum = maximum
                .max((((qb[j] - r * qa[j]) / (beta * h) + fb[j]) / equation_scales[j]).abs());
        }
    }
    Ok(
        json!({"checked_device_samples":checked,"checked_state_samples":trajectory.states.len()+trajectory.stage_states.len(),"continuous_time_domain_bound":false,"maximum_fresh_original_equation_scaled_infinity_residual":maximum}),
    )
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err("usage: vbic-autonomous-attractor REQUEST RESULT_OR_FAILURE NEW_OUT".into());
    }
    let request: job::Request = read(Path::new(&args[0]))?;
    let value: Value = read(Path::new(&args[1]))?;
    let job::Analysis::AutonomousRf { request: spec } = &request.analysis else {
        return Err("autonomous request required".into());
    };
    if request.em.is_some() {
        return Err("exact lumped request required".into());
    }
    let partial = if value["status"] == "failed" {
        &value["numerical_receipt"]["partial"]
    } else {
        &value["result"]
    };
    let orbits: Vec<PeriodicOrbit> = serde_json::from_value(partial["orbits"].clone())?;
    let orbit = orbits.last().ok_or("fine orbit absent")?;
    let n = request.network.dimension();
    let count = orbit.trajectory.states.len() - 1;
    if count != 1024 || spec.options.time.method != periodic::IntegrationMethod::TrBdf2 {
        return Err("frozen actual fine grid/method differs".into());
    }
    let root = Path::new(&args[2]);
    std::fs::create_dir(root)?;
    let begun = Instant::now();
    let model = Biased {
        network: &request.network,
        bias: &spec.dc_source,
    };
    periodic::validate_periodic_orbit(&model, orbit, &spec.options.time)?;
    let result = periodic::floquet(&model, orbit, &spec.options.time)?;
    let lambda = result
        .multipliers
        .iter()
        .filter(|z| {
            z.im.abs() < 1e-8
                && (z.re - 1.).abs() >= 1e-4
                && z.re.abs() < 0.9999
                && z.re.abs() > 1e-3
        })
        .max_by(|a, b| a.norm().total_cmp(&b.norm()))
        .ok_or("required real stable transverse mode absent")?
        .re;
    let matrix = DMatrix::from_fn(n, n, |i, j| {
        result.monodromy[(i, j)] * request.state_scales[j] / request.state_scales[i]
    });
    let null = &matrix - DMatrix::identity(n, n) * lambda;
    let right_vt = null
        .clone()
        .svd(false, true)
        .v_t
        .ok_or("right SVD absent")?;
    let left_vt = null
        .transpose()
        .svd(false, true)
        .v_t
        .ok_or("left SVD absent")?;
    let right = DVector::from_iterator(n, right_vt.row(n - 1).iter().copied());
    let mut left = DVector::from_iterator(n, left_vt.row(n - 1).iter().copied());
    let product = left.dot(&right);
    if product.abs() < 1e-6 {
        return Err("mode projection ill-conditioned".into());
    }
    left /= product;
    let right_residual = (&null * &right).norm();
    let left_residual = (null.transpose() * &left).norm();
    if right_residual.max(left_residual) > 1e-8 * matrix.norm().max(1.) {
        return Err("eigenvector residual unresolved".into());
    }
    save(
        &root.join("mode.json"),
        &json!({"multiplier":lambda,"right_normalized_state_direction":right.as_slice(),"left_normalized_state_readout":left.as_slice(),"normalization":left.dot(&right),"right_residual":right_residual,"left_residual":left_residual,"source_period_s":orbit.period_s}),
    )?;
    let zero = |_: f64, out: &mut [f64]| {
        out.fill(0.);
        Ok(())
    };
    let mut levels = Vec::new();
    for (level, epsilon) in [1e-4, 3e-5].into_iter().enumerate() {
        let mut pair = Vec::new();
        let mut work = Vec::new();
        for (sign, label) in [(1., "plus"), (-1., "minus")] {
            if begun.elapsed().as_secs_f64() > 120. {
                return Err("prospective120s flow cap reached".into());
            }
            let initial = orbit.trajectory.states[0]
                .iter()
                .enumerate()
                .map(|(j, x)| x + sign * epsilon * request.state_scales[j] * right[j])
                .collect::<Vec<_>>();
            let start = Instant::now();
            let trajectory = periodic::transient(
                &model,
                &zero,
                &initial,
                0.,
                6. * orbit.period_s,
                6 * count,
                &spec.options.time,
            )?;
            save(
                &root.join(format!("level-{level}-{label}-trajectory.json")),
                &trajectory,
            )?;
            let domain = inspect(&model, &trajectory, &request.equation_scales)?;
            if domain["maximum_fresh_original_equation_scaled_infinity_residual"]
                .as_f64()
                .unwrap()
                > spec.options.time.newton.absolute_tolerance
            {
                return Err("fresh original equation gate failed".into());
            }
            work.push(json!({"sign":sign,"wall_s":start.elapsed().as_secs_f64(),"nonlinear_iterations":trajectory.nonlinear_iterations,"maximum_step_equation_residual":trajectory.maximum_step_equation_residual,"sampled_domain":domain}));
            pair.push(trajectory);
        }
        let amplitudes = (0..=6)
            .map(|period| {
                let index = period * count;
                let delta = DVector::from_iterator(
                    n,
                    (0..n).map(|j| {
                        (pair[0].states[index][j] - pair[1].states[index][j])
                            / (2. * epsilon * request.state_scales[j])
                    }),
                );
                left.dot(&delta)
            })
            .collect::<Vec<_>>();
        let errors = amplitudes
            .iter()
            .enumerate()
            .map(|(k, a)| (a - lambda.powi(k as i32)).abs() / lambda.powi(k as i32).abs())
            .collect::<Vec<_>>();
        let passed = errors.iter().all(|e| *e <= 0.005) && amplitudes[6].abs() < 0.75;
        let record = json!({"epsilon_normalized":epsilon,"amplitudes":amplitudes,"prediction":(0..=6).map(|k|lambda.powi(k)).collect::<Vec<_>>(),"relative_prediction_errors":errors,"work":work,"passed":passed});
        save(&root.join(format!("level-{level}.json")), &record)?;
        levels.push(record);
    }
    let agreement = (0..=6)
        .map(|k| {
            let a = levels[0]["amplitudes"][k].as_f64().unwrap();
            let b = levels[1]["amplitudes"][k].as_f64().unwrap();
            (a - b).abs() / a.abs().max(b.abs()).max(1e-30)
        })
        .fold(0f64, f64::max);
    let passed = levels.iter().all(|r| r["passed"] == true) && agreement <= 0.005;
    save(
        &root.join("RESULT.json"),
        &json!({"completed":true,"passed":passed,"physical_qualified":false,"actual_nonlinear_flows":4,"periods_per_flow":6,"intervals_per_period":count,"multiplier":lambda,"levels":levels,"between_epsilon_relative_error":agreement,"wall_s":begun.elapsed().as_secs_f64()}),
    )?;
    if !passed {
        return Err("independent stable-mode contraction gate failed".into());
    }
    Ok(())
}
