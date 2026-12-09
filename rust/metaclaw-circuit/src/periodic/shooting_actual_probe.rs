//! Ignored, opt-in diagnostics of an unchanged retained actual-device request.
//! The observer is absent in production and inactive in ordinary unit tests.
use super::*;
use crate::{JacobianEntries, OperatingLimit, job, network::Network};
use serde_json::{Value, json};
use std::{
    cell::Cell,
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};
type ProbeResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Clone)]
struct Captured {
    initial: Vec<f64>,
    trajectory: Trajectory,
    transition: DMatrix<f64>,
    period_column: DVector<f64>,
}
struct Trace {
    dimension: usize,
    steps: usize,
    points: Vec<Value>,
    last: Option<Captured>,
}
thread_local! { static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) }; }
pub(super) fn observe(
    dimension: usize,
    trajectory: &Trajectory,
    initial: &[f64],
    options: &TimeOptions,
    transition: &DMatrix<f64>,
    period_column: &DVector<f64>,
) {
    TRACE.with(|cell| {
        let mut held = cell.borrow_mut();
        let Some(trace) = held.as_mut() else { return; };
        if trace.dimension != dimension || trajectory.states.len() != trace.steps + 1 { return; }
        trace.points.push(json!({"initial_physical_state":initial,"period_s":trajectory.step_s * trace.steps as f64,
            "closure_scaled_l2":norm(&scaled_difference(trajectory.states.last().expect("nonempty"),initial,&options.state_scales))}));
        trace.last = Some(Captured {initial:initial.to_vec(),trajectory:trajectory.clone(),transition:transition.clone(),period_column:period_column.clone()});
    });
}
struct Model {
    network: Network,
    bias: Vec<f64>,
    calls: Cell<[usize; 4]>,
}
impl Model {
    fn tick(&self, index: usize) {
        let mut counts = self.calls.get();
        counts[index] += 1;
        self.calls.set(counts);
    }
}
impl DaeModel for Model {
    fn dimension(&self) -> usize {
        self.network.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.tick(0);
        self.network.charge(x, out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.tick(1);
        self.network.current(x, out)?;
        for (f, b) in out.iter_mut().zip(&self.bias) {
            *f -= b;
        }
        Ok(())
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
        self.tick(3);
        self.network.charge_increment(a, b, out)
    }
    fn nonlinear_charge_remainder(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<bool> {
        self.network.nonlinear_charge_remainder(a, b, out)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        self.tick(2);
        self.network.analytic_jacobian(x)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        self.network.operating_limits(x, dx)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.network.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.network.admit_time_domain()
    }
    fn admit_envelope(&self) -> Result<()> {
        self.network.admit_envelope()
    }
    fn admit_envelope_band(&self, f: &[f64], offset: &[f64]) -> Result<()> {
        self.network.admit_envelope_band(f, offset)
    }
}
fn save(path: &Path, value: &impl serde::Serialize) -> ProbeResult<()> {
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
fn matrix_value(a: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)]).collect())
        .collect()
}
fn residual(
    initial: &[f64],
    trajectory: &Trajectory,
    scales: &[f64],
    reference: &[f64],
    normal: &[f64],
) -> DVector<f64> {
    let mut r = scaled_difference(trajectory.states.last().expect("nonempty"), initial, scales);
    r.push(
        initial
            .iter()
            .zip(reference)
            .zip(normal)
            .zip(scales)
            .map(|(((&x, &reference), &a), &s)| a * (x - reference) / s)
            .sum::<f64>()
            / norm(normal),
    );
    DVector::from_vec(r)
}
fn spectral_norm(a: &DMatrix<f64>) -> f64 {
    a.clone()
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .fold(0f64, f64::max)
}

fn projection_and_equation_diagnostics(
    model: &impl DaeModel,
    captured: &Captured,
    options: &TimeOptions,
) -> ProbeResult<Value> {
    let n = model.dimension();
    let h = captured.trajectory.step_s;
    let projected = &captured.trajectory.states[0];
    let split = super::super::constrained::ChargeSplit::new(model, &captured.initial, options)?;
    let mut c = super::super::constrained::row_scaled(
        &model_jacobian(model, projected, true, options)?,
        options,
    ) / (super::super::trbdf2::GAMMA * h);
    let mut g = super::super::constrained::row_scaled(
        &model_jacobian(model, projected, false, options)?,
        options,
    );
    for j in 0..n {
        c.column_mut(j).scale_mut(options.state_scale(j));
        g.column_mut(j).scale_mut(options.state_scale(j));
    }
    let left = &split.differential * &c + &split.algebraic * &g;
    let singular = left.clone().svd(false, false).singular_values;
    let min = singular.iter().copied().fold(f64::INFINITY, f64::min);
    let max = singular.iter().copied().fold(0f64, f64::max);
    let condition = (max / min).is_finite().then_some(max / min);
    let projection_jac = super::super::constrained::projection_jacobian(
        model,
        &captured.initial,
        projected,
        h,
        options,
    )?;
    let mut original_stage = 0f64;
    let mut projected_stage = 0f64;
    let mut endpoint = 0f64;
    let mut algebraic = 0f64;
    for (i, z) in captured.trajectory.stage_states.iter().enumerate() {
        let old = &captured.trajectory.states[i];
        let new = &captured.trajectory.states[i + 1];
        let charge = charge_increment(model, old, z)?;
        let (_, f0) = values(model, old)?;
        let (_, fz) = values(model, z)?;
        let full = DVector::from_iterator(
            n,
            (0..n).map(|j| {
                (charge[j] / (super::super::trbdf2::GAMMA * h) + 0.5 * (f0[j] + fz[j]))
                    / options.equation_scale(j)
            }),
        );
        original_stage = original_stage.max(full.amax());
        let projected_r = split.residual(
            model,
            old,
            z,
            &vec![0.; n],
            &vec![0.; n],
            super::super::trbdf2::GAMMA * h,
            options,
        )?;
        projected_stage =
            projected_stage.max(projected_r.iter().map(|x| x.abs()).fold(0f64, f64::max));
        let f = DVector::from_iterator(n, (0..n).map(|j| fz[j] / options.equation_scale(j)));
        algebraic = algebraic.max((&split.algebraic * f).amax());
        let residual =
            super::super::trbdf2::endpoint_residual(model, old, z, new, &vec![0.; n], h, options)?;
        endpoint = endpoint.max(residual.iter().map(|x| x.abs()).fold(0f64, f64::max));
    }
    let identity = DMatrix::identity(n, n);
    Ok(
        json!({"diagnostic_only":true,"initial_projection_report":captured.trajectory.initial_projection,
        "initial_projection_left_scaled_matrix":matrix_value(&left),"initial_projection_left_singular_values":singular.as_slice(),
        "initial_projection_condition_2":condition,"condition_times_machine_epsilon_indicator":condition.map(|x|x*f64::EPSILON),
        "initial_projection_physical_state_jacobian":matrix_value(&projection_jac),
        "differential_projector_idempotence_defect":(&split.differential*&split.differential-&split.differential).norm(),
        "algebraic_projector_idempotence_defect":(&split.algebraic*&split.algebraic-&split.algebraic).norm(),
        "complementarity_defect":(&split.differential+&split.algebraic-identity).norm(),
        "algebraic_times_charge_relative_defect":(&split.algebraic*&c).norm()/c.norm().max(f64::MIN_POSITIVE),
        "maximum_original_full_TR_stage_residual":original_stage,"maximum_projected_TR_stage_residual":projected_stage,
        "maximum_full_BDF_endpoint_residual":endpoint,"maximum_projected_algebraic_stage_residual":algebraic,
        "roundoff_indicators_are_not_acceptance_certificates":true}),
    )
}

#[test]
#[ignore = "manual retained actual37-state autonomous derivative probe; requires explicit input/output"]
fn actual_full_state_autonomous_fd_probe() -> ProbeResult<()> {
    let path = std::env::var("METACLAW_ACTUAL_AUTONOMOUS_PROBE_INPUT")?;
    let output = std::env::var("METACLAW_ACTUAL_AUTONOMOUS_PROBE_OUTPUT")?;
    let root = Path::new(&output);
    std::fs::create_dir(root)?;
    let request: job::Request = serde_json::from_reader(BufReader::new(File::open(&path)?))?;
    if request.em.is_some() {
        return Err("probe requires the frozen lumped physical model".into());
    }
    let job::Analysis::AutonomousRf { request: spec } = request.analysis else {
        return Err("autonomous request required".into());
    };
    let n = request.network.dimension();
    if n != 37 || spec.steps_per_period != 256 {
        return Err("frozen37-state/256-step request required".into());
    }
    let model = Model {
        network: request.network,
        bias: spec.dc_source.clone(),
        calls: Cell::new([0; 4]),
    };
    let started = Instant::now();
    TRACE.with(|cell| {
        *cell.borrow_mut() = Some(Trace {
            dimension: n,
            steps: spec.steps_per_period,
            points: vec![],
            last: None,
        })
    });
    let replay = autonomous_pss(
        &model,
        &spec.initial,
        spec.initial_period_s,
        spec.period_bounds_s,
        &spec.phase_reference,
        &spec.phase_normal,
        spec.steps_per_period,
        &spec.options,
    );
    let trace = TRACE
        .with(|cell| cell.borrow_mut().take())
        .expect("probe activated");
    save(
        &root.join("newton-trace.json"),
        &json!({"points":trace.points,"replay_result":match &replay {Ok(orbit)=>json!({"converged":true,"period_s":orbit.period_s,"closure_norm":orbit.closure_norm}),Err(error)=>json!({"converged":false,"error":error.to_string()})},"wall_s":started.elapsed().as_secs_f64(),"calls":model.calls.get()}),
    )?;
    let point = trace
        .last
        .ok_or("no actual autonomous Newton linearization captured")?;
    save(&root.join("stalled-trajectory.json"), &point.trajectory)?;
    let period = point.trajectory.step_s * spec.steps_per_period as f64;
    let [lo, hi] = spec.period_bounds_s;
    let fraction = (period - lo) / (hi - lo);
    let period_logit_derivative = (hi - lo) * fraction * (1. - fraction);
    let factor = period_logit_derivative / period;
    let scales = &spec.options.state_scales;
    let mut analytic = DMatrix::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            analytic[(i, j)] =
                (point.transition[(i, j)] - if i == j { 1. } else { 0. }) * scales[j] / scales[i];
        }
        analytic[(i, n)] = point.period_column[i] * period_logit_derivative / scales[i];
        analytic[(n, i)] = spec.phase_normal[i] / norm(&spec.phase_normal);
    }
    let base = residual(
        &point.initial,
        &point.trajectory,
        scales,
        &spec.phase_reference,
        &spec.phase_normal,
    );
    save(
        &root.join("analytic.json"),
        &json!({"initial_physical_state":point.initial,"period_s":period,"options":spec.options,"period_logit_derivative":period_logit_derivative,
        "augmented_residual":base.as_slice(),"augmented_jacobian":matrix_value(&analytic),"physical_transition":matrix_value(&point.transition),"physical_period_column":point.period_column.as_slice()}),
    )?;
    if std::env::var("METACLAW_ACTUAL_AUTONOMOUS_CAPTURE_ONLY").as_deref() == Ok("1") {
        save(
            &root.join("projection-and-equations.json"),
            &projection_and_equation_diagnostics(&model, &point, &spec.options.time)?,
        )?;
        save(
            &root.join("RESULT.json"),
            &json!({"completed":true,"capture_only":true,"diagnostic_only":true,
            "replayed_first_orbit_converged":replay.is_ok(),"replay_error":replay.err().map(|e|e.to_string()),
            "actual_period_s":period,"augmented_residual_infinity":base.amax(),"calls":model.calls.get(),
            "wall_s":started.elapsed().as_secs_f64(),"finite_difference_sweep_executed":false,"production_change":false}),
        )?;
        return Ok(());
    }
    let zero = |_: f64, out: &mut [f64]| {
        out.fill(0.);
        Ok(())
    };
    let narrow = std::env::var("METACLAW_ACTUAL_AUTONOMOUS_NARROW_PROBE").as_deref() == Ok("1");
    let probed_columns = if narrow {
        vec![14, n]
    } else {
        (0..=n).collect::<Vec<_>>()
    };
    let mut finite_differences = Vec::new();
    for (level, epsilon) in [1e-4, 3e-5, 1e-5].into_iter().enumerate() {
        let mut matrix = if narrow {
            analytic.clone()
        } else {
            DMatrix::zeros(n + 1, n + 1)
        };
        for &column in &probed_columns {
            let mut pair = Vec::new();
            for (sign, label) in [(1., "plus"), (-1., "minus")] {
                let mut initial = point.initial.clone();
                let mut duration = period;
                if column < n {
                    initial[column] += sign * epsilon * scales[column];
                } else {
                    duration *= 1. + sign * epsilon;
                }
                let flow = transient(
                    &model,
                    &zero,
                    &initial,
                    0.,
                    duration,
                    spec.steps_per_period,
                    &spec.options.time,
                )?;
                let r = residual(
                    &initial,
                    &flow,
                    scales,
                    &spec.phase_reference,
                    &spec.phase_normal,
                );
                save(
                    &root.join(format!("fd-{level}-{column}-{label}.json")),
                    &flow,
                )?;
                pair.push(r);
            }
            let multiplier = if column == n { factor } else { 1. };
            let d = (&pair[0] - &pair[1]) * (multiplier / (2. * epsilon));
            matrix.set_column(column, &d);
            save(
                &root.join(format!("fd-column-{level}-{column}.json")),
                &json!({"column":column,"epsilon":epsilon,"augmented_jacobian_column":d.as_slice(),"calls":model.calls.get(),"wall_s":started.elapsed().as_secs_f64()}),
            )?;
            eprintln!(
                "actual autonomous FD level{level} column{column}/{n}, elapsed{:.3}s",
                started.elapsed().as_secs_f64()
            );
        }
        save(
            &root.join(format!("fd-matrix-{level}.json")),
            &json!({"epsilon":epsilon,"augmented_jacobian":matrix_value(&matrix),"probed_columns":probed_columns,"unprobed_columns_are_analytic_placeholders":narrow}),
        )?;
        finite_differences.push(matrix);
    }
    let fine = &finite_differences[2];
    let medium = &finite_differences[1];
    let coarse = &finite_differences[0];
    let mut columns = Vec::new();
    let mut every_column_resolved = true;
    let mut every_resolved_column_agrees = true;
    for &column in &probed_columns {
        let scale = analytic
            .column(column)
            .amax()
            .max(fine.column(column).amax())
            .max(1.);
        let prior = (coarse.column(column) - medium.column(column)).amax() / scale;
        let last = (medium.column(column) - fine.column(column)).amax() / scale;
        let error = (analytic.column(column) - fine.column(column)).amax() / scale;
        let resolved = last <= 2e-4 && (last <= 0.5 * prior || prior <= 2e-4);
        let agrees = error + 2. * last <= 1e-3;
        every_column_resolved &= resolved;
        every_resolved_column_agrees &= !resolved || agrees;
        columns.push(json!({"column":column,"period_logit_column":column==n,"mixed_scale":scale,"coarse_to_medium_indicator":prior,"medium_to_fine_indicator":last,"analytic_to_fine_error":error,"fd_resolved":resolved,"resolved_agreement":resolved&&agrees}));
    }
    let singular = analytic.clone().svd(false, false).singular_values;
    let sigma_min = singular.iter().copied().fold(f64::INFINITY, f64::min);
    let sigma_max = singular.iter().copied().fold(0f64, f64::max);
    let fd_uncertainty = 2. * spectral_norm(&(fine - medium));
    let discrepancy = spectral_norm(&(&analytic - fine));
    let amplification = (discrepancy + fd_uncertainty) / sigma_min;
    let inverse_resolved = amplification < 0.1;
    let direction = analytic.clone().lu().solve(&(-&base));
    let direction_indicator = direction.as_ref().map(|v| {
        (((&analytic - fine) * v).amax() + 2. * ((fine - medium) * v).amax())
            / base.amax().max(1e-9)
    });
    let summary = json!({"completed":true,"diagnostic_only":true,"narrow_subset_only":narrow,"probed_columns":probed_columns,"unprobed_fd_columns_are_analytic_placeholders":narrow,"full_matrix_fd_qualification":!narrow&&every_column_resolved&&every_resolved_column_agrees&&inverse_resolved,"replayed_first_orbit_converged":replay.is_ok(),"replay_error":replay.err().map(|e|e.to_string()),"actual_stalled_period_s":period,"residual_infinity":base.amax(),"columns":columns,
        "every_column_fd_resolved":every_column_resolved,"every_resolved_column_agrees":every_resolved_column_agrees,"singular_values":singular.as_slice(),"condition_2":sigma_max/sigma_min,
        "spectral_norm_analytic_fd_discrepancy":discrepancy,"empirical_fd_uncertainty_2x_last_change":fd_uncertainty,"amplified_inverse_perturbation_indicator":if narrow {None}else{Some(amplification)},"inverse_step_resolved":if narrow {None}else{Some(inverse_resolved)},
        "newton_action_uncertainty_relative_to_residual":direction_indicator,"diagnosis":if narrow {
            if every_column_resolved&&every_resolved_column_agrees {"selected state/period columns agree; full matrix not evaluated"}else{"selected columns unresolved or disagree; full matrix not evaluated"}
        }else if !every_resolved_column_agrees {"resolved derivative disagreement"}else if !every_column_resolved||!inverse_resolved {"inconclusive for unresolved/ill-conditioned modes"}else{"actual augmented Jacobian agrees with independent finite differences at frozen resolution"},
        "empirical_fd_indicators_are_formal_error_bounds":false,"full_model_api_calls":{"charge":model.calls.get()[0],"current":model.calls.get()[1],"analytic_jacobian":model.calls.get()[2],"charge_increment":model.calls.get()[3]},"wall_s":started.elapsed().as_secs_f64(),"production_solver_or_tolerances_changed":false});
    save(&root.join("RESULT.json"), &summary)?;
    eprintln!("{}", serde_json::to_string(&summary)?);
    Ok(())
}
