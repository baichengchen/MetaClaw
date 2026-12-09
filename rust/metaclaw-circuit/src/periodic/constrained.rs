//! Index-1 trapezoidal integration with a declared constant charge-row space.
//! Differential rows use TR; left-null algebraic rows use endpoint constraints.
use super::*;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
struct StateSample {
    state: Vec<f64>,
    charge: Vec<f64>,
    current: Vec<f64>,
    charge_jacobian: DMatrix<f64>,
    current_jacobian: DMatrix<f64>,
    checked: Cell<bool>,
}

fn contextual(error: Error, context: &str) -> Error {
    match error {
        Error::NonConverged { stage, residual } => Error::NonConverged {
            stage: format!("{context}: {stage}"),
            residual,
        },
        other => other,
    }
}

pub(super) struct ChargeSplit {
    pub differential: DMatrix<f64>,
    pub algebraic: DMatrix<f64>,
    rank: usize,
    samples: RefCell<Vec<Rc<StateSample>>>,
}
pub(super) fn row_scaled(matrix: &DMatrix<f64>, options: &TimeOptions) -> DMatrix<f64> {
    DMatrix::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
        matrix[(i, j)] / options.equation_scale(i)
    })
}
// Invertible right-column scaling preserves the charge column space exactly.
// It prevents ps electrical storage and ns thermal/storage coordinates from
// being numerically ranked against the largest coupling capacitor alone.
fn equilibrate_columns(matrix: &mut DMatrix<f64>) {
    for column in 0..matrix.ncols() {
        let scale = matrix
            .column(column)
            .iter()
            .fold(0_f64, |v, x| v.max(x.abs()));
        if scale > 0. {
            for row in 0..matrix.nrows() {
                matrix[(row, column)] /= scale;
            }
        }
    }
}
impl ChargeSplit {
    fn sample(
        &self,
        model: &impl DaeModel,
        state: &[f64],
        options: &TimeOptions,
    ) -> Result<Rc<StateSample>> {
        let mut samples = self.samples.borrow_mut();
        if let Some(index) = samples.iter().position(|s| s.state == state) {
            let sample = samples.remove(index);
            samples.push(sample.clone());
            return Ok(sample);
        }
        let (charge, current) = values(model, state)?;
        let (charge_jacobian, current_jacobian) =
            if let Some(entries) = model.analytic_jacobian(state)? {
                crate::derivatives::validate_entries(&entries)?;
                if entries.dimension != state.len() {
                    return Err(Error::Dimension);
                }
                let mut charge = DMatrix::zeros(state.len(), state.len());
                let mut current = DMatrix::zeros(state.len(), state.len());
                for (r, c, v) in entries.charge {
                    charge[(r, c)] += v;
                }
                for (r, c, v) in entries.current {
                    current[(r, c)] += v;
                }
                finite(charge.as_slice())?;
                finite(current.as_slice())?;
                (charge, current)
            } else {
                (
                    model_jacobian(model, state, true, options)?,
                    model_jacobian(model, state, false, options)?,
                )
            };
        let sample = Rc::new(StateSample {
            state: state.to_vec(),
            charge,
            current,
            charge_jacobian,
            current_jacobian,
            checked: Cell::new(false),
        });
        if samples.len() == 4 {
            samples.remove(0);
        }
        samples.push(sample.clone());
        Ok(sample)
    }
    fn increment(
        &self,
        model: &impl DaeModel,
        from: &[f64],
        to: &[f64],
        options: &TimeOptions,
    ) -> Result<Vec<f64>> {
        let old = self.sample(model, from, options)?;
        let new = self.sample(model, to, options)?;
        let mut delta = vec![0.; from.len()];
        if let Some(witness) = model.charge_increment_with_witness(from, to, &mut delta)? {
            witness.validate_against(&old.charge, &new.charge, &delta)?;
        } else {
            model.charge_increment(from, to, &mut delta)?;
            super::check_increment(&delta, &old.charge, &new.charge)?;
        }
        Ok(delta)
    }
    pub fn quantization_certificate(
        &self,
        model: &impl DaeModel,
        old: &[f64],
        new: &[f64],
        h: f64,
        residual: &[f64],
        options: &TimeOptions,
    ) -> Result<Option<RoundoffCertificate>> {
        let Some(cap) = options.maximum_certified_roundoff else {
            return Ok(None);
        };
        let (left, _) = self.matrices(model, old, new, h, options)?;
        let ulps = new
            .iter()
            .map(|x| (f64::EPSILON * x.abs()).max(f64::from_bits(1)))
            .collect::<Vec<_>>();
        let bound = DVector::from_iterator(
            new.len(),
            (0..new.len()).map(|i| {
                (0..new.len())
                    .map(|j| left[(i, j)].abs() * ulps[j])
                    .sum::<f64>()
            }),
        );
        let bound_norm = bound.norm();
        if !bound_norm.is_finite() || bound_norm > cap {
            return Ok(None);
        }
        let direction = left
            .clone()
            .lu()
            .solve(&DVector::from_iterator(
                residual.len(),
                residual.iter().map(|x| -*x),
            ))
            .ok_or(Error::Singular)?;
        finite(direction.as_slice())?;
        let bounded = DVector::from_iterator(
            direction.len(),
            direction.iter().zip(&ulps).map(|(d, u)| d.clamp(-*u, *u)),
        );
        let ratio = bounded
            .iter()
            .zip(&ulps)
            .fold(0_f64, |r, (d, u)| r.max(d.abs() / u));
        let corrected = (DVector::from_column_slice(residual) + left * bounded).norm();
        if !ratio.is_finite()
            || corrected > options.newton.absolute_tolerance
            || residual
                .iter()
                .zip(bound.iter())
                .any(|(r, b)| r.abs() > *b + options.newton.absolute_tolerance)
        {
            return Ok(None);
        }
        Ok(Some(RoundoffCertificate {
            quantization_limited_steps: 1,
            maximum_raw_scaled_residual: norm(residual),
            maximum_coordinate_residual_bound: bound_norm,
            maximum_correction_to_ulp_ratio: ratio,
            maximum_corrected_scaled_residual: corrected,
        }))
    }
    pub fn new(model: &impl DaeModel, state: &[f64], options: &TimeOptions) -> Result<Self> {
        let rank = options.charge_rank.ok_or_else(|| {
            Error::InvalidInput("constrained TR requires explicit charge rank".into())
        })?;
        let n = state.len();
        let q = model_jacobian(model, state, true, options)?;
        let mut normalized = row_scaled(&q, options);
        for col in 0..n {
            normalized
                .column_mut(col)
                .scale_mut(options.state_scale(col));
        }
        equilibrate_columns(&mut normalized);
        let svd = normalized.clone().svd(true, false);
        if rank > n || svd.singular_values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let largest = svd.singular_values.iter().copied().fold(0_f64, f64::max);
        if rank > 0 && svd.singular_values[rank - 1] <= f64::MIN_POSITIVE {
            return Err(Error::Unsupported(
                "declared differential charge rank lost".into(),
            ));
        }
        if svd
            .singular_values
            .iter()
            .skip(rank)
            .any(|v| *v > options.charge_subspace_tolerance * largest.max(f64::MIN_POSITIVE))
        {
            return Err(Error::Unsupported(
                "declared charge rank omits dynamic state".into(),
            ));
        }
        let differential = if options.charge_row_basis.is_empty() {
            let u = svd.u.ok_or(Error::Singular)?;
            let dynamic = u.columns(0, rank);
            dynamic * dynamic.transpose()
        } else {
            let mut basis = DMatrix::from_fn(n, rank, |i, j| {
                options.charge_row_basis[j][i] / options.equation_scale(i)
            });
            equilibrate_columns(&mut basis);
            let directions = basis.svd(true, false);
            if directions.singular_values.iter().any(|s| {
                *s <= options.charge_subspace_tolerance
                    * directions.singular_values[0].max(f64::MIN_POSITIVE)
            }) {
                return Err(Error::InvalidInput(
                    "dependent declared charge output directions".into(),
                ));
            }
            let u = directions.u.ok_or(Error::Singular)?;
            let dynamic = u.columns(0, rank);
            dynamic * dynamic.transpose()
        };
        let algebraic = DMatrix::identity(n, n) - &differential;
        let split = Self {
            differential,
            algebraic,
            rank,
            samples: RefCell::new(Vec::new()),
        };
        split.check(model, state, options)?;
        Ok(split)
    }
    pub fn check(&self, model: &impl DaeModel, state: &[f64], options: &TimeOptions) -> Result<()> {
        let sample = self.sample(model, state, options)?;
        if sample.checked.get() {
            return Ok(());
        }
        let mut q = row_scaled(&sample.charge_jacobian, options);
        for col in 0..q.ncols() {
            q.column_mut(col).scale_mut(options.state_scale(col));
        }
        finite(q.as_slice())?;
        let error = (&self.algebraic * &q).norm() / q.norm().max(f64::MIN_POSITIVE);
        if !error.is_finite() {
            return Err(Error::NonFinite);
        }
        if error > options.charge_subspace_tolerance {
            return Err(Error::Unsupported(
                "charge row space changed; constrained TR does not admit moving constraints".into(),
            ));
        }
        equilibrate_columns(&mut q);
        let svd = q.svd(false, false);
        if self.rank > 0 && svd.singular_values[self.rank - 1] <= f64::MIN_POSITIVE {
            return Err(Error::Unsupported(
                "charge rank changed along trajectory".into(),
            ));
        }
        sample.checked.set(true);
        Ok(())
    }
    pub fn matrices(
        &self,
        model: &impl DaeModel,
        old: &[f64],
        new: &[f64],
        h: f64,
        options: &TimeOptions,
    ) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
        self.check(model, old, options)?;
        self.check(model, new, options)?;
        let old = self.sample(model, old, options)?;
        let new = self.sample(model, new, options)?;
        let q0 = row_scaled(&old.charge_jacobian, options);
        let q1 = row_scaled(&new.charge_jacobian, options);
        let f0 = row_scaled(&old.current_jacobian, options);
        let f1 = row_scaled(&new.current_jacobian, options);
        let left = &self.differential * (&q1 / h + &f1 * 0.5) + &self.algebraic * f1;
        let right = &self.differential * (q0 / h - f0 * 0.5);
        Ok((left, right))
    }
    pub fn source_maps(&self, options: &TimeOptions) -> (DMatrix<f64>, DMatrix<f64>) {
        let n = self.differential.nrows();
        let inverse = DMatrix::from_diagonal(&DVector::from_iterator(
            n,
            (0..n).map(|i| 1. / options.equation_scale(i)),
        ));
        (
            &self.differential * 0.5 * &inverse,
            (&self.differential * 0.5 + &self.algebraic) * inverse,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn residual(
        &self,
        model: &impl DaeModel,
        old: &[f64],
        new: &[f64],
        s0: &[f64],
        s1: &[f64],
        h: f64,
        options: &TimeOptions,
    ) -> Result<Vec<f64>> {
        self.check(model, new, options)?;
        let old_sample = self.sample(model, old, options)?;
        let new_sample = self.sample(model, new, options)?;
        let f0 = &old_sample.current;
        let f1 = &new_sample.current;
        let charge = self.increment(model, old, new, options)?;
        let dynamic = DVector::from_iterator(
            new.len(),
            (0..new.len()).map(|i| {
                (charge[i] / h + 0.5 * (f0[i] + f1[i] - s0[i] - s1[i])) / options.equation_scale(i)
            }),
        );
        let algebraic = DVector::from_iterator(
            new.len(),
            (0..new.len()).map(|i| (f1[i] - s1[i]) / options.equation_scale(i)),
        );
        let result = &self.differential * dynamic + &self.algebraic * algebraic;
        finite(result.as_slice())?;
        Ok(result.as_slice().to_vec())
    }
}

#[cfg(test)]
pub(super) fn legacy_projection_jacobian(
    model: &impl DaeModel,
    original: &[f64],
    projected: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<DMatrix<f64>> {
    let split = ChargeSplit::new(model, original, options)?;
    split.check(model, projected, options)?;
    let q0 = row_scaled(&model_jacobian(model, original, true, options)?, options);
    let q1 = row_scaled(&model_jacobian(model, projected, true, options)?, options);
    let f1 = row_scaled(&model_jacobian(model, projected, false, options)?, options);
    let left = &split.differential * q1 / h + &split.algebraic * f1;
    let right = &split.differential * q0 / h;
    left.lu().solve(&right).ok_or(Error::Singular)
}

// Historical ignored diagnostics keep their original matrix readback. This
// alias is absent from production; shooting uses the executed-branch contract.
#[cfg(test)]
pub(super) fn projection_jacobian(
    model: &impl DaeModel,
    original: &[f64],
    projected: &[f64],
    h: f64,
    options: &TimeOptions,
) -> Result<DMatrix<f64>> {
    legacy_projection_jacobian(model, original, projected, h, options)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_diagnostics(
    model: &impl DaeModel,
    source: &impl TimeSource,
    initial: &[f64],
    start: f64,
    duration: f64,
    count: usize,
    options: &TimeOptions,
    context: Option<crate::periodic_reference::ConstrainedContext<'_>>,
    run: RunDiagnostics<'_>,
) -> Result<Trajectory> {
    let periodic_reference = crate::periodic_reference::admit_constrained(
        model,
        context,
        start,
        duration,
        count,
        options.method,
    )?;
    let n = model.dimension();
    options.admit(n, count)?;
    if initial.len() != n {
        return Err(Error::Dimension);
    }
    options.check_state(initial)?;
    if !start.is_finite()
        || !duration.is_finite()
        || duration <= 0.
        || !(start + duration).is_finite()
    {
        return Err(Error::InvalidInput("constrained TR interval".into()));
    }
    let h = duration / count as f64;
    if h <= 0. || start + h == start {
        return Err(Error::InvalidInput(
            "constrained TR unrepresentable step".into(),
        ));
    }
    let split = ChargeSplit::new(model, initial, options)?;
    let s_initial = forcing(source, start, n)?;
    let physical = |z: &[f64]| {
        z.iter()
            .enumerate()
            .map(|(i, z)| z * options.state_scale(i))
            .collect::<Vec<_>>()
    };
    let guess = initial
        .iter()
        .enumerate()
        .map(|(i, x)| x / options.state_scale(i))
        .collect::<Vec<_>>();
    let project = |z: &[f64]| -> Result<Vec<f64>> {
        let x = physical(z);
        options.check_state(&x)?;
        split.check(model, &x, options)?;
        let (_, f) = values(model, &x)?;
        let charge = charge_increment(model, initial, &x)?;
        let dynamic = DVector::from_iterator(
            n,
            (0..n).map(|i| charge[i] / (h * options.equation_scale(i))),
        );
        let algebraic = DVector::from_iterator(
            n,
            (0..n).map(|i| (f[i] - s_initial[i]) / options.equation_scale(i)),
        );
        Ok(
            (&split.differential * dynamic + &split.algebraic * algebraic)
                .as_slice()
                .to_vec(),
        )
    };
    let projected = {
        let _diagnostic_scope = run.scope(
            DiagnosticPhase::InitialProjection,
            options.method,
            None,
            Some(start),
            Some(h),
        );
        crate::numerics::solve_newton_with_jacobian_diagnostics(
            &guess,
            &options.newton,
            project,
            |z| {
                let x = physical(z);
                let q = row_scaled(&model_jacobian(model, &x, true, options)?, options);
                let f = row_scaled(&model_jacobian(model, &x, false, options)?, options);
                let mut jac = &split.differential * q / h + &split.algebraic * f;
                for j in 0..n {
                    jac.column_mut(j).scale_mut(options.state_scale(j));
                }
                Ok(jac)
            },
            run.session,
        )
    }
    .map_err(|error| contextual(error, "constrained TR initial projection"))?;
    let initial_projected = physical(&projected.state);
    let (_, fp) = values(model, &initial_projected)?;
    let projected_charge = charge_increment(model, initial, &initial_projected)?;
    let scaled_state_change = norm(
        &(0..n)
            .map(|i| (initial_projected[i] - initial[i]) / options.state_scale(i))
            .collect::<Vec<_>>(),
    );
    let scaled_charge_change = norm(
        &(0..n)
            .map(|i| projected_charge[i] / (h * options.equation_scale(i)))
            .collect::<Vec<_>>(),
    );
    let algebraic_residual = (&split.algebraic
        * DVector::from_iterator(
            n,
            (0..n).map(|i| (fp[i] - s_initial[i]) / options.equation_scale(i)),
        ))
    .norm();
    let projection = InitialProjection {
        supplied_state: initial.to_vec(),
        scaled_state_change,
        scaled_charge_change,
        algebraic_residual,
        declared_charge_rank: split.rank,
        execution: Some(super::projection::Execution::capture(
            initial,
            &initial_projected,
            h,
            start,
            count,
            options,
            periodic_reference.as_ref().map(|r| r.context.clone()),
            projected.iterations,
            projected.residual_norm,
        )),
    };
    let mut states = vec![initial_projected];
    let mut max_residual = 0_f64;
    let mut iterations = projected.iterations;
    let mut roundoff = options
        .maximum_certified_roundoff
        .map(|_| RoundoffCertificate::default());
    let mut s0 = s_initial;
    for i in 0..count {
        let old = states.last().expect("initial");
        let s1 = forcing(source, start + (i + 1) as f64 * h, n)?;
        let guess = old
            .iter()
            .enumerate()
            .map(|(i, x)| x / options.state_scale(i))
            .collect::<Vec<_>>();
        let residual = |z: &[f64]| {
            let x = physical(z);
            let raw = split.residual(model, old, &x, &s0, &s1, h, options)?;
            if norm(&raw) > options.newton.absolute_tolerance
                && split
                    .quantization_certificate(model, old, &x, h, &raw, options)?
                    .is_some()
            {
                Ok(vec![0.; n])
            } else {
                Ok(raw)
            }
        };
        let solution = {
            let _diagnostic_scope = run.scope(
                DiagnosticPhase::TrStage,
                options.method,
                Some(i),
                Some(start + (i + 1) as f64 * h),
                Some(h),
            );
            crate::numerics::solve_newton_with_jacobian_diagnostics(
                &guess,
                &options.newton,
                residual,
                |z| {
                    let x = physical(z);
                    let (mut left, _) = split.matrices(model, old, &x, h, options)?;
                    for j in 0..n {
                        left.column_mut(j).scale_mut(options.state_scale(j));
                    }
                    Ok(left)
                },
                run.session,
            )
        }
        .map_err(|error| contextual(error, &format!("constrained TR step {i}")))?;
        let x = physical(&solution.state);
        options.check_state(&x)?;
        let checked = split.residual(model, old, &x, &s0, &s1, h, options)?;
        let error = norm(&checked);
        let certificate = if error > options.newton.absolute_tolerance {
            split.quantization_certificate(model, old, &x, h, &checked, options)?
        } else {
            None
        };
        if let (Some(total), Some(certificate)) = (&mut roundoff, &certificate) {
            total.quantization_limited_steps += 1;
            total.maximum_raw_scaled_residual = total
                .maximum_raw_scaled_residual
                .max(certificate.maximum_raw_scaled_residual);
            total.maximum_coordinate_residual_bound = total
                .maximum_coordinate_residual_bound
                .max(certificate.maximum_coordinate_residual_bound);
            total.maximum_correction_to_ulp_ratio = total
                .maximum_correction_to_ulp_ratio
                .max(certificate.maximum_correction_to_ulp_ratio);
            total.maximum_corrected_scaled_residual = total
                .maximum_corrected_scaled_residual
                .max(certificate.maximum_corrected_scaled_residual);
        }
        let (_, f0) = values(model, old)?;
        let (_, f1) = values(model, &x)?;
        let charge = charge_increment(model, old, &x)?;
        let reference = norm(
            &(0..n)
                .map(|i| {
                    (charge[i] / h)
                        .abs()
                        .max(f0[i].abs())
                        .max(f1[i].abs())
                        .max(s1[i].abs())
                        / options.equation_scale(i)
                })
                .collect::<Vec<_>>(),
        );
        if certificate.is_none()
            && error
                > options
                    .newton
                    .absolute_tolerance
                    .max(options.newton.relative_tolerance * reference)
        {
            return Err(Error::NonConverged {
                stage: "fresh constrained TR differential/algebraic equations".into(),
                residual: error,
            });
        }
        let physical_residual = norm(
            &(0..n)
                .map(|row| charge[row] / h + 0.5 * (f0[row] + f1[row] - s0[row] - s1[row]))
                .collect::<Vec<_>>(),
        );
        max_residual = max_residual.max(physical_residual);
        iterations += solution.iterations;
        states.push(x);
        s0 = s1;
    }
    Ok(Trajectory {
        periodic_reference,
        method: IntegrationMethod::ConstrainedTrapezoidal,
        start_time_s: start,
        step_s: h,
        states,
        maximum_step_equation_residual: max_residual,
        nonlinear_iterations: iterations,
        initial_projection: Some(projection),
        roundoff,
        stage_states: Vec::new(),
    })
}

#[cfg(test)]
mod charge_witness_tests {
    use super::*;
    use crate::charge_increment::Builder;
    #[derive(Default)]
    struct FrozenRow {
        drift: bool,
        charges: Cell<usize>,
        witnesses: Cell<usize>,
        plain: Cell<usize>,
    }
    impl DaeModel for FrozenRow {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            self.charges.set(self.charges.get() + 1);
            out[0] = if x[0] == 0. {
                1.413163998205698e-13 - 1.4147402737808254e-13
            } else {
                1.409624727500288e-13 - 1.4154346506225415e-13
            };
            if self.drift {
                out[0] = out[0].next_up();
            }
            Ok(())
        }
        fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
            out[0] = 0.;
            Ok(())
        }
        fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<crate::JacobianEntries>> {
            Ok(Some(crate::JacobianEntries {
                dimension: 1,
                charge: vec![(0, 0, 1.)],
                current: vec![(0, 0, 1.)],
            }))
        }
        fn charge_increment(&self, _: &[f64], _: &[f64], _: &mut [f64]) -> Result<()> {
            self.plain.set(self.plain.get() + 1);
            Err(Error::Unsupported(
                "fixed-state regression requires Some witness".into(),
            ))
        }
        fn charge_increment_with_witness(
            &self,
            _: &[f64],
            _: &[f64],
            out: &mut [f64],
        ) -> Result<Option<crate::ChargeIncrementWitness>> {
            self.witnesses.set(self.witnesses.get() + 1);
            let mut b = Builder::new(1)?;
            b.stamp(
                0,
                1.413163998205698e-13,
                1.409624727500288e-13,
                -3.539270705410157e-16,
            )?;
            b.stamp(
                0,
                -1.4147402737808254e-13,
                -1.4154346506225415e-13,
                -6.943768417160397e-17,
            )?;
            let witness = b.finish()?;
            witness.write_delta(out)?;
            Ok(Some(witness))
        }
    }
    fn split() -> ChargeSplit {
        ChargeSplit {
            differential: DMatrix::identity(1, 1),
            algebraic: DMatrix::zeros(0, 1),
            rank: 1,
            samples: RefCell::new(Vec::new()),
        }
    }
    #[test]
    fn cached_cancelling_row_requires_some_and_reuses_actual_charge_samples() {
        let model = FrozenRow::default();
        let cache = split();
        let options = ShootingOptions::with_scales(vec![1.]).time;
        let d = cache.increment(&model, &[0.], &[1.], &options).unwrap();
        assert_eq!(d[0].to_bits(), (-4.2336475471261967e-16f64).to_bits());
        let old = cache.sample(&model, &[0.], &options).unwrap();
        let new = cache.sample(&model, &[1.], &options).unwrap();
        assert!(super::super::check_increment(&d, &old.charge, &new.charge).is_err());
        assert_eq!(cache.increment(&model, &[0.], &[1.], &options).unwrap(), d);
        assert_eq!(model.charges.get(), 2);
        assert_eq!(model.witnesses.get(), 2);
        assert_eq!(model.plain.get(), 0);
    }
    #[test]
    fn cached_actual_aggregate_one_bit_drift_refuses() {
        let model = FrozenRow {
            drift: true,
            ..Default::default()
        };
        let options = ShootingOptions::with_scales(vec![1.]).time;
        assert!(
            matches!(split().increment(&model,&[0.],&[1.],&options),Err(Error::InvalidInput(message)) if message=="charge witness differs from actual aggregate")
        );
        assert_eq!(model.plain.get(), 0);
        assert_eq!(model.charges.get(), 2);
    }
}
