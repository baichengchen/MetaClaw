use crate::{DaeModel, Error, Result, hb};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RefinedSolution {
    /// Earlier numerical approximations are initial guesses only; every final
    /// AFT/order test remains independent and unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub continuation_history: Vec<serde_json::Value>,
    #[serde(default)]
    pub base_lattice: Option<hb::Lattice>,
    pub lattice: hb::Lattice,
    pub spectrum: hb::Spectrum,
    pub low_order_aft_indicator: f64,
    pub high_order_aft_indicator: f64,
    pub harmonic_indicator: f64,
    pub reports: Vec<hb::AcceleratedReport>,
}
pub fn embed(
    old: &hb::Lattice,
    state: &hb::Spectrum,
    new: &hb::Lattice,
    limits: &hb::AcceleratedLimits,
) -> Result<hb::Spectrum> {
    if old.fundamentals_hz != new.fundamentals_hz {
        return Err(Error::InvalidInput("refinement changed carriers".into()));
    }
    let before = old.modes_accelerated(limits)?;
    let after = new.modes_accelerated(limits)?;
    if state.coefficients.len() != state.dimension * before.len() {
        return Err(Error::Dimension);
    }
    let mut result = hb::Spectrum::zeros_accelerated(state.dimension, new, limits)?;
    for (i, mode) in after.iter().enumerate() {
        if let Some(j) = before.iter().position(|m| m == mode) {
            for s in 0..state.dimension {
                result.coefficients[s * after.len() + i] = state.coefficients[s * before.len() + j];
            }
        }
    }
    Ok(result)
}
pub fn indicator(
    old: &hb::Lattice,
    a: &hb::Spectrum,
    new: &hb::Lattice,
    b: &hb::Spectrum,
    limits: &hb::AcceleratedLimits,
) -> Result<f64> {
    if a.dimension != b.dimension {
        return Err(Error::Dimension);
    }
    let a = embed(old, a, new, limits)?;
    let mut difference = 0f64;
    let mut reference = 0f64;
    for (a, b) in a.coefficients.iter().zip(&b.coefficients) {
        difference = difference.hypot((Complex64::from(*a) - Complex64::from(*b)).norm());
        reference = reference.hypot(Complex64::from(*b).norm());
    }
    let value = difference / reference.max(1e-30);
    if !value.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(value)
}
pub fn refine(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    aft_tolerance: f64,
    harmonic_tolerance: f64,
) -> Result<RefinedSolution> {
    refine_observed(
        model,
        lattice,
        source,
        options,
        initial,
        [aft_tolerance, harmonic_tolerance],
        None,
    )
}
pub(crate) fn refine_observed(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    tolerances: [f64; 2],
    progress: Option<&mut hb::ProgressSession<'_>>,
) -> Result<RefinedSolution> {
    let high_orders = lattice
        .orders
        .iter()
        .map(|k| {
            k.checked_mul(2)
                .and_then(|k| k.checked_add(1))
                .ok_or(Error::Budget)
        })
        .collect::<Result<Vec<_>>>()?;
    refine_to_observed(
        model,
        lattice,
        source,
        options,
        initial,
        &high_orders,
        tolerances,
        progress,
    )
}
/// Explicit higher orders preserve finite-band coverage. Every carrier axis
/// must grow, and both old/new orders independently double the actual AFT grid.
pub fn refine_to(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    higher_orders: &[usize],
    tolerances: [f64; 2],
) -> Result<RefinedSolution> {
    refine_to_observed(
        model,
        lattice,
        source,
        options,
        initial,
        higher_orders,
        tolerances,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_to_observed(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    higher_orders: &[usize],
    tolerances: [f64; 2],
    mut progress: Option<&mut hb::ProgressSession<'_>>,
) -> Result<RefinedSolution> {
    let [aft_tolerance, harmonic_tolerance] = tolerances;
    if [aft_tolerance, harmonic_tolerance]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0. || *v >= 1.)
    {
        return Err(Error::InvalidInput("refinement tolerances".into()));
    }
    let limits = &options.limits;
    if higher_orders.len() != lattice.orders.len()
        || higher_orders
            .iter()
            .zip(&lattice.orders)
            .any(|(high, low)| high <= low)
    {
        return Err(Error::InvalidInput(
            "every refined harmonic order must strictly increase".into(),
        ));
    }
    let high_orders = higher_orders.to_vec();
    let high_aft = lattice.oversample.checked_mul(2).ok_or(Error::Budget)?;
    let low_dense = hb::Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        lattice.orders.clone(),
        high_aft,
        limits,
    )?;
    let high = hb::Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        high_orders.clone(),
        lattice.oversample,
        limits,
    )?;
    let high_dense = hb::Lattice::new_accelerated(
        lattice.fundamentals_hz.clone(),
        high_orders,
        high_aft,
        limits,
    )?;
    let mut reports = Vec::new();
    let mut solve = |l: &hb::Lattice,
                     drive: &hb::Spectrum,
                     seed: Option<&hb::Spectrum>|
     -> Result<hb::Spectrum> {
        let report = if let Some(progress) = progress.as_deref_mut() {
            hb::solve_accelerated_with_progress(model, l, drive, options, seed, progress)?
        } else {
            hb::solve_accelerated(model, l, drive, options, seed)?
        };
        let solution = report.solution.as_ref().map(|s| s.spectrum.clone());
        reports.push(report);
        solution.ok_or_else(|| Error::AnalysisFailure {
            stage: "HB characterization refinement failed".into(),
            receipt: serde_json::json!({"reports":reports}),
        })
    };
    let base = solve(lattice, source, initial)?;
    let source_low = embed(lattice, source, &low_dense, limits)?;
    let low_seed = embed(lattice, &base, &low_dense, limits)?;
    let low = solve(&low_dense, &source_low, Some(&low_seed))?;
    let source_high = embed(lattice, source, &high, limits)?;
    let high_seed = embed(&low_dense, &low, &high, limits)?;
    let high_state = solve(&high, &source_high, Some(&high_seed))?;
    let source_dense = embed(lattice, source, &high_dense, limits)?;
    let dense_seed = embed(&high, &high_state, &high_dense, limits)?;
    let result = solve(&high_dense, &source_dense, Some(&dense_seed))?;
    let low_aft = indicator(lattice, &base, &low_dense, &low, limits)?;
    let high_aft_indicator = indicator(&high, &high_state, &high_dense, &result, limits)?;
    let harmonic = indicator(&low_dense, &low, &high_dense, &result, limits)?;
    if low_aft > aft_tolerance
        || high_aft_indicator > aft_tolerance
        || harmonic > harmonic_tolerance
    {
        return Err(Error::AnalysisFailure {
            stage: "independent AFT/order refinement gate failed".into(),
            receipt: serde_json::json!({"low_order_aft_indicator":low_aft,"high_order_aft_indicator":high_aft_indicator,"harmonic_indicator":harmonic,"reports":reports}),
        });
    }
    Ok(RefinedSolution {
        continuation_history: Vec::new(),
        base_lattice: Some(lattice.clone()),
        lattice: high_dense,
        spectrum: result,
        low_order_aft_indicator: low_aft,
        high_order_aft_indicator: high_aft_indicator,
        harmonic_indicator: harmonic,
        reports,
    })
}

/// A finite, explicit order ladder. Only a normally completed four-solution
/// refinement refusal can advance. Solver/domain/resource failures stop here.
#[allow(clippy::too_many_arguments)]
pub fn refine_ladder(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    higher_orders: &[Vec<usize>],
    tolerances: [f64; 2],
) -> Result<RefinedSolution> {
    refine_ladder_observed(
        model,
        lattice,
        source,
        options,
        initial,
        higher_orders,
        tolerances,
        None,
    )
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn refine_ladder_observed(
    model: &impl DaeModel,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    options: &hb::AcceleratedOptions,
    initial: Option<&hb::Spectrum>,
    higher_orders: &[Vec<usize>],
    tolerances: [f64; 2],
    mut progress: Option<&mut hb::ProgressSession<'_>>,
) -> Result<RefinedSolution> {
    if higher_orders.is_empty() || higher_orders.len() > 4 {
        return Err(Error::InvalidInput(
            "one to four explicitly bounded refinement pairs".into(),
        ));
    }
    let mut previous = lattice.orders.clone();
    // Admit the whole ladder before evaluating even its first device sample.
    for orders in higher_orders {
        if orders.len() != previous.len() || orders.iter().zip(&previous).any(|(a, b)| a <= b) {
            return Err(Error::InvalidInput(
                "strict per-axis refinement ladder".into(),
            ));
        }
        let l = hb::Lattice::new_accelerated(
            lattice.fundamentals_hz.clone(),
            orders.clone(),
            lattice.oversample.checked_mul(2).ok_or(Error::Budget)?,
            &options.limits,
        )?;
        model.admit_frequencies(&l.frequencies_accelerated(&options.limits)?)?;
        previous = orders.clone();
    }
    let mut base = lattice.clone();
    let mut drive = source.clone();
    let mut seed = initial.cloned();
    let mut history = Vec::new();
    for (index, orders) in higher_orders.iter().enumerate() {
        match refine_to_observed(
            model,
            &base,
            &drive,
            options,
            seed.as_ref(),
            orders,
            tolerances,
            progress.as_deref_mut(),
        ) {
            Ok(mut solved) => {
                solved.continuation_history = history;
                return Ok(solved);
            }
            Err(Error::AnalysisFailure { stage, mut receipt })
                if stage == "independent AFT/order refinement gate failed" =>
            {
                let reports: Vec<hb::AcceleratedReport> =
                    serde_json::from_value(receipt["reports"].clone()).map_err(|_| {
                        Error::InvalidInput("refinement continuation report binding".into())
                    })?;
                if reports.len() != 4
                    || reports
                        .iter()
                        .any(|r| r.failure.is_some() || r.solution.is_none())
                {
                    return Err(Error::AnalysisFailure { stage, receipt });
                }
                if index + 1 == higher_orders.len() {
                    if let Some(o) = receipt.as_object_mut() {
                        o.insert(
                            "continuation_history".into(),
                            serde_json::to_value(history).map_err(|_| Error::NonFinite)?,
                        );
                    }
                    return Err(Error::AnalysisFailure { stage, receipt });
                }
                let fine = hb::Lattice::new_accelerated(
                    base.fundamentals_hz.clone(),
                    orders.clone(),
                    base.oversample.checked_mul(2).ok_or(Error::Budget)?,
                    &options.limits,
                )?;
                let next = hb::Lattice::new_accelerated(
                    base.fundamentals_hz.clone(),
                    orders.clone(),
                    base.oversample,
                    &options.limits,
                )?;
                seed = Some(embed(
                    &fine,
                    &reports[3]
                        .solution
                        .as_ref()
                        .ok_or(Error::Dimension)?
                        .spectrum,
                    &next,
                    &options.limits,
                )?);
                drive = embed(&base, &drive, &next, &options.limits)?;
                history.push(serde_json::json!({"base_lattice":base,"higher_orders":orders,"refinement_refusal":receipt,"used_as_initial_guess_only":true,"qualified":false}));
                base = next;
            }
            Err(e) => return Err(e),
        }
    }
    Err(Error::InvalidInput("empty refinement ladder".into()))
}
