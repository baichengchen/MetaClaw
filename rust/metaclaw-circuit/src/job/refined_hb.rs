use super::*;
use crate::characterization::Port;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HarmonicObservation {
    pub port: Port,
    pub modes: Vec<Vec<i32>>,
    pub relative_tolerance: f64,
    pub absolute_tolerance_v: f64,
}
pub(super) fn observe(
    model: &ScaledModel<Model>,
    network: &Network,
    original: &hb::Lattice,
    solved: &crate::characterization::refinement::RefinedSolution,
    options: &hb::AcceleratedOptions,
    observations: &[HarmonicObservation],
) -> Result<Value> {
    if observations.len() > 64 || solved.reports.len() != 4 {
        return Err(Error::Budget);
    }
    let limits = &options.limits;
    let lattices = [
        original.clone(),
        hb::Lattice::new_accelerated(
            original.fundamentals_hz.clone(),
            original.orders.clone(),
            original.oversample * 2,
            limits,
        )?,
        hb::Lattice::new_accelerated(
            solved.lattice.fundamentals_hz.clone(),
            solved.lattice.orders.clone(),
            original.oversample,
            limits,
        )?,
        solved.lattice.clone(),
    ];
    let mut results = Vec::new();
    let mut accepted = true;
    for observation in observations {
        observation.port.validate(network.node_count)?;
        if !observation.relative_tolerance.is_finite()
            || observation.relative_tolerance <= 0.
            || observation.relative_tolerance >= 1.
            || !observation.absolute_tolerance_v.is_finite()
            || observation.absolute_tolerance_v <= 0.
            || observation.modes.is_empty()
            || observation.modes.len() > 257
        {
            return Err(Error::InvalidInput(
                "physical harmonic observation modes/tolerances".into(),
            ));
        }
        for (index, mode) in observation.modes.iter().enumerate() {
            if observation.modes[..index].contains(mode) {
                return Err(Error::InvalidInput("duplicate harmonic observation".into()));
            }
            let mut values = Vec::new();
            for (index, lattice) in lattices.iter().enumerate() {
                let spectrum = &solved.reports[index]
                    .solution
                    .as_ref()
                    .ok_or(Error::Dimension)?
                    .spectrum;
                let p = observation.port.positive;
                let mut value = num_complex::Complex64::from(
                    spectrum.get_accelerated(lattice, limits, p, mode)?,
                ) * model.state_scales[p];
                if let Some(n) = observation.port.negative {
                    value -= num_complex::Complex64::from(
                        spectrum.get_accelerated(lattice, limits, n, mode)?,
                    ) * model.state_scales[n];
                }
                values.push(value);
            }
            let mut comparisons = Vec::new();
            for (a, b) in [(0, 1), (2, 3), (1, 3)] {
                let difference = (values[a] - values[b]).norm();
                let bound = observation.absolute_tolerance_v
                    + observation.relative_tolerance * values[a].norm().max(values[b].norm());
                accepted &= difference <= bound;
                comparisons.push(json!({"pair":[a,b],"absolute_difference_v":difference,"bound_v":bound,"normalized_error":difference/bound}));
            }
            results.push(json!({"port":observation.port,"mode":mode,"physical_coefficients_v":values.into_iter().map(hb::Fourier::from).collect::<Vec<_>>(),"comparisons":comparisons}));
        }
    }
    let receipt = json!({"accepted":accepted,"harmonic_observations":results});
    if !accepted {
        return Err(Error::AnalysisFailure {
            stage: "observed fundamental/mixing coefficient AFT/order refinement failed".into(),
            receipt: json!({"observations":receipt,"numerical":solved}),
        });
    }
    Ok(receipt)
}
