//! Test-only forwards to the unchanged HB charge projection implementation.
use super::*;

pub(crate) fn reference(
    model: &impl DaeModel,
    state: &[f64],
) -> Result<(Vec<f64>, Option<nalgebra::DMatrix<f64>>)> {
    super::charge_reference(model, state)
}
pub(crate) fn remainder(
    model: &impl DaeModel,
    reference: &[f64],
    state: &[f64],
    linear: Option<&nalgebra::DMatrix<f64>>,
    out: &mut [f64],
) -> Result<()> {
    super::charge_remainder(model, reference, state, linear, out)
}
pub(crate) fn linear_terms(
    lattice: &Lattice,
    state: &Spectrum,
    reference: &[f64],
    charge: &[f64],
    linear: Option<&nalgebra::DMatrix<f64>>,
) -> Result<Vec<Complex64>> {
    let limits = crate::periodic_spectral::binding_limits();
    lattice.modes_accelerated(&limits)?;
    let layout = lattice.layout_bounded(
        limits.maximum_order_per_axis,
        limits.maximum_modes,
        limits.maximum_samples,
        None,
    )?;
    state.validate_bounded(&layout, limits.maximum_unknowns)?;
    let mut projected = vec![Complex64::default(); state.coefficients.len()];
    super::restore_linear_charge(&mut projected, state, reference, charge, linear, &layout)?;
    Ok(projected)
}
