//! Unloaded eigenmode preparation reuses the scene's PEC incidence convention.
pub(crate) fn pec_indices(axes: &[Vec<f64>; 3], bounds: [f64; 6]) -> super::Result<Vec<usize>> {
    let layout = crate::Layout::new(axes.each_ref().map(|a| a.len() - 1)).map_err(super::mapped)?;
    super::geometry::edges(axes, bounds)?
        .into_iter()
        // Outer tangential PEC faces are already omitted by the Yee layout.
        .filter_map(|e| layout.electric_index(e[0], [e[1] as i32, e[2] as i32, e[3] as i32]))
        .map(Ok)
        .collect()
}
