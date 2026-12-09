//! Operator-driven implicit support inside an explicitly allowed region
//! (`hybrid_support.py`). The smallest prefix of a deterministic column
//! stiffness ordering that keeps the requested step under the same certified
//! storage bound. Not a global minimum, a device or an accuracy proof.
use super::error::{GenericError, GenericResult};
use super::mesh::{Boundary, YeeMesh};
use serde_json::{Value, json};

pub fn select_implicit_support(
    mesh: &YeeMesh,
    allowed_indices: &[usize],
    target_dt_s: f64,
    storage_safety: f64,
    protected_indices: &[usize],
) -> GenericResult<(Vec<usize>, Value)> {
    let ne = mesh.ne();
    let mut unique = allowed_indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if allowed_indices.is_empty()
        || unique.len() != allowed_indices.len()
        || unique.iter().any(|&i| i >= ne)
    {
        return Err(GenericError::value(
            "A unique explicit allowed electric-index set is required",
        ));
    }
    if mesh.boundary != Boundary::Pec
        || !target_dt_s.is_finite()
        || !storage_safety.is_finite()
        || target_dt_s <= 0.
        || !(0. < storage_safety && storage_safety < 1.)
    {
        return Err(GenericError::value(
            "Closed PEC descriptor, positive step and strict storage safety required",
        ));
    }
    if protected_indices.iter().any(|&i| i >= ne) {
        return Err(GenericError::value(
            "Invalid protected terminal/observation indices",
        ));
    }
    let mut protected = protected_indices.to_vec();
    protected.sort_unstable();
    protected.dedup();
    let allowed: Vec<usize> = unique
        .iter()
        .copied()
        .filter(|i| protected.binary_search(i).is_err())
        .collect();
    if allowed.is_empty() {
        return Err(GenericError::value(
            "No eligible implicit states remain after protections",
        ));
    }
    let curl = &mesh.curl;
    if curl.data.iter().any(|x| !x.is_finite()) {
        return Err(GenericError::value("Nonfinite native curl"));
    }
    let mut column_sums = vec![0f64; ne];
    for (k, &c) in curl.indices.iter().enumerate() {
        column_sums[c] += curl.data[k].abs();
    }
    let mut ordered = allowed.clone();
    // np.lexsort((allowed, -sums)): descending stiffness, then ascending index.
    ordered.sort_by(|&a, &b| {
        (-column_sums[a])
            .partial_cmp(&-column_sums[b])
            .unwrap_or(core::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let threshold = 2. * storage_safety / target_dt_s;
    let bound = |count: usize| {
        let mut removed = vec![false; ne];
        for &i in &ordered[..count] {
            removed[i] = true;
        }
        curl.without_columns(&removed).norm_bound()
    };
    if bound(ordered.len()) > threshold {
        return Err(GenericError::value(
            "Allowed/protected region cannot retain the requested certified step",
        ));
    }
    let (mut lo, mut hi) = (0usize, ordered.len());
    let mut checks = 1usize;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let value = bound(mid);
        checks += 1;
        if value <= threshold {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let mut selected = ordered[..lo].to_vec();
    selected.sort_unstable();
    let final_bound = bound(lo);
    if selected.is_empty() {
        return Err(GenericError::value(
            "Requested step does not need an implicit block",
        ));
    }
    let inside = selected.iter().all(|i| unique.binary_search(i).is_ok());
    Ok((
        selected.clone(),
        json!({
            "method": "deterministic_column_stiffness_prefix_with_exact_complement_bound",
            "allowed_count": allowed_indices.len(), "protected_count": protected.len(),
            "selected_count": selected.len(), "target_dt_s": target_dt_s,
            "storage_safety": storage_safety, "explicit_complement_norm_bound": final_bound,
            "storage_bound_fraction": target_dt_s * final_bound / 2.,
            "bound_evaluations": checks + 1, "selection_uses_response_data": false,
            "selected_inside_original_allowed_region": inside,
            "global_minimum_claim": false, "temporal_accuracy_qualified": false
        }),
    ))
}
