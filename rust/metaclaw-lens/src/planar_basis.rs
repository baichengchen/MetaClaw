//! Exact per-element target transfer, using bounded column blocks for storage.
//! The output retains every original aperture element and polarization component.
use crate::{
    planar_fields::{MAX_BASIS_BYTES, source_basis_range_with},
    planar_geometry::lens_grid,
    planar_material::surface_response,
    planar_propagation::{Fields, propagate_correction},
    planar_weights::{aperture_elements, rotation_matrix},
};
use metaclaw_contracts::{ApiError, ScalarType, checked_array_bytes};
use num_complex::Complex64 as C;
use serde_json::Value;

type Result<T> = std::result::Result<T, ApiError>;

pub fn analytical_basis(
    spec: &Value,
    candidate: &Value,
    side: &str,
    points: &[[f64; 3]],
    frequency: f64,
    max_working_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Fields> {
    check()?;
    if !matches!(side, "tx" | "rx") || points.is_empty() || points.len() > 288 {
        return Err(ApiError::invalid(
            "A basis requires a Tx/Rx leg and 1–288 exact target probes",
        ));
    }
    let count = aperture_elements(&spec[side])?.len();
    let output_bytes = checked_array_bytes(&[points.len(), 3, count], ScalarType::Complex64)?;
    let lenses = candidate["lenses"]
        .as_array()
        .filter(|v| v.len() <= 2)
        .ok_or_else(|| ApiError::invalid("Candidate lenses required"))?;
    let relevant: Vec<_> = lenses
        .iter()
        .filter(|l| l["applies_to"] == side || l["applies_to"] == "both")
        .collect();
    if relevant.len() > 1 {
        return Err(ApiError::invalid("Interacting lenses are not supported"));
    }
    let order = spec["solver"]["quadrature_order"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| ApiError::invalid("Surface quadrature order required"))?;
    let grid = relevant.first().map(|l| lens_grid(l, order)).transpose()?;
    let surface_count = grid.as_ref().map_or(0, |g| g.points.len());
    let fixed_bytes = output_bytes
        .checked_add(surface_count * 40 + 4096 * 16)
        .ok_or_else(|| ApiError::invalid("Basis memory overflow"))?;
    let per_element = checked_array_bytes(
        &[(surface_count + 2 * points.len()).max(1), 3],
        ScalarType::Complex64,
    )?;
    let available = max_working_bytes
        .checked_sub(fixed_bytes)
        .ok_or_else(|| ApiError::invalid("Target basis exceeds memory budget"))?;
    let columns = (available / per_element)
        .min(MAX_BASIS_BYTES / per_element)
        .min(count)
        .min(32);
    if columns == 0 {
        return Err(ApiError::invalid(
            "One exact basis column exceeds memory budget",
        ));
    }
    let coefficients = relevant
        .first()
        .map(|l| surface_response(l, frequency))
        .transpose()?;
    if let (Some(g), Some(c)) = (&grid, &coefficients)
        && g.cells.iter().any(|i| *i >= c.len())
    {
        return Err(ApiError::invalid("Surface response is incomplete"));
    }
    let mut output = vec![C::new(0., 0.); output_bytes / 16];
    for start in (0..count).step_by(columns) {
        check()?;
        let end = (start + columns).min(count);
        let n = end - start;
        let mut basis =
            source_basis_range_with(&spec[side], points, frequency, start..end, check)?.into_data();
        if let (Some(lens), Some(g), Some(response)) = (relevant.first(), &grid, &coefficients) {
            let mut incident =
                source_basis_range_with(&spec[side], &g.points, frequency, start..end, check)?
                    .into_data();
            let angles: [f64; 3] =
                serde_json::from_value(lens["transform"]["rotation_deg"].clone())
                    .map_err(|_| ApiError::invalid("Lens orientation required"))?;
            let rotation = rotation_matrix(angles)?;
            let normal: [f64; 3] = std::array::from_fn(|i| rotation[i][2]);
            let reflected = lens["interaction"] == "reflective";
            for (s, row) in incident.chunks_exact_mut(3 * n).enumerate() {
                if s % 256 == 0 {
                    check()?;
                }
                let coefficient = response[g.cells[s]];
                for port in 0..n {
                    let radial = if reflected {
                        (0..3).map(|c| row[c * n + port] * normal[c]).sum()
                    } else {
                        C::new(0., 0.)
                    };
                    for c in 0..3 {
                        row[c * n + port] = if reflected {
                            coefficient * (row[c * n + port] - radial * normal[c])
                        } else {
                            (coefficient - 1.) * row[c * n + port]
                        };
                    }
                }
            }
            let delta = Fields::new(g.points.len(), 3 * n, incident)?;
            let direction = if reflected {
                normal.map(|v| -v)
            } else {
                normal
            };
            let correction = propagate_correction(
                points, &g.points, &delta, direction, g.area, frequency, available, check,
            )?;
            for (value, add) in basis.iter_mut().zip(correction.values()) {
                *value += add;
            }
        }
        for p in 0..points.len() {
            for c in 0..3 {
                output[(p * 3 + c) * count + start..(p * 3 + c) * count + end]
                    .copy_from_slice(&basis[(p * 3 + c) * n..(p * 3 + c + 1) * n]);
            }
        }
    }
    check()?;
    Fields::new(points.len(), 3 * count, output)
}
