//! Field-stage composition of the existing one-way analytical planar model.
//! Candidate synthesis, metrics and durable application results are separate.
use crate::{
    planar_fields::source_fields_with,
    planar_geometry::lens_grid,
    planar_material::{physical_depth, surface_response},
    planar_propagation::{Fields, propagate_correction},
    planar_weights::{aperture_elements, rotation_matrix, transform_points},
};
use metaclaw_contracts::{ApiError, ScalarType, checked_array_bytes};
use num_complex::Complex64 as C;
use serde_json::Value;
type Result<T> = std::result::Result<T, ApiError>;

#[derive(Debug)]
pub struct LegFields {
    pub bare: Vec<[C; 3]>,
    pub with_lens: Vec<[C; 3]>,
}
#[derive(Debug)]
pub struct AnalyticalFields {
    pub tx: LegFields,
    pub rx: LegFields,
}

fn vector(value: &Value) -> Result<[f64; 3]> {
    serde_json::from_value(value.clone())
        .map_err(|_| ApiError::invalid("Three coordinates required"))
}
fn distance(a: [f64; 3], b: [f64; 3], normal: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]) * normal[i]).sum()
}
/// Evaluate the unchanged declared points and selected realization. The caller
/// validates the full scene/candidate binding before dispatch; this layer also
/// refuses unsupported cascades, shadowed observations and invalid coefficients.
pub fn analytical_fields(
    spec: &Value,
    candidate: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    beam: &Value,
    max_working_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<AnalyticalFields> {
    check()?;
    let lenses = candidate["lenses"]
        .as_array()
        .filter(|v| v.len() <= 2)
        .ok_or_else(|| ApiError::invalid("At most one lens on each propagation leg"))?;
    let order = spec["solver"]["quadrature_order"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| ApiError::invalid("Quadrature order required"))?;
    let field_bytes = if points.is_empty() {
        0
    } else {
        checked_array_bytes(&[points.len(), 3, 4], ScalarType::Complex64)?
    };
    if field_bytes > max_working_bytes {
        return Err(ApiError::invalid(
            "Required field arrays exceed declared memory",
        ));
    }
    let mut legs = Vec::new();
    for side in ["tx", "rx"] {
        check()?;
        let relevant: Vec<_> = lenses
            .iter()
            .filter(|l| l["applies_to"] == side || l["applies_to"] == "both")
            .collect();
        if relevant.len() > 1
            || lenses
                .iter()
                .any(|l| !matches!(l["applies_to"].as_str(), Some("tx" | "rx" | "both")))
        {
            return Err(ApiError::invalid(
                "Cascaded or unknown lens leg is unsupported",
            ));
        }
        let bare = source_fields_with(spec, side, beam, points, frequency, check)?;
        let mut field = bare.clone();
        for lens in relevant {
            let grid = lens_grid(lens, order)?;
            // Grid, incident/correction, coefficient and output buffers remain
            // simultaneously live here. Account for them before source allocation.
            let required = field_bytes
                .checked_add(
                    grid.points
                        .len()
                        .checked_mul(3 * 16 * 2 + 3 * 8 + 8 + 1)
                        .ok_or_else(|| ApiError::invalid("Memory estimate overflow"))?,
                )
                .and_then(|v| v.checked_add(points.len() * 3 * 16))
                .ok_or_else(|| ApiError::invalid("Memory estimate overflow"))?;
            if required > max_working_bytes {
                return Err(ApiError::invalid(
                    "Lens workspaces exceed declared memory; sampling unchanged",
                ));
            }
            let rotation = rotation_matrix(vector(&lens["transform"]["rotation_deg"])?)?;
            let normal = std::array::from_fn(|i| rotation[i][2]);
            let position = transform_points(&[[0.; 3]], &lens["transform"])?[0];
            let depth = physical_depth(lens)?;
            let coefficients = surface_response(lens, frequency)?;
            let count = lens["grid_shape"]
                .as_array()
                .filter(|v| v.len() == 2)
                .and_then(|v| v[0].as_u64().zip(v[1].as_u64()))
                .and_then(|(a, b)| a.checked_mul(b))
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| ApiError::invalid("Physical grid required"))?;
            if coefficients.len() != count {
                return Err(ApiError::invalid(
                    "Surface coefficient count differs from physical cells",
                ));
            }
            let reflective = lens["interaction"] == "reflective";
            let sources = aperture_elements(&spec[side])?;
            let source_boundary = if reflective { -depth - 1e-8 } else { -1e-8 };
            if sources
                .iter()
                .any(|s| distance(*s, position, normal) >= source_boundary)
            {
                return Err(ApiError::invalid(
                    "Source intersects or lies behind unsupported lens side",
                ));
            }
            if points.iter().any(|p| {
                let value = distance(*p, position, normal);
                if reflective {
                    value >= -depth - 1e-8
                } else {
                    value < depth - 1e-8
                }
            }) {
                return Err(ApiError::invalid(
                    "Observation is shadowed or inside physical lens thickness",
                ));
            }
            let mut incident =
                source_fields_with(spec, side, beam, &grid.points, frequency, check)?;
            for (index, components) in incident.iter_mut().enumerate() {
                let coefficient = coefficients[grid.cells[index]];
                if reflective {
                    let radial: C = components.iter().zip(normal).map(|(a, b)| a * b).sum();
                    for (component, n) in components.iter_mut().zip(normal) {
                        *component = coefficient * (*component - radial * n);
                    }
                } else {
                    for component in components {
                        *component *= coefficient - 1.;
                    }
                }
            }
            let delta = Fields::new(incident.len(), 3, incident.into_iter().flatten().collect())?;
            let direction = if reflective {
                normal.map(|v| -v)
            } else {
                normal
            };
            let correction = propagate_correction(
                points,
                &grid.points,
                &delta,
                direction,
                grid.area,
                frequency,
                max_working_bytes - required + points.len() * 3 * 16,
                check,
            )?;
            for (target, add) in field.iter_mut().flatten().zip(correction.values()) {
                *target += add;
            }
        }
        legs.push(LegFields {
            bare,
            with_lens: field,
        });
    }
    check()?;
    let rx = legs
        .pop()
        .ok_or_else(|| ApiError::invalid("Rx result missing"))?;
    let tx = legs
        .pop()
        .ok_or_else(|| ApiError::invalid("Tx result missing"))?;
    Ok(AnalyticalFields { tx, rx })
}
