//! Original whole_device_enrichment: offline material-action enrichment of a
//! retained native dynamic basis. Moving a dielectric changes the local E/D
//! relation; this predeclared candidate appends M(w)^-1 M_ref V actions to the
//! protected dynamic subspace using the exact coefficient law only. It reads
//! no held-out trajectory or spectrum and is not a response-error certificate.
use super::{
    family_law::{CoefficientLaw, check, orthogonality_error},
    pod::{Limits as PodLimits, StreamingPod},
};
use serde_json::{Value, json};

/// Held-out widths of the retained cavity protocol; never action widths.
pub const HELD_OUT_WIDTHS_MM: [f64; 2] = [10.5, 12.];

/// Geometry-law roster fixed independently of response errors: knot midpoints.
pub fn declared_action_widths(knots: &[f64]) -> Result<Vec<f64>, String> {
    if knots.len() < 2
        || knots.iter().any(|x| !x.is_finite())
        || knots.windows(2).any(|w| w[1] - w[0] <= 0.)
    {
        return Err("Finite increasing coefficient-law knots are required".into());
    }
    let values: Vec<f64> = knots.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    if values
        .iter()
        .any(|v| HELD_OUT_WIDTHS_MM.iter().any(|h| (v - h).abs() <= 1e-12))
    {
        return Err("Prospective action roster intersects a held-out width".into());
    }
    Ok(values)
}

pub struct Options {
    pub total_rank: usize,
    pub dynamic_rank: usize,
    pub block_size: usize,
    /// StreamingPOD workspace/iteration bounds; block columns are raised to
    /// the action block size.
    pub pod: PodLimits,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            total_rank: 256,
            dynamic_rank: 128,
            block_size: 8,
            pod: PodLimits::default(),
        }
    }
}

pub struct Enriched {
    /// Row-major ne x electric_rank.
    pub electric: Vec<f64>,
    pub electric_rank: usize,
    /// Row-major nh x magnetic_rank copy of the protected magnetic prefix.
    pub magnetic: Vec<f64>,
    pub magnetic_rank: usize,
    pub record: Value,
}

/// Original `material_action_basis`. Bases are row-major (ne x ce, nh x ch).
#[allow(clippy::too_many_arguments)]
pub fn material_action_basis(
    ne: usize,
    nh: usize,
    law: &dyn CoefficientLaw,
    electric: &[f64],
    ce: usize,
    magnetic: &[f64],
    ch: usize,
    options: &Options,
    mut cancel: impl FnMut() -> bool,
) -> Result<Enriched, String> {
    let (total, dynamic) = (options.total_rank, options.dynamic_rank);
    if total < 4 || dynamic < 4 || dynamic % 2 != 0 || dynamic >= total {
        return Err("An even protected dynamic rank below the total rank is required".into());
    }
    let per = dynamic / 2;
    if ne.checked_mul(ce) != Some(electric.len())
        || nh.checked_mul(ch) != Some(magnetic.len())
        || ce.min(ch) < per
    {
        return Err("Retained native basis does not cover the protected dynamic rank".into());
    }
    let budget_e = total - per;
    if budget_e > ne {
        return Err("Electric rank exceeds the native space".into());
    }
    let base: Vec<f64> = electric
        .chunks_exact(ce)
        .flat_map(|row| row[..per].iter().copied())
        .collect();
    let magnetic_base: Vec<f64> = magnetic
        .chunks_exact(ch)
        .flat_map(|row| row[..per].iter().copied())
        .collect();
    if orthogonality_error(&base, ne, per) > 1e-8
        || orthogonality_error(&magnetic_base, nh, per) > 1e-8
    {
        return Err("Native dynamic basis must be orthonormal".into());
    }
    let widths = declared_action_widths(law.knots())?;
    if options.block_size == 0 {
        return Err("A positive action block size is required".into());
    }
    let mut limits = options.pod;
    limits.maximum_block_columns = limits.maximum_block_columns.max(options.block_size);
    let mut pod = StreamingPod::prepare(ne, budget_e, &base, per, 1e-12, limits, &mut cancel)
        .map_err(|e| format!("StreamingPOD admission failed: {e:?}"))?;
    let n = ne + nh;
    let mut mass = vec![0.; n];
    let mut loss = vec![0.; n];
    let mut rows = Vec::with_capacity(widths.len());
    for &width in &widths {
        check(&mut cancel)?;
        law.coefficients_into(width, &mut mass, &mut loss)?;
        if mass[..ne].iter().any(|x| !x.is_finite() || *x <= 0.) {
            return Err("Positive native electric mass is required".into());
        }
        // Fixed reference mass is identity; the protected V itself is removed.
        let scale: Vec<f64> = mass[..ne].iter().map(|m| 1. / m - 1.).collect();
        let mut lo = 0;
        while lo < per {
            check(&mut cancel)?;
            let hi = (lo + options.block_size).min(per);
            let columns = hi - lo;
            let mut block = Vec::with_capacity(ne * columns);
            for e in 0..ne {
                for c in lo..hi {
                    block.push(scale[e] * base[e * per + c]);
                }
            }
            pod.add(&block, columns, &mut cancel)
                .map_err(|e| format!("StreamingPOD update failed: {e:?}"))?;
            lo = hi;
        }
        rows.push(json!({"width_mm":width,"action_columns":per,"electric_rank":pod.record().rank}));
    }
    let enriched = pod
        .basis(None, &mut cancel)
        .map_err(|e| format!("StreamingPOD basis failed: {e:?}"))?;
    let electric_rank = enriched.len() / ne;
    let record = json!({"method":"native_dynamic_basis_plus_exact_constitutive_actions",
        "total_requested_rank":total,"protected_dynamic_rank":dynamic,
        "actual_electric_rank":electric_rank,"actual_magnetic_rank":per,
        "action_widths_mm":widths,"action_rows":rows,
        "native_training_widths_mm":[9.5,10.,11.,12.5],"held_out_widths_used":[],
        "native_trajectories_added":0,"full_grid_time_steps":0,
        "interpretation":"M(width)^-1 action candidates, not exact dynamic sensitivity solves or a response-error certificate"});
    Ok(Enriched {
        electric: enriched,
        electric_rank,
        magnetic: magnetic_base,
        magnetic_rank: per,
        record,
    })
}
