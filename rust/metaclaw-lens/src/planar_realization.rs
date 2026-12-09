//! Lens realization: realizable level selection after a global piston search,
//! reflective thickness inversion, GRIN infill quantization, transmitarray
//! state selection and the binary Fresnel zone-plate mask.
//!
//! Numerical port of `_select_levels`, `realize_reflective_thickness`,
//! `realize_grin_infill`, `realize_transmitarray_states` and `zone_plate_mask`
//! from python/metaclaw_solvers/lens/analytical.py (lines 372-477). Kept as
//! written there: the 72-sample piston grid `linspace(-pi, pi, 72, endpoint=False)`
//! whose first minimum is kept unless a later piston lowers the RMS by more than
//! 1e-15, phase differences wrapped as `angle(exp(1j*d))`, first-occurrence argmin
//! per cell, NumPy pairwise summation inside the means, the reflective branch scan
//! (fine step lambda/(64 max(|n|, 1)) capped at 262144 samples, `np.unwrap`, stop
//! at the first turn-back above 0.05 rad over the running minimum or at a 2 pi
//! drop), the quantized thickness levels, the declared GRIN range/step with
//! clipping and end append, the table state order, and the zone plate rule
//! `sin(phase - phase_reference + phase_offset_rad) >= 0` with inactive cells open.
//! Metadata keys and values are the original ones.
//!
//! Local coefficients come from `planar_material`; no physics is added here.
//! Admission: 1..=4096 finite phases with one active flag each (the 64 x 64
//! contract grid), 1..=4096 realizable levels, declared numbers finite and inside
//! the contract bounds. Every rejection is an `Err(ApiError)`; nothing panics on
//! data. The per-cell search costs 72 x cells x levels scalar wraps and never
//! allocates a cells-by-levels temporary.
use crate::planar_material::{
    effective_permittivity, grounded_slab_reflection, slab_transmission_index,
    unit_cell_transmission,
};
use crate::planar_weights::C0;
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::{Value, json};
use std::f64::consts::PI;
type Result<T> = std::result::Result<T, ApiError>;

/// Largest cell count admitted: the 64 x 64 lens grid of the contract.
pub const MAX_CELLS: usize = 4096;
/// Largest realizable level count admitted (Rust admission bound; the original relies on memory).
pub const MAX_LEVELS: usize = 4096;
/// Fine height samples of the reflective branch scan (original cap).
const MAX_FINE: usize = 262_144;
/// Piston samples of the original global search.
const PISTONS: usize = 72;
/// A later piston must lower the RMS by more than this to replace the first minimum.
const PISTON_MARGIN: f64 = 1e-15;

fn invalid<T>(message: &str) -> Result<T> {
    Err(ApiError::invalid(message))
}
fn number(v: &Value, name: &str, low: f64, high: f64) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite() && *v >= low && *v <= high)
        .ok_or_else(|| ApiError::invalid(format!("Invalid {name}")))
}
fn text<'a>(v: &'a Value, name: &str) -> Result<&'a str> {
    v.as_str()
        .ok_or_else(|| ApiError::invalid(format!("{name} must be a string")))
}
fn frequency(f: f64) -> Result<f64> {
    if f.is_finite() && (1e6..=1e12).contains(&f) {
        Ok(f)
    } else {
        invalid("Invalid frequency")
    }
}
fn cells(phase: &[f64], active: &[bool]) -> Result<()> {
    if phase.is_empty()
        || phase.len() > MAX_CELLS
        || phase.len() != active.len()
        || phase.iter().any(|v| !v.is_finite())
    {
        return invalid("Phase requires 1..=4096 finite values with one active flag per cell");
    }
    Ok(())
}
/// `np.add.reduce` over a contiguous float64 array: 8-way unrolled blocks of 128, then halving.
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0., |s, v| s + v);
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += a[i + j];
            }
            i += 8;
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return a[i..].iter().fold(head, |s, v| s + v);
    }
    let half = n / 2 - (n / 2) % 8;
    pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
}
fn mean(a: &[f64]) -> f64 {
    pairwise_sum(a) / a.len() as f64
}
/// `np.angle(np.exp(1j*d))`: the original complex-phase wrap.
fn wrap(d: f64) -> f64 {
    d.sin().atan2(d.cos())
}
/// `np.unwrap` with the default discontinuity pi and period 2 pi.
fn unwrap(p: &[f64]) -> Vec<f64> {
    let mut out = p.to_vec();
    let mut correction = 0.;
    for i in 1..p.len() {
        let dd = p[i] - p[i - 1];
        let mut m = (dd + PI) % (2. * PI);
        if m < 0. {
            m += 2. * PI;
        }
        let mut ddmod = m - PI;
        if ddmod == -PI && dd > 0. {
            ddmod = PI;
        }
        if dd.abs() >= PI {
            correction += ddmod - dd;
        }
        out[i] = p[i] + correction;
    }
    out
}

/// Nearest-phase realizable level per cell after a global piston search (`_select_levels`).
///
/// Returns the chosen level index per cell and the original metadata: `realizable_levels`,
/// `maximum_phase_gap_rad`, `piston_rad`, `rms_error_rad`, `max_error_rad`, `amplitude_min`
/// and `amplitude_mean` (the last two are null when no cell is active).
pub fn select_levels(
    desired: &[f64],
    responses: &[Complex64],
    active: &[bool],
) -> Result<(Vec<usize>, Value)> {
    cells(desired, active)?;
    if responses.is_empty()
        || responses.len() > MAX_LEVELS
        || responses
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return invalid("Realizable responses require 1..=4096 finite complex values");
    }
    let phases: Vec<f64> = responses.iter().map(|v| v.arg()).collect();
    let any_active = active.iter().any(|a| *a);
    let step = 2. * PI / PISTONS as f64;
    let mut best: (f64, f64, Vec<usize>, Vec<f64>) = (f64::INFINITY, 0., Vec::new(), Vec::new());
    let mut squares = Vec::with_capacity(desired.len());
    for sample in 0..PISTONS {
        let piston = sample as f64 * step - PI;
        let mut index = Vec::with_capacity(desired.len());
        let mut chosen = Vec::with_capacity(desired.len());
        squares.clear();
        for (d, a) in desired.iter().zip(active) {
            let shifted = d + piston;
            let (mut arg, mut error) = (0, f64::INFINITY);
            for (level, p) in phases.iter().enumerate() {
                let e = wrap(p - shifted).abs();
                if e < error {
                    arg = level;
                    error = e;
                }
            }
            index.push(arg);
            chosen.push(error);
            if *a {
                squares.push(error * error);
            }
        }
        let rms = if any_active {
            mean(&squares).sqrt()
        } else {
            0.
        };
        if rms < best.0 - PISTON_MARGIN {
            best = (rms, piston, index, chosen);
        }
    }
    let (rms, piston, index, chosen) = best;
    let mut ordered = phases.clone();
    ordered.sort_by(f64::total_cmp);
    let gap = if ordered.len() > 1 {
        let closing = ordered[0] + 2. * PI - ordered[ordered.len() - 1];
        ordered
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(closing, f64::max)
    } else {
        2. * PI
    };
    let errors: Vec<f64> = chosen
        .iter()
        .zip(active)
        .filter(|(_, a)| **a)
        .map(|(e, _)| *e)
        .collect();
    let amplitudes: Vec<f64> = index
        .iter()
        .zip(active)
        .filter(|(_, a)| **a)
        .map(|(i, _)| responses[*i].norm())
        .collect();
    let info = json!({
        "realizable_levels": responses.len(),
        "maximum_phase_gap_rad": gap,
        "piston_rad": piston,
        "rms_error_rad": rms,
        "max_error_rad": errors.iter().copied().fold(0., f64::max),
        "amplitude_min": any_active.then(|| amplitudes.iter().copied().fold(f64::INFINITY, f64::min)),
        "amplitude_mean": any_active.then(|| mean(&amplitudes)),
    });
    Ok((index, info))
}

/// Invert arg Gamma(h) on its first monotone branch, quantized to `thickness_step_m`.
pub fn realize_reflective_thickness(
    phase: &[f64],
    lens: &Value,
    frequency_hz: f64,
    active: &[bool],
) -> Result<(Vec<f64>, Value)> {
    cells(phase, active)?;
    let f = frequency(frequency_hz)?;
    let lo = number(&lens["min_thickness_m"], "min_thickness_m", 0., 1.)?;
    let hi = number(&lens["max_thickness_m"], "max_thickness_m", lo, 1.)?;
    let step = number(&lens["thickness_step_m"], "thickness_step_m", 1e-7, 0.1)?;
    let material = &lens["material"];
    let eps = number(&material["epsilon_r"], "epsilon_r", 1., 100.)?;
    let n = Complex64::new(
        eps,
        -eps * number(&material["loss_tangent"], "loss_tangent", 0., 2.)?,
    )
    .sqrt();
    let mut fine = C0 / f / (64. * n.norm().max(1.));
    let mut count = if hi > lo {
        ((hi - lo) / fine).ceil() as usize + 1
    } else {
        1
    };
    if count > MAX_FINE {
        fine = (hi - lo) / 262_143.;
        count = MAX_FINE;
    }
    let mut heights: Vec<f64> = (0..count).map(|i| lo + fine * i as f64).collect();
    heights[count - 1] = heights[count - 1].min(hi);
    let angles: Vec<f64> = grounded_slab_reflection(&heights, f, material, "pec_plane")?
        .iter()
        .map(|v| v.arg())
        .collect();
    let unwrapped = unwrap(&angles);
    // First monotone branch: phase decreases with height until it has wrapped once;
    // only a turn-back of more than 0.05 rad above the running minimum ends it early.
    let mut stop = count - 1;
    let mut running = f64::INFINITY;
    for (i, u) in unwrapped.iter().enumerate() {
        running = running.min(*u);
        if u - running > 0.05 || unwrapped[0] - u >= 2. * PI {
            stop = i;
            break;
        }
    }
    let branch_end = heights[stop];
    let span = unwrapped[..=stop]
        .iter()
        .map(|u| unwrapped[0] - u)
        .fold(f64::NEG_INFINITY, f64::max)
        .min(2. * PI);
    let top = hi.min(branch_end);
    let wanted = ((top - lo) / step + 1e-9).floor() as usize + 1;
    if wanted > MAX_LEVELS {
        return invalid("thickness_step_m yields more than 4096 realizable levels");
    }
    let mut levels: Vec<f64> = (0..wanted)
        .map(|i| lo + step * i as f64)
        .filter(|v| *v <= top + 1e-12)
        .collect();
    if levels.is_empty() {
        levels.push(lo);
    }
    let (index, mut info) = select_levels(
        phase,
        &grounded_slab_reflection(&levels, f, material, "pec_plane")?,
        active,
    )?;
    info["method"] =
        json!("arg Gamma(h) inverted on the first monotone branch, quantized to thickness_step_m");
    info["branch_end_thickness_m"] = json!(branch_end);
    info["phase_span_rad"] = json!(span);
    info["thickness_levels"] = json!(levels);
    Ok((index.iter().map(|i| levels[*i]).collect(), info))
}

/// Nearest realizable transmission phase over the declared quantized infill levels at fixed `slab_thickness_m`.
pub fn realize_grin_infill(
    phase: &[f64],
    lens: &Value,
    frequency_hz: f64,
    active: &[bool],
) -> Result<(Vec<f64>, Value)> {
    cells(phase, active)?;
    let f = frequency(frequency_hz)?;
    let material = &lens["material"];
    let model = &material["effective_permittivity"];
    let range = model["infill_fraction_range"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or_else(|| ApiError::invalid("infill_fraction_range must contain low and high"))?;
    let lo = number(&range[0], "infill_fraction_range", 0., 1.)?;
    let hi = number(&range[1], "infill_fraction_range", lo, 1.)?;
    let step = number(&model["infill_step"], "infill_step", 1e-6, 1.)?;
    let kind = text(&model["model"], "effective_permittivity.model")?;
    let status = text(&model["status"], "effective_permittivity.status")?;
    let slab = number(&lens["slab_thickness_m"], "slab_thickness_m", 0., 1.)?;
    let wanted = ((hi - lo) / step + 1e-9).floor() as usize + 1;
    if wanted > MAX_LEVELS {
        return invalid("infill_step yields more than 4096 realizable levels");
    }
    let mut levels: Vec<f64> = (0..wanted)
        .map(|i| (lo + step * i as f64).max(lo).min(hi))
        .collect();
    if (levels[wanted - 1] - hi).abs() > 1e-12 {
        levels.push(hi);
    }
    let eps = effective_permittivity(material, &levels)?;
    let index: Vec<Complex64> = eps.iter().map(|e| e.sqrt()).collect();
    let responses = slab_transmission_index(&vec![slab; levels.len()], f, &index)?;
    let (chosen, mut info) = select_levels(phase, &responses, active)?;
    let real = eps.iter().map(|e| e.re);
    info["method"] = json!(format!(
        "nearest realizable transmission phase over quantized infill levels through the {kind} effective permittivity at fixed slab_thickness_m"
    ));
    info["mixing_model"] = json!(kind);
    info["mixing_model_status"] = json!(status);
    info["infill_levels"] = json!(levels);
    info["epsilon_r_eff_range"] = json!([
        real.clone().fold(f64::INFINITY, f64::min),
        real.fold(f64::NEG_INFINITY, f64::max)
    ]);
    Ok((chosen.iter().map(|i| levels[*i]).collect(), info))
}

/// Per-cell characterized state whose transmission phase is nearest the required phase after a global piston.
pub fn realize_transmitarray_states(
    phase: &[f64],
    lens: &Value,
    frequency_hz: f64,
    active: &[bool],
) -> Result<(Vec<usize>, Value)> {
    cells(phase, active)?;
    let table = &lens["cell_table"];
    let states = table["states"]
        .as_array()
        .filter(|s| !s.is_empty() && s.len() <= MAX_LEVELS)
        .ok_or_else(|| ApiError::invalid("Bounded unit-cell states required"))?;
    let id = text(&table["id"], "cell_table.id")?;
    let status = text(&table["status"], "cell_table.status")?;
    let state_ids = states
        .iter()
        .map(|s| text(&s["id"], "cell_table state id"))
        .collect::<Result<Vec<_>>>()?;
    let responses = unit_cell_transmission(
        table,
        &(0..states.len()).collect::<Vec<_>>(),
        frequency(frequency_hz)?,
    )?;
    let (index, mut info) = select_levels(phase, &responses, active)?;
    info["method"] = json!(
        "per-cell state whose characterized transmission phase is nearest the required phase (after a global piston)"
    );
    info["table_id"] = json!(id);
    info["table_status"] = json!(status);
    info["state_ids"] = json!(state_ids);
    Ok((index, info))
}

/// Classic binary Fresnel (Soret) zones: open (1) where `sin(phase - phase_reference + phase_offset_rad) >= 0`,
/// opaque (0) elsewhere, inactive cells open; the reference cell is `(ny/2)*nx + nx/2`.
pub fn zone_plate_mask(phase: &[f64], lens: &Value, active: &[bool]) -> Result<Vec<u8>> {
    cells(phase, active)?;
    let shape = lens["grid_shape"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or_else(|| ApiError::invalid("lens.grid_shape must contain nx and ny"))?;
    let axis = |v: &Value| {
        v.as_u64()
            .filter(|n| (1..=64).contains(n))
            .map(|n| n as usize)
            .ok_or_else(|| ApiError::invalid("lens grid counts must be integers in 1..=64"))
    };
    let (nx, ny) = (axis(&shape[0])?, axis(&shape[1])?);
    if nx * ny != phase.len() {
        return invalid("Phase count must equal grid_shape nx*ny");
    }
    let offset = match lens.get("phase_offset_rad") {
        None => 0.,
        Some(v) => number(v, "phase_offset_rad", -1e6, 1e6)?,
    };
    let reference = phase[(ny / 2) * nx + nx / 2];
    Ok(phase
        .iter()
        .zip(active)
        .map(|(p, a)| u8::from(!a || (p - reference + offset).sin() >= 0.))
        .collect())
}
