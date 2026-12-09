//! Local coefficients from the existing analytical planar lens model.
//! Positive-time phasors, passive negative imaginary index, and identical air
//! path references are preserved. These coefficients omit inter-cell coupling.
use crate::planar_weights::C0;
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::Value;
use std::f64::consts::PI;
type Result<T> = std::result::Result<T, ApiError>;

fn number(v: &Value, name: &str, low: f64, high: f64) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite() && *v >= low && *v <= high)
        .ok_or_else(|| ApiError::invalid(format!("Invalid {name}")))
}
fn real_array(v: &Value, name: &str, low: f64, high: f64) -> Result<Vec<f64>> {
    let values = v
        .as_array()
        .filter(|v| !v.is_empty() && v.len() <= 262_144)
        .ok_or_else(|| ApiError::invalid(format!("Invalid bounded {name}")))?;
    values.iter().map(|v| number(v, name, low, high)).collect()
}
fn complex(v: &Value) -> Result<C> {
    let pair = v
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or_else(|| ApiError::invalid("Complex pair required"))?;
    Ok(C::new(
        number(&pair[0], "complex real", -1e6, 1e6)?,
        number(&pair[1], "complex imaginary", -1e6, 1e6)?,
    ))
}
fn frequency(f: f64) -> Result<f64> {
    if !f.is_finite() || !(1e6..=1e12).contains(&f) {
        return Err(ApiError::invalid("Invalid frequency"));
    }
    Ok(2. * PI * f / C0)
}
fn bulk(m: &Value) -> Result<C> {
    let eps = number(&m["epsilon_r"], "epsilon_r", 1., 100.)?;
    let loss = number(&m["loss_tangent"], "loss_tangent", 0., 2.)?;
    Ok(C::new(eps, -eps * loss))
}
fn heights(h: &[f64]) -> Result<()> {
    if h.len() > 262_144 || h.iter().any(|v| !v.is_finite() || *v < 0. || *v > 1.) {
        Err(ApiError::invalid("Invalid bounded thickness array"))
    } else {
        Ok(())
    }
}
fn finite(values: Vec<C>) -> Result<Vec<C>> {
    if values.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
        Ok(values)
    } else {
        Err(ApiError::invalid("Nonfinite local surface response"))
    }
}
pub fn slab_transmission(h: &[f64], f: f64, m: &Value) -> Result<Vec<C>> {
    slab_transmission_index(h, f, &[bulk(m)?.sqrt()])
}
pub fn slab_transmission_index(h: &[f64], f: f64, index: &[C]) -> Result<Vec<C>> {
    heights(h)?;
    let k = frequency(f)?;
    if !(index.len() == 1 || index.len() == h.len())
        || index
            .iter()
            .any(|n| !n.re.is_finite() || !n.im.is_finite() || n.re <= 0. || n.im > 0.)
    {
        return Err(ApiError::invalid(
            "Passive index must broadcast or match thickness",
        ));
    }
    finite(
        h.iter()
            .enumerate()
            .map(|(i, h)| {
                let n = index[if index.len() == 1 { 0 } else { i }];
                let r = (n - 1.) / (n + 1.);
                let travel = (C::new(0., -k) * n * h).exp();
                (1. - r * r) * travel / (1. - r * r * travel * travel) * C::new(0., k * h).exp()
            })
            .collect(),
    )
}
pub fn grounded_slab_reflection(h: &[f64], f: f64, m: &Value, reference: &str) -> Result<Vec<C>> {
    heights(h)?;
    let k = frequency(f)?;
    let n = bulk(m)?.sqrt();
    let r = (n - 1.) / (n + 1.);
    if !matches!(reference, "face" | "pec_plane") {
        return Err(ApiError::invalid("reference must be face or pec_plane"));
    }
    finite(
        h.iter()
            .map(|h| {
                let p = (C::new(0., -2. * k) * n * h).exp();
                let face = -(r + p) / (1. + r * p);
                if reference == "face" {
                    face
                } else {
                    face * C::new(0., 2. * k * h).exp()
                }
            })
            .collect(),
    )
}
fn interpolate(grid: &[f64], values: &[f64], x: f64) -> f64 {
    if x <= grid[0] {
        return values[0];
    }
    if x >= grid[grid.len() - 1] {
        return values[values.len() - 1];
    }
    let hi = grid.partition_point(|v| *v < x);
    // Match the table at an exact knot, including the sign of an imaginary
    // zero. Re-interpolating it can flip atan2's displayed -pi/+pi branch.
    if grid[hi] == x {
        return values[hi];
    }
    let lo = hi - 1;
    values[lo] + (x - grid[lo]) / (grid[hi] - grid[lo]) * (values[hi] - values[lo])
}
fn increasing(grid: &[f64]) -> Result<()> {
    if grid.is_empty() || grid.windows(2).any(|p| p[0] >= p[1]) {
        Err(ApiError::invalid(
            "Strictly increasing nonempty table required",
        ))
    } else {
        Ok(())
    }
}
pub fn effective_permittivity(m: &Value, fraction: &[f64]) -> Result<Vec<C>> {
    if fraction.len() > 262_144
        || fraction
            .iter()
            .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
    {
        return Err(ApiError::invalid("Invalid infill fraction"));
    }
    let b = bulk(m)?;
    let model = &m["effective_permittivity"];
    let values = match model["model"].as_str() {
        Some("linear_volume_average") => fraction.iter().map(|f| 1. + f * (b - 1.)).collect(),
        Some("maxwell_garnett") => fraction
            .iter()
            .map(|f| 1. + 3. * f * (b - 1.) / (b + 2. - f * (b - 1.)))
            .collect(),
        Some("table") => {
            let rows = model["table"]
                .as_array()
                .filter(|v| !v.is_empty() && v.len() <= 4096)
                .ok_or_else(|| ApiError::invalid("Invalid effective-permittivity table"))?;
            let mut grid = Vec::new();
            let mut eps = Vec::new();
            let mut loss = Vec::new();
            for row in rows {
                grid.push(number(&row["infill_fraction"], "table fraction", 0., 1.)?);
                eps.push(number(&row["epsilon_r"], "table epsilon", 1., 100.)?);
                loss.push(number(&row["loss_tangent"], "table loss", 0., 2.)?);
            }
            increasing(&grid)?;
            if fraction
                .iter()
                .any(|v| *v < grid[0] - 1e-12 || *v > grid[grid.len() - 1] + 1e-12)
            {
                return Err(ApiError::invalid("Infill outside table; no extrapolation"));
            }
            fraction
                .iter()
                .map(|v| {
                    let er = interpolate(&grid, &eps, *v);
                    C::new(er, -er * interpolate(&grid, &loss, *v))
                })
                .collect()
        }
        _ => return Err(ApiError::invalid("Unknown effective-permittivity model")),
    };
    finite(values)
}
pub fn unit_cell_transmission(table: &Value, indices: &[usize], f: f64) -> Result<Vec<C>> {
    frequency(f)?;
    let grid = real_array(
        &table["frequency_grid_Hz"],
        "unit-cell frequencies",
        1e6,
        1e12,
    )?;
    increasing(&grid)?;
    if f < grid[0] - 1e-6 || f > grid[grid.len() - 1] + 1e-6 {
        return Err(ApiError::invalid(
            "Frequency outside unit-cell table; no extrapolation",
        ));
    }
    let states = table["states"]
        .as_array()
        .filter(|v| !v.is_empty() && v.len() <= 4096)
        .ok_or_else(|| ApiError::invalid("Bounded unit-cell states required"))?;
    if indices.len() > 262_144 || indices.iter().any(|v| *v >= states.len()) {
        return Err(ApiError::invalid("Unit-cell state index outside table"));
    }
    let mut coefficients = Vec::with_capacity(states.len());
    for state in states {
        let values = state["transmission"]
            .as_array()
            .filter(|v| v.len() == grid.len())
            .ok_or_else(|| ApiError::invalid("Unit-cell response count differs"))?;
        let response: Vec<C> = values.iter().map(complex).collect::<Result<_>>()?;
        let re: Vec<_> = response.iter().map(|v| v.re).collect();
        let im: Vec<_> = response.iter().map(|v| v.im).collect();
        coefficients.push(C::new(
            interpolate(&grid, &re, f),
            interpolate(&grid, &im, f),
        ));
    }
    finite(indices.iter().map(|i| coefficients[*i]).collect())
}
pub fn surface_response(lens: &Value, f: f64) -> Result<Vec<C>> {
    frequency(f)?;
    let family = lens["family"]
        .as_str()
        .ok_or_else(|| ApiError::invalid("Lens family required"))?;
    let reflective = match lens["interaction"].as_str() {
        Some("transmissive") => false,
        Some("reflective") => true,
        _ => return Err(ApiError::invalid("Unknown interaction")),
    };
    if reflective && !matches!(family, "dielectric_thickness" | "ideal_phase_sheet") {
        return Err(ApiError::invalid(
            "This reflective family is not implemented in the original planar model",
        ));
    }
    let values = match family {
        "ideal_phase_sheet" => real_array(&lens["phase_rad"], "phase", -1e6, 1e6)?
            .iter()
            .map(|p| C::new(0., *p).exp())
            .collect(),
        "dielectric_thickness" => {
            let h = real_array(&lens["thickness_m"], "thickness", 0., 1.)?;
            if reflective {
                grounded_slab_reflection(&h, f, &lens["material"], "pec_plane")?
            } else {
                slab_transmission(&h, f, &lens["material"])?
            }
        }
        "metal_zone_plate" => {
            let mask = real_array(&lens["mask"], "mask", 0., 1.)?;
            if mask.iter().any(|m| *m != 0. && *m != 1.) {
                return Err(ApiError::invalid("Zone-plate mask must be binary"));
            }
            mask.iter().map(|m| C::new(*m, 0.)).collect()
        }
        "dielectric_grin" => {
            let h = real_array(&lens["thickness_m"], "thickness", 0., 1.)?;
            let fraction = real_array(&lens["infill_fraction"], "infill", 0., 1.)?;
            if fraction.len() != h.len() {
                return Err(ApiError::invalid("Infill and thickness counts differ"));
            }
            let index: Vec<_> = effective_permittivity(&lens["material"], &fraction)?
                .iter()
                .map(|v| v.sqrt())
                .collect();
            slab_transmission_index(&h, f, &index)?
        }
        "transmitarray" => {
            let ids = lens["state_index"]
                .as_array()
                .filter(|v| !v.is_empty() && v.len() <= 262_144)
                .ok_or_else(|| ApiError::invalid("Bounded state indices required"))?;
            let indices: Vec<_> = ids
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            ApiError::invalid("Nonnegative integer state index required")
                        })
                })
                .collect::<Result<_>>()?;
            unit_cell_transmission(&lens["cell_table"], &indices, f)?
        }
        _ => return Err(ApiError::invalid("Unknown lens family")),
    };
    finite(values)
}
pub fn physical_depth(lens: &Value) -> Result<f64> {
    match lens["family"].as_str() {
        Some("ideal_phase_sheet" | "metal_zone_plate") => Ok(0.),
        Some("dielectric_thickness" | "dielectric_grin" | "transmitarray") => {
            Ok(real_array(&lens["thickness_m"], "thickness", 0., 1.)?
                .iter()
                .copied()
                .fold(0., f64::max))
        }
        _ => Err(ApiError::invalid("Unknown lens family")),
    }
}
