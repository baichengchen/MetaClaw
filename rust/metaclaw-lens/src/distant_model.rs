//! Fixed physical dielectric screen, bypass and phase-only source control from
//! the original distant-focus/collimation application. Analytical E only.
use crate::{
    distant_screen as rs, planar_candidate, planar_fields, planar_material, planar_weights,
};
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::f64::consts::PI;
type Result<T> = std::result::Result<T, ApiError>;
fn invalid(e: impl std::fmt::Display) -> ApiError {
    ApiError::invalid(e.to_string())
}
fn require(v: bool, s: &str) -> Result<()> {
    if v { Ok(()) } else { Err(invalid(s)) }
}
fn vector<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let values: Vec<f64> = serde_json::from_value(v.clone()).map_err(invalid)?;
    let a: [f64; N] = values
        .try_into()
        .map_err(|_| invalid("Vector size differs"))?;
    require(a.iter().all(|x| x.is_finite()), "Non-finite vector")?;
    Ok(a)
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid("Finite scalar required"))
}
fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
fn polarization(aperture: &Value) -> Result<[f64; 3]> {
    let r = planar_weights::rotation_matrix(vector(&aperture["transform"]["rotation_deg"])?)?;
    let p = vector::<3>(&aperture["polarization"])?;
    Ok(r.map(|row| row.iter().zip(p).map(|(a, b)| a * b).sum()))
}
pub(crate) fn surface(lens: &Value) -> Result<rs::Surface> {
    Ok(rs::Surface {
        size: vector(&lens["size_m"])?,
        origin: vector(&lens["transform"]["position_m"])?,
        cells: serde_json::from_value(lens["grid_shape"].clone()).map_err(invalid)?,
    })
}
fn dot(field: [C; 3], p: [f64; 3]) -> C {
    field.into_iter().zip(p).map(|(a, b)| a * b).sum()
}
pub fn collimation_direction(scene: &Value) -> Result<[f64; 3]> {
    let goal = &scene["beams"][0]["goal"];
    require(
        goal["kind"] == "collimation" && goal.get("reference").is_none_or(|v| v == "world"),
        "Collimation requires a world-referenced directional goal",
    )?;
    let direction = vector::<3>(&goal["direction"])?;
    require(
        direction[2] > 0. && direction[1].abs() <= 1e-12,
        "Collimation supports forward directions in the XZ plane",
    )?;
    require(
        direction[0].atan2(direction[2]).abs() + 0.025 < PI / 2.,
        "Angular window must stay inside transmitted half-space",
    )?;
    Ok(direction)
}
pub struct Screen {
    pub aperture: Value,
    pub lens: Value,
    pub weights: Vec<C>,
    pub frequency: f64,
    pub count: usize,
    pub bare: bool,
    pub surface: Vec<[f64; 3]>,
    pub area: f64,
    pub incident: Vec<[C; 3]>,
    pub transmission: Vec<C>,
    pub correction: Vec<[C; 3]>,
    max_bytes: usize,
}
impl Screen {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        aperture: &Value,
        weights: &[C],
        lens: &Value,
        frequency: f64,
        count: usize,
        ideal_target: Option<[f64; 3]>,
        bare: bool,
        max_bytes: usize,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Self> {
        require(
            count > 0 && count <= 640,
            "Distant screen axis exceeds original640 bound",
        )?;
        require(
            count * count * 160 <= max_bytes,
            "Screen preparation exceeds declared memory budget",
        )?;
        check()?;
        let grid = surface(lens)?;
        let (points, cells, area) = grid.grid(count)?;
        let incident = planar_fields::weighted_source_fields_with(
            aperture, &points, frequency, weights, check,
        )?;
        let transmission = if bare {
            vec![C::new(1., 0.); points.len()]
        } else if let Some(target) = ideal_target {
            require(target.iter().all(|v| v.is_finite()), "Invalid ideal target")?;
            let p = polarization(aperture)?;
            let scalar = incident.iter().map(|f| dot(*f, p)).collect::<Vec<_>>();
            let max = scalar.iter().map(|v| v.norm()).fold(0., f64::max);
            let k = 2. * PI * frequency / planar_weights::C0;
            points
                .iter()
                .zip(scalar)
                .map(|(point, s)| {
                    if s.norm() > max * 1e-10 {
                        C::from_polar(
                            1.,
                            -s.arg() + k * norm(std::array::from_fn(|i| point[i] - target[i])),
                        )
                    } else {
                        C::new(1., 0.)
                    }
                })
                .collect()
        } else {
            let thickness: Vec<f64> =
                serde_json::from_value(lens["thickness_m"].clone()).map_err(invalid)?;
            require(
                thickness.len() == grid.cells[0] * grid.cells[1],
                "Physical thickness roster differs",
            )?;
            let values = cells.iter().map(|i| thickness[*i]).collect::<Vec<_>>();
            let mut result = Vec::with_capacity(values.len());
            for chunk in values.chunks(65536) {
                check()?;
                result.extend(planar_material::slab_transmission(
                    chunk,
                    frequency,
                    &lens["material"],
                )?);
            }
            result
        };
        let correction = transmission
            .iter()
            .zip(&incident)
            .map(|(t, f)| f.map(|v| (*t - 1.) * v))
            .collect();
        Ok(Self {
            aperture: aperture.clone(),
            lens: lens.clone(),
            weights: weights.to_vec(),
            frequency,
            count,
            bare,
            surface: points,
            area,
            incident,
            transmission,
            correction,
            max_bytes,
        })
    }
    pub fn field(
        &self,
        points: &[[f64; 3]],
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<[C; 3]>> {
        check()?;
        let mut bare = planar_fields::weighted_source_fields_with(
            &self.aperture,
            points,
            self.frequency,
            &self.weights,
            check,
        )?;
        if self.bare {
            return Ok(bare);
        }
        let heights: Vec<f64> =
            serde_json::from_value(self.lens["thickness_m"].clone()).map_err(invalid)?;
        let origin = vector::<3>(&self.lens["transform"]["position_m"])?;
        let max = heights.into_iter().fold(0., f64::max);
        require(
            points.iter().all(|p| p[2] >= origin[2] + max - 1e-12),
            "All samples must be beyond the complete realized dielectric",
        )?;
        // Sum the actual paired correction values before direct integration;
        // there is no assumed field symmetry and no sample decimation.
        let fold_x = self.count.is_multiple_of(2) && points.iter().all(|p| p[0] == origin[0]);
        let fold_y = self.count.is_multiple_of(2) && points.iter().all(|p| p[1] == origin[1]);
        let (surface, correction) = if fold_x || fold_y {
            let half = self.count / 2;
            let x0 = if fold_x { half } else { 0 };
            let y0 = if fold_y { half } else { 0 };
            let mut s = Vec::new();
            let mut f = Vec::new();
            for y in y0..self.count {
                check()?;
                for x in x0..self.count {
                    let mut value = self.correction[y * self.count + x];
                    if fold_x {
                        for (c, v) in value.iter_mut().enumerate() {
                            *v += self.correction[y * self.count + self.count - 1 - x][c];
                        }
                    }
                    if fold_y {
                        for (c, v) in value.iter_mut().enumerate() {
                            let mut other =
                                self.correction[(self.count - 1 - y) * self.count + x][c];
                            if fold_x {
                                other += self.correction
                                    [(self.count - 1 - y) * self.count + self.count - 1 - x][c];
                            }
                            *v += other;
                        }
                    }
                    s.push(self.surface[y * self.count + x]);
                    f.push(value);
                }
            }
            (s, f)
        } else {
            (Vec::new(), Vec::new())
        };
        let extra = if fold_x || fold_y {
            rs::direct(
                points,
                &surface,
                &correction,
                self.area,
                self.frequency,
                check,
            )?
        } else {
            rs::direct(
                points,
                &self.surface,
                &self.correction,
                self.area,
                self.frequency,
                check,
            )?
        };
        for (p, d) in bare.iter_mut().zip(extra) {
            for c in 0..3 {
                p[c] += d[c];
            }
        }
        Ok(bare)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn plane(
        &self,
        z: f64,
        center: [f64; 2],
        extent: f64,
        step: f64,
        padding: f64,
        precision: rs::Precision,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<rs::Plane> {
        require(
            extent.is_finite() && extent > 0. && step.is_finite() && step > 0.,
            "Positive plane extent and step required",
        )?;
        let count = ((2. * extent + step * 0.25) / step).ceil() as usize;
        require(
            count >= 2 && count.checked_mul(count).is_some_and(|n| n <= 100000),
            "Dense plane exceeds100000points",
        )?;
        let delta = (-extent + step) - (-extent);
        let x = (0..count)
            .map(|i| -extent + i as f64 * delta + center[0])
            .collect::<Vec<_>>();
        let y = (0..count)
            .map(|i| -extent + i as f64 * delta + center[1])
            .collect::<Vec<_>>();
        let points = y
            .iter()
            .flat_map(|y| x.iter().map(move |x| [*x, *y, z]))
            .collect::<Vec<_>>();
        let mut fields = planar_fields::weighted_source_fields_with(
            &self.aperture,
            &points,
            self.frequency,
            &self.weights,
            check,
        )?;
        let mut padded = 0;
        let mut admitted_bytes = points.len() * 3 * 16;
        if !self.bare {
            let p = rs::plane(
                &self.correction,
                surface(&self.lens)?,
                self.count,
                z,
                self.frequency,
                center,
                padding,
                precision,
                self.max_bytes.saturating_sub(self.surface.len() * 160),
                check,
            )?;
            padded = p.padded;
            admitted_bytes += p.admitted_bytes;
            let xy = points.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>();
            for (field, extra) in fields.iter_mut().zip(rs::sample(&p, &xy)?) {
                for c in 0..3 {
                    field[c] += extra[c];
                }
            }
        }
        Ok(rs::Plane {
            x,
            y,
            fields,
            padded,
            precision,
            admitted_bytes,
        })
    }
    pub fn matched_weights(
        &self,
        amplitudes: &[f64],
        target: [f64; 3],
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(Vec<C>, Vec<C>)> {
        let pol = polarization(&self.aperture)?;
        let elements = planar_weights::aperture_elements(&self.aperture)?.len();
        require(
            elements
                .checked_mul(256 * 3 * 16)
                .and_then(|v| v.checked_add(self.surface.len() * 160))
                .is_some_and(|n| n <= self.max_bytes),
            "Matching basis exceeds the declared memory budget",
        )?;
        let base = planar_fields::source_basis(&self.aperture, &[target], self.frequency)?;
        require(
            amplitudes.len() == base.elements()
                && amplitudes.iter().all(|v| v.is_finite() && *v >= 0.),
            "Matching amplitudes differ from aperture",
        )?;
        let mut transfer = (0..base.elements())
            .map(|i| {
                (0..3)
                    .map(|c| base.get(0, c, i).unwrap() * pol[c])
                    .sum::<C>()
            })
            .collect::<Vec<_>>();
        if !self.bare {
            let k = 2. * PI * self.frequency / planar_weights::C0;
            for (start, chunk) in self.surface.chunks(256).enumerate() {
                check()?;
                let basis = planar_fields::source_basis(&self.aperture, chunk, self.frequency)?;
                for (p, s) in chunk.iter().enumerate() {
                    let d = std::array::from_fn(|i| target[i] - s[i]);
                    let r = norm(d);
                    require(r > 0., "Target intersects screen")?;
                    let kernel = C::new(1., k * r) * d[2].max(0.) * C::from_polar(1., -k * r)
                        / (2. * PI * r.powi(3))
                        * self.area
                        * (self.transmission[start * 256 + p] - 1.);
                    for (i, v) in transfer.iter_mut().enumerate() {
                        let field = (0..3)
                            .map(|c| basis.get(p, c, i).unwrap() * pol[c])
                            .sum::<C>();
                        *v += kernel * field;
                    }
                }
            }
        }
        let mut weights = amplitudes
            .iter()
            .zip(&transfer)
            .map(|(a, t)| C::from_polar(*a, -t.arg()))
            .collect::<Vec<_>>();
        let length = weights.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        require(
            length.is_finite() && length > 0.,
            "Nonzero matching amplitudes required",
        )?;
        for w in &mut weights {
            *w /= length;
        }
        Ok((weights, transfer))
    }
}
pub fn synthesize(
    scene: &Value,
    id: &str,
    collimation: bool,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    let direction = if collimation {
        Some(collimation_direction(scene)?)
    } else {
        None
    };
    if !scene["initial_candidate"].is_null() {
        return planar_candidate::compile_candidate(scene, None, id, check);
    }
    let mut lens = scene["lenses"][0].clone();
    let grid = surface(&lens)?;
    require(
        grid.cells[0] == grid.cells[1],
        "Distant synthesis requires square fabrication grid",
    )?;
    let (points, _, _) = grid.grid(grid.cells[0])?;
    let f = number(&scene["reference_frequency_Hz"])?;
    let weights = planar_weights::excitation_weights(
        &scene["tx"],
        &scene["beams"][0]["tx"],
        f,
        Some(f),
        false,
    )?;
    let incident =
        planar_fields::weighted_source_fields_with(&scene["tx"], &points, f, &weights, check)?;
    let pol = polarization(&scene["tx"])?;
    let scalar = incident.iter().map(|f| dot(*f, pol)).collect::<Vec<_>>();
    let max = scalar.iter().map(|v| v.norm()).fold(0., f64::max);
    let target = match direction {
        Some(v) => v,
        None => vector::<3>(&scene["distant_focus"]["phase_design_target_m"])?,
    };
    let k = 2. * PI * f / planar_weights::C0;
    let offset = number(&lens["phase_offset_rad"])?;
    let phase = points
        .iter()
        .zip(scalar)
        .map(|(p, s)| {
            if s.norm() > max * 1e-10 {
                let travel = if collimation {
                    -p.iter().zip(target).map(|(a, b)| a * b).sum::<f64>()
                } else {
                    norm(std::array::from_fn(|i| p[i] - target[i]))
                };
                C::from_polar(1., -s.arg() + k * travel + offset).arg()
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    let slope = k * (number(&lens["material"]["epsilon_r"])?.sqrt() - 1.);
    require(
        slope > 0.,
        "Distant dielectric requires epsilon_r greater than one",
    )?;
    let low = number(&lens["min_thickness_m"])?;
    let high = number(&lens["max_thickness_m"])?;
    let step = number(&lens["thickness_step_m"])?;
    require(step > 0. && high >= low, "Invalid fabrication bounds")?;
    let thickness = phase
        .iter()
        .map(|p| {
            ((((-p - slope * low).rem_euclid(2. * PI) / slope + low) / step).round_ties_even()
                * step)
                .clamp(low, high)
        })
        .collect::<Vec<_>>();
    lens["phase_rad"] = json!(phase);
    lens["thickness_m"] = json!(thickness);
    let candidate = json!({"schema":"metahz.lens-candidate/v1","id":id,"lenses":[lens],"optimized_variables":[],"locked_variables":["material","source_geometry"],"initialization":if collimation{"New physical collimation design: conjugated incident phase and a plane-wave output direction; no finite spherical focus"}else{"Actual tapered illumination and frozen spherical phase-design target mapped to quantized lossy dielectric heights"}});
    planar_candidate::validate_candidate(scene, &candidate)?;
    Ok(candidate)
}
