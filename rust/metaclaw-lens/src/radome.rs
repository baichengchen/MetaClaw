//! Original scalar Kirchhoff square-cap calculation, streamed over every cell.
//! This is neither a vector Maxwell solve nor proof of a three-kilometre focus.
use crate::radome_contract as contract;
use metaclaw_contracts::{ApiError, ErrorCode};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{f64::consts::PI, time::Instant};
type Result<T> = std::result::Result<T, ApiError>;
pub const LIMITATIONS: [&str; 9] = [
    "Scalar Kirchhoff surface correction with a prescribed local slab response; not a vector Maxwell solution or full-wave validation.",
    "Each logical fabrication cell contributes once at its midpoint. This does not establish within-cell quadrature or physical convergence.",
    "The cap covers a square upper aperture around the point source; it is not a closed spherical enclosure.",
    "Normal-incidence flat-slab coefficients omit lateral coupling, actual refraction through the shaped shell, vector polarization, multiple scattering and source back reaction.",
    "The radial dielectric columns are collapsed to the reference cap for propagation; finite-thickness exit displacement, outer-surface normals and stepped sidewall scattering are not solved.",
    "PLA permittivity and loss are user assumptions. No measured material dispersion, antenna calibration, manufacturing or mechanical qualification is supplied.",
    "Free-space propagation excludes atmospheric oxygen absorption near 60 GHz, weather, blockage and multipath; no received watts, gain, SNR or working-link range claim.",
    "The requested 3 km target is an objective location. Sparse diagnostic probes do not establish a unique three-dimensional focus or beamwidth.",
    "Preview samples are a display of the compact geometry. No STL or fabrication-qualified 100-million-cell mesh is exported.",
];
fn xyz(v: &Value) -> [f64; 3] {
    std::array::from_fn(|i| v[i].as_f64().unwrap())
}
fn norm(p: [f64; 3]) -> f64 {
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}
fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn outgoing(phase: f64) -> C {
    C::new(phase.cos(), -phase.sin())
}
struct Geometry {
    nx: usize,
    ny: usize,
    pitch: f64,
    radius: f64,
    source: [f64; 3],
    target: [f64; 3],
    k: f64,
    lo: f64,
    step: f64,
    max_step: f64,
    corner2: f64,
    slope: f64,
}
impl Geometry {
    fn new(s: &Value) -> Self {
        let nx = s["grid_shape"][0].as_u64().unwrap() as usize;
        let ny = s["grid_shape"][1].as_u64().unwrap() as usize;
        let pitch = s["pitch_m"].as_f64().unwrap();
        let lo = s["realization"]["min_thickness_m"].as_f64().unwrap();
        let hi = s["realization"]["max_thickness_m"].as_f64().unwrap();
        let step = s["realization"]["thickness_step_m"].as_f64().unwrap();
        let k = 2. * PI * s["frequency_Hz"].as_f64().unwrap() / contract::C0;
        Self {
            nx,
            ny,
            pitch,
            radius: s["cap_radius_m"].as_f64().unwrap(),
            source: xyz(&s["source_m"]),
            target: minus(xyz(&s["target_m"]), xyz(&s["source_m"])),
            k,
            lo,
            step,
            max_step: ((hi - lo) / step + 1e-10).floor(),
            corner2: (nx as f64 * pitch / 2.).powi(2) + (ny as f64 * pitch / 2.).powi(2),
            slope: k * (s["material"]["epsilon_r"].as_f64().unwrap().sqrt() - 1.),
        }
    }
    fn point(&self, index: usize) -> [f64; 3] {
        let x = ((index % self.nx) as f64 + 0.5 - self.nx as f64 / 2.) * self.pitch;
        let y = ((index / self.nx) as f64 + 0.5 - self.ny as f64 / 2.) * self.pitch;
        [x, y, (self.radius * self.radius - x * x - y * y).sqrt()]
    }
    fn height(&self, c: &Candidate, q: [f64; 3]) -> f64 {
        match c.control.as_str() {
            "bare" => 0.,
            "uniform" => self.lo,
            _ => {
                let [x, y, _] = q;
                let rho2 = (x * x + y * y) / self.corner2;
                let v = &c.values;
                let phase = self.k
                    * (self.radius + norm(minus(self.target, q)) - norm(self.target))
                    + v[0]
                    + v[1] * rho2
                    + v[2] * rho2 * rho2
                    + v[3] * (x * x - y * y) / self.corner2;
                let raw =
                    self.lo + (-phase - self.slope * self.lo).rem_euclid(2. * PI) / self.slope;
                self.lo
                    + ((raw - self.lo) / self.step)
                        .round_ties_even()
                        .clamp(0., self.max_step)
                        * self.step
            }
        }
    }
}
struct Candidate {
    control: String,
    values: Vec<f64>,
}
fn checked_candidate(s: &Value, c: &Value) -> Result<Candidate> {
    if c["schema"] != contract::CANDIDATE_SCHEMA
        || !matches!(c["control"].as_str(), Some("design" | "bare" | "uniform"))
        || c["representation"] != "quantized_spherical_cap_height_function"
        || !c["id"]
            .as_str()
            .is_some_and(|x| !x.is_empty() && x.len() <= 200)
    {
        return Err(ApiError::invalid("Invalid compact candidate"));
    }
    Ok(Candidate {
        control: c["control"].as_str().unwrap().into(),
        values: contract::validate_coefficient_values(s, &c["coefficients_rad"])?,
    })
}
pub fn compile_candidate(
    s: &Value,
    values: Option<&[f64]>,
    control: &str,
    id: &str,
) -> Result<Value> {
    if contract::is_v2(s) {
        return compile_candidate_v2(s, values, control, id);
    }
    contract::validate_scene(s)?;
    if !matches!(control, "design" | "bare" | "uniform") || id.is_empty() || id.len() > 200 {
        return Err(ApiError::invalid(
            "Unsupported cap control or candidate identity",
        ));
    }
    let values = match values {
        Some(v) => contract::validate_coefficients(s, v)?,
        None => contract::validate_coefficient_values(s, &s["design"]["coefficients_rad"])?,
    };
    Ok(
        json!({"schema":contract::CANDIDATE_SCHEMA,"id":id,"representation":"quantized_spherical_cap_height_function","control":control,"coefficients_rad":values}),
    )
}
pub fn cell_geometry(s: &Value, indices: &[usize]) -> Result<Vec<[f64; 3]>> {
    if contract::is_v2(s) {
        return cell_geometry_v2(s, indices);
    }
    contract::validate_scene(s)?;
    let g = Geometry::new(s);
    if indices.iter().any(|&i| i >= g.nx * g.ny) {
        return Err(ApiError::invalid("Cell index outside the procedural grid"));
    }
    Ok(indices.iter().map(|&i| g.point(i)).collect())
}
pub fn heights(s: &Value, c: &Value, points: &[[f64; 3]]) -> Result<Vec<f64>> {
    if contract::is_v2(s) {
        return heights_v2(s, c, points);
    }
    contract::validate_scene(s)?;
    let c = checked_candidate(s, c)?;
    let g = Geometry::new(s);
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err(ApiError::invalid("Finite local coordinates required"));
    }
    Ok(points.iter().map(|&q| g.height(&c, q)).collect())
}
fn preview(g: &Geometry, c: &Candidate) -> Value {
    let samples = |n: usize| -> Vec<usize> {
        let count = n.min(33);
        let mut out = Vec::new();
        for i in 0..count {
            let index = if count == 1 {
                0
            } else {
                ((n - 1) as f64 / (count - 1) as f64 * i as f64).round_ties_even() as usize
            };
            if out.last() != Some(&index) {
                out.push(index);
            }
        }
        out
    };
    let xs = samples(g.nx);
    let ys = samples(g.ny);
    let mut indices = Vec::new();
    let mut points = Vec::new();
    let mut thickness = Vec::new();
    for &y in &ys {
        for &x in &xs {
            let i = y * g.nx + x;
            let q = g.point(i);
            indices.push(i);
            points.push(std::array::from_fn::<_, 3, _>(|a| q[a] + g.source[a]));
            thickness.push(g.height(c, q));
        }
    }
    json!({"sample_grid_shape":[xs.len(),ys.len()],"points_m":points,"thickness_m":thickness,"cell_indices":indices,
        "semantics":"display samples of procedural geometry; not a reduced solver grid"})
}
pub fn geometry_preview(s: &Value, c: &Value) -> Result<Value> {
    if contract::is_v2(s) {
        return geometry_preview_v2(s, c);
    }
    contract::validate_scene(s)?;
    let c = checked_candidate(s, c)?;
    Ok(preview(&Geometry::new(s), &c))
}
#[derive(Clone, Copy, Default)]
struct Sum {
    value: C,
    correction: C,
}
impl Sum {
    fn add(&mut self, term: C) {
        let updated = self.value + term;
        self.correction += if self.value.norm() >= term.norm() {
            (self.value - updated) + term
        } else {
            (term - updated) + self.value
        };
        self.value = updated;
    }
    fn total(self) -> C {
        self.value + self.correction
    }
}
fn complex(values: &[C]) -> Value {
    json!({"real":values.iter().map(|x|x.re).collect::<Vec<_>>(),"imag":values.iter().map(|x|x.im).collect::<Vec<_>>()})
}
pub fn evaluate(
    s: &Value,
    c: Option<&Value>,
    new_candidate_id: &str,
    final_probes: bool,
    cancel: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    if contract::is_v2(s) {
        return evaluate_v2(s, c, new_candidate_id, final_probes, cancel, progress);
    }
    let s = contract::validate_scene(s)?;
    let candidate = match c {
        Some(c) => c.clone(),
        None => compile_candidate(&s, None, "design", new_candidate_id)?,
    };
    let c = checked_candidate(&s, &candidate)?;
    let g = Geometry::new(&s);
    let start = Instant::now();
    let max_seconds = s["optimization"]["max_seconds"].as_f64().unwrap();
    let mut check = || -> Result<()> {
        cancel()?;
        if start.elapsed().as_secs_f64() >= max_seconds {
            Err(ApiError::new(
                ErrorCode::Cancelled,
                "Procedural radome exhausted declared wall-time allowance",
            ))
        } else {
            Ok(())
        }
    };
    check()?;
    let offsets = if final_probes {
        s["observation"]["offsets_m"]
            .as_array()
            .unwrap()
            .iter()
            .map(xyz)
            .collect::<Vec<_>>()
    } else {
        vec![[0.; 3]]
    };
    let target = xyz(&s["target_m"]);
    let points: Vec<[f64; 3]> = offsets
        .iter()
        .map(|v| std::array::from_fn(|i| target[i] + v[i]))
        .collect();
    let observers: Vec<_> = points.iter().map(|&p| minus(p, g.source)).collect();
    let bare: Vec<_> = observers
        .iter()
        .map(|&p| {
            let d = norm(p);
            outgoing(g.k * d) / d
        })
        .collect();
    let mut sums = vec![Sum::default(); points.len()];
    let n = g.nx * g.ny;
    let chunk = s["solver"]["cell_chunk_size"].as_u64().unwrap() as usize;
    let incident = outgoing(g.k * g.radius) / g.radius;
    let mut transmitted = 0.;
    let mut total_area = 0.;
    let mut evaluated = 0;
    let mut geometry_seconds = 0.;
    let mut probe_seconds = 0.;
    let mut last_progress = -f64::INFINITY;
    if c.control != "bare" {
        for begin in (0..n).step_by(chunk) {
            check()?;
            let stop = (begin + chunk).min(n);
            let geometry_start = Instant::now();
            let mut cells = Vec::with_capacity(stop - begin);
            for i in begin..stop {
                if (i - begin) % 1024 == 0 {
                    check()?;
                }
                let q = g.point(i);
                let h = g.height(&c, q);
                let t = crate::hemisphere::slab_transmission(
                    h,
                    s["frequency_Hz"].as_f64().unwrap(),
                    s["material"]["epsilon_r"].as_f64().unwrap(),
                    s["material"]["loss_tangent"].as_f64().unwrap(),
                )?;
                let area = g.pitch * g.pitch * g.radius / q[2];
                transmitted += t.norm_sqr() * area;
                total_area += area;
                cells.push((q, (t - C::new(1., 0.)) * incident * area));
            }
            geometry_seconds += geometry_start.elapsed().as_secs_f64();
            let probe_start = Instant::now();
            for (j, &observer) in observers.iter().enumerate() {
                check()?;
                let mut subtotal = Sum::default();
                for (i, &(q, delta)) in cells.iter().enumerate() {
                    if i % 1024 == 0 {
                        check()?;
                    }
                    let v = minus(observer, q);
                    let d = norm(v);
                    let cosine = (v[0] * q[0] + v[1] * q[1] + v[2] * q[2]) / (d * g.radius);
                    let kernel = outgoing(g.k * d) / (4. * PI * d)
                        * (C::new(1. / g.radius, g.k) + C::new(1. / d, g.k) * cosine);
                    subtotal.add(kernel * delta);
                }
                sums[j].add(subtotal.total());
            }
            probe_seconds += probe_start.elapsed().as_secs_f64();
            evaluated = stop;
            let elapsed = start.elapsed().as_secs_f64();
            if elapsed - last_progress >= 0.5 || stop == n {
                progress(
                    json!({"phase":"radome_evaluate","cells_completed":stop,"total_cells":n,"probe_count":points.len(),"elapsed_seconds":elapsed}),
                );
                last_progress = elapsed;
            }
        }
    }
    check()?;
    let fields: Vec<_> = bare.iter().zip(sums).map(|(&b, s)| b + s.total()).collect();
    if fields
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(ApiError::invalid(
            "Nonfinite scalar field; candidate is not admitted",
        ));
    }
    let intensity = fields[0].norm_sqr();
    let bare_intensity = bare[0].norm_sqr();
    let metrics = json!({"target_intensity":intensity,"bare_target_intensity":bare_intensity,"target_enhancement_dB":10.*(intensity/bare_intensity).max(1e-300).log10(),
        "local_slab_transmission_fraction":if total_area>0. {transmitted/total_area}else{1.}});
    Ok(
        json!({"schema":contract::RESULT_SCHEMA,"scene":s,"source_scene":s,"candidate":candidate,"candidate_id":candidate["id"],"fidelity":"analytical",
        "metrics":metrics,"observation":{"points_m":points,"bare":complex(&bare),"lens":complex(&fields)},
        "evaluation":{"physical_cell_count":n,"evaluated_cell_count":evaluated,"probe_count":points.len(),"surface_rule":"one_midpoint_per_logical_cell","full_grid_evaluated":evaluated==n,
            "full_wave":false,"elapsed_seconds":start.elapsed().as_secs_f64(),"geometry_wall_seconds":geometry_seconds,"probe_wall_seconds":probe_seconds,
            "baseline_shortcut":if c.control=="bare" {json!("exact bare point source; no lens integral")} else {Value::Null},"max_cell_chunk":chunk.min(n),"complex_dtype":"complex128"},
        "geometry_preview":preview(&g,&c),"normalization":"Same unit scalar point-source amplitude exp(-ikR)/R for every candidate and control; no per-candidate scaling",
        "provenance":{"model":"source-centered-spherical-cap-kirchhoff-local-slab-v1","phasor":"exp(+j omega t), outgoing exp(-j k R)","scientific_validation":false,"calibrated":false,
            "candidate_binding":"complete scene plus compact quantized height function coefficients"},"limitations":LIMITATIONS}),
    )
}

// ---------------------------------------------------------------------------
// v2: HARP cell-table ring levels on the polar-ring tessellation.
// ---------------------------------------------------------------------------

pub const REPRESENTATION_V2: &str = "harp_cell_table_ring_levels";
pub const SURFACE_RULE_V2: &str = "one_midpoint_per_ring_sector";
pub const MODEL_V2: &str = "source-centered-spherical-cap-kirchhoff-harp-cell-table-v2";
pub const LIMITATIONS_V2: [&str; 10] = [
    "Global propagation is a scalar Kirchhoff surface sum over cell midpoints; it is not a vector Maxwell solution of the whole cap.",
    "Cell responses come from HARP periodic-cell and meridian-strip full-wave solves at normal incidence on an unrolled, locally flat model; oblique incidence, curvature and the true shell geometry are not solved.",
    "Coupled (meridian-strip) cell data are exact only for zero design coefficients and the retained source and target; other coefficients reuse the per-ring coupling ratio as an approximation.",
    "Each ring sector contributes once at its midpoint with an equal share of the exact spherical band area. This does not establish within-cell quadrature or physical convergence.",
    "The cap covers a square footprint around the point source; it is not a closed spherical enclosure, and finite-thickness exit displacement and stepped sidewall scattering are not solved.",
    "PLA permittivity and loss are user assumptions. No measured material dispersion, antenna calibration, manufacturing or mechanical qualification is supplied.",
    "No measured hardware. Free-space propagation excludes atmospheric oxygen absorption near 60 GHz, weather, blockage and multipath; no received watts, gain, SNR or working-link range claim.",
    "The 3 km target is an objective location. Sparse diagnostic probes do not establish a unique three-dimensional focus or beamwidth; no 3 km focus claim is made.",
    "Preview samples are a display of the compact geometry. No STL or fabrication-qualified mesh is exported.",
    "Every ring has one base thickness level, computed on the phi = 0 meridian, so the lens is azimuthally symmetric about the +z axis through the source before the four coefficients are applied. A target displaced laterally from that axis is not focused by the focal formula; the evaluation still reports the scalar field of the lens as built at that target.",
];
pub const PLACEHOLDER_LIMITATION_V2: &str = "The embedded design asset is a development placeholder, not a retained HARP study; this evaluation is for development only and is not a result.";

/// The v2 limitation list for an embedded design asset.
pub fn limitations_v2(design: &crate::radome_design::Design) -> Vec<&'static str> {
    let mut out = LIMITATIONS_V2.to_vec();
    if !design.is_retained() {
        out.push(PLACEHOLDER_LIMITATION_V2);
    }
    out
}

struct V2 {
    d: &'static crate::radome_design::Design,
    k: f64,
    radius: f64,
    arc: f64,
    half: f64,
    corner2: f64,
    source: [f64; 3],
    coupled: bool,
    /// b_r, the ring base level with zero coefficients.
    base: Vec<usize>,
    /// b'_r, the principal level used as the reference for coefficient phases.
    base_principal: Vec<usize>,
    /// Stored level of the retained design's ring r (for the coupling ratio).
    stored: Vec<usize>,
    coupled_transmission: Vec<C>,
    kappa: Vec<C>,
}
impl V2 {
    fn new(s: &Value) -> Result<Self> {
        use crate::radome_design as rd;
        let d = rd::design()?;
        let t = &d.tessellation;
        let compensated = s["design"]["profile"] == "coupling_compensated";
        let source = xyz(&s["source_m"]);
        let target = minus(xyz(&s["target_m"]), source);
        let radius = s["cap_radius_m"].as_f64().unwrap();
        let k = 2. * PI * s["frequency_Hz"].as_f64().unwrap() / contract::C0;
        let profile = if compensated {
            &d.compensated
        } else {
            &d.focal
        };
        let base: Vec<usize> = if compensated {
            profile.levels.clone()
        } else {
            t.rings
                .iter()
                .map(|ring| {
                    d.level_for_delay(
                        (-rd::focal_phase(k, radius, ring.theta, target)).rem_euclid(2. * PI),
                    )
                })
                .collect()
        };
        let base_principal = base
            .iter()
            .map(|&b| {
                if b < d.principal_level_count {
                    b
                } else {
                    d.level_for_delay(d.delay[b].rem_euclid(2. * PI))
                }
            })
            .collect();
        let kappa = profile
            .coupled_transmission
            .iter()
            .zip(&profile.levels)
            .map(|(&c, &l)| c / d.transmission[l])
            .collect();
        Ok(Self {
            d,
            k,
            radius,
            arc: t.arc,
            half: t.half,
            corner2: 2. * t.half * t.half,
            source,
            coupled: s["solver"]["cell_response"] == "harp_coupled_strip",
            base,
            base_principal,
            stored: profile.levels.clone(),
            coupled_transmission: profile.coupled_transmission.clone(),
            kappa,
        })
    }
    /// Thickness level of a design cell of ring r at (x, y) relative to the source.
    fn design_level(&self, values: &[f64], ring: usize, x: f64, y: f64) -> usize {
        let rho2 = (x * x + y * y) / self.corner2;
        let dphi = values[0]
            + values[1] * rho2
            + values[2] * rho2 * rho2
            + values[3] * (x * x - y * y) / self.corner2;
        if dphi == 0. {
            self.base[ring]
        } else {
            self.d.level_for_delay(
                (self.d.delay[self.base_principal[ring]] - dphi).rem_euclid(2. * PI),
            )
        }
    }
    /// Level and transmission of one cell; `None` for the bare control.
    fn cell(&self, c: &Candidate, ring: usize, x: f64, y: f64) -> Option<(usize, C)> {
        match c.control.as_str() {
            "bare" => None,
            "uniform" => Some((0, self.d.transmission[0])),
            _ => {
                let level = self.design_level(&c.values, ring, x, y);
                let t = if !self.coupled {
                    self.d.transmission[level]
                } else if level == self.stored[ring] {
                    // kappa_r * transmission[stored] is coupled_transmission[r] exactly.
                    self.coupled_transmission[ring]
                } else {
                    self.d.transmission[level] * self.kappa[ring]
                };
                Some((level, t))
            }
        }
    }
    fn thickness(&self, c: &Candidate, ring: usize, x: f64, y: f64) -> f64 {
        self.cell(c, ring, x, y)
            .map_or(0., |(level, _)| self.d.thickness(level))
    }
    /// Ring containing the polar projection of (x, y), clamped to the last ring.
    fn ring_of(&self, x: f64, y: f64) -> usize {
        let r = (x * x + y * y).sqrt();
        let index = ((r / self.radius).min(1.).asin() * self.radius / self.arc).floor();
        (index.max(0.) as usize).min(self.d.tessellation.rings.len() - 1)
    }
}

fn checked_candidate_v2(s: &Value, c: &Value) -> Result<Candidate> {
    if c["schema"] != contract::CANDIDATE_SCHEMA_V2
        || !matches!(c["control"].as_str(), Some("design" | "bare" | "uniform"))
        || c["representation"] != REPRESENTATION_V2
        || !c["id"]
            .as_str()
            .is_some_and(|x| !x.is_empty() && x.len() <= 200)
    {
        return Err(ApiError::invalid("Invalid compact candidate"));
    }
    Ok(Candidate {
        control: c["control"].as_str().unwrap().into(),
        values: contract::validate_coefficient_values(s, &c["coefficients_rad"])?,
    })
}
fn compile_candidate_v2(
    s: &Value,
    values: Option<&[f64]>,
    control: &str,
    id: &str,
) -> Result<Value> {
    contract::validate_scene(s)?;
    if !matches!(control, "design" | "bare" | "uniform") || id.is_empty() || id.len() > 200 {
        return Err(ApiError::invalid(
            "Unsupported cap control or candidate identity",
        ));
    }
    let values = match values {
        Some(v) => contract::validate_coefficients(s, v)?,
        None => contract::validate_coefficient_values(s, &s["design"]["coefficients_rad"])?,
    };
    Ok(
        json!({"schema":contract::CANDIDATE_SCHEMA_V2,"id":id,"representation":REPRESENTATION_V2,"control":control,"coefficients_rad":values}),
    )
}
/// v2 cell centres (relative to the source) by ring-order cell index.
fn cell_geometry_v2(s: &Value, indices: &[usize]) -> Result<Vec<[f64; 3]>> {
    contract::validate_scene(s)?;
    let d = crate::radome_design::design()?;
    if indices
        .iter()
        .any(|&i| i as u64 >= d.tessellation.cell_count)
    {
        return Err(ApiError::invalid("Cell index outside the procedural grid"));
    }
    let mut order: Vec<(usize, usize)> = indices.iter().copied().enumerate().collect();
    order.sort_by_key(|&(_, i)| i);
    let mut out = vec![[0.; 3]; indices.len()];
    let mut cells = crate::radome_design::Cells::new(&d.tessellation).enumerate();
    let mut current: Option<(usize, [f64; 3])> = None;
    for (slot, index) in order {
        while current.is_none_or(|(i, _)| i < index) {
            current = Some(
                cells
                    .next()
                    .map(|(i, (_, q))| (i, q))
                    .ok_or_else(|| ApiError::invalid("Radome tessellation ended early"))?,
            );
        }
        out[slot] = current.unwrap().1;
    }
    Ok(out)
}
/// v2 thickness at local points (relative to the source): the ring of the
/// point's polar projection at the point's own coefficient phase.
fn heights_v2(s: &Value, c: &Value, points: &[[f64; 3]]) -> Result<Vec<f64>> {
    contract::validate_scene(s)?;
    let c = checked_candidate_v2(s, c)?;
    let g = V2::new(s)?;
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err(ApiError::invalid("Finite local coordinates required"));
    }
    Ok(points
        .iter()
        .map(|&[x, y, _]| g.thickness(&c, g.ring_of(x, y), x, y))
        .collect())
}
fn preview_v2(g: &V2, c: &Candidate) -> Value {
    const N: usize = 33;
    let step = 2. * g.half / (N - 1) as f64;
    let axis: Vec<f64> = (0..N)
        .map(|i| {
            if i == N - 1 {
                g.half
            } else {
                -g.half + i as f64 * step
            }
        })
        .collect();
    let r = g.radius;
    let mut points = Vec::with_capacity(N * N);
    let mut thickness = Vec::with_capacity(N * N);
    let mut rings = Vec::with_capacity(N * N);
    for &y in &axis {
        for &x in &axis {
            let rho2 = x * x + y * y;
            if rho2 < r * r {
                let ring = g.ring_of(x, y);
                points.push(json!([
                    r * (x / r) + g.source[0],
                    r * (y / r) + g.source[1],
                    r * (1. - rho2 / (r * r)).sqrt() + g.source[2]
                ]));
                thickness.push(json!(g.thickness(c, ring, x, y)));
                rings.push(json!(ring));
            } else {
                points.push(Value::Null);
                thickness.push(Value::Null);
                rings.push(Value::Null);
            }
        }
    }
    json!({"sample_grid_shape":[N,N],"points_m":points,"thickness_m":thickness,"ring_indices":rings,
        "semantics":"display samples of procedural geometry; not a reduced solver grid"})
}
fn geometry_preview_v2(s: &Value, c: &Value) -> Result<Value> {
    contract::validate_scene(s)?;
    let c = checked_candidate_v2(s, c)?;
    Ok(preview_v2(&V2::new(s)?, &c))
}
fn evaluate_v2(
    s: &Value,
    c: Option<&Value>,
    new_candidate_id: &str,
    final_probes: bool,
    cancel: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    let s = contract::validate_scene(s)?;
    let candidate = match c {
        Some(c) => c.clone(),
        None => compile_candidate_v2(&s, None, "design", new_candidate_id)?,
    };
    let c = checked_candidate_v2(&s, &candidate)?;
    let g = V2::new(&s)?;
    let tessellation = &g.d.tessellation;
    let start = Instant::now();
    let max_seconds = s["optimization"]["max_seconds"].as_f64().unwrap();
    let mut check = || -> Result<()> {
        cancel()?;
        if start.elapsed().as_secs_f64() >= max_seconds {
            Err(ApiError::new(
                ErrorCode::Cancelled,
                "Procedural radome exhausted declared wall-time allowance",
            ))
        } else {
            Ok(())
        }
    };
    check()?;
    let offsets = if final_probes {
        s["observation"]["offsets_m"]
            .as_array()
            .unwrap()
            .iter()
            .map(xyz)
            .collect::<Vec<_>>()
    } else {
        vec![[0.; 3]]
    };
    let target = xyz(&s["target_m"]);
    let points: Vec<[f64; 3]> = offsets
        .iter()
        .map(|v| std::array::from_fn(|i| target[i] + v[i]))
        .collect();
    let observers: Vec<_> = points.iter().map(|&p| minus(p, g.source)).collect();
    let bare: Vec<_> = observers
        .iter()
        .map(|&p| {
            let d = norm(p);
            outgoing(g.k * d) / d
        })
        .collect();
    let mut sums = vec![Sum::default(); points.len()];
    let n = tessellation.cell_count as usize;
    let chunk = s["solver"]["cell_chunk_size"].as_u64().unwrap() as usize;
    let incident = outgoing(g.k * g.radius) / g.radius;
    let mut transmitted = 0.;
    let mut total_area = 0.;
    let mut evaluated = 0;
    let mut geometry_seconds = 0.;
    let mut probe_seconds = 0.;
    let mut last_progress = -f64::INFINITY;
    if c.control != "bare" {
        let mut cursor = crate::radome_design::Cells::new(tessellation);
        let mut cells = Vec::with_capacity(chunk.min(n));
        for begin in (0..n).step_by(chunk) {
            check()?;
            let stop = (begin + chunk).min(n);
            let geometry_start = Instant::now();
            cells.clear();
            for i in begin..stop {
                if (i - begin) % 1024 == 0 {
                    check()?;
                }
                let (ring, q) = cursor
                    .next()
                    .ok_or_else(|| ApiError::invalid("Radome tessellation ended early"))?;
                let (_, t) = g.cell(&c, ring, q[0], q[1]).unwrap();
                let area = tessellation.rings[ring].area;
                transmitted += t.norm_sqr() * area;
                total_area += area;
                cells.push((q, (t - C::new(1., 0.)) * incident * area));
            }
            geometry_seconds += geometry_start.elapsed().as_secs_f64();
            let probe_start = Instant::now();
            for (j, &observer) in observers.iter().enumerate() {
                check()?;
                let mut subtotal = Sum::default();
                for (i, &(q, delta)) in cells.iter().enumerate() {
                    if i % 1024 == 0 {
                        check()?;
                    }
                    let v = minus(observer, q);
                    let d = norm(v);
                    let cosine = (v[0] * q[0] + v[1] * q[1] + v[2] * q[2]) / (d * g.radius);
                    let kernel = outgoing(g.k * d) / (4. * PI * d)
                        * (C::new(1. / g.radius, g.k) + C::new(1. / d, g.k) * cosine);
                    subtotal.add(kernel * delta);
                }
                sums[j].add(subtotal.total());
            }
            probe_seconds += probe_start.elapsed().as_secs_f64();
            evaluated = stop;
            let elapsed = start.elapsed().as_secs_f64();
            if elapsed - last_progress >= 0.5 || stop == n {
                progress(
                    json!({"phase":"radome_evaluate","cells_completed":stop,"total_cells":n,"probe_count":points.len(),"elapsed_seconds":elapsed}),
                );
                last_progress = elapsed;
            }
        }
        if cursor.next().is_some() {
            return Err(ApiError::invalid(
                "Radome tessellation has more cells than declared",
            ));
        }
    }
    check()?;
    let fields: Vec<_> = bare.iter().zip(sums).map(|(&b, s)| b + s.total()).collect();
    if fields
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(ApiError::invalid(
            "Nonfinite scalar field; candidate is not admitted",
        ));
    }
    let intensity = fields[0].norm_sqr();
    let bare_intensity = bare[0].norm_sqr();
    let metrics = json!({"target_intensity":intensity,"bare_target_intensity":bare_intensity,"target_enhancement_dB":10.*(intensity/bare_intensity).max(1e-300).log10(),
        "local_slab_transmission_fraction":if total_area>0. {transmitted/total_area}else{1.}});
    Ok(
        json!({"schema":contract::RESULT_SCHEMA_V2,"scene":s,"source_scene":s,"candidate":candidate,"candidate_id":candidate["id"],"fidelity":"analytical",
        "metrics":metrics,"observation":{"points_m":points,"bare":complex(&bare),"lens":complex(&fields)},
        "evaluation":{"physical_cell_count":n,"evaluated_cell_count":evaluated,"probe_count":points.len(),"surface_rule":SURFACE_RULE_V2,"full_grid_evaluated":evaluated==n,
            "full_wave":false,"elapsed_seconds":start.elapsed().as_secs_f64(),"geometry_wall_seconds":geometry_seconds,"probe_wall_seconds":probe_seconds,
            "baseline_shortcut":if c.control=="bare" {json!("exact bare point source; no lens integral")} else {Value::Null},"max_cell_chunk":chunk.min(n),"complex_dtype":"complex128",
            "design_id":crate::radome_design::DESIGN_ID,"design_revision_utc":g.d.revision_utc,"design_status":g.d.status,
            "design_profile":s["design"]["profile"],"cell_response":s["solver"]["cell_response"],"ring_count":tessellation.rings.len()},
        "geometry_preview":preview_v2(&g,&c),"normalization":"Same unit scalar point-source amplitude exp(-ikR)/R for every candidate and control; no per-candidate scaling",
        "provenance":{"model":MODEL_V2,"phasor":"exp(+j omega t), outgoing exp(-j k R)","scientific_validation":false,"calibrated":false,
            "candidate_binding":"complete scene plus compact ring-level design coefficients and the embedded HARP design revision"},"limitations":limitations_v2(g.d)}),
    )
}
