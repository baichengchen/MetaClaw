//! Opt-in antenna radiation products on a closed, vacuum Huygens surface.
//!
//! The existing Yee sampler supplies trilinear co-location (second order for
//! smooth fields). Only its four tangential rows are retained per face cell.
//! The observer accumulates those SI values with their physical E/H clocks;
//! there is no time-domain surface output. All bodies and source supports must
//! be finite and strictly inside the surface. Layered exteriors are refused.
use crate::{
    near_to_far::{
        self, AngularGrid, Complex64 as C, HomogeneousMedium, HuygensBox, SceneBounds, Selection,
        SurfaceFields, YeeLattice, YeeSurfaceSampler,
    },
    physical::PhysicalObserver,
};
use serde_json::{Value, json};
use std::f64::consts::PI;

pub type Result<T> = std::result::Result<T, String>;
pub const SCHEMA: &str = "metaclaw.antenna-radiation/1";
/// A consistency check, not a convergence or independent accuracy certificate.
pub const POWER_CONSISTENCY_LIMIT: f64 = 0.02;

#[derive(Clone, Debug)]
pub struct RadiationRequest {
    pub frequencies: Vec<f64>,
    pub bounds_m: Option<[f64; 6]>,
    pub step_degrees: f64,
    pub reference_phi_degrees: f64,
    pub max_accumulator_bytes: u64,
    pub max_output_bytes: u64,
}

impl RadiationRequest {
    /// Called only for an enabled `settings.radiation` object. The frequency
    /// roster must equal the port roster; no unused frequency accumulators are
    /// admitted. Grid spacing divides 90 degrees and the declared reference
    /// lies on that grid, so all three named cuts are exact grid lines.
    pub fn parse(value: &Value, scene_frequencies: &[f64]) -> Result<Self> {
        let object = value.as_object().ok_or("radiation must be an object")?;
        for key in object.keys() {
            if ![
                "frequencies_hz",
                "box_bounds_m",
                "grid_step_deg",
                "reference_phi_deg",
                "max_accumulator_bytes",
                "max_output_bytes",
            ]
            .contains(&key.as_str())
            {
                return Err(format!("unsupported radiation setting: {key}"));
            }
        }
        let frequencies = match object.get("frequencies_hz") {
            None => scene_frequencies.to_vec(),
            Some(v) => v
                .as_array()
                .ok_or("radiation frequencies_hz must be an array")?
                .iter()
                .map(|v| v.as_f64().ok_or("radiation frequency must be a number"))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        if frequencies.is_empty()
            || frequencies.iter().enumerate().any(|(i, f)| {
                !f.is_finite()
                    || *f <= 0.
                    || !scene_frequencies.contains(f)
                    || frequencies[..i].contains(f)
            })
        {
            return Err("radiation frequencies must be distinct positive scene frequencies".into());
        }
        if frequencies != scene_frequencies {
            return Err("Radiation frequencies must equal the scene RF frequency roster.".into());
        }
        let number = |name: &str, default: f64| -> Result<f64> {
            object.get(name).map_or(Ok(default), |v| {
                v.as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or_else(|| format!("radiation {name} must be finite"))
            })
        };
        let cap = |name: &str, default: u64| -> Result<u64> {
            object.get(name).map_or(Ok(default), |v| {
                v.as_u64()
                    .filter(|x| *x > 0)
                    .ok_or_else(|| format!("radiation {name} must be a positive integer"))
            })
        };
        let step_degrees = number("grid_step_deg", 5.)?;
        if !(1. ..=45.).contains(&step_degrees) || (90. / step_degrees).fract().abs() > 1e-10 {
            return Err("radiation grid_step_deg must divide 90 and lie between 1 and 45".into());
        }
        let bounds_m = object
            .get("box_bounds_m")
            .map(|v| {
                near_to_far::validate_bounds(v, "radiation box_bounds_m").map_err(|e| e.to_string())
            })
            .transpose()?;
        let request = Self {
            frequencies,
            bounds_m,
            step_degrees,
            reference_phi_degrees: number("reference_phi_deg", 0.)?.rem_euclid(360.),
            max_accumulator_bytes: cap("max_accumulator_bytes", 64 << 20)?,
            max_output_bytes: cap("max_output_bytes", 50_000_000)?,
        };
        let reference_steps = request.reference_phi_degrees / request.step_degrees;
        if (reference_steps - reference_steps.round()).abs() > 1e-10 {
            return Err("Radiation reference_phi_deg must lie on the angular grid.".into());
        }
        let n = (180. / step_degrees).round() as u64 + 1;
        let m = (360. / step_degrees).round() as u64;
        // Include a conservative JSON/cut-index allowance per frequency, so
        // admission covers the result rather than only its numerical payload.
        let bytes = n
            .checked_mul(m)
            .and_then(|n| n.checked_mul(14 * 8))
            .and_then(|n| n.checked_add(65536))
            .and_then(|n| n.checked_mul(request.frequencies.len() as u64))
            .ok_or("radiation output size overflows")?;
        if bytes > request.max_output_bytes {
            return Err("radiation output exceeds max_output_bytes".into());
        }
        Ok(request)
    }
}

pub struct PreparedRadiation {
    pub huygens: HuygensBox,
    pub selection: Selection,
    exterior_padding: Option<Value>,
    offsets: Vec<usize>,
    indices: Vec<usize>,
    coefficients: Vec<f64>,
    magnetic: Vec<bool>,
}

impl PreparedRadiation {
    pub fn observer(&self) -> PhysicalObserver {
        PhysicalObserver {
            offsets: self.offsets.clone(),
            indices: self.indices.clone(),
            coefficients: self.coefficients.clone(),
            magnetic: self.magnetic.clone(),
        }
    }
    pub fn scalar_count(&self) -> usize {
        4 * self.huygens.len()
    }
    pub fn metadata(&self, frequencies: usize) -> Value {
        json!({"schema":SCHEMA,"surface":self.selection.to_json(),
            "surface_points":self.huygens.len(),"scalar_count":self.scalar_count(),
            "accumulator_bytes":self.scalar_count()*(frequencies*16+8),
            "dft_bytes":self.scalar_count()*frequencies*16,
            "sample_counter_bytes":self.scalar_count()*8,
            "interpolation_terms":self.indices.len(),
            "spatial_colocation":"trilinear SI interpolation, second order in smooth vacuum",
            "time_colocation":"E at (n+1)dt; H at (n+1/2)dt; distinct physical DFT clocks",
            "tangential_order":"per face midpoint: E_t0,E_t1,H_t0,H_t1; ascending transverse axes",
            "exterior":"vacuum; finite bodies and sources strictly enclosed; complete stencil outside CPML"})
    }
    /// One frequency, already normalized SI peak phasors. No phase adjustment:
    /// the observer's separate E/H DFT clocks supply temporal co-location.
    pub fn surface(&self, tangential: &[C]) -> Result<SurfaceFields<'_>> {
        if tangential.len() != self.scalar_count() {
            return Err("radiation tangential spectrum has the wrong length".into());
        }
        let mut electric = vec![[C::default(); 3]; self.huygens.len()];
        let mut magnetic = electric.clone();
        for p in 0..self.huygens.len() {
            let normal = self.huygens.normals()[p]
                .iter()
                .position(|v| *v != 0.)
                .unwrap();
            let transverse: Vec<usize> = (0..3).filter(|a| *a != normal).collect();
            for t in 0..2 {
                electric[p][transverse[t]] = tangential[4 * p + t];
                magnetic[p][transverse[t]] = tangential[4 * p + 2 + t];
            }
        }
        SurfaceFields::new(
            &self.huygens,
            electric,
            magnetic,
            HomogeneousMedium::default(),
        )
        .map_err(|e| e.to_string())
    }
    pub fn summarize(
        &self,
        request: &RadiationRequest,
        frequency_hz: f64,
        tangential: &[C],
        accepted_power_w: f64,
        incident_power_w: f64,
    ) -> Result<RadiationResult> {
        summarize_with_exterior_padding(
            &self.surface(tangential)?,
            request,
            frequency_hz,
            accepted_power_w,
            incident_power_w,
            self.exterior_padding.as_ref(),
        )
    }
}

/// Reuses the existing exact-plane selection and Yee sampler. A second strict
/// enclosure check also applies to the automatic two-plane-offset box.
/// This reference helper builds a full vacuum lattice; production scene
/// preparation calls `prepare_sampled` to retain only sparse surface supports.
pub fn prepare(
    axes: &[Vec<f64>; 3],
    scene: &SceneBounds,
    request: &RadiationRequest,
) -> Result<PreparedRadiation> {
    let (selection, huygens) = prepare_geometry(axes, scene, request)?;
    let widths: [Vec<f64>; 3] =
        core::array::from_fn(|a| axes[a].windows(2).map(|w| w[1] - w[0]).collect());
    let origin = axes.each_ref().map(|a| a[0]);
    let lattice = YeeLattice::from_widths(widths.each_ref().map(Vec::as_slice), origin, 1., 1.)
        .map_err(|e| e.to_string())?;
    let [mut excluded_e, mut excluded_h] = lattice.cpml_exclusions(axes, scene.pml_cells);
    let sources = scene
        .sources
        .as_ref()
        .ok_or("radiation requires explicit source bounds")?;
    // Audit the complete staggered control volume, not just its coordinate:
    // unaligned material can overlap a nominally vacuum sample's mass.
    let intersects = |p: &[f64; 3], component: usize, magnetic: bool| {
        let support: [[f64; 2]; 3] = core::array::from_fn(|a| {
            let axis = &axes[a];
            if (a == component) != magnetic {
                let i = axis
                    .partition_point(|x| *x <= p[a])
                    .saturating_sub(1)
                    .min(axis.len() - 2);
                [axis[i], axis[i + 1]]
            } else {
                let i = axis.partition_point(|x| *x < p[a]).min(axis.len() - 1);
                [
                    if i == 0 {
                        axis[0]
                    } else {
                        (axis[i - 1] + axis[i]) / 2.
                    },
                    if i + 1 == axis.len() {
                        axis[i]
                    } else {
                        (axis[i] + axis[i + 1]) / 2.
                    },
                ]
            }
        });
        scene
            .geometry
            .iter()
            .chain(sources)
            .any(|b| (0..3).all(|a| b[2 * a] <= support[a][1] && support[a][0] <= b[2 * a + 1]))
    };
    for ((v, p), c) in excluded_e
        .iter_mut()
        .zip(&lattice.electric.coordinates)
        .zip(&lattice.electric.components)
    {
        *v |= intersects(p, *c as usize, false);
    }
    for ((v, p), c) in excluded_h
        .iter_mut()
        .zip(&lattice.magnetic.coordinates)
        .zip(&lattice.magnetic.components)
    {
        *v |= intersects(p, *c as usize, true);
    }
    let sampler = YeeSurfaceSampler::new(
        &lattice,
        huygens.clone(),
        HomogeneousMedium::default(),
        Some(&excluded_e),
        Some(&excluded_h),
    )
    .map_err(|e| e.to_string())?;
    let mut result = PreparedRadiation {
        huygens,
        selection,
        exterior_padding: None,
        offsets: vec![0],
        indices: Vec::new(),
        coefficients: Vec::new(),
        magnetic: Vec::new(),
    };
    for p in 0..result.huygens.len() {
        let normal = result.huygens.normals()[p]
            .iter()
            .position(|v| *v != 0.)
            .unwrap();
        for (is_h, matrix) in [
            (false, sampler.electric_matrix()),
            (true, sampler.magnetic_matrix()),
        ] {
            for c in (0..3).filter(|c| *c != normal) {
                let row = 3 * p + c;
                let range = matrix.indptr[row]..matrix.indptr[row + 1];
                result
                    .indices
                    .extend_from_slice(&matrix.indices[range.clone()]);
                result
                    .coefficients
                    .extend_from_slice(&matrix.data[range.clone()]);
                result.magnetic.push(is_h);
                result.offsets.push(result.indices.len());
            }
        }
    }
    Ok(result)
}

fn prepare_geometry(
    axes: &[Vec<f64>; 3],
    scene: &SceneBounds,
    request: &RadiationRequest,
) -> Result<(Selection, HuygensBox)> {
    let selection = near_to_far::select(axes, scene, request.bounds_m.as_ref(), "radiation box")
        .map_err(|e| e.to_string())?;
    let exact: [f64; 6] = core::array::from_fn(|i| selection.bounds_m[i / 2][i % 2]);
    near_to_far::select(axes, scene, Some(&exact), "radiation box").map_err(|e| e.to_string())?;
    let cells = selection.plane_indices.map(|p| p[1] - p[0]);
    let count = (0..3)
        .try_fold(0usize, |sum, a| {
            cells[(a + 1) % 3]
                .checked_mul(cells[(a + 2) % 3])
                .and_then(|n| n.checked_mul(2))
                .and_then(|n| sum.checked_add(n))
        })
        .ok_or("radiation surface size overflows")?;
    let admitted_bytes = (count as u64)
        .checked_mul(4)
        .and_then(|n| n.checked_mul(16 * request.frequencies.len() as u64 + 8))
        .ok_or("radiation accumulator size overflows")?;
    if admitted_bytes > request.max_accumulator_bytes {
        return Err("radiation surface exceeds max_accumulator_bytes".into());
    }
    let mut points = Vec::with_capacity(count);
    let mut normals = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    for normal in 0..3 {
        let transverse: Vec<usize> = (0..3).filter(|a| *a != normal).collect();
        let (a, b) = (transverse[0], transverse[1]);
        for side in 0..2 {
            for i in selection.plane_indices[a][0]..selection.plane_indices[a][1] {
                for j in selection.plane_indices[b][0]..selection.plane_indices[b][1] {
                    let mut p = [0.; 3];
                    p[normal] = selection.bounds_m[normal][side];
                    p[a] = (axes[a][i] + axes[a][i + 1]) / 2.;
                    p[b] = (axes[b][j] + axes[b][j + 1]) / 2.;
                    let mut n = [0.; 3];
                    n[normal] = if side == 0 { -1. } else { 1. };
                    points.push(p);
                    normals.push(n);
                    weights.push((axes[a][i + 1] - axes[a][i]) * (axes[b][j + 1] - axes[b][j]));
                }
            }
        }
    }
    let per_row = (request.frequencies.len() as u64)
        .checked_mul(16)
        .and_then(|n| n.checked_add(8))
        .ok_or("radiation accumulator size overflows")?;
    let bytes = (points.len() as u64)
        .checked_mul(4)
        .and_then(|v| v.checked_mul(per_row))
        .ok_or("radiation accumulator size overflows")?;
    if bytes > request.max_accumulator_bytes {
        return Err("radiation surface exceeds max_accumulator_bytes".into());
    }
    let huygens =
        HuygensBox::new(selection.bounds_m, points, normals, weights).map_err(|e| e.to_string())?;
    Ok((selection, huygens))
}

/// Production preparation reuses the scene's sparse metric sampler, without
/// constructing coordinates or mass arrays for the volume. Every row passes
/// the existing physical-observer material, conductor, port and CPML admission.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_sampled(
    mesh: &crate::physical::MetricSampler<'_>,
    scene: &SceneBounds,
    request: &RadiationRequest,
    materials: &[crate::physical::Material],
    dielectrics: &[crate::physical::Solid],
    conductors: &[crate::physical::Solid],
    port_bounds: &[[f64; 6]],
    port_indices: &[usize],
    layers: [[usize; 2]; 3],
    profiles: &[f64],
    exterior_padding: Option<&Value>,
) -> Result<PreparedRadiation> {
    let (selection, huygens) = prepare_geometry(mesh.axes(), scene, request)?;
    let mut result = PreparedRadiation {
        huygens,
        selection,
        exterior_padding: exterior_padding.cloned(),
        offsets: vec![0],
        indices: Vec::new(),
        coefficients: Vec::new(),
        magnetic: Vec::new(),
    };
    let mut start = 0;
    while start < result.huygens.len() {
        let normal = result.huygens.normals()[start];
        let end = (start..result.huygens.len())
            .find(|i| result.huygens.normals()[*i] != normal)
            .unwrap_or(result.huygens.len());
        let axis = normal.iter().position(|v| *v != 0.).unwrap();
        let transverse: Vec<usize> = (0..3).filter(|c| *c != axis).collect();
        let components = [
            transverse[0],
            transverse[1],
            transverse[0] + 3,
            transverse[1] + 3,
        ];
        for points in result.huygens.points_m()[start..end].chunks(8192) {
            let observer = PhysicalObserver::compile_sampled(
                mesh,
                points,
                &components,
                materials,
                dielectrics,
                conductors,
                port_bounds,
                port_indices,
                layers,
                profiles,
            )
            .map_err(|e| format!("radiation surface interpolation refused: {e:?}"))?;
            let offset = result.indices.len();
            result
                .offsets
                .extend(observer.offsets.iter().skip(1).map(|v| offset + v));
            result.indices.extend(observer.indices);
            result.coefficients.extend(observer.coefficients);
            result.magnetic.extend(observer.magnetic);
        }
        start = end;
    }
    Ok(result)
}

/// Uniform named-angle grid including both poles; exact spherical-cell solid
/// angles avoid zero pole weights. Directivity uses sphere-integrated power.
pub fn angular_grid(step_degrees: f64) -> Result<AngularGrid> {
    let nt = (180. / step_degrees).round() as usize + 1;
    let np = (360. / step_degrees).round() as usize;
    if nt < 5
        || np < 8
        || !step_degrees.is_finite()
        || !(1. ..=45.).contains(&step_degrees)
        || (90. / step_degrees).fract().abs() > 1e-10
    {
        return Err("radiation angular grid is invalid".into());
    }
    let d = step_degrees.to_radians();
    let (mut theta, mut phi, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..nt {
        let t = i as f64 * d;
        let weight = ((t - d / 2.).max(0.).cos() - (t + d / 2.).min(PI).cos()) * d;
        for j in 0..np {
            theta.push(t);
            phi.push(j as f64 * d);
            weights.push(weight);
        }
    }
    AngularGrid::new(theta, phi, weights, [nt, np]).map_err(|e| e.to_string())
}

pub struct RadiationResult {
    pub header: Value,
    pub binary: Vec<u8>,
}

/// Serialize f64 little-endian row-major records. Complex vectors retain phase
/// for subsequent multiport coherent reweighting. No efficiency is clipped.
pub fn summarize(
    surface: &SurfaceFields<'_>,
    request: &RadiationRequest,
    frequency_hz: f64,
    accepted_power_w: f64,
    incident_power_w: f64,
) -> Result<RadiationResult> {
    summarize_with_exterior_padding(
        surface,
        request,
        frequency_hz,
        accepted_power_w,
        incident_power_w,
        None,
    )
}

fn summarize_with_exterior_padding(
    surface: &SurfaceFields<'_>,
    request: &RadiationRequest,
    frequency_hz: f64,
    accepted_power_w: f64,
    incident_power_w: f64,
    exterior_padding: Option<&Value>,
) -> Result<RadiationResult> {
    if !accepted_power_w.is_finite()
        || accepted_power_w <= 0.
        || !incident_power_w.is_finite()
        || incident_power_w <= 0.
        || accepted_power_w > incident_power_w * (1. + 1e-10)
    {
        return Err("radiation requires positive finite accepted and incident port powers".into());
    }
    let box_power = surface.outward_power_w();
    if !box_power.is_finite() || box_power <= 0. {
        return Err("radiation box has nonpositive outward power".into());
    }
    let grid = angular_grid(request.step_degrees)?;
    let pattern =
        near_to_far::transform(surface, frequency_hz, &grid).map_err(|e| e.to_string())?;
    let intensity = pattern.intensity_w_sr();
    let prad = pattern.radiated_power_w();
    if intensity.iter().any(|u| !u.is_finite() || *u < 0.)
        || !intensity.iter().any(|u| *u > 0.)
        || !prad.is_finite()
        || prad <= 0.
    {
        return Err("Radiation far field has zero or nonfinite intensity.".into());
    }
    let relative_difference = prad / box_power - 1.;
    if [
        relative_difference,
        prad / accepted_power_w,
        prad / incident_power_w,
        box_power / accepted_power_w,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err("Radiation power ratios must be finite.".into());
    }
    // Directivity is defined by the integral of this same far-field pattern.
    // Net box flux can include boundary-induced loading and is an independent
    // consistency diagnostic; substituting it here corrupts both D and eta.
    let peak_index = intensity
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let reference = request.reference_phi_degrees.to_radians();
    let mut binary = Vec::with_capacity(grid.len() * 14 * 8);
    for (i, u) in intensity.iter().copied().enumerate() {
        let t = pattern.e_theta()[i];
        let p = pattern.e_phi()[i];
        let (s, c) = (grid.phi()[i] - reference).sin_cos();
        let co = C {
            re: t.re * c - p.re * s,
            im: t.im * c - p.im * s,
        };
        let cross = C {
            re: t.re * s + p.re * c,
            im: t.im * s + p.im * c,
        };
        for v in [
            grid.theta()[i].to_degrees(),
            grid.phi()[i].to_degrees(),
            t.re,
            t.im,
            p.re,
            p.im,
            co.re,
            co.im,
            cross.re,
            cross.im,
            4. * PI * u / prad,
            4. * PI * u / accepted_power_w,
            4. * PI * u / incident_power_w,
            u,
        ] {
            if !v.is_finite() {
                return Err("Radiation pattern values must be finite.".into());
            }
            binary.extend_from_slice(&v.to_le_bytes());
        }
    }
    if binary.len() as u64 > request.max_output_bytes {
        return Err("radiation output exceeds max_output_bytes".into());
    }
    let [nt, np] = grid.shape();
    let phi_column =
        |degrees: f64| ((degrees.rem_euclid(360.) / request.step_degrees).round() as usize) % np;
    let ep = phi_column(request.reference_phi_degrees);
    let hp = phi_column(request.reference_phi_degrees + 90.);
    let az = (90. / request.step_degrees).round() as usize;
    let peak_u = intensity[peak_index];
    if [prad, accepted_power_w, incident_power_w]
        .iter()
        .any(|power| !(4. * PI * peak_u / power).is_finite() || 4. * PI * peak_u / power <= 0.)
    {
        return Err("Radiation peak ratios must be positive and finite.".into());
    }
    let sphere_power = prad;
    let pattern_trustworthy = relative_difference.abs() <= POWER_CONSISTENCY_LIMIT;
    let mut header = json!({"schema":SCHEMA,"frequency_hz":frequency_hz,
        "radiated_power_w":prad,"far_sphere_power_w":sphere_power,
        "box_power_w":box_power,"box_flux_efficiency":box_power/accepted_power_w,
        "power_normalization":"sphere_integrated_far_field",
        "power_consistency":{"box_power_w":box_power,"sphere_power_w":sphere_power,
            "relative_difference":relative_difference,"relative_difference_definition":"P_sphere/P_box - 1",
            "absolute_relative_limit":POWER_CONSISTENCY_LIMIT,"passed":pattern_trustworthy},
        "pattern_trustworthy":pattern_trustworthy,
        "pattern_warning":if pattern_trustworthy { None } else {
            Some("The radiation pattern is not trustworthy because sphere power and box flux differ by more than 2%.") },
        "accepted_power_w":accepted_power_w,"incident_power_w":incident_power_w,
        "radiation_efficiency":prad/accepted_power_w,"total_efficiency":prad/incident_power_w,
        "normalization":"peak SI phasors; radiated power from the far-field sphere; independent closed-box flux; no clipping",
        "phasor_convention":"exp(+j omega t); F = lim r E exp(+jkr), in volts",
        "polarization":{"basis":"theta/phi","co_cross":"Ludwig-3",
            "reference_phi_deg":request.reference_phi_degrees,
            "co":"Etheta*cos(phi-reference)-Ephi*sin(phi-reference)",
            "cross":"Etheta*sin(phi-reference)+Ephi*cos(phi-reference)"},
        "grid":{"shape":[nt,np],"step_deg":request.step_degrees,"ordering":"theta-major; phi [0,360)"},
        "peak":{"theta_deg":grid.theta()[peak_index].to_degrees(),"phi_deg":grid.phi()[peak_index].to_degrees(),
            "directivity":4.*PI*peak_u/prad,"directivity_dbi":10.*(4.*PI*peak_u/prad).log10(),
            "gain":4.*PI*peak_u/accepted_power_w,"gain_dbi":10.*(4.*PI*peak_u/accepted_power_w).log10(),
            "realized_gain":4.*PI*peak_u/incident_power_w,
            "realized_gain_dbi":10.*(4.*PI*peak_u/incident_power_w).log10()},
        "cut_convention":"E-plane is the declared reference-phi meridian; H-plane is reference+90 degrees; azimuth is theta=90 degrees; align reference with the antenna polarization",
        "cuts":{"E-plane":{"phi_deg":ep as f64*request.step_degrees,"indices":(0..nt).map(|i|i*np+ep).collect::<Vec<_>>()},
            "H-plane":{"phi_deg":hp as f64*request.step_degrees,"indices":(0..nt).map(|i|i*np+hp).collect::<Vec<_>>()},
            "azimuth":{"theta_deg":az as f64*request.step_degrees,"indices":(0..np).map(|i|az*np+i).collect::<Vec<_>>()}},
        "binary":{"dtype":"f64","endianness":"little","record_bytes":112,"records":grid.len(),
            "columns":["theta_deg","phi_deg","F_theta_re_V","F_theta_im_V","F_phi_re_V","F_phi_im_V",
                "F_co_re_V","F_co_im_V","F_cross_re_V","F_cross_im_V","directivity","gain","realized_gain","intensity_W_sr"]},
        "convergence_qualified":false});
    if let Some(padding) = exterior_padding {
        header["exterior_padding"] = padding.clone();
    }
    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| e.to_string())?
        .len();
    if (header_bytes + binary.len()) as u64 > request.max_output_bytes {
        return Err("radiation output exceeds max_output_bytes".into());
    }
    Ok(RadiationResult { header, binary })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::{EPS0, MU0};

    // Hertzian current element along +z, e^(+jwt); SI peak fields including
    // 1/r^3 and 1/r^2 near fields. It is independent of the transform kernel.
    fn dipole(p: [f64; 3], frequency: f64) -> ([C; 3], [C; 3]) {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let cost = p[2] / r;
        let sint = (1. - cost * cost).max(0.).sqrt();
        let phi = p[1].atan2(p[0]);
        let er = [sint * phi.cos(), sint * phi.sin(), cost];
        let et = [cost * phi.cos(), cost * phi.sin(), -sint];
        let ep = [-phi.sin(), phi.cos(), 0.];
        let eta = (MU0 / EPS0).sqrt();
        let k = 2. * PI * frequency * (MU0 * EPS0).sqrt();
        let kr = k * r;
        let multiply = |a: C, b: C| C {
            re: a.re * b.re - a.im * b.im,
            im: a.re * b.im + a.im * b.re,
        };
        let scale = |a: C, s: f64| C {
            re: a.re * s,
            im: a.im * s,
        };
        let phase = C {
            re: kr.cos(),
            im: -kr.sin(),
        };
        let radial = scale(
            multiply(
                C {
                    re: 1.,
                    im: -1. / kr,
                },
                phase,
            ),
            eta * cost / (2. * PI * r * r),
        );
        let theta = scale(
            multiply(
                C {
                    re: 1. / kr,
                    im: 1. - 1. / (kr * kr),
                },
                phase,
            ),
            eta * k * sint / (4. * PI * r),
        );
        let hp = scale(
            multiply(
                C {
                    re: 1. / kr,
                    im: 1.,
                },
                phase,
            ),
            k * sint / (4. * PI * r),
        );
        (
            core::array::from_fn(|a| C {
                re: radial.re * er[a] + theta.re * et[a],
                im: radial.im * er[a] + theta.im * et[a],
            }),
            core::array::from_fn(|a| scale(hp, ep[a])),
        )
    }

    #[test]
    fn analytic_hertzian_surface_power_directivity_and_pattern() {
        let frequency = 1e9;
        let box_ = near_to_far::rectangular_box([[-0.07, 0.07]; 3], [4; 3], 4).unwrap();
        let fields: Vec<_> = box_
            .points_m()
            .iter()
            .map(|&p| dipole(p, frequency))
            .collect();
        let surface = SurfaceFields::new(
            &box_,
            fields.iter().map(|f| f.0).collect(),
            fields.iter().map(|f| f.1).collect(),
            HomogeneousMedium::default(),
        )
        .unwrap();
        let eta = (MU0 / EPS0).sqrt();
        let k = 2. * PI * frequency * (MU0 * EPS0).sqrt();
        let analytic = eta * k * k / (12. * PI);
        let power_error = (surface.outward_power_w() / analytic - 1.).abs();
        let request = RadiationRequest::parse(&json!({}), &[frequency]).unwrap();
        let result = summarize(&surface, &request, frequency, analytic, analytic).unwrap();
        let directivity = result.header["peak"]["directivity"].as_f64().unwrap();
        let mut pattern_error = 0f64;
        for row in result.binary.as_chunks::<112>().0 {
            let value = |column: usize| {
                f64::from_le_bytes(row[column * 8..column * 8 + 8].try_into().unwrap())
            };
            let theta = value(0).to_radians();
            pattern_error = pattern_error.max((value(10) / 1.5 - theta.sin().powi(2)).abs());
        }
        println!(
            "Hertzian directivity={directivity:.12}, surface_power_relative_error={power_error:.12e}, pattern_max_error={pattern_error:.12e}, bytes={}",
            result.binary.len()
        );
        assert!((directivity - 1.5).abs() < 1e-3);
        assert!(power_error < 1e-3);
        assert!(pattern_error < 1e-3);
        assert!(result.binary.len() < 50 * 1024 * 1024);
    }

    #[test]
    fn request_caps_and_invalid_frequencies_fail_closed() {
        assert!(RadiationRequest::parse(&json!({"frequencies_hz":[2e9]}), &[1e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"max_output_bytes":1}), &[1e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"grid_step_deg":7}), &[1e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"grid_step_deg":20}), &[1e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"reference_phi_deg":1}), &[1e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"frequencies_hz":[1e9]}), &[1e9, 2e9]).is_err());
        assert!(RadiationRequest::parse(&json!({"unknown":true}), &[1e9]).is_err());
        assert_eq!(angular_grid(5.).unwrap().shape(), [37, 72]);
    }

    #[test]
    fn closed_box_admits_finite_bodies_and_refuses_boundary_material() {
        let axes = core::array::from_fn(|_| (0..=16).map(|i| i as f64 * 0.001).collect());
        let source = [0.007, 0.009, 0.007, 0.009, 0.008, 0.008];
        let mut scene = SceneBounds {
            geometry: vec![source],
            sources: Some(vec![source]),
            pml_cells: 2,
        };
        let request = RadiationRequest::parse(&json!({}), &[1e9]).unwrap();
        let prepared = prepare(&axes, &scene, &request).unwrap();
        assert_eq!(prepared.observer().magnetic.len(), prepared.scalar_count());
        assert_eq!(
            prepared.observer().offsets.len(),
            prepared.scalar_count() + 1
        );
        // Production sparse preparation must match the retained independent
        // lattice sampler in vacuum, including row order and native indices.
        let material = crate::physical::Material {
            id: "vacuum".into(),
            epsilon_r: [1.; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.,
        };
        let mesh =
            crate::physical::PhysicalMesh::compile(axes.clone(), std::slice::from_ref(&material), &[], &[])
                .unwrap();
        let profiles: Vec<f64> = (0..mesh.layout.profile_rows())
            .flat_map(|_| [1., 0., 1.])
            .collect();
        let compact = prepare_sampled(
            &crate::physical::MetricSampler::Full(&mesh),
            &scene,
            &request,
            &[material],
            &[],
            &[],
            &[source],
            &[],
            [[2; 2]; 3],
            &profiles,
            None,
        )
        .unwrap();
        let (a, b) = (prepared.observer(), compact.observer());
        assert_eq!(a.offsets, b.offsets);
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.magnetic, b.magnetic);
        for (x, y) in a.coefficients.iter().zip(&b.coefficients) {
            assert!((x - y).abs() <= 1e-12 * x.abs().max(y.abs()));
        }
        let cap = RadiationRequest::parse(&json!({"max_accumulator_bytes":1}), &[1e9]).unwrap();
        assert!(
            prepare(&axes, &scene, &cap)
                .err()
                .unwrap()
                .contains("max_accumulator_bytes")
        );
        scene.geometry.push([0., 0.016, 0.002, 0.003, 0.008, 0.008]);
        assert!(prepare(&axes, &scene, &request).is_err());
    }
}
