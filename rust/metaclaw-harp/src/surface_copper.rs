//! Finite-copper surface admittance and frequency-domain copper models, ported from the Python solver.
//!
//! Source: `python/metaclaw_solvers/harp/copper.py` (surface admittance fit,
//! exposed-union surface compilation, trapezoidal coefficients, auxiliary
//! spectra) and `copper_frequency*.py` (exact discrete harmonic diagnostic,
//! SF-02 matrix-free problem and nodal auxiliary correction, SF-01 readout).
//!
//! The surface route uses a passive Stieltjes admittance realization
//! `Y(s) = sum g_k / (s + p_k)`, `p_k, g_k > 0`. Each face's normalized
//! auxiliary state obeys `q' = sqrt(b) e - p q`, and Ampere receives
//! `-sqrt(b) q`, `b = A g / (epsilon V)`. Interior conductor electric DOFs are
//! excluded; boundary tangential E remains a solved unknown. This is a surface
//! approximation requiring separate thickness, corner, frequency-fit and
//! continuum qualification; compiling it is not scientific validation.
//!
//! The frozen 60 GHz patch path keeps `physical::install_copper_surface` and
//! `prepare::copper_coefficients` unchanged. This module adds the general
//! scene construction (mixed-conductor refusal, PEC symmetry walls, fit band
//! and order from the scene request, the passive fit itself) and FP64
//! coefficients for the Direct `Copper` configuration.

#![allow(
    clippy::needless_range_loop,
    reason = "Index loops mirror the Python/NumPy and Lawson-Hanson reference structure"
)]

use crate::{
    Error,
    direct::Copper,
    physical::{
        EPS0, Face, GEOMETRY_COINCIDENCE_M, MU0, Material, PhysicalMesh, Solid, exposed_union_faces,
    },
};
use core::f64::consts::{PI, TAU};
use serde_json::Value;

pub mod auxiliary;
pub mod complex;
pub mod frequency;
pub mod iterative;
pub mod linear;
mod nnls;
pub mod validation;

pub use complex::C64;
pub use nnls::nnls;

pub const IMPLEMENTATION: &str = "harp-native-finite-copper-admittance/1";
pub const DEFAULT_FIT_ORDER: usize = 24;
pub const DEFAULT_FIT_BAND_HZ: [f64; 2] = [5e9, 250e9];
pub const DEFAULT_POLE_EXTENSION: f64 = 100.;
/// Logarithmic fit samples across the band (`np.geomspace(*band, 401)`).
pub const FIT_SAMPLES: usize = 401;

/// Refusal with the Python solver's message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopperError {
    pub kind: Error,
    pub message: &'static str,
}
impl core::fmt::Display for CopperError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} ({:?})", self.message, self.kind)
    }
}
impl std::error::Error for CopperError {}
impl From<CopperError> for Error {
    fn from(e: CopperError) -> Self {
        e.kind
    }
}
pub type Result<T> = core::result::Result<T, CopperError>;
pub(crate) const fn refuse(kind: Error, message: &'static str) -> CopperError {
    CopperError { kind, message }
}

// ------------------------------------------------------------- constants
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialConstants {
    pub skin_depth_m: f64,
    pub surface_impedance_ohm: C64,
    pub pla_sigma_s_m: f64,
}

/// `copper.material_constants`.
pub fn material_constants(frequency_hz: f64, sigma_s_m: f64) -> Result<MaterialConstants> {
    let (f, sigma) = (frequency_hz, sigma_s_m);
    if !(f.is_finite() && f > 0. && sigma.is_finite() && sigma > 0.) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Positive finite frequency and copper conductivity required",
        ));
    }
    let zs = (PI * f * MU0 / sigma).sqrt();
    Ok(MaterialConstants {
        skin_depth_m: (1. / (PI * f * MU0 * sigma)).sqrt(),
        surface_impedance_ohm: C64::new(zs, zs),
        pla_sigma_s_m: TAU * f * EPS0 * 2.57 * 0.015,
    })
}

/// NumPy 1.26 `geomspace(start, stop, num)` for positive finite endpoints:
/// `10 ** linspace(log10(start), log10(stop))` with exact endpoints.
pub fn geomspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    let (log_start, log_stop) = (start.log10(), stop.log10());
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let delta = log_stop - log_start;
    let step = delta / div;
    let mut y: Vec<f64> = (0..num)
        .map(|k| {
            if step == 0. {
                (k as f64 / div) * delta + log_start
            } else {
                k as f64 * step + log_start
            }
        })
        .collect();
    y[num - 1] = log_stop;
    let mut out: Vec<f64> = y.iter().map(|&v| 10f64.powf(v)).collect();
    out[0] = start;
    out[num - 1] = stop;
    out
}

// ------------------------------------------------------------ admittance
/// Passive rational fit (`copper.fit_admittance` result dictionary).
#[derive(Clone, Debug, PartialEq)]
pub struct AdmittanceFit {
    pub poles_per_s: Vec<f64>,
    pub residues_siemens_per_s: Vec<f64>,
    pub audit_frequencies_hz: Vec<f64>,
    pub admittance_siemens: Vec<C64>,
    pub target_admittance_siemens: Vec<C64>,
    pub max_relative_admittance_residual: f64,
    pub sigma_s_m: f64,
    pub order: usize,
    pub pole_extension: f64,
}

/// `copper.fit_admittance`: nonnegative real/imaginary least squares of the
/// surface admittance `sqrt(sigma/mu0)/sqrt(j omega)` on geometric poles.
/// Numerical preparation only; the sampled residual is reported, not hidden.
pub fn fit_admittance(
    frequencies_hz: &[f64],
    sigma_s_m: f64,
    order: usize,
    pole_extension: f64,
) -> Result<AdmittanceFit> {
    let f = frequencies_hz;
    if f.len() < 2
        || f.iter().any(|x| !x.is_finite() || *x <= 0.)
        || f.windows(2).any(|w| w[1] - w[0] <= 0.)
    {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Fit requires strictly increasing positive frequency samples",
        ));
    }
    if !(4..=128).contains(&order) || !pole_extension.is_finite() || pole_extension < 2. {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Admittance fit needs 4..128 poles and extension >=2",
        ));
    }
    let omega: Vec<f64> = f.iter().map(|&x| TAU * x).collect();
    let prefactor = (sigma_s_m / MU0).sqrt();
    let reference: Vec<C64> = omega
        .iter()
        .map(|&w| C64::real(prefactor).div_numpy(C64::imag(w).sqrt()))
        .collect();
    let poles = geomspace(
        omega[0] / pole_extension,
        omega[omega.len() - 1] * pole_extension,
        order,
    );
    let rows = f.len();
    let basis = |i: usize, k: usize| C64::real(poles[k]).div_numpy(C64::new(poles[k], omega[i]));
    // Normalized positive weights avoid scale-dependent NNLS stopping.
    let mut matrix = vec![0.; 2 * rows * order];
    let mut rhs = vec![0.; 2 * rows];
    for i in 0..rows {
        let scale = reference[i].abs();
        for k in 0..order {
            let b = basis(i, k);
            matrix[i * order + k] = b.re / scale;
            matrix[(rows + i) * order + k] = b.im / scale;
        }
        rhs[i] = reference[i].re / scale;
        rhs[rows + i] = reference[i].im / scale;
    }
    let (weights, _) = nnls(&matrix, 2 * rows, order, &rhs, 20 * order)?;
    let residues: Vec<f64> = weights.iter().zip(&poles).map(|(w, p)| w * p).collect();
    let actual = evaluate_with_omega(&poles, &residues, &omega);
    let max_relative_admittance_residual = actual
        .iter()
        .zip(&reference)
        .map(|(a, r)| (*a - *r).abs() / r.abs())
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(AdmittanceFit {
        poles_per_s: poles,
        residues_siemens_per_s: residues,
        audit_frequencies_hz: f.to_vec(),
        admittance_siemens: actual,
        target_admittance_siemens: reference,
        max_relative_admittance_residual,
        sigma_s_m,
        order,
        pole_extension,
    })
}

fn evaluate_with_omega(poles: &[f64], residues: &[f64], omega: &[f64]) -> Vec<C64> {
    let mut terms = vec![C64::default(); poles.len()];
    omega
        .iter()
        .map(|&w| {
            for k in 0..poles.len() {
                terms[k] = C64::real(residues[k]).div_numpy(C64::new(poles[k], w));
            }
            complex::pairwise_sum_complex(&terms)
        })
        .collect()
}

/// `copper.evaluate_admittance`: `sum r_k / (2 pi j f + p_k)`.
pub fn evaluate_admittance(
    poles_per_s: &[f64],
    residues: &[f64],
    frequencies_hz: &[f64],
) -> Vec<C64> {
    let mut terms = vec![C64::default(); poles_per_s.len()];
    frequencies_hz
        .iter()
        .map(|&f| {
            // 2j*np.pi*f has a zero real part; adding the pole keeps it real.
            let w = TAU * f;
            for k in 0..poles_per_s.len() {
                terms[k] = C64::real(residues[k]).div_numpy(C64::new(poles_per_s[k], w));
            }
            complex::pairwise_sum_complex(&terms)
        })
        .collect()
}

// ---------------------------------------------------------------- options
/// `finite_conductor` numerical settings (`method: surface_admittance`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceOptions {
    pub fit_order: usize,
    pub fit_band_hz: [f64; 2],
    pub pole_extension: f64,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        Self {
            fit_order: DEFAULT_FIT_ORDER,
            fit_band_hz: DEFAULT_FIT_BAND_HZ,
            pole_extension: DEFAULT_POLE_EXTENSION,
        }
    }
}

impl SurfaceOptions {
    /// Strict parse of the case's `finite_conductor` object. Unknown keys and
    /// any method other than `surface_admittance` are refused, as in Python.
    pub fn from_json(options: &Value) -> Result<Self> {
        let map = options.as_object().ok_or(refuse(
            Error::Shape,
            "Unsupported finite conductor numerical settings",
        ))?;
        if map.keys().any(|k| {
            !matches!(
                k.as_str(),
                "method" | "fit_order" | "fit_band_hz" | "pole_extension"
            )
        }) {
            return Err(refuse(
                Error::Shape,
                "Unsupported finite conductor numerical settings",
            ));
        }
        if map.get("method").and_then(Value::as_str) != Some("surface_admittance") {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Expected surface_admittance numerical method",
            ));
        }
        let mut out = Self::default();
        if let Some(order) = map.get("fit_order") {
            // Python requires a true int (not bool/float) in 4..=128.
            out.fit_order = order
                .as_u64()
                .and_then(|o| usize::try_from(o).ok())
                .filter(|o| (4..=128).contains(o))
                .ok_or(refuse(
                    Error::InvalidCoefficient,
                    "Admittance fit needs 4..128 poles and extension >=2",
                ))?;
        }
        if let Some(band) = map.get("fit_band_hz") {
            let band = band
                .as_array()
                .filter(|b| b.len() == 2)
                .and_then(|b| Some([b[0].as_f64()?, b[1].as_f64()?]))
                .ok_or(refuse(
                    Error::InvalidCoefficient,
                    "Positive ordered fit band required",
                ))?;
            out.fit_band_hz = band;
        }
        if let Some(extension) = map.get("pole_extension") {
            out.pole_extension = extension.as_f64().ok_or(refuse(
                Error::InvalidCoefficient,
                "Admittance fit needs 4..128 poles and extension >=2",
            ))?;
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ scene
/// Physical scene facts the surface route reads (Python `scene` keys
/// `conductors`, `materials`, `frequencies_hz`, `boundary`).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceScene<'a> {
    pub materials: &'a [Material],
    /// All physical conductors, in scene order.
    pub conductors: &'a [Solid],
    /// `constitutive_model == "finite_conductivity"` per conductor.
    pub finite: &'a [bool],
    pub frequencies_hz: &'a [f64],
    /// `boundary.type == "faces"` and `faces["<axis>_<low|high>"] == "pec"`.
    pub pec_faces: [[bool; 2]; 3],
}

/// Owned scene facts parsed from the Python-shaped scene JSON.
#[derive(Clone, Debug)]
pub struct ParsedSurfaceScene {
    pub materials: Vec<Material>,
    pub conductors: Vec<Solid>,
    pub finite: Vec<bool>,
    pub frequencies_hz: Vec<f64>,
    pub pec_faces: [[bool; 2]; 3],
}

impl ParsedSurfaceScene {
    /// Reads only the keys `install_surface_geometry` consumes. Materials need
    /// `id` and `loss.sigma_s_m`; permittivity defaults are not used here.
    pub fn from_json(scene: &Value) -> Result<Self> {
        let shape = refuse(Error::Shape, "Surface copper scene is malformed");
        let rows = scene["materials"].as_array().ok_or(shape)?;
        let mut materials: Vec<Material> = Vec::with_capacity(rows.len());
        for row in rows {
            let id = row["id"].as_str().ok_or(shape)?;
            if materials.iter().any(|m| m.id == id) {
                return Err(refuse(Error::DuplicateIndex, "Duplicate material identity"));
            }
            let sigma = row["loss"]["sigma_s_m"].as_f64().unwrap_or(f64::NAN);
            materials.push(Material {
                id: id.into(),
                epsilon_r: [1.; 3],
                mu_r: [1.; 3],
                sigma_s_m: sigma,
            });
        }
        let mut conductors = Vec::new();
        let mut finite = Vec::new();
        for row in scene["conductors"].as_array().ok_or(shape)? {
            let material_id = row["material_id"].as_str().unwrap_or("");
            let material = materials
                .iter()
                .position(|m| m.id == material_id)
                .ok_or(refuse(
                    Error::InvalidIndex,
                    "Conductor material is not declared",
                ))?;
            let bounds = row["bounds_m"]
                .as_array()
                .filter(|b| b.len() == 6)
                .and_then(|b| {
                    let v: Option<Vec<f64>> = b.iter().map(Value::as_f64).collect();
                    v?.try_into().ok()
                })
                .ok_or(refuse(
                    Error::InvalidCoefficient,
                    "Surface union requires finite positive box bounds",
                ))?;
            conductors.push(Solid {
                id: row["id"].as_str().unwrap_or("").into(),
                material,
                bounds,
            });
            finite.push(row["constitutive_model"].as_str() == Some("finite_conductivity"));
        }
        let frequencies_hz = scene["frequencies_hz"]
            .as_array()
            .ok_or(shape)?
            .iter()
            .map(|v| v.as_f64().ok_or(shape))
            .collect::<Result<_>>()?;
        let mut pec_faces = [[false; 2]; 3];
        if scene["boundary"]["type"].as_str() == Some("faces") {
            for (axis, name) in ["x", "y", "z"].iter().enumerate() {
                for (side, label) in ["low", "high"].iter().enumerate() {
                    pec_faces[axis][side] = scene["boundary"]["faces"][format!("{name}_{label}")]
                        .as_str()
                        == Some("pec");
                }
            }
        }
        Ok(Self {
            materials,
            conductors,
            finite,
            frequencies_hz,
            pec_faces,
        })
    }

    pub fn view(&self) -> SurfaceScene<'_> {
        SurfaceScene {
            materials: &self.materials,
            conductors: &self.conductors,
            finite: &self.finite,
            frequencies_hz: &self.frequencies_hz,
            pec_faces: self.pec_faces,
        }
    }
}

// ----------------------------------------------------------------- install
/// Audit facts recorded by Python in `mesh.audit` during installation.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceAudit {
    pub compiled_volume_copper_loss_electric_count: usize,
    pub excluded_conductor_interior_electric_count: usize,
    pub excluded_conductor_magnetic_count: usize,
    pub surface_electric_count: usize,
    pub input_solid_count: usize,
    pub exposed_rectangle_count: usize,
    pub exposed_area_m2: f64,
}

/// `install_surface_geometry` result: the exposed tangential electric DOFs,
/// their dual surface areas, the passive fit and the mesh changes made.
#[derive(Clone, Debug)]
pub struct SurfaceCopper {
    pub indices: Vec<usize>,
    pub area_m2: Vec<f64>,
    pub area_over_mass: Vec<f64>,
    pub h_excluded: Vec<u8>,
    pub faces: Vec<Face>,
    pub fit: AdmittanceFit,
    pub fit_band_hz: [f64; 2],
    pub audit: SurfaceAudit,
    /// Electric masses before installation (port-g rescale order).
    pub original_mass: Vec<f64>,
}

fn overlap(lo: f64, hi: f64, lower: f64, upper: f64) -> f64 {
    let d = hi.min(upper) - lo.max(lower);
    if d > GEOMETRY_COINCIDENCE_M { d } else { 0. }
}

fn box_fraction(control: &[f64; 6], b: &[f64; 6]) -> f64 {
    let f: [f64; 3] = core::array::from_fn(|a| {
        overlap(control[2 * a], control[2 * a + 1], b[2 * a], b[2 * a + 1])
            / (control[2 * a + 1] - control[2 * a])
    });
    f[0] * f[1] * f[2]
}

/// Python's union validation with its exact refusal messages; geometry is
/// then produced by `physical::exposed_union_faces` (same rectangle order).
fn validate_union(solids: &[Solid]) -> Result<()> {
    let tolerance = GEOMETRY_COINCIDENCE_M;
    for (i, solid) in solids.iter().enumerate() {
        let a = solid.bounds;
        if a.iter().any(|x| !x.is_finite()) || (0..3).any(|k| a[2 * k] >= a[2 * k + 1]) {
            return Err(refuse(
                Error::InvalidCoefficient,
                "Surface union requires finite positive box bounds",
            ));
        }
        for other in &solids[..i] {
            let b = other.bounds;
            let o: [f64; 3] =
                core::array::from_fn(|k| a[2 * k + 1].min(b[2 * k + 1]) - a[2 * k].max(b[2 * k]));
            if o.iter().all(|x| *x > tolerance) {
                return Err(refuse(
                    Error::Overlap,
                    "Surface union rejects positive-volume conductor overlap",
                ));
            }
            if o.iter().all(|x| *x >= -tolerance) && solid.material != other.material {
                return Err(refuse(
                    Error::Overlap,
                    "Touching surface conductors require identical material identity",
                ));
            }
        }
    }
    Ok(())
}

/// Exposed oriented rectangles of a disjoint box partition (Python
/// `exposed_union_faces`, with its refusal messages).
pub fn union_faces(solids: &[Solid]) -> Result<Vec<Face>> {
    validate_union(solids)?;
    exposed_union_faces(solids).map_err(|kind| {
        refuse(
            kind,
            "Surface union rejects positive-volume conductor overlap",
        )
    })
}

/// `copper.install_surface_geometry` for a general scene: compile the
/// exposed union boundary of aligned finite copper boxes onto `mesh`.
///
/// On success the mesh's mass, inverse metric, magnetic metric, loss arrays
/// and conductor-interior masks are replaced exactly as Python does. On
/// refusal the mesh is unchanged. `port_indices` are the compiled terminal
/// electric DOFs, which must remain exterior; rescale their source weights
/// with [`SurfaceCopper::rescale_port_g`].
pub fn install_surface_geometry(
    mesh: &mut PhysicalMesh,
    scene: &SurfaceScene<'_>,
    options: &SurfaceOptions,
    port_indices: &[usize],
) -> Result<SurfaceCopper> {
    if scene.finite.len() != scene.conductors.len() {
        return Err(refuse(
            Error::Shape,
            "Conductor constitutive flags do not match conductors",
        ));
    }
    let solids: Vec<Solid> = scene
        .conductors
        .iter()
        .zip(scene.finite)
        .filter(|(_, f)| **f)
        .map(|(s, _)| s.clone())
        .collect();
    if solids.is_empty() {
        return Err(refuse(
            Error::Shape,
            "Surface admittance requires explicit finite copper solids",
        ));
    }
    if solids.len() != scene.conductors.len() {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Surface copper route rejects mixed PEC physical conductors",
        ));
    }
    let faces = union_faces(&solids)?;
    let mut sigmas: Vec<f64> = Vec::new();
    for s in &solids {
        let sigma = scene
            .materials
            .get(s.material)
            .ok_or(refuse(
                Error::InvalidIndex,
                "Conductor material is not declared",
            ))?
            .sigma_s_m;
        if !sigmas.contains(&sigma) {
            sigmas.push(sigma);
        }
    }
    if sigmas.len() != 1 {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Surface route requires one explicit conductor conductivity",
        ));
    }
    let band = options.fit_band_hz;
    if !(0. < band[0] && band[0] < band[1]) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Positive ordered fit band required",
        ));
    }
    let fit = fit_admittance(
        &geomspace(band[0], band[1], FIT_SAMPLES),
        sigmas[0],
        options.fit_order,
        options.pole_extension,
    )?;
    if scene
        .frequencies_hz
        .iter()
        .any(|f| !(band[0] <= *f && *f <= band[1]))
    {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Requested frequency is outside the conductor fit band",
        ));
    }
    let ne = mesh.mass.len();
    let nh = mesh.sh.len();
    if mesh.layout.count(true) != ne
        || mesh.layout.count(false) != nh
        || [
            mesh.ie.len(),
            mesh.loss.len(),
            mesh.copper_loss.len(),
            mesh.dielectric_loss.len(),
        ]
        .iter()
        .any(|&n| n != ne)
    {
        return Err(refuse(
            Error::Shape,
            "Surface copper mesh arrays do not match the layout",
        ));
    }
    // Each exposed plane must match exactly one interior grid plane, unless
    // it lies on a declared PEC wall (no tangential electric DOFs exist).
    let mut planes: Vec<Option<usize>> = Vec::with_capacity(faces.len());
    for face in &faces {
        let normal = face.normal_axis;
        let axis = &mesh.axes[normal];
        let plane = face.bounds[2 * normal];
        let selected: Vec<usize> = (1..axis.len() - 1)
            .filter(|&i| (axis[i] - plane).abs() <= GEOMETRY_COINCIDENCE_M)
            .collect();
        if selected.is_empty()
            && [(0, 0), (axis.len() - 1, 1)]
                .iter()
                .any(|&(endpoint, side)| {
                    (plane - axis[endpoint]).abs() <= GEOMETRY_COINCIDENCE_M
                        && scene.pec_faces[normal][side]
                })
        {
            planes.push(None);
            continue;
        }
        if selected.len() != 1 {
            return Err(refuse(
                Error::InvalidGrid,
                "Exposed copper face must match exactly one interior grid plane",
            ));
        }
        planes.push(Some(selected[0]));
    }
    let mut mass = mesh.mass.clone();
    let mut area = vec![0.; ne];
    let mut excluded = vec![0u8; ne];
    for t in 0..ne {
        let (c, q) = mesh.layout.decode(t, true);
        let control = mesh.control(t, false);
        let volume =
            (control[1] - control[0]) * (control[3] - control[2]) * (control[5] - control[4]);
        let mut fraction = 0.;
        for s in &solids {
            fraction += box_fraction(&control, &s.bounds);
        }
        let inside = fraction > 1. - 1e-10;
        excluded[t] = u8::from(inside);
        // Only vacuum epsilon existed inside the copper volume in the volume
        // model; remove it, keeping the exact dielectric fraction outside.
        if !inside {
            mass[t] -= EPS0 * (volume * fraction);
        }
        for (face, plane) in faces.iter().zip(&planes) {
            let normal = face.normal_axis;
            let Some(node) = *plane else { continue };
            if normal == c || q[normal] + 1 != node {
                continue;
            }
            let transverse = 3 - normal - c;
            let b = &face.bounds;
            let length = overlap(control[2 * c], control[2 * c + 1], b[2 * c], b[2 * c + 1]);
            let dual = overlap(
                control[2 * transverse],
                control[2 * transverse + 1],
                b[2 * transverse],
                b[2 * transverse + 1],
            );
            area[t] += length * dual;
        }
    }
    // Clip magnetic dual volumes. Normal H on a conductor face remains a
    // solved exterior unknown; zeroing it would add a PEC rule.
    let mut sh = mesh.sh.clone();
    let mut h_excluded = vec![0u8; nh];
    for t in 0..nh {
        let control = mesh.control(t, true);
        let mut fraction = 0.;
        for s in &solids {
            fraction += box_fraction(&control, &s.bounds);
        }
        sh[t] *= (1. - fraction).max(0.).sqrt();
        if fraction > 1. - 1e-10 {
            h_excluded[t] = 1;
            sh[t] = 0.;
        }
    }
    if mass.iter().any(|x| *x <= 0.) || port_indices.iter().any(|&i| i >= ne || excluded[i] != 0) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Surface copper has nonpositive exterior electric mass or excludes the source",
        ));
    }
    let indices: Vec<usize> = (0..ne).filter(|&i| area[i] != 0.).collect();
    if indices.iter().any(|&i| excluded[i] != 0) {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Copper surface tangential field incorrectly excluded",
        ));
    }
    let compiled_volume_copper_loss_electric_count =
        mesh.copper_loss.iter().filter(|x| **x != 0.).count();
    let original_mass = core::mem::replace(&mut mesh.mass, mass);
    for i in 0..ne {
        mesh.ie[i] = 1. / mesh.mass[i].sqrt();
        mesh.dielectric_loss[i] = mesh.dielectric_loss[i] * original_mass[i] / mesh.mass[i];
        mesh.loss[i] = mesh.dielectric_loss[i];
        mesh.copper_loss[i] = 0.;
    }
    mesh.sh = sh;
    mesh.pec = excluded;
    mesh.h_excluded.clone_from(&h_excluded);
    let exposed_area_m2 = faces
        .iter()
        .map(|f| {
            (0..3)
                .filter(|&a| a != f.normal_axis)
                .map(|a| f.bounds[2 * a + 1] - f.bounds[2 * a])
                .product::<f64>()
        })
        .sum();
    let audit = SurfaceAudit {
        compiled_volume_copper_loss_electric_count,
        excluded_conductor_interior_electric_count: mesh.pec.iter().filter(|x| **x != 0).count(),
        excluded_conductor_magnetic_count: h_excluded.iter().filter(|x| **x != 0).count(),
        surface_electric_count: indices.len(),
        input_solid_count: solids.len(),
        exposed_rectangle_count: faces.len(),
        exposed_area_m2,
    };
    Ok(SurfaceCopper {
        area_m2: indices.iter().map(|&i| area[i]).collect(),
        area_over_mass: indices.iter().map(|&i| area[i] / mesh.mass[i]).collect(),
        indices,
        h_excluded,
        faces,
        fit,
        fit_band_hz: band,
        audit,
        original_mass,
    })
}

/// JSON adapter with Python's inputs: `scene` dict and `finite_conductor`.
pub fn install_surface_from_json(
    mesh: &mut PhysicalMesh,
    scene: &Value,
    options: &Value,
    port_indices: &[usize],
) -> Result<SurfaceCopper> {
    let options = SurfaceOptions::from_json(options)?;
    let parsed = ParsedSurfaceScene::from_json(scene)?;
    install_surface_geometry(mesh, &parsed.view(), &options, port_indices)
}

impl SurfaceCopper {
    pub fn poles(&self) -> &[f64] {
        &self.fit.poles_per_s
    }
    pub fn residues(&self) -> &[f64] {
        &self.fit.residues_siemens_per_s
    }

    /// Python `mesh.port_g * sqrt(oldmass[port] / mass[port])`.
    pub fn rescale_port_g(
        &self,
        mesh: &PhysicalMesh,
        port_indices: &[usize],
        g: &[f64],
    ) -> Vec<f64> {
        port_indices
            .iter()
            .zip(g)
            .map(|(&i, &g)| g * (self.original_mass[i] / mesh.mass[i]).sqrt())
            .collect()
    }

    /// `copper.trapezoidal_coefficients(surface, dt, physical_loss)` where
    /// `physical_loss` is the installed full-length electric loss rate array.
    pub fn coefficients(&self, dt: f64, physical_loss: &[f64]) -> Result<TrapezoidalCoefficients> {
        let losses = self
            .indices
            .iter()
            .map(|&i| physical_loss.get(i).copied())
            .collect::<Option<Vec<f64>>>()
            .ok_or(refuse(
                Error::Shape,
                "Physical loss array does not cover the copper surface",
            ))?;
        trapezoidal_coefficients(
            &self.fit.poles_per_s,
            &self.fit.residues_siemens_per_s,
            &self.area_over_mass,
            &losses,
            dt,
        )
    }
}

// ------------------------------------------------------------ coefficients
/// Joint trapezoidal elimination factors (all binary64, as Python returns).
#[derive(Clone, Debug, PartialEq)]
pub struct TrapezoidalCoefficients {
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    /// Row-major `surface x pole` coupling `sqrt(A g / (epsilon V))`.
    pub coupling: Vec<f64>,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
}

/// `copper.trapezoidal_coefficients`: eliminate `q(n+1)` jointly from Ampere.
/// `physical_loss` holds the loss rate at each surface DOF.
pub fn trapezoidal_coefficients(
    poles: &[f64],
    residues: &[f64],
    area_over_mass: &[f64],
    physical_loss: &[f64],
    dt: f64,
) -> Result<TrapezoidalCoefficients> {
    if poles.is_empty()
        || poles.len() != residues.len()
        || area_over_mass.len() != physical_loss.len()
    {
        return Err(refuse(
            Error::Shape,
            "Copper coefficient arrays have inconsistent shapes",
        ));
    }
    if !dt.is_finite()
        || dt <= 0.
        || poles.iter().any(|x| !x.is_finite() || *x <= 0.)
        || [residues, area_over_mass, physical_loss]
            .iter()
            .any(|s| s.iter().any(|x| !x.is_finite() || *x < 0.))
    {
        return Err(refuse(
            Error::InvalidCoefficient,
            "Copper coefficients need positive poles and nonnegative residues, areas and losses",
        ));
    }
    let (alpha, beta): (Vec<f64>, Vec<f64>) = poles
        .iter()
        .map(|&p| crate::copper::pole_coefficients(p, dt))
        .unzip();
    let k = poles.len();
    let mut out = TrapezoidalCoefficients {
        alpha,
        beta,
        coupling: Vec::with_capacity(area_over_mass.len() * k),
        ca: Vec::with_capacity(area_over_mass.len()),
        cb: Vec::with_capacity(area_over_mass.len()),
    };
    let mut terms = vec![0.; k];
    for (m, &aom) in area_over_mass.iter().enumerate() {
        for q in 0..k {
            let b = aom * residues[q];
            out.coupling.push(b.sqrt());
            terms[q] = out.beta[q] * b;
        }
        let d = dt / 2. * complex::pairwise_sum(&terms);
        let physical = dt * physical_loss[m] / 2.;
        let denom = 1. + physical + d;
        out.ca.push((1. - physical - d) / denom);
        out.cb.push(dt / denom);
    }
    Ok(out)
}

impl TrapezoidalCoefficients {
    /// Overwrite the Direct update coefficients at the copper DOFs.
    pub fn install_f64(&self, indices: &[usize], ca: &mut [f64], cb: &mut [f64]) {
        for (m, &i) in indices.iter().enumerate() {
            ca[i] = self.ca[m];
            cb[i] = self.cb[m];
        }
    }
    /// The binary32 Direct route stores `float32(ca/cb)`, as the host does.
    pub fn install_f32(&self, indices: &[usize], ca: &mut [f32], cb: &mut [f32]) {
        for (m, &i) in indices.iter().enumerate() {
            ca[i] = self.ca[m] as f32;
            cb[i] = self.cb[m] as f32;
        }
    }
    /// Direct `Copper` configuration view over these factors.
    pub fn direct<'a>(&'a self, indices: &'a [usize]) -> Copper<'a> {
        Copper {
            indices,
            alpha: &self.alpha,
            beta: &self.beta,
            coupling: &self.coupling,
        }
    }
}

// ------------------------------------------------------- auxiliary spectra
/// `copper.auxiliary_spectra` outputs, row-major `surface x pole x frequency`.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxiliarySpectra {
    pub truncated: Vec<C64>,
    pub completed: Vec<C64>,
    pub tail: Vec<C64>,
    pub midpoint_truncated: Vec<C64>,
}

/// Exact truncated and zero-future-field completed q spectra. Completion
/// sums the remaining passive recurrence with future E set to zero; it does
/// not bound the unsolved future electric field.
#[allow(clippy::too_many_arguments, reason = "Mirrors the Python signature")]
pub fn auxiliary_spectra(
    electric_dft: &[C64],
    electric_endpoint: &[f64],
    auxiliary_endpoint: &[f64],
    alpha: &[f64],
    beta: &[f64],
    coupling: &[f64],
    frequencies: &[f64],
    dt: f64,
    steps: usize,
) -> Result<AuxiliarySpectra> {
    let (ns, nk, nf) = (electric_endpoint.len(), alpha.len(), frequencies.len());
    if electric_dft.len() != ns * nf
        || auxiliary_endpoint.len() != ns * nk
        || beta.len() != nk
        || coupling.len() != ns * nk
    {
        return Err(refuse(
            Error::Shape,
            "Auxiliary spectra arrays have inconsistent shapes",
        ));
    }
    let z: Vec<C64> = frequencies
        .iter()
        .map(|&f| C64::cis(-TAU * f * dt))
        .collect();
    // z ** (steps + 1): NumPy complex integer power by repeated squaring.
    let zpow: Vec<C64> = z.iter().map(|&zf| complex_powi(zf, steps + 1)).collect();
    let size = ns * nk * nf;
    let mut out = AuxiliarySpectra {
        truncated: Vec::with_capacity(size),
        completed: Vec::with_capacity(size),
        tail: Vec::with_capacity(size),
        midpoint_truncated: Vec::with_capacity(size),
    };
    for m in 0..ns {
        for k in 0..nk {
            let mk = m * nk + k;
            let endpoint =
                beta[k] * coupling[mk] * electric_endpoint[m] + alpha[k] * auxiliary_endpoint[mk];
            let drive = beta[k] * coupling[mk];
            for f in 0..nf {
                let one_plus_z = C64::real(1.) + z[f];
                let denominator = C64::real(1.) - z[f].scale(alpha[k]);
                let completed = (one_plus_z.scale(drive) * electric_dft[m * nf + f]) / denominator;
                let tail = (zpow[f].scale(dt * endpoint)) / denominator;
                let truncated = completed - tail;
                let midpoint = (one_plus_z * truncated
                    - zpow[f].scale(dt * auxiliary_endpoint[mk]))
                .scale(0.5);
                out.completed.push(completed);
                out.tail.push(tail);
                out.truncated.push(truncated);
                out.midpoint_truncated.push(midpoint);
            }
        }
    }
    Ok(out)
}

/// NumPy `npy_cpow` for a nonnegative integer exponent: repeated squaring
/// for exponents below 100, otherwise `exp(n log z)`.
fn complex_powi(z: C64, n: usize) -> C64 {
    match n {
        0 => C64::real(1.),
        1 => z,
        2 => z * z,
        3 => z * (z * z),
        _ if n < 100 => {
            let mut result = C64::real(1.);
            let mut base = z;
            let mut mask = 1usize;
            loop {
                if n & mask != 0 {
                    result = result * base;
                }
                mask <<= 1;
                if n < mask {
                    break;
                }
                base = base * base;
            }
            result
        }
        _ => {
            let k = n as f64;
            C64::new(k * z.abs().ln(), k * z.im.atan2(z.re)).exp()
        }
    }
}
