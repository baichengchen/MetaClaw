//! CPML profile resolution, per-face CPML layers and the HARP-027 exterior
//! admission report, ported from the Python solver.
//!
//! Sources: `python/metaclaw_solvers/harp/antenna.py` (`_face_cpml_layers`,
//! `effective_cpml_settings`, `admitted_cpml_settings`) and
//! `python/metaclaw_solvers/harp/cpml_admission.py` (`admit_exterior`).
//! Inputs are the JSON values the Python functions receive (the case
//! dictionary, the scene and the admission settings); records are returned as
//! `serde_json::Value` with the same keys, value types and float values.
//! The CPML coefficient arrays themselves are produced by the existing
//! [`crate::physical::cpml_profiles`], which already takes independent
//! left/right layer counts per axis.
//!
//! The retained L6b/L6c/L6d F2 experiments exclude thin, coarsely sampled,
//! PEC-backed near-field CPML. L8 excludes the inherited 3-GHz shift at 1 GHz.
//! The guard uses their conservative envelope: six layers near conductors
//! (five for a source-only fixture), no coarsening at the air/CPML interface,
//! thickness >= lambda_low/10, source/conductor clearance >= both four local
//! air cells and lambda_low/25, and an adjacent exterior air cell no larger
//! than C0/(16 f_high). Only the measured unshifted kappa=1 or 3 anchors with
//! cubic grading and a 1e-6 or 1e-8 reflection target are admitted. These are
//! empirical numerical admission conditions, not a passivity theorem, solver
//! convergence or scientific antenna qualification.
//!
//! The scene and settings are never modified. A recommendation is a proposal;
//! geometry failures require rebuilding and readmitting the scene. The opt-in
//! `auto_upgrade_profile` replaces coefficients only when the geometry already
//! admits; geometry is never silently enlarged.

use core::f64::consts::PI;

use serde_json::{Map, Value, json};

use crate::physical::{CpmlSettings, EPS0, MU0};

/// Identity of the exterior admission rule recorded in every report.
pub const POLICY: &str = "metaclaw.harp-cpml-exterior-admission/1";

/// Face order shared by the boundary contract, the per-face records and the
/// CPML layer pairs (`[[x_low, x_high], [y_low, y_high], [z_low, z_high]]`).
pub const BOUNDARY_FACES: [&str; 6] = ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"];

/// The measured, unshifted profile that the admission rule recommends.
pub const RECOMMENDED_PROFILE: CpmlSettings = CpmlSettings {
    reflection: 1e-6,
    kappa: 1.,
    alpha_rate: 0.,
    grading_order: 3.,
};

/// Documented auxiliary HARP default used when a case declares neither a
/// shared `numerical_boundary.pml_profile` nor a complete `harp_cpml`
/// override. Its 3-GHz shift is refused by the admission rule at most bands.
pub const AUXILIARY_DEFAULT_PROFILE: CpmlSettings = CpmlSettings {
    reflection: 1e-8,
    kappa: 3.,
    alpha_rate: 2. * PI * 3e9,
    grading_order: 3.,
};

const PROFILE_KEYS: [&str; 4] = ["grading_order", "kappa", "alpha_rate", "reflection"];
const OPTIONAL_KEYS: [&str; 3] = ["face_layers", "source_bounds_m", "axes_m"];
const SHARED_KEYS: [&str; 4] = ["grading_order", "kappa_max", "alpha_max", "reflection"];
const POLICY_KEYS: [&str; 3] = ["mode", "auto_upgrade_profile", "source_bounds_m"];

const SHARED_KEYS_ERROR: &str =
    "Shared CPML profile needs exactly grading_order, kappa_max, alpha_max and reflection";
const AMBIGUOUS_ERROR: &str = "Ambiguous shared CPML profile and HARP-specific overrides";
const SHARED_ALPHA_ERROR: &str = "Shared nonzero alpha_max has different electric/magnetic units across adapters; this route requires an explicit HARP alpha_rate auxiliary profile";
const UNKNOWN_KEY_ERROR: &str = "Unknown HARP CPML profile key";
const INVALID_PROFILE_ERROR: &str = "Invalid CPML grading, stretching, shift or target reflection";
const AUXILIARY_ERROR: &str = "Three nonnegative auxiliary CPML layer counts required";
const BOUNDARY_ERROR: &str = "HARP antenna boundary needs open or six explicit faces";
const FACES_AUXILIARY_ERROR: &str =
    "Per-face boundary cannot be combined with auxiliary CPML override";
const FACE_KIND_ERROR: &str = "HARP antenna faces support pml and pec; mur, pmc and periodic need different native Yee boundary states";
const SCENE_FACE_KIND_ERROR: &str = "HARP antenna faces support pml, pec and pmc; mur and periodic need different native Yee boundary states";
const SCENE_SYMMETRY_ERROR: &str = "Symmetry boundaries require the explicit antenna scene execution route.";
const NEGATIVE_PAIR_ERROR: &str = "Three nonnegative left/right CPML layer pairs required";
const POLICY_ERROR: &str = "Invalid explicit CPML exterior admission policy";
const UPGRADE_SOURCE: &str = "explicit opt-in CPML admission profile upgrade";
const QUALIFICATION: &str =
    "empirical exterior admission only; not solver convergence or scientific validation";

/// Vacuum light speed with the same constants and rounding as the Python mesh.
pub fn speed_of_light() -> f64 {
    1. / (EPS0 * MU0).sqrt()
}

/// The fields of a Python HARP `case` dictionary that CPML resolution reads.
/// `None` means the key is absent; `Some(Value::Null)` is an explicit null,
/// which the original treats differently for some keys.
#[derive(Clone, Copy, Debug)]
pub struct CpmlCase<'a> {
    pub scene: &'a Value,
    pub numerical_boundary: Option<&'a Value>,
    pub harp_cpml: Option<&'a Value>,
    pub auxiliary_cpml_axes: Option<&'a Value>,
}

impl<'a> CpmlCase<'a> {
    /// Borrow the CPML-relevant keys of a complete case object.
    pub fn from_case(case: &'a Value) -> Result<Self, String> {
        let object = case
            .as_object()
            .ok_or("TypeError: HARP case must be an object")?;
        Ok(Self {
            scene: object.get("scene").ok_or("KeyError: 'scene'")?,
            numerical_boundary: object.get("numerical_boundary"),
            harp_cpml: object.get("harp_cpml"),
            auxiliary_cpml_axes: object.get("auxiliary_cpml_axes"),
        })
    }
}

/// Resolved profile: numeric values for the coefficient builder plus the
/// Python `parameters` dictionary, whose explicit `harp_cpml` override values
/// keep their JSON types exactly as the original does.
#[derive(Clone, Debug)]
pub struct CpmlParameters {
    pub settings: CpmlSettings,
    pub record: Value,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmissionMode {
    Report,
    Enforce,
}

impl AdmissionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Report => "report",
            Self::Enforce => "enforce",
        }
    }
}

/// `admit_exterior` result; `as_dict` is the recorded report.
#[derive(Clone, Debug)]
pub struct ExteriorAdmission {
    pub admitted: bool,
    pub reasons: Vec<String>,
    pub recommended_profile: CpmlSettings,
    pub faces: Vec<Value>,
    pub geometry_admitted: bool,
    pub profile_admitted: bool,
    pub metrics: Value,
    pub recommended_geometry: Vec<Value>,
}

impl ExteriorAdmission {
    fn refused(reason: &str, metrics: Value) -> Self {
        Self {
            admitted: false,
            reasons: vec![reason.to_owned()],
            recommended_profile: RECOMMENDED_PROFILE,
            faces: Vec::new(),
            geometry_admitted: false,
            profile_admitted: false,
            metrics,
            recommended_geometry: Vec::new(),
        }
    }

    /// The recorded report (Python `ExteriorAdmission.as_dict`).
    pub fn as_dict(&self) -> Value {
        json!({
            "policy": POLICY,
            "admitted": self.admitted,
            "reasons": self.reasons,
            "recommended_profile": profile_record(self.recommended_profile),
            "faces": self.faces,
            "geometry_admitted": self.geometry_admitted,
            "profile_admitted": self.profile_admitted,
            "metrics": self.metrics,
            "recommended_geometry": self.recommended_geometry,
        })
    }
}

/// Executed profile under the case's exterior admission policy.
#[derive(Clone, Debug)]
pub struct AdmittedCpml {
    pub parameters: CpmlParameters,
    /// The `effective` record, including `exterior_admission` (report + mode).
    pub effective: Value,
    pub admission: ExteriorAdmission,
    /// Per-face CPML layer counts passed to `physical::cpml_profiles`.
    pub layers: [[usize; 2]; 3],
    pub mode: AdmissionMode,
}

impl AdmittedCpml {
    /// The Python Evaluator's refusal: an inadmissible exterior under
    /// `mode: enforce` fails construction; `report` only records the verdict.
    pub fn require_admitted(&self) -> Result<(), String> {
        if !self.admission.admitted && self.mode == AdmissionMode::Enforce {
            return Err(format!(
                "HARP exterior refused: {}",
                self.admission.reasons.join(", ")
            ));
        }
        Ok(())
    }

    /// HARP-027 Option A (owner decision 2026-11-29): in `report` mode an
    /// inadmissible exterior is a named warning, never a refusal. `None` when
    /// the exterior admits, or when `enforce` turns the verdict into the
    /// [`Self::require_admitted`] refusal instead. Reads the verdict only; the
    /// recorded `effective` report is unchanged.
    pub fn warning(&self) -> Option<String> {
        (!self.admission.admitted && self.mode == AdmissionMode::Report).then(|| {
            format!(
                "HARP exterior warning: {}",
                self.admission.reasons.join(", ")
            )
        })
    }
}

fn profile_record(p: CpmlSettings) -> Value {
    json!({
        "grading_order": p.grading_order,
        "kappa": p.kappa,
        "alpha_rate": p.alpha_rate,
        "reflection": p.reflection,
    })
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `float(value)` for JSON scalars.
fn py_float(value: &Value) -> Result<f64, String> {
    match value {
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| "OverflowError: number is not representable".to_owned()),
        Value::Bool(b) => Ok(f64::from(u8::from(*b))),
        Value::String(s) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("ValueError: could not convert string to float: {s:?}")),
        _ => Err("TypeError: float() argument must be a string or a real number".to_owned()),
    }
}

/// Python `int(value)` for JSON scalars (floats truncate toward zero).
fn py_int(value: &Value) -> Result<i128, String> {
    match value {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into())
            } else {
                let x = n.as_f64().unwrap_or(f64::NAN);
                if x.is_finite() {
                    Ok(x.trunc() as i128)
                } else {
                    Err("ValueError: cannot convert non-finite float to integer".to_owned())
                }
            }
        }
        Value::Bool(b) => Ok(i128::from(*b)),
        Value::String(s) => s
            .trim()
            .parse::<i128>()
            .map_err(|_| format!("ValueError: invalid literal for int(): {s:?}")),
        _ => Err("TypeError: int() argument must be a string or a real number".to_owned()),
    }
}

fn key<'v>(value: &'v Value, name: &str) -> Result<&'v Value, String> {
    value
        .as_object()
        .ok_or_else(|| format!("TypeError: cannot read {name:?} from a non-object"))?
        .get(name)
        .ok_or_else(|| format!("KeyError: {name:?}"))
}

fn has_exact_keys(object: &Map<String, Value>, keys: &[&str]) -> bool {
    object.len() == keys.len() && keys.iter().all(|k| object.contains_key(*k))
}

fn layer_count(value: i128) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| NEGATIVE_PAIR_ERROR.to_owned())
}

/// Left/right CPML counts per axis; a PEC face uses the native outer wall
/// (Python `_face_cpml_layers`).
///
/// Difference from the original: a negative `pml_cells` on an explicit PML
/// face is refused here, whereas Python returns the negative count and the
/// later `cpml_profiles` call raises the same message.
pub fn face_cpml_layers(case: &CpmlCase) -> Result<[[usize; 2]; 3], String> {
    face_cpml_layers_with(case, false)
}

fn face_cpml_layers_with(case: &CpmlCase, allow_scene_walls: bool) -> Result<[[usize; 2]; 3], String> {
    if !allow_scene_walls && case.scene.get("symmetry").is_some() {
        return Err(SCENE_SYMMETRY_ERROR.to_owned());
    }
    let pml = py_int(key(key(case.scene, "mesh")?, "pml_cells")?)?;
    let boundary = key(case.scene, "boundary")?;
    let kind = key(boundary, "type")?;
    if kind == "open" {
        let counts: Vec<i128> = match case.auxiliary_cpml_axes {
            None => vec![pml; 3],
            Some(v @ (Value::Number(_) | Value::Bool(_) | Value::String(_))) => vec![py_int(v)?; 3],
            Some(Value::Array(items)) => items.iter().map(py_int).collect::<Result<_, _>>()?,
            Some(Value::Object(names)) => names
                .keys()
                .map(|k| py_int(&Value::String(k.clone())))
                .collect::<Result<_, _>>()?,
            Some(Value::Null) => {
                return Err("TypeError: 'NoneType' object is not iterable".to_owned());
            }
        };
        if counts.len() != 3 || counts.iter().any(|&v| v < 0) {
            return Err(AUXILIARY_ERROR.to_owned());
        }
        let mut layers = [[0; 2]; 3];
        for (pair, &count) in layers.iter_mut().zip(&counts) {
            let count = usize::try_from(count).map_err(|_| AUXILIARY_ERROR.to_owned())?;
            *pair = [count, count];
        }
        return Ok(layers);
    }
    let faces = boundary.get("faces").and_then(Value::as_object);
    let Some(faces) = faces.filter(|f| kind == "faces" && has_exact_keys(f, &BOUNDARY_FACES))
    else {
        return Err(BOUNDARY_ERROR.to_owned());
    };
    if case.auxiliary_cpml_axes.is_some() {
        return Err(FACES_AUXILIARY_ERROR.to_owned());
    }
    let mut pml_faces = [false; 6];
    for (is_pml, name) in pml_faces.iter_mut().zip(BOUNDARY_FACES) {
        *is_pml = match &faces[name] {
            Value::String(s) if s == "pml" => true,
            Value::String(s) if s == "pec" || (allow_scene_walls && s == "pmc") => false,
            _ => return Err(if allow_scene_walls { SCENE_FACE_KIND_ERROR } else { FACE_KIND_ERROR }.to_owned()),
        };
    }
    let mut layers = [[0; 2]; 3];
    for (a, pair) in layers.iter_mut().enumerate() {
        for (side, count) in pair.iter_mut().enumerate() {
            if pml_faces[2 * a + side] {
                *count = layer_count(pml)?;
            }
        }
    }
    Ok(layers)
}

fn numerical_boundary<'v>(case: &CpmlCase<'v>) -> Result<Option<&'v Map<String, Value>>, String> {
    match case.numerical_boundary {
        None => Ok(None),
        Some(Value::Object(object)) => Ok(Some(object)),
        Some(_) => Err("AttributeError: numerical_boundary must be an object".to_owned()),
    }
}

fn requested_profile<'v>(case: &CpmlCase<'v>) -> Result<Option<&'v Value>, String> {
    Ok(numerical_boundary(case)?
        .and_then(|b| b.get("pml_profile"))
        .filter(|v| !v.is_null()))
}

/// Resolve the executed profile explicitly; never discard a case setting
/// (Python `effective_cpml_settings`). `axes` are the prepared mesh axes.
pub fn effective_cpml_settings(
    case: &CpmlCase,
    axes: &[Vec<f64>; 3],
) -> Result<(CpmlParameters, Value), String> {
    effective_cpml_settings_with(case, axes, false)
}

fn effective_cpml_settings_with(
    case: &CpmlCase,
    axes: &[Vec<f64>; 3],
    allow_scene_walls: bool,
) -> Result<(CpmlParameters, Value), String> {
    if !allow_scene_walls && case.scene.get("symmetry").is_some() {
        return Err(SCENE_SYMMETRY_ERROR.to_owned());
    }
    let requested = requested_profile(case)?;
    let mut values = [
        AUXILIARY_DEFAULT_PROFILE.grading_order,
        AUXILIARY_DEFAULT_PROFILE.kappa,
        AUXILIARY_DEFAULT_PROFILE.alpha_rate,
        AUXILIARY_DEFAULT_PROFILE.reflection,
    ];
    let mut raw: [Option<Value>; 4] = [None, None, None, None];
    let origin = if let Some(requested) = requested {
        let profile = requested
            .as_object()
            .filter(|p| has_exact_keys(p, &SHARED_KEYS))
            .ok_or(SHARED_KEYS_ERROR)?;
        if case.harp_cpml.is_some_and(truthy) {
            return Err(AMBIGUOUS_ERROR.to_owned());
        }
        if py_float(&profile["alpha_max"])? != 0. {
            return Err(SHARED_ALPHA_ERROR.to_owned());
        }
        values = [
            py_float(&profile["grading_order"])?,
            py_float(&profile["kappa_max"])?,
            0.,
            py_float(&profile["reflection"])?,
        ];
        "numerical_boundary.pml_profile"
    } else {
        let empty = Map::new();
        let overrides = match case.harp_cpml {
            None => &empty,
            Some(Value::Object(object)) => object,
            Some(_) => return Err("TypeError: harp_cpml must be an object".to_owned()),
        };
        if overrides
            .keys()
            .any(|k| !PROFILE_KEYS.contains(&k.as_str()))
        {
            return Err(UNKNOWN_KEY_ERROR.to_owned());
        }
        for (i, name) in PROFILE_KEYS.iter().enumerate() {
            if let Some(value) = overrides.get(*name) {
                if !matches!(value, Value::Number(_) | Value::Bool(_)) {
                    return Err(format!(
                        "TypeError: HARP CPML override {name} must be a real number"
                    ));
                }
                values[i] = py_float(value)?;
                raw[i] = Some(value.clone());
            }
        }
        "explicit auxiliary HARP profile or documented auxiliary defaults"
    };
    let [grading_order, kappa, alpha_rate, reflection] = values;
    if !values.iter().all(|x| x.is_finite())
        || grading_order <= 0.
        || kappa < 1.
        || alpha_rate < 0.
        || !(0. < reflection && reflection < 1.)
    {
        return Err(INVALID_PROFILE_ERROR.to_owned());
    }
    let recorded: Vec<Value> = values
        .iter()
        .zip(raw)
        .map(|(&x, r)| r.unwrap_or_else(|| json!(x)))
        .collect();
    let mut record = Map::new();
    for (name, value) in PROFILE_KEYS.iter().zip(&recorded) {
        record.insert((*name).to_owned(), value.clone());
    }
    let counts = face_cpml_layers_with(case, allow_scene_walls)?;
    let mut thickness = Vec::with_capacity(3);
    for (axis, [left, right]) in axes.iter().zip(counts) {
        let (Some(&first), Some(&last)) = (axis.first(), axis.last()) else {
            return Err("IndexError: empty mesh axis".to_owned());
        };
        if left >= axis.len() || right >= axis.len() {
            return Err("IndexError: CPML layer count exceeds the mesh axis".to_owned());
        }
        thickness.push(json!([
            axis[left] - first,
            last - axis[axis.len() - 1 - right]
        ]));
    }
    let flattened: Vec<usize> = counts.iter().flatten().copied().collect();
    let recorded_layers = if flattened.iter().all(|&v| v == flattened[0]) {
        json!(flattened[0])
    } else {
        Value::Object(
            BOUNDARY_FACES
                .iter()
                .zip(&flattened)
                .map(|(name, &v)| ((*name).to_owned(), json!(v)))
                .collect(),
        )
    };
    let effective = json!({
        "grading_order": recorded[0],
        "kappa_max": recorded[1],
        "alpha_max": alpha_rate * EPS0,
        "alpha_rate_per_s": recorded[2],
        "alpha_units": "electric conductivity S/m, with impedance-matched magnetic shift; alpha_rate=alpha_max/epsilon0",
        "reflection": recorded[3],
        "pml_cells": recorded_layers,
        "physical_thickness_m": thickness,
        "profile_convention": "electric_nodes_magnetic_midpoints",
        "sigma_scale": 1.,
        "requested_profile": requested.cloned().unwrap_or(Value::Null),
        "profile_source": origin,
    });
    let parameters = CpmlParameters {
        settings: CpmlSettings {
            reflection,
            kappa,
            alpha_rate,
            grading_order,
        },
        record: Value::Object(record),
    };
    Ok((parameters, effective))
}

/// Resolve the executed profile under the case's HARP-027 exterior admission
/// (Python `admitted_cpml_settings`). Default `report` records the verdict;
/// `enforce` makes [`AdmittedCpml::require_admitted`] refuse an inadmissible
/// exterior; `auto_upgrade_profile` replaces coefficients only when the
/// geometry already admits. Construction and resident updates must both call
/// this, so an update compares exactly the settings construction recorded.
pub fn admitted_cpml_settings(
    case: &CpmlCase,
    axes: &[Vec<f64>; 3],
) -> Result<AdmittedCpml, String> {
    admitted_cpml_settings_with(case, axes, false)
}

/// Scene-only boundary admission. The caller must install the corresponding
/// PMC Yee state constraints and full-structure symmetry normalization.
/// Other CPML consumers retain their original PMC refusal through
/// [`admitted_cpml_settings`]; this entrypoint does not extend those routes.
pub fn admitted_scene_cpml_settings(
    case: &CpmlCase,
    axes: &[Vec<f64>; 3],
) -> Result<AdmittedCpml, String> {
    admitted_cpml_settings_with(case, axes, true)
}

fn admitted_cpml_settings_with(
    case: &CpmlCase,
    axes: &[Vec<f64>; 3],
    allow_scene_walls: bool,
) -> Result<AdmittedCpml, String> {
    let (mut parameters, mut effective) = effective_cpml_settings_with(case, axes, allow_scene_walls)?;
    let empty = Map::new();
    let policy = match numerical_boundary(case)? {
        None => &empty,
        Some(boundary) => match boundary.get("cpml_admission") {
            None => &empty,
            Some(Value::Object(policy)) => policy,
            Some(_) => return Err(POLICY_ERROR.to_owned()),
        },
    };
    if policy.keys().any(|k| !POLICY_KEYS.contains(&k.as_str())) {
        return Err(POLICY_ERROR.to_owned());
    }
    let mode = match policy.get("mode") {
        None => AdmissionMode::Report,
        Some(v) if v == "report" => AdmissionMode::Report,
        Some(v) if v == "enforce" => AdmissionMode::Enforce,
        Some(_) => return Err(POLICY_ERROR.to_owned()),
    };
    let auto_upgrade = match policy.get("auto_upgrade_profile") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(POLICY_ERROR.to_owned()),
    };
    let layers = face_cpml_layers_with(case, allow_scene_walls)?;
    let mut exterior = parameters.record.as_object().cloned().unwrap_or_default();
    exterior.insert(
        "axes_m".to_owned(),
        json!({"x": axes[0], "y": axes[1], "z": axes[2]}),
    );
    exterior.insert("face_layers".to_owned(), json!(layers));
    if let Some(bounds) = policy.get("source_bounds_m") {
        exterior.insert("source_bounds_m".to_owned(), bounds.clone());
    }
    let mut admission = admit_exterior_with(case.scene, &Value::Object(exterior.clone()), allow_scene_walls);
    if !admission.admitted && admission.geometry_admitted && auto_upgrade {
        let proposed = admission.recommended_profile;
        // Upgrade coefficients only. Changing axes/layers requires rebuilding
        // geometry, timestep, resources and every dependent prepared object.
        let boundary_value;
        let harp_value;
        let upgraded = if requested_profile(case)?.is_some() {
            let mut boundary = numerical_boundary(case)?.cloned().unwrap_or_default();
            boundary.insert(
                "pml_profile".to_owned(),
                json!({
                    "grading_order": proposed.grading_order,
                    "kappa_max": proposed.kappa,
                    "alpha_max": 0.,
                    "reflection": proposed.reflection,
                }),
            );
            boundary_value = Value::Object(boundary);
            CpmlCase {
                numerical_boundary: Some(&boundary_value),
                ..*case
            }
        } else {
            harp_value = profile_record(proposed);
            CpmlCase {
                harp_cpml: Some(&harp_value),
                ..*case
            }
        };
        (parameters, effective) = effective_cpml_settings_with(&upgraded, axes, allow_scene_walls)?;
        if let Some(record) = parameters.record.as_object() {
            exterior.extend(record.clone());
        }
        admission = admit_exterior_with(case.scene, &Value::Object(exterior), allow_scene_walls);
        effective["profile_source"] = json!(UPGRADE_SOURCE);
    }
    let mut report = admission.as_dict();
    report["mode"] = json!(mode.as_str());
    effective["exterior_admission"] = report;
    Ok(AdmittedCpml {
        parameters,
        effective,
        admission,
        layers,
        mode,
    })
}

struct Validated {
    profile: CpmlSettings,
    frequencies: Vec<f64>,
    axes: Vec<Vec<f64>>,
    pml: [bool; 6],
    counts: [[usize; 2]; 3],
    enclosed: Vec<[f64; 6]>,
    physical: Vec<[f64; 6]>,
    metal: bool,
}

/// Python `_real`: a finite real number that is not a boolean.
fn real(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn integral(value: &Value) -> Option<i128> {
    match value {
        Value::Number(n) => n
            .as_u64()
            .map(i128::from)
            .or_else(|| n.as_i64().map(i128::from)),
        _ => None,
    }
}

fn bounds(value: &Value) -> Result<[f64; 6], &'static str> {
    const INVALID: &str = "invalid_geometry_bounds";
    let items = value.as_array().filter(|v| v.len() == 6).ok_or(INVALID)?;
    let mut result = [0.; 6];
    for (slot, item) in result.iter_mut().zip(items) {
        *slot = real(item).ok_or(INVALID)?;
    }
    if (0..3).any(|a| result[2 * a] > result[2 * a + 1]) {
        return Err(INVALID);
    }
    Ok(result)
}

fn validated(scene: &Value, settings: &Value, allow_scene_walls: bool) -> Result<Validated, &'static str> {
    let (Some(scene), Some(settings)) = (scene.as_object(), settings.as_object()) else {
        return Err("invalid_admission_input");
    };
    if !allow_scene_walls && scene.contains_key("symmetry") {
        return Err("unsupported_symmetry");
    }
    if scene.get("units").is_some_and(|u| u != "m") {
        return Err("unsupported_geometry_units");
    }
    if !PROFILE_KEYS.iter().all(|k| settings.contains_key(*k))
        || settings
            .keys()
            .any(|k| !PROFILE_KEYS.contains(&k.as_str()) && !OPTIONAL_KEYS.contains(&k.as_str()))
    {
        return Err("invalid_profile_settings");
    }
    let mut profile = [0.; 4];
    for (slot, name) in profile.iter_mut().zip(PROFILE_KEYS) {
        *slot = real(&settings[name]).ok_or("invalid_profile_settings")?;
    }
    let [grading_order, kappa, alpha_rate, reflection] = profile;
    if grading_order <= 0. || kappa < 1. || alpha_rate < 0. || !(0. < reflection && reflection < 1.)
    {
        return Err("invalid_profile_settings");
    }
    let frequencies: Vec<f64> = scene
        .get("frequencies_hz")
        .and_then(Value::as_array)
        .filter(|f| !f.is_empty())
        .and_then(|f| {
            f.iter()
                .map(|v| real(v).filter(|&x| x > 0.))
                .collect::<Option<_>>()
        })
        .ok_or("invalid_frequency_band")?;
    let c0 = speed_of_light();
    if frequencies.iter().any(|&f| {
        let wavelength = c0 / f;
        !wavelength.is_finite() || wavelength <= 0.
    }) {
        return Err("invalid_frequency_band");
    }
    const AXES: &str = "invalid_mesh_axes";
    let mesh = scene.get("mesh").and_then(Value::as_object).ok_or(AXES)?;
    let authored = if settings.contains_key("axes_m") {
        Some(&settings["axes_m"])
    } else {
        mesh.get("axes_m")
    };
    let authored: Vec<&Value> = match authored {
        Some(Value::Object(named)) => {
            if !has_exact_keys(named, &["x", "y", "z"]) {
                return Err(AXES);
            }
            ["x", "y", "z"].iter().map(|a| &named[*a]).collect()
        }
        Some(Value::Array(list)) if list.len() == 3 => list.iter().collect(),
        _ => return Err(AXES),
    };
    let mut axes = Vec::with_capacity(3);
    for axis in authored {
        let values: Vec<f64> = axis
            .as_array()
            .filter(|v| v.len() >= 3)
            .and_then(|v| v.iter().map(real).collect::<Option<_>>())
            .ok_or(AXES)?;
        let extent = values[values.len() - 1] - values[0];
        if !extent.is_finite()
            || values.windows(2).any(|w| {
                let width = w[1] - w[0];
                !width.is_finite() || width <= 0.
            })
        {
            return Err(AXES);
        }
        axes.push(values);
    }
    const BOUNDARY: &str = "unsupported_boundary";
    let boundary = scene
        .get("boundary")
        .and_then(Value::as_object)
        .ok_or(BOUNDARY)?;
    let mut pml = [true; 6];
    match boundary.get("type").and_then(Value::as_str) {
        Some("open") => {}
        Some("faces") => {
            let faces = boundary
                .get("faces")
                .and_then(Value::as_object)
                .filter(|f| has_exact_keys(f, &BOUNDARY_FACES))
                .ok_or(BOUNDARY)?;
            for (is_pml, name) in pml.iter_mut().zip(BOUNDARY_FACES) {
                *is_pml = match faces[name].as_str() {
                    Some("pml") => true,
                    Some("pec") => false,
                    Some("pmc") if allow_scene_walls => false,
                    _ => return Err(BOUNDARY),
                };
            }
        }
        _ => return Err(BOUNDARY),
    }
    const LAYERS: &str = "invalid_face_layers";
    let count = mesh
        .get("pml_cells")
        .and_then(integral)
        .filter(|&c| c >= 0)
        .ok_or(LAYERS)?;
    let mut requested = [[0i128; 2]; 3];
    match settings.get("face_layers") {
        None => {
            for (a, pair) in requested.iter_mut().enumerate() {
                for (s, slot) in pair.iter_mut().enumerate() {
                    *slot = if pml[2 * a + s] { count } else { 0 };
                }
            }
        }
        Some(value) => {
            let pairs = value.as_array().filter(|p| p.len() == 3).ok_or(LAYERS)?;
            for (slots, pair) in requested.iter_mut().zip(pairs) {
                let pair = pair.as_array().filter(|p| p.len() == 2).ok_or(LAYERS)?;
                for (slot, value) in slots.iter_mut().zip(pair) {
                    *slot = integral(value).filter(|&v| v >= 0).ok_or(LAYERS)?;
                }
            }
        }
    }
    let mut counts = [[0usize; 2]; 3];
    for (a, normalized) in requested.into_iter().enumerate() {
        if normalized[0] + normalized[1] >= axes[a].len() as i128 - 1
            || (0..2).any(|s| !pml[2 * a + s] && normalized[s] != 0)
        {
            return Err(LAYERS);
        }
        // Both counts are below the axis length here, so they fit in usize.
        counts[a] = normalized.map(|v| v as usize);
    }
    const GEOMETRY: &str = "invalid_geometry_bounds";
    fn rows<'s>(scene: &'s Map<String, Value>, name: &str) -> Result<&'s [Value], &'static str> {
        match scene.get(name) {
            None => Ok(&[]),
            Some(Value::Array(rows)) => Ok(rows),
            Some(_) => Err(GEOMETRY),
        }
    }
    let conductors = rows(scene, "conductors")?;
    let ports = rows(scene, "ports")?;
    let dielectrics = rows(scene, "dielectrics")?;
    let mut enclosed = Vec::new();
    for (rows, field) in [(conductors, "bounds_m"), (ports, "sheet_bounds_m")] {
        for row in rows {
            let value = row.as_object().and_then(|r| r.get(field)).ok_or(GEOMETRY)?;
            enclosed.push(bounds(value)?);
        }
    }
    if let Some(value) = settings.get("source_bounds_m") {
        let source = bounds(value)?;
        if axes
            .iter()
            .enumerate()
            .any(|(a, axis)| source[2 * a] <= axis[0] || source[2 * a + 1] >= axis[axis.len() - 1])
        {
            return Err("source_enclosure_outside_domain");
        }
        enclosed.push(source);
    }
    if enclosed.is_empty() && pml.contains(&true) {
        return Err("source_enclosure_required");
    }
    let mut physical = enclosed.clone();
    for row in dielectrics {
        let value = row
            .as_object()
            .and_then(|r| r.get("bounds_m"))
            .ok_or(GEOMETRY)?;
        physical.push(bounds(value)?);
    }
    if physical.iter().any(|b| {
        axes.iter()
            .enumerate()
            .any(|(a, axis)| b[2 * a] < axis[0] || b[2 * a + 1] > axis[axis.len() - 1])
    }) {
        return Err("physical_geometry_outside_domain");
    }
    Ok(Validated {
        profile: CpmlSettings {
            reflection,
            kappa,
            alpha_rate,
            grading_order,
        },
        frequencies,
        axes,
        pml,
        counts,
        enclosed,
        physical,
        metal: !conductors.is_empty(),
    })
}

/// Named refusal reasons and measured per-face admission quantities
/// (Python `admit_exterior`). `settings` holds the resolved `grading_order`,
/// `kappa`, `alpha_rate` (s^-1) and `reflection`, and optionally
/// `face_layers`, `source_bounds_m` and the prepared `axes_m`.
///
/// The largest vacuum wavelength is C0/min(frequencies_hz). Layer width is
/// compared with the single air cell adjoining that face, which must also
/// resolve C0/max(frequencies_hz) with at least sixteen cells. Clearance is
/// the minimum distance to any declared conductor/source/port enclosure;
/// declared dielectric bounds must also remain outside the CPML. Malformed or
/// unsupported inputs return a refusal rather than guessed defaults.
pub fn admit_exterior(scene: &Value, settings: &Value) -> ExteriorAdmission {
    admit_exterior_with(scene, settings, false)
}

fn admit_exterior_with(scene: &Value, settings: &Value, allow_scene_walls: bool) -> ExteriorAdmission {
    let v = match validated(scene, settings, allow_scene_walls) {
        Ok(v) => v,
        Err(reason) => return ExteriorAdmission::refused(reason, json!({})),
    };
    let c0 = speed_of_light();
    let low = v.frequencies.iter().copied().fold(f64::INFINITY, f64::min);
    let high = v
        .frequencies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let wavelength = c0 / low;
    let shortest_wavelength = c0 / high;
    let maximum_local_cell = shortest_wavelength / 16.;
    let shift_ratio = v.profile.alpha_rate / (2. * PI) / low;
    if !shift_ratio.is_finite() {
        return ExteriorAdmission::refused("invalid_profile_scale", json!({}));
    }
    let minimum_layers: usize = if v.metal { 6 } else { 5 };
    let metrics = json!({
        "frequency_low_hz": low,
        "frequency_high_hz": high,
        "wavelength_low_m": wavelength,
        "wavelength_high_m": shortest_wavelength,
        "maximum_local_cell_m": maximum_local_cell,
        "minimum_layers": minimum_layers,
        "alpha_to_lowest_angular_frequency": shift_ratio,
        "qualification": QUALIFICATION,
    });
    let mut geometry_reasons = Vec::new();
    let mut profile_reasons = Vec::new();
    let mut faces = Vec::new();
    let mut recommendations = Vec::new();
    if v.pml.contains(&true) {
        let p = v.profile;
        if p.alpha_rate != 0. {
            profile_reasons.push(if shift_ratio >= 1. {
                "shift_above_band"
            } else {
                "cfs_shift_unqualified"
            });
        }
        if p.kappa != 1. && p.kappa != 3. {
            profile_reasons.push("kappa_unqualified");
        }
        if p.grading_order != 3. {
            profile_reasons.push("grading_unqualified");
        }
        if p.reflection != 1e-6 && p.reflection != 1e-8 {
            profile_reasons.push("reflection_target_unqualified");
        }
    }
    for (a, axis) in v.axes.iter().enumerate() {
        let n = axis.len() - 1;
        let widths: Vec<f64> = axis.windows(2).map(|w| w[1] - w[0]).collect();
        for (side, &count) in v.counts[a].iter().enumerate() {
            let name = BOUNDARY_FACES[2 * a + side];
            if !v.pml[2 * a + side] {
                let kind = scene["boundary"]["faces"][name].as_str().unwrap_or("pec");
                faces.push(json!({"face": name, "kind": kind, "layers": 0}));
                continue;
            }
            let (interface, thickness, local, layer_widths) = if side == 0 {
                (
                    axis[count],
                    axis[count] - axis[0],
                    widths[count],
                    &widths[..count],
                )
            } else {
                (
                    axis[n - count],
                    axis[n] - axis[n - count],
                    widths[n - 1 - count],
                    &widths[n - count..],
                )
            };
            let pml_width = layer_widths.iter().copied().fold(0., f64::max);
            let clearance = v
                .enclosed
                .iter()
                .map(|b| {
                    if side == 0 {
                        b[2 * a] - interface
                    } else {
                        interface - b[2 * a + 1]
                    }
                })
                .reduce(f64::min);
            let min_thickness = wavelength / 10.;
            let min_clearance = (4. * local).max(wavelength / 25.);
            let thickness_ratio = thickness / wavelength;
            let clearance_ratio = clearance.map(|c| c / wavelength);
            let sampling_ratio = shortest_wavelength / local;
            if ![min_clearance, thickness_ratio, sampling_ratio]
                .into_iter()
                .chain(clearance_ratio)
                .all(f64::is_finite)
            {
                return ExteriorAdmission::refused("invalid_geometry_scale", metrics);
            }
            faces.push(json!({
                "face": name,
                "kind": "pml",
                "layers": count,
                "interface_m": interface,
                "thickness_m": thickness,
                "maximum_layer_width_m": pml_width,
                "adjacent_air_cell_m": local,
                "clearance_m": clearance,
                "adjacent_air_cells_per_shortest_wavelength": sampling_ratio,
                "thickness_over_wavelength": thickness_ratio,
                "clearance_over_wavelength": clearance_ratio,
            }));
            recommendations.push(json!({
                "face": name,
                "minimum_layers": minimum_layers,
                "minimum_thickness_m": min_thickness,
                "maximum_layer_width_m": local,
                "maximum_local_cell_m": maximum_local_cell,
                "minimum_clearance_m": min_clearance,
            }));
            if count < minimum_layers {
                geometry_reasons.push(format!("insufficient_layers:{name}"));
            }
            if pml_width > local * (1. + 1e-12) {
                geometry_reasons.push(format!("layer_spacing_exceeds_local_cell:{name}"));
            }
            if local > maximum_local_cell * (1. + 1e-12) {
                geometry_reasons.push(format!("exterior_cell_underresolved:{name}"));
            }
            if thickness < min_thickness * (1. - 1e-12) {
                geometry_reasons.push(format!("insufficient_physical_thickness:{name}"));
            }
            if clearance.is_none_or(|c| c < min_clearance * (1. - 1e-12)) {
                geometry_reasons.push(format!("insufficient_conductor_source_clearance:{name}"));
            }
            if v.physical.iter().any(|b| {
                if side == 0 {
                    b[2 * a] <= interface
                } else {
                    b[2 * a + 1] >= interface
                }
            }) {
                geometry_reasons.push(format!("physical_geometry_intersects_cpml:{name}"));
            }
        }
    }
    let geometry_admitted = geometry_reasons.is_empty();
    let profile_admitted = profile_reasons.is_empty();
    let reasons: Vec<String> = profile_reasons
        .into_iter()
        .map(str::to_owned)
        .chain(geometry_reasons)
        .collect();
    ExteriorAdmission {
        admitted: reasons.is_empty(),
        reasons,
        recommended_profile: RECOMMENDED_PROFILE,
        faces,
        geometry_admitted,
        profile_admitted,
        metrics,
        recommended_geometry: recommendations,
    }
}
