//! Strict parser for `metaclaw.harp-unit-cell/1`.
//!
//! Unknown fields, wrong types, non-finite numbers and out-of-range values
//! are refused with one plain sentence that names the field.
use serde_json::{Map, Value};

/// Request schema identifier.
pub const REQUEST_SCHEMA: &str = "metaclaw.harp-unit-cell/1";
/// Largest request file the worker reads.
pub const MAX_REQUEST_BYTES: u64 = 4 << 20;
/// Most frequencies per request.
pub const MAX_FREQUENCIES: usize = 64;
/// Most parts per request.
pub const MAX_PARTS: usize = 256;

/// Linear polarisation of the incident plane wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    X,
    Y,
}

impl Polarization {
    pub fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
        }
    }
}

/// Bottom boundary of the cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZMin {
    /// Ideal metal plane at z = 0.
    Pec,
    /// Air below z = 0; transmission exists.
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialKind {
    Vacuum,
    Dielectric { epsilon_r: f64, loss_tangent: f64 },
    Conductor { conductivity: f64 },
    Pec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub id: String,
    pub kind: MaterialKind,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Box {
        size: [f64; 3],
    },
    Cylinder {
        radius: f64,
        height: f64,
    },
    Ring {
        outer: f64,
        inner: f64,
        height: f64,
        gap: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub id: String,
    /// Index into [`Request::materials`].
    pub material: usize,
    pub center: [f64; 3],
    pub shape: Shape,
    pub rotation_deg: f64,
}

/// Mesh controls. The optional overrides fix the grid exactly (equivalence
/// runs); otherwise the grid follows the two rules.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshControls {
    pub cells_per_wavelength: f64,
    pub min_cells_per_feature: f64,
    pub cells_x: Option<usize>,
    pub cells_y: Option<usize>,
    pub dz_m: Option<f64>,
    pub cfl: f64,
    pub cpml_cells: usize,
}

/// Time-horizon controls.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeControls {
    /// Stop when the field energy is this many dB below its peak (negative).
    pub decay_db: f64,
    /// Hard cap on simulated time.
    pub max_time_s: f64,
    /// Refuse a request whose estimated solve time exceeds this.
    pub max_wall_seconds: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub label: Option<String>,
    pub pitch_x: f64,
    pub pitch_y: f64,
    pub materials: Vec<Material>,
    pub parts: Vec<Part>,
    pub z_min: ZMin,
    pub polarizations: Vec<Polarization>,
    pub reference_plane_z: f64,
    pub frequencies_hz: Vec<f64>,
    pub mesh: MeshControls,
    pub time: TimeControls,
    /// `cuda:N` (default `cuda:0`) or `cpu` (tests only).
    pub device: String,
}

struct Obj<'a> {
    path: String,
    map: &'a Map<String, Value>,
}

impl<'a> Obj<'a> {
    fn new(path: &str, value: &'a Value, allowed: &[&str]) -> Result<Self, String> {
        let map = value
            .as_object()
            .ok_or_else(|| format!("{path} must be an object."))?;
        for key in map.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!("{path} has an unknown field `{key}`."));
            }
        }
        Ok(Self {
            path: path.to_string(),
            map,
        })
    }

    fn at(&self, key: &str) -> String {
        format!("{}.{key}", self.path)
    }

    fn get(&self, key: &str) -> Result<&'a Value, String> {
        self.map
            .get(key)
            .ok_or_else(|| format!("{} is missing.", self.at(key)))
    }

    fn opt(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn num(&self, key: &str, lo: f64, hi: f64, lo_open: bool) -> Result<f64, String> {
        number(&self.at(key), self.get(key)?, lo, hi, lo_open)
    }

    fn opt_num(
        &self,
        key: &str,
        lo: f64,
        hi: f64,
        lo_open: bool,
        default: f64,
    ) -> Result<f64, String> {
        match self.opt(key) {
            None => Ok(default),
            Some(v) => number(&self.at(key), v, lo, hi, lo_open),
        }
    }

    fn string(&self, key: &str) -> Result<&'a str, String> {
        self.get(key)?
            .as_str()
            .ok_or_else(|| format!("{} must be a string.", self.at(key)))
    }

    fn triple(&self, key: &str, lo: f64, hi: f64) -> Result<[f64; 3], String> {
        let path = self.at(key);
        let a = self
            .get(key)?
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("{path} must be an array of three numbers."))?;
        let mut out = [0.0; 3];
        for (n, v) in a.iter().enumerate() {
            out[n] = number(&format!("{path}[{n}]"), v, lo, hi, false)?;
        }
        Ok(out)
    }
}

fn number(path: &str, value: &Value, lo: f64, hi: f64, lo_open: bool) -> Result<f64, String> {
    let x = value
        .as_f64()
        .filter(|_| value.is_number())
        .ok_or_else(|| format!("{path} must be a number."))?;
    if !x.is_finite() {
        return Err(format!("{path} must be finite."));
    }
    let below = if lo_open { x <= lo } else { x < lo };
    if below || x > hi {
        let open = if lo_open { "(" } else { "[" };
        return Err(format!("{path} = {x:e} is outside {open}{lo:e}, {hi:e}]."));
    }
    Ok(x)
}

fn integer(path: &str, value: &Value, lo: u64, hi: u64) -> Result<u64, String> {
    let x = value
        .as_u64()
        .ok_or_else(|| format!("{path} must be a non-negative integer."))?;
    if x < lo || x > hi {
        return Err(format!("{path} = {x} is outside [{lo}, {hi}]."));
    }
    Ok(x)
}

fn id(path: &str, value: &Value) -> Result<String, String> {
    let s = value
        .as_str()
        .ok_or_else(|| format!("{path} must be a string."))?;
    if s.is_empty() || s.chars().count() > 120 {
        return Err(format!("{path} must have 1 to 120 characters."));
    }
    Ok(s.to_string())
}

/// Largest length admitted anywhere (1 m).
const MAX_LENGTH: f64 = 1.0;

fn material(n: usize, v: &Value) -> Result<Material, String> {
    let path = format!("materials[{n}]");
    let kind_name = v
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{path}.kind must be a string."))?;
    let (allowed, kind): (&[&str], _) = match kind_name {
        "dielectric" => (
            &["id", "name", "kind", "epsilon_r", "loss_tangent"],
            "dielectric",
        ),
        "conductor" => (&["id", "name", "kind", "conductivity_s_per_m"], "conductor"),
        "pec" => (&["id", "name", "kind"], "pec"),
        "vacuum" => (&["id", "name", "kind"], "vacuum"),
        other => {
            return Err(format!(
                "{path}.kind `{other}` is not supported (dielectric, conductor, pec or vacuum)."
            ));
        }
    };
    let o = Obj::new(&path, v, allowed)?;
    let id = id(&o.at("id"), o.get("id")?)?;
    let kind = match kind {
        "dielectric" => MaterialKind::Dielectric {
            epsilon_r: o.num("epsilon_r", 1.0, 1.0e3, false)?,
            loss_tangent: o.opt_num("loss_tangent", 0.0, 10.0, false, 0.0)?,
        },
        "conductor" => MaterialKind::Conductor {
            conductivity: o.num("conductivity_s_per_m", 0.0, 1.0e12, true)?,
        },
        "pec" => MaterialKind::Pec,
        _ => MaterialKind::Vacuum,
    };
    Ok(Material { id, kind })
}

fn part(n: usize, v: &Value, materials: &[Material]) -> Result<Part, String> {
    let path = format!("parts[{n}]");
    let shape_name = v
        .get("shape")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{path}.shape must be a string."))?;
    const COMMON: [&str; 6] = [
        "id",
        "name",
        "shape",
        "material",
        "center_m",
        "rotation_z_deg",
    ];
    let extra: &[&str] = match shape_name {
        "box" => &["size_m"],
        "cylinder" => &["radius_m", "height_m"],
        "ring" => &[
            "outer_radius_m",
            "inner_radius_m",
            "height_m",
            "gap_width_m",
        ],
        other => {
            return Err(format!(
                "{path}.shape `{other}` is not supported (box, cylinder or ring)."
            ));
        }
    };
    let allowed: Vec<&str> = COMMON.iter().chain(extra).copied().collect();
    let o = Obj::new(&path, v, &allowed)?;
    let id = id(&o.at("id"), o.get("id")?)?;
    let material_id = o.string("material")?;
    let material = materials
        .iter()
        .position(|m| m.id == material_id)
        .ok_or_else(|| format!("{path}.material `{material_id}` is not a listed material."))?;
    let metal = matches!(
        materials[material].kind,
        MaterialKind::Pec | MaterialKind::Conductor { .. }
    );
    let center = o.triple("center_m", -MAX_LENGTH, MAX_LENGTH)?;
    // A metal may have zero thickness (a sheet); a volume part may not.
    let height = |key: &str| -> Result<f64, String> {
        let h = o.num(key, 0.0, MAX_LENGTH, false)?;
        if h <= 0.0 && !metal {
            return Err(format!(
                "{} must be positive for a non-metal part.",
                o.at(key)
            ));
        }
        Ok(h)
    };
    let shape = match shape_name {
        "box" => {
            let size = o.triple("size_m", 0.0, MAX_LENGTH)?;
            if size[0] <= 0.0 || size[1] <= 0.0 {
                return Err(format!("{path}.size_m must have positive x and y sizes."));
            }
            if size[2] <= 0.0 && !metal {
                return Err(format!(
                    "{path}.size_m must have a positive z size for a non-metal part."
                ));
            }
            Shape::Box { size }
        }
        "cylinder" => Shape::Cylinder {
            radius: o.num("radius_m", 0.0, MAX_LENGTH, true)?,
            height: height("height_m")?,
        },
        _ => {
            let outer = o.num("outer_radius_m", 0.0, MAX_LENGTH, true)?;
            let inner = o.num("inner_radius_m", 0.0, MAX_LENGTH, false)?;
            if inner >= outer {
                return Err(format!(
                    "{path}.inner_radius_m must be smaller than outer_radius_m."
                ));
            }
            let gap = o.opt_num("gap_width_m", 0.0, MAX_LENGTH, false, 0.0)?;
            if gap >= 2.0 * outer {
                return Err(format!(
                    "{path}.gap_width_m must be smaller than the ring diameter."
                ));
            }
            Shape::Ring {
                outer,
                inner,
                height: height("height_m")?,
                gap,
            }
        }
    };
    let rotation_deg = o.opt_num("rotation_z_deg", -3600.0, 3600.0, false, 0.0)?;
    Ok(Part {
        id,
        material,
        center,
        shape,
        rotation_deg,
    })
}

/// Parse and validate request bytes. Geometric feasibility against the mesh
/// (cell fit, plane order, memory) is checked by [`super::mesh::plan`].
pub fn parse(bytes: &[u8]) -> Result<Request, String> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|e| format!("The request is not valid JSON: {e}."))?;
    let top = Obj::new(
        "request",
        &value,
        &[
            "schema",
            "label",
            "cell",
            "materials",
            "parts",
            "z_min",
            "excitation",
            "frequencies_hz",
            "mesh",
            "time",
            "device",
        ],
    )?;
    if top.get("schema")?.as_str() != Some(REQUEST_SCHEMA) {
        return Err(format!("request.schema must be \"{REQUEST_SCHEMA}\"."));
    }
    let label = match top.opt("label") {
        None => None,
        Some(v) => Some(id("request.label", v)?),
    };
    let cell = Obj::new("cell", top.get("cell")?, &["pitch_x_m", "pitch_y_m"])?;
    let pitch_x = cell.num("pitch_x_m", 0.0, MAX_LENGTH, true)?;
    let pitch_y = cell.num("pitch_y_m", 0.0, MAX_LENGTH, true)?;

    let ms = top
        .get("materials")?
        .as_array()
        .ok_or("request.materials must be an array.")?;
    if ms.is_empty() || ms.len() > 64 {
        return Err("request.materials must list 1 to 64 materials.".into());
    }
    let mut materials = Vec::with_capacity(ms.len());
    for (n, m) in ms.iter().enumerate() {
        let m = material(n, m)?;
        if materials.iter().any(|o: &Material| o.id == m.id) {
            return Err(format!("materials[{n}].id `{}` is listed twice.", m.id));
        }
        materials.push(m);
    }
    let ps = top
        .get("parts")?
        .as_array()
        .ok_or("request.parts must be an array.")?;
    if ps.len() > MAX_PARTS {
        return Err(format!("request.parts lists more than {MAX_PARTS} parts."));
    }
    let mut parts = Vec::with_capacity(ps.len());
    for (n, p) in ps.iter().enumerate() {
        parts.push(part(n, p, &materials)?);
    }
    let z_min = match top.get("z_min")?.as_str() {
        Some("pec") => ZMin::Pec,
        Some("open") => ZMin::Open,
        _ => return Err("request.z_min must be \"pec\" or \"open\".".into()),
    };
    let ex = Obj::new(
        "excitation",
        top.get("excitation")?,
        &[
            "incidence_theta_deg",
            "polarizations",
            "reference_plane_z_m",
        ],
    )?;
    let theta = ex.num("incidence_theta_deg", -90.0, 90.0, false)?;
    if theta != 0.0 {
        return Err(
            "excitation.incidence_theta_deg must be 0: version 1 solves normal incidence only."
                .into(),
        );
    }
    let pols = ex
        .get("polarizations")?
        .as_array()
        .ok_or("excitation.polarizations must be an array.")?;
    let mut polarizations = Vec::new();
    for (n, p) in pols.iter().enumerate() {
        let pol = match p.as_str() {
            Some("x") => Polarization::X,
            Some("y") => Polarization::Y,
            _ => {
                return Err(format!(
                    "excitation.polarizations[{n}] must be \"x\" or \"y\"."
                ));
            }
        };
        if polarizations.contains(&pol) {
            return Err(format!(
                "excitation.polarizations lists \"{}\" twice.",
                pol.name()
            ));
        }
        polarizations.push(pol);
    }
    if polarizations.is_empty() {
        return Err("excitation.polarizations must list x, y or both.".into());
    }
    let reference_plane_z = ex.num("reference_plane_z_m", 0.0, MAX_LENGTH, false)?;

    let fs = top
        .get("frequencies_hz")?
        .as_array()
        .ok_or("request.frequencies_hz must be an array.")?;
    if fs.is_empty() || fs.len() > MAX_FREQUENCIES {
        return Err(format!(
            "request.frequencies_hz must list 1 to {MAX_FREQUENCIES} frequencies."
        ));
    }
    let mut frequencies_hz: Vec<f64> = Vec::with_capacity(fs.len());
    for (n, f) in fs.iter().enumerate() {
        let x = number(&format!("frequencies_hz[{n}]"), f, 1.0e6, 1.0e13, false)?;
        if frequencies_hz.last().is_some_and(|&p| x <= p) {
            return Err(format!(
                "frequencies_hz[{n}] is not above the previous one."
            ));
        }
        frequencies_hz.push(x);
    }

    let mesh = Obj::new(
        "mesh",
        top.get("mesh")?,
        &[
            "cells_per_wavelength",
            "min_cells_per_feature",
            "cells_x",
            "cells_y",
            "dz_m",
            "cfl",
            "cpml_cells",
        ],
    )?;
    let opt_int = |key: &str, lo: u64, hi: u64| -> Result<Option<usize>, String> {
        match mesh.opt(key) {
            None => Ok(None),
            Some(v) => Ok(Some(integer(&mesh.at(key), v, lo, hi)? as usize)),
        }
    };
    let mesh = MeshControls {
        cells_per_wavelength: mesh.num("cells_per_wavelength", 6.0, 400.0, false)?,
        min_cells_per_feature: mesh.opt_num("min_cells_per_feature", 1.0, 64.0, false, 4.0)?,
        cells_x: opt_int("cells_x", 1, 4096)?,
        cells_y: opt_int("cells_y", 1, 4096)?,
        dz_m: match mesh.opt("dz_m") {
            None => None,
            Some(v) => Some(number("mesh.dz_m", v, 0.0, 0.1, true)?),
        },
        cfl: mesh.opt_num("cfl", 0.0, 0.999, true, 0.98)?,
        cpml_cells: opt_int("cpml_cells", 8, 256)?.unwrap_or(20),
    };
    let time = match top.opt("time") {
        None => TimeControls {
            decay_db: -100.0,
            max_time_s: 50.0e-9,
            max_wall_seconds: 3600.0,
        },
        Some(v) => {
            let t = Obj::new("time", v, &["decay_db", "max_time_s", "max_wall_seconds"])?;
            TimeControls {
                decay_db: t.opt_num("decay_db", -300.0, -20.0, false, -100.0)?,
                max_time_s: t.opt_num("max_time_s", 0.0, 1.0e-6, true, 50.0e-9)?,
                max_wall_seconds: t.opt_num("max_wall_seconds", 0.0, 1.0e6, true, 3600.0)?,
            }
        }
    };
    let device = match top.opt("device") {
        None => "cuda:0".to_string(),
        Some(v) => {
            let s = v.as_str().ok_or("request.device must be a string.")?;
            let ok = s == "cpu"
                || s.strip_prefix("cuda:")
                    .and_then(|n| n.parse::<u8>().ok())
                    .is_some();
            if !ok {
                return Err("request.device must be \"cuda:N\" or \"cpu\".".into());
            }
            s.to_string()
        }
    };
    Ok(Request {
        label,
        pitch_x,
        pitch_y,
        materials,
        parts,
        z_min,
        polarizations,
        reference_plane_z,
        frequencies_hz,
        mesh,
        time,
        device,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn sample() -> Value {
        json!({
            "schema": "metaclaw.harp-unit-cell/1",
            "cell": { "pitch_x_m": 0.0025, "pitch_y_m": 0.0025 },
            "materials": [
                { "id": "copper", "kind": "conductor", "conductivity_s_per_m": 5.8e7 },
                { "id": "pa12", "kind": "dielectric", "epsilon_r": 2.55, "loss_tangent": 0.0 }
            ],
            "parts": [
                { "id": "ground", "shape": "box", "material": "copper",
                  "center_m": [0, 0, 7.5e-6], "size_m": [0.0025, 0.0025, 1.5e-5] },
                { "id": "ring", "shape": "ring", "material": "copper", "center_m": [0, 0, 5.85e-4],
                  "outer_radius_m": 9e-4, "inner_radius_m": 5e-4, "height_m": 2e-5, "gap_width_m": 3e-4,
                  "rotation_z_deg": 45 }
            ],
            "z_min": "pec",
            "excitation": { "incidence_theta_deg": 0, "polarizations": ["x", "y"], "reference_plane_z_m": 0.002015 },
            "frequencies_hz": [5.7e10, 5.75e10],
            "mesh": { "cells_per_wavelength": 30, "min_cells_per_feature": 4 }
        })
    }

    #[test]
    fn contract_example_parses() {
        let r = parse(sample().to_string().as_bytes()).unwrap();
        assert_eq!(r.parts.len(), 2);
        assert_eq!(r.polarizations, vec![Polarization::X, Polarization::Y]);
        assert_eq!(r.z_min, ZMin::Pec);
        assert_eq!(r.mesh.cpml_cells, 20);
        assert_eq!(r.device, "cuda:0");
        assert!(matches!(r.parts[1].shape, Shape::Ring { gap, .. } if gap == 3e-4));
    }

    #[test]
    fn refusals_are_one_sentence() {
        type Edit = Box<dyn Fn(&mut Value)>;
        let cases: Vec<(Edit, &str)> = vec![
            (
                Box::new(|v| v["excitation"]["incidence_theta_deg"] = json!(30)),
                "normal incidence only",
            ),
            (
                Box::new(|v| v["parts"][0]["shape"] = json!("sphere")),
                "not supported",
            ),
            (
                Box::new(|v| v["parts"][0]["material"] = json!("gold")),
                "not a listed material",
            ),
            (
                Box::new(|v| v["frequencies_hz"] = json!([6e10, 5e10])),
                "not above",
            ),
            (Box::new(|v| v["frequencies_hz"] = json!([])), "1 to 64"),
            (Box::new(|v| v["z_min"] = json!("pml")), "z_min"),
            (Box::new(|v| v["extra"] = json!(1)), "unknown field"),
            (
                Box::new(|v| v["materials"][1]["epsilon_r"] = json!(0.5)),
                "outside",
            ),
        ];
        for (edit, needle) in cases {
            let mut v = sample();
            edit(&mut v);
            let e = parse(v.to_string().as_bytes()).unwrap_err();
            assert!(e.contains(needle), "{e}");
            assert!(e.ends_with('.'), "{e}");
        }
    }
}
