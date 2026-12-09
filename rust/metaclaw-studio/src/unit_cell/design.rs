//! Original UC-001 hollow-cube inputs, request, validation and geometry.
//! Inputs follow `python/simulation/templates/3d.html:270-277`, the posted mapping follows
//! `python/simulation/static/native-design-workflow.js:43-52`, and validation, geometry and
//! sampling follow `build_hollow_cube_unit_cell` (`python/simulation/simir/design_builders.py:111-157`).
//! Geometry and the requested frequency grid only; no RF quantity is derived here.
use crate::model::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const KIND: &str = "hollow_cube_unit_cell";
pub const C0: f64 = 299_792_458.0;
/// Builder default when the mapping omits `sweep_points` (design_builders.py:19).
pub const DEFAULT_SWEEP_POINTS: i64 = 21;
/// `maxlength` of `#ucMaterial`, counted in UTF-16 code units like the browser.
pub const MATERIAL_MAXLENGTH: usize = 64;
const TEXT_LIMIT: usize = 256;
const KEYS: [&str; 7] = [
    "edge_lambda",
    "eps_r",
    "frequency_ghz",
    "loss_tangent",
    "material_name",
    "pitch_lambda",
    "void_lambda",
];
const KEYS_ERROR: &str = "Unit cell requires: edge_lambda, eps_r, frequency_ghz, loss_tangent, material_name, pitch_lambda, void_lambda; optional sweep_points";

/// One original `/3d` input with its HTML constraints and source value.
#[derive(Debug)]
pub struct Field {
    pub key: &'static str,
    pub dom_id: &'static str,
    pub label: &'static str,
    /// Label `native-design-workflow.js` uses in its required-input message.
    pub error_label: &'static str,
    pub numeric: bool,
    pub min: &'static str,
    pub max: &'static str,
    pub step: &'static str,
    pub source_value: &'static str,
}
pub static FIELDS: [Field; 8] = [
    Field {
        key: "frequency_ghz",
        dom_id: "ucFrequency",
        label: "Frequency (GHz)",
        error_label: "Frequency",
        numeric: true,
        min: "1",
        max: "100",
        step: ".1",
        source_value: "77",
    },
    Field {
        key: "edge_lambda",
        dom_id: "ucEdge",
        label: "Outer edge / λ₀",
        error_label: "Outer edge",
        numeric: true,
        min: ".05",
        max: ".9",
        step: ".01",
        source_value: ".5",
    },
    Field {
        key: "void_lambda",
        dom_id: "ucVoid",
        label: "Void edge / λ₀",
        error_label: "Void edge",
        numeric: true,
        min: ".001",
        max: ".89",
        step: ".01",
        source_value: ".25",
    },
    Field {
        key: "pitch_lambda",
        dom_id: "ucPitch",
        label: "Period / λ₀",
        error_label: "Period",
        numeric: true,
        min: ".05",
        max: "2",
        step: ".01",
        source_value: ".6",
    },
    Field {
        key: "material_name",
        dom_id: "ucMaterial",
        label: "Material label",
        error_label: "Material name",
        numeric: false,
        min: "",
        max: "",
        step: "",
        source_value: "PLA",
    },
    Field {
        key: "eps_r",
        dom_id: "ucEr",
        label: "Declared εr",
        error_label: "Material permittivity",
        numeric: true,
        min: "1",
        max: "100",
        step: ".01",
        source_value: "2.55",
    },
    Field {
        key: "loss_tangent",
        dom_id: "ucLoss",
        label: "Declared loss tangent",
        error_label: "Material loss tangent",
        numeric: true,
        min: "0",
        max: "1",
        step: ".001",
        source_value: ".01",
    },
    Field {
        key: "sweep_points",
        dom_id: "ucSweepPoints",
        label: "Native sweep points",
        error_label: "Sweep points",
        numeric: true,
        min: "3",
        max: "101",
        step: "2",
        source_value: "21",
    },
];
pub fn field(key: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.key == key)
}

/// The chat example `useExample` applies before clicking Build (3d.html:1133-1143).
/// It leaves the sweep point count unchanged.
pub const EXAMPLE_TEXT: &str = "hollow cube at 77 GHz, edge lambda/2, PLA substrate, get S11";
pub const EXAMPLE_VALUES: [(&str, &str); 7] = [
    ("frequency_ghz", "77"),
    ("edge_lambda", "0.5"),
    ("void_lambda", "0.25"),
    ("pitch_lambda", "0.6"),
    ("material_name", "PLA"),
    ("eps_r", "2.55"),
    ("loss_tangent", "0.01"),
];

/// Raw input text exactly as typed; nothing is parsed until Build.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inputs {
    pub frequency_ghz: String,
    pub edge_lambda: String,
    pub void_lambda: String,
    pub pitch_lambda: String,
    pub material_name: String,
    pub eps_r: String,
    pub loss_tangent: String,
    pub sweep_points: String,
}
impl Default for Inputs {
    fn default() -> Self {
        let source = |i: usize| FIELDS[i].source_value.to_string();
        Self {
            frequency_ghz: source(0),
            edge_lambda: source(1),
            void_lambda: source(2),
            pitch_lambda: source(3),
            material_name: source(4),
            eps_r: source(5),
            loss_tangent: source(6),
            sweep_points: source(7),
        }
    }
}
impl Inputs {
    pub fn get(&self, key: &str) -> Option<&str> {
        let value = match key {
            "frequency_ghz" => &self.frequency_ghz,
            "edge_lambda" => &self.edge_lambda,
            "void_lambda" => &self.void_lambda,
            "pitch_lambda" => &self.pitch_lambda,
            "material_name" => &self.material_name,
            "eps_r" => &self.eps_r,
            "loss_tangent" => &self.loss_tangent,
            "sweep_points" => &self.sweep_points,
            _ => return None,
        };
        Some(value.as_str())
    }
    /// One browser `input` event. The material label keeps its HTML `maxlength`.
    pub fn set(&mut self, key: &str, raw: &str) -> Result<()> {
        let limit = if key == "material_name" {
            MATERIAL_MAXLENGTH
        } else {
            TEXT_LIMIT
        };
        if raw.encode_utf16().count() > limit {
            return Err(format!("{key} accepts at most {limit} characters"));
        }
        let slot = match key {
            "frequency_ghz" => &mut self.frequency_ghz,
            "edge_lambda" => &mut self.edge_lambda,
            "void_lambda" => &mut self.void_lambda,
            "pitch_lambda" => &mut self.pitch_lambda,
            "material_name" => &mut self.material_name,
            "eps_r" => &mut self.eps_r,
            "loss_tangent" => &mut self.loss_tangent,
            "sweep_points" => &mut self.sweep_points,
            _ => return Err("Unknown unit-cell property".into()),
        };
        *slot = raw.to_string();
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        for f in &FIELDS {
            let limit = if f.numeric {
                TEXT_LIMIT
            } else {
                MATERIAL_MAXLENGTH
            };
            if self.get(f.key).is_none_or(|s| s.encode_utf16().count() > limit) {
                return Err("Saved unit-cell inputs exceed their input limits".into());
            }
        }
        Ok(())
    }
}

/// `String.prototype.trim` (ECMAScript WhiteSpace and LineTerminator code points).
pub fn js_trim(s: &str) -> &str {
    s.trim_matches(|c: char| {
        matches!(
            c,
            '\u{9}'..='\u{d}'
                | ' '
                | '\u{a0}'
                | '\u{1680}'
                | '\u{2000}'..='\u{200a}'
                | '\u{2028}'
                | '\u{2029}'
                | '\u{202f}'
                | '\u{205f}'
                | '\u{3000}'
                | '\u{feff}'
        )
    })
}

/// `Number(text)` for a string: decimal literals, `Infinity` and 0x/0o/0b integers.
pub fn js_number(raw: &str) -> f64 {
    let s = js_trim(raw);
    if s.is_empty() {
        return 0.;
    }
    let radix = |digits: &str, base: u32| {
        if digits.is_empty() {
            return f64::NAN;
        }
        let mut value = 0f64;
        for c in digits.chars() {
            match c.to_digit(base) {
                Some(d) => value = value * f64::from(base) + f64::from(d),
                None => return f64::NAN,
            }
        }
        value
    };
    match s.get(..2).map(str::to_ascii_lowercase).as_deref() {
        Some("0x") => return radix(&s[2..], 16),
        Some("0o") => return radix(&s[2..], 8),
        Some("0b") => return radix(&s[2..], 2),
        _ => {}
    }
    let unsigned = s.strip_prefix(|c: char| c == '+' || c == '-').unwrap_or(s);
    if unsigned == "Infinity" {
        return if s.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if !unsigned
        .bytes()
        .all(|b| b.is_ascii_digit() || b".eE+-".contains(&b))
    {
        return f64::NAN;
    }
    s.parse::<f64>().unwrap_or(f64::NAN)
}

/// The number token `MetaClawYaml.serialize` writes for a JavaScript number
/// (yaml-data.js:287-291): safe integers stay integers, `-0` stays a float.
pub fn js_value(x: f64) -> Value {
    if x == 0. && x.is_sign_negative() {
        return json!(-0.0);
    }
    if x.fract() == 0. && x.abs() <= 9_007_199_254_740_991. {
        return json!(x as i64);
    }
    json!(x)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputError {
    pub key: &'static str,
    pub message: String,
}
/// The exact mapping the original panel posts; the first failing input is reported.
pub fn request_body(inputs: &Inputs) -> std::result::Result<Value, InputError> {
    let mut body = Map::new();
    for f in &FIELDS {
        let raw = js_trim(inputs.get(f.key).unwrap_or(""));
        if raw.is_empty() || (f.numeric && !js_number(raw).is_finite()) {
            return Err(InputError {
                key: f.key,
                message: format!(
                    "{} is required{}. Correct the highlighted input.",
                    f.error_label,
                    if f.numeric {
                        " and must be a finite number"
                    } else {
                        ""
                    }
                ),
            });
        }
        let value = if f.numeric {
            js_value(js_number(raw))
        } else {
            Value::String(raw.into())
        };
        body.insert(f.key.into(), value);
    }
    Ok(Value::Object(body))
}

fn number(v: &Value, name: &str, low: f64, high: f64, bounds: &str) -> Result<f64> {
    match v.as_f64() {
        Some(x) if low <= x && x <= high && x.is_finite() => Ok(x),
        _ => Err(format!("{name} must be a finite number in [{bounds}]")),
    }
}
pub fn sweep_points(v: &Value) -> Result<i64> {
    match v.as_i64() {
        Some(n) if (3..=101).contains(&n) && n % 2 == 1 => Ok(n),
        _ => Err(
            "sweep_points must be an odd integer from 3 to 101 (including the center frequency)"
                .into(),
        ),
    }
}
/// `material_name must be 1–64 printable characters` (code points, as Python `len`).
pub fn material_label(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|n| {
            !n.trim().is_empty() && n.chars().count() <= 64 && !n.chars().any(|c| (c as u32) < 32)
        })
        .ok_or_else(|| "material_name must be 1–64 printable characters".to_string())
}

/// A request the original builder accepts, with its exact derived millimetre geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Design {
    /// `cfg = {**request, "sweep_points": points}` as echoed by the backend.
    pub request: Value,
    pub frequency_ghz: f64,
    /// The request label as `geometry_ir` records it (unstripped).
    pub material: String,
    pub eps_r: f64,
    pub loss_tangent: f64,
    pub points: i64,
    pub wavelength_mm: f64,
    pub edge_mm: f64,
    pub void_mm: f64,
    pub wall_mm: f64,
    pub pitch_mm: f64,
}
/// Validation in the builder's order with its messages (design_builders.py:117-131).
pub fn admit_request(request: &Value) -> Result<Design> {
    let m = request
        .as_object()
        .filter(|m| {
            KEYS.iter().all(|k| m.contains_key(*k))
                && m.keys()
                    .all(|k| KEYS.contains(&k.as_str()) || k == "sweep_points")
        })
        .ok_or(KEYS_ERROR)?;
    let points = match m.get("sweep_points") {
        Some(v) => sweep_points(v)?,
        None => DEFAULT_SWEEP_POINTS,
    };
    let f = number(&m["frequency_ghz"], "frequency_ghz", 1., 100., "1, 100")?;
    let edge = number(&m["edge_lambda"], "edge_lambda", 0.05, 0.9, "0.05, 0.9")?;
    let void = number(&m["void_lambda"], "void_lambda", 0.001, 0.89, "0.001, 0.89")?;
    let pitch = number(&m["pitch_lambda"], "pitch_lambda", 0.05, 2., "0.05, 2")?;
    if void >= edge || pitch < edge {
        return Err("Require 0 < void_lambda < edge_lambda <= pitch_lambda".into());
    }
    let eps_r = number(&m["eps_r"], "eps_r", 1., 100., "1, 100")?;
    let loss_tangent = number(&m["loss_tangent"], "loss_tangent", 0., 1., "0, 1")?;
    let material = material_label(&m["material_name"])?.to_string();
    let mut cfg = m.clone();
    cfg.insert("sweep_points".into(), json!(points));
    let wavelength_mm = C0 / (f * 1e9) * 1000.;
    let (edge_mm, void_mm, pitch_mm) = (edge * wavelength_mm, void * wavelength_mm, pitch * wavelength_mm);
    Ok(Design {
        request: Value::Object(cfg),
        frequency_ghz: f,
        material,
        eps_r,
        loss_tangent,
        points,
        wavelength_mm,
        edge_mm,
        void_mm,
        wall_mm: (edge_mm - void_mm) / 2.,
        pitch_mm,
    })
}
pub type Slab = ([f64; 3], [f64; 3]);
impl Design {
    pub fn from_inputs(inputs: &Inputs) -> Result<Self> {
        let body = request_body(inputs).map_err(|e| e.message)?;
        admit_request(&body)
    }
    /// Six disjoint slabs exactly partition the outer cube minus the centered void.
    pub fn slabs(&self) -> [Slab; 6] {
        let (a, v, w) = (self.edge_mm, self.void_mm, self.wall_mm);
        [
            ([0., 0., w / 2.], [a, a, w]),
            ([0., 0., a - w / 2.], [a, a, w]),
            ([-(a + v) / 4., 0., a / 2.], [w, a, v]),
            ([(a + v) / 4., 0., a / 2.], [w, a, v]),
            ([0., -(a + v) / 4., a / 2.], [v, w, v]),
            ([0., (a + v) / 4., a / 2.], [v, w, v]),
        ]
    }
    pub fn port_offset_mm(&self) -> f64 {
        self.wavelength_mm / 4.
    }
    pub fn dimensions(&self) -> Value {
        json!({"units": "mm", "wavelength_mm": self.wavelength_mm, "edge_mm": self.edge_mm,
            "void_mm": self.void_mm, "wall_mm": self.wall_mm, "pitch_mm": self.pitch_mm,
            "port_offset_mm": self.port_offset_mm()})
    }
    /// The `geometry_ir` operations the builder returns for the 3D viewport.
    pub fn geometry_ir(&self) -> Value {
        // Literal zero coordinates are Python integers in the builder's lists.
        let coord = |x: f64| if x == 0. { json!(0) } else { json!(x) };
        let mut ops: Vec<Value> = self
            .slabs()
            .iter()
            .enumerate()
            .map(|(i, (center, size))| {
                json!({"op": "box", "name": format!("wall_{i}"), "center": center.map(coord),
                    "size": size, "material": self.material, "eps_r": self.eps_r})
            })
            .collect();
        ops.push(json!({"op": "ground_plane", "z": 0, "size": [self.pitch_mm, self.pitch_mm],
            "material": "PEC", "thickness": 0}));
        Value::Array(ops)
    }
    pub fn sampling(&self) -> Value {
        json!({"kind": "Discrete", "points": self.points, "start_ghz": 0.9 * self.frequency_ghz,
            "stop_ghz": 1.1 * self.frequency_ghz})
    }
    /// The discrete grid `native_s11_evidence` requires (design_workflows.py:101-105).
    pub fn frequencies_hz(&self) -> Vec<f64> {
        let (start, stop) = (0.9 * self.frequency_ghz * 1e9, 1.1 * self.frequency_ghz * 1e9);
        let n = usize::try_from(self.points).unwrap_or(0).max(2);
        (0..n)
            .map(|i| start + (stop - start) * i as f64 / (n - 1) as f64)
            .collect()
    }
}
