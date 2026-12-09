//! Strict parser for `metaclaw.harp-periodic-cell-request/1`.
//!
//! Every object refuses unknown fields, every number must be finite and in
//! range, and integers must be JSON integers. Messages name the offending path.
use serde_json::{Map, Value};

/// Request schema identifier.
pub const REQUEST_SCHEMA: &str = "metaclaw.harp-periodic-cell-request/1";

/// Smallest admitted `source.delay_s` in units of `source.sigma_s`.
pub const MIN_DELAY_SIGMAS: f64 = 4.0;

/// Polarisation of the driving current sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    /// Ex drive; co-polar pair (Ex, Hy).
    X,
    /// Ey drive; co-polar pair (Ey, Hx).
    Y,
}

impl Polarization {
    /// Request spelling.
    pub fn name(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
        }
    }
}

/// Validated request. Units are SI.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub label: Option<String>,
    pub frequencies_hz: Vec<f64>,
    pub pitch_x_m: f64,
    pub pitch_y_m: f64,
    pub cells_x: usize,
    pub cells_y: usize,
    pub heights_m: Vec<f64>,
    pub epsilon_r: f64,
    pub loss_tangent: f64,
    pub loss_reference_hz: f64,
    pub per_pitch_x: usize,
    pub per_pitch_y: usize,
    pub dz_m: f64,
    pub air_below_m: f64,
    pub air_above_m: f64,
    pub cpml_cells: usize,
    pub polarization: Polarization,
    pub sigma_s: f64,
    pub delay_s: f64,
    pub carrier_hz: f64,
    pub cfl: f64,
    pub min_time_s: f64,
    pub max_time_s: f64,
    pub decay_threshold: f64,
    pub check_interval_steps: usize,
    pub exit_clearance_m: f64,
    pub reflection_clearance_m: f64,
    pub exit_height_m: Option<f64>,
    pub max_order_x: usize,
    pub max_order_y: usize,
    pub volume_loss: bool,
    pub write_exit_plane: bool,
    pub write_volume_fields: bool,
    pub threads: usize,
    pub max_yee_cells: u64,
    pub max_wall_seconds: f64,
}

struct Obj<'a> {
    path: String,
    map: &'a Map<String, Value>,
}

impl<'a> Obj<'a> {
    fn new(path: &str, value: &'a Value, allowed: &[&str]) -> Result<Self, String> {
        let map = value
            .as_object()
            .ok_or_else(|| format!("{path}: expected an object"))?;
        for key in map.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!("{path}: unknown field `{key}`"));
            }
        }
        Ok(Self {
            path: path.to_string(),
            map,
        })
    }

    fn at(&self, key: &str) -> String {
        if self.path.is_empty() {
            key.to_string()
        } else {
            format!("{}.{key}", self.path)
        }
    }

    fn get(&self, key: &str) -> Result<&'a Value, String> {
        self.map
            .get(key)
            .ok_or_else(|| format!("{}: missing required field", self.at(key)))
    }

    fn opt(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key)
    }

    fn obj(&self, key: &str, allowed: &[&str]) -> Result<Obj<'a>, String> {
        Obj::new(&self.at(key), self.get(key)?, allowed)
    }

    fn num(&self, key: &str, lo: f64, hi: f64, lo_open: bool) -> Result<f64, String> {
        number(&self.at(key), self.get(key)?, lo, hi, lo_open)
    }

    fn int(&self, key: &str, lo: u64, hi: u64) -> Result<u64, String> {
        integer(&self.at(key), self.get(key)?, lo, hi)
    }

    fn boolean(&self, key: &str) -> Result<bool, String> {
        self.get(key)?
            .as_bool()
            .ok_or_else(|| format!("{}: expected a boolean", self.at(key)))
    }
}

fn number(path: &str, value: &Value, lo: f64, hi: f64, lo_open: bool) -> Result<f64, String> {
    let x = value
        .as_f64()
        .filter(|_| value.is_number())
        .ok_or_else(|| format!("{path}: expected a number"))?;
    if !x.is_finite() {
        return Err(format!("{path}: non-finite number"));
    }
    let below = if lo_open { x <= lo } else { x < lo };
    if below || x > hi {
        let open = if lo_open { "(" } else { "[" };
        return Err(format!("{path}: {x:e} outside {open}{lo:e}, {hi:e}]"));
    }
    Ok(x)
}

fn integer(path: &str, value: &Value, lo: u64, hi: u64) -> Result<u64, String> {
    let x = value
        .as_u64()
        .ok_or_else(|| format!("{path}: expected a non-negative integer"))?;
    if x < lo || x > hi {
        return Err(format!("{path}: {x} outside [{lo}, {hi}]"));
    }
    Ok(x)
}

/// Parse and validate request bytes. Geometry feasibility (plane spacing,
/// cell budget, source spectrum) is checked by [`super::layout::Layout::new`].
pub fn parse_request(bytes: &[u8]) -> Result<Request, String> {
    let value: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("request is not valid JSON: {e}"))?;
    let top = Obj::new(
        "",
        &value,
        &[
            "schema",
            "label",
            "frequencies_hz",
            "lattice",
            "heights_m",
            "material",
            "mesh",
            "domain",
            "source",
            "time",
            "observation",
            "threads",
            "limits",
        ],
    )
    .map_err(|e| format!("request{e}"))?;
    match top.get("schema")?.as_str() {
        Some(REQUEST_SCHEMA) => {}
        _ => return Err(format!("schema: expected \"{REQUEST_SCHEMA}\"")),
    }
    let label = match top.opt("label") {
        None => None,
        Some(v) => {
            let s = v.as_str().ok_or("label: expected a string")?;
            if s.chars().count() > 120 {
                return Err("label: longer than 120 characters".into());
            }
            Some(s.to_string())
        }
    };
    let freqs = top
        .get("frequencies_hz")?
        .as_array()
        .ok_or("frequencies_hz: expected an array")?;
    if freqs.is_empty() || freqs.len() > 16 {
        return Err(format!(
            "frequencies_hz: {} entries, expected 1 to 16",
            freqs.len()
        ));
    }
    let mut frequencies_hz = Vec::with_capacity(freqs.len());
    for (n, f) in freqs.iter().enumerate() {
        let x = number(&format!("frequencies_hz[{n}]"), f, 0.0, 1.0e13, true)?;
        if frequencies_hz.last().is_some_and(|&p| x <= p) {
            return Err(format!("frequencies_hz[{n}]: not strictly increasing"));
        }
        frequencies_hz.push(x);
    }

    let lattice = top.obj("lattice", &["pitch_x_m", "pitch_y_m", "cells_x", "cells_y"])?;
    let pitch_x_m = lattice.num("pitch_x_m", 0.0, 1.0, true)?;
    let pitch_y_m = lattice.num("pitch_y_m", 0.0, 1.0, true)?;
    let cells_x = lattice.int("cells_x", 1, 1 << 24)? as usize;
    let cells_y = lattice.int("cells_y", 1, 1 << 24)? as usize;
    let count = cells_x
        .checked_mul(cells_y)
        .filter(|&c| c <= 1 << 26)
        .ok_or("lattice: cells_x*cells_y too large")?;

    let hs = top
        .get("heights_m")?
        .as_array()
        .ok_or("heights_m: expected an array")?;
    if hs.len() != count {
        return Err(format!(
            "heights_m: {} entries, expected cells_x*cells_y = {count}",
            hs.len()
        ));
    }
    let mut heights_m = Vec::with_capacity(count);
    for (n, h) in hs.iter().enumerate() {
        heights_m.push(number(&format!("heights_m[{n}]"), h, 0.0, 0.05, false)?);
    }

    let material = top.obj(
        "material",
        &["epsilon_r", "loss_tangent", "loss_reference_hz"],
    )?;
    let epsilon_r = material.num("epsilon_r", 1.0, 1.0e3, false)?;
    let loss_tangent = material.num("loss_tangent", 0.0, 10.0, false)?;
    let loss_reference_hz = material.num("loss_reference_hz", 0.0, 1.0e13, true)?;

    let mesh = top.obj("mesh", &["per_pitch_x", "per_pitch_y", "dz_m"])?;
    let per_pitch_x = mesh.int("per_pitch_x", 1, 65536)? as usize;
    let per_pitch_y = mesh.int("per_pitch_y", 1, 65536)? as usize;
    let dz_m = mesh.num("dz_m", 0.0, 0.01, true)?;

    let domain = top.obj("domain", &["air_below_m", "air_above_m", "cpml_cells"])?;
    let air_below_m = domain.num("air_below_m", 0.0, 1.0, true)?;
    let air_above_m = domain.num("air_above_m", 0.0, 1.0, true)?;
    let cpml_cells = domain.int("cpml_cells", 4, 1000)? as usize;

    let source = top.obj(
        "source",
        &["polarization", "sigma_s", "delay_s", "carrier_hz"],
    )?;
    let polarization = match source.get("polarization")?.as_str() {
        Some("x") => Polarization::X,
        Some("y") => Polarization::Y,
        _ => return Err("source.polarization: expected \"x\" or \"y\"".into()),
    };
    let sigma_s = source.num("sigma_s", 0.0, 1.0e-6, true)?;
    let delay_s = source.num("delay_s", 0.0, 1.0e-5, false)?;
    let carrier_hz = source.num("carrier_hz", 0.0, 1.0e13, false)?;
    // A smooth turn-on keeps the field band-limited, which the decimated
    // volume DFT relies on: at 4 sigma the envelope starts at exp(-8) = 3.4e-4.
    let min_delay = MIN_DELAY_SIGMAS * sigma_s;
    if delay_s < min_delay {
        return Err(format!(
            "source.delay_s: {delay_s:e} s is less than {MIN_DELAY_SIGMAS} * source.sigma_s = {min_delay:e} s; the source must turn on smoothly (delay_s >= 4*sigma_s)"
        ));
    }

    let time = top.obj(
        "time",
        &[
            "cfl",
            "min_time_s",
            "max_time_s",
            "decay_threshold",
            "check_interval_steps",
        ],
    )?;
    let cfl = time.num("cfl", 0.0, 0.999, true)?;
    let min_time_s = time.num("min_time_s", 0.0, 1.0e-3, false)?;
    let max_time_s = time.num("max_time_s", 0.0, 1.0e-3, true)?;
    if min_time_s > max_time_s {
        return Err("time.min_time_s: exceeds time.max_time_s".into());
    }
    let decay_threshold = time.num("decay_threshold", 0.0, 1.0, true)?;
    let check_interval_steps = time.int("check_interval_steps", 1, 1 << 30)? as usize;

    let observation = top.obj(
        "observation",
        &[
            "exit_clearance_m",
            "reflection_clearance_m",
            "exit_height_m",
            "max_order_x",
            "max_order_y",
            "volume_loss",
            "write_exit_plane",
            "write_volume_fields",
        ],
    )?;
    let exit_clearance_m = observation.num("exit_clearance_m", 0.0, 1.0, false)?;
    let reflection_clearance_m = observation.num("reflection_clearance_m", 0.0, 1.0, false)?;
    let exit_height_m = match observation.opt("exit_height_m") {
        None => None,
        Some(v) => Some(number("observation.exit_height_m", v, 0.0, 1.0, true)?),
    };
    let max_order_x = observation.int("max_order_x", 0, 256)? as usize;
    let max_order_y = observation.int("max_order_y", 0, 256)? as usize;
    let volume_loss = observation.boolean("volume_loss")?;
    let write_exit_plane = observation.boolean("write_exit_plane")?;
    let write_volume_fields = match observation.opt("write_volume_fields") {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or("observation.write_volume_fields: expected a boolean")?,
    };

    let threads = match top.opt("threads") {
        None => std::thread::available_parallelism().map_or(1, |n| n.get()),
        Some(v) => integer("threads", v, 1, 4096)? as usize,
    };
    let limits = top.obj("limits", &["max_yee_cells", "max_wall_seconds"])?;
    let max_yee_cells = limits.int("max_yee_cells", 1, u64::MAX)?;
    let max_wall_seconds = limits.num("max_wall_seconds", 0.0, 1.0e9, true)?;

    Ok(Request {
        label,
        frequencies_hz,
        pitch_x_m,
        pitch_y_m,
        cells_x,
        cells_y,
        heights_m,
        epsilon_r,
        loss_tangent,
        loss_reference_hz,
        per_pitch_x,
        per_pitch_y,
        dz_m,
        air_below_m,
        air_above_m,
        cpml_cells,
        polarization,
        sigma_s,
        delay_s,
        carrier_hz,
        cfl,
        min_time_s,
        max_time_s,
        decay_threshold,
        check_interval_steps,
        exit_clearance_m,
        reflection_clearance_m,
        exit_height_m,
        max_order_x,
        max_order_y,
        volume_loss,
        write_exit_plane,
        write_volume_fields,
        threads,
        max_yee_cells,
        max_wall_seconds,
    })
}
