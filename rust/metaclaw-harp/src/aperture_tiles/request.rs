//! Strict parser for `metaclaw.harp-aperture-tiles-request/1` and writer of
//! `metaclaw.harp-aperture-tiles-result/1`.
//!
//! Every object refuses unknown fields; numbers must be finite and in range.
//! Binary inputs are little-endian binary64 files beside the request:
//! heights (one per cell, row `iy` after row `iy - 1`) and targets (four per
//! cell: `sx`, `sy`, `phase_rad`, `weight`).
use super::field::{Incident, Polarization, TargetCell};
use super::grid::ZLayout;
use super::material::Material;
use super::plan::{Aperture, AxisTiling, PassResult, PassSetup, RunStats, Tiling};
use super::signal::Pulse;
use super::tile::{AxisGlobal, MeshSpec};
use rustfft::num_complex::Complex64;
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

pub const REQUEST_SCHEMA: &str = "metaclaw.harp-aperture-tiles-request/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-aperture-tiles-result/1";
/// Largest accepted request file.
pub const MAX_REQUEST_BYTES: u64 = 64 * 1024 * 1024;

/// A parsed request.
#[derive(Clone, Debug)]
pub struct Parsed {
    pub label: Option<String>,
    pub setup: PassSetup,
    /// Selected tiles (`None`: all).
    pub tiles: Option<Vec<usize>>,
    /// `"cpu"` or `"cuda:N"`.
    pub device: String,
    pub threads: usize,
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
        if let Some(key) = map.keys().find(|k| !allowed.contains(&k.as_str())) {
            return Err(format!("{path}: unknown field `{key}`"));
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
        self.map.get(key).filter(|v| !v.is_null())
    }

    fn obj(&self, key: &str, allowed: &[&str]) -> Result<Obj<'a>, String> {
        Obj::new(&self.at(key), self.get(key)?, allowed)
    }

    fn num(&self, key: &str, lo: f64, hi: f64) -> Result<f64, String> {
        number(&self.at(key), self.get(key)?, lo, hi)
    }

    fn num_or(&self, key: &str, lo: f64, hi: f64, default: f64) -> Result<f64, String> {
        match self.opt(key) {
            Some(v) => number(&self.at(key), v, lo, hi),
            None => Ok(default),
        }
    }

    fn int(&self, key: &str, lo: u64, hi: u64) -> Result<usize, String> {
        integer(&self.at(key), self.get(key)?, lo, hi)
    }

    fn int_or(&self, key: &str, lo: u64, hi: u64, default: usize) -> Result<usize, String> {
        match self.opt(key) {
            Some(v) => integer(&self.at(key), v, lo, hi),
            None => Ok(default),
        }
    }

    fn flag_or(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.opt(key) {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("{}: expected a boolean", self.at(key))),
            None => Ok(default),
        }
    }

    fn text(&self, key: &str) -> Result<&'a str, String> {
        self.get(key)?
            .as_str()
            .ok_or_else(|| format!("{}: expected a string", self.at(key)))
    }
}

fn number(path: &str, value: &Value, lo: f64, hi: f64) -> Result<f64, String> {
    let x = value
        .as_f64()
        .filter(|_| value.is_number())
        .ok_or_else(|| format!("{path}: expected a number"))?;
    if !x.is_finite() || x < lo || x > hi {
        return Err(format!("{path}: {x:e} is outside [{lo:e}, {hi:e}]"));
    }
    Ok(x)
}

fn integer(path: &str, value: &Value, lo: u64, hi: u64) -> Result<usize, String> {
    let x = value
        .as_u64()
        .ok_or_else(|| format!("{path}: expected a non-negative integer"))?;
    if x < lo || x > hi {
        return Err(format!("{path}: {x} is outside [{lo}, {hi}]"));
    }
    usize::try_from(x).map_err(|_| format!("{path}: beyond this platform's index range"))
}

fn read_f64(path: &Path, what: &str, count: usize) -> Result<Vec<f64>, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("{what}: cannot read {}: {e}", path.display()))?;
    if bytes.len() != count * 8 {
        return Err(format!(
            "{what}: {} holds {} bytes, expected {} ({} binary64 values)",
            path.display(),
            bytes.len(),
            count * 8,
            count
        ));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect())
}

fn file_in(base: &Path, what: &str, name: &str) -> Result<PathBuf, String> {
    let path = Path::new(name);
    if name.is_empty() || path.is_absolute() || name.contains("..") {
        return Err(format!(
            "{what}: `{name}` must be a relative path beside the request"
        ));
    }
    Ok(base.join(path))
}

fn polarization(path: &str, value: &Value) -> Result<Polarization, String> {
    match value.as_str() {
        Some("x") => Ok(Polarization::X),
        Some("y") => Ok(Polarization::Y),
        _ => Err(format!("{path}: expected \"x\" or \"y\"")),
    }
}

/// Parse a request whose binary inputs live in `base`.
pub fn parse(bytes: &[u8], base: &Path) -> Result<Parsed, String> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("request: invalid JSON: {e}"))?;
    let r = Obj::new(
        "",
        &root,
        &[
            "schema",
            "label",
            "frequency_hz",
            "material",
            "lattice",
            "heights",
            "targets",
            "mesh",
            "domain",
            "source",
            "pulse",
            "time",
            "tiling",
            "tiles",
            "adjoint",
            "gather_stride",
            "device",
            "threads",
        ],
    )?;
    if r.text("schema")? != REQUEST_SCHEMA {
        return Err(format!("schema: expected `{REQUEST_SCHEMA}`"));
    }
    let label = match r.opt("label") {
        Some(v) => Some(
            v.as_str()
                .filter(|s| s.len() <= 200)
                .ok_or("label: expected a string of at most 200 bytes")?
                .to_string(),
        ),
        None => None,
    };
    let frequency_hz = r.num("frequency_hz", 1.0e6, 1.0e13)?;
    let m = r.obj("material", &["epsilon_r", "loss_tangent"])?;
    let material = Material::new(
        m.num("epsilon_r", 1.0, 100.0)?,
        m.num("loss_tangent", 0.0, 1.0)?,
    )?;

    let l = r.obj(
        "lattice",
        &["pitch_m", "cells_x", "cells_y", "periodic_x", "periodic_y"],
    )?;
    let (cells_x, cells_y) = (l.int("cells_x", 1, 1 << 20)?, l.int("cells_y", 1, 1 << 20)?);
    let cells = cells_x
        .checked_mul(cells_y)
        .filter(|n| *n <= 1 << 28)
        .ok_or("lattice: more than 2^28 cells")?;
    let pitch_m = l.num("pitch_m", 1.0e-9, 1.0)?;

    let h = r.obj("heights", &["file", "values_m", "uniform_m"])?;
    let heights_m = match (h.opt("file"), h.opt("values_m"), h.opt("uniform_m")) {
        (Some(_), None, None) => read_f64(
            &file_in(base, "heights.file", h.text("file")?)?,
            "heights.file",
            cells,
        )?,
        (None, Some(values), None) => {
            let list = values
                .as_array()
                .ok_or("heights.values_m: expected an array")?;
            if list.len() != cells {
                return Err(format!(
                    "heights.values_m: {} values, expected {cells}",
                    list.len()
                ));
            }
            list.iter()
                .enumerate()
                .map(|(n, v)| number(&format!("heights.values_m[{n}]"), v, 0.0, 1.0))
                .collect::<Result<_, _>>()?
        }
        (None, None, Some(_)) => vec![h.num("uniform_m", 0.0, 1.0)?; cells],
        _ => return Err("heights: give exactly one of file, values_m, uniform_m".into()),
    };

    let t = r.obj("targets", &["file", "uniform"])?;
    let targets = match (t.opt("file"), t.opt("uniform")) {
        (Some(_), None) => read_f64(
            &file_in(base, "targets.file", t.text("file")?)?,
            "targets.file",
            4 * cells,
        )?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| TargetCell {
            sx: v[0],
            sy: v[1],
            phase_rad: v[2],
            weight: v[3],
        })
        .collect(),
        (None, Some(_)) => {
            let u = t.obj("uniform", &["sx", "sy", "phase_rad", "weight"])?;
            vec![
                TargetCell {
                    sx: u.num_or("sx", -1.0, 1.0, 0.0)?,
                    sy: u.num_or("sy", -1.0, 1.0, 0.0)?,
                    phase_rad: u.num_or("phase_rad", -1.0e6, 1.0e6, 0.0)?,
                    weight: u.num_or("weight", -1.0e12, 1.0e12, 1.0)?,
                };
                cells
            ]
        }
        _ => return Err("targets: give exactly one of file, uniform".into()),
    };
    let aperture = Aperture {
        x: AxisGlobal {
            cells: cells_x,
            periodic: l.flag_or("periodic_x", false)?,
        },
        y: AxisGlobal {
            cells: cells_y,
            periodic: l.flag_or("periodic_y", false)?,
        },
        pitch_m,
        heights_m,
        targets,
    };
    aperture.admit()?;

    let me = r.obj("mesh", &["per_pitch_x", "per_pitch_y", "dz_m"])?;
    let ti = r.obj("time", &["cfl", "max_time_s", "stop"])?;
    let mesh = MeshSpec {
        pitch_m,
        per_pitch_x: me.int("per_pitch_x", 1, 4096)?,
        per_pitch_y: me.int("per_pitch_y", 1, 4096)?,
        dz_m: me.num("dz_m", 1.0e-12, 1.0)?,
        cfl: ti.num_or("cfl", 1.0e-3, 1.0, 0.9)?,
    };
    let d = r.obj(
        "domain",
        &[
            "air_below_m",
            "structure_height_m",
            "exit_height_m",
            "air_above_exit_m",
            "cpml_cells_z",
        ],
    )?;
    let z = ZLayout::new(
        mesh.dz_m,
        d.num("air_below_m", 0.0, 1.0)?,
        d.num("structure_height_m", 0.0, 1.0)?,
        d.num("exit_height_m", 0.0, 1.0)?,
        d.num("air_above_exit_m", 0.0, 1.0)?,
        d.int("cpml_cells_z", 4, 4096)?,
    )?;

    let s = r.obj(
        "source",
        &["kind", "sx", "sy", "position_m", "polarizations"],
    )?;
    let incident = match s.text("kind")? {
        "plane_wave" => Incident::PlaneWave {
            sx: s.num_or("sx", -1.0, 1.0, 0.0)?,
            sy: s.num_or("sy", -1.0, 1.0, 0.0)?,
        },
        "point" => {
            let list = s
                .get("position_m")?
                .as_array()
                .filter(|a| a.len() == 3)
                .ok_or("source.position_m: expected three numbers")?;
            let mut position_m = [0.0; 3];
            for (n, v) in list.iter().enumerate() {
                position_m[n] = number(&format!("source.position_m[{n}]"), v, -1.0e6, 1.0e6)?;
            }
            Incident::Point { position_m }
        }
        _ => return Err("source.kind: expected \"plane_wave\" or \"point\"".into()),
    };
    incident.admit()?;
    let polarizations = s
        .get("polarizations")?
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 2)
        .ok_or("source.polarizations: expected one or two entries")?
        .iter()
        .enumerate()
        .map(|(n, v)| polarization(&format!("source.polarizations[{n}]"), v))
        .collect::<Result<Vec<_>, _>>()?;
    if polarizations.len() == 2 && polarizations[0] == polarizations[1] {
        return Err("source.polarizations: duplicate entry".into());
    }

    let p = r.obj("pulse", &["sigma_s", "delay_s", "carrier_hz", "phase_rad"])?;
    let pulse = Pulse {
        carrier_hz: p.num_or("carrier_hz", 1.0e6, 1.0e13, frequency_hz)?,
        sigma_s: p.num("sigma_s", 1.0e-15, 1.0e-3)?,
        delay_s: p.num("delay_s", 1.0e-15, 1.0e-3)?,
        phase_rad: p.num_or("phase_rad", -10.0, 10.0, 0.0)?,
    };
    pulse.admit(frequency_hz)?;
    let max_time_s = ti.num("max_time_s", 1.0e-15, 1.0e-3)?;
    let stop = match ti.opt("stop") {
        Some(v) => {
            let o = Obj::new(
                "time.stop",
                v,
                &["min_time_s", "check_interval_steps", "decay_threshold"],
            )?;
            Some((
                o.num("min_time_s", 0.0, max_time_s)?,
                o.int("check_interval_steps", 1, 1 << 30)?,
                o.num("decay_threshold", 1.0e-30, 0.5)?,
            ))
        }
        None => None,
    };

    let g = r.obj(
        "tiling",
        &[
            "core_cells_x",
            "core_cells_y",
            "absorbing_x",
            "absorbing_y",
            "margin_cells",
            "taper_cells",
            "pml_cells",
        ],
    )?;
    let tiling = Tiling {
        x: AxisTiling {
            core_cells: g.int("core_cells_x", 1, 1 << 20)?,
            absorbing: g.flag_or("absorbing_x", true)?,
        },
        y: AxisTiling {
            core_cells: g.int("core_cells_y", 1, 1 << 20)?,
            absorbing: g.flag_or("absorbing_y", true)?,
        },
        margin_cells: g.int("margin_cells", 0, 1 << 16)?,
        taper_cells: g.int("taper_cells", 0, 1 << 16)?,
        pml_cells: g.int("pml_cells", 0, 1 << 12)?,
    };
    let tiles = match r.opt("tiles") {
        Some(v) => Some(
            v.as_array()
                .filter(|a| !a.is_empty())
                .ok_or("tiles: expected a non-empty array or null")?
                .iter()
                .enumerate()
                .map(|(n, v)| integer(&format!("tiles[{n}]"), v, 0, 1 << 40))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        None => None,
    };
    let device = match r.opt("device") {
        Some(v) => v.as_str().ok_or("device: expected a string")?.to_string(),
        None => "cuda:0".to_string(),
    };
    if device != "cpu"
        && device
            .strip_prefix("cuda:")
            .and_then(|n| n.parse::<u8>().ok())
            .is_none()
    {
        return Err("device: expected \"cpu\" or \"cuda:N\"".into());
    }
    let setup = PassSetup {
        aperture,
        material,
        frequency_hz,
        mesh,
        z,
        incident,
        polarizations,
        pulse,
        max_time_s,
        stop,
        tiling,
        adjoint: r.flag_or("adjoint", false)?,
        gather_stride: r.int_or("gather_stride", 0, 1 << 20, 0)?,
    };
    // Tiling errors are refusals too.
    super::plan::tiles(&setup)?;
    Ok(Parsed {
        label,
        setup,
        tiles,
        device,
        threads: r.int_or("threads", 1, 4096, 1)?,
    })
}

fn c(v: Complex64) -> Value {
    json!([v.re, v.im])
}

fn stats(s: &RunStats) -> Value {
    json!({
        "steps": s.steps,
        "decayed": s.decayed,
        "energy_ratio": s.energy_ratio,
        "setup_seconds": s.setup_seconds,
        "stepping_seconds": s.stepping_seconds,
        "readback_seconds": s.readback_seconds,
    })
}

/// Little-endian `(re, im)` pairs of `values`.
pub fn complex_bytes(values: &[Vec<Complex64>]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.iter().map(Vec::len).sum::<usize>() * 16);
    for v in values.iter().flatten() {
        out.extend_from_slice(&v.re.to_le_bytes());
        out.extend_from_slice(&v.im.to_le_bytes());
    }
    out
}

/// `gradient.f64`: per polarisation the grow block then the shrink block.
pub fn gradient_bytes(result: &PassResult) -> Vec<u8> {
    let mut blocks = Vec::with_capacity(2 * result.gradient_up.len());
    for (up, down) in result.gradient_up.iter().zip(&result.gradient_down) {
        blocks.push(up.clone());
        blocks.push(down.clone());
    }
    complex_bytes(&blocks)
}

/// The result document. Non-finite numbers are refused by the caller's guard.
pub fn result_json(
    parsed: &Parsed,
    result: &PassResult,
    backend: &str,
    wall_seconds: f64,
) -> Value {
    let setup = &parsed.setup;
    let total = result.tiles_x * result.tiles_y;
    let complete = result.tiles.len() == total;
    let pols = setup.polarizations.len();
    let mean = result.s.iter().sum::<Complex64>() / pols as f64;
    let ideal = result.ideal_sum;
    let efficiency = |s: Complex64| -> Value {
        if complete && ideal > 0.0 {
            json!(s.norm_sqr() / (ideal * ideal))
        } else {
            Value::Null
        }
    };
    let (mut forward_seconds, mut adjoint_seconds, mut forward_steps, mut adjoint_steps) =
        (0.0, 0.0, 0u128, 0u128);
    let mut tiles = Vec::with_capacity(result.tiles.len());
    for t in &result.tiles {
        for f in &t.forward {
            forward_seconds += f.stepping_seconds;
            forward_steps += t.yee_cells as u128 * f.steps as u128;
        }
        for a in t.adjoint.iter().flatten() {
            adjoint_seconds += a.stepping_seconds;
            adjoint_steps += t.yee_cells as u128 * a.steps as u128;
        }
        tiles.push(json!({
            "index": t.index,
            "tile_x": t.tx,
            "tile_y": t.ty,
            "core_x": [t.core_x.0, t.core_x.1],
            "core_y": [t.core_y.0, t.core_y.1],
            "mesh": t.mesh,
            "yee_cells": t.yee_cells,
            "s": t.s.iter().map(|v| c(*v)).collect::<Vec<_>>(),
            "forward": t.forward.iter().map(stats).collect::<Vec<_>>(),
            "adjoint": t.adjoint.iter().map(|a| a.as_ref().map_or(Value::Null, stats)).collect::<Vec<_>>(),
            "seconds": t.seconds,
        }));
    }
    let rate = |steps: u128, seconds: f64| -> Value {
        if seconds > 0.0 {
            json!(steps as f64 / seconds)
        } else {
            Value::Null
        }
    };
    json!({
        "schema": RESULT_SCHEMA,
        "label": parsed.label,
        "backend": backend,
        "scientific_validation": false,
        "frequency_hz": setup.frequency_hz,
        "material": {
            "epsilon_r": setup.material.epsilon_r,
            "loss_tangent": setup.material.loss_tangent,
            "conductivity_s_per_m": setup.material.conductivity(setup.frequency_hz),
        },
        "lattice": {
            "pitch_m": setup.aperture.pitch_m,
            "cells_x": setup.aperture.x.cells,
            "cells_y": setup.aperture.y.cells,
            "periodic_x": setup.aperture.x.periodic,
            "periodic_y": setup.aperture.y.periodic,
        },
        "grid": {
            "dx_m": setup.mesh.pitch_m / setup.mesh.per_pitch_x as f64,
            "dy_m": setup.mesh.pitch_m / setup.mesh.per_pitch_y as f64,
            "dz_m": setup.mesh.dz_m,
            "dt_s": result.dt,
            "steps": result.steps,
            "nz": setup.z.nz,
            "cpml_cells_z": setup.z.cpml,
            "k_source": setup.z.k_source,
            "k_base": setup.z.k_base,
            "k_exit": setup.z.k_exit,
            "structure_cells": setup.z.structure_cells,
            "gather_stride": result.gather_stride,
        },
        "tiling": {
            "tiles_x": result.tiles_x,
            "tiles_y": result.tiles_y,
            "tiles": total,
            "selected": result.tiles.len(),
            "complete": complete,
            "margin_cells": setup.tiling.margin_cells,
            "taper_cells": setup.tiling.taper_cells,
            "pml_cells": setup.tiling.pml_cells,
        },
        "polarizations": setup.polarizations.iter().map(|p| p.name()).collect::<Vec<_>>(),
        "sum": result.s.iter().map(|v| c(*v)).collect::<Vec<_>>(),
        "sum_mean": c(mean),
        "ideal_sum": ideal,
        "efficiency": efficiency(mean),
        "efficiency_by_polarization": result.s.iter().map(|v| efficiency(*v)).collect::<Vec<_>>(),
        "reference": result.normalization.map_or(Value::Null, |n| json!({
            "e_exit": c(n.e_ref),
            "h_exit": c(n.h_ref),
            "steps": n.steps,
        })),
        "adjoint": setup.adjoint,
        "files": {
            "cells": "cells.f64",
            "gradient": if setup.adjoint { json!("gradient.f64") } else { Value::Null },
        },
        "tiles": tiles,
        "performance": {
            "wall_seconds": wall_seconds,
            "forward_stepping_seconds": forward_seconds,
            "adjoint_stepping_seconds": adjoint_seconds,
            "forward_yee_cell_steps": forward_steps as f64,
            "adjoint_yee_cell_steps": adjoint_steps as f64,
            "forward_cell_steps_per_second": rate(forward_steps, forward_seconds),
            "adjoint_cell_steps_per_second": rate(adjoint_steps, adjoint_seconds),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Value {
        json!({
            "schema": REQUEST_SCHEMA,
            "frequency_hz": 6.0e10,
            "material": {"epsilon_r": 2.57, "loss_tangent": 0.015},
            "lattice": {"pitch_m": 6.24567620833e-4, "cells_x": 64, "cells_y": 8, "periodic_x": true, "periodic_y": true},
            "heights": {"uniform_m": 2.0e-3},
            "targets": {"uniform": {}},
            "mesh": {"per_pitch_x": 4, "per_pitch_y": 4, "dz_m": 1.0e-4},
            "domain": {"air_below_m": 3.0e-3, "structure_height_m": 9.0e-3, "exit_height_m": 1.0e-2,
                       "air_above_exit_m": 3.0e-3, "cpml_cells_z": 16},
            "source": {"kind": "plane_wave", "polarizations": ["x", "y"]},
            "pulse": {"sigma_s": 3.0e-11, "delay_s": 1.5e-10},
            "time": {"max_time_s": 1.0e-9},
            "tiling": {"core_cells_x": 32, "core_cells_y": 8, "absorbing_y": false,
                       "margin_cells": 16, "taper_cells": 16, "pml_cells": 4},
        })
    }

    fn parse_value(v: &Value) -> Result<Parsed, String> {
        parse(&serde_json::to_vec(v).unwrap(), Path::new("."))
    }

    #[test]
    fn minimal_request_parses_with_defaults() {
        let p = parse_value(&base()).unwrap();
        assert_eq!(p.device, "cuda:0");
        assert_eq!(p.setup.aperture.cells(), 512);
        assert_eq!(p.setup.polarizations, [Polarization::X, Polarization::Y]);
        assert!(!p.setup.adjoint && p.setup.stop.is_none() && p.tiles.is_none());
        assert_eq!(p.setup.pulse.carrier_hz, 6.0e10);
        assert_eq!(p.setup.z.k_exit - p.setup.z.k_base, 100);
        let (xs, ys) = crate::aperture_tiles::plan::tiles(&p.setup).unwrap();
        assert_eq!((xs.len(), ys.len()), (2, 1));
        assert_eq!(ys[0].pml_cells, 0);
    }

    #[test]
    fn refusals_name_the_field() {
        let mut v = base();
        v["material"]["epsilon_r"] = json!(0.5);
        assert!(
            parse_value(&v)
                .unwrap_err()
                .starts_with("material.epsilon_r")
        );
        let mut v = base();
        v["extra"] = json!(1);
        assert_eq!(parse_value(&v).unwrap_err(), ": unknown field `extra`");
        let mut v = base();
        v["heights"] = json!({"uniform_m": 9.5e-3});
        assert!(
            parse_value(&v).is_ok(),
            "the height limit is checked at run time"
        );
        let mut v = base();
        v["tiling"]["taper_cells"] = json!(40);
        assert!(
            parse_value(&v)
                .unwrap_err()
                .starts_with("tiling.taper_cells")
        );
        let mut v = base();
        v["source"]["polarizations"] = json!(["x", "x"]);
        assert!(
            parse_value(&v)
                .unwrap_err()
                .starts_with("source.polarizations")
        );
        let mut v = base();
        v["device"] = json!("gpu");
        assert!(parse_value(&v).unwrap_err().starts_with("device"));
        let mut v = base();
        v["heights"] = json!({"file": "../x.f64"});
        assert!(parse_value(&v).unwrap_err().starts_with("heights.file"));
        let mut v = base();
        v["pulse"]["sigma_s"] = json!(1.0e-12);
        assert!(parse_value(&v).unwrap_err().starts_with("pulse.sigma_s"));
    }
}
