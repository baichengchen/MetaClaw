//! Fail-closed native contract for the normal-incidence periodic screen route.
//! This is deliberately distinct from the solver-neutral MetaHawk study plan
//! and from the antenna terminal-network request.
use serde_json::{Map, Value};
use std::collections::BTreeSet;

pub const REQUEST_SCHEMA: &str = "metaclaw.harp-floquet-request/1";
pub const REQUEST_SCHEMA_NARROWBAND: &str = "metaclaw.harp-floquet-request/2";
pub const BACKEND: &str = "rust-harp-direct-yee-f64";
pub const BACKEND_CUDA: &str = "rust-harp-direct-yee-f64-cuda";
pub const BACKEND_CUDA_F32: &str = "rust-harp-direct-yee-f32-cuda";
pub const SOURCE_COLUMNS: [&str; 4] = ["P1_X00", "P1_Y00", "P2_X00", "P2_Y00"];
pub const C0: f64 = 299_792_458.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Screen,
    Empty,
    SolidPec,
    SolidLossySlab,
}

impl ModelKind {
    pub fn control_id(self) -> Option<&'static str> {
        match self {
            Self::Screen => None,
            Self::Empty => Some("CTRL_EMPTY"),
            Self::SolidPec => Some("CTRL_SOLID_PEC"),
            Self::SolidLossySlab => Some("CTRL_SOLID_LOSSY_SLAB"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Polarization {
    Te,
    Tm,
}

impl Polarization {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Te => "TE",
            Self::Tm => "TM",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Mode {
    pub m: i32,
    pub n: i32,
    pub polarization: Polarization,
}

impl Mode {
    pub fn forbidden(self) -> bool {
        (self.m + self.n).rem_euclid(2) != 0
    }
    pub fn fundamental(self) -> bool {
        self.m == 0 && self.n == 0
    }
}

#[derive(Clone, Debug)]
pub struct Geometry {
    pub hole_mm: f64,
    pub pitch_mm: f64,
    pub lx_mm: f64,
    pub ly_mm: f64,
    pub thickness_mm: f64,
}

#[derive(Clone, Debug)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
    pub z_min: f64,
}

impl Grid {
    pub fn cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }
    pub fn z_max(&self) -> f64 {
        self.z_min + self.nz as f64 * self.dz
    }
    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + self.ny * k)
    }
}

#[derive(Clone, Debug)]
pub struct Exterior {
    pub source_gap_m: f64,
    pub source_to_cpml_gap_m: f64,
    pub cpml_cells: usize,
    pub cpml_order: u32,
    pub cpml_target_reflection: f64,
    pub cpml_kappa_max: f64,
    pub cpml_alpha_max_per_s: f64,
    pub cpml_thickness_m: f64,
    /// P1/top then P2/bottom, matching port order throughout the contract.
    pub cpml_inner_z_m: [f64; 2],
    pub cpml_outer_z_m: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Resources {
    pub max_memory_bytes: u64,
    pub max_wall_seconds: f64,
    pub frequency_chunk_size: usize,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub case_id: String,
    pub control: ModelKind,
    pub geometry: Geometry,
    pub grid: Grid,
    pub mesh_max_mm: f64,
    pub cfl: f64,
    pub dt_s: f64,
    pub steps: usize,
    pub pulse_sigma_s: f64,
    pub pulse_delay_s: f64,
    /// Schema1 retains81GHz; schema2 explicitly declares its physical carrier.
    pub pulse_carrier_hz: f64,
    pub frequencies_hz: Vec<f64>,
    pub modes: Vec<Mode>,
    pub port_offset_m: [f64; 2],
    pub measurement_z_m: [f64; 2],
    pub reference_z_m: [f64; 2],
    pub exterior: Exterior,
    pub resources: Resources,
    pub raw: Value,
}

fn object<'a>(
    v: &'a Value,
    allowed: &[&str],
    path: &str,
) -> Result<&'a Map<String, Value>, String> {
    let m = v
        .as_object()
        .ok_or_else(|| format!("{path}: expected object"))?;
    for k in m.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{path}: unknown field {k}"));
        }
    }
    for k in allowed {
        if !m.contains_key(*k) {
            return Err(format!("{path}: missing field {k}"));
        }
    }
    Ok(m)
}

fn number(v: &Value, path: &str) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{path}: expected finite number"))
}

fn positive(v: &Value, path: &str) -> Result<f64, String> {
    let x = number(v, path)?;
    if x > 0. {
        Ok(x)
    } else {
        Err(format!("{path}: must be positive"))
    }
}

fn integer(v: &Value, path: &str) -> Result<usize, String> {
    let n = v
        .as_u64()
        .ok_or_else(|| format!("{path}: expected unsigned integer"))?;
    usize::try_from(n).map_err(|_| format!("{path}: integer overflow"))
}

fn exact(v: &Value, expected: &str, path: &str) -> Result<(), String> {
    if v.as_str() == Some(expected) {
        Ok(())
    } else {
        Err(format!("{path}: expected {expected}"))
    }
}

fn near(x: f64, expected: f64, path: &str) -> Result<(), String> {
    if (x - expected).abs() <= 1e-10 * expected.abs().max(1.) {
        Ok(())
    } else {
        Err(format!(
            "{path}: contradictory value {x}; expected {expected}"
        ))
    }
}

fn vec3(v: &Value, expected: [f64; 3], path: &str) -> Result<(), String> {
    let a = v
        .as_array()
        .ok_or_else(|| format!("{path}: expected three-vector"))?;
    if a.len() != 3 {
        return Err(format!("{path}: expected three-vector"));
    }
    for i in 0..3 {
        near(number(&a[i], path)?, expected[i], path)?;
    }
    Ok(())
}

fn even_cells(length: f64, max_step: f64) -> Result<usize, String> {
    let n = 2. * (length / max_step / 2.).ceil();
    if n.is_finite() && (2. ..=1_000_000.).contains(&n) {
        Ok(n as usize)
    } else {
        Err("mesh: axis dimension exceeds supported address range".into())
    }
}

impl Request {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let r = object(
            v,
            &[
                "schema",
                "case_id",
                "control_id",
                "backend",
                "geometry_mm",
                "materials",
                "boundaries",
                "ports",
                "source_columns",
                "modes",
                "frequencies_hz",
                "mesh",
                "time",
                "exterior",
                "resources",
                "accuracy",
            ],
            "request",
        )?;
        let explicit_carrier = match r["schema"].as_str() {
            Some(REQUEST_SCHEMA) => false,
            Some(REQUEST_SCHEMA_NARROWBAND) => true,
            _ => return Err("schema: unsupported native Floquet request version".into()),
        };
        if !matches!(
            r["backend"].as_str(),
            Some(BACKEND) | Some(BACKEND_CUDA) | Some(BACKEND_CUDA_F32)
        ) {
            return Err("backend: unsupported native executor; no fallback admitted".into());
        }
        let case_id = r["case_id"]
            .as_str()
            .ok_or("case_id: expected string")?
            .to_owned();
        let known = [
            ("HEX_1P8MM", 1.8),
            ("HEX_3P7MM", 3.7),
            ("HEX_5P5MM", 5.5),
            ("HEX_7P4MM", 7.4),
            ("HEX_11P1MM", 11.1),
            ("HEX_14P8MM", 14.8),
        ];
        let hole = known
            .iter()
            .find(|(id, _)| *id == case_id)
            .map(|(_, a)| *a)
            .ok_or("case_id: not one of the six admitted fixed-geometry cases")?;
        let control = match r["control_id"].as_str() {
            None if r["control_id"].is_null() => ModelKind::Screen,
            Some("CTRL_EMPTY") => ModelKind::Empty,
            Some("CTRL_SOLID_PEC") => ModelKind::SolidPec,
            Some("CTRL_SOLID_LOSSY_SLAB") => ModelKind::SolidLossySlab,
            _ => return Err("control_id: unsupported model".into()),
        };
        let g = object(
            &r["geometry_mm"],
            &["hole_flat_to_flat", "pitch", "lx", "ly", "thickness"],
            "geometry_mm",
        )?;
        let geometry = Geometry {
            hole_mm: number(&g["hole_flat_to_flat"], "hole_flat_to_flat")?,
            pitch_mm: number(&g["pitch"], "pitch")?,
            lx_mm: number(&g["lx"], "lx")?,
            ly_mm: number(&g["ly"], "ly")?,
            thickness_mm: number(&g["thickness"], "thickness")?,
        };
        near(geometry.hole_mm, hole, "case_id/hole_flat_to_flat")?;
        near(geometry.pitch_mm, hole + 1., "pitch")?;
        near(geometry.lx_mm, hole + 1., "lx")?;
        near(
            geometry.ly_mm,
            (hole + 1.) * 3_f64.sqrt(),
            "ly (exact rectangular lattice)",
        )?;
        near(geometry.thickness_mm, 1., "thickness")?;
        let mat = object(&r["materials"], &["air", "screen"], "materials")?;
        for (name, eps, sigma) in [("air", 1., 0.), ("screen", 3., 10.)] {
            let keys: &[&str] = if name == "air" {
                &["eps_r", "mu_r", "sigma_s_m"]
            } else {
                &["eps_r", "mu_r", "sigma_s_m", "extra_loss_tangent"]
            };
            let m = object(&mat[name], keys, name)?;
            near(number(&m["eps_r"], name)?, eps, name)?;
            near(number(&m["mu_r"], name)?, 1., name)?;
            near(number(&m["sigma_s_m"], name)?, sigma, name)?;
            if name == "screen" {
                near(number(&m["extra_loss_tangent"], name)?, 0., name)?;
            }
        }
        let b = object(
            &r["boundaries"],
            &["x", "y", "z", "k_parallel_per_m"],
            "boundaries",
        )?;
        for (axis, translation) in [
            ("x", [geometry.lx_mm, 0., 0.]),
            ("y", [0., geometry.ly_mm, 0.]),
        ] {
            let q = object(&b[axis], &["translation_mm", "phase_rad"], axis)?;
            vec3(&q["translation_mm"], translation, axis)?;
            // Exact zero is deliberate: tiny nonzero phases are still unsupported.
            if number(&q["phase_rad"], axis)? != 0. {
                return Err("nonzero Bloch phase is unsupported".into());
            }
        }
        exact(&b["z"], "cpml", "z boundary")?;
        let k_parallel = b["k_parallel_per_m"]
            .as_array()
            .ok_or("k_parallel_per_m: expected pair")?;
        if k_parallel.len() != 2 || k_parallel.iter().any(|x| x.as_f64() != Some(0.)) {
            return Err("oblique incidence/nonzero k_parallel is unsupported".into());
        }
        let ports = r["ports"].as_array().ok_or("ports: expected P1,P2 array")?;
        if ports.len() != 2 {
            return Err("ports: exactly two ports required".into());
        }
        let mut measurement_z_m = [0.; 2];
        let mut reference_z_m = [0.; 2];
        let mut port_offset_m = [0.; 2];
        for i in 0..2 {
            let sign = if i == 0 { 1. } else { -1. };
            let p = object(
                &ports[i],
                &["id", "normal", "measurement_z_mm", "reference_z_mm"],
                "port",
            )?;
            exact(&p["id"], if i == 0 { "P1" } else { "P2" }, "port id/order")?;
            vec3(&p["normal"], [0., 0., sign], "outward port normal")?;
            let reference = number(&p["reference_z_mm"], "reference_z_mm")?;
            near(reference, sign * 0.5, "screen-face reference_z_mm")?;
            reference_z_m[i] = reference * 1e-3;
            measurement_z_m[i] = number(&p["measurement_z_mm"], "measurement_z_mm")? * 1e-3;
            port_offset_m[i] = sign * (measurement_z_m[i] - reference_z_m[i]);
            if port_offset_m[i] <= 0. {
                return Err("measurement plane must lie outside the screen".into());
            }
        }
        let cols = r["source_columns"]
            .as_array()
            .ok_or("source_columns: expected array")?;
        if cols.len() != 4
            || cols
                .iter()
                .zip(SOURCE_COLUMNS)
                .any(|(x, s)| x.as_str() != Some(s))
        {
            return Err(
                "source_columns: independent P1_X00,P1_Y00,P2_X00,P2_Y00 required in stable order"
                    .into(),
            );
        }
        let f = r["frequencies_hz"]
            .as_array()
            .ok_or("frequencies_hz: expected array")?;
        if f.is_empty() || f.len() > 512 {
            return Err("frequencies_hz: require 1..512 explicit samples".into());
        }
        let frequencies_hz = f
            .iter()
            .map(|x| positive(x, "frequency_hz"))
            .collect::<Result<Vec<_>, _>>()?;
        if frequencies_hz.iter().any(|&x| !(77e9..=85e9).contains(&x))
            || frequencies_hz.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("frequencies_hz: ascending unique samples in 77..85 GHz required".into());
        }
        let roster = r["modes"].as_array().ok_or("modes: expected array")?;
        if roster.len() > 8192 {
            return Err("modes: bounded roster limit exceeded".into());
        }
        let mut modes = Vec::with_capacity(roster.len());
        let mut unique = BTreeSet::new();
        for item in roster {
            let m = object(item, &["m", "n", "polarization"], "mode")?;
            let index = |key: &str| -> Result<i32, String> {
                let a = m[key]
                    .as_i64()
                    .ok_or_else(|| format!("mode {key}: integer required"))?;
                if (-10_000..=10_000).contains(&a) {
                    Ok(a as i32)
                } else {
                    Err("mode index exceeds bound".into())
                }
            };
            let polarization = match m["polarization"].as_str() {
                Some("TE") => Polarization::Te,
                Some("TM") => Polarization::Tm,
                _ => {
                    return Err(
                        "mode polarization must be TE or TM (00 maps to fixed global X/Y)".into(),
                    );
                }
            };
            let mode = Mode {
                m: index("m")?,
                n: index("n")?,
                polarization,
            };
            if !unique.insert(mode) {
                return Err("duplicate mode in roster".into());
            }
            modes.push(mode);
        }
        // Retain the complete authoritative initial radial roster independently
        // of requested sample subset or enlarged measurement offset.
        let d_initial = C0 / 81e9 / 2.;
        let k85 = 2. * std::f64::consts::PI * 85e9 / C0;
        let alpha40 = 40. * 10_f64.ln() / (20. * d_initial);
        let g_limit = k85.hypot(alpha40);
        let bounds = [geometry.lx_mm * 1e-3, geometry.ly_mm * 1e-3]
            .map(|l| (g_limit * l / (2. * std::f64::consts::PI)).ceil() as i32 + 1);
        for m in -bounds[0]..=bounds[0] {
            for n in -bounds[1]..=bounds[1] {
                let transverse = (2. * std::f64::consts::PI * f64::from(m)
                    / (geometry.lx_mm * 1e-3))
                    .hypot(2. * std::f64::consts::PI * f64::from(n) / (geometry.ly_mm * 1e-3));
                if transverse > g_limit + 1e-7 {
                    continue;
                }
                for polarization in [Polarization::Te, Polarization::Tm] {
                    if !unique.contains(&Mode { m, n, polarization }) {
                        return Err(format!(
                            "mode roster omits required {m},{n},{}",
                            polarization.as_str()
                        ));
                    }
                }
            }
        }
        for mode in &modes {
            let transverse = (2. * std::f64::consts::PI * f64::from(mode.m)
                / (geometry.lx_mm * 1e-3))
                .hypot(2. * std::f64::consts::PI * f64::from(mode.n) / (geometry.ly_mm * 1e-3));
            if frequencies_hz.iter().any(|f| {
                let k0 = 2. * std::f64::consts::PI * f / C0;
                (k0 - transverse).abs() <= 1e-12 * k0
            }) {
                return Err("exactly grazing mode/frequency cannot use power-wave normalization; supply cutoff brackets".into());
            }
        }
        let mesh = object(&r["mesh"], &["max_step_mm"], "mesh")?;
        let mesh_max_mm = positive(&mesh["max_step_mm"], "max_step_mm")?;
        if mesh_max_mm > 0.25 {
            return Err("max_step_mm exceeds diagnostic resolution bound 0.25 mm".into());
        }
        let nx = even_cells(geometry.lx_mm, mesh_max_mm)?;
        let ny = even_cells(geometry.ly_mm, mesh_max_mm)?;
        // Keep both material faces on E nodes for the proposed 12/16/24 meshes.
        let nz_screen = even_cells(geometry.thickness_mm, mesh_max_mm)?;
        let dz = geometry.thickness_mm * 1e-3 / nz_screen as f64;
        let dx = geometry.lx_mm * 1e-3 / nx as f64;
        let dy = geometry.ly_mm * 1e-3 / ny as f64;
        if modes
            .iter()
            .any(|m| 2 * m.m.unsigned_abs() as usize >= nx || 2 * m.n.unsigned_abs() as usize >= ny)
        {
            return Err("mesh aliases the retained spatial mode roster; refine explicitly".into());
        }
        let ext = object(
            &r["exterior"],
            &[
                "source_gap_mm",
                "source_to_cpml_gap_mm",
                "cpml_cells",
                "cpml_order",
                "cpml_target_reflection",
                "cpml_kappa_max",
                "cpml_alpha_max_per_s",
            ],
            "exterior",
        )?;
        let source_gap_m = positive(&ext["source_gap_mm"], "source_gap_mm")? * 1e-3;
        let source_to_cpml_gap_m =
            positive(&ext["source_to_cpml_gap_mm"], "source_to_cpml_gap_mm")? * 1e-3;
        let cpml_cells = integer(&ext["cpml_cells"], "cpml_cells")?;
        if !(4..=4096).contains(&cpml_cells) {
            return Err("cpml_cells: require 4..4096".into());
        }
        let cpml_order = integer(&ext["cpml_order"], "cpml_order")?;
        if !(1..=16).contains(&cpml_order) {
            return Err("cpml_order: require 1..16".into());
        }
        let cpml_target_reflection =
            positive(&ext["cpml_target_reflection"], "cpml_target_reflection")?;
        if cpml_target_reflection >= 1. {
            return Err("cpml_target_reflection must be below one".into());
        }
        let cpml_kappa_max = positive(&ext["cpml_kappa_max"], "cpml_kappa_max")?;
        if cpml_kappa_max < 1. {
            return Err("cpml_kappa_max must be at least one".into());
        }
        let cpml_alpha_max_per_s = number(&ext["cpml_alpha_max_per_s"], "cpml_alpha_max_per_s")?;
        if cpml_alpha_max_per_s < 0. {
            return Err("cpml_alpha_max_per_s must be nonnegative".into());
        }
        let interior_half = ((0.5e-3
            + port_offset_m[0].max(port_offset_m[1])
            + source_gap_m
            + source_to_cpml_gap_m)
            / dz)
            .ceil() as usize;
        let half = interior_half
            .checked_add(cpml_cells)
            .ok_or("mesh dimension overflow")?;
        let nz = half.checked_mul(2).ok_or("mesh dimension overflow")?;
        let cells = nx
            .checked_mul(ny)
            .and_then(|n| n.checked_mul(nz))
            .ok_or("mesh cell count overflow")?;
        if cells > usize::MAX / 512 {
            return Err("mesh allocation size overflow".into());
        }
        let grid = Grid {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            z_min: -(half as f64) * dz,
        };
        let exterior = Exterior {
            source_gap_m,
            source_to_cpml_gap_m,
            cpml_cells,
            cpml_order: cpml_order as u32,
            cpml_target_reflection,
            cpml_kappa_max,
            cpml_alpha_max_per_s,
            cpml_thickness_m: cpml_cells as f64 * dz,
            cpml_inner_z_m: [interior_half as f64 * dz, -(interior_half as f64) * dz],
            cpml_outer_z_m: [half as f64 * dz, -(half as f64) * dz],
        };
        let time_keys: &[&str] = if explicit_carrier {
            &[
                "cfl",
                "steps",
                "pulse_sigma_s",
                "pulse_delay_s",
                "pulse_carrier_hz",
            ]
        } else {
            &["cfl", "steps", "pulse_sigma_s", "pulse_delay_s"]
        };
        let t = object(&r["time"], time_keys, "time")?;
        let cfl = positive(&t["cfl"], "cfl")?;
        if cfl >= 1. {
            return Err("cfl must be below the vacuum Yee stability limit one".into());
        }
        let dt_s =
            cfl / (C0 * (dx.recip().powi(2) + dy.recip().powi(2) + dz.recip().powi(2)).sqrt());
        let steps = integer(&t["steps"], "steps")?;
        if !(1..=100_000_000).contains(&steps) {
            return Err("steps: require 1..100000000".into());
        }
        let pulse_sigma_s = positive(&t["pulse_sigma_s"], "pulse_sigma_s")?;
        let pulse_delay_s = positive(&t["pulse_delay_s"], "pulse_delay_s")?;
        let pulse_carrier_hz = if explicit_carrier {
            positive(&t["pulse_carrier_hz"], "pulse_carrier_hz")?
        } else {
            81e9
        };
        if !(77e9..=85e9).contains(&pulse_carrier_hz) {
            return Err(
                "pulse_carrier_hz: only the declared77–85GHz study band is admitted".into(),
            );
        }
        if pulse_delay_s < 4. * pulse_sigma_s {
            return Err("pulse_delay_s must be >=4 sigma to bound initial truncation".into());
        }
        if dt_s * (steps as f64) < pulse_delay_s + 4. * pulse_sigma_s {
            return Err("requested horizon truncates the physical source pulse".into());
        }
        let resource = object(
            &r["resources"],
            &[
                "max_memory_bytes",
                "max_wall_seconds",
                "frequency_chunk_size",
            ],
            "resources",
        )?;
        let max_memory_bytes = resource["max_memory_bytes"]
            .as_u64()
            .ok_or("max_memory_bytes: unsigned integer required")?;
        let max_wall_seconds = positive(&resource["max_wall_seconds"], "max_wall_seconds")?;
        let frequency_chunk_size =
            integer(&resource["frequency_chunk_size"], "frequency_chunk_size")?;
        if frequency_chunk_size == 0 || frequency_chunk_size > 512 {
            return Err("frequency_chunk_size: require 1..512".into());
        }
        let resources = Resources {
            max_memory_bytes,
            max_wall_seconds,
            frequency_chunk_size,
        };
        let accuracy = object(
            &r["accuracy"],
            &[
                "profile",
                "complex_amplitude",
                "power",
                "temporal",
                "passivity_eigenvalue",
                "forbidden_power",
                "incoming_amplitude",
            ],
            "accuracy",
        )?;
        exact(
            &accuracy["profile"],
            "HARP_FLOQUET_20261031",
            "accuracy profile",
        )?;
        for (key, expected) in [
            ("complex_amplitude", 0.01),
            ("power", 0.01),
            ("temporal", 0.005),
            ("passivity_eigenvalue", 1.02),
            ("forbidden_power", 1e-4),
            ("incoming_amplitude", 0.01),
        ] {
            if number(&accuracy[key], key)? != expected {
                return Err(format!(
                    "{key}: frozen acceptance value must equal {expected}"
                ));
            }
        }
        let request = Self {
            case_id,
            control,
            geometry,
            grid,
            mesh_max_mm,
            cfl,
            dt_s,
            steps,
            pulse_sigma_s,
            pulse_delay_s,
            pulse_carrier_hz,
            frequencies_hz,
            modes,
            port_offset_m,
            measurement_z_m,
            reference_z_m,
            exterior,
            resources,
            raw: v.clone(),
        };
        if request.memory_estimate_bytes()? > max_memory_bytes {
            return Err(format!(
                "resource refusal: estimated {} bytes exceeds explicit {}-byte limit",
                request.memory_estimate_bytes()?,
                max_memory_bytes
            ));
        }
        Ok(request)
    }

    /// Conservative resident bound: fields, CPML, material/update coefficients,
    /// current chunk of complex plane fields and retained modal coefficients.
    /// No full-volume time history is permitted by the route.
    pub fn memory_estimate_bytes(&self) -> Result<u64, String> {
        let cells = self.grid.cells() as u64;
        let chunk = self
            .resources
            .frequency_chunk_size
            .min(self.frequencies_hz.len()) as u64;
        let plane = (self.grid.nx as u64)
            .checked_mul(self.grid.ny as u64)
            .ok_or("memory estimate overflow")?;
        cells
            .checked_mul(256)
            .and_then(|a| plane.checked_mul(chunk)?.checked_mul(128)?.checked_add(a))
            .and_then(|a| {
                (self.modes.len() as u64)
                    .checked_mul(chunk)?
                    .checked_mul(256)?
                    .checked_add(a)
            })
            .and_then(|a| a.checked_add(16 * 1024 * 1024))
            .ok_or_else(|| "memory estimate overflow".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn native(case_id: &str, hole: f64) -> Value {
        let pitch = hole + 1.;
        let ly = 3_f64.sqrt() * pitch;
        let d = C0 / 81e9 / 2.;
        let g_limit = (2. * std::f64::consts::PI * 85e9 / C0).hypot(40. * 10_f64.ln() / (20. * d));
        let mut modes = Vec::new();
        for m in -20..=20 {
            for n in -30..=30 {
                let g = (2. * std::f64::consts::PI * f64::from(m) / (pitch * 1e-3))
                    .hypot(2. * std::f64::consts::PI * f64::from(n) / (ly * 1e-3));
                if g <= g_limit + 1e-7 {
                    for polarization in ["TE", "TM"] {
                        modes.push(json!({"m":m,"n":n,"polarization":polarization}));
                    }
                }
            }
        }
        json!({
            "schema":REQUEST_SCHEMA,"backend":BACKEND,"case_id":case_id,"control_id":null,
            "geometry_mm":{"hole_flat_to_flat":hole,"pitch":pitch,"lx":pitch,"ly":ly,"thickness":1.},
            "materials":{"air":{"eps_r":1.,"mu_r":1.,"sigma_s_m":0.},
                "screen":{"eps_r":3.,"mu_r":1.,"sigma_s_m":10.,"extra_loss_tangent":0.}},
            "boundaries":{"x":{"translation_mm":[pitch,0.,0.],"phase_rad":0.},
                "y":{"translation_mm":[0.,ly,0.],"phase_rad":0.},"z":"cpml","k_parallel_per_m":[0.,0.]},
            "ports":[{"id":"P1","normal":[0.,0.,1.],"measurement_z_mm":0.5+d*1e3,"reference_z_mm":0.5},
                {"id":"P2","normal":[0.,0.,-1.],"measurement_z_mm":-0.5-d*1e3,"reference_z_mm":-0.5}],
            "source_columns":SOURCE_COLUMNS,"modes":modes,"frequencies_hz":[81e9],
            "mesh":{"max_step_mm":1./12.},
            "time":{"cfl":0.8,"steps":10000,"pulse_sigma_s":30e-12,"pulse_delay_s":180e-12},
            "exterior":{"source_gap_mm":1.,"source_to_cpml_gap_mm":1.,"cpml_cells":16,
                "cpml_order":3,"cpml_target_reflection":1e-10,"cpml_kappa_max":5.,"cpml_alpha_max_per_s":1e10},
            "resources":{"max_memory_bytes":1099511627776_u64,"max_wall_seconds":600.,"frequency_chunk_size":1},
            "accuracy":{"profile":"HARP_FLOQUET_20261031","complex_amplitude":0.01,"power":0.01,
                "temporal":0.005,"passivity_eigenvalue":1.02,"forbidden_power":1e-4,"incoming_amplitude":0.01}
        })
    }

    #[test]
    fn admits_all_six_authoritative_initial_rosters() {
        for (id, hole, count) in [
            ("HEX_1P8MM", 1.8, 22),
            ("HEX_3P7MM", 3.7, 54),
            ("HEX_5P5MM", 5.5, 114),
            ("HEX_7P4MM", 7.4, 182),
            ("HEX_11P1MM", 11.1, 374),
            ("HEX_14P8MM", 14.8, 650),
        ] {
            let r = Request::from_json(&native(id, hole)).unwrap();
            assert_eq!(r.modes.len(), count);
            assert_eq!(r.grid.nx % 2, 0);
            assert_eq!(r.grid.ny % 2, 0);
            assert!((r.grid.dx * r.grid.nx as f64 - r.geometry.lx_mm * 1e-3).abs() < 1e-16);
            assert!((r.grid.dy * r.grid.ny as f64 - r.geometry.ly_mm * 1e-3).abs() < 1e-16);
            assert_eq!(r.control, ModelKind::Screen);
        }
    }

    #[test]
    fn explicit_carrier_version_is_required_and_legacy_remains_81ghz() {
        let original = native("HEX_1P8MM", 1.8);
        assert_eq!(
            Request::from_json(&original).unwrap().pulse_carrier_hz,
            81e9
        );
        let mut explicit = original.clone();
        explicit["schema"] = json!(REQUEST_SCHEMA_NARROWBAND);
        assert!(Request::from_json(&explicit)
            .unwrap_err()
            .contains("missing field pulse_carrier_hz"));
        for frequency in [77e9, 78.990919837e9, 81e9, 85e9] {
            explicit["time"]["pulse_carrier_hz"] = json!(frequency);
            assert_eq!(
                Request::from_json(&explicit).unwrap().pulse_carrier_hz,
                frequency
            );
        }
        for frequency in [0., -81e9, 76.999e9, 85.001e9] {
            explicit["time"]["pulse_carrier_hz"] = json!(frequency);
            assert!(Request::from_json(&explicit).is_err());
        }
        let mut ambiguous = original;
        ambiguous["time"]["pulse_carrier_hz"] = json!(80e9);
        assert!(Request::from_json(&ambiguous)
            .unwrap_err()
            .contains("unknown field pulse_carrier_hz"));
    }

    #[test]
    fn distinct_refinements_exact_lattice_and_face_alignment() {
        let mut v = native("HEX_1P8MM", 1.8);
        let mut dimensions = BTreeSet::new();
        for h in [1. / 12., 1. / 16., 1. / 24.] {
            v["mesh"]["max_step_mm"] = json!(h);
            let r = Request::from_json(&v).unwrap();
            dimensions.insert((r.grid.nx, r.grid.ny, r.grid.nz));
            assert!(r.grid.dx <= h * 1e-3 + 1e-17 && r.grid.dy <= h * 1e-3 + 1e-17);
            assert!((0.5e-3 / r.grid.dz - (0.5e-3 / r.grid.dz).round()).abs() < 1e-12);
        }
        assert_eq!(dimensions.len(), 3);
    }

    #[test]
    fn rejects_unknown_contradictory_unsupported_and_resource_inputs() {
        let initial = native("HEX_1P8MM", 1.8);
        for (pointer, replacement) in [
            ("/backend", json!("HFSS")),
            ("/schema", json!("metahawk.periodic_hex_screen_plan/1")),
            ("/geometry_mm/ly", json!(4.85)),
            ("/materials/screen/sigma_s_m", json!(5.8e7)),
            ("/boundaries/x/phase_rad", json!(1e-16)),
            ("/boundaries/k_parallel_per_m/0", json!(1e-16)),
            ("/ports/0/normal/2", json!(-1)),
            ("/resources/max_memory_bytes", json!(1)),
            ("/time/cfl", json!(1.0)),
            ("/time/steps", json!(1)),
            ("/accuracy/complex_amplitude", json!(0.01000001)),
            ("/modes/0/m", json!(i64::MIN)),
        ] {
            let mut v = initial.clone();
            *v.pointer_mut(pointer).unwrap() = replacement;
            assert!(Request::from_json(&v).is_err(), "{pointer}");
        }
        let mut v = initial.clone();
        v["unexplained_correction"] = json!(true);
        assert!(Request::from_json(&v)
            .unwrap_err()
            .contains("unknown field"));
        let mut v = initial.clone();
        v["modes"].as_array_mut().unwrap().pop();
        assert!(Request::from_json(&v)
            .unwrap_err()
            .contains("omits required"));
        let mut v = initial.clone();
        let duplicate = v["modes"][0].clone();
        v["modes"].as_array_mut().unwrap().push(duplicate);
        assert!(Request::from_json(&v)
            .unwrap_err()
            .contains("duplicate mode"));
    }

    #[test]
    fn supports_unequal_observation_offsets_without_changing_reference_faces() {
        let mut v = native("HEX_3P7MM", 3.7);
        v["ports"][0]["measurement_z_mm"] = json!(3.5);
        v["ports"][1]["measurement_z_mm"] = json!(-4.5);
        let r = Request::from_json(&v).unwrap();
        assert_eq!(r.port_offset_m, [0.003, 0.004]);
        assert_eq!(r.reference_z_m, [0.0005, -0.0005]);
        assert!(r.exterior.cpml_inner_z_m[0] > 0.0045 + r.exterior.source_gap_m);
    }

    #[test]
    fn rejects_exact_grazing_but_admits_supplied_cutoff_brackets() {
        let mut v = native("HEX_7P4MM", 7.4);
        let cutoff = C0 * 4. / (8.4e-3 * 3_f64.sqrt());
        v["frequencies_hz"] = json!([cutoff]);
        assert!(Request::from_json(&v).unwrap_err().contains("grazing"));
        v["frequencies_hz"] = json!([cutoff - 10e6, cutoff - 5e6, cutoff + 5e6, cutoff + 10e6]);
        assert!(Request::from_json(&v).is_ok());
    }
}
