//! Port representations beyond the rank-one uniform-current port, ported from
//! the frozen Python HARP solver (HARP-033 items 4 and 14):
//!
//! - [`distributed`]: the openEMS-compatible `distributed_edges` port
//!   (`antenna.compile_distributed_port`), its per-step Crank-Nicolson Norton
//!   edge update, the raw centre-line voltage / dual H-loop current probe and
//!   the staggered port DFT of `native/antenna_yee.hpp` and `antenna_cpu.cpp`.
//! - [`mode`]: the uniform tangential electric and single-trace port modes
//!   (`port_mode.compile_mode`).
//! - [`norton`]: same-step passive Norton loads (`norton_ports.NortonPorts`).
//! - [`aperture`]: finite Gaussian aperture projection (`aperture_ports`).
//! - [`multiport`]: RMS power waves and full-rank scattering extraction
//!   (`ports.py`, `multiport.py`).
//!
//! Index arrays are exact; elementwise arithmetic keeps the Python/NumPy and
//! native operation order. BLAS/LAPACK reductions (dot products, matrix
//! products, SVD and LU) are reproduced to rounding, not bitwise. Preparation
//! or a completed update is not scientific qualification.
use crate::{Error, Layout, physical::PhysicalMesh};
use serde_json::Value;

pub mod aperture;
pub mod distributed;
pub mod mode;
pub mod multiport;
pub mod norton;
pub mod numeric;

/// Legacy rank-one uniform current profile (`port_mode.LEGACY`).
pub const LEGACY: &str = "uniform_current_profile_v1";
/// Uniform tangential electric mode (`port_mode.UNIFORM_E`).
pub const UNIFORM_E: &str = "uniform_tangential_electric_mode_v1";
/// Single-mode tangential trace (`port_mode.SINGLE_TRACE`).
pub const SINGLE_TRACE: &str = "single_mode_tangential_trace_v1";
/// openEMS-compatible local edge resistors (Direct only).
pub const DISTRIBUTED_EDGES: &str = "distributed_edges";

/// Refusal with the Python reference's message text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortError {
    pub kind: Error,
    pub message: String,
}

impl PortError {
    pub fn new(kind: Error, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl core::fmt::Display for PortError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} ({:?})", self.message, self.kind)
    }
}

impl std::error::Error for PortError {}

pub type Result<T> = core::result::Result<T, PortError>;

pub(crate) fn fail<T>(kind: Error, message: &str) -> Result<T> {
    Err(PortError::new(kind, message))
}

/// Storage precision of a field or coefficient array (REAL in the native code).
pub trait Real: Copy + PartialEq + core::fmt::Debug + 'static {
    /// `np.finfo(dtype).eps` of the stored precision.
    const EPSILON: f64;
    fn to_f64(self) -> f64;
    /// Native `REAL(double)` conversion, round to nearest.
    fn from_f64(value: f64) -> Self;
}

impl Real for f32 {
    const EPSILON: f64 = f32::EPSILON as f64;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl Real for f64 {
    const EPSILON: f64 = f64::EPSILON;
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
}

/// Borrowed geometry/material view of the Python `AntennaMesh` fields a port
/// compiler reads. Full-length arrays; only the port's entries are read.
#[derive(Clone, Copy, Debug)]
pub struct PortMesh<'a> {
    pub axes: [&'a [f64]; 3],
    pub layout: Layout,
    /// Electric energy mass per electric state (ne).
    pub mass: &'a [f64],
    /// Magnetic metric per magnetic state (nh).
    pub sh: &'a [f64],
    /// Total electric loss rate (ne); used by the stale-plan binding check.
    pub loss: &'a [f64],
    pub pec: &'a [u8],
    pub copper_loss: &'a [f64],
    /// Lowered source edges (`mesh.port_indices`), in mesh order.
    pub port_indices: &'a [usize],
}

impl<'a> PortMesh<'a> {
    pub fn from_physical(mesh: &'a PhysicalMesh, port_indices: &'a [usize]) -> Self {
        Self {
            axes: [&mesh.axes[0], &mesh.axes[1], &mesh.axes[2]],
            layout: mesh.layout,
            mass: &mesh.mass,
            sh: &mesh.sh,
            loss: &mesh.loss,
            pec: &mesh.pec,
            copper_loss: &mesh.copper_loss,
            port_indices,
        }
    }

    pub fn ne(&self) -> usize {
        self.layout.count(true)
    }

    pub fn nh(&self) -> usize {
        self.layout.count(false)
    }

    pub(crate) fn validate(&self) -> Result<()> {
        self.layout
            .validate()
            .map_err(|kind| PortError::new(kind, "Port mesh layout is not a valid HARP layout"))?;
        let ne = self.ne();
        if self.mass.len() != ne
            || self.loss.len() != ne
            || self.pec.len() != ne
            || self.copper_loss.len() != ne
            || self.sh.len() != self.nh()
            || (0..3).any(|a| self.axes[a].len() != self.layout.v[a] as usize + 1)
        {
            return fail(Error::Shape, "Port mesh arrays do not match the layout");
        }
        Ok(())
    }
}

/// Python truthiness of a JSON value (`None`, `False`, `0`, empty are false).
pub fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn present(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| !v.is_null())
}

/// Python `repr` of a JSON scalar, as used in reference messages.
pub fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            let quote = if s.contains('\'') && !s.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut out = String::new();
            out.push(quote);
            for ch in s.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                        out.push_str(&format!("\\x{:02x}", c as u32))
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        other => other.to_string(),
    }
}

/// `antenna.port_representation_for`: the explicit source representation.
///
/// A canonical scene declares exactly one object port; its `representation`
/// (default [`LEGACY`]) is returned. Only `auxiliary_fixture="vacuum_pulse"`
/// is portless. Deviation: a non-string representation is refused here,
/// where the reference would return the raw value.
pub fn port_representation_for(case: &Value) -> Result<String> {
    let scene = case
        .get("scene")
        .ok_or_else(|| PortError::new(Error::Shape, "case.scene is required"))?;
    let ports = scene.get("ports");
    if let Some(marker) = present(case.get("auxiliary_fixture")) {
        if marker.as_str() != Some("vacuum_pulse") {
            return Err(PortError::new(
                Error::Shape,
                format!(
                    "Unknown auxiliary fixture declaration: {}",
                    python_repr(marker)
                ),
            ));
        }
        if ports.is_some_and(|p| p.as_array().is_none_or(|a| !a.is_empty())) {
            return fail(
                Error::Shape,
                "Explicit vacuum_pulse auxiliary fixture is portless; declared ports contradict it",
            );
        }
        return Ok(LEGACY.into());
    }
    let port = match ports.and_then(Value::as_array) {
        Some(list) if list.len() == 1 && list[0].is_object() => &list[0],
        _ => {
            return fail(
                Error::Shape,
                "Antenna scene requires exactly one declared port; only the explicit vacuum_pulse auxiliary fixture is portless",
            );
        }
    };
    match port.get("representation") {
        None => Ok(LEGACY.into()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => fail(Error::Shape, "Port representation must be a string"),
    }
}

/// The Evaluator's representation admission (`antenna.Evaluator.__init__`):
/// distributed edges are native Direct only, without a local response and
/// without the legacy midpoint power contract; port modes are Direct only.
pub fn admit_representation(case: &Value, mode: &str) -> Result<String> {
    let representation = port_representation_for(case)?;
    if representation == DISTRIBUTED_EDGES
        && (mode != "direct" || present(case.get("native_response")).is_some())
    {
        return fail(
            Error::Shape,
            "Distributed edge port currently requires native Direct propagation without a local response",
        );
    }
    if representation == DISTRIBUTED_EDGES
        && (truthy(case.get("power_outputs")) || truthy(case.get("qualification_surface_flux")))
    {
        return fail(
            Error::Shape,
            "Distributed raw V/H-loop observables do not admit legacy midpoint power/efficiency qualification",
        );
    }
    if (representation == UNIFORM_E || representation == SINGLE_TRACE) && mode != "direct" {
        return fail(
            Error::Shape,
            "Uniform tangential electric port currently requires Direct mode",
        );
    }
    Ok(representation)
}

/// Parse a JSON array of exactly `N` numbers.
pub(crate) fn number_array<const N: usize>(value: Option<&Value>) -> Option<[f64; N]> {
    let list = value?.as_array()?;
    if list.len() != N {
        return None;
    }
    let mut out = [0.; N];
    for (slot, item) in out.iter_mut().zip(list) {
        *slot = item.as_f64()?;
    }
    Some(out)
}

/// `np.unravel_index` of an electric state, plus one on transverse axes:
/// the node coordinates of the edge, and its component.
pub(crate) fn electric_nodes(layout: &Layout, index: usize) -> (usize, [usize; 3]) {
    let (c, mut q) = layout.decode(index, true);
    for (a, x) in q.iter_mut().enumerate() {
        if a != c {
            *x += 1;
        }
    }
    (c, q)
}

/// `np.diff(axis)` and the dual widths `r_[w0/2, (w[:-1]+w[1:])/2, w[-1]/2]`.
pub(crate) fn widths_and_duals(axis: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let widths: Vec<f64> = axis.windows(2).map(|w| w[1] - w[0]).collect();
    let mut duals = Vec::with_capacity(widths.len() + 1);
    duals.push(widths[0] / 2.);
    for w in widths.windows(2) {
        duals.push((w[0] + w[1]) / 2.);
    }
    duals.push(widths[widths.len() - 1] / 2.);
    (widths, duals)
}

/// `np.allclose(step, dt*(1+ca)/2, rtol=0, atol=8*eps*dt)` for one entry.
#[inline(always)]
pub(crate) fn crank_nicolson_close(step: f64, ca: f64, dt: f64, epsilon: f64) -> bool {
    (step - dt * (1. + ca) / 2.).abs() <= 8. * epsilon * dt
}
