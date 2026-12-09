//! Native HARP finite-copper edit family (`copper_edit_operator`).
//!
//! Exact discrete harmonic reduction of the native antenna update: Yee curls
//! with recursive CPML transfers at the staggered clocks, orthonormal modal
//! port lift, finite 50 ohm midpoint Thevenin port (or the distributed_edges
//! CN port), diagonal material loss with the cos(theta/2)/omega midpoint
//! factor and omega = 2 sin(theta/2)/dt. Prepared Debye poles contribute
//! their exact discrete polarization current on each electric edge.
//! Copper is a resolved finite-
//! conductivity volume with epsilon_r = mu_r = 1, so an edit changes only the
//! compiled loss vector; every other compiled part must be identical or the
//! design is routed to a fresh full solve. Values are per 1 V peak Thevenin
//! source; one-watt-incident phasors are the stored values times 20.
//!
//! The assembly consumes compiled meshes and port plans as arrays
//! (`CompiledMesh`, `PortMode`, `DistributedPort`); [`super::scene_context`]
//! builds them from a scene request through the Rust scene route
//! (`context_from_case`, the prepared-forward `context_from_evaluator` seam).
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::bank::{
    self, BankConfig, BuildOptions, COMPACT_KIND, EXACT_WEIGHTS, EditBank, EditDelta,
    ExactUnionWeights, FallbackRequest, FallbackResult, LinearOutputMap, OutputValue, Outputs,
    QuadraticOptions, QuadraticOutputMap, ResourceBudget, jf,
};
use super::dense::Trans;
use super::factor::{Factor, SparseLu};
use super::harmonic::{native_curl, stretched_curls};
use super::sparse::{Csr, cdiv, norm2, rc};
use super::{C64, EditError};
use crate::Layout;
use crate::dispersive_scene::PreparedDispersion;
use crate::physical::{EPS0, PhysicalMesh};

pub const DISTRIBUTED: &str = "distributed_edges";
pub const LEGACY: &str = "uniform_current_profile_v1";
pub const SCHEMA: &str = "metaclaw.harp-copper-edit-family/1";
pub const OPERATOR_BUILDER: &str = "copper_edit_operator/1: exact discrete harmonic reduction of the native antenna update (copper_frequency assembly)";
pub const FREQUENCY_HZ: f64 = 60e9;
pub const PLA_EPSILON_R: f64 = 2.57;
pub const PLA_TAN_DELTA: f64 = 0.015;
pub const COPPER_SIGMA_S_M: f64 = 58e6;
pub const SOURCE_VOLTAGE_V: f64 = 1.;
pub const SOURCE_RESISTANCE_OHM: f64 = 50.;
pub const MAP_NAMES: [&str; 5] = [
    "port_voltage",
    "field_samples",
    "radiated_power",
    "copper_power",
    "dielectric_power",
];
pub const COPPER_MAP_POLICY: &str = "union_excluded_fixed_plus_exact_compact_total";
pub const COPPER_MAP_NAME: &str = "copper_power";
pub const MU0: f64 = crate::physical::MU0;

/// a = (V + 50 I)/sqrt(400) with V + 50 I = 1 V.
pub fn incident_wave_sqrt_w() -> f64 {
    SOURCE_VOLTAGE_V / (8. * SOURCE_RESISTANCE_OHM).sqrt()
}
pub fn one_watt_scale() -> f64 {
    1. / incident_wave_sqrt_w()
}
pub fn incident_power_w() -> f64 {
    incident_wave_sqrt_w().powi(2)
}

/// Single-frequency conductivity equivalent of a constant loss tangent.
pub fn pla_conductivity(frequency_hz: f64, epsilon_r: f64, tan_delta: f64) -> f64 {
    2. * core::f64::consts::PI * frequency_hz * EPS0 * epsilon_r * tan_delta
}

/// Compiled antenna mesh arrays (Python `AntennaMesh`).
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledMesh {
    pub axes: [Vec<f64>; 3],
    pub layout: Layout,
    pub widths: Vec<f64>,
    pub sh: Vec<f64>,
    pub ie: Vec<f64>,
    pub mass: Vec<f64>,
    pub loss: Vec<f64>,
    pub copper_loss: Vec<f64>,
    pub dielectric_loss: Vec<f64>,
    /// Compact, overlap-weighted electric polarization from the Direct preparation.
    pub dispersive: Option<PreparedDispersion>,
    pub pec: Vec<u8>,
    pub port_indices: Vec<usize>,
    pub port_g: Vec<f64>,
    pub finite_conductor_model: Option<String>,
}

impl CompiledMesh {
    pub fn ne(&self) -> usize {
        self.layout.count(true)
    }
    pub fn nh(&self) -> usize {
        self.layout.count(false)
    }
    /// From the Rust physical preparation plus the compiled port edges and g.
    pub fn from_physical(mesh: &PhysicalMesh, port_indices: Vec<usize>, port_g: Vec<f64>) -> Self {
        Self {
            axes: mesh.axes.clone(),
            layout: mesh.layout,
            widths: mesh.widths.clone(),
            sh: mesh.sh.clone(),
            ie: mesh.ie.clone(),
            mass: mesh.mass.clone(),
            loss: mesh.loss.clone(),
            copper_loss: mesh.copper_loss.clone(),
            dielectric_loss: mesh.dielectric_loss.clone(),
            dispersive: None,
            pec: mesh.pec.clone(),
            port_indices,
            port_g,
            finite_conductor_model: None,
        }
    }
    pub fn validate(&self) -> Result<(), EditError> {
        self.layout
            .validate()
            .map_err(|_| EditError::value("compiled mesh layout is invalid"))?;
        let (ne, nh) = (self.ne(), self.nh());
        if let Some(poles) = &self.dispersive {
            poles
                .validate(ne)
                .map_err(|e| EditError::value(format!("invalid Debye preparation: {e:?}")))?;
        }
        let nw: usize = (0..3).map(|a| self.layout.v[a] as usize).sum();
        if self.ie.len() != ne
            || self.sh.len() != nh
            || self.widths.len() != nw
            || self.loss.len() != ne
            || self.copper_loss.len() != ne
            || self.dielectric_loss.len() != ne
            || self.pec.len() != ne
            || self.mass.len() != ne
            || self.port_g.len() != self.port_indices.len()
            || self.port_indices.iter().any(|&i| i >= ne)
            || (0..3).any(|a| self.axes[a].len() != self.layout.v[a] as usize + 1)
        {
            return Err(EditError::value(
                "compiled mesh arrays disagree with the layout",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PortMode {
    pub u: Vec<f64>,
    pub zero_indices: Vec<usize>,
}

/// Surface-admittance copper (rows = indices, row-major coupling indices x poles).
#[derive(Clone, Debug, PartialEq)]
pub struct CopperSurface {
    pub indices: Vec<usize>,
    pub poles_per_s: Vec<f64>,
    pub skin_coupling: Vec<f64>,
}

/// Compiled distributed_edges port plan (per port edge rate/drive/voltage; H loop).
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedPort {
    pub port_edge_rate: Vec<f64>,
    pub port_edge_drive: Vec<f64>,
    pub port_edge_voltage: Vec<f64>,
    pub port_loop_indices: Vec<usize>,
    pub port_loop_weights: Vec<f64>,
}

/// Field observer plan rows (point-major, then component order).
#[derive(Clone, Debug, PartialEq)]
pub struct FieldObserverPlan {
    pub scalar_count: usize,
    pub offsets: Vec<usize>,
    pub indices: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub magnetic: Vec<bool>,
    pub request: Value,
    pub implementation: String,
}

/// Closed-box power monitor probes and quadrature terms (ei, h0, h1, w0, w1, area).
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceMonitorPlan {
    pub indices: Vec<usize>,
    pub magnetic: Vec<bool>,
    pub scales: Vec<f64>,
    pub terms: Vec<[f64; 6]>,
    pub loss_start: usize,
    pub bounds_m: Vec<f64>,
    pub monitors: usize,
}

/// Compiled coefficients without a native trajectory.
#[derive(Clone, Debug)]
pub struct OperatorContext {
    pub case: Value,
    pub mesh: CompiledMesh,
    pub dt: f64,
    pub frequency: f64,
    pub profiles: Vec<f64>,
    pub g: Vec<f64>,
    pub port_mode: Option<PortMode>,
    pub copper_surface: Option<CopperSurface>,
    pub distributed_port: Option<DistributedPort>,
    pub cpml: Value,
    pub source: String,
    pub material_law: Value,
    pub surface: Option<SurfaceMonitorPlan>,
    pub field_plan: Option<FieldObserverPlan>,
    pub timings: Map<String, Value>,
}

impl OperatorContext {
    /// The declared representation of the first scene port (legacy when absent).
    pub fn declared_representation(&self) -> String {
        self.case["scene"]["ports"][0]["representation"]
            .as_str()
            .unwrap_or(LEGACY)
            .to_string()
    }
    pub fn has_ports(&self) -> bool {
        self.case["scene"]["ports"]
            .as_array()
            .is_some_and(|p| !p.is_empty())
    }
    pub fn portless(&self) -> bool {
        !self.case["auxiliary_fixture"].is_null()
    }
}

/// Admit only the frozen 60 GHz copper/PLA law (every used material checked).
pub fn material_law_record(scene: &Value, frequency_hz: f64) -> Result<Value, EditError> {
    let conductors = scene["conductors"].as_array().cloned().unwrap_or_default();
    let dielectrics = scene["dielectrics"].as_array().cloned().unwrap_or_default();
    if conductors
        .iter()
        .any(|b| b["constitutive_model"] != "finite_conductivity")
    {
        return Err(EditError::family(
            "family admits finite-conductivity conductors only; PEC conductors are not a copper edit family",
        ));
    }
    let ids = |list: &[Value]| -> std::collections::BTreeSet<String> {
        list.iter()
            .filter_map(|b| b["material_id"].as_str().map(str::to_string))
            .collect()
    };
    let conductor_ids = ids(&conductors);
    let dielectric_ids = ids(&dielectrics);
    let collision: Vec<&String> = conductor_ids.intersection(&dielectric_ids).collect();
    if !collision.is_empty() {
        return Err(EditError::family(format!(
            "material ids {collision:?} are used by both conductors and dielectrics; copper and PLA laws must be disjoint"
        )));
    }
    let mut declared: Vec<(String, Value)> = Vec::new();
    for material in scene["materials"].as_array().cloned().unwrap_or_default() {
        let id = material["id"].as_str().unwrap_or_default().to_string();
        if declared.iter().any(|(k, _)| *k == id) {
            return Err(EditError::family(format!("duplicate material id {id:?}")));
        }
        declared.push((id, material));
    }
    let declared_ids: std::collections::BTreeSet<String> =
        declared.iter().map(|(k, _)| k.clone()).collect();
    let used: std::collections::BTreeSet<String> =
        conductor_ids.union(&dielectric_ids).cloned().collect();
    let missing: Vec<&String> = used.difference(&declared_ids).collect();
    if !missing.is_empty() {
        return Err(EditError::family(format!(
            "materials {missing:?} are referenced but not declared"
        )));
    }
    let unused: Vec<&String> = declared_ids.difference(&used).collect();
    if !unused.is_empty() {
        return Err(EditError::family(format!(
            "materials {unused:?} are declared but used by no conductor or dielectric; unexpected law in the frozen family"
        )));
    }
    let expected = pla_conductivity(frequency_hz, PLA_EPSILON_R, PLA_TAN_DELTA);
    let mut rows = Vec::new();
    for (id, material) in &declared {
        let kind = material["loss"]["kind"].as_str();
        if kind != Some("conductivity") {
            return Err(EditError::family(format!(
                "material {id:?}: the 60 GHz family needs a lowered conductivity law, not {kind:?}"
            )));
        }
        let (sigma, epsilon, mu) = (
            material["loss"]["sigma_s_m"].as_f64(),
            material["epsilon_r"].as_f64(),
            material["mu_r"].as_f64(),
        );
        let (Some(sigma), Some(epsilon), Some(mu)) = (sigma, epsilon, mu) else {
            return Err(EditError::family(format!(
                "material {id:?}: finite scalar epsilon_r > 0, mu_r and sigma_s_m >= 0 required; tensor laws are not admitted"
            )));
        };
        if !(sigma.is_finite() && epsilon.is_finite() && mu.is_finite())
            || epsilon <= 0.
            || sigma < 0.
        {
            return Err(EditError::family(format!(
                "material {id:?}: finite scalar epsilon_r > 0, mu_r and sigma_s_m >= 0 required; tensor laws are not admitted"
            )));
        }
        let role = if conductor_ids.contains(id) {
            "conductor"
        } else {
            "dielectric"
        };
        let mut row = json!({"id": id, "role": role, "epsilon_r": epsilon, "mu_r": mu, "sigma_s_m": sigma,
            "implied_tan_delta_at_frequency": sigma / (2. * core::f64::consts::PI * frequency_hz * EPS0 * epsilon)});
        if role == "conductor" {
            if sigma != COPPER_SIGMA_S_M || epsilon != 1. || mu != 1. {
                return Err(EditError::family(format!(
                    "conductor material {id:?}: nominal smooth copper 58 MS/m with epsilon_r = mu_r = 1 required; got sigma {sigma}, epsilon_r {epsilon}, mu_r {mu}"
                )));
            }
            row["check"] = json!("sigma == 58e6 exactly; epsilon_r == mu_r == 1");
        } else {
            if epsilon != PLA_EPSILON_R || mu != 1. {
                return Err(EditError::family(format!(
                    "dielectric material {id:?}: the frozen PLA law requires epsilon_r 2.57 and mu_r 1; got epsilon_r {epsilon}, mu_r {mu}"
                )));
            }
            if (sigma - expected).abs() > 1e-9 * sigma.abs().max(expected.abs()) {
                return Err(EditError::family(format!(
                    "PLA material {id:?}: sigma {sigma} differs from 2*pi*f*eps0*er*tan_delta = {expected} (tan_delta {PLA_TAN_DELTA} at {frequency_hz} Hz)"
                )));
            }
            row["check"] = json!(
                "epsilon_r == 2.57; mu_r == 1; sigma == 2*pi*f*eps0*2.57*0.015 within 1e-9 relative"
            );
        }
        rows.push(row);
    }
    Ok(
        json!({"frequency_hz": frequency_hz, "materials": rows, "copper_sigma_s_m": COPPER_SIGMA_S_M, "pla_sigma_s_m": expected,
        "conductor_material_ids": conductor_ids, "dielectric_material_ids": dielectric_ids,
        "pla_rule": "every dielectric is PLA with sigma = 2*pi*f*eps0*2.57*0.015 at exactly 60 GHz; other frequencies need their own lowered law"}),
    )
}

// ---------------------------------------------------------------------------
// Exact discrete operator
// ---------------------------------------------------------------------------

/// Distributed port functionals in reduced coordinates.
#[derive(Clone, Debug)]
pub struct DistributedFunctionals {
    pub voltage: Vec<f64>,
    pub current: Vec<C64>,
}

#[derive(Clone, Debug)]
pub struct DiscreteOperator {
    pub frequency: f64,
    pub dt: f64,
    pub theta: f64,
    pub omega: f64,
    pub cosine: f64,
    pub ch: Csr<C64>,
    pub ce: Csr<C64>,
    pub hh: Csr<C64>,
    pub he: Csr<C64>,
    pub lift: Csr<f64>,
    pub free: Vec<usize>,
    pub reduced_index: Vec<i64>,
    pub modal_coordinate: Option<usize>,
    pub projected_g: Option<Vec<f64>>,
    /// Native normalized conductivity plus any harmonic surface and polarization currents per E.
    pub loss: Vec<C64>,
    pub matrix: Csr<C64>,
    pub rhs: Vec<C64>,
    pub timings: Map<String, Value>,
    pub distributed: Option<DistributedFunctionals>,
    pub representation: String,
}

impl DiscreteOperator {
    pub fn n(&self) -> usize {
        self.matrix.nrows
    }
    /// Diagonal entry per unit loss rate on a unit lift column: i cos(theta/2)/omega.
    pub fn loss_factor(&self) -> C64 {
        C64::new(0., self.cosine / self.omega)
    }
    pub fn electric(&self, reduced: &[C64]) -> Vec<C64> {
        self.lift.matvec_c(reduced)
    }
    pub fn magnetic(&self, electric: &[C64]) -> Vec<C64> {
        let denominator = C64::new(0., self.omega);
        self.ch
            .matvec_c(electric)
            .iter()
            .map(|v| cdiv(-v, denominator))
            .collect()
    }
    pub fn port_voltage(&self, reduced: &[C64]) -> C64 {
        if let Some(d) = &self.distributed {
            return d.voltage.iter().zip(reduced).map(|(a, b)| rc(*a, *b)).sum();
        }
        let g = self.projected_g.as_deref().unwrap_or(&[]);
        let dot: C64 = g.iter().zip(reduced).map(|(a, b)| rc(*a, *b)).sum();
        rc(self.cosine, dot)
    }
    pub fn port_current(&self, reduced: &[C64]) -> C64 {
        if let Some(d) = &self.distributed {
            return d.current.iter().zip(reduced).map(|(a, b)| a * b).sum();
        }
        (C64::new(1., 0.) - self.port_voltage(reduced)) / SOURCE_RESISTANCE_OHM
    }
    /// Power-wave reflection; legacy 2V - 1 (V + 50 I = 1), distributed (V - 50 I)/(V + 50 I).
    pub fn s11(&self, reduced: &[C64]) -> C64 {
        if self.distributed.is_none() {
            return rc(2., self.port_voltage(reduced)) - C64::new(1., 0.);
        }
        observables_s11(
            self.port_voltage(reduced),
            self.port_current(reduced),
            SOURCE_RESISTANCE_OHM,
        )
    }
    pub fn relative_residual(&self, reduced: &[C64]) -> f64 {
        let ax = self.matrix.matvec_c(reduced);
        let r: Vec<C64> = ax.iter().zip(&self.rhs).map(|(a, b)| a - b).collect();
        norm2(&r) / norm2(&self.rhs)
    }
    pub fn bytes(&self) -> usize {
        self.ch.scipy_bytes()
            + self.ce.scipy_bytes()
            + self.hh.scipy_bytes()
            + self.he.scipy_bytes()
            + self.lift.scipy_bytes()
            + self.matrix.scipy_bytes()
    }
}

/// antenna_observables.observables(...)["s11"] for one port.
pub fn observables_s11(v: C64, i: C64, z0: f64) -> C64 {
    let zi = rc(z0, i);
    let scale = v.norm().max(zi.norm());
    if !(scale > 0.) {
        return C64::new(f64::NAN, 0.);
    }
    let vn = cdiv(v, C64::new(scale, 0.));
    let zn = cdiv(zi, C64::new(scale, 0.));
    let incident = vn + zn;
    if incident.norm() > 0.
        && v.re.is_finite()
        && v.im.is_finite()
        && i.re.is_finite()
        && i.im.is_finite()
    {
        cdiv(vn - zn, incident)
    } else {
        C64::new(f64::NAN, 0.)
    }
}

/// Free/modal lift of copper_frequency.solve: (lift, free, reduced_index, modal coordinate).
pub fn constrained_lift(
    context: &OperatorContext,
) -> Result<(Csr<f64>, Vec<usize>, Vec<i64>, Option<usize>), EditError> {
    let mesh = &context.mesh;
    let ne = mesh.ne();
    let mut free: Vec<usize> = (0..ne).filter(|&i| mesh.pec[i] == 0).collect();
    let mut reduced_index = vec![-1i64; ne];
    match &context.port_mode {
        None => {
            for (k, &i) in free.iter().enumerate() {
                reduced_index[i] = k as i64;
            }
            let ones = vec![1.; free.len()];
            let cols: Vec<usize> = (0..free.len()).collect();
            Ok((
                Csr::from_triplets(ne, free.len(), &free, &cols, &ones),
                free,
                reduced_index,
                None,
            ))
        }
        Some(mode) => {
            let mut excluded = vec![false; ne];
            for &i in mesh.port_indices.iter().chain(&mode.zero_indices) {
                if i < ne {
                    excluded[i] = true;
                }
            }
            free.retain(|&i| !excluded[i]);
            if mode.u.len() != mesh.port_indices.len() {
                return Err(EditError::value(
                    "modal u length differs from the port edges",
                ));
            }
            let norm = mode.u.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut rows = free.clone();
            rows.extend_from_slice(&mesh.port_indices);
            let mut cols: Vec<usize> = (0..free.len()).collect();
            cols.extend(std::iter::repeat_n(free.len(), mode.u.len()));
            let mut vals = vec![1.; free.len()];
            vals.extend(mode.u.iter().map(|v| v / norm));
            for (k, &i) in free.iter().enumerate() {
                reduced_index[i] = k as i64;
            }
            for &i in &mesh.port_indices {
                reduced_index[i] = -2;
            }
            for &i in &mode.zero_indices {
                reduced_index[i] = -3;
            }
            let modal = free.len();
            Ok((
                Csr::from_triplets(ne, free.len() + 1, &rows, &cols, &vals),
                free,
                reduced_index,
                Some(modal),
            ))
        }
    }
}

/// Add the midpoint polarization current to the native conductivity rate.
/// With z=exp(i theta), Direct's P' = a P + b(E' + E) gives
/// P/E = b(z+1)/(z-a) = 2b / ((1-a) + i(1+a)tan(theta/2)).
/// Differencing P at the same midpoint as conductivity multiplies this
/// susceptibility by i * 2 tan(theta/2)/dt.
pub(super) fn add_polarization_current(
    loss: &mut [C64],
    poles: &PreparedDispersion,
    effective_omega: f64,
    dt: f64,
) {
    let tan_half = effective_omega * (dt / 2.);
    for (row, &edge) in poles.indices.iter().enumerate() {
        let mut susceptibility = C64::new(0., 0.);
        for q in poles.offsets[row]..poles.offsets[row + 1] {
            let a = poles.a[q];
            susceptibility += cdiv(
                C64::new(2. * poles.b[q], 0.),
                C64::new(1. - a, (1. + a) * tan_half),
            );
        }
        loss[edge] += C64::new(0., effective_omega) * susceptibility;
    }
}

/// Same assembly as copper_frequency.solve, with the prepared Direct material response.
pub fn assemble_operator(context: &OperatorContext) -> Result<DiscreteOperator, EditError> {
    let started = Instant::now();
    let mesh = &context.mesh;
    mesh.validate()?;
    let theta = 2. * core::f64::consts::PI * context.frequency * context.dt;
    if !theta.is_finite() || !(0. < theta && theta < core::f64::consts::PI) {
        return Err(EditError::family(
            "positive frequency below the discrete Nyquist limit required",
        ));
    }
    let omega = 2. * (theta / 2.).sin() / context.dt;
    let cosine = (theta / 2.).cos();
    let effective = omega / cosine;
    let declared = context.declared_representation();
    if (declared == DISTRIBUTED) != context.distributed_port.is_some() {
        return Err(EditError::family(format!(
            "declared {declared} port and compiled distributed plan disagree; a distributed_edges case needs its plan in the context (pec_toggle_bank.operator_context)"
        )));
    }
    if context.distributed_port.is_some() && context.port_mode.is_some() {
        return Err(EditError::family(
            "the distributed_edges port has no modal lift",
        ));
    }
    let curl = native_curl(&mesh.layout, &mesh.ie, &mesh.sh, &mesh.widths)?;
    let curls = stretched_curls(
        &mesh.layout,
        &curl,
        &context.profiles,
        context.dt,
        context.frequency,
    )?;
    let (lift, free, reduced_index, modal) = constrained_lift(context)?;
    let ne = mesh.ne();
    let mut g = vec![0.; ne];
    if context.g.len() != mesh.port_indices.len() {
        return Err(EditError::value(
            "port g length differs from the port edges",
        ));
    }
    for (k, &i) in mesh.port_indices.iter().enumerate() {
        g[i] = context.g[k];
    }
    let mut loss: Vec<C64> = mesh.loss.iter().map(|&v| C64::new(v, 0.)).collect();
    if let Some(poles) = &mesh.dispersive {
        add_polarization_current(&mut loss, poles, effective, context.dt);
    }
    if let Some(surface) = &context.copper_surface {
        let q = surface.poles_per_s.len();
        for (r, &i) in surface.indices.iter().enumerate() {
            let mut sum = C64::new(0., 0.);
            for k in 0..q {
                let s = surface.skin_coupling[r * q + k];
                sum += cdiv(
                    C64::new(s * s, 0.),
                    C64::new(surface.poles_per_s[k], effective),
                );
            }
            loss[i] += sum;
        }
    }
    let lift_c = lift.to_complex();
    let lift_t = lift_c.transpose();
    let nr = lift.ncols;
    let curlcurl = lift_t.matmul(&curls.ce).matmul(&curls.ch).matmul(&lift_c);
    let inv_omega2 = 1. / (omega * omega);
    let factor = cdiv(C64::new(0., cosine), C64::new(omega, 0.));
    let diagonal: Vec<C64> = loss.iter().map(|l| factor * l).collect();
    let material = lift_t.matmul(&Csr::diag(&diagonal)).matmul(&lift_c);
    let mut operator = curlcurl
        .scale(C64::new(inv_omega2, 0.))
        .sub(&Csr::identity(nr))
        .add(&material);
    let (projected_g, rhs, distributed) = match &context.distributed_port {
        None => {
            let pg: Vec<f64> = lift
                .transpose()
                .matvec_c(&g.iter().map(|&v| C64::new(v, 0.)).collect::<Vec<_>>())
                .iter()
                .map(|v| v.re)
                .collect();
            let k = cdiv(
                C64::new(0., cosine),
                C64::new(omega * SOURCE_RESISTANCE_OHM, 0.),
            );
            let support: Vec<usize> = (0..nr).filter(|&i| pg[i] != 0.).collect();
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            for &i in &support {
                for &j in &support {
                    rows.push(i);
                    cols.push(j);
                    vals.push(rc(pg[i] * pg[j], k));
                }
            }
            operator = operator.add(&Csr::from_triplets(nr, nr, &rows, &cols, &vals));
            let scale = C64::new(omega * SOURCE_RESISTANCE_OHM, 0.);
            let rhs: Vec<C64> = pg.iter().map(|&v| cdiv(C64::new(0., v), scale)).collect();
            (Some(pg), rhs, None)
        }
        Some(plan) => {
            let mut rate = vec![0.; ne];
            let mut drive = vec![0.; ne];
            let mut voltage = vec![0.; ne];
            for (k, &i) in mesh.port_indices.iter().enumerate() {
                rate[i] = plan.port_edge_rate[k];
                drive[i] = plan.port_edge_drive[k];
                voltage[i] = plan.port_edge_voltage[k];
            }
            let mut loop_h = vec![0.; mesh.nh()];
            for (&i, &w) in plan.port_loop_indices.iter().zip(&plan.port_loop_weights) {
                loop_h[i] += w;
            }
            let rate_diag: Vec<C64> = rate.iter().map(|&r| factor * r).collect();
            operator = operator.add(&lift_t.matmul(&Csr::diag(&rate_diag)).matmul(&lift_c));
            let real = |v: &[f64]| v.iter().map(|&x| C64::new(x, 0.)).collect::<Vec<_>>();
            let projected_drive = lift_t.matvec_c(&real(&drive));
            let w = C64::new(omega, 0.);
            let rhs: Vec<C64> = projected_drive
                .iter()
                .map(|v| cdiv(C64::new(0., 1.) * v, w))
                .collect();
            let chl = curls.ch.transpose().matvec_c(&real(&loop_h));
            let current: Vec<C64> = lift_t
                .matvec_c(&chl)
                .iter()
                .map(|v| cdiv(-v, C64::new(0., omega)))
                .collect();
            let vf: Vec<f64> = lift_t
                .matvec_c(&real(&voltage))
                .iter()
                .map(|v| v.re)
                .collect();
            (
                None,
                rhs,
                Some(DistributedFunctionals {
                    voltage: vf,
                    current,
                }),
            )
        }
    };
    if rhs.iter().all(|v| *v == C64::new(0., 0.)) {
        return Err(EditError::family(
            "the projected source is zero; the port is not represented in the reduced coordinates",
        ));
    }
    let mut timings = Map::new();
    timings.insert("assembly_s".into(), json!(started.elapsed().as_secs_f64()));
    Ok(DiscreteOperator {
        frequency: context.frequency,
        dt: context.dt,
        theta,
        omega,
        cosine,
        ch: curls.ch,
        ce: curls.ce,
        hh: curls.hh,
        he: curls.he,
        lift,
        free,
        reduced_index,
        modal_coordinate: modal,
        projected_g,
        loss,
        matrix: operator,
        rhs,
        timings,
        distributed,
        representation: declared,
    })
}

/// One fresh sparse LU of the complete assembled operator; charged by the caller.
pub fn direct_sparse_solve(
    operator: &DiscreteOperator,
    ordering: &str,
) -> Result<(Vec<C64>, Value), EditError> {
    let started = Instant::now();
    let factor = SparseLu::factorize(&operator.matrix, ordering)?;
    let factorization_s = started.elapsed().as_secs_f64();
    let began = Instant::now();
    let reduced = factor.solve(&operator.rhs, Trans::N)?;
    let backsolve_s = began.elapsed().as_secs_f64();
    let residual = operator.relative_residual(&reduced);
    let storage = factor.storage(operator.matrix.nnz());
    Ok((
        reduced,
        json!({"factorization_s": factorization_s, "backsolve_s": backsolve_s, "relative_residual": residual,
        "ordering_s": factor.ordering_s, "numeric_s": factor.numeric_s,
        "symbolic_s": factor.symbolic_s, "threads": factor.threads,
        "peak_bytes_estimated": factor.peak_bytes_estimated, "numeric_backend": factor.numeric_backend,
        "factor_nnz": storage.factor_nnz_measured, "factor_bytes": storage.factor_bytes_measured,
        "ordering": factor.ordering, "requested_ordering": ordering, "dimension": operator.n()}),
    ))
}

// ---------------------------------------------------------------------------
// Compiled-design comparison and the family
// ---------------------------------------------------------------------------

/// Which compiled parts differ; the family admits only loss (copper) changes.
#[derive(Clone, Debug)]
pub struct CompiledComparison {
    pub unchanged_parts: BTreeMap<String, bool>,
    pub differing_parts: Vec<String>,
    pub delta_loss: Vec<f64>,
    pub delta_copper: Vec<f64>,
    pub record: Value,
}

pub fn compare_compiled(base: &CompiledMesh, other: &CompiledMesh) -> CompiledComparison {
    let mut parts = BTreeMap::new();
    parts.insert("axes".to_string(), base.axes == other.axes);
    parts.insert("layout".into(), base.layout == other.layout);
    parts.insert("widths".into(), base.widths == other.widths);
    parts.insert("sh".into(), base.sh == other.sh);
    parts.insert("ie".into(), base.ie == other.ie);
    parts.insert("mass".into(), base.mass == other.mass);
    parts.insert("pec".into(), base.pec == other.pec);
    parts.insert(
        "port_indices".into(),
        base.port_indices == other.port_indices,
    );
    parts.insert("port_g".into(), base.port_g == other.port_g);
    parts.insert(
        "dielectric_loss".into(),
        base.dielectric_loss == other.dielectric_loss && base.dispersive == other.dispersive,
    );
    parts.insert(
        "dimensions".into(),
        base.ne() == other.ne() && base.nh() == other.nh(),
    );
    let mut differing: Vec<String> = parts
        .iter()
        .filter(|(_, v)| !**v)
        .map(|(k, _)| k.clone())
        .collect();
    let mut record = json!({"unchanged_parts": parts, "differing_parts": differing});
    if !differing.is_empty() {
        return CompiledComparison {
            unchanged_parts: parts,
            differing_parts: differing,
            delta_loss: Vec::new(),
            delta_copper: Vec::new(),
            record,
        };
    }
    let delta_loss: Vec<f64> = other
        .loss
        .iter()
        .zip(&base.loss)
        .map(|(a, b)| a - b)
        .collect();
    let delta_copper: Vec<f64> = other
        .copper_loss
        .iter()
        .zip(&base.copper_loss)
        .map(|(a, b)| a - b)
        .collect();
    let max_abs = |v: &[f64]| v.iter().map(|x| x.abs()).fold(0f64, f64::max);
    let scale = max_abs(&base.loss).max(max_abs(&other.loss)).max(1.);
    let discrepancy = delta_loss
        .iter()
        .zip(&delta_copper)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    let tolerance = 64. * f64::EPSILON * scale;
    let consistent = discrepancy <= tolerance;
    let status = if discrepancy == 0. {
        "exact"
    } else if consistent {
        "roundoff_within_tolerance"
    } else {
        "exceeds_tolerance"
    };
    if let Some(map) = record.as_object_mut() {
        map.insert("loss_change_is_copper_only".into(), json!(consistent));
        map.insert(
            "copper_delta_max_abs_discrepancy".into(),
            json!(discrepancy),
        );
        map.insert("copper_delta_tolerance".into(), json!(tolerance));
        map.insert("copper_delta_scale".into(), json!(scale));
        map.insert("copper_delta_status".into(), json!(status));
        map.insert("copper_delta_rule".into(), json!("|delta_loss - delta_copper_loss| <= 64 eps max|loss|; status exact only when the measured discrepancy is zero"));
        map.insert(
            "changed_dof_count".into(),
            json!(delta_loss.iter().filter(|v| **v != 0.).count()),
        );
        map.insert(
            "added_dof_count".into(),
            json!(delta_loss.iter().filter(|v| **v > 0.).count()),
        );
        map.insert(
            "removed_dof_count".into(),
            json!(delta_loss.iter().filter(|v| **v < 0.).count()),
        );
        map.insert(
            "minimum_total_loss_rate".into(),
            json!(other.loss.iter().cloned().fold(0f64, f64::min)),
        );
    }
    if !consistent {
        differing = vec!["loss_change_not_copper_only".into()];
        record["differing_parts"] = json!(differing);
    }
    CompiledComparison {
        unchanged_parts: parts,
        differing_parts: differing,
        delta_loss,
        delta_copper,
        record,
    }
}

/// One candidate as the Rust caller supplies it: its compiled mesh and its case-invariant view.
#[derive(Clone, Debug)]
pub struct CandidateCase {
    pub mesh: CompiledMesh,
    /// Sorted-key JSON of the case invariants (Python `_invariant_case_view`), compared verbatim.
    pub invariant_view: String,
    pub finite_conductor: bool,
    pub payload: Option<Value>,
}

/// Per-design compile record (`compile_design`).
#[derive(Clone, Debug)]
pub struct DesignRecord {
    pub design_id: String,
    pub supported: bool,
    pub reasons: Vec<String>,
    pub support_native: Vec<usize>,
    pub support_reduced: Vec<i64>,
    pub delta_loss_support: Vec<f64>,
    pub copper_loss_support: Vec<f64>,
    pub comparison: Value,
    pub minimum_total_loss_rate: f64,
    pub compile_s: f64,
}

#[derive(Clone, Debug)]
pub struct DesignRow {
    pub payload: Option<Value>,
    pub d: Vec<C64>,
    pub delta_loss: Vec<f64>,
    pub support_count: usize,
    pub added_dof_count: usize,
    pub removed_dof_count: usize,
    pub minimum_total_loss_rate: f64,
    pub compile_s: f64,
    pub copper_delta_status: String,
    pub copper_delta_max_abs_discrepancy: f64,
    pub copper_delta_tolerance: f64,
    pub union_copper_weight: Vec<f64>,
    pub exact_zero_states: usize,
    pub positive_union_states: usize,
    pub smallest_positive_union_weight: Option<f64>,
}

/// Weight-space twin of the compiled copper-delta tolerance: 32 eps max|loss| (coherence bound, never a cutoff).
pub fn copper_weight_roundoff_tolerance(mesh: &CompiledMesh) -> f64 {
    32. * f64::EPSILON
        * mesh
            .loss
            .iter()
            .map(|v| v.abs())
            .fold(0f64, f64::max)
            .max(1.)
}

/// Frozen baseline operator plus the union of every declared candidate's compiled loss change.
pub struct CopperEditFamily {
    pub baseline_design_id: String,
    pub context: OperatorContext,
    pub operator: DiscreteOperator,
    pub invariant_view: String,
    pub designs: BTreeMap<String, DesignRow>,
    pub union_native: Vec<usize>,
    pub union_reduced: Vec<usize>,
    pub identity: Option<Value>,
    pub token: Option<String>,
    pub timings: Map<String, Value>,
}

impl CopperEditFamily {
    pub fn new(
        context: OperatorContext,
        invariant_view: String,
        baseline_design_id: &str,
    ) -> Result<Self, EditError> {
        let started = Instant::now();
        let operator = assemble_operator(&context)?;
        let mut timings = Map::new();
        timings.insert("context_s".into(), Value::Object(context.timings.clone()));
        timings.insert(
            "operator_assembly_s".into(),
            operator.timings["assembly_s"].clone(),
        );
        timings.insert(
            "family_init_s".into(),
            json!(started.elapsed().as_secs_f64()),
        );
        Ok(Self {
            baseline_design_id: baseline_design_id.into(),
            context,
            operator,
            invariant_view,
            designs: BTreeMap::new(),
            union_native: Vec::new(),
            union_reduced: Vec::new(),
            identity: None,
            token: None,
            timings,
        })
    }

    fn check_support(&self, native: &[usize]) -> (Vec<i64>, Vec<String>) {
        let reduced: Vec<i64> = native
            .iter()
            .map(|&i| self.operator.reduced_index[i])
            .collect();
        let mut problems = Vec::new();
        if reduced.contains(&-1) {
            problems.push(
                "edit touches constrained (PEC) electric states that the lift omits".to_string(),
            );
        }
        if reduced.contains(&-2) {
            problems.push("edit touches the driven modal port edges".into());
        }
        if reduced.contains(&-3) {
            problems.push("edit touches the modal zero-transverse port edges".into());
        }
        if self.context.port_mode.is_none()
            && native
                .iter()
                .any(|i| self.context.mesh.port_indices.contains(i))
        {
            problems.push("edit touches the finite port source edges".into());
        }
        if let Some(surface) = &self.context.copper_surface
            && native.iter().any(|i| surface.indices.contains(i))
        {
            problems.push(
                "edit touches surface-admittance copper states; a volume delta cannot represent it"
                    .into(),
            );
        }
        (reduced, problems)
    }

    /// Compile one candidate against the baseline; never mutates the union.
    pub fn compile_design(&self, design_id: &str, case: &CandidateCase) -> DesignRecord {
        let started = Instant::now();
        let mut record = DesignRecord {
            design_id: design_id.into(),
            supported: false,
            reasons: Vec::new(),
            support_native: Vec::new(),
            support_reduced: Vec::new(),
            delta_loss_support: Vec::new(),
            copper_loss_support: Vec::new(),
            comparison: Value::Null,
            minimum_total_loss_rate: 0.,
            compile_s: 0.,
        };
        if case.finite_conductor {
            record
                .reasons
                .push("surface-admittance copper model differs from the volume family".into());
        }
        if case.invariant_view != self.invariant_view {
            record.reasons.push("case invariants differ (materials, dielectrics, port, mesh axes, boundary, frequency, dt, candidate or monitors)".into());
        }
        if !record.reasons.is_empty() {
            record.compile_s = started.elapsed().as_secs_f64();
            return record;
        }
        if let Err(error) = case.mesh.validate() {
            record.reasons.push(format!(
                "compile_scene rejected the candidate: {}",
                error.message
            ));
            record.compile_s = started.elapsed().as_secs_f64();
            return record;
        }
        let comparison = compare_compiled(&self.context.mesh, &case.mesh);
        if !comparison.differing_parts.is_empty() {
            record.reasons.push(format!(
                "compiled operator parts other than copper loss changed: {}",
                comparison.differing_parts.join(", ")
            ));
            record.comparison = json!({"unchanged_parts": comparison.unchanged_parts, "differing_parts": comparison.differing_parts});
            record.compile_s = started.elapsed().as_secs_f64();
            return record;
        }
        let support: Vec<usize> = (0..comparison.delta_loss.len())
            .filter(|&i| comparison.delta_loss[i] != 0.)
            .collect();
        let (reduced, problems) = self.check_support(&support);
        record.reasons.extend(problems);
        let baseline = &self.context.mesh.loss;
        let minimum = support
            .iter()
            .map(|&i| baseline[i] + comparison.delta_loss[i])
            .fold(0f64, f64::min);
        let max_baseline = baseline.iter().cloned().fold(0f64, f64::max).max(1.);
        if minimum < -64. * f64::EPSILON * max_baseline {
            record.reasons.push(format!(
                "negative total loss rate {minimum} after the edit; removal exceeds the finite-copper baseline"
            ));
        }
        record.delta_loss_support = support.iter().map(|&i| comparison.delta_loss[i]).collect();
        record.copper_loss_support = support.iter().map(|&i| case.mesh.copper_loss[i]).collect();
        record.support_native = support;
        record.support_reduced = reduced;
        record.comparison = comparison.record;
        record.minimum_total_loss_rate = minimum;
        record.supported = record.reasons.is_empty();
        record.compile_s = started.elapsed().as_secs_f64();
        record
    }

    fn union_copper_weights(&self, support_native: &[usize], copper_support: &[f64]) -> Vec<f64> {
        let mut weights: Vec<f64> = self
            .union_native
            .iter()
            .map(|&i| 0.5 * self.context.mesh.copper_loss[i])
            .collect();
        for (native, copper) in support_native.iter().zip(copper_support) {
            if let Ok(position) = self.union_native.binary_search(native) {
                weights[position] = 0.5 * copper;
            }
        }
        weights
    }

    fn exact_weights(
        &self,
        design_id: &str,
        weights: &[f64],
        source: &str,
    ) -> Result<BTreeMap<String, ExactUnionWeights>, EditError> {
        let token = self.token.clone().unwrap_or_default();
        Ok([(
            COPPER_MAP_NAME.to_string(),
            ExactUnionWeights::new(COPPER_MAP_NAME, weights, &token, design_id, source)?,
        )]
        .into_iter()
        .collect())
    }

    /// Compile every declared candidate, freeze the union and the structural identity.
    pub fn prepare(&mut self, candidates: &[(String, CandidateCase)]) -> Result<Value, EditError> {
        let started = Instant::now();
        if candidates.is_empty() {
            return Err(EditError::family(
                "prepare needs a nonempty mapping design_id -> compiled case",
            ));
        }
        if candidates
            .iter()
            .any(|(id, _)| *id == self.baseline_design_id)
        {
            return Err(EditError::family(
                "the baseline design is implicit; do not list it as a candidate",
            ));
        }
        let mut records = Vec::new();
        let mut union = std::collections::BTreeSet::new();
        for (design_id, case) in candidates {
            let record = self.compile_design(design_id, case);
            if !record.supported {
                return Err(EditError::family(format!(
                    "candidate {design_id:?} is not representable in this family: {}",
                    record.reasons.join("; ")
                )));
            }
            union.extend(record.support_native.iter().copied());
            records.push((record, case.payload.clone()));
        }
        self.union_native = union.into_iter().collect();
        let reduced: Vec<i64> = self
            .union_native
            .iter()
            .map(|&i| self.operator.reduced_index[i])
            .collect();
        if reduced.iter().any(|&r| r < 0) {
            return Err(EditError::family(
                "union contains coordinates outside the lift; unreachable after per-design checks",
            ));
        }
        self.union_reduced = reduced.iter().map(|&r| r as usize).collect();
        let factor = self.operator.loss_factor();
        for (record, payload) in records {
            let m = self.union_native.len();
            let mut d = vec![C64::new(0., 0.); m];
            let mut delta_loss = vec![0.; m];
            for (native, value) in record.support_native.iter().zip(&record.delta_loss_support) {
                let p = self
                    .union_native
                    .binary_search(native)
                    .map_err(|_| EditError::family("union lookup failed"))?;
                d[p] = factor * *value;
                delta_loss[p] = *value;
            }
            let weights =
                self.union_copper_weights(&record.support_native, &record.copper_loss_support);
            let positive: Vec<f64> = weights.iter().copied().filter(|w| *w > 0.).collect();
            let comparison = &record.comparison;
            self.designs.insert(
                record.design_id.clone(),
                DesignRow {
                    payload,
                    d,
                    support_count: record.support_native.len(),
                    added_dof_count: delta_loss.iter().filter(|v| **v > 0.).count(),
                    removed_dof_count: delta_loss.iter().filter(|v| **v < 0.).count(),
                    delta_loss,
                    minimum_total_loss_rate: record.minimum_total_loss_rate,
                    compile_s: record.compile_s,
                    copper_delta_status: comparison["copper_delta_status"]
                        .as_str()
                        .unwrap_or_default()
                        .into(),
                    copper_delta_max_abs_discrepancy:
                        comparison["copper_delta_max_abs_discrepancy"]
                            .as_f64()
                            .unwrap_or(f64::NAN),
                    copper_delta_tolerance: comparison["copper_delta_tolerance"]
                        .as_f64()
                        .unwrap_or(f64::NAN),
                    exact_zero_states: weights.iter().filter(|w| **w == 0.).count(),
                    positive_union_states: positive.len(),
                    smallest_positive_union_weight: positive.iter().cloned().reduce(f64::min),
                    union_copper_weight: weights,
                },
            );
        }
        let identity = self.identity_record();
        self.token = Some(bank::identity_token(&identity)?);
        self.identity = Some(identity);
        self.timings.insert(
            "prepare_candidates_s".into(),
            json!(started.elapsed().as_secs_f64()),
        );
        Ok(self.report())
    }

    pub fn copper_map_policy(&self) -> Value {
        let mesh = &self.context.mesh;
        let union = &self.union_native;
        let fixed = (0..mesh.ne())
            .filter(|&i| mesh.copper_loss[i] != 0. && union.binary_search(&i).is_err())
            .count();
        let baseline: Vec<f64> = union.iter().map(|&i| 0.5 * mesh.copper_loss[i]).collect();
        json!({"kind": COPPER_MAP_POLICY, "local_kind": COMPACT_KIND, "weight_source": EXACT_WEIGHTS,
            "fixed_rows": fixed, "union_states": union.len(),
            "baseline_union_weight_sum_per_s": baseline.iter().sum::<f64>(),
            "baseline_positive_union_states": baseline.iter().filter(|w| **w > 0.).count(),
            "delta_to_weight_factor": 0.5 * self.operator.omega / self.operator.cosine,
            "coherence_tolerance_per_s": copper_weight_roundoff_tolerance(mesh), "rounding_cutoff": false,
            "weight_rule": "w_i(design) = 0.5 * compiled copper_loss_i(design) on every union state, carried by the delta as ExactUnionWeights; baseline values on untouched union states; coherence |(w - w0) - 0.5*omega/cos(theta/2)*Im(d)| <= tolerance is checked and never used to alter a weight; removed copper is zero exactly when the compiled weight is zero",
            "virtual_joule_subtraction": false})
    }

    /// Plaintext structural identity (no hashes; the token is its sorted JSON).
    fn identity_record(&self) -> Value {
        let mesh = &self.context.mesh;
        let designs: Map<String, Value> = self
            .designs
            .iter()
            .map(|(k, r)| {
                (k.clone(), json!({"support_count": r.support_count, "added_dof_count": r.added_dof_count,
                    "removed_dof_count": r.removed_dof_count, "copper_delta_status": r.copper_delta_status,
                    "minimum_total_loss_rate": r.minimum_total_loss_rate}))
            })
            .collect();
        let loss_factor = self.operator.loss_factor();
        json!({
            "schema": SCHEMA, "implementation": "metaclaw-harp Rust copper_edit", "operator_builder": OPERATOR_BUILDER,
            "kernel_owner": "HARP native antenna update (metaclaw-harp)", "delegated_backend": null,
            "construction_route": self.context.source, "frequency_hz": self.context.frequency, "dt_s": self.context.dt,
            "theta": self.operator.theta, "precision": {"operator": "float64/complex128"},
            "baseline_design_id": self.baseline_design_id, "baseline_case": self.context.case,
            "case_invariants": self.invariant_view,
            "source": {"kind": "midpoint Thevenin voltage", "amplitude_v": SOURCE_VOLTAGE_V, "resistance_ohm": SOURCE_RESISTANCE_OHM,
                       "representation": self.operator.representation,
                       "modal_zero_indices": self.context.port_mode.as_ref().map(|m| m.zero_indices.clone()).unwrap_or_default()},
            "mesh": {"ne": mesh.ne(), "nh": mesh.nh(), "layout": mesh.layout.v.to_vec(), "axes_m": mesh.axes.to_vec(),
                     "reduced_dimension": self.operator.n(), "pec_count": mesh.pec.iter().map(|&v| v as usize).sum::<usize>(),
                     "cpml": self.context.cpml},
            "operator": {"dimension": self.operator.n(), "nnz": self.operator.matrix.nnz(), "omega": self.operator.omega,
                         "cosine": self.operator.cosine, "loss_factor": [loss_factor.re, loss_factor.im],
                         "rhs_norm": norm2(&self.operator.rhs),
                         "projected_g_norm": self.operator.projected_g.as_ref().map(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt())},
            "union": {"count": self.union_native.len(), "native_indices": self.union_native, "reduced_indices": self.union_reduced,
                      "designs": self.designs.keys().collect::<Vec<_>>(), "per_design": designs},
            "copper_map_policy": self.copper_map_policy(),
            "loss_delta_rule": "d_i = i*cos(theta/2)/omega * (loss_i(design) - loss_i(D0)) on unit lift columns; removal negative imaginary; the copper-only character of each delta is verified against the compiled copper_loss difference to a recorded FP64 roundoff tolerance (copper_delta_status per design), not assumed bit-exact",
            "outputs": {"per_source": "1 V peak Thevenin source", "incident_wave_sqrt_w": incident_wave_sqrt_w(), "one_watt_scale": one_watt_scale()},
        })
    }

    pub fn delta(&self, design_id: &str) -> Result<EditDelta, EditError> {
        let token = self
            .token
            .clone()
            .ok_or_else(|| EditError::family("prepare() must freeze the family first"))?;
        if design_id == self.baseline_design_id {
            let baseline: Vec<f64> = self
                .union_native
                .iter()
                .map(|&i| 0.5 * self.context.mesh.copper_loss[i])
                .collect();
            return bank::diagonal_delta(
                design_id,
                vec![C64::new(0., 0.); self.union_native.len()],
                &token,
                Some(json!({"passed": true, "scope": "baseline design; zero absolute change"})),
                Some(self.context.case.clone()),
                Some(json!({"support_count": 0, "added_dof_count": 0, "removed_dof_count": 0})),
                Some(self.exact_weights(
                    design_id,
                    &baseline,
                    "compile_scene copper_loss of the baseline case on the union",
                )?),
            );
        }
        let row = self.designs.get(design_id).ok_or_else(|| {
            EditError::family(format!(
                "design {design_id:?} was not prepared; use compile_candidate for an ad-hoc case"
            ))
        })?;
        bank::diagonal_delta(design_id, row.d.clone(), &token,
            Some(json!({"passed": true, "scope": "compiled copper-only loss change with nonnegative total loss",
                "minimum_total_loss_rate": row.minimum_total_loss_rate, "copper_delta_status": row.copper_delta_status,
                "copper_delta_max_abs_discrepancy": row.copper_delta_max_abs_discrepancy, "copper_delta_tolerance": row.copper_delta_tolerance})),
            row.payload.clone(),
            Some(json!({"support_count": row.support_count, "added_dof_count": row.added_dof_count, "removed_dof_count": row.removed_dof_count,
                "copper_delta_status": row.copper_delta_status, "exact_zero_states": row.exact_zero_states,
                "positive_union_states": row.positive_union_states})),
            Some(self.exact_weights(design_id, &row.union_copper_weight,
                "compile_scene copper_loss of the candidate case on the union (support states fresh, others baseline)")?))
    }

    /// Ad-hoc case: representable deltas bind to the bank; others become unsupported deltas.
    pub fn compile_candidate(
        &self,
        design_id: &str,
        case: &CandidateCase,
    ) -> Result<EditDelta, EditError> {
        let token = self.token.clone().ok_or_else(|| {
            EditError::family("prepare() must freeze the family before ad-hoc candidates")
        })?;
        let record = self.compile_design(design_id, case);
        if !record.supported {
            return bank::unsupported_delta(
                design_id,
                &record.reasons.join("; "),
                &token,
                case.payload.clone(),
                Some(json!({"compile_s": record.compile_s})),
            );
        }
        let outside = record
            .support_native
            .iter()
            .filter(|i| self.union_native.binary_search(i).is_err())
            .count();
        if outside > 0 {
            return bank::unsupported_delta(
                design_id,
                &format!(
                    "{outside} changed electric states lie outside the prepared union support"
                ),
                &token,
                case.payload.clone(),
                Some(json!({"outside_union_count": outside, "compile_s": record.compile_s})),
            );
        }
        let factor = self.operator.loss_factor();
        let mut d = vec![C64::new(0., 0.); self.union_native.len()];
        for (native, value) in record.support_native.iter().zip(&record.delta_loss_support) {
            if let Ok(p) = self.union_native.binary_search(native) {
                d[p] = factor * *value;
            }
        }
        let weights =
            self.union_copper_weights(&record.support_native, &record.copper_loss_support);
        let c = &record.comparison;
        bank::diagonal_delta(design_id, d, &token,
            Some(json!({"passed": true, "scope": "compiled copper-only loss change with nonnegative total loss",
                "minimum_total_loss_rate": record.minimum_total_loss_rate, "copper_delta_status": c["copper_delta_status"],
                "copper_delta_max_abs_discrepancy": c["copper_delta_max_abs_discrepancy"], "copper_delta_tolerance": c["copper_delta_tolerance"]})),
            case.payload.clone(),
            Some(json!({"support_count": record.support_native.len(),
                "added_dof_count": record.delta_loss_support.iter().filter(|v| **v > 0.).count(),
                "removed_dof_count": record.delta_loss_support.iter().filter(|v| **v < 0.).count(),
                "copper_delta_status": c["copper_delta_status"], "exact_zero_states": weights.iter().filter(|w| **w == 0.).count(),
                "positive_union_states": weights.iter().filter(|w| **w > 0.).count(), "compile_s": record.compile_s})),
            Some(self.exact_weights(design_id, &weights,
                "compile_scene copper_loss of the ad-hoc candidate case on the union (support states fresh, others baseline)")?))
    }

    pub fn report(&self) -> Value {
        let designs: Map<String, Value> = self.designs.iter().map(|(k, r)| (k.clone(), json!({
            "signed_diagonal_imag": r.d.iter().map(|v| v.im).collect::<Vec<_>>(),
            "signed_diagonal_real_max": r.d.iter().map(|v| v.re.abs()).fold(0f64, f64::max),
            "delta_loss_rate_per_s": r.delta_loss, "support_count": r.support_count, "added_dof_count": r.added_dof_count,
            "removed_dof_count": r.removed_dof_count, "minimum_total_loss_rate": r.minimum_total_loss_rate, "compile_s": r.compile_s,
            "copper_delta_status": r.copper_delta_status, "copper_delta_max_abs_discrepancy": r.copper_delta_max_abs_discrepancy,
            "copper_delta_tolerance": r.copper_delta_tolerance, "union_copper_weight_per_s": r.union_copper_weight,
            "exact_zero_states": r.exact_zero_states, "positive_union_states": r.positive_union_states,
            "smallest_positive_union_weight": r.smallest_positive_union_weight}))).collect();
        json!({"schema": SCHEMA, "identity": self.identity, "union_size": self.union_native.len(),
            "union_native_indices": self.union_native, "union_reduced_indices": self.union_reduced,
            "operator": {"dimension": self.operator.n(), "nnz": self.operator.matrix.nnz(), "bytes": self.operator.bytes(),
                         "theta": self.operator.theta, "omega": self.operator.omega, "cosine": self.operator.cosine},
            "designs": designs,
            "copper_delta_rule": "|delta_loss - delta_copper_loss| <= 64 eps max|loss| per design; exact only when the measured discrepancy is zero",
            "copper_weight_rule": "union copper weights are 0.5 * freshly compiled copper_loss of each design; never inferred from the delta, never rounded",
            "timings_s": self.timings})
    }

    /// Compare the operator assembled from the design's own compiled context with A0 + U D U^T.
    pub fn reconstruction_check(
        &self,
        design_id: &str,
        edited_context: &OperatorContext,
        tolerance: f64,
    ) -> Result<Value, EditError> {
        let delta = self.delta(design_id)?;
        let edited = assemble_operator(edited_context)?;
        let values = delta.diagonal().unwrap_or(&[]);
        let mut scatter = vec![C64::new(0., 0.); self.operator.n()];
        for (k, &r) in self.union_reduced.iter().enumerate() {
            scatter[r] = values[k];
        }
        let predicted = self.operator.matrix.add(&Csr::diag(&scatter));
        let difference = edited.matrix.sub(&predicted);
        let relative = difference.frobenius() / edited.matrix.frobenius();
        let row = self.designs.get(design_id);
        Ok(
            json!({"design_id": design_id, "relative_frobenius_difference": relative, "passed": relative <= tolerance,
            "edited_nnz": edited.matrix.nnz(), "predicted_nnz": predicted.nnz(), "rhs_identical": edited.rhs == self.operator.rhs,
            "copper_delta_status": row.map(|r| r.copper_delta_status.clone()),
            "copper_delta_max_abs_discrepancy": row.map(|r| r.copper_delta_max_abs_discrepancy),
            "copper_delta_tolerance": row.map(|r| r.copper_delta_tolerance)}),
        )
    }
}

// ---------------------------------------------------------------------------
// Output maps
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapSpec {
    pub port: bool,
    pub radiation: bool,
    pub copper: bool,
    pub dielectric: bool,
    pub fields: bool,
}

impl Default for MapSpec {
    fn default() -> Self {
        Self {
            port: true,
            radiation: true,
            copper: true,
            dielectric: true,
            fields: true,
        }
    }
}

impl MapSpec {
    pub fn to_json(&self) -> Value {
        json!({"port": self.port, "radiation": self.radiation, "copper": self.copper, "dielectric": self.dielectric, "fields": self.fields})
    }
}

pub fn port_voltage_map(operator: &DiscreteOperator) -> Result<LinearOutputMap, EditError> {
    if operator.distributed.is_some() {
        return Err(EditError::family(
            "the port voltage map is the legacy midpoint Thevenin functional; distributed_edges S11 is a V/I ratio",
        ));
    }
    let g = operator.projected_g.as_deref().unwrap_or(&[]);
    let n = operator.n();
    let cols: Vec<usize> = (0..n).filter(|&i| g[i] != 0.).collect();
    let rows = vec![0; cols.len()];
    let vals: Vec<C64> = cols
        .iter()
        .map(|&i| C64::new(operator.cosine * g[i], 0.))
        .collect();
    LinearOutputMap::new(
        "port_voltage",
        Csr::from_triplets(1, n, &rows, &cols, &vals),
        json!({
        "kind": "port_voltage", "definition": "V = cos(theta/2) * g . e at the midpoint clock; power conjugate to the modal port current",
        "units": "V per 1 V peak Thevenin source",
        "derived": "I = (1 - V)/50, S11 = 2V - 1, Zin = V/I, Pinc = 1/400 W, Pacc = 0.5 Re(V conj I)",
        "representation": operator.representation}),
    )
}

fn magnetic_lifted(operator: &DiscreteOperator) -> Csr<C64> {
    let chl = operator.ch.matmul(&operator.lift.to_complex());
    let w = C64::new(0., operator.omega);
    chl.map(|v| cdiv(-v, w))
}

pub fn field_sample_map(
    operator: &DiscreteOperator,
    mesh: &CompiledMesh,
    plan: &FieldObserverPlan,
) -> Result<LinearOutputMap, EditError> {
    let count = plan.scalar_count;
    let (mut re, mut ce, mut ve, mut rh, mut chh, mut vh) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for observation in 0..count {
        for p in plan.offsets[observation]..plan.offsets[observation + 1] {
            if plan.magnetic[observation] {
                rh.push(observation);
                chh.push(plan.indices[p]);
                vh.push(C64::new(plan.coefficients[p], 0.));
            } else {
                re.push(observation);
                ce.push(plan.indices[p]);
                ve.push(C64::new(plan.coefficients[p], 0.));
            }
        }
    }
    let electric = Csr::from_triplets(count, mesh.ne(), &re, &ce, &ve);
    let magnetic = Csr::from_triplets(count, mesh.nh(), &rh, &chh, &vh);
    let matrix = electric
        .matmul(&operator.lift.to_complex())
        .add(&magnetic.matmul(&magnetic_lifted(operator)));
    LinearOutputMap::new(
        "field_samples",
        matrix,
        json!({
        "kind": "field_observer_samples", "implementation": plan.implementation, "request": plan.request,
        "scalar_observations": count, "ordering": "point-major, then requested component order (same as field_raw_dft rows)",
        "si_mapping": "E = ie * e; H = (sh / V_H) * h with h = -Ch e / (i omega); coefficients are interpolation weights times SI scales",
        "units": {"E": "V/m", "H": "A/m"}, "per_source": "1 V peak Thevenin source", "one_watt_scale": one_watt_scale(),
        "normalization": "multiply by 20 for one_watt_incident_phase_zero; equals field_peak = raw/source * sqrt(8*50*1 W) of the native observer"}),
    )
}

pub fn radiation_flux_map(
    operator: &DiscreteOperator,
    mesh: &CompiledMesh,
    surface: &SurfaceMonitorPlan,
) -> Result<QuadraticOutputMap, EditError> {
    let probes = surface.loss_start;
    let (mut re, mut ce, mut ve, mut rh, mut chh, mut vh) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for row in 0..probes {
        if surface.magnetic[row] {
            rh.push(row);
            chh.push(surface.indices[row]);
            vh.push(C64::new(surface.scales[row], 0.));
        } else {
            re.push(row);
            ce.push(surface.indices[row]);
            ve.push(C64::new(surface.scales[row], 0.));
        }
    }
    let electric = Csr::from_triplets(probes, mesh.ne(), &re, &ce, &ve);
    let magnetic = Csr::from_triplets(probes, mesh.nh(), &rh, &chh, &vh);
    let factor = electric
        .matmul(&operator.lift.to_complex())
        .add(&magnetic.matmul(&magnetic_lifted(operator)));
    let (mut kr, mut kc, mut kv) = (vec![], vec![], vec![]);
    let mut push = |r: usize, c: usize, v: f64| {
        kr.push(r);
        kc.push(c);
        kv.push(C64::new(v, 0.));
    };
    let terms = &surface.terms;
    for t in terms {
        push(t[0] as usize, t[1] as usize, t[5] * t[3] / 4.);
    }
    for t in terms {
        push(t[0] as usize, t[2] as usize, t[5] * t[4] / 4.);
    }
    for t in terms {
        push(t[1] as usize, t[0] as usize, t[5] * t[3] / 4.);
    }
    for t in terms {
        push(t[2] as usize, t[0] as usize, t[5] * t[4] / 4.);
    }
    let kernel = Csr::from_triplets(probes, probes, &kr, &kc, &kv);
    QuadraticOutputMap::fixed(
        "radiated_power",
        factor,
        kernel,
        json!({
        "kind": "closed_surface_poynting_flux", "bounds_m": surface.bounds_m, "quadrature_terms": terms.len(), "probes": probes,
        "definition": "0.5 * sum_terms signed_area * Re(E_t conj(w0 H0 + w1 H1)); H linearly placed at the E plane; E and H at their own native clocks",
        "scales": "production monitor scales (ie for E; 1/(MU0*sh) air-only for H as in the native monitor)",
        "units": "W per 1 V peak Thevenin source", "independent": "not an accepted-minus-loss remainder"}),
    )
}

/// 0.5 sum loss_i |e_i|^2 as a bank quadratic map (full compiled, or the compact copper union policy).
pub fn material_power_map(
    operator: &DiscreteOperator,
    mesh: &CompiledMesh,
    kind: &str,
    union: Option<(&[usize], &[usize])>,
) -> Result<QuadraticOutputMap, EditError> {
    let (loss, variable, local_kind) = match kind {
        "copper" => (
            &mesh.copper_loss,
            0.5 * operator.omega / operator.cosine,
            "imag_delta_diagonal",
        ),
        "dielectric" => (&mesh.dielectric_loss, 0., "none"),
        _ => {
            return Err(EditError::family(
                "material power kind must be copper or dielectric",
            ));
        }
    };
    if union.is_some() && kind != "copper" {
        return Err(EditError::family(
            "union exclusion applies to the copper map only; dielectric loss is invariant in this family",
        ));
    }
    let definition = "0.5 * sum_i loss_i |e_i|^2 with integer-clock phasors (no midpoint cosine); same quadrature as copper_frequency_validation.harmonic_outputs";
    let fixed_factor = |rows: &[usize]| -> Csr<C64> {
        let selected = operator.lift.select_rows(rows);
        let mut out = selected.to_complex();
        for (r, &row) in rows.iter().enumerate() {
            let s = (0.5 * loss[row]).sqrt();
            for p in out.indptr[r]..out.indptr[r + 1] {
                out.data[p] = rc(s, out.data[p]);
            }
        }
        out.eliminate_zeros()
    };
    let loss_sum: f64 = loss.iter().sum();
    let Some((reduced, native)) = union else {
        let rows: Vec<usize> = (0..loss.len()).filter(|&i| loss[i] != 0.).collect();
        if rows.is_empty() {
            return Err(EditError::family(format!(
                "no {kind} loss states are compiled; the map would be empty"
            )));
        }
        let factor = fixed_factor(&rows);
        let kernel = Csr::<C64>::identity(rows.len());
        return QuadraticOutputMap::new(
            &format!("{kind}_power"),
            factor,
            kernel,
            json!({
            "kind": "volume_material_loss_power", "material": kind, "rows": rows.len(), "loss_rate_sum_per_s": loss_sum,
            "definition": definition, "units": "W per 1 V peak Thevenin source", "policy": "full_compiled_material",
            "variable_local_weight": if kind == "copper" { "legacy signed 0.5 * omega/cos(theta/2) * sum_i Im(d_i) |z_i|^2 on top of the full fixed map; a removal subtracts the fixed map contribution of that state" } else { "none: dielectric loss is invariant in this family" }}),
            QuadraticOptions {
                variable_local_factor: variable,
                local_kind: Some(local_kind.into()),
                ..Default::default()
            },
        );
    };
    let mut unique_native = native.to_vec();
    unique_native.sort_unstable();
    unique_native.dedup();
    let mut unique_reduced = reduced.to_vec();
    unique_reduced.sort_unstable();
    unique_reduced.dedup();
    if reduced.is_empty()
        || reduced.len() != native.len()
        || unique_native.len() != native.len()
        || unique_reduced.len() != reduced.len()
    {
        return Err(EditError::family(
            "union_reduced and union_native must be matching unique nonempty index vectors",
        ));
    }
    if native
        .iter()
        .zip(reduced)
        .any(|(&n, &r)| n >= mesh.ne() || operator.reduced_index[n] != r as i64)
    {
        return Err(EditError::family(
            "every union state must be a unit lift column: reduced_index[native] == reduced; modal, zero-trace or PEC edges are not editable",
        ));
    }
    let rows: Vec<usize> = (0..loss.len())
        .filter(|&i| loss[i] != 0. && unique_native.binary_search(&i).is_err())
        .collect();
    let (factor, kernel) = if rows.is_empty() {
        (Csr::zeros(0, operator.n()), Csr::zeros(0, 0))
    } else {
        (fixed_factor(&rows), Csr::<C64>::identity(rows.len()))
    };
    let w0: Vec<f64> = native.iter().map(|&i| 0.5 * loss[i]).collect();
    let tolerance = copper_weight_roundoff_tolerance(mesh);
    QuadraticOutputMap::new(
        COPPER_MAP_NAME,
        factor,
        kernel,
        json!({
        "kind": "volume_material_loss_power", "material": kind, "rows": rows.len(), "loss_rate_sum_per_s": loss_sum,
        "definition": definition, "units": "W per 1 V peak Thevenin source", "policy": COPPER_MAP_POLICY,
        "weight_source": EXACT_WEIGHTS, "rounding_cutoff": false, "fixed_rows": rows.len(), "union_states": native.len(),
        "union_native_indices": native, "baseline_union_weight_sum_per_s": w0.iter().sum::<f64>(),
        "coherence_tolerance_per_s": tolerance, "delta_to_weight_factor": variable,
        "weight_rule": "every candidate carries 0.5 * compiled copper_loss(design) on the union states as exact weights; the bank checks |(w - w0) - 0.5*omega/cos(theta/2)*Im(d)| <= coherence tolerance and uses the exact weights unchanged; the fixed map holds nonunion copper only"}),
        QuadraticOptions {
            variable_local_factor: variable,
            local_kind: Some(COMPACT_KIND.into()),
            union_coordinates: Some(reduced.to_vec()),
            union_baseline_weight: Some(w0),
            weight_roundoff_tolerance: tolerance,
            weight_source: Some(EXACT_WEIGHTS.into()),
            ..Default::default()
        },
    )
}

/// Native maps; with the family union the copper map uses the compact total policy.
pub fn build_output_maps(
    operator: &DiscreteOperator,
    context: &OperatorContext,
    spec: MapSpec,
    union: Option<(&[usize], &[usize])>,
) -> Result<(Vec<Arc<LinearOutputMap>>, Vec<Arc<QuadraticOutputMap>>), EditError> {
    let mut linear = Vec::new();
    let mut quadratic = Vec::new();
    if spec.port {
        linear.push(Arc::new(port_voltage_map(operator)?));
    }
    if spec.fields
        && let Some(plan) = &context.field_plan
    {
        linear.push(Arc::new(field_sample_map(operator, &context.mesh, plan)?));
    }
    if spec.radiation {
        let surface = context.surface.as_ref().ok_or_else(|| {
            EditError::family(
                "no closed-box power monitor is bound to this context (power_outputs needed)",
            )
        })?;
        quadratic.push(Arc::new(radiation_flux_map(
            operator,
            &context.mesh,
            surface,
        )?));
    }
    if spec.copper {
        quadratic.push(Arc::new(material_power_map(
            operator,
            &context.mesh,
            "copper",
            union,
        )?));
    }
    if spec.dielectric {
        quadratic.push(Arc::new(material_power_map(
            operator,
            &context.mesh,
            "dielectric",
            None,
        )?));
    }
    Ok((linear, quadratic))
}

// ---------------------------------------------------------------------------
// Physical derivation and checks
// ---------------------------------------------------------------------------

/// Terminal, power and one-watt field quantities from the map values.
pub fn derive_physical_outputs(outputs: &Outputs) -> Value {
    let mut result = json!({"normalization": {"source": "1 V peak Thevenin, 50 ohm, midpoint clock",
        "incident_wave_sqrt_w": incident_wave_sqrt_w(), "incident_power_w": incident_power_w(),
        "one_watt_scale": one_watt_scale(), "phasor": "exp(+j omega t)"}});
    let mut values: BTreeMap<&str, f64> = BTreeMap::new();
    if let Some(v) = outputs
        .linear("port_voltage")
        .and_then(|v| v.first().copied())
    {
        let current = (C64::new(SOURCE_VOLTAGE_V, 0.) - v) / SOURCE_RESISTANCE_OHM;
        let s11 = (v - current * SOURCE_RESISTANCE_OHM) / (v + current * SOURCE_RESISTANCE_OHM);
        let impedance = if current != C64::new(0., 0.) {
            v / current
        } else {
            C64::new(f64::INFINITY, 0.)
        };
        let incident = (v + current * SOURCE_RESISTANCE_OHM).norm().powi(2) / 400.;
        let accepted = 0.5 * (v * current.conj()).re;
        result["voltage_v"] = json!([v.re, v.im]);
        result["current_a"] = json!([current.re, current.im]);
        result["s11"] = json!([s11.re, s11.im]);
        result["impedance_ohm"] = json!([jf(impedance.re), jf(impedance.im)]);
        result["incident_power_w"] = json!(incident);
        result["accepted_power_w"] = json!(accepted);
        values.insert("incident_power_w", incident);
        values.insert("accepted_power_w", accepted);
    }
    for (name, key) in [
        ("radiated_power", "radiated_power_w"),
        ("copper_power", "copper_power_w"),
        ("dielectric_power", "dielectric_power_w"),
    ] {
        if let Some(p) = outputs.quadratic(name) {
            result[key] = json!(p);
            values.insert(key, p);
        }
    }
    if let Some(&pinc) = values.get("incident_power_w") {
        for key in [
            "radiated_power_w",
            "copper_power_w",
            "dielectric_power_w",
            "accepted_power_w",
        ] {
            if let Some(v) = values.get(key) {
                result[key.replace("_w", "_over_pinc")] = json!(v / pinc);
            }
        }
        if let (Some(r), Some(c), Some(d), Some(a)) = (
            values.get("radiated_power_w"),
            values.get("copper_power_w"),
            values.get("dielectric_power_w"),
            values.get("accepted_power_w"),
        ) {
            result["power_balance_fraction_incident"] = json!((a - r - c - d) / pinc);
        }
    }
    if let Some(samples) = outputs.linear("field_samples") {
        let scale = one_watt_scale();
        result["field_samples_one_watt"] = json!(
            samples
                .iter()
                .map(|v| [v.re * scale, v.im * scale])
                .collect::<Vec<_>>()
        );
    }
    result
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalOutputPolicy {
    pub closure_limit: f64,
    pub closure_mode: String,
    pub passivity_tolerance: f64,
    pub negative_loss_tolerance: f64,
}

impl Default for PhysicalOutputPolicy {
    fn default() -> Self {
        Self {
            closure_limit: 0.005,
            closure_mode: "fail".into(),
            passivity_tolerance: 1e-9,
            negative_loss_tolerance: 1e-12,
        }
    }
}

impl PhysicalOutputPolicy {
    pub fn validate(&self) -> Result<(), EditError> {
        if self.closure_mode != "fail" && self.closure_mode != "warn" {
            return Err(EditError::family("closure_mode must be fail or warn"));
        }
        Ok(())
    }

    pub fn to_json(&self) -> Value {
        json!({"closure_limit": self.closure_limit, "closure_mode": self.closure_mode,
               "passivity_tolerance": self.passivity_tolerance, "negative_loss_tolerance": self.negative_loss_tolerance})
    }

    pub fn check(&self, outputs: &Outputs) -> Value {
        let mut checks = Map::new();
        if !outputs.0.iter().all(|(_, v)| v.is_finite()) {
            return json!({"passed": false, "reason": "non-finite output", "checks": checks});
        }
        let physical = derive_physical_outputs(outputs);
        let mut reasons = Vec::new();
        if let Some(s) = physical["s11"].as_array() {
            let magnitude = s[0]
                .as_f64()
                .unwrap_or(f64::NAN)
                .hypot(s[1].as_f64().unwrap_or(f64::NAN));
            checks.insert("s11_magnitude".into(), json!(magnitude));
            if !(magnitude <= 1. + self.passivity_tolerance) {
                reasons.push(format!("|S11| = {magnitude} exceeds passivity"));
            }
        }
        let pinc = physical["incident_power_w"]
            .as_f64()
            .unwrap_or_else(incident_power_w);
        for key in ["copper_power_w", "dielectric_power_w"] {
            if let Some(v) = physical[key].as_f64() {
                checks.insert(key.into(), json!(v));
                if v < -self.negative_loss_tolerance * pinc {
                    reasons.push(format!(
                        "{key} = {v} is negative beyond the rounding allowance"
                    ));
                }
            }
        }
        if let Some(closure) = physical["power_balance_fraction_incident"]
            .as_f64()
            .map(f64::abs)
        {
            checks.insert("closure_fraction_incident".into(), json!(closure));
            if closure > self.closure_limit {
                let message = format!(
                    "|Pacc - Prad - Pcu - Pdiel|/Pinc = {closure} exceeds {}",
                    self.closure_limit
                );
                if self.closure_mode == "fail" {
                    reasons.push(message);
                } else {
                    checks.insert("closure_warning".into(), json!(message));
                }
            }
        }
        json!({"passed": reasons.is_empty(), "reason": if reasons.is_empty() { Value::Null } else { json!(reasons.join("; ")) },
               "checks": checks, "policy": self.to_json()})
    }

    pub fn validator(&self) -> bank::OutputValidator {
        let policy = self.clone();
        Box::new(move |outputs: &Outputs| policy.check(outputs))
    }
}

// ---------------------------------------------------------------------------
// Fresh full solve (fallback) and native bank construction
// ---------------------------------------------------------------------------

/// Charged fresh assembly + sparse LU of the complete edited operator with its own verifier.
pub fn fresh_direct_solve(
    context: &OperatorContext,
    spec: MapSpec,
    ordering: &str,
    residual_limit: f64,
    design_id: Option<&str>,
) -> Result<FallbackResult, EditError> {
    let started = Instant::now();
    let operator = assemble_operator(context)?;
    let (reduced, solve) = direct_sparse_solve(&operator, ordering)?;
    let (linear, quadratic) = build_output_maps(&operator, context, spec, None)?;
    let mut outputs = Outputs::default();
    for item in &linear {
        outputs.insert(
            &item.name,
            OutputValue::Linear(item.matrix.matvec_c(&reduced)),
        );
    }
    for item in &quadratic {
        outputs.insert(&item.name, OutputValue::Quadratic(item.value(&reduced)));
    }
    let wall = started.elapsed().as_secs_f64();
    let residual = solve["relative_residual"].as_f64().unwrap_or(f64::NAN);
    let verification = json!({"passed": reduced.iter().all(|v| v.re.is_finite() && v.im.is_finite()) && residual <= residual_limit,
        "relative_residual": residual, "limit": residual_limit,
        "method": "fresh sparse LU of the fully assembled edited operator; residual of that operator"});
    let maps: Map<String, Value> = linear
        .iter()
        .map(|m| (m.name.clone(), m.identity["kind"].clone()))
        .chain(
            quadratic
                .iter()
                .map(|m| (m.name.clone(), m.identity["kind"].clone())),
        )
        .collect();
    let receipt = json!({"design_id": design_id, "result_kind": "fresh_full_solve", "operator_dimension": operator.n(),
        "nnz": operator.matrix.nnz(), "timings_s": {"context": context.timings, "assembly": operator.timings["assembly_s"],
        "factorization_s": solve["factorization_s"], "backsolve_s": solve["backsolve_s"], "wall": wall},
        "factor_bytes": solve["factor_bytes"], "factor_nnz": solve["factor_nnz"], "ordering": ordering, "maps": maps,
        "cached_solution_used": false});
    let counters = [
        ("fresh_factorization_count".to_string(), 1.),
        ("fresh_backsolve_count".to_string(), 1.),
    ]
    .into_iter()
    .collect();
    FallbackResult::new(
        outputs,
        verification,
        wall,
        counters,
        Some(reduced),
        receipt,
    )
}

/// Fallback over a caller-supplied compiler from the delta payload to an operator context.
pub fn make_fallback(
    spec: MapSpec,
    ordering: &str,
    compile: impl Fn(&Value) -> Result<OperatorContext, EditError> + 'static,
) -> bank::Fallback {
    let ordering = ordering.to_string();
    Box::new(move |request: &FallbackRequest| {
        let Some(payload) = &request.delta.payload else {
            return Err(EditError::family(format!(
                "fallback for {:?}: the delta carries no compiled case payload",
                request.design_id
            )));
        };
        let context = compile(payload)?;
        fresh_direct_solve(&context, spec, &ordering, 1e-10, Some(&request.design_id))
    })
}

/// Bank over the family operator with native maps, fallback and physical checks; all preparation charged.
pub fn build_native_bank(
    family: &CopperEditFamily,
    budget: ResourceBudget,
    spec: MapSpec,
    config: BankConfig,
    policy: &PhysicalOutputPolicy,
    fallback: Option<bank::Fallback>,
) -> Result<EditBank, EditError> {
    let identity = family
        .identity
        .clone()
        .ok_or_else(|| EditError::family("prepare() the family before building its bank"))?;
    let started = Instant::now();
    let (linear, quadratic) = build_output_maps(
        &family.operator,
        &family.context,
        spec,
        Some((&family.union_reduced, &family.union_native)),
    )?;
    let maps_s = started.elapsed().as_secs_f64();
    let (equation_scale, scaling_receipt) = if config.factorization == super::factor::SCALED_BACKEND
    {
        let (scale, _, receipt) =
            super::symmetry::cpml_equation_scale(&family.operator, &family.context)?;
        (Some(scale), receipt)
    } else {
        (None, Value::Null)
    };
    let mut options = BuildOptions::new(identity, budget);
    options.config = config;
    options.linear_maps = linear;
    options.quadratic_maps = quadratic;
    options.baseline_design_id = family.baseline_design_id.clone();
    options.fallback = fallback;
    options.output_validator = Some(policy.validator());
    options.equation_scale = equation_scale;
    let mut bank = bank::build_bank(
        &family.operator.matrix,
        &family.operator.rhs,
        &family.union_reduced,
        options,
    )?;
    bank.timings
        .insert("output_map_construction_s".into(), json!(maps_s));
    bank.timings.insert(
        "family_preparation_s".into(),
        Value::Object(family.timings.clone()),
    );
    bank.ledger.insert(
        "family".into(),
        json!({"union_size": family.union_native.len(), "operator_bytes": family.operator.bytes(),
        "map_spec": spec.to_json(), "copper_map_policy": family.copper_map_policy()}),
    );
    bank.build_record
        .insert("equation_scaling".into(), scaling_receipt);
    Ok(bank)
}

/// Transactional evaluation plus derived physical outputs; commit/reject stay with the caller.
pub fn evaluate_design(
    bank: &mut EditBank,
    family: &CopperEditFamily,
    design_id: &str,
    case: Option<&CandidateCase>,
    route: Option<&str>,
) -> Result<(bank::Candidate, Value), EditError> {
    let delta = match case {
        None => family.delta(design_id)?,
        Some(c) => family.compile_candidate(design_id, c)?,
    };
    let candidate = bank.evaluate(design_id, &delta, route)?;
    let physical = if candidate.outputs.is_empty() {
        json!({})
    } else {
        derive_physical_outputs(&candidate.outputs)
    };
    Ok((candidate, physical))
}
