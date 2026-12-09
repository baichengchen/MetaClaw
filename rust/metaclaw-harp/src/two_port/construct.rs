//! Two-view problem construction: `compile_scene` per view, `_same_mesh`, and
//! the Evaluator's dt-bound coefficients (CPML rows, conduction factors,
//! Gaussian Thevenin pulse) at the request's explicit clock.
//!
//! Geometry lowering, PEC incidence, port support and control-volume metrics
//! come from [`crate::scene::ScenePlan`]. Its own clock, default CPML and pulse
//! belong to the one-port worker contract and are discarded: the two-port
//! request carries `resource.dt_seconds`, and the original Evaluator resolves
//! each case's own CPML (`admitted_cpml_settings`: HARP auxiliary defaults
//! unless a profile is declared, with the HARP-027 exterior policy).
use super::{Admitted, Precision, Real, TwoPortError, UniformTerminal, rejected};
use crate::{
    cpml_admission::{CpmlCase, admitted_cpml_settings},
    physical::{CpmlSettings, PhysicalMesh, cpml_profiles},
    prepare::gaussian_source,
    scene::{ScenePlan, edge_overrides},
};
use serde_json::{Value, json};

/// One aperture's native support: electric DOFs and FP64 midpoint weights
/// `voltage_weight / sqrt(mass)`, in the original lowering order.
#[derive(Clone, Debug, PartialEq)]
pub struct TerminalSupport {
    pub id: String,
    pub indices: Vec<usize>,
    pub g: Vec<f64>,
    pub kind: TerminalKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TerminalKind {
    Legacy,
    Uniform { u: Vec<f64>, metric: f64 },
}

impl TerminalSupport {
    /// Weights in the field precision, as the Evaluator casts `port_g`.
    pub fn g_native<R: Real>(&self) -> Vec<R> {
        self.g.iter().map(|&v| R::from_f64(v)).collect()
    }
}

/// The authored Thevenin drive of one view (`_source_from_case`).
#[derive(Clone, Debug, PartialEq)]
pub struct SourceDrive {
    pub amplitude: f64,
    pub phase_rad: f64,
    pub frequency_hz: f64,
    pub width_hz: f64,
    pub origin: Value,
}

/// Owned, state-independent two-port operator data.
pub struct Problem {
    pub mesh: PhysicalMesh,
    /// Terminal supports in port order (P1, P2).
    pub ports: Vec<TerminalSupport>,
    pub reference_ohms: Vec<f64>,
    pub dt: f64,
    pub steps: usize,
    pub frequencies: Vec<f64>,
    pub layers: [[usize; 2]; 3],
    pub cpml: CpmlSettings,
    /// Python-compatible effective CPML record with the exterior verdict.
    pub cpml_effective: Value,
    /// FP64 CPML rows `[1/stretch, drive, decay]`, E nodes then H midpoints.
    pub profiles: Vec<f64>,
    /// Per-view drive and pulse; excitation `d` uses view `d`.
    pub sources: Vec<SourceDrive>,
    pub pulses: Vec<Vec<f64>>,
}

/// Native-precision coefficient storage borrowed by the executor.
pub struct OwnedCoefficients<R> {
    pub widths: Vec<R>,
    pub sh: Vec<R>,
    pub ie: Vec<R>,
    pub ca: Vec<R>,
    pub cb: Vec<R>,
    pub profiles: Vec<R>,
}

impl Problem {
    /// A complete roster is required for uniform-E composition. An empty
    /// roster selects the original terminal and allocation path.
    pub fn uniform_terminals(&self) -> Vec<UniformTerminal<'_>> {
        self.ports.iter().filter_map(|port| match &port.kind {
            TerminalKind::Legacy => None,
            TerminalKind::Uniform { u, metric } => Some(UniformTerminal { u, metric: *metric }),
        }).collect()
    }

    /// Evaluator `host` arrays: FP64 preparation cast once to the precision.
    pub fn coefficients<R: Real>(&self) -> OwnedCoefficients<R> {
        let cast = |a: &[f64]| a.iter().map(|&v| R::from_f64(v)).collect::<Vec<R>>();
        let (ca, cb) = cn_coefficients(&self.mesh.loss, self.dt);
        OwnedCoefficients {
            widths: cast(&self.mesh.widths),
            sh: cast(&self.mesh.sh),
            ie: cast(&self.mesh.ie),
            ca,
            cb,
            profiles: cast(&self.profiles),
        }
    }

    /// Counted resident bytes of this problem plus one executor workspace.
    pub fn owned_bytes(&self, precision: Precision) -> usize {
        let real = match precision {
            Precision::Float32 => 4,
            Precision::Float64 => 8,
        };
        let ne = self.mesh.layout.count(true);
        let nh = self.mesh.layout.count(false);
        let m = &self.mesh;
        let mesh = 8
            * (m.widths.len()
                + m.sh.len()
                + m.ie.len()
                + m.mass.len()
                + m.loss.len()
                + m.copper_loss.len()
                + m.dielectric_loss.len()
                + self.profiles.len())
            + m.pec.len()
            + m.h_excluded.len();
        let coefficients = real * (m.widths.len() + nh + 3 * ne + self.profiles.len());
        let fields = real * 3 * (ne + nh);
        let terminals = self
            .ports
            .iter()
            .map(|p| {
                let per_edge = match p.kind {
                    TerminalKind::Legacy => 16,
                    TerminalKind::Uniform { .. } => 24 + real,
                };
                per_edge * p.indices.len()
            })
            .sum::<usize>();
        mesh + coefficients
            + fields
            + terminals
            // Per-port pulses, one excitation's N-terminal [V, I, source]
            // history and the N-by-N complex spectra. At N=2 this is exactly
            // the original count 2*8*steps + 48*steps + 64*F.
            + self.ports.len() * 8 * self.steps
            + 24 * self.ports.len() * self.steps
            + 16 * self.ports.len() * self.ports.len() * self.frequencies.len()
    }
}

fn axes_of(scene: &Value) -> Result<[Vec<f64>; 3], TwoPortError> {
    let axis = |name: &str| -> Result<Vec<f64>, TwoPortError> {
        scene["mesh"]["axes_m"][name]
            .as_array()
            .and_then(|a| a.iter().map(Value::as_f64).collect())
            .ok_or_else(|| {
                TwoPortError::Rejected(
                    "Finite strictly increasing Cartesian axes are required".into(),
                )
            })
    };
    Ok([axis("x")?, axis("y")?, axis("z")?])
}

/// The one-port planner clock at unit scale (`scene::parse`), used only to
/// keep that planner's admission no stricter than the request's own clock.
fn planner_clock(axes: &[Vec<f64>; 3]) -> f64 {
    0.8 / (299792458.
        * axes
            .iter()
            .map(|a| {
                1. / a
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .fold(f64::INFINITY, f64::min)
                    .powi(2)
            })
            .sum::<f64>()
            .sqrt())
}

fn isclose(a: f64, b: f64, relative: f64, absolute: f64) -> bool {
    (a - b).abs() <= (relative * a.abs().max(b.abs())).max(absolute)
}

/// `_source_from_case` plus the Evaluator's source frequency/width defaults.
pub(crate) fn source_from_case(case: &Value) -> Result<SourceDrive, TwoPortError> {
    let settings = case
        .get("settings")
        .filter(|s| !s.is_null())
        .cloned()
        .unwrap_or(json!({}));
    let scene = &case["scene"];
    let get = |v: &Value, key: &str| v.get(key).and_then(Value::as_f64);
    let (amplitude, phase, origin) = if let Some(excitations) =
        scene.get("excitations").filter(|e| !e.is_null())
    {
        let ports = scene["ports"].as_array().map_or(0, Vec::len);
        let drive = match excitations.as_array() {
            Some(e) if e.len() == 1 && ports == 1 => &e[0],
            _ => return rejected("HARP S11 route requires one excitation on one lumped port"),
        };
        let port = &scene["ports"][0];
        let kind = drive["kind"].as_str();
        if drive["port_id"] != port["id"]
            || !matches!(kind, Some("lumped_voltage" | "lumped_current"))
        {
            return rejected(
                "HARP S11 route requires a voltage or Norton current drive on its declared port",
            );
        }
        let resistance = get(port, "reference_ohm").unwrap_or(f64::NAN);
        let voltage = kind == Some("lumped_voltage");
        let declared = get(
            drive,
            if voltage {
                "amplitude_v"
            } else {
                "amplitude_a"
            },
        )
        .unwrap_or(f64::NAN);
        let amplitude = if voltage {
            declared
        } else {
            declared * resistance
        };
        let phase = get(drive, "phase_rad").unwrap_or(f64::NAN);
        if settings.get("source_amplitude").is_some()
            && !isclose(
                get(&settings, "source_amplitude").unwrap_or(f64::NAN),
                amplitude,
                1e-12,
                0.,
            )
        {
            return rejected("Compiled source amplitude differs from declared scene excitation");
        }
        if settings.get("source_phase_rad").is_some()
            && !isclose(
                get(&settings, "source_phase_rad").unwrap_or(f64::NAN),
                phase,
                0.,
                1e-12,
            )
        {
            return rejected("Compiled source phase differs from declared scene excitation");
        }
        if case.get("excitation_amplitude").is_some()
            && !isclose(
                get(case, "excitation_amplitude").unwrap_or(f64::NAN),
                amplitude,
                1e-12,
                0.,
            )
        {
            return rejected("Legacy source amplitude differs from declared scene excitation");
        }
        let origin = json!({"kind": kind, "excitation_id": drive["id"], "port_id": port["id"],
            "declared_amplitude": declared, "declared_amplitude_unit": if voltage {"V"} else {"A"},
            "phase_rad": phase, "thevenin_voltage_amplitude_v": amplitude,
            "source_resistance_ohm": resistance});
        (amplitude, phase, origin)
    } else {
        let legacy = settings.get("source_amplitude").is_some()
            || case.get("excitation_amplitude").is_some();
        let amplitude = match settings.get("source_amplitude") {
            Some(v) => v.as_f64().unwrap_or(f64::NAN),
            None => case
                .get("excitation_amplitude")
                .map_or(1., |v| v.as_f64().unwrap_or(f64::NAN)),
        };
        let phase = settings
            .get("source_phase_rad")
            .map_or(0., |v| v.as_f64().unwrap_or(f64::NAN));
        let origin = json!({"kind": if legacy {"legacy_settings"} else {"implicit_default"},
            "phase_rad": phase, "thevenin_voltage_amplitude_v": amplitude, "source_resistance_ohm": scene["ports"][0]["reference_ohm"].as_f64().unwrap_or(50.)});
        (amplitude, phase, origin)
    };
    if !amplitude.is_finite() || amplitude < 0. {
        return rejected("Source voltage amplitude must be nonnegative finite");
    }
    if !phase.is_finite() || phase.abs() > core::f64::consts::PI {
        return rejected("Finite source phase in [-pi, pi] required");
    }
    let frequency_hz = settings
        .get("source_frequency_hz")
        .map_or(60e9, |v| v.as_f64().unwrap_or(f64::NAN));
    let width_hz = settings
        .get("source_width_hz")
        .map_or(12e9, |v| v.as_f64().unwrap_or(f64::NAN));
    if !frequency_hz.is_finite() || !width_hz.is_finite() || frequency_hz.min(width_hz) <= 0. {
        return rejected("Positive finite source frequency and width required");
    }
    Ok(SourceDrive {
        amplitude,
        phase_rad: phase,
        frequency_hz,
        width_hz,
        origin,
    })
}

fn plan_view(
    case: &Value,
    dt: f64,
    memory_limit_bytes: f64,
) -> Result<ScenePlan, TwoPortError> {
    let scene = &case["scene"];
    let axes = axes_of(scene)?;
    let scale = (dt / planner_clock(&axes)).min(1.);
    if scale.is_nan() || scale <= 0. {
        return rejected("dt_seconds must be finite and positive");
    }
    // A one-step planner horizon; its pulse and clock are not used.
    let mut plan_settings = json!({"duration_ns": 1e-6, "dt_scale": scale});
    if scene["provenance"]["source_schema"] == crate::layout_em::BOARD_INPUT_SCHEMA {
        // This planner only prepares host operators. The native two-port host
        // estimate has already been admitted; account for the planner's fixed
        // 256 MiB bookkeeping reserve without imposing its 32/16 GiB defaults.
        // Actual CUDA payload admission occurs separately against device memory.
        let planning_bytes = (memory_limit_bytes as u64).saturating_add(256 * 1024 * 1024);
        plan_settings["host_memory_bytes"] = json!(planning_bytes);
        plan_settings["device_memory_bytes"] = json!(planning_bytes);
    }
    // The scene planner admits only its own 50-ohm one-port terminal. Its
    // resistance does not enter the prepared mesh, support indices or g
    // geometry used here; the passive/driven resistances of this executor
    // come from `Admitted::reference_ohms`. A board port with another
    // admitted reference is therefore prepared from a 50-ohm planner copy.
    let normalized;
    let scene = if scene["provenance"]["source_schema"] == crate::layout_em::BOARD_INPUT_SCHEMA
        && scene["ports"][0]["reference_ohm"].as_f64() != Some(50.)
    {
        let mut copy = scene.clone();
        copy["ports"][0]["reference_ohm"] = json!(50.);
        normalized = copy;
        &normalized
    } else {
        scene
    };
    let plan =
        ScenePlan::from_request(scene, case.get("candidate"), &plan_settings).map_err(|e| {
            TwoPortError::Rejected(format!("Rust scene preparation rejected the view: {e}"))
        })?;
    if plan.forward_count() != 1 || plan.is_frequency_specific_loss() {
        return rejected("Antenna path requires nondispersive physical conductivity");
    }
    Ok(plan)
}

fn prepare_view(
    plan: &ScenePlan,
    port_edges: &[usize],
) -> Result<(PhysicalMesh, TerminalSupport, Option<crate::edge_hodge::CorrectionAudit>), TwoPortError> {
    let (prepared, audit) = plan.prepare_forward_for_two_port(0, port_edges).map_err(|e| {
        TwoPortError::Rejected(format!("Rust scene preparation rejected the view: {e}"))
    })?;
    let id = plan.scene["ports"][0]["id"]
        .as_str()
        .unwrap_or_default()
        .to_string();
    let terminal = TerminalSupport {
        id,
        indices: prepared.indices,
        g: prepared.g_geometry,
        kind: TerminalKind::Legacy,
    };
    Ok((prepared.mesh, terminal, audit))
}

/// Corrected one-port scene plans and the conductor edges of every port.
type CorrectedViews = (Vec<ScenePlan>, Vec<usize>);

/// Each one-port view must prepare the same passive metrics. Exclude the
/// complete roster of terminals so switching the driven port cannot change it.
fn corrected_views(admitted: &Admitted<'_>) -> Result<Option<CorrectedViews>, TwoPortError> {
    let edges = admitted.cases[0]["scene"].get("conductor_edges");
    if admitted.cases.iter().any(|case| case["scene"].get("conductor_edges") != edges) {
        return rejected("All port views must declare the same conductor edge correction");
    }
    if edges.is_none() {
        return Ok(None);
    }
    let mut plans = Vec::with_capacity(admitted.cases.len());
    let mut port_edges = Vec::new();
    for case in &admitted.cases {
        let plan = plan_view(case, admitted.dt, admitted.settings.memory_limit_bytes)?;
        port_edges.extend(plan.board_source_indices().map_err(TwoPortError::Rejected)?);
        plans.push(plan);
    }
    port_edges.sort_unstable();
    port_edges.dedup();
    Ok(Some((plans, port_edges)))
}

/// `_same_mesh`: identical passive Yee operators and distinct supports.
fn same_mesh(
    left: &PhysicalMesh,
    right: &PhysicalMesh,
    ports: &[TerminalSupport],
) -> Result<(), TwoPortError> {
    if left.axes != right.axes {
        return rejected("Port views compile to different grid axes");
    }
    let operators: [(&str, &[f64], &[f64]); 7] = [
        ("widths", &left.widths, &right.widths),
        ("mass", &left.mass, &right.mass),
        ("sh", &left.sh, &right.sh),
        ("ie", &left.ie, &right.ie),
        ("loss", &left.loss, &right.loss),
        ("copper_loss", &left.copper_loss, &right.copper_loss),
        (
            "dielectric_loss",
            &left.dielectric_loss,
            &right.dielectric_loss,
        ),
    ];
    if left.layout != right.layout {
        return rejected("Port views compile to different passive operators: layout");
    }
    for (name, a, b) in operators {
        if a != b {
            return rejected(format!(
                "Port views compile to different passive operators: {name}"
            ));
        }
    }
    if left.pec != right.pec {
        return rejected("Port views compile to different passive operators: pec");
    }
    let ne = left.layout.count(true);
    for port in ports {
        let mesh = left;
        let mut sorted = port.indices.clone();
        sorted.sort_unstable();
        if port.indices.is_empty()
            || sorted.windows(2).any(|w| w[0] == w[1])
            || port.indices.len() != port.g.len()
            || port.g.iter().any(|g| !g.is_finite())
            || port.g.iter().all(|&g| g == 0.)
            || port.indices.iter().any(|&i| i >= ne || mesh.pec[i] != 0)
        {
            return rejected("Each aperture needs unique, finite, unconstrained electric support");
        }
    }
    for (i, port) in ports.iter().enumerate() {
        if ports[..i].iter().any(|other| {
            port.indices
                .iter()
                .any(|index| other.indices.contains(index))
        }) {
            return rejected("Two terminal supports overlap; their native updates do not commute");
        }
    }
    Ok(())
}

/// Prepared legacy matching views without an executor, fields, or device buffers.
pub struct LegacyPortViews {
    pub shape: [usize; 3],
    pub electric_states: usize,
    pub magnetic_states: usize,
    pub ports: Vec<TerminalSupport>,
}

/// Prepare the authored one- or two-view legacy aperture, checking the same
/// passive operator equality as the two-port executor before retaining only
/// its state counts and terminal supports.
pub fn prepare_legacy_port_views(cases: &[Value], dt: f64) -> Result<LegacyPortViews, TwoPortError> {
    let (mesh, ports) = legacy_views(cases, dt)?;
    Ok(LegacyPortViews {
        shape: std::array::from_fn(|axis| mesh.axes[axis].len() - 1),
        electric_states: mesh.layout.count(true),
        magnetic_states: mesh.layout.count(false),
        ports,
    })
}

fn legacy_views(
    cases: &[Value],
    dt: f64,
) -> Result<(PhysicalMesh, Vec<TerminalSupport>), TwoPortError> {
    if !(1..=2).contains(&cases.len())
        || cases.iter().any(|case| {
            case["scene"].get("conductor_edges").is_some()
                || case["scene"]["ports"]
                    .as_array()
                    .is_none_or(|ports| ports.len() != 1)
        })
    {
        return rejected("One or two independently compiled legacy aperture views required");
    }
    let view = |case| prepare_view(&plan_view(case, dt, 4. * ((1u64 << 30) as f64))?, &[]);
    let (mesh, first, _) = view(&cases[0])?;
    let mut ports = vec![first];
    if let Some(second) = cases.get(1) {
        let (other, port, _) = view(second)?;
        ports.push(port);
        same_mesh(&mesh, &other, &ports)?;
    }
    Ok((mesh, ports))
}

/// Full dt-bound problem for the private R6 probe's one or two independently
/// compiled legacy aperture views (50-ohm terminals, no edge correction).
pub fn construct_legacy_views(
    cases: &[Value],
    dt: f64,
    steps: usize,
    frequencies: Vec<f64>,
) -> Result<Problem, TwoPortError> {
    let (mesh, ports) = legacy_views(cases, dt)?;
    if steps == 0 {
        return rejected("Positive step count required");
    }
    if frequencies.is_empty() || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.) {
        return rejected("Finite positive frequencies required");
    }
    let refs: Vec<_> = cases.iter().collect();
    finish(
        &refs,
        mesh,
        ports,
        dt,
        steps,
        frequencies,
        vec![50.; cases.len()],
        false,
    )
}

/// The layout compiler needs the bound before it can finalize its clock and
/// observation horizon. The native executor independently checks the actual dt.
pub(crate) fn face_clock_bound(compiled: &Value) -> Result<(f64, Option<crate::edge_hodge::CorrectionAudit>), TwoPortError> {
    let admitted = super::admit(compiled)?;
    let (mesh, _, audit) = if let Some((plans, port_edges)) = corrected_views(&admitted)? {
        prepare_view(&plans[0], &port_edges)?
    } else {
        prepare_view(&plan_view(admitted.cases[0], admitted.dt, admitted.settings.memory_limit_bytes)?, &[])?
    };
    let omega = edge_overrides::certified_bound(&mesh).map_err(TwoPortError::Rejected)?;
    Ok((omega, audit))
}

/// Compile both views and the dt-bound execution data of the admitted request.
pub fn construct(admitted: &Admitted<'_>) -> Result<Problem, TwoPortError> {
    let dt = admitted.dt;
    let corrected = corrected_views(admitted)?;
    let view = |i| {
        if let Some((plans, port_edges)) = &corrected {
            prepare_view(&plans[i], port_edges)
        } else {
            prepare_view(&plan_view(admitted.cases[i], dt, admitted.settings.memory_limit_bytes)?, &[])
        }
    };
    let (mesh, first_port, _) = view(0)?;
    let mut ports = vec![first_port];
    for i in 1..admitted.cases.len() {
        let (other, port, _) = view(i)?;
        ports.push(port);
        same_mesh(&mesh, &other, &ports)?;
    }
    let corrected_edges = corrected.is_some();
    drop(corrected);
    finish(
        &admitted.cases,
        mesh,
        ports,
        dt,
        admitted.steps,
        admitted.frequencies.clone(),
        admitted.reference_ohms.clone(),
        corrected_edges,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish(
    cases: &[&Value],
    mesh: PhysicalMesh,
    mut ports: Vec<TerminalSupport>,
    dt: f64,
    steps: usize,
    frequencies: Vec<f64>,
    reference_ohms: Vec<f64>,
    corrected_edges: bool,
) -> Result<Problem, TwoPortError> {
    let cfl = mesh.cfl_limit();
    if !(dt > 0. && dt < cfl) {
        return rejected("Antenna explicit dt must obey vacuum Cartesian CFL");
    }
    // Admission requires identical override declarations across all views;
    // same_mesh has independently checked the metrics that enter the bound.
    if cases[0]["scene"]["edge_overrides"]["face_clock"] == "certified" || corrected_edges {
        edge_overrides::check_certified_clock(&mesh, dt).map_err(TwoPortError::Rejected)?;
    }
    // Each Evaluator resolves its own case; both must execute one exterior.
    let resolve = |case: &Value| {
        let cpml = CpmlCase::from_case(case)
            .and_then(|c| admitted_cpml_settings(&c, &mesh.axes))
            .map_err(|e| TwoPortError::Rejected(format!("CPML admission: {e}")))?;
        cpml.require_admitted().map_err(TwoPortError::Rejected)?;
        Ok::<_, TwoPortError>(cpml)
    };
    let first = resolve(cases[0])?;
    let key =
        |s: CpmlSettings| [s.grading_order, s.kappa, s.alpha_rate, s.reflection].map(f64::to_bits);
    for case in &cases[1..] {
        let other = resolve(case)?;
        if key(first.parameters.settings) != key(other.parameters.settings)
            || first.layers != other.layers
        {
            return rejected("All port views must use the same CPML profile");
        }
    }
    let (layers, cpml) = (first.layers, first.parameters.settings);
    let profiles = cpml_profiles(&mesh, dt, layers, cpml)
        .map_err(|e| TwoPortError::Rejected(format!("CPML profile preparation: {e:?}")))?;
    if cases[0]["scene"]["ports"][0]["representation"] == crate::port_models::UNIFORM_E {
        let (ca, cb) = cn_coefficients::<f64>(&mesh.loss, dt);
        for (support, case) in ports.iter_mut().zip(cases) {
            let port = &case["scene"]["ports"][0];
            let view = crate::port_models::PortMesh::from_physical(&mesh, &support.indices);
            let mode = crate::port_models::mode::compile_mode::<f64>(
                port, &view, &cb, &support.g, &ca, dt, &[], &[],
            ).map_err(|error| TwoPortError::Rejected(error.to_string()))?
                .ok_or_else(|| TwoPortError::Rejected("Uniform electric terminal mode is missing".into()))?;
            support.kind = TerminalKind::Uniform { u: mode.u, metric: mode.metric };
        }
    }
    let sources = cases
        .iter()
        .map(|case| source_from_case(case))
        .collect::<Result<Vec<_>, _>>()?;
    let pulse = |s: &SourceDrive| {
        gaussian_source(
            steps,
            dt,
            s.amplitude,
            s.frequency_hz,
            s.width_hz,
            s.phase_rad,
        )
        .map_err(|e| TwoPortError::Rejected(format!("Source pulse preparation: {e:?}")))
    };
    let pulses = sources.iter().map(pulse).collect::<Result<Vec<_>, _>>()?;
    Ok(Problem {
        mesh,
        ports,
        reference_ohms,
        dt,
        steps,
        frequencies,
        layers,
        cpml,
        cpml_effective: first.effective,
        profiles,
        sources,
        pulses,
    })
}

fn cn_coefficients<R: Real>(loss: &[f64], dt: f64) -> (Vec<R>, Vec<R>) {
    let (mut ca, mut cb) = (Vec::with_capacity(loss.len()), Vec::with_capacity(loss.len()));
    for &rate in loss {
        let denom = 1. + dt * rate / 2.;
        ca.push(R::from_f64((1. - dt * rate / 2.) / denom));
        cb.push(R::from_f64(dt / denom));
    }
    (ca, cb)
}
