//! Additive broadband wave-port route for SI antenna scenes.
use super::{
    aux_line::{self, AuxLine},
    broadband::{self, BroadbandSource, ChannelKind, RecordPlan, Result},
    full_wave::{FullWaveMode, ModeFamily, PreparedRectangularGuide},
    native, post, quasi_tem, source,
};
use crate::physical::{CpmlSettings, EPS0, MU0, Material, PhysicalMesh, Solid, cpml_profiles};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const AXIS: &str = "Wave ports must lie on one common normal axis in this release.";
const PLANE: &str = "A wave port plane must coincide with exactly one grid node.";
const SPAN: &str = "A beta probe or de-embedding distance leaves the admitted uniform section.";
const TE: &str =
    "TE/TM wave ports require a homogeneous hollow cross-section without internal conductors.";
const TEM: &str = "TEM wave ports require at least one internal conductor and a homogeneous fill.";
const MODES: &str = "Wave ports require 1 to 16 retained modes per port and at most 64 channels.";
const FREQUENCY: &str = "Wave-port frequencies must be positive, increasing and below Nyquist.";
const FACES: &str = "Transverse faces of a wave-port scene must be PEC and its normal faces PML.";

fn continuation_error(error: String) -> String {
    if error.contains("uniform normal cell widths") {
        "Wave-port continuation requires uniform normal cell widths through the absorber and the reference section.".into()
    } else if error.contains("cross-section") {
        "The wave-port cross-section changes before the absorber terminates it.".into()
    } else if error.contains("lossless material") {
        "Wave-port continuations must be lossless.".into()
    } else {
        error
    }
}

#[derive(Clone, Debug)]
pub struct WavePort {
    pub id: String,
    pub normal_axis: usize,
    pub plane_node: usize,
    pub direction: i8,
    pub deembed_m: f64,
    pub modes: Vec<(ModeFamily, usize, usize)>,
    pub beta_probe_planes: usize,
    line: Option<([[usize; 3]; 2], [usize; 4])>,
}

pub struct WaveScenePlan {
    pub mesh: PhysicalMesh,
    pub ports: Vec<WavePort>,
    pub frequencies_hz: Vec<f64>,
    pub dt_s: f64,
    pub steps: usize,
    pub seconds: f64,
    pub device_cap_bytes: usize,
    pub layers: [[usize; 2]; 3],
    pub profiles: Vec<f64>,
    pub settle_relative: f64,
    pub record: RecordPlan,
    pub sources: Vec<BroadbandSource>,
    pub modes: Vec<Vec<Vec<FullWaveMode>>>,
    pub modal_metadata: Vec<Value>,
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("Wave scene requires a finite number.".into())
}
fn array(v: &Value) -> Result<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or("Wave scene requires an array.".into())
}
fn integer(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or("Wave scene requires a nonnegative integer.".into())
}
fn optional<T>(
    v: &Value,
    k: &str,
    parse: impl FnOnce(&Value) -> Result<T>,
    default: T,
) -> Result<T> {
    v.get(k).map_or(Ok(default), parse)
}
fn numbers<const N: usize>(v: &Value) -> Result<[f64; N]> {
    array(v)?
        .iter()
        .map(number)
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| "Wave scene array has an invalid length.".into())
}
fn scalar(v: &Value) -> Result<f64> {
    if v.is_number() {
        number(v)
    } else {
        let x = numbers::<3>(v)?;
        if x == [x[0]; 3] {
            Ok(x[0])
        } else {
            Err("Wave scene requires isotropic materials.".into())
        }
    }
}
fn node(axis: &[f64], point: f64) -> Result<usize> {
    let mut matched = axis
        .iter()
        .enumerate()
        .filter(|&(_, x)| (*x - point).abs() <= 1e-12);
    let (i, _) = matched.next().ok_or(PLANE)?;
    if matched.next().is_some() {
        return Err(PLANE.into());
    }
    Ok(i)
}
fn keys(v: &Value, allowed: &[&str]) -> Result<()> {
    if v.as_object()
        .is_none_or(|m| m.keys().any(|k| !allowed.contains(&k.as_str())))
    {
        return Err("Wave scene contains an unsupported contract field.".into());
    }
    Ok(())
}
fn aligned_box(axes: &[Vec<f64>; 3], b: [f64; 6]) -> Result<[[usize; 2]; 3]> {
    let mut out = [[0; 2]; 3];
    for a in 0..3 {
        out[a] = [node(&axes[a], b[2 * a])?, node(&axes[a], b[2 * a + 1])?];
        if out[a][0] > out[a][1] {
            return Err("Wave geometry bounds must be ordered.".into());
        }
    }
    Ok(out)
}
fn apply_metal(mesh: &mut PhysicalMesh, span: [[usize; 2]; 3]) {
    for c in 0..3 {
        for x in span[0][0]..span[0][1] + usize::from(c != 0) {
            for y in span[1][0]..span[1][1] + usize::from(c != 1) {
                for z in span[2][0]..span[2][1] + usize::from(c != 2) {
                    if let Some(i) = mesh
                        .layout
                        .electric_index(c, [x as i32, y as i32, z as i32])
                    {
                        mesh.pec[i] = 1;
                    }
                }
            }
        }
    }
}
fn name(family: ModeFamily, m: usize, n: usize) -> String {
    match family {
        ModeFamily::Te => format!("TE{m},{n}"),
        ModeFamily::Tm => format!("TM{m},{n}"),
        ModeFamily::Tem => format!("TEM{m}"),
    }
}
fn line(mesh: &PhysicalMesh, axis: usize, v: &Value) -> Result<([[usize; 3]; 2], [usize; 4])> {
    keys(v, &["voltage_line_m", "current_loop_nodes_m"])?;
    let points = array(&v["voltage_line_m"])?;
    if points.len() != 2 {
        return Err("TEM voltage line requires two endpoints.".into());
    }
    let mut vertices = [[0; 3]; 2];
    for (p, out) in points.iter().zip(&mut vertices) {
        let coords = numbers::<3>(p)?;
        for a in 0..3 {
            out[a] = node(&mesh.axes[a], coords[a])?;
        }
    }
    let bounds = numbers::<4>(&v["current_loop_nodes_m"])?;
    let [u, w] = [(axis + 1) % 3, (axis + 2) % 3];
    Ok((
        vertices,
        [
            node(&mesh.axes[u], bounds[0])?,
            node(&mesh.axes[u], bounds[1])?,
            node(&mesh.axes[w], bounds[2])?,
            node(&mesh.axes[w], bounds[3])?,
        ],
    ))
}
struct PortModes {
    by_frequency: Vec<Vec<FullWaveMode>>,
    eps: f64,
    mu: f64,
    delta: f64,
    cutoff: f64,
    metadata: Vec<Value>,
}
fn mode_columns(
    mesh: &PhysicalMesh,
    port: &WavePort,
    frequencies: &[f64],
    dt: f64,
    metals: &[[[usize; 2]; 3]],
) -> Result<PortModes> {
    let axis = port.normal_axis;
    let k = port.plane_node;
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let delta = mesh.axes[axis][k + 1] - mesh.axes[axis][k];
    let mut by_frequency = vec![Vec::new(); frequencies.len()];
    let mut metadata = Vec::new();
    let mut cutoff: f64 = 0.;
    let (eps, mu);
    if port.modes.iter().all(|x| x.0 == ModeFamily::Tem) {
        let mut seeds = vec![[0, 0]];
        for rect in metals.iter().filter(|r| r[axis][0] <= k && k < r[axis][1]) {
            let midpoint = [(rect[u][0] + rect[u][1]) / 2, (rect[v][0] + rect[v][1]) / 2];
            if midpoint[0] > 0
                && midpoint[1] > 0
                && midpoint[0] + 1 < mesh.axes[u].len()
                && midpoint[1] + 1 < mesh.axes[v].len()
                && !seeds.contains(&midpoint)
            {
                seeds.push(midpoint);
            }
        }
        if seeds.len() < 2 {
            return Err(TEM.into());
        }
        let section = quasi_tem::from_native(
            mesh,
            axis,
            k,
            [[0, mesh.axes[u].len() - 1], [0, mesh.axes[v].len() - 1]],
            &seeds,
            true,
        )
        .map_err(|_| TEM)?;
        let static_modes = quasi_tem::solve(&section)?;
        if !static_modes.homogeneous {
            return Err("Quasi-TEM ports on an inhomogeneous cross-section are not admitted in this release.".into());
        }
        eps = EPS0 * static_modes.modes[0].effective_epsilon_r;
        mu = MU0;
        let max_width = |a: usize| mesh.axes[a].last().copied().unwrap() - mesh.axes[a][0];
        let cavity = 1. / (2. * max_width(u).max(max_width(v)) * (eps * mu).sqrt());
        if cavity <= frequencies[frequencies.len() - 1] {
            return Err(format!(
                "Unretained mode enclosure propagates at {} Hz; retain it or narrow the frequency roster.",
                frequencies[frequencies.len() - 1]
            ));
        }
        for i in 0..static_modes.modes.len() {
            if !port.modes.contains(&(ModeFamily::Tem, i, 0)) {
                return Err(format!(
                    "Unretained mode TEM{i} propagates at {} Hz; retain it or narrow the frequency roster.",
                    frequencies[0]
                ));
            }
        }
        for &(_, m, _) in &port.modes {
            let mode = static_modes.modes.get(m).ok_or(TEM)?;
            for (&f, out) in frequencies.iter().zip(&mut by_frequency) {
                out.push(quasi_tem::to_wave_mode(mesh, &section, mode, f, dt, delta)?);
            }
            metadata.push(json!({"label":name(ModeFamily::Tem,m,0),"cutoff_hz_discrete":0.,"capacitance_f_m":static_modes.capacitance_f_per_m,"zc_static_ohm":mode.impedance_ohm}));
        }
    } else {
        if port.modes.iter().any(|x| x.0 == ModeFamily::Tem) {
            return Err(TE.into());
        }
        let guide = native::sample_rectangular(mesh, axis, k, dt).map_err(|_| TE)?;
        eps = EPS0 * guide.epsilon_r;
        mu = MU0 * guide.mu_r;
        let prepared = PreparedRectangularGuide::new(guide)?;
        let f_hi = frequencies[frequencies.len() - 1];
        let cutoff_at = |kc2: f64| {
            let x = 0.5 * dt * (kc2 / (eps * mu)).sqrt();
            if x < 1. {
                x.asin() / (std::f64::consts::PI * dt)
            } else {
                f64::INFINITY
            }
        };
        for (family, m, n, kc2) in prepared.transverse_spectrum() {
            if cutoff_at(kc2) < 1.02 * f_hi && !port.modes.contains(&(family, m, n)) {
                return Err(format!(
                    "Unretained mode {} propagates at {f_hi} Hz; retain it or narrow the frequency roster.",
                    name(family, m, n)
                ));
            }
        }
        for &(family, m, n) in &port.modes {
            for (&f, out) in frequencies.iter().zip(&mut by_frequency) {
                let mut mode = prepared.solve(family, m, n, f).map_err(|e| {
                    if e.contains("cutoff") {
                        format!(
                            "Retained mode {} is below its discrete cutoff at {f} Hz.",
                            name(family, m, n)
                        )
                    } else {
                        e
                    }
                })?;
                broadband::real_mode(&mut mode)?;
                out.push(mode);
            }
            let kc2 = by_frequency[0].last().unwrap().cutoff_eigenvalue_per_m2;
            let fc = cutoff_at(kc2);
            cutoff = cutoff.max(fc);
            metadata.push(json!({"label":name(family,m,n),"cutoff_hz_discrete":fc}));
        }
    }
    for (i, meta) in metadata.iter_mut().enumerate() {
        let (_, m, n) = port.modes[i];
        let kc2 = if port.modes[i].0 == ModeFamily::Tem {
            0.
        } else {
            let span = |a: usize| mesh.axes[a].last().copied().unwrap() - mesh.axes[a][0];
            (std::f64::consts::PI * m as f64 / span(u)).powi(2)
                + (std::f64::consts::PI * n as f64 / span(v)).powi(2)
        };
        meta["beta_rad_m"] = json!(
            by_frequency
                .iter()
                .map(|row| row[i].beta_per_m.re)
                .collect::<Vec<_>>()
        );
        meta["beta_continuum_rad_m"] = json!(
            frequencies
                .iter()
                .map(|f| (eps * mu * (std::f64::consts::TAU * f).powi(2) - kc2).sqrt())
                .collect::<Vec<_>>()
        );
        meta["impedance_ohm"] = json!(
            by_frequency
                .iter()
                .map(|row| row[i].impedance_ohm.re)
                .collect::<Vec<_>>()
        );
        meta["port"] = json!(port.id);
    }
    Ok(PortModes {
        by_frequency,
        eps,
        mu,
        delta,
        cutoff,
        metadata,
    })
}

impl WaveScenePlan {
    pub fn requested(scene: &Value) -> bool {
        scene["ports"]
            .as_array()
            .is_some_and(|p| p.iter().any(|v| v["type"] == "wave"))
    }
    pub fn from_request(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
    ) -> Result<Self> {
        if scene.get("excitation").is_some() {
            return Err("Plane-wave excitation cannot be combined with wave ports.".into());
        }
        if settings.get("multi_device").is_some() {
            return Err(crate::scene::multi_device::EXCITATION_REFUSAL.into());
        }
        let entries = array(&scene["ports"])?;
        if entries.iter().any(|p| p["type"] != "wave") {
            return Err("Wave and lumped ports cannot share one scene.".into());
        }
        if scene["schema"] != "metaclaw.antenna-scene/1" || scene["units"] != "m" {
            return Err("Wave ports require the SI antenna-scene/1 contract.".into());
        }
        if settings.get("excitation_port_ids").is_some() {
            return Err("Wave ports cannot use lumped multiport excitation selection.".into());
        }
        if settings.get("port_record").is_some() {
            return Err("Wave ports do not support the retained lumped port record.".into());
        }
        if ["radiation", "surface_current", "field_export"]
            .iter()
            .any(|key| settings.get(key).is_some())
        {
            return Err("Wave ports do not support radiation or spectral exports.".into());
        }
        if scene
            .get("lumped_elements")
            .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
        {
            return Err("Wave ports cannot share a scene with lumped elements.".into());
        }
        if scene.get("symmetry").is_some() {
            return Err("Wave ports do not support symmetry planes.".into());
        }
        keys(
            settings,
            &[
                "time_steps",
                "dt_scale",
                "seconds",
                "device_memory_bytes",
                "host_memory_bytes",
                "storage_bytes",
                "harp_mode",
                "precision",
                "wave_settle_relative",
                "wave_cpml_reflection",
            ],
        )?;
        if settings.get("precision").is_some_and(|p| p != "float64") {
            return Err("Wave ports run in float64 only.".into());
        }
        if settings.get("harp_mode").is_some_and(|p| p != "direct") {
            return Err("Wave ports require Direct propagation.".into());
        }
        if entries.is_empty() {
            return Err(MODES.into());
        }
        let axis = match entries[0]["normal_axis"].as_str() {
            Some("x") => 0,
            Some("y") => 1,
            Some("z") => 2,
            _ => return Err(AXIS.into()),
        };
        if entries
            .iter()
            .any(|p| p["normal_axis"] != entries[0]["normal_axis"])
        {
            return Err(AXIS.into());
        }
        let axes: [Vec<f64>; 3] = ["x", "y", "z"]
            .map(|a| {
                array(&scene["mesh"]["axes_m"][a]).and_then(|v| v.iter().map(number).collect())
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| "Wave mesh axes are missing.")?;
        if axes
            .iter()
            .any(|a| a.len() < 4 || a.len() > 2049 || a.windows(2).any(|w| w[0] >= w[1]))
        {
            return Err("Wave axes need 3 to 2048 strictly increasing cells.".into());
        }
        let cells = axes.iter().map(|a| a.len() - 1).product::<usize>();
        if cells > 2_000_000 {
            return Err("Wave scene exceeds the two-million-cell admission cap.".into());
        }
        let pml = integer(&scene["mesh"]["pml_cells"])?;
        let names = ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"];
        let b = &scene["boundary"];
        if names.iter().any(|n| b["faces"][*n] == "pmc") {
            return Err("Wave ports do not support magnetic walls.".into());
        }
        if b["type"] != "faces"
            || !(8..=128).contains(&pml)
            || names
                .iter()
                .enumerate()
                .any(|(i, n)| b["faces"][*n] != if i / 2 == axis { "pml" } else { "pec" })
        {
            return Err(FACES.into());
        }
        let mut layers = [[0; 2]; 3];
        layers[axis] = [pml; 2];
        let mut materials = Vec::new();
        for m in array(&scene["materials"])? {
            if m["loss"]["kind"] != "conductivity" {
                return Err(
                    "Loss-tangent and dispersive materials are not admitted by wave scenes.".into(),
                );
            }
            keys(&m["loss"], &["kind", "sigma_s_m"])?;
            materials.push(Material {
                id: m["id"].as_str().ok_or("Wave material needs an id.")?.into(),
                epsilon_r: [scalar(&m["epsilon_r"])?; 3],
                mu_r: [scalar(&m["mu_r"])?; 3],
                sigma_s_m: number(&m["loss"]["sigma_s_m"])?,
            });
        }
        let mut dielectrics = Vec::new();
        for s in array(&scene["dielectrics"])? {
            let bounds = numbers::<6>(&s["bounds_m"])?;
            aligned_box(&axes, bounds)?;
            if dielectrics.iter().any(|p: &Solid| {
                (0..3).all(|a| {
                    bounds[2 * a].max(p.bounds[2 * a]) < bounds[2 * a + 1].min(p.bounds[2 * a + 1])
                })
            }) {
                return Err("Wave dielectric volumes must not overlap.".into());
            }
            let material = materials
                .iter()
                .position(|m| Some(m.id.as_str()) == s["material_id"].as_str())
                .ok_or("Unknown wave dielectric material.")?;
            dielectrics.push(Solid {
                id: s["id"].as_str().unwrap_or("dielectric").into(),
                material,
                bounds,
            });
        }
        let cap = optional(
            settings,
            "device_memory_bytes",
            integer,
            2 * 1024 * 1024 * 1024,
        )?;
        let host_cap = optional(
            settings,
            "host_memory_bytes",
            integer,
            2 * 1024 * 1024 * 1024,
        )?;
        if cells * 600 > cap || cells * 700 > host_cap {
            return Err("Wave grid exceeds its memory admission cap.".into());
        }
        let mut mesh = PhysicalMesh::compile(axes, &materials, &dielectrics, &[])
            .map_err(|e| format!("Wave material assembly failed: {e:?}."))?;
        let selection = match candidate {
            Some(c) => array(&c["conductor_ids"])?,
            None => array(&scene["initial_conductor_ids"])?,
        };
        let mut metals = Vec::new();
        let mut available = BTreeSet::new();
        for c in array(&scene["conductors"])? {
            let id = c["id"].as_str().ok_or("Wave conductor needs an id.")?;
            let design = c["role"] == "design";
            if !matches!(c["kind"].as_str(), Some("sheet" | "solid"))
                || !(design || c["role"] == "fixed")
                || c.get("material_id").is_some()
                || c.get("constitutive_model").is_some()
            {
                return Err("Wave conductors require PEC sheet or solid geometry.".into());
            }
            if design {
                available.insert(id);
            }
            if !design || selection.iter().any(|s| s == id) {
                let span = aligned_box(&mesh.axes, numbers(&c["bounds_m"])?)?;
                if span.iter().filter(|a| a[0] == a[1]).count() != usize::from(c["kind"] == "sheet")
                {
                    return Err("Wave conductor extents do not match its geometry kind.".into());
                }
                apply_metal(&mut mesh, span);
                metals.push(span);
            }
        }
        if selection
            .iter()
            .any(|x| x.as_str().is_none_or(|id| !available.contains(id)))
        {
            return Err("Wave candidate references an undeclared design conductor.".into());
        }
        if scene
            .get("excitations")
            .is_some_and(|v| v.as_array().is_none_or(|a| !a.is_empty()))
        {
            return Err("Wave scenes enumerate their port-mode excitations automatically.".into());
        }
        let mut ports = Vec::new();
        let mut ids = BTreeSet::new();
        let mut count = 0;
        let n_cells = mesh.axes[axis].len() - 1;
        for p in entries {
            keys(
                p,
                &[
                    "id",
                    "type",
                    "normal_axis",
                    "direction",
                    "sheet_bounds_m",
                    "modes",
                    "deembed_m",
                    "beta_probe_planes",
                    "line_observer",
                ],
            )?;
            let id = p["id"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("Wave port needs an id.")?
                .to_owned();
            if !ids.insert(id.clone()) {
                return Err("Wave port ids must be unique.".into());
            }
            let direction = match p["direction"].as_i64() {
                Some(1) => 1,
                Some(-1) => -1,
                _ => return Err("Wave direction must be +1 or -1.".into()),
            };
            let sheet = numbers::<6>(&p["sheet_bounds_m"])?;
            if (0..3).filter(|a| *a != axis).any(|a| {
                (sheet[2 * a] - mesh.axes[a][0]).abs() > 1e-12
                    || (sheet[2 * a + 1] - mesh.axes[a].last().unwrap()).abs() > 1e-12
            }) {
                return Err(
                    "A wave port must span the complete transverse domain cross-section.".into(),
                );
            }
            if sheet[2 * axis] != sheet[2 * axis + 1] {
                return Err(PLANE.into());
            }
            let plane_node = node(&mesh.axes[axis], sheet[2 * axis])?;
            let source_node = plane_node
                .checked_add_signed(-(direction as isize))
                .ok_or(PLANE)?;
            if source_node < pml + 4 || source_node + pml + 4 > n_cells {
                return Err("Wave ports need at least four clear cells between the source plane and the absorber.".into());
            }
            let mut modes = Vec::new();
            for m in array(&p["modes"])? {
                let mode = match m["family"].as_str() {
                    Some("te" | "tm") => {
                        keys(m, &["family", "m", "n"])?;
                        (
                            if m["family"] == "te" {
                                ModeFamily::Te
                            } else {
                                ModeFamily::Tm
                            },
                            integer(&m["m"])?,
                            integer(&m["n"])?,
                        )
                    }
                    Some("tem") => {
                        keys(m, &["family", "index"])?;
                        (ModeFamily::Tem, integer(&m["index"])?, 0)
                    }
                    _ => return Err(MODES.into()),
                };
                if modes.contains(&mode) || mode.1 > 512 || mode.2 > 512 {
                    return Err(MODES.into());
                }
                modes.push(mode);
            }
            count += modes.len();
            if modes.is_empty() || modes.len() > 16 || count > 64 {
                return Err(MODES.into());
            }
            let deembed_m = optional(p, "deembed_m", number, 0.)?;
            let beta_probe_planes = optional(p, "beta_probe_planes", integer, 0)?;
            if deembed_m < 0. || !(beta_probe_planes == 0 || (3..=64).contains(&beta_probe_planes))
            {
                return Err(SPAN.into());
            }
            let line = p
                .get("line_observer")
                .map(|x| line(&mesh, axis, x))
                .transpose()?;
            if line.is_some() && (modes.len() != 1 || modes[0].0 != ModeFamily::Tem) {
                return Err("A line observer requires one TEM mode.".into());
            }
            let dx = mesh.axes[axis][plane_node + 1] - mesh.axes[axis][plane_node];
            let probe_guard = 1 + beta_probe_planes.saturating_sub(1);
            let guard = plane_node
                .checked_add_signed(direction as isize * probe_guard as isize)
                .ok_or(SPAN)?;
            let movement = deembed_m / dx;
            if movement > n_cells as f64 {
                return Err(SPAN.into());
            }
            // A reference may end exactly on a material interface. Only the
            // open propagation segment must have the port cross-section.
            let shift_cells = (movement - 1e-9).ceil().max(0.) as isize;
            let reference = plane_node
                .checked_add_signed(direction as isize * shift_cells)
                .ok_or(SPAN)?;
            let endpoint = if (movement - movement.round()).abs() < 1e-9 && shift_cells > 0 {
                reference
                    .checked_add_signed(-(direction as isize))
                    .ok_or(SPAN)?
            } else {
                reference
            };
            let end = if direction > 0 {
                guard.max(endpoint)
            } else {
                guard.min(endpoint)
            };
            if reference < pml || reference + pml > n_cells || end <= pml || end + pml >= n_cells {
                return Err(SPAN.into());
            }
            source::validate_reference_section(&mesh, axis, source_node, direction, layers, end)
                .map_err(continuation_error)?;
            ports.push(WavePort {
                id,
                normal_axis: axis,
                plane_node,
                direction,
                deembed_m,
                modes,
                beta_probe_planes,
                line,
            });
        }
        let scale = optional(settings, "dt_scale", number, 0.95)?;
        if !(0. < scale && scale < 1.) {
            return Err("Wave dt_scale must lie strictly between zero and one.".into());
        }
        let dt = mesh.cfl_limit() * scale;
        let frequencies = array(&scene["frequencies_hz"])?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>>>()?;
        if frequencies.is_empty()
            || frequencies.len() > 256
            || frequencies.iter().any(|f| *f <= 0. || *f * dt >= 0.5)
            || frequencies.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(FREQUENCY.into());
        }
        let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
        let record_channels: usize = ports
            .iter()
            .map(|p| p.modes.len() * (2 + p.beta_probe_planes) + usize::from(p.line.is_some()))
            .sum();
        let surface_nodes = mesh.axes[u].len() * mesh.axes[v].len();
        let setup_rows = (count * frequencies.len() + record_channels) as u64;
        let additional = setup_rows * surface_nodes as u64 * 160;
        if additional > host_cap.saturating_sub(700 * cells) as u64 {
            return Err("Wave modal preparation exceeds the host memory budget.".into());
        }
        let seconds = optional(settings, "seconds", number, 120.)?;
        if seconds <= 0. || seconds > 2400. {
            return Err("Wave aggregate deadline must be within 40 minutes.".into());
        }
        let settle_relative = optional(settings, "wave_settle_relative", number, 1e-7)?;
        if !(1e-12..=1e-3).contains(&settle_relative) {
            return Err("Wave settle ratio must be between 1e-12 and 1e-3.".into());
        }
        let reflection = optional(settings, "wave_cpml_reflection", number, 1e-12)?;
        let profiles = cpml_profiles(
            &mesh,
            dt,
            layers,
            CpmlSettings {
                reflection,
                kappa: 1.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .map_err(|e| format!("Wave CPML preparation failed: {e:?}."))?;
        let modes = ports
            .iter()
            .map(|p| mode_columns(&mesh, p, &frequencies, dt, &metals))
            .collect::<Result<Vec<_>>>()?;
        let (lo, hi) = (frequencies[0], frequencies[frequencies.len() - 1]);
        let length = mesh.axes[axis][n_cells] - mesh.axes[axis][0];
        let mut default_steps = 0;
        for m in &modes {
            let (_, t0, t) = aux_line::pulse(lo, hi, m.cutoff)?;
            let speed = (1. - (m.cutoff / lo).powi(2)).sqrt() / (m.eps * m.mu).sqrt();
            default_steps =
                default_steps.max(((t0 + 7.5 * t + 4. * length / speed) / dt).ceil() as usize);
        }
        let steps = optional(settings, "time_steps", integer, default_steps)?;
        if !(16..=1_000_000).contains(&steps) {
            return Err("Wave time_steps lies outside the admitted step extent.".into());
        }
        let mut record = RecordPlan::default();
        let mut sources = Vec::new();
        for (i, (p, m)) in ports.iter().zip(&modes).enumerate() {
            let k = p.plane_node;
            let dir = p.direction;
            let mm = &m.by_frequency;
            post::append_modal_plane(&mut record, &mesh, axis, k, dir, i, ChannelKind::Mode, mm)?;
            post::append_modal_plane(
                &mut record,
                &mesh,
                axis,
                k.checked_add_signed(-3 * dir as isize).ok_or(SPAN)?,
                dir,
                i,
                ChannelKind::Leak,
                mm,
            )?;
            for j in 0..p.beta_probe_planes {
                post::append_modal_plane(
                    &mut record,
                    &mesh,
                    axis,
                    k.checked_add_signed(j as isize * dir as isize)
                        .ok_or(SPAN)?,
                    dir,
                    i,
                    ChannelKind::Beta,
                    mm,
                )?;
            }
            if let Some((vertices, loop_nodes)) = p.line {
                post::append_tem_line(
                    &mut record,
                    &mesh,
                    i,
                    axis,
                    k,
                    dir,
                    vertices,
                    loop_nodes,
                    frequencies.len(),
                )?;
            }
        }
        let record_bytes = record.record_words(steps)? * 8;
        if record_bytes > cap || record_bytes > host_cap {
            return Err("Wave time record exceeds the memory budget.".into());
        }
        for (i, (p, m)) in ports.iter().zip(&modes).enumerate() {
            for (j, mode) in m.by_frequency[0].iter().enumerate() {
                let aux = AuxLine::build(
                    mode.family,
                    m.eps,
                    m.mu,
                    mode.cutoff_eigenvalue_per_m2,
                    m.delta,
                    dt,
                    lo,
                    hi,
                    m.cutoff,
                    steps,
                )?;
                sources.push(broadband::compile(
                    &mesh,
                    layers,
                    axis,
                    p.plane_node,
                    p.direction,
                    mode,
                    aux,
                    i,
                    j,
                )?);
            }
        }
        let mut modal_metadata = Vec::new();
        let mut by_port = Vec::new();
        for mode in modes {
            modal_metadata.extend(mode.metadata);
            by_port.push(mode.by_frequency);
        }
        Ok(Self {
            mesh,
            ports,
            frequencies_hz: frequencies,
            dt_s: dt,
            steps,
            seconds,
            device_cap_bytes: cap,
            layers,
            profiles,
            settle_relative,
            record,
            sources,
            modes: by_port,
            modal_metadata,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::wave_port) fn guide() -> (Value, Value) {
        let dx = 0.02286 / 16.;
        let coords = |n| (0..=n).map(|i| i as f64 * dx).collect::<Vec<_>>();
        let port = |id, k, d| {
            json!({"id":id,"type":"wave","normal_axis":"z","direction":d,
            "sheet_bounds_m":[0.,16.*dx,0.,8.*dx,k as f64*dx,k as f64*dx],
            "modes":[{"family":"te","m":1,"n":0}],"deembed_m":22.*dx})
        };
        let scene = json!({"schema":"metaclaw.antenna-scene/1","units":"m","materials":[],"dielectrics":[],
            "conductors":[],"initial_conductor_ids":[],"ports":[port("P1",26,1),port("P2",74,-1)],
            "frequencies_hz":[8.5e9,10e9,12e9],"mesh":{"axes_m":{"x":coords(16),"y":coords(8),"z":coords(100)},"pml_cells":20},
            "boundary":{"type":"faces","faces":{"x_low":"pec","x_high":"pec","y_low":"pec","y_high":"pec","z_low":"pml","z_high":"pml"}}});
        (
            scene,
            json!({"time_steps":4000,"wave_settle_relative":1e-7}),
        )
    }

    #[test]
    fn integrated_scene_features_fail_closed() {
        let check = |scene: Value, settings: Value, message| {
            assert!(WaveScenePlan::requested(&scene));
            assert_eq!(
                WaveScenePlan::from_request(&scene, None, &settings).err().as_deref(),
                Some(message),
            );
        };
        let (scene, settings) = guide();
        for (key, value, message) in [
            (
                "excitation_port_ids",
                json!(["P1"]),
                "Wave ports cannot use lumped multiport excitation selection.",
            ),
            (
                "port_record",
                json!(true),
                "Wave ports do not support the retained lumped port record.",
            ),
            ("radiation", json!({}), "Wave ports do not support radiation or spectral exports."),
            ("surface_current", json!({}), "Wave ports do not support radiation or spectral exports."),
            ("field_export", json!({}), "Wave ports do not support radiation or spectral exports."),
        ] {
            let mut combined = settings.clone();
            combined[key] = value;
            check(scene.clone(), combined, message);
        }
        let mut magnetic = scene.clone();
        magnetic["boundary"]["faces"]["x_low"] = json!("pmc");
        check(magnetic, settings.clone(), "Wave ports do not support magnetic walls.");

        let mut symmetric = scene.clone();
        symmetric["symmetry"] = json!({"plane":"x_low","kind":"electric"});
        check(symmetric, settings.clone(), "Wave ports do not support symmetry planes.");

        let mut lumped = scene.clone();
        lumped["lumped_elements"] = json!([{"id":"load","kind":"resistor"}]);
        check(lumped, settings.clone(), "Wave ports cannot share a scene with lumped elements.");

        let dx = 0.02286 / 16.;
        for loss in [
            json!({"kind":"loss_tangent","tan_delta":0.01}),
            json!({"kind":"loss_tangent","tan_delta":0.01,"model":"per_frequency"}),
            json!({"kind":"debye","poles":[{"delta_epsilon":0.2,"tau_seconds":1e-11}]}),
            json!({"kind":"djordjevic_sarkar","eps_r":2.2,"tan_delta":0.01,"at_hz":10e9,"f_low_hz":1e9,"f_high_hz":100e9}),
        ] {
            let mut lossy = scene.clone();
            lossy["materials"] = json!([{"id":"fill","epsilon_r":2.2,"mu_r":1.,"loss":loss}]);
            lossy["dielectrics"] = json!([{"id":"fill","material_id":"fill",
                "bounds_m":[0.,16.*dx,0.,8.*dx,0.,100.*dx]}]);
            check(
                lossy,
                settings.clone(),
                "Loss-tangent and dispersive materials are not admitted by wave scenes.",
            );
        }
    }

    #[test]
    fn scene_contract_refuses_incompatible_combinations() {
        fn check(change: impl Fn(&mut Value, &mut Value), message: &str) {
            let (mut s, mut settings) = guide();
            change(&mut s, &mut settings);
            let error = WaveScenePlan::from_request(&s, None, &settings)
                .err()
                .expect("request must fail closed");
            assert_eq!(error, message);
        }
        check(
            |s, _| s["ports"][0]["type"] = json!("lumped"),
            "Wave and lumped ports cannot share one scene.",
        );
        check(
            |s, _| s["units"] = json!("mm"),
            "Wave ports require the SI antenna-scene/1 contract.",
        );
        check(|s, _| s["ports"][1]["normal_axis"] = json!("y"), AXIS);
        check(
            |s, _| s["ports"][0]["sheet_bounds_m"][1] = json!(0.01),
            "A wave port must span the complete transverse domain cross-section.",
        );
        check(
            |s, _| {
                s["ports"][0]["sheet_bounds_m"][4] = json!(0.0002);
                s["ports"][0]["sheet_bounds_m"][5] = json!(0.0002);
            },
            PLANE,
        );
        check(
            |s, _| s["mesh"]["axes_m"]["z"][1] = json!(0.0007),
            "Wave-port continuation requires uniform normal cell widths through the absorber and the reference section.",
        );
        check(
            |s, _| {
                let dx = 0.02286 / 16.;
                s["ports"][0]["sheet_bounds_m"][4] = json!(22. * dx);
                s["ports"][0]["sheet_bounds_m"][5] = json!(22. * dx);
            },
            "Wave ports need at least four clear cells between the source plane and the absorber.",
        );
        check(|s, _| s["boundary"]["faces"]["x_low"] = json!("pml"), FACES);
        check(
            |s, _| s["frequencies_hz"] = json!([8.5e9, 15e9]),
            "Unretained mode TE0,1 propagates at 15000000000 Hz; retain it or narrow the frequency roster.",
        );
        check(
            |s, _| s["frequencies_hz"] = json!([1e9, 5e9]),
            "Retained mode TE1,0 is below its discrete cutoff at 1000000000 Hz.",
        );
        check(|s, _| s["frequencies_hz"] = json!([10e9, 8.5e9]), FREQUENCY);
        check(
            |_, p| p["precision"] = json!("float32"),
            "Wave ports run in float64 only.",
        );
        check(
            |s, _| {
                s["materials"] =
                    json!([{"id":"loss","epsilon_r":1.,"mu_r":1.,"loss":{"kind":"loss_tangent"}}])
            },
            "Loss-tangent and dispersive materials are not admitted by wave scenes.",
        );
        check(|s, _| s["ports"][0]["modes"] = json!([]), MODES);
        check(|s, _| s["ports"][0]["beta_probe_planes"] = json!(2), SPAN);
        check(
            |_, p| p["seconds"] = json!(2401.),
            "Wave aggregate deadline must be within 40 minutes.",
        );
        check(
            |s, _| s["frequencies_hz"] = json!([6.7e9, 12.4e9]),
            "The frequency roster is too wide for one pulse above cutoff.",
        );
        check(
            |s, _| {
                let dx = 0.02286 / 16.;
                s["materials"] = json!([{"id":"fill","epsilon_r":2.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}]);
                s["dielectrics"] = json!([{"id":"end","material_id":"fill","bounds_m":[0.,16.*dx,0.,8.*dx,0.,26.*dx]}]);
            },
            "The wave-port cross-section changes before the absorber terminates it.",
        );
        check(
            |s, _| {
                let dx = 0.02286 / 16.;
                s["materials"] = json!([{"id":"fill","epsilon_r":2.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.001}}]);
                s["dielectrics"] = json!([{"id":"fill","material_id":"fill","bounds_m":[0.,16.*dx,0.,8.*dx,0.,100.*dx]}]);
            },
            "Wave-port continuations must be lossless.",
        );
        check(
            |s, _| {
                let dx = 0.02286 / 16.;
                s["conductors"] = json!([{"id":"strip","kind":"sheet","role":"fixed","bounds_m":[6.*dx,10.*dx,4.*dx,4.*dx,0.,100.*dx]}]);
            },
            TE,
        );
        check(
            |s, _| s["ports"][0]["modes"] = json!([{"family":"tem","index":0}]),
            TEM,
        );
        check(
            |s, _| {
                let dx = 0.02286 / 16.;
                s["ports"][0]["modes"] = json!([{"family":"tem","index":0}]);
                s["conductors"] = json!([{"id":"strip","kind":"sheet","role":"fixed","bounds_m":[6.*dx,10.*dx,4.*dx,4.*dx,0.,100.*dx]}]);
                s["materials"] = json!([{"id":"fill","epsilon_r":2.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.}}]);
                s["dielectrics"] = json!([{"id":"fill","material_id":"fill","bounds_m":[0.,16.*dx,0.,4.*dx,0.,100.*dx]}]);
            },
            "Quasi-TEM ports on an inhomogeneous cross-section are not admitted in this release.",
        );
        check(
            |s, _| {
                let coords = (0..=130).map(|n| n as f64 * 0.001).collect::<Vec<_>>();
                s["mesh"]["axes_m"] = json!({"x":coords,"y":coords,"z":coords});
            },
            "Wave scene exceeds the two-million-cell admission cap.",
        );
    }
}
