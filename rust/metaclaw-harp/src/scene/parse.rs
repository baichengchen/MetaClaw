use super::*;
use std::collections::BTreeSet;
#[path = "loss_model.rs"]
mod loss_model;
#[path = "radiation_exterior.rs"]
mod radiation_exterior;

fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into()) }
}
fn object(v: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let o = v.as_object().ok_or("expected object")?;
    require(
        required.iter().all(|k| o.contains_key(*k))
            && o.keys()
                .all(|k| required.contains(&k.as_str()) || optional.contains(&k.as_str())),
        "unknown or missing contract field",
    )
}
fn num(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("finite number required".into())
}
fn number(v: &Value, low: f64, high: f64) -> Result<f64> {
    let n = num(v)?;
    require(n >= low && n <= high, "number outside admitted range")?;
    Ok(n)
}
fn uint(v: &Value, low: usize, high: usize) -> Result<usize> {
    let n = usize::try_from(v.as_u64().ok_or("integer required")?).map_err(mapped)?;
    require(n >= low && n <= high, "integer outside admitted range")?;
    Ok(n)
}
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or("text required".into())
}
fn id(v: &Value) -> Result<String> {
    let s = text(v)?;
    require(
        !s.is_empty()
            && s.len() <= 128
            && s.as_bytes()[0].is_ascii_alphanumeric()
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c)),
        "bounded identifier required",
    )?;
    Ok(s.into())
}
fn list(v: &Value, lo: usize, hi: usize) -> Result<&Vec<Value>> {
    let a = v.as_array().ok_or("array required")?;
    require(
        a.len() >= lo && a.len() <= hi,
        "array count outside admitted range",
    )?;
    Ok(a)
}
fn values(v: &Value, lo: usize, hi: usize) -> Result<Vec<f64>> {
    list(v, lo, hi)?.iter().map(num).collect()
}
fn arr<const N: usize>(v: &Value) -> Result<[f64; N]> {
    values(v, N, N)?
        .try_into()
        .map_err(|_| "wrong array length".into())
}
fn bounds(v: &Value, sheet: bool) -> Result<[f64; 6]> {
    let b = arr(v)?;
    require(
        b.iter().all(|x| x.abs() <= 100.)
            && (0..3).all(|a| b[2 * a] <= b[2 * a + 1])
            && (0..3).filter(|&a| b[2 * a] == b[2 * a + 1]).count() == usize::from(sheet),
        "invalid physical box/sheet",
    )?;
    Ok(b)
}
fn height_overlap(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|i| a[2 * i + 1].min(b[2 * i + 1]) - a[2 * i].max(b[2 * i]) > 1e-12)
}
fn inside(p: [f64; 3], b: [f64; 6]) -> bool {
    (0..3).all(|a| b[2 * a] - 1e-12 <= p[a] && p[a] <= b[2 * a + 1] + 1e-12)
}
pub(super) fn crosses(line: [[f64; 3]; 2], b: [f64; 6]) -> bool {
    let Some(a) = (0..3).find(|&a| line[0][a] != line[1][a]) else {
        return true;
    };
    if (0..3)
        .filter(|&q| q != a)
        .any(|q| line[0][q] < b[2 * q] - 1e-12 || line[0][q] > b[2 * q + 1] + 1e-12)
    {
        return false;
    }
    let lo = line[0][a].min(line[1][a]);
    let hi = line[0][a].max(line[1][a]);
    (lo + 1e-12).max(b[2 * a]) < (hi - 1e-12).min(b[2 * a + 1])
        || (b[2 * a] == b[2 * a + 1] && lo + 1e-12 < b[2 * a] && b[2 * a] < hi - 1e-12)
}
fn ids(v: &Value, lo: usize, hi: usize) -> Result<Vec<String>> {
    let a = list(v, lo, hi)?
        .iter()
        .map(id)
        .collect::<Result<Vec<_>>>()?;
    require(
        a.iter().collect::<BTreeSet<_>>().len() == a.len(),
        "duplicate identifiers",
    )?;
    Ok(a)
}
fn setting(v: &Value, key: &str, default: f64) -> Result<f64> {
    v.get(key).map_or(Ok(default), num)
}
fn setting_uint(v: &Value, key: &str, default: usize) -> Result<usize> {
    v.get(key).map_or(Ok(default), |n| uint(n, 1, usize::MAX))
}

pub(super) fn plan(
    scene: &Value,
    candidate: Option<&Value>,
    settings: &Value,
    allow_unaligned: bool,
) -> Result<ScenePlan> {
    plan_with_payloads(scene, candidate, settings, allow_unaligned, &[], 0)
}
pub(super) fn plan_with_payloads(
    scene: &Value,
    candidate: Option<&Value>,
    settings: &Value,
    allow_unaligned: bool,
    payloads: &[crate::physical::height_field::IndexedHeightPayload<'_>],
    maximum_payload_bytes: usize,
) -> Result<ScenePlan> {
    plan_reusing_with_payloads(
        scene,
        candidate,
        settings,
        allow_unaligned,
        None,
        None,
        payloads,
        maximum_payload_bytes,
    )
}

pub(super) fn plan_with_model_context(
    scene: &Value,
    candidate: Option<&Value>,
    settings: &Value,
    allow_unaligned: bool,
    model_blocker: Option<&str>,
) -> Result<ScenePlan> {
    plan_reusing(scene, candidate, settings, allow_unaligned, model_blocker, None)
}

pub(super) fn plan_reusing(
    scene: &Value,
    candidate: Option<&Value>,
    settings: &Value,
    allow_unaligned: bool,
    model_blocker: Option<&str>,
    previous: Option<&ScenePlan>,
) -> Result<ScenePlan> {
    plan_reusing_with_payloads(
        scene,
        candidate,
        settings,
        allow_unaligned,
        model_blocker,
        previous,
        &[],
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_reusing_with_payloads(
    scene: &Value,
    candidate: Option<&Value>,
    settings: &Value,
    allow_unaligned: bool,
    model_blocker: Option<&str>,
    previous: Option<&ScenePlan>,
    payloads: &[crate::physical::height_field::IndexedHeightPayload<'_>],
    maximum_payload_bytes: usize,
) -> Result<ScenePlan> {
    require(payloads.len() <= 16, "at most16 explicit height payloads")?;
    let mut payload_ids = BTreeSet::new();
    for payload in payloads {
        let name = id(&json!(payload.id))?;
        require(
            payload_ids.insert(name),
            "duplicate binary height payload id",
        )?;
    }
    let mut used_payloads = BTreeSet::new();
    let mut admitted_payload_bytes = 0usize;
    object(
        scene,
        &[
            "schema",
            "id",
            "revision",
            "name",
            "units",
            "provenance",
            "materials",
            "dielectrics",
            "conductors",
            "initial_conductor_ids",
            "ports",
            "frequencies_hz",
            "targets",
            "mesh",
            "boundary",
        ],
        &["excitations", "height_fields", "symmetry", "lumped_elements", "excitation", "edge_overrides", "conductor_edges"],
    )?;
    let plane_wave = scene.get("excitation")
        .map(crate::plane_wave::Spec::from_json).transpose()?;
    if plane_wave.is_some() {
        super::plane_wave::admit_interactions(scene, settings)?;
        require(["source_amplitude", "source_phase_rad", "source_frequency_hz", "source_width_hz"]
            .iter().all(|key| settings.get(*key).is_none()),
            "Plane-wave pulse cannot be combined with lumped-source settings")?;
    }
    require(
        scene["schema"] == "metaclaw.antenna-scene/1" && scene["units"] == "m",
        "physical scene schema/units",
    )?;
    let board_layout = scene["provenance"]["source_schema"] == crate::layout_em::BOARD_INPUT_SCHEMA;
    let board_edges = scene.get("conductor_edges");
    require(board_edges.is_none() || board_layout, "conductor_edges requires a board layout")?;
    require(board_edges.is_none() || settings.get("thin_conductor_edges").is_none(),
        "A board conductor edge declaration cannot be combined with settings.thin_conductor_edges")?;
    let thin_edge_requested = board_edges.is_some() || settings.get("thin_conductor_edges").is_some();
    let transport_cap = if board_layout {
        setting_uint(settings, "host_memory_bytes", 32 * 1024 * 1024 * 1024)?
    } else { 1024 * 1024 };
    let conductor_cap = if board_layout { 262_144 } else { 4096 };
    require(
        serde_json::to_vec(scene).map_err(mapped)?.len() <= transport_cap,
        if board_layout { "scene exceeds transport memory contract" } else { "scene exceeds 1MiB transport contract" },
    )?;
    id(&scene["id"])?;
    uint(&scene["revision"], 0, i32::MAX as usize)?;
    require(
        !text(&scene["name"])?.is_empty()
            && text(&scene["name"])?.len() <= 200
            && scene["provenance"].is_object(),
        "scene name/provenance",
    )?;
    object(
        settings,
        &[],
        &[
            "seconds",
            "host_memory_bytes",
            "device_memory_bytes",
            "storage_bytes",
            "time_steps",
            "duration_ns",
            "dt_scale",
            "source_amplitude",
            "source_phase_rad",
            "source_frequency_hz",
            "source_width_hz",
            "use_graph",
            "harp_mode",
            "pml_profile",
            "field_observer",
            "thin_conductor_edges",
            "power_outputs",
            "dielectric_loss_by_material",
            "power_monitor_max_bytes",
            "radiation_flux_box_m",
            "radiation_flux_boxes_m",
            "finite_conductor",
            "automatic_duration",
            "precision",
            "multi_device",
            "port_record",
            "radiation",
            "surface_current",
            "field_export",
            "excitation_port_ids",
        ],
    )?;
    super::multi_device::parse(settings, scene)?;
    if let Some(value) = settings.get("port_record") {
        require(value.is_boolean(), "port_record must be boolean")?;
        if value == &Value::Bool(true) {
            require(
                settings.get("harp_mode").is_none_or(|mode| mode == "direct"),
                "port_record requires Direct propagation",
            )?;
        }
    }
    if let Some(precision) = settings.get("precision") {
        require(plane_wave.is_some(), "unknown or missing contract field")?;
        require(precision == "float64", "Plane-wave TFSF runs in FP64 only")?;
    }
    let automatic_duration = settings
        .get("automatic_duration")
        .map(|value| DurationPolicy::from_json(value).map_err(|e| e.message))
        .transpose()?;
    if automatic_duration.is_some() {
        require(
            settings.get("harp_mode").is_none_or(|m| m == "direct"),
            "Automatic duration requires explicit Direct propagation",
        )?;
    }
    // Surface-admittance copper on finite-conductivity solids (contract.settings).
    let copper_options = settings
        .get("finite_conductor")
        .map(|options| -> Result<Value> {
            require(
                options["method"] == "surface_admittance",
                "Explicit supported finite conductor numerical method required",
            )?;
            crate::surface_copper::SurfaceOptions::from_json(options).map_err(|e| e.to_string())?;
            Ok(options.clone())
        })
        .transpose()?;
    // Physical power outputs and closed radiation monitors (contract.settings).
    let power = match settings.get("power_outputs") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("power_outputs must be boolean".into()),
    };
    let loss_by_material = match settings.get("dielectric_loss_by_material") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("dielectric_loss_by_material must be boolean".into()),
    };
    if loss_by_material {
        require(power, "dielectric_loss_by_material requires complete native power_outputs")?;
        require(
            scene.get("symmetry").is_none() && scene.get("height_fields").is_none(),
            "dielectric_loss_by_material is not implemented for symmetry planes or height fields",
        )?;
        require(
            settings.get("precision").is_none(),
            "dielectric_loss_by_material is implemented for the single-precision driven-port route only",
        )?;
    }
    let flux_error = |e: crate::near_to_far::SurfaceError| e.to_string();
    let single = settings
        .get("radiation_flux_box_m")
        .map(|b| crate::near_to_far::flux::validate_bounds(b, "radiation_flux_box_m"))
        .transpose()
        .map_err(flux_error)?;
    if single.is_some() {
        require(
            power,
            "radiation_flux_box_m requires complete native power_outputs",
        )?;
    }
    if let Some(b) = settings.get("radiation_flux_boxes_m") {
        let boxes = crate::near_to_far::flux::validate_boxes(b).map_err(flux_error)?;
        require(
            power,
            "radiation_flux_boxes_m requires complete native power_outputs",
        )?;
        require(
            single.is_none_or(|s| s == boxes[0]),
            "radiation_flux_box_m must equal the first radiation_flux_boxes_m entry; declare one primary monitor",
        )?;
    }
    require(
        settings.get("harp_mode").is_none_or(|m| m == "direct"),
        "general PEC scene currently admits Direct only",
    )?;
    require(
        settings.get("use_graph").is_none_or(|v| v == true),
        "GPU scene route requires graph execution",
    )?;
    let duration = setting(settings, "duration_ns", 20.)?;
    let scale = setting(settings, "dt_scale", 1.)?;
    let seconds = setting(settings, "seconds", 600.)?;
    require(
        duration > 0. && duration <= 100. && scale > 0. && scale <= 1. && seconds > 0.,
        "duration/dt/deadline out of range",
    )?;
    let host_cap = setting_uint(settings, "host_memory_bytes", 32 * 1024 * 1024 * 1024)?;
    let device_cap = setting_uint(settings, "device_memory_bytes", 16 * 1024 * 1024 * 1024)?;
    let storage_cap = setting_uint(settings, "storage_bytes", 64 * 1024 * 1024 * 1024)?;
    let step_cap = setting_uint(settings, "time_steps", 500000)?;
    // Opt-in power-monitor accumulator budget (default 512 MiB when absent).
    // It may not exceed either memory cap of the same request, so raising it
    // never admits more than the request already allows the solve to hold.
    if let Some(value) = settings.get(crate::near_to_far::flux::POWER_MONITOR_BUDGET_SETTING) {
        require(power, "power_monitor_max_bytes requires complete native power_outputs")?;
        let budget = value
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or("power_monitor_max_bytes must be a positive integer")?;
        require(
            budget <= host_cap as u64 && budget <= device_cap as u64,
            "power_monitor_max_bytes exceeds host_memory_bytes or device_memory_bytes",
        )?;
    }
    object(&scene["mesh"], &["axes_m", "pml_cells"], &[])?;
    object(&scene["mesh"]["axes_m"], &["x", "y", "z"], &[])?;
    let pml = uint(&scene["mesh"]["pml_cells"], 1, 32)?;
    let axis_nodes = if board_layout { 16_385 } else { 1025 };
    let mut axes = [
        values(&scene["mesh"]["axes_m"]["x"], 2 * pml + 3, axis_nodes)?,
        values(&scene["mesh"]["axes_m"]["y"], 2 * pml + 3, axis_nodes)?,
        values(&scene["mesh"]["axes_m"]["z"], 2 * pml + 3, axis_nodes)?,
    ];
    require(
        axes.iter()
            .all(|a| a.iter().all(|x| x.abs() <= 100.) && a.windows(2).all(|w| w[0] < w[1])),
        "grid must be finite and strictly increasing",
    )?;
    let exterior_padding =
        radiation_exterior::pad(scene, settings, &mut axes, pml, axis_nodes, board_layout)?;
    let mut effective_scene = std::borrow::Cow::Borrowed(scene);
    if exterior_padding.is_some() {
        let mesh_axes = &mut effective_scene.to_mut()["mesh"]["axes_m"];
        for (name, axis) in ["x", "y", "z"].into_iter().zip(&axes) {
            mesh_axes[name] = json!(axis);
        }
    }
    let scene = effective_scene.as_ref();
    let counts = axes.each_ref().map(|a| a.len() - 1);
    let cells = counts.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).ok_or("cell count overflow")
    })?;
    require(
        if board_layout { crate::Layout::new(counts).is_ok() } else { cells <= 64_000_000 },
        "shared grid/native field-offset limit exceeded",
    )?;
    let estimate = cells
        .checked_mul(600)
        .and_then(|n| n.checked_add(256 * 1024 * 1024))
        .ok_or("resource overflow")?;
    require(
        estimate <= host_cap && estimate <= device_cap,
        "grid preparation/allocation estimate exceeds budget",
    )?;
    let layers = face_layers(&scene["boundary"], pml)?;
    let pmc_faces = symmetry::pmc_faces(scene);
    let pec_faces = symmetry::pec_faces(scene);
    for (face, &is_pmc) in pmc_faces.iter().enumerate() {
        if is_pmc {
            let a = &axes[face / 2];
            let i = if face % 2 == 0 { 0 } else { a.len() - 3 };
            let first = a[i + 1] - a[i];
            let second = a[i + 2] - a[i + 1];
            require((first - second).abs() <= 1e-12 * first.max(second),
                "A PMC wall requires equal guard and adjacent cell widths for second-order closure.")?;
        }
    }
    require(
        !pmc_faces.iter().any(|&v| v) || copper_options.is_none(),
        "PMC walls with surface-admittance copper are not implemented.",
    )?;
    require(!pmc_faces.iter().any(|&v| v) || !thin_edge_requested,
        "PMC walls with thin-conductor edge corrections are not implemented.")?;
    let frequencies = values(&scene["frequencies_hz"], 1, 1024)?;
    require(
        frequencies.iter().all(|f| *f > 0. && *f <= 1e13)
            && frequencies.windows(2).all(|w| w[0] < w[1]),
        "frequency roster must be positive strictly increasing",
    )?;
    let mut target_ids = BTreeSet::new();
    for t in list(&scene["targets"], usize::from(plane_wave.is_none()), if board_layout { 41 } else { 32 })? {
        object(
            t,
            &["id", "start_hz", "stop_hz", "max_s11_db", "weight"],
            &[],
        )?;
        require(target_ids.insert(id(&t["id"])?), "duplicate target")?;
        let start = num(&t["start_hz"])?;
        let stop = num(&t["stop_hz"])?;
        require(
            frequencies[0] <= start
                && start <= stop
                && stop <= *frequencies.last().unwrap()
                && frequencies.iter().any(|f| start <= *f && *f <= stop),
            "target outside exact frequency roster",
        )?;
        number(&t["max_s11_db"], -100., 0.)?;
        number(&t["weight"], f64::MIN_POSITIVE, 1e6)?;
    }
    let mut materials: Vec<Material> = Vec::new();
    let mut losses = Vec::new();
    let mut dispersive_materials = Vec::new();
    let mut material_models = Vec::new();
    let thin_edge_correction = !board_layout && settings.get("thin_conductor_edges").is_some();
    let mut thin_edge_default_fallback = false;
    let blocker = model_blocker.or_else(|| {
        if board_layout { Some("the board route retains its existing frequency-specific material contract") }
        else if copper_options.is_some() { Some("surface copper does not support dispersive dielectric coupling") }
        else if power { Some("power outputs do not include dispersive dielectric dissipation") }
        else { None }
    });
    for m in list(&scene["materials"], 0, 64)? {
        object(
            m,
            &["id", "loss"],
            &["epsilon_r", "epsilon_r_diagonal", "mu_r", "mu_r_diagonal"],
        )?;
        let name = id(&m["id"])?;
        require(
            !materials.iter().any(|v| v.id == name),
            "duplicate material",
        )?;
        let diagonal = |key: &str| -> Result<[f64; 3]> {
            let k = format!("{key}_diagonal");
            require(
                m.get(key).is_some() != m.get(&k).is_some(),
                "declare scalar or diagonal material",
            )?;
            let a = if let Some(v) = m.get(key) {
                [num(v)?; 3]
            } else {
                arr(&m[k])?
            };
            require(
                a.iter().all(|x| *x >= 1. && *x <= 1000.),
                "material coefficient range",
            )?;
            Ok(a)
        };
        let mut epsilon_r = diagonal("epsilon_r")?;
        let mu_r = diagonal("mu_r")?;
        let mut dispersive = None;
        let loss = match text(&m["loss"]["kind"])? {
            "conductivity" => {
                object(&m["loss"], &["kind", "sigma_s_m"], &[])?;
                Loss {
                    tangent: None,
                    sigma: number(&m["loss"]["sigma_s_m"], 0., 1e8)?,
                }
            }
            "loss_tangent" => {
                object(&m["loss"], &["kind", "tan_delta"], &["model", "at_hz", "f_low_hz", "f_high_hz"])?;
                require(
                    m.get("epsilon_r").is_some(),
                    "diagonal loss tangent requires tensor conductivity support",
                )?;
                let tangent = number(&m["loss"]["tan_delta"], 0., 10.)?;
                let thin_edge_blocker = (thin_edge_correction && m["loss"].get("model").is_none())
                    .then_some("thin-edge correction requires one solve per frequency");
                let selected = loss_model::select(&name, &m["loss"], epsilon_r[0], tangent,
                    [frequencies[0],*frequencies.last().unwrap()], thin_edge_blocker.or(blocker))?;
                thin_edge_default_fallback |= thin_edge_blocker.is_some();
                material_models.push(selected.record);
                if let Some(model) = selected.material {
                    epsilon_r = [model.epsilon_inf;3];
                    dispersive = Some(model);
                    Loss { tangent: None, sigma: 0. }
                } else {
                    Loss { tangent: Some(tangent), sigma: 0. }
                }
            }
            "debye" | "djordjevic_sarkar" => {
                require(m.get("epsilon_r").is_some(), "dispersive materials require scalar epsilon_r")?;
                let model = crate::dispersive::from_loss_json(&m["loss"],epsilon_r[0],
                    [frequencies[0],*frequencies.last().unwrap()])?;
                epsilon_r = [model.epsilon_inf;3];
                dispersive = Some(model);
                Loss { tangent:None, sigma:0. }
            }
            _ => return Err("unsupported material loss".into()),
        };
        if let Some(t) = loss.tangent {
            require(
                core::f64::consts::TAU
                    * frequencies.last().unwrap()
                    * crate::physical::EPS0
                    * epsilon_r[0]
                    * t
                    <= 1e8,
                "frequency-specific conductivity range",
            )?;
        }
        if m["loss"]["kind"] != "loss_tangent" {
            let mut record = json!({"id":name,"requested_model":m["loss"]["kind"],
                "used_model":m["loss"]["kind"],"reason":"The material explicitly declares this loss law."});
            if let Some(model) = &dispersive {
                record["epsilon_inf"] = json!(model.epsilon_inf);
                record["pole_count"] = json!(model.poles.len());
                record["fit"] = model.fit.as_ref().map_or(Value::Null, |f|f.to_json());
            }
            material_models.push(record);
        }
        materials.push(Material {
            id: name,
            epsilon_r,
            mu_r,
            sigma_s_m: loss.sigma,
        });
        losses.push(loss);
        dispersive_materials.push(dispersive);
    }
    let mut geometry_ids = BTreeSet::new();
    let mut dielectrics: Vec<Solid> = Vec::new();
    for b in list(&scene["dielectrics"], 0, 4096)? {
        object(b, &["id", "material_id", "bounds_m"], &[])?;
        let name = id(&b["id"])?;
        require(geometry_ids.insert(name.clone()), "duplicate geometry id")?;
        let material = materials
            .iter()
            .position(|m| Some(m.id.as_str()) == b["material_id"].as_str())
            .ok_or("unknown material")?;
        let bb = bounds(&b["bounds_m"], false)?;
        require(
            !dielectrics.iter().any(|v| {
                (0..3).all(|a| {
                    bb[2 * a + 1].min(v.bounds[2 * a + 1]) - bb[2 * a].max(v.bounds[2 * a]) > 1e-12
                })
            }),
            "overlapping dielectric volumes require explicit partition",
        )?;
        dielectrics.push(Solid {
            id: name,
            material,
            bounds: bb,
        });
    }
    let mut height_fields = Vec::new();
    if let Some(fields) = scene.get("height_fields") {
        for value in list(fields, 0, 16)? {
            object(
                value,
                &["id", "material_id", "origin_m", "pitch_m", "shape"],
                &["heights_m", "height_levels_m", "payload_id"],
            )?;
            let name = id(&value["id"])?;
            require(geometry_ids.insert(name.clone()), "duplicate geometry id")?;
            let shape_values = list(&value["shape"], 2, 2)?;
            let shape = [
                uint(&shape_values[0], 1, 1024)?,
                uint(&shape_values[1], 1, 1024)?,
            ];
            let material = materials
                .iter()
                .position(|m| Some(m.id.as_str()) == value["material_id"].as_str())
                .ok_or("unknown height-field material")?;
            let count = shape[0] * shape[1];
            let heights = if let Some(raw) = value.get("heights_m") {
                require(
                    value.get("height_levels_m").is_none() && value.get("payload_id").is_none(),
                    "height geometry declared twice",
                )?;
                values(raw, count, count)?
            } else {
                let reference = id(&value["payload_id"])?;
                let levels = values(&value["height_levels_m"], 1, 256)?;
                require(
                    levels.iter().all(|v| *v >= 0.),
                    "height levels must be finite nonnegative",
                )?;
                let payload = payloads
                    .iter()
                    .find(|p| p.id == reference)
                    .ok_or("missing explicit binary height payload")?;
                require(
                    used_payloads.insert(reference),
                    "height payload may bind only one geometry record",
                )?;
                require(
                    payload.indices.len() == count,
                    "binary height payload length does not match exact shape",
                )?;
                require(
                    payload
                        .indices
                        .iter()
                        .all(|v| usize::from(*v) < levels.len()),
                    "binary height index outside declared levels",
                )?;
                let charge = count.checked_mul(9).ok_or("height payload byte overflow")?;
                admitted_payload_bytes = admitted_payload_bytes
                    .checked_add(charge)
                    .ok_or("height payload total overflow")?;
                require(
                    admitted_payload_bytes <= maximum_payload_bytes,
                    "binary height payload exceeds explicit raw+decoded byte budget",
                )?;
                payload
                    .indices
                    .iter()
                    .map(|i| levels[usize::from(*i)])
                    .collect()
            };
            let field = crate::physical::HeightField {
                id: name,
                material,
                origin_m: arr(&value["origin_m"])?,
                pitch_m: arr(&value["pitch_m"])?,
                shape,
                heights_m: heights,
            };
            field.validate(materials.len()).map_err(mapped)?;
            let bb = field.bounds();
            require(
                bb.iter().all(|v| v.abs() <= 100.),
                "height-field extent outside coordinate bound",
            )?;
            require(
                allow_unaligned || field.aligned(&axes),
                "height-field faces must align with Yee grid; explicit unaligned admission required",
            )?;
            require(
                !dielectrics.iter().any(|v| height_overlap(&bb, &v.bounds))
                    && !height_fields
                        .iter()
                        .any(|v: &crate::physical::HeightField| height_overlap(&bb, &v.bounds())),
                "height-field bounding volumes must not overlap other dielectric volumes",
            )?;
            for a in 0..3 {
                require(
                    bb[2 * a] > axes[a][layers[a][0]]
                        && bb[2 * a + 1] < axes[a][counts[a] - layers[a][1]],
                    "height field must be strictly interior to CPML interface",
                )?;
            }
            height_fields.push(field);
        }
    }
    require(
        used_payloads.len() == payloads.len(),
        "unused binary height payload refused",
    )?;
    let mut metals: Vec<Metal> = Vec::new();
    let mut finite: Vec<Solid> = Vec::new();
    let overlaps = |p: &[f64; 6], q: &[f64; 6]| {
        (0..3).all(|a| p[2 * a + 1].min(q[2 * a + 1]) - p[2 * a].max(q[2 * a]) > 1e-12)
    };
    for m in list(&scene["conductors"], if plane_wave.is_some() { 0 } else { 2 }, conductor_cap)? {
        object(
            m,
            &["id", "kind", "role", "bounds_m"],
            &["material_id", "constitutive_model"],
        )?;
        let name = id(&m["id"])?;
        require(geometry_ids.insert(name.clone()), "duplicate geometry id")?;
        let kind = text(&m["kind"])?;
        let role = text(&m["role"])?;
        require(
            matches!(kind, "sheet" | "solid") && matches!(role, "fixed" | "design"),
            "PEC sheet/solid and fixed/design required",
        )?;
        let bb = bounds(&m["bounds_m"], kind == "sheet")?;
        if m.get("material_id").is_some() || m.get("constitutive_model").is_some() {
            // Resolved volume conductivity: the box adds its conductivity to the
            // electric control-volume loss and is not a PEC state.
            require(
                m["constitutive_model"] == "finite_conductivity",
                "finite_conductivity and a known material_id must be declared together",
            )?;
            let material = materials
                .iter()
                .position(|v| Some(v.id.as_str()) == m["material_id"].as_str())
                .ok_or("finite_conductivity and a known material_id must be declared together")?;
            require(
                kind == "solid" && role == "fixed",
                "finite conductivity currently requires an explicit fixed solid",
            )?;
            require(
                losses[material].tangent.is_none() && losses[material].sigma > 0.,
                "positive finite bulk conductivity is required",
            )?;
            let declared = list(&scene["materials"], 0, 64)?
                .iter()
                .find(|v| v["id"] == m["material_id"])
                .ok_or("unknown material")?;
            require(
                declared.get("epsilon_r").and_then(Value::as_f64) == Some(1.)
                    && declared.get("mu_r").and_then(Value::as_f64) == Some(1.),
                "finite conductivity requires isotropic epsilon_r=mu_r=1",
            )?;
            require(
                !dielectrics.iter().any(|d| overlaps(&bb, &d.bounds)),
                "finite metal and dielectric volumes must not overlap",
            )?;
            require(
                !metals.iter().any(|o| overlaps(&bb, &o.bounds))
                    && !finite.iter().any(|o| overlaps(&bb, &o.bounds)),
                "finite metal volumes must not overlap another conductor",
            )?;
            finite.push(Solid {
                id: name,
                material,
                bounds: bb,
            });
            continue;
        }
        require(
            !finite.iter().any(|o| overlaps(&bb, &o.bounds)),
            "finite metal volumes must not overlap another conductor",
        )?;
        metals.push(Metal {
            id: name,
            bounds: bb,
            fixed: role == "fixed",
        });
    }
    if !height_fields.is_empty() {
        require(
            copper_options.is_none(),
            "height-field surface-copper integration requires separate admission",
        )?;
        require(
            !finite.iter().any(|v| {
                height_fields
                    .iter()
                    .any(|h| overlaps(&v.bounds, &h.bounds()))
            }),
            "height field overlaps finite conductor volume",
        )?;
    }
    let dielectric_count = dielectrics.len();
    for (k, b) in dielectrics
        .iter()
        .map(|v| v.bounds)
        .chain(metals.iter().map(|m| m.bounds))
        .chain(finite.iter().map(|v| v.bounds))
        .enumerate()
    {
        for a in 0..3 {
            // Explicit offline preparation may admit unaligned dielectric
            // boxes; conductors always bind whole Yee edges.
            if !(allow_unaligned && k < dielectric_count) {
                for side in 0..2 {
                    if !symmetry::is_dual_wall_coordinate(&axes, pmc_faces, a, b[2 * a + side]) {
                        geometry::node(&axes[a], b[2 * a + side])?;
                    }
                }
            }
            for (side, &layer) in layers[a].iter().enumerate() {
                let face = 2 * a + side;
                let wall = symmetry::position(&axes, face, pmc_faces[face]);
                let value = b[face];
                let dispersive = k < dielectric_count
                    && dispersive_materials[dielectrics[k].material].is_some();
                let inside = match (side, layer, dispersive) {
                    (0, 0, _) => value >= wall - 1e-12,
                    (_, 0, _) => value <= wall + 1e-12,
                    (0, _, true) => value >= axes[a][0],
                    (_, _, true) => value <= axes[a][counts[a]],
                    (0, depth, false) => value > axes[a][depth],
                    (_, depth, false) => value < axes[a][counts[a] - depth],
                };
                require(inside, if dispersive {
                    "Dispersive dielectric must remain inside the physical mesh."
                } else {
                    "Geometry must stay inside the exterior walls and strictly inside every CPML interface."
                })?;
            }
        }
    }
    // A dual-wall contact is a physical half-cell boundary, not an unaligned
    // material approximation. Extending into its inactive guard interval lets
    // the existing aligned compiler reproduce every active control volume.
    for solid in dielectrics.iter_mut().chain(finite.iter_mut()) {
        symmetry::extend_guard(&mut solid.bounds, &axes, pmc_faces);
    }
    for metal in &mut metals {
        symmetry::extend_guard(&mut metal.bounds, &axes, pmc_faces);
    }
    let initial = ids(&scene["initial_conductor_ids"], 0, conductor_cap)?;
    let valid_selection = |selected: &[String]| {
        require(
            selected
                .iter()
                .all(|id| metals.iter().any(|m| m.id == *id && !m.fixed)),
            "candidate must select declared design conductors only",
        )
    };
    valid_selection(&initial)?;
    let candidate = candidate
        .cloned()
        .unwrap_or_else(|| json!({"id":"initial","conductor_ids":initial}));
    object(&candidate, &["id", "conductor_ids"], &[])?;
    id(&candidate["id"])?;
    let selected = ids(&candidate["conductor_ids"], 0, conductor_cap)?;
    valid_selection(&selected)?;
    let declared_ports = list(&scene["ports"], usize::from(plane_wave.is_none()), if plane_wave.is_some() { 1 } else { 16 })?;
    let mut ports = Vec::with_capacity(declared_ports.len());
    let mut port_ids = BTreeSet::new();
    let mut port_support = BTreeSet::new();
    let mut first_geometry = None;
    let mut first_symmetry = None;
    let selected_set = selected.iter().cloned().collect();
    let finite_bounds: Vec<_> = finite.iter().map(|v| (v.id.clone(), v.bounds)).collect();
    for port in declared_ports {
    object(
        port,
        &[
            "id",
            "type",
            "reference_ohm",
            "positive_conductor_ids",
            "negative_conductor_ids",
            "sheet_bounds_m",
            "integration_line_m",
            "deembed_m",
        ],
        &["representation"],
    )?;
    let port_id = id(&port["id"])?;
    require(port_ids.insert(port_id.clone()), "duplicate port identifier")?;
    let reference_ohm = num(&port["reference_ohm"])?;
    require(reference_ohm > 0., "positive real port reference required")?;
    require(
        port["type"] == "lumped"
            && num(&port["deembed_m"])? == 0.
            && port.get("representation").is_none_or(|r| {
                r == "uniform_current_profile_v1" || r == crate::port_models::DISTRIBUTED_EDGES
                    || (board_layout && r == crate::port_models::UNIFORM_E)
            }),
        "positive-real-reference lumped uniform-current or distributed-edge port without deembedding required",
    )?;
    // distributed_edges lowers its geometric support exactly as the uniform
    // current profile, then installs local resistors (Python scene_plan).
    let distributed = port
        .get("representation")
        .is_some_and(|r| r == crate::port_models::DISTRIBUTED_EDGES);
    require(!distributed || !pmc_faces.iter().any(|&v| v),
        "PMC walls with distributed-edge ports are not implemented.")?;
    require(
        !(distributed && power),
        "Distributed raw V/H-loop observables do not admit legacy midpoint power/efficiency qualification",
    )?;
    let aperture = bounds(&port["sheet_bounds_m"], true)?;
    let line_rows = list(&port["integration_line_m"], 2, 2)?;
    let line = [arr(&line_rows[0])?, arr(&line_rows[1])?];
    require(
        line.iter().all(|&p| inside(p, aperture)),
        "integration line outside aperture",
    )?;
    require(
        (0..3).filter(|&a| line[0][a] != line[1][a]).count() == 1,
        "nonzero axis-aligned source line required",
    )?;
    let symmetry = symmetry::admit(scene, &axes, aperture, line, distributed)?;
    require(symmetry.is_none() || automatic_duration.is_none(),
        "Symmetry automatic duration requires full-structure monitor normalization.")?;
    require(!power || !pmc_faces.iter().enumerate().any(|(face, &pmc)| pmc
        && symmetry.as_ref().is_none_or(|s| s.plane != symmetry::FACES[face])),
        "PMC power monitors require exactly one declared image plane.")?;
    for a in 0..3 {
        for side in 0..2 {
            let face = 2 * a + side;
            let wall = symmetry::position(&axes, face, pmc_faces[face]);
            let value = aperture[face];
            let inside = if side == 0 {
                if layers[a][side] == 0 { value >= wall - 1e-12 } else { value > axes[a][layers[a][side]] }
            } else if layers[a][side] == 0 {
                value <= wall + 1e-12
            } else {
                value < axes[a][counts[a] - layers[a][side]]
            };
            require(inside, "The port aperture must stay inside the walls and strictly inside every CPML interface.")?;
        }
    }
    require(
        !metals.iter().any(|m| {
            (m.fixed || selected.contains(&m.id) || initial.contains(&m.id))
                && crosses(line, m.bounds)
        }),
        "PEC intersects source integration gap",
    )?;
    let terminals = [
        ids(&port["positive_conductor_ids"], 1, if board_layout { conductor_cap } else { 64 })?,
        ids(&port["negative_conductor_ids"], 1, if board_layout { conductor_cap } else { 64 })?,
    ];
    require(
        !terminals[0].iter().any(|s| terminals[1].contains(s)),
        "identical port terminals",
    )?;
    for side in 0..2 {
        require(
            // Terminals bind fixed PEC or fixed finite-conductivity solids.
            terminals[side].iter().all(|id| {
                metals.iter().any(|m| m.id == *id && m.fixed) || finite.iter().any(|f| f.id == *id)
            }) && metals
                .iter()
                .map(|m| (&m.id, m.bounds))
                .chain(finite.iter().map(|f| (&f.id, f.bounds)))
                .any(|(id, b)| terminals[side].contains(id) && inside(line[side], b)),
            "terminal contact must bind fixed conductors",
        )?;
    }
    let mut lowered_aperture = aperture;
    symmetry::extend_guard(&mut lowered_aperture, &axes, pmc_faces);
    let geometry = if let Some(previous) = previous.filter(|previous|
        declared_ports.len() == 1
        && super::reuse::same_geometry(previous, scene, &candidate, allow_unaligned)) {
        previous.geometry.clone()
    } else {
        geometry::lower(
            &axes,
            &metals,
            &selected_set,
            lowered_aperture,
            line,
            terminals,
            layers,
            pmc_faces,
            pec_faces,
            &finite_bounds,
        )?
    };
    require(
        declared_ports.len() == 1 || geometry.source.iter().all(|edge| port_support.insert(*edge)),
        "Lumped port supports must not overlap",
    )?;
    let support = if first_geometry.is_none() {
        first_geometry = Some(geometry);
        first_symmetry = symmetry;
        None
    } else {
        Some(ScenePortSupport { source: geometry.source, weights: geometry.weights })
    };
    ports.push(ScenePort { id: port_id, reference_ohm, geometry: support });
    }
    let geometry = if let Some(geometry) = first_geometry {
        geometry
    } else {
        geometry::passive(&axes, &metals, &selected_set, layers, &finite_bounds)?
    };
    let symmetry = first_symmetry;
    let distributed = declared_ports.first()
        .and_then(|port| port.get("representation"))
        .is_some_and(|r| r == crate::port_models::DISTRIBUTED_EDGES);
    let multiport = plane_wave.is_none() && (ports.len() != 1 || ports[0].reference_ohm != 50.);
    if multiport {
        require(
            declared_ports.iter().all(|p| p.get("representation").is_none_or(|r| r == "uniform_current_profile_v1")),
            "Multiport scenes require uniform-current lumped ports",
        )?;
        require(
            !power && automatic_duration.is_none() && copper_options.is_none()
                && settings.get("field_observer").is_none()
                && !thin_edge_requested,
            "Multiport scenes do not yet support power, field observers, automatic duration, thin-edge correction or surface copper",
        )?;
    }
    let excitation_columns = if let Some(requested) = settings.get("excitation_port_ids") {
        ids(requested, 1, ports.len())?.iter().map(|id| {
            ports.iter().position(|p| p.id == *id).ok_or_else(|| "unknown excitation port identifier".to_string())
        }).collect::<Result<Vec<_>>>()?
    } else {
        (0..ports.len()).collect()
    };
    if scene.get("lumped_elements").and_then(Value::as_array).is_some_and(|v| !v.is_empty()) {
        require(symmetry.is_none() && !pmc_faces.iter().any(|&v| v),
            "Lumped elements with PMC or symmetry boundaries are not supported.")?;
        require(!dispersive_materials.iter().any(Option::is_some),
            "Lumped elements with dispersive materials are not supported.")?;
    }
    let lumped_elements = lumped::parse(scene, &axes, &metals, &finite, &selected, layers, pmc_faces, pec_faces, &geometry)?;
    let dt = (if plane_wave.is_some() { 0.95 } else { 0.8 }) * scale
        / (299792458.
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
                .sqrt());
    let steps_f = (duration * 1e-9 / dt).ceil();
    require(
        steps_f.is_finite() && steps_f > 0. && steps_f <= step_cap as f64,
        "requested horizon exceeds step budget; horizon unchanged",
    )?;
    let steps = steps_f as usize;
    let center = (frequencies[0] + frequencies.last().unwrap()) / 2.;
    let mut amplitude = setting(settings, "source_amplitude", 1.)?;
    let mut phase = setting(settings, "source_phase_rad", 0.)?;
    if let Some(exc) = scene.get("excitations") {
        require(
            settings.get("source_amplitude").is_none()
                && settings.get("source_phase_rad").is_none(),
            "source declared twice",
        )?;
        let d = &list(exc, 1, 1)?[0];
        let k = text(&d["kind"])?;
        let field = match k {
            "lumped_voltage" => "amplitude_v",
            "lumped_current" => "amplitude_a",
            _ => return Err("unsupported drive".into()),
        };
        object(d, &["id", "kind", "port_id", field, "phase_rad"], &[])?;
        id(&d["id"])?;
        let source_port = ports.iter().find(|p| d["port_id"] == p.id)
            .ok_or("source port identity")?;
        amplitude = number(&d[field], f64::MIN_POSITIVE, 1e6)?
            * if k == "lumped_current" { source_port.reference_ohm } else { 1. };
        phase = num(&d["phase_rad"])?;
    }
    // Public source amplitudes refer to the full structure. Its electric
    // half-gap has half the Thevenin voltage; the magnetic half-aperture has
    // the same voltage and half the Norton current with twice the resistance.
    // Thus the existing 50-ohm current-to-voltage conversion remains the full
    // source conversion and is scaled once here with every voltage source.
    if let Some(symmetry) = &symmetry {
        amplitude *= symmetry.source_voltage_full_to_half();
    }
    let source = GaussianSource {
        amplitude,
        phase,
        frequency_hz: setting(settings, "source_frequency_hz", center)?,
        width_hz: setting(
            settings,
            "source_width_hz",
            (center * 0.2).max(frequencies.last().unwrap() - frequencies[0]),
        )?,
    };
    require(
        source.amplitude.is_finite()
            && source.amplitude > 0.
            && phase.abs() <= core::f64::consts::PI
            && source.frequency_hz > 0.
            && source.width_hz > 0.
            && frequencies.iter().all(|&f| f < 0.5 / dt),
        "source or Nyquist admission",
    )?;
    let source = if let Some(excitation) = &plane_wave {
        GaussianSource {
            amplitude: 0.,
            phase: 0.,
            frequency_hz: excitation.pulse.center_frequency_hz,
            width_hz: excitation.pulse.bandwidth_hz,
        }
    } else { source };
    // The product contract always supplies this profile when none is declared
    // (antenna_evaluation.contract DEFAULTS), then resolves it with the
    // HARP-027 exterior admission in report mode.
    if let Some(p) = settings.get("pml_profile") {
        object(
            p,
            &["grading_order", "kappa_max", "alpha_max", "reflection"],
            &[],
        )?;
        require(
            num(&p["alpha_max"])? == 0.,
            "shared HARP CPML supports declared zero alpha only",
        )?;
    }
    let boundary = json!({"pml_profile": settings.get("pml_profile").cloned().unwrap_or_else(
        || json!({"grading_order":3.,"kappa_max":1.,"alpha_max":0.,"reflection":1e-6}))});
    let admitted = crate::cpml_admission::admitted_scene_cpml_settings(
        &crate::cpml_admission::CpmlCase {
            scene,
            numerical_boundary: Some(&boundary),
            harp_cpml: None,
            auxiliary_cpml_axes: None,
        },
        &axes,
    )?;
    require(admitted.layers == layers, "CPML face layers differ")?;
    let cpml = admitted.parameters.settings;
    let mut cpml_effective = admitted.effective;
    if let Some(padding) = &exterior_padding {
        cpml_effective["exterior_padding"] = padding.clone();
    }
    if dielectrics.iter().any(|d| dispersive_materials[d.material].is_some()
        && (0..3).any(|a| (layers[a][0] > 0 && d.bounds[2*a] <= axes[a][layers[a][0]])
            || (layers[a][1] > 0 && d.bounds[2*a+1] >= axes[a][counts[a]-layers[a][1]]))) {
        cpml_effective["dispersive_overlap"] = json!({"supported":true,
            "constitutive_update":"coordinate-stretched curl followed by coupled passive ADE",
            "legacy_exterior_policy_scope":"The retained air-exterior admission verdict does not qualify a dispersive half-space termination."});
    }
    let mut thin_edge_exclude = Vec::new();
    let mut thin_edge_cylinders = Vec::new();
    let thin_edges = if let Some(e) = board_edges {
        require(
            e["method"] == crate::edge_hodge::METHOD,
            "conductor_edges requires method singular_hodge_v1",
        )?;
        let radius = num(&e["radius_m"])?;
        require(radius > 0., "conductor_edges requires a positive finite radius_m")?;
        match e["schema"].as_str() {
            Some("metaclaw.board-conductor-edges/1") => {
                object(e, &["schema", "method", "radius_m", "exclude_boxes_m"], &[])?;
                for row in list(&e["exclude_boxes_m"], 0, usize::MAX)? {
                    let b = arr::<6>(row)?;
                    require((0..3).all(|a| b[2 * a] < b[2 * a + 1]), "invalid conductor_edges exclusion box")?;
                    thin_edge_exclude.push(b);
                }
            }
            Some("metaclaw.board-conductor-edges/2") => {
                object(e, &["schema", "method", "radius_m", "exclude_cylinders_m"], &[])?;
                for row in list(&e["exclude_cylinders_m"], 0, usize::MAX)? {
                    object(row, &["barrel_id", "center_m", "z_m", "layers", "margin_m"], &[])?;
                    text(&row["barrel_id"])?;
                    let center = arr::<2>(&row["center_m"])?;
                    let z = arr::<2>(&row["z_m"])?;
                    require(z[0] < z[1], "invalid conductor_edges cylinder span")?;
                    require(num(&row["margin_m"])? > 0., "conductor_edges cylinder margin must be positive")?;
                    let layers = list(&row["layers"], 1, usize::MAX)?.iter().map(|layer| {
                        object(layer, &["z_m", "radius_m"], &[])?;
                        let height = num(&layer["z_m"])?;
                        let radius = num(&layer["radius_m"])?;
                        require(height >= z[0] - 1e-12 && height <= z[1] + 1e-12 && radius > 0.,
                            "invalid conductor_edges cylinder layer")?;
                        Ok((height, radius))
                    }).collect::<Result<_>>()?;
                    thin_edge_cylinders.push(crate::edge_hodge::Cylinder { center, z, layers });
                }
            }
            _ => return Err("conductor_edges requires schema /1 or /2".into()),
        }
        Some(radius)
    } else {
        settings
            .get("thin_conductor_edges")
            .map(|e| -> Result<f64> {
                object(e, &["method", "radius_m"], &[])?;
                require(
                    e["method"] == crate::edge_hodge::METHOD,
                    "thin_conductor_edges requires method singular_hodge_v1 and a positive finite radius_m",
                )?;
                number(&e["radius_m"], f64::MIN_POSITIVE, f64::MAX)
            })
            .transpose()?
    };
    let field = settings
        .get("field_observer")
        .map(|f| field(f, &frequencies))
        .transpose()?;
    let has_dispersion = dispersive_materials.iter().any(Option::is_some);
    if settings.get("multi_device").is_some() && has_dispersion {
        return Err(crate::multi_gpu::scene_slab::PHYSICS_REFUSAL.into());
    }
    if settings.get("port_record") == Some(&Value::Bool(true)) {
        require(symmetry.is_none() && !pmc_faces.iter().any(|&v| v),
            "Port recording with PMC or symmetry boundaries is not supported.")?;
        require(lumped_elements.is_empty(), "Port recording with lumped elements is not supported.")?;
        require(!has_dispersion, "Port recording with dispersive materials is not supported.")?;
    }
    let edge_overrides = scene.get("edge_overrides").map(super::edge_overrides::Overrides::parse).transpose()?;
    require(
        edge_overrides.is_none() || (!has_dispersion && (thin_edges.is_none() || board_edges.is_some()) && copper_options.is_none()),
        "edge_overrides cannot be combined with surface copper, thin-edge correction or dispersive materials",
    )?;
    require(
        edge_overrides.is_none() || (plane_wave.is_none() && symmetry.is_none()
            && lumped_elements.is_empty() && !pmc_faces.iter().any(|&enabled| enabled)
            && settings.get("multi_device").is_none()),
        "edge_overrides cannot be combined with plane waves, symmetry, lumped elements, PMC or multiple devices",
    )?;
    if has_dispersion {
        require(!pmc_faces.iter().any(|&v| v) && symmetry.is_none(),
            "Dispersive materials with PMC or symmetry boundaries are not supported.")?;
        require(settings.get("harp_mode").is_none_or(|v|v == "direct"),
            "dispersive materials currently require Direct mode")?;
        require(copper_options.is_none(), "dispersive materials with surface copper are unsupported")?;
        require(!power, "dispersive dielectric power output is not implemented")?;
    }
    // Conservative sparse allocation ceiling; interfaces may share an edge.
    // Count electric control intervals without assembling full metric arrays.
    let mut dispersive_edges = 0usize;
    let mut dispersive_slots = 0usize;
    if has_dispersion {
        for solid in &dielectrics {
            let Some(model) = &dispersive_materials[solid.material] else { continue; };
            let poles = model.poles.iter().filter(|p|p.delta_epsilon>0.).count();
            for component in 0..3 {
                let mut count = 1usize;
                for (a, axis) in axes.iter().enumerate() {
                    let n = if a == component {
                        axis.windows(2).filter(|w|w[0]<solid.bounds[2*a+1] && w[1]>solid.bounds[2*a]).count()
                    } else {
                        (1..axis.len()-1).filter(|&i| (axis[i-1]+axis[i])*0.5<solid.bounds[2*a+1]
                            && (axis[i]+axis[i+1])*0.5>solid.bounds[2*a]).count()
                    };
                    count = count.checked_mul(n).ok_or("dispersive support overflow")?;
                }
                dispersive_edges = dispersive_edges.checked_add(count).ok_or("dispersive support overflow")?;
                dispersive_slots = dispersive_slots.checked_add(count.checked_mul(poles).ok_or("dispersive support overflow")?).ok_or("dispersive support overflow")?;
            }
        }
    }
    let dispersive_bytes = dispersive_slots.checked_mul(48).and_then(|x| dispersive_edges.checked_mul(48).and_then(|y|x.checked_add(y)))
        .ok_or("dispersive allocation overflow")?;
    if let Some(field) = &field {
        for (face, &is_pmc) in pmc_faces.iter().enumerate() {
            if is_pmc {
                let a = &axes[face / 2];
                require(field.points.iter().all(|point| {
                    if face % 2 == 0 { point[face / 2] >= a[2] }
                    else { point[face / 2] <= a[a.len() - 3] }
                }), "PMC field observers require a full interior-cell collar beyond the wall.")?;
            }
        }
    }
    let sampled_loss = losses.iter().any(|l| l.tangent.is_some());
    let spectral = super::spectral::Request::parse(settings, &frequencies)?;
    if spectral.is_some() {
        require(settings.get("harp_mode").is_none_or(|m| m == "direct"),
            "Radiation and spectral exports require Direct propagation.")?;
        require(symmetry.is_none() && !pmc_faces.iter().any(|&v| v),
            "Radiation and spectral exports with PMC or symmetry boundaries are not supported.")?;
        require(lumped_elements.is_empty(),
            "Radiation and spectral exports with lumped elements are not supported.")?;
        require(sampled_loss || field.as_ref().is_none_or(|f| f.frequencies == frequencies),
            "Spectral products with a sparse broadband field observer are not supported.")?;
        require(!distributed || settings.get("radiation").is_none(),
            "Radiation power requires the power-conjugate rank-one port.")?;
        require(settings.get("radiation").is_none() || scene["boundary"]["type"] == "open",
            "Radiation requires an open vacuum exterior with symmetric CPML.")?;
    }
    if let Some(excitation) = &plane_wave {
        require(!has_dispersion, "Plane-wave TFSF does not support dispersive materials")?;
        require(!sampled_loss, "Plane-wave TFSF requires conductivity rather than sampled loss tangent")?;
        require(thin_edges.is_none(), "Plane-wave TFSF does not support thin-edge correction")?;
        require(copper_options.is_none(), "Plane-wave TFSF does not support surface copper")?;
        require(automatic_duration.is_none(), "Plane-wave TFSF does not support automatic duration")?;
        require(!distributed, "Plane-wave receive ports require the uniform current representation")?;
        require(!power && field.is_none() && spectral.is_none(), "Plane-wave TFSF uses its explicit scattering and receive observers")?;
        let admitted_span = 0.35 * excitation.pulse.bandwidth_hz;
        require(frequencies.iter().all(|&f| (f-excitation.pulse.center_frequency_hz).abs() <= admitted_span),
            "Plane-wave observation frequencies must lie within 0.35 of the pulse span from its centre")?;
        super::plane_wave::validate_observers(&scene["excitation"])?;
    }
    if let Some(policy) = &automatic_duration {
        // Validate the complete sampling schedule before native allocation or
        // propagation, including every independent material-loss forward.
        let validate = |frequencies_hz: &[f64]| {
            Monitor::new(
                policy.clone(),
                &MonitorParams {
                    dt_s: dt,
                    max_steps: steps,
                    frequencies_hz,
                    source_width_hz: source.width_hz,
                    source_frequency_hz: source.frequency_hz,
                    source_amplitude: source.amplitude,
                },
            )
            .map(|_| ())
            .map_err(|e| e.message)
        };
        if sampled_loss {
            for frequency in &frequencies {
                validate(std::slice::from_ref(frequency))?;
            }
        } else {
            validate(&frequencies)?;
        }
    }
    require(
        sampled_loss || has_dispersion || field.as_ref().is_none_or(|f| f.frequencies == frequencies),
        "nondispersive GPU scene currently requires observer and RF frequency rosters to match",
    )?;
    let material_forwards = if sampled_loss { frequencies.len() } else { 1 };
    let forwards = if plane_wave.is_some() { 1 } else { material_forwards * excitation_columns.len() };
    require(
        estimate
            .checked_add(admitted_payload_bytes)
            .is_some_and(|v| v <= host_cap),
        "height payload exceeds host preparation budget",
    )?;
    let field_values = field.as_ref().map_or(0, |f| {
        f.points.len() * f.components.len() * f.frequencies.len()
    });
    let field_bytes = field_values
        .checked_mul(512)
        .ok_or("observer transport overflow")?;
    let lumped_resources = lumped::resource_estimate(
        &lumped_elements, if sampled_loss { 1 } else { frequencies.len() }, forwards,
    )?;
    let estimated_host = estimate.checked_add(field_bytes)
        .and_then(|n| n.checked_add(dispersive_bytes))
        .and_then(|n| n.checked_add(lumped_resources.host)).ok_or("host allocation overflow")?;
    let estimated_device = estimate.checked_add(field_values.checked_mul(16).ok_or("observer allocation overflow")?)
        .and_then(|n| n.checked_add(dispersive_bytes))
        .and_then(|n| n.checked_add(lumped_resources.device)).ok_or("device allocation overflow")?;
    require(
        estimated_host
            .checked_add(admitted_payload_bytes)
            .is_some_and(|v| v <= host_cap)
            && estimated_device <= device_cap,
        if lumped_elements.is_empty() { "observer allocation exceeds budget" }
        else { "Observer and lumped-element allocation exceeds budget." },
    )?;
    let (host_estimate, device_estimate) = if multiport {
        let layout = crate::Layout::new(counts).map_err(mapped)?;
        let histories = steps.checked_mul(ports.len()).ok_or("multiport history overflow")?;
        let matrices = frequencies.len().checked_mul(ports.len())
            .and_then(|n| n.checked_mul(ports.len()))
            .and_then(|n| n.checked_mul(128)).ok_or("multiport matrix overflow")?;
        let host = layout.count(true).checked_add(layout.count(false))
            .and_then(|n| n.checked_mul(160))
            .and_then(|n| histories.checked_mul(64).and_then(|h| n.checked_add(h)))
            .and_then(|n| n.checked_add(matrices))
            .and_then(|n| n.checked_add(1024 * 1024 * 1024))
            .ok_or("multiport host estimate overflow")?;
        let device = cells.checked_mul(600)
            .and_then(|n| histories.checked_mul(32).and_then(|h| n.checked_add(h)))
            .and_then(|n| n.checked_add(1024 * 1024 * 1024))
            .ok_or("multiport device estimate overflow")?;
        require(host <= host_cap && device <= device_cap,
            "Multiport preparation and terminal histories exceed the memory budget")?;
        (host, device)
    } else {
        (estimated_host, estimated_device)
    };
    let storage = (cells * 64 + serde_json::to_vec(scene).map_err(mapped)?.len() * 8 + 65536)
        .checked_mul(forwards)
        .and_then(|x| x.checked_add(field_bytes))
        .and_then(|x| x.checked_add(admitted_payload_bytes))
        .and_then(|x| x.checked_add(lumped_resources.storage))
        .ok_or("storage overflow")?;
    require(storage <= storage_cap, "complete sweep storage budget")?;
    let finite_count = finite.len();
    let mut resource = json!({"grid_cells":cells,"grid_cells_xyz":counts,"declared_design_edges":geometry.design_edges,"source_edge_count":geometry.source.len(),"dt_seconds":dt,"required_time_steps_per_forward":steps,"forward_count":forwards,"required_time_steps_total":steps.checked_mul(forwards).ok_or("step total overflow")?,"duration_ns":duration,"estimated_host_bytes":host_estimate+admitted_payload_bytes,"estimated_device_bytes":device_estimate,"estimated_storage_bytes":storage,"estimates_are_measurements":false,"protected_conductor_ids":geometry.protected,"field_scalar_count":field.as_ref().map_or(0,|f|f.points.len()*f.components.len()),"material_scope":if sampled_loss{"frequency-specific conductivity; not broadband transient loss tangent"}else{"nondispersive conductivity"},"accuracy_qualified":false,"seconds":seconds});
    if !height_fields.is_empty() {
        resource["height_field_pixels"] = json!(
            height_fields
                .iter()
                .map(|f| f.heights_m.len())
                .sum::<usize>()
        );
        resource["height_payload_raw_and_decoded_bytes"] = json!(admitted_payload_bytes);
        resource["height_decoded_vector_capacity_bytes"] = json!(
            height_fields
                .iter()
                .map(|f| f.heights_m.capacity() * std::mem::size_of::<f64>())
                .sum::<usize>()
        );
    }
    if settings.get("port_record") == Some(&Value::Bool(true)) {
        let settings_bytes = serde_json::to_vec(settings).map_err(mapped)?.len();
        let candidate_bytes = serde_json::to_vec(&candidate).map_err(mapped)?.len();
        let boundary_bytes = serde_json::to_vec(&cpml_effective).map_err(mapped)?.len();
        let header_bytes = settings_bytes.checked_mul(2)
            .and_then(|n| n.checked_add(candidate_bytes))
            .and_then(|n| n.checked_add(boundary_bytes))
            .and_then(|n| n.checked_add(65536))
            .ok_or("port record metadata overflow")?;
        let record_bytes = steps.checked_mul(24)
            .and_then(|n| n.checked_add(header_bytes))
            .and_then(|n| n.checked_mul(forwards))
            .ok_or("port record storage overflow")?;
        let record_host = estimated_host.checked_add(record_bytes)
            .ok_or("port record host memory overflow")?;
        let record_storage = storage.checked_add(record_bytes)
            .ok_or("port record storage overflow")?;
        require(record_host <= host_cap, "port record exceeds host memory budget")?;
        require(record_storage <= storage_cap, "port record exceeds storage budget")?;
        resource["port_record_reserved_bytes"] = json!(record_bytes);
        resource["port_record_header_reserved_bytes_per_forward"] = json!(header_bytes);
        resource["estimated_host_bytes"] = json!(record_host);
        resource["estimated_storage_bytes"] = json!(record_storage);
    }
    if !board_layout && material_models.iter().any(|m| m["used_model"] != "conductivity") {
        resource["material_models"] = json!(material_models);
    }
    if thin_edge_default_fallback {
        resource["notes"] = json!(["Thin-edge correction uses one solve per frequency for loss-tangent materials."]);
    }
    if finite_count > 0 {
        // Only scenes with finite copper carry these keys, so saved PEC results
        // keep their exact resource record when reopened.
        resource["finite_conductor_count"] = json!(finite_count);
        resource["finite_conductor_model"] = json!("resolved_volume_conductivity");
    }
    if has_dispersion {
        if automatic_duration.is_some() {
            resource["automatic_duration_energy_scope"] = json!("Whole-grid E/H energy plus passive Debye pole stored energy; not dielectric dissipation or a power-closure certificate.");
        }
        resource["dispersive_support_upper_bound"] = json!({"electric_edges":dispersive_edges,
            "pole_states":dispersive_slots,"extra_bytes":dispersive_bytes,"bound_not_measured":true});
        resource["material_scope"] = json!(if sampled_loss {"causal Debye dielectric plus frequency-specific conductivity"} else {"causal broadband Debye dielectric"});
        resource["dispersive_materials"] = json!(materials.iter().zip(&dispersive_materials).filter_map(|(m,d)| d.as_ref().map(|d| {
            json!({"id":m.id,"epsilon_inf":d.epsilon_inf,"pole_count":d.poles.len(),
                "fit":d.fit.as_ref().map(|f|json!({"real_relative_error":f.real_relative_error,
                    "loss_peak_relative_error":f.loss_peak_relative_error,"check_frequency_count":f.check_frequency_count,
                    "corner_low_hz":f.corner_low_hz,"corner_high_hz":f.corner_high_hz}))})
        })).collect::<Vec<_>>());
    }
    if let Some(symmetry) = &symmetry {
        resource["symmetry"] = symmetry.record();
    }
    if !lumped_elements.is_empty() {
        resource["lumped_element_count"] = json!(lumped_elements.len());
        resource["lumped_capacitance_convention"] = json!("added_to_grid_gap_capacitance");
        resource["lumped_edge_count"] = json!(lumped_resources.edges);
        resource["estimated_lumped_host_bytes"] = json!(lumped_resources.host);
        resource["estimated_lumped_device_bytes"] = json!(lumped_resources.device);
        resource["estimated_lumped_storage_bytes"] = json!(lumped_resources.storage);
    }
    if multiport {
        resource["port_count"] = json!(ports.len());
        resource["port_ids"] = json!(ports.iter().map(|p| &p.id).collect::<Vec<_>>());
        resource["reference_ohms"] = json!(ports.iter().map(|p| p.reference_ohm).collect::<Vec<_>>());
        resource["source_edge_count_per_port"] = json!(ports.iter().enumerate().map(|(i,p)| if i == 0 { geometry.source.len() } else { p.geometry.as_ref().expect("admitted port geometry").source.len() }).collect::<Vec<_>>());
        resource["excitation_port_ids"] = json!(excitation_columns.iter().map(|&i| &ports[i].id).collect::<Vec<_>>());
        resource["material_preparation_count"] = json!(material_forwards);
        resource["preparation_reused_across_excitations"] = json!(true);
    }
    if let Some(padding) = exterior_padding {
        resource["exterior_padding"] = padding;
    }
    let excitation_sources = vec![source; excitation_columns.len()];
    let plan = ScenePlan {
        scene: effective_scene.into_owned(),
        candidate,
        settings: settings.clone(),
        axes,
        materials,
        losses,
        dispersive_materials,
        dielectrics,
        height_fields,
        metals,
        finite,
        thin_edges,
        thin_edge_exclude,
        thin_edge_cylinders,
        power,
        loss_by_material,
        copper_options,
        distributed,
        symmetry,
        allow_unaligned,
        geometry,
        lumped_elements,
        ports,
        excitation_columns,
        excitation_sources,
        plane_wave,
        edge_overrides,
        frequencies,
        sampled_loss,
        dt,
        steps,
        source,
        automatic_duration,
        layers,
        cpml,
        cpml_effective,
        field,
        field_support: std::sync::OnceLock::new(),
        spectral,
        spectral_support: std::sync::OnceLock::new(),
        pulse_support: std::sync::OnceLock::new(),
        resource,
    };
    if multiport {
        plan.validate_multiport_features()?;
    }
    Ok(plan)
}

/// Left/right CPML layer counts per axis; a PEC face uses the outer wall.
fn face_layers(boundary: &Value, pml: usize) -> Result<[[usize; 2]; 3]> {
    match boundary["type"].as_str() {
        Some("open") => {
            object(boundary, &["type", "padding_m"], &[])?;
            number(&boundary["padding_m"], f64::MIN_POSITIVE, 100.)?;
            Ok([[pml; 2]; 3])
        }
        Some("faces") => {
            object(boundary, &["type", "padding_m", "faces"], &[])?;
            number(&boundary["padding_m"], f64::MIN_POSITIVE, 100.)?;
            let names = ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"];
            object(&boundary["faces"], &names, &[])?;
            let mut layers = [[0; 2]; 3];
            for (k, name) in names.iter().enumerate() {
                layers[k / 2][k % 2] = match boundary["faces"][*name].as_str() {
                    Some("pml") => pml,
                    Some("pec" | "pmc") => 0,
                    _ => {
                        return Err("HARP antenna faces support pml, pec and pmc; mur and periodic need different native Yee boundary states".into());
                    }
                };
            }
            Ok(layers)
        }
        _ => Err("HARP antenna boundary needs open or six explicit faces".into()),
    }
}

fn field(v: &Value, frequencies: &[f64]) -> Result<FieldRequest> {
    object(
        v,
        &[
            "schema",
            "points",
            "components",
            "frequencies_hz",
            "source_floor_abs_v_s",
            "source_floor_relative",
            "available_power_w",
            "max_accumulator_bytes",
        ],
        &[],
    )?;
    require(
        v["schema"] == "metaclaw.harp-field-observer/1",
        "observer schema",
    )?;
    let mut seen = BTreeSet::new();
    let mut points = Vec::new();
    for p in list(&v["points"], 1, 256)? {
        object(p, &["id", "position_m"], &[])?;
        require(seen.insert(id(&p["id"])?), "duplicate observer point")?;
        let a = arr::<3>(&p["position_m"])?;
        require(
            a.iter().all(|x| x.abs() <= 100.),
            "observer coordinate range",
        )?;
        points.push(a);
    }
    let names = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];
    let mut components = Vec::new();
    for c in list(&v["components"], 1, 6)? {
        let k = names
            .iter()
            .position(|&n| Some(n) == c.as_str())
            .ok_or("unknown field component")?;
        require(!components.contains(&k), "duplicate component")?;
        components.push(k);
    }
    let observed = values(&v["frequencies_hz"], 1, 1024)?;
    require(
        observed.iter().all(|f| frequencies.contains(f))
            && observed.windows(2).all(|w| w[0] < w[1]),
        "observer frequency must be exact ordered scene samples",
    )?;
    number(&v["source_floor_abs_v_s"], 0., f64::MAX)?;
    number(&v["source_floor_relative"], 0., 1.)?;
    number(&v["available_power_w"], f64::MIN_POSITIVE, f64::MAX)?;
    let count = points.len() * components.len() * observed.len();
    require(
        count <= 32768 && count * 16 <= uint(&v["max_accumulator_bytes"], 1, 64 * 1024 * 1024)?,
        "full scene observer accumulator/transport limit",
    )?;
    Ok(FieldRequest {
        points,
        components,
        frequencies: observed,
    })
}
