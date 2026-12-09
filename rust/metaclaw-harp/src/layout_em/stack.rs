//! Additive multilayer /4 compiler. /2 geometry and mesh algorithms stay frozen.
use super::board::{
    self, BOUNDS_TOLERANCE_MM, covers_box, covers_line, edges, intersects, snap_bound,
};
use super::*;
use geometry::{via_compile, via_round, via_calibrate};
use serde_json::json;
use std::collections::BTreeSet;

#[path = "mesh_line_merge.rs"]
mod mesh_line_merge;

pub(super) const EDGE_COMPILER: &str = "metaclaw-layout-em-planar-pec/3";
pub(super) const EDGE_LIMITATION: &str = "straight PEC sheet edges corrected (singular_hodge_v1); convex corners and round-via windows uncorrected";
const EDGE_SETTING_V2: &str = "singular_hodge_v2";
const EDGE_COMPILER_V2: &str = "metaclaw-layout-em-planar-pec/4";
const EDGE_METRIC_V2: &str = "singular-hodge-board/2";
const EDGE_LIMITATION_V2: &str = "straight PEC sheet edges corrected (singular_hodge_v1) outside per-layer round-via windows; round pad/antipad rims and convex corners uncorrected";
pub(super) const PORT_COMPILER: &str = "metaclaw-layout-em-planar-pec/5";
pub(super) const PORT_LIMITATION: &str = "board ports constrain uniform tangential E on the port sheet (HFSS lumped-port equivalent); not a modal port";

pub(super) fn edge_result_metadata(mesh: &Value) -> Option<(&'static str, &'static str)> {
    mesh.get("conductor_edges")?;
    Some(if mesh["metric_rule"] == EDGE_METRIC_V2 {
        (EDGE_COMPILER_V2, EDGE_LIMITATION_V2)
    } else {
        (EDGE_COMPILER, EDGE_LIMITATION)
    })
}

struct Layer {
    id: String,
    z: f64,
}
struct Dielectric {
    low: f64,
    high: f64,
    er: f64,
    tand: f64,
}
struct Polygon {
    shape: board::Polygon,
    layer: usize,
}
struct Port {
    owner: usize,
    layer: usize,
    reference: usize,
    at: [f64; 2],
    aperture: [f64; 6],
    reference_ohms: f64,
}
struct Barrel {
    id: String,
    from: usize,
    to: usize,
    raw: [f64; 4],
    bounds: [f64; 6],
    model_report: Option<Value>,
    at: [f64;2],
    round: Option<via_compile::Round>,
    calibrated: Option<via_calibrate::Calibration>,
    connected: Vec<usize>,
    reference_columns: Vec<[f64;4]>,
}

fn round_window_step(step: f64, drill: f64, radii: impl Iterator<Item = f64>) -> f64 {
    let gap = radii.map(|radius| radius - drill / 2.).fold(f64::INFINITY, f64::min);
    step.min(drill / geometry::via::ROUND_VIA_CELLS_PER_DRILL as f64)
        .min(gap / geometry::via::ROUND_VIA_CELLS_PER_GAP as f64)
}

fn edge_cylinders(barrels: &[Barrel], layers: &[Layer], step: f64) -> Result<Vec<Value>> {
    let mut cylinders = Vec::new();
    for barrel in barrels {
        let Some(round) = &barrel.round else { continue };
        let circles: Vec<_> = round.circles(barrel.at).collect();
        let margin = 2. * round_window_step(step, round.drill, circles.iter().map(|(_, circle, _)| circle.radius));
        let drill_radius = round.drill / 2.;
        let side = geometry::via::equivalent_square(drill_radius)?.square_side_mm;
        let core = drill_radius.max(std::f64::consts::SQRT_2 * side / 2.);
        let low = barrel.from.min(barrel.to);
        let high = barrel.from.max(barrel.to);
        let sections: Vec<_> = layers[low..=high].iter().map(|layer| {
            let radius = circles.iter().filter(|(id, _, _)| *id == layer.id)
                .map(|(_, circle, _)| circle.radius).fold(core, f64::max);
            json!({"z_m":layer.z*1e-3,"radius_m":(radius+margin)*1e-3})
        }).collect();
        cylinders.push(json!({"barrel_id":barrel.id,"center_m":barrel.at.map(|p| p*1e-3),
            "z_m":[layers[low].z*1e-3,layers[high].z*1e-3],"layers":sections,"margin_m":margin*1e-3}));
    }
    Ok(cylinders)
}

fn parse_stack(value: &Value) -> Result<(Vec<Layer>, Vec<Dielectric>)> {
    let rows = value.as_array().filter(|r| r.len() >= 3 && r.len() % 2 == 1)
        .ok_or("Stackup requires alternating copper/dielectric layers, starting and ending with copper")?;
    let mut layers = Vec::new();
    let mut dielectrics = Vec::new();
    let mut ids = BTreeSet::new();
    let mut z = 0.;
    for (index, row) in rows.iter().enumerate() {
        if index % 2 == 0 {
            object(row, &["kind", "id"])?;
            if row["kind"] != "copper" {
                return Err("Stackup requires alternating copper/dielectric layers, starting and ending with copper".into());
            }
            let id = identifier(&row["id"])?.to_string();
            if !ids.insert(id.clone()) {
                return Err(format!("Duplicate copper layer identifier {id}"));
            }
            layers.push(Layer { id, z });
        } else {
            object(row, &["kind", "thickness_mm", "epsilon_r", "loss_tangent"])?;
            if row["kind"] != "dielectric" {
                return Err("Stackup requires alternating copper/dielectric layers, starting and ending with copper".into());
            }
            let thickness = number(&row["thickness_mm"], 0.05, 20.)?;
            let er = number(&row["epsilon_r"], 1., 30.)?;
            let tand = number(&row["loss_tangent"], 0., 0.2)?;
            let high = z + thickness;
            if high > 20. {
                return Err("Total stack thickness must not exceed 20 mm".into());
            }
            dielectrics.push(Dielectric {
                low: z,
                high,
                er,
                tand,
            });
            z = high;
        }
    }
    Ok((layers, dielectrics))
}

fn layer_index(value: &Value, layers: &[Layer]) -> Result<usize> {
    let id = identifier(value)?;
    layers
        .iter()
        .position(|l| l.id == id)
        .ok_or_else(|| format!("Unknown copper layer {id}"))
}

fn stack_polygon(value: &Value, bounds: [f64; 4], layers: &[Layer]) -> Result<Polygon> {
    object(value, &["id", "layer_id", "points_mm", "holes_mm"])?;
    let layer = layer_index(&value["layer_id"], layers)?;
    // Route the artwork through the unchanged /2 ring validator and scanner.
    let mut legacy = value.clone();
    legacy.as_object_mut().unwrap().remove("layer_id");
    legacy["layer"] = json!("signal");
    Ok(Polygon {
        shape: board::polygon(&legacy, bounds)?,
        layer,
    })
}

fn parse_barrels(
    value: &Value,
    layers: &[Layer],
    authored: &[Vec<f64>; 2],
    metal: &[Vec<[f64; 4]>],
    snap_lines: &Option<[Vec<f64>; 2]>,
    fmin: f64,
) -> Result<Vec<Barrel>> {
    let rows = value
        .as_array()
        .filter(|rows| rows.len() <= 256)
        .ok_or("At most 256 barrels are permitted")?;
    let mut ids = BTreeSet::new();
    let mut barrels = Vec::new();
    let layer_data: Vec<_> = layers.iter().map(|l|(l.id.as_str(),l.z)).collect();
    for row in rows {
        let model = geometry::via_compile::model(row, &["id", "at_mm", "size_mm", "from_layer", "to_layer"], true, fmin)?;
        let id = identifier(&row["id"])?.to_string();
        if !ids.insert(id.clone()) {
            return Err(format!("Duplicate barrel identifier {id}"));
        }
        let from = layer_index(&row["from_layer"], layers)?;
        let to = layer_index(&row["to_layer"], layers)?;
        if from == to {
            return Err(format!(
                "Barrel {id} requires distinct from_layer and to_layer"
            ));
        }
        let at: [f64; 2] = numbers(&row["at_mm"])?;
        let (raw, b) = geometry::via_compile::bounds(at, &model, authored, snap_lines)?;
        let mut span = geometry::via_compile::span(row, layers[from.min(to)].z, layers[from.max(to)].z)?;
        if row.get("backdrill_mm").is_some() {
            // Match the z-mesh welding tolerance before making connectivity decisions.
            let layer_z: Vec<_> = layers.iter().map(|layer| layer.z).collect();
            span = span.map(|z| snap_bound(z, &layer_z));
            if span[1] - span[0] < 0.01 - BOUNDS_TOLERANCE_MM {
                return Err("Back-drill must retain at least 0.01 mm of barrel".into());
            }
        }
        if let Some(round) = &model.round {
            round.check_layers(&id, &layer_data, [layers[from.min(to)].z,layers[from.max(to)].z], span)?;
        } else {
        for layer in [from, to] {
            if layers[layer].z < span[0] || layers[layer].z > span[1] { continue; }
            if !covers_box(&metal[layer], raw) || !covers_box(&metal[layer], b) {
                return Err(format!(
                    "Barrel {id} end must land fully on metal of layer {}",
                    layers[layer].id
                ));
            }
        }
        if !(from.min(to)..=from.max(to)).any(|l| layers[l].z >= span[0] && layers[l].z <= span[1]
            && covers_box(&metal[l], raw) && covers_box(&metal[l], b)) {
            return Err(format!("Barrel {id} must retain at least one complete layer connection after back-drill"));
        }
        }
        let bounds = [b[0], b[1], b[2], b[3], span[0], span[1]];
        barrels.push(Barrel {
            id,
            from,
            to,
            raw,
            bounds,
            model_report: geometry::via_compile::report(row, &model, raw, bounds),
            at,
            round: model.round,
            calibrated: None,
            connected: Vec::new(),
            reference_columns: Vec::new(),
        });
    }
    Ok(barrels)
}

fn overlaps_3d(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|k| {
        a[2 * k] <= b[2 * k + 1] + BOUNDS_TOLERANCE_MM
            && b[2 * k] <= a[2 * k + 1] + BOUNDS_TOLERANCE_MM
    })
}

// Authored coordinates within the inherited board tolerance bind the same
// native node. Connectivity admission must not treat that welded gap as open.
fn contacts_xy(a: &[f64; 4], b: &[f64; 6]) -> bool {
    (0..2).all(|k| {
        a[2 * k] <= b[2 * k + 1] + BOUNDS_TOLERANCE_MM
            && b[2 * k] <= a[2 * k + 1] + BOUNDS_TOLERANCE_MM
    })
}

fn root(parents: &mut [usize], mut i: usize) -> usize {
    while parents[i] != i {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    i
}

fn join(parents: &mut [usize], a: usize, b: usize) {
    let a = root(parents, a);
    let b = root(parents, b);
    parents[b] = a;
}

/// The mesh axes, the round-barrel axes and the per-layer antipad cuts that
/// barrel connectivity is checked against.
struct BarrelMesh<'a> {
    axes: &'a [Vec<f64>; 3],
    round_axes: &'a [Vec<f64>; 3],
    cuts: &'a [via_round::LayerCuts],
}

fn check_barrels(
    barrels: &[Barrel],
    polys: &[Polygon],
    layers: &[Layer],
    metal: &[Vec<[f64; 4]>],
    ports: &[Port],
    mesh: BarrelMesh<'_>,
) -> Result<()> {
    let BarrelMesh {
        axes,
        round_axes,
        cuts,
    } = mesh;
    let mut parents: Vec<usize> = (0..polys.len() + barrels.len()).collect();
    // Polygon records are connected rings. Holes have already been validated.
    // Join separate records where any closed PEC rectangle touches.
    for (i, a) in polys.iter().enumerate() {
        for (j, b) in polys.iter().enumerate().take(i) {
            if a.layer == b.layer
                && a.shape.rectangles.iter().any(|r| {
                    b.shape
                        .rectangles
                        .iter()
                        .any(|s| contacts_xy(r, &[s[0], s[1], s[2], s[3], 0., 0.]))
                })
            {
                join(&mut parents, i, j);
            }
        }
    }
    for (bi, barrel) in barrels.iter().enumerate() {
        let b: [f64; 4] = barrel.bounds[..4].try_into().unwrap();
        let low = barrel.from.min(barrel.to);
        let high = barrel.from.max(barrel.to);
        for layer in low..=high {
            if layers[layer].z < barrel.bounds[4] || layers[layer].z > barrel.bounds[5] { continue; }
            if let Some(cal) = &barrel.calibrated {
                if barrel.connected.contains(&layer) {
                    let round = barrel.round.as_ref().unwrap();
                    let pad = round.circles(barrel.at).find(|(l,_,p)|*p && *l==layers[layer].id).map(|(_,c,_)|c);
                    for (pi,poly) in polys.iter().enumerate().filter(|(_,p)|p.layer==layer) {
                        let rects=&poly.shape.rectangles;
                        let [x0,x1,y0,y1]=cal.nodes;
                        let touches=(x0..=x1).any(|x|(y0..=y1).any(|y| {
                            let pt=[round_axes[0][x],round_axes[1][y]];
                            rects.iter().any(|r| (0..2).all(|a|pt[a]>=r[2*a]-1e-9&&pt[a]<=r[2*a+1]+1e-9))
                                && cuts[layer].contains(&metal[layer],pt)
                        })) || pad.is_some_and(|c|rects.iter().any(|r|c.touches(*r)));
                        if touches {join(&mut parents,pi,polys.len()+bi);}
                    }
                }
                continue;
            }
            if !barrel.reference_columns.is_empty() {
                if barrel.connected.contains(&layer) {
                    let round=barrel.round.as_ref().unwrap();
                    let pad=round.circles(barrel.at).find(|(l,_,p)|*p&&*l==layers[layer].id).map(|(_,c,_)|c);
                    for (pi,poly) in polys.iter().enumerate().filter(|(_,p)|p.layer==layer) {
                        if poly.shape.rectangles.iter().any(|r| contacts_xy(r,&barrel.bounds)||pad.is_some_and(|p|p.touches(*r))) {
                            join(&mut parents,pi,polys.len()+bi);
                        }
                    }
                }
                continue;
            }
            if layer != low && layer != high {
                let landed = covers_box(&metal[layer], b) && covers_box(&metal[layer], barrel.raw);
                if !landed && metal[layer].iter().any(|r| contacts_xy(r, &barrel.bounds)) {
                    return Err(format!(
                        "Barrel {} unintentionally touches copper layer {}",
                        barrel.id, layers[layer].id
                    ));
                }
                if !landed {
                    // One complete actual Yee cell must separate each side of
                    // the barrel from copper. Both native and authored bounds
                    // must fit inside the same explicit antipad ring.
                    let mut clearance = b;
                    for axis in 0..2 {
                        let lo = axes[axis]
                            .iter()
                            .position(|x| *x == b[2 * axis] * 1e-3)
                            .ok_or("Barrel boundary missing from graded mesh")?;
                        let hi = axes[axis]
                            .iter()
                            .position(|x| *x == b[2 * axis + 1] * 1e-3)
                            .ok_or("Barrel boundary missing from graded mesh")?;
                        clearance[2 * axis] = axes[axis][lo - 1] * 1e3;
                        clearance[2 * axis + 1] = axes[axis][hi + 1] * 1e3;
                    }
                    let hole = polys.iter().filter(|p| p.layer == layer).any(|p| {
                        p.shape.rings[1..].iter().any(|ring| {
                            board::rectangles(std::slice::from_ref(ring)).is_ok_and(|rects| {
                                covers_box(&rects, clearance) && covers_box(&rects, barrel.raw)
                            })
                        })
                    });
                    let encroached = metal[layer].iter().any(|r| {
                        (0..2).all(|a| {
                            r[2 * a] < clearance[2 * a + 1] - BOUNDS_TOLERANCE_MM
                                && clearance[2 * a] < r[2 * a + 1] - BOUNDS_TOLERANCE_MM
                        })
                    });
                    if !hole || encroached {
                        return Err(format!(
                            "Barrel {} requires an authored antipad with at least 1 mesh-cell clearance on every side in layer {}",
                            barrel.id, layers[layer].id
                        ));
                    }
                }
            }
            for (pi, poly) in polys.iter().enumerate() {
                if poly.layer == layer
                    && poly
                        .shape
                        .rectangles
                        .iter()
                        .any(|r| contacts_xy(r, &barrel.bounds))
                {
                    join(&mut parents, pi, polys.len() + bi);
                }
            }
        }
        for (other, previous) in barrels.iter().enumerate().take(bi) {
            if overlaps_3d(&barrel.bounds, &previous.bounds) {
                if barrel.round.is_some() || previous.round.is_some() {
                    return Err("Overlapping vias require coupled metric calibration".into());
                }
                join(&mut parents, polys.len() + bi, polys.len() + other);
            }
        }
        for (i, port) in ports.iter().enumerate() {
            let signal = root(&mut parents, port.owner);
            let short = polys.iter().enumerate().any(|(pi, p)| {
                p.layer == port.reference
                    && p.shape
                        .rectangles
                        .iter()
                        .any(|r| contacts_xy(r, &port.aperture))
                    && root(&mut parents, pi) == signal
            });
            if short {
                return Err(format!(
                    "Barrel {} shorts the two terminals of port P{}",
                    barrel.id,
                    i + 1
                ));
            }
            // Contact at a terminal plane is allowed when the barrel extends
            // away from the source gap. Only intrusion into its z interior
            // removes driven Yee edges; XY contact remains inclusive.
            if contacts_xy(&b, &port.aperture)
                && barrel.bounds[4] < port.aperture[5] - BOUNDS_TOLERANCE_MM
                && port.aperture[4] < barrel.bounds[5] - BOUNDS_TOLERANCE_MM
            {
                return Err(format!(
                    "Barrel {} intersects port P{} aperture",
                    barrel.id,
                    i + 1
                ));
            }
        }
    }
    Ok(())
}

fn barrel_connections(barrels: &[Barrel], layers: &[Layer], metal: &[Vec<[f64; 4]>]) -> Vec<Value> {
    barrels
        .iter()
        .map(|b| {
            let xy = b.bounds[..4].try_into().unwrap();
            let connected: Vec<&str> = (b.from.min(b.to)..=b.from.max(b.to))
                .filter(|l| layers[*l].z >= b.bounds[4] && layers[*l].z <= b.bounds[5])
                .filter(|l| if b.round.is_some() { b.connected.contains(l) } else { covers_box(&metal[*l], xy) })
                .map(|l| layers[l].id.as_str())
                .collect();
            json!({"id":b.id,"connected_layers":connected})
        })
        .collect()
}

pub(super) fn compile(
    input: &Value,
    factor: f64,
    frequencies: &[f64],
    retained_cylinders: Option<&Value>,
) -> Result<Compiled> {
    let mut refused_via = None;
    let first = compile_mesh(input, factor, frequencies, retained_cylinders, None, &mut refused_via);
    let (Err(original), Some(id)) = (&first, refused_via) else { return first };
    let mut refined = compile_mesh(input, factor, frequencies, retained_cylinders, Some(&id), &mut None)
        .map_err(|second| format!("{original}. Local mesh refinement for {id} also failed: {second}"))?;
    refined.mesh["round_via_local_refinement"] = json!({
        "via_id": id, "original_refusal": original, "local_cell_size_factor": 0.5
    });
    Ok(refined)
}

fn compile_mesh(
    input: &Value,
    factor: f64,
    frequencies: &[f64],
    retained_cylinders: Option<&Value>,
    refine_via: Option<&str>,
    refused_via: &mut Option<String>,
) -> Result<Compiled> {
    let mut input_keys = vec![
        "schema",
        "project_id",
        "project_revision",
        "polygons",
        "stackup",
        "bounds_mm",
        "ports",
        "conductor_model",
        "frequencies_hz",
        "settings",
        "barrels",
    ];
    if input.get("field_capture").is_some() {
        input_keys.push("field_capture");
    }
    if input.get(super::deembed_request::KEY).is_some() {
        input_keys.push(super::deembed_request::KEY);
    }
    object(input, &input_keys)?;
    if input["schema"] != STACK_INPUT_SCHEMA || input["conductor_model"] != "pec" {
        return Err("This layout EM route requires explicit stack PEC conductors".into());
    }
    let project_id = identifier(&input["project_id"])?;
    let revision = integer(&input["project_revision"], 0, i32::MAX as u64)?;
    if factor != 0.5 && factor != 1. {
        return Err("Refinement is exactly 1 or 0.5".into());
    }
    let declared: Vec<f64> = input["frequencies_hz"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 41)
        .ok_or("One to 41 frequencies required")?
        .iter()
        .map(|v| number(v, 1e6, 100e9))
        .collect::<Result<_>>()?;
    if !declared.windows(2).all(|w| w[0] < w[1])
        || frequencies.is_empty()
        || frequencies.iter().any(|f| !declared.contains(f))
    {
        return Err(
            "Frequencies must be increasing, positive, and drawn from the authored sweep".into(),
        );
    }
    let (layers, dielectrics) = parse_stack(&input["stackup"])?;
    let height = layers.last().unwrap().z;
    let er = dielectrics.iter().map(|d| d.er).fold(1., f64::max);
    let lossy = dielectrics.iter().any(|d| d.tand > 0.);
    if let Some(capture) = input.get("field_capture") {
        let spec = crate::two_port::capture::CaptureSpec::from_json(capture, height / 2.)
            .map_err(|error| error.to_string())?;
        board::capture_port_in_roster(&spec.port, &input["ports"])?;
    }
    let bounds: [f64; 4] = numbers(&input["bounds_mm"])?;
    if bounds[0] >= bounds[1] || bounds[2] >= bounds[3] {
        return Err("Positive substrate/ground dimensions required".into());
    }
    if lossy && frequencies.len() != 1 {
        return Err(
            "Loss tangent is solved separately at each frequency, not used as a broadband material"
                .into(),
        );
    }
    let settings = &input["settings"];
    let mut setting_keys = vec![
        "max_cell_mm",
        "duration_ns",
        "air_padding_mm",
        "pml_cells",
        "cpu_threads",
        "max_wall_s",
        "memory_limit_mb",
    ];
    if settings.get("parallel_runs").is_some() {
        setting_keys.push("parallel_runs");
    }
    if settings.get("device").is_some() {
        setting_keys.push("device");
    }
    if settings.get("base_mesh_only").is_some() {
        setting_keys.push("base_mesh_only");
    }
    if settings.get("excitation_ports").is_some() {
        setting_keys.push("excitation_ports");
    }
    let edge_mode = match settings.get("edge_correction") {
        None => None,
        Some(mode) => {
            setting_keys.push("edge_correction");
            match mode.as_str() {
                Some(mode @ (crate::edge_hodge::METHOD | EDGE_SETTING_V2)) => Some(mode),
                Some("none") => None,
                _ => return Err("settings.edge_correction must be singular_hodge_v1, singular_hodge_v2 or none".into()),
            }
        }
    };
    let edge_correction = edge_mode.is_some();
    let edge_v2 = edge_mode == Some(EDGE_SETTING_V2);
    let port_representation = match settings.get("port_representation") {
        None => crate::port_models::LEGACY,
        Some(value) => {
            setting_keys.push("port_representation");
            match value.as_str() {
                Some(mode @ (crate::port_models::LEGACY | crate::port_models::UNIFORM_E)) => mode,
                _ => return Err("settings.port_representation must be uniform_current_profile_v1 or uniform_tangential_electric_mode_v1".into()),
            }
        }
    };
    let uniform_e = port_representation == crate::port_models::UNIFORM_E;
    let z_grading = match settings.get("z_layer_grading") {
        None => false,
        Some(mode) if mode == "copper_quarter_v1" => {
            setting_keys.push("z_layer_grading");
            true
        }
        Some(_) => return Err("settings.z_layer_grading must be copper_quarter_v1".into()),
    };
    let merge_helper_lines = match settings.get("mesh_line_merge") {
        None => false,
        Some(mode) if mode == mesh_line_merge::METHOD => {
            setting_keys.push("mesh_line_merge");
            true
        }
        Some(_) => return Err("settings.mesh_line_merge must be helper_lines_v1".into()),
    };
    let window_nearest = match settings.get("window_cells") {
        None => false,
        Some(mode) if mode == "nearest_v1" => {
            setting_keys.push("window_cells");
            true
        }
        Some(_) => return Err("settings.window_cells must be nearest_v1".into()),
    };
    let lean_kernels = match settings.get("kernels") {
        None => false,
        Some(mode) if mode == crate::two_port::LEAN_KERNELS => {
            setting_keys.push("kernels");
            true
        }
        Some(_) => return Err("settings.kernels must be lean_v1".into()),
    };
    let device_sampling = match settings.get("sampling") {
        None => false,
        Some(mode) if mode == crate::two_port::DEVICE_SAMPLING => {
            setting_keys.push("sampling");
            true
        }
        Some(_) => return Err("settings.sampling must be device_energy_v1".into()),
    };
    let face_certified = match settings.get("face_clock") {
        None => false,
        Some(mode) if mode.as_str() == Some("certified") => {
            setting_keys.push("face_clock");
            true
        }
        Some(_) => return Err("settings.face_clock must be certified".into()),
    };
    let certified = face_certified || edge_correction;
    let compiler = match edge_mode {
        _ if uniform_e => PORT_COMPILER,
        Some(EDGE_SETTING_V2) => EDGE_COMPILER_V2,
        Some(_) => EDGE_COMPILER,
        None => COMPILER,
    };
    object(settings, &setting_keys)?;
    let device = super::resources::device(settings)?;
    let step = number(&settings["max_cell_mm"], 0.025, 5.)?;
    let padding = number(&settings["air_padding_mm"], 0.5, 100.)?;
    let pml = integer(&settings["pml_cells"], 4, 16)? as usize;
    let mut resources = super::resources::resolve(settings)?;
    let threads = resources.threads;
    let duration = number(&settings["duration_ns"], 0.1, 100.)?;
    let wall = number(&settings["max_wall_s"], 1., 604800.)?;
    let memory = resources.memory_bytes;
    let wavelength_mm = 299792458e3 / (declared.last().unwrap() * er.sqrt());

    let polys: Vec<_> = input["polygons"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 256)
        .ok_or("One to 256 conductor polygons required")?
        .iter()
        .map(|v| stack_polygon(v, bounds, &layers))
        .collect::<Result<_>>()?;
    let mut ids = BTreeSet::new();
    if polys.iter().any(|p| !ids.insert(&p.shape.id)) {
        return Err("Duplicate polygon identifier".into());
    }
    let metal: Vec<Vec<[f64; 4]>> = (0..layers.len())
        .map(|layer| {
            polys
                .iter()
                .filter(|p| p.layer == layer)
                .flat_map(|p| p.shape.rectangles.iter().copied())
                .collect()
        })
        .collect();
    let mut xp = vec![bounds[0], bounds[1]];
    let mut yp = vec![bounds[2], bounds[3]];
    for p in &polys {
        for v in p.shape.rings.iter().flatten() {
            xp.push(v[0]);
            yp.push(v[1]);
        }
    }
    let authored = [xp.clone(), yp.clone()];
    let ports = input["ports"]
        .as_array()
        .filter(|p| p.len() >= 2)
        .ok_or("At least two ordered ports are required")?;
    if device != "cpu" && resources.report["parallel_runs_requested"].as_u64() == Some(0) {
        resources.report["parallel_runs_resolved"] = json!(
            ports
                .len()
                .checked_mul(3)
                .and_then(|n| n.checked_mul(if lossy { declared.len() } else { 1 }))
                .ok_or("Port excitation count exceeds addressable memory")?
        );
    }
    let mut port_values = Vec::new();
    let mut line_modes = Vec::new();
    for (i, p) in ports.iter().enumerate() {
        let mut keys = vec![
            "id",
            "polygon_id",
            "at_mm",
            "width_mm",
            "axis",
            "kind",
            "layer_id",
            "reference_layer_id",
        ];
        if p.get("reference_ohms").is_some() {
            keys.push("reference_ohms");
        }
        if p.get("line_mode").is_some() {
            keys.push("line_mode");
        }
        object(p, &keys)?;
        if p["id"] != format!("P{}", i + 1) {
            return Err("Port order must be P1..PN".into());
        }
        let reference_ohms = board::reference_ohms(p)?;
        let layer = layer_index(&p["layer_id"], &layers)?;
        let reference = layer_index(&p["reference_layer_id"], &layers)?;
        if layer == reference {
            return Err(format!(
                "Port P{} requires distinct signal and reference layers",
                i + 1
            ));
        }
        if p.get("line_mode").is_some() && layer.abs_diff(reference) != 1 {
            return Err(
                "Line-mode stack port requires adjacent signal and reference copper layers".into(),
            );
        }
        let owner = identifier(&p["polygon_id"])?;
        let owner = polys
            .iter()
            .position(|q| q.shape.id == owner && q.layer == layer)
            .ok_or("Port signal polygon is missing")?;
        let raw_at: [f64; 2] = numbers(&p["at_mm"])?;
        let width = number(&p["width_mm"], 0.05, 100.)?;
        let axis = match p["axis"].as_str() {
            Some("x") => 0,
            Some("y") => 1,
            _ => return Err("Port axis must be x or y".into()),
        };
        let transverse = 1 - axis;
        let raw_lo = raw_at[transverse] - width / 2.;
        let raw_hi = raw_at[transverse] + width / 2.;
        let at = std::array::from_fn(|a| snap_bound(raw_at[a], &authored[a]));
        let lo = snap_bound(raw_lo, &authored[transverse]);
        let hi = snap_bound(raw_hi, &authored[transverse]);
        match p["kind"].as_str() {
            Some("edge_gap") => {
                if !polys[owner].shape.rings.iter().any(|ring| {
                    edges(ring).any(|(v, w)| {
                        (v[axis] - raw_at[axis]).abs() <= BOUNDS_TOLERANCE_MM
                            && (w[axis] - raw_at[axis]).abs() <= BOUNDS_TOLERANCE_MM
                            && v[transverse].min(w[transverse]) <= raw_lo + BOUNDS_TOLERANCE_MM
                            && v[transverse].max(w[transverse]) >= raw_hi - BOUNDS_TOLERANCE_MM
                    })
                }) {
                    return Err("Gap port must span an authored conductor edge".into());
                }
            }
            Some("pad") => {}
            _ => return Err("Board port kind must be edge_gap or pad".into()),
        }
        // Validate the requested bounds too, so snapping to a different polygon's
        // coordinate cannot grant a second tolerance outside the owner's metal.
        if !covers_line(
            &polys[owner].shape.rectangles,
            axis,
            raw_at[axis],
            raw_lo,
            raw_hi,
        ) || !covers_line(&polys[owner].shape.rectangles, axis, at[axis], lo, hi)
        {
            return Err("Port aperture must lie fully on its signal polygon metal".into());
        }
        if !covers_line(&metal[reference], axis, raw_at[axis], raw_lo, raw_hi)
            || !covers_line(&metal[reference], axis, at[axis], lo, hi)
        {
            return Err(
                "Port aperture must have reference-layer metal directly opposite it".into(),
            );
        }
        if let Some(mut mode) = super::mode::declaration(
            p,
            &metal[layer],
            &metal[reference],
            layers[layer].z,
            step,
            er,
        )? {
            mode["reference_z_mm"] = json!(layers[reference].z);
            super::mode::add_mesh_points(&mode, &mut xp, &mut yp);
            line_modes.push(mode);
        }
        xp.push(at[0]);
        yp.push(at[1]);
        let low = layers[layer].z.min(layers[reference].z);
        let high = layers[layer].z.max(layers[reference].z);
        let b = if axis == 0 {
            yp.extend([lo, hi]);
            [at[0], at[0], lo, hi, low, high]
        } else {
            xp.extend([lo, hi]);
            [lo, hi, at[1], at[1], low, high]
        };
        for (crossed, copper) in layers.iter().enumerate() {
            if low < copper.z && copper.z < high && metal[crossed].iter().any(|r| intersects(r, &b))
            {
                return Err(format!(
                    "Port P{} aperture intersects intervening copper layer {}",
                    i + 1,
                    copper.id
                ));
            }
        }
        port_values.push(Port {
            layer,
            reference,
            owner,
            at,
            aperture: b,
            reference_ohms,
        });
    }
    for (i, p) in port_values.iter().enumerate() {
        for q in &port_values[i + 1..] {
            if (0..3).all(|a| {
                p.aperture[2 * a] <= q.aperture[2 * a + 1] + 1e-9
                    && q.aperture[2 * a] <= p.aperture[2 * a + 1] + 1e-9
            }) {
                return Err("Touching or overlapping ports refused".into());
            }
        }
    }
    // Freeze the wavelength and port dielectric rule before generating any grid.
    let port_thickness = port_values
        .iter()
        .flat_map(|p| {
            let low = p.layer.min(p.reference);
            let high = p.layer.max(p.reference);
            dielectrics[low..high].iter().map(|d| d.high - d.low)
        })
        .fold(f64::INFINITY, f64::min);
    let step = step.min(port_thickness / 3.).min(wavelength_mm / 20.);
    let radius_mm = edge_correction.then(|| {
        let thinnest = dielectrics.iter().map(|d| d.high - d.low).fold(f64::INFINITY, f64::min);
        if edge_v2 { thinnest.min(port_thickness) } else { (4. * step).min(thinnest) }
    });
    let snap_lines = if input["barrels"].as_array().is_some_and(|rows| geometry::via_compile::has_snap(rows)) {
        Some(geometry::via_compile::snap_lines([xp.clone(), yp.clone()], step)?)
    } else { None };
    let mut barrels = parse_barrels(&input["barrels"], &layers, &authored, &metal, &snap_lines, declared[0])?;
    let cylinders = if edge_v2 {
        Some(match retained_cylinders {
            Some(cylinders) => cylinders.clone(),
            None => Value::Array(edge_cylinders(&barrels, &layers, step)?),
        })
    } else {
        None
    };
    if !line_modes.is_empty() && barrels.iter().any(|barrel| barrel.round.is_some()) {
        return Err("Line-mode ports with round or staircase vias are not supported".into());
    }
    for mode in &line_modes {
        let a = mode["axis"].as_u64().unwrap() as usize;
        let at: [f64; 2] = numbers(&mode["at_mm"])?;
        let sign = mode["sign"].as_f64().unwrap();
        let reach = mode["plane_offset_mm"].as_f64().unwrap()
            + mode["probe_spacing_mm"].as_f64().unwrap()
            + mode["margin_mm"].as_f64().unwrap();
        let half = mode["width_mm"].as_f64().unwrap() / 2.;
        if barrels.iter().any(|barrel| {
            barrel.bounds[2 * a] <= at[a].max(at[a] + sign * reach) + BOUNDS_TOLERANCE_MM
                && barrel.bounds[2 * a + 1] >= at[a].min(at[a] + sign * reach) - BOUNDS_TOLERANCE_MM
                && barrel.bounds[2 * (1 - a)] <= at[1 - a] + half + BOUNDS_TOLERANCE_MM
                && barrel.bounds[2 * (1 - a) + 1] >= at[1 - a] - half - BOUNDS_TOLERANCE_MM
        }) {
            return Err("Line-mode uniform trace must not contain a barrel".into());
        }
    }
    let has_round=barrels.iter().any(|b|b.round.is_some());
    let reference=barrels.iter().any(|b|b.round.as_ref().is_some_and(|v|v.pitch.is_some()));
    if reference && barrels.iter().any(|b|b.round.as_ref().is_some_and(|v|v.pitch.is_none())) {
        return Err("Staircase reference vias cannot be combined with calibrated round vias".into());
    }
    if has_round && input.get("field_capture").is_some() { return Err("Round vias with field_capture are not supported".into()); }
    let mut z_lines: Vec<f64> = layers.iter().map(|l| l.z).collect();
    let mut xy_windows: [Vec<(f64, f64, f64)>; 2] = Default::default();
    let mut window_centers: [Vec<usize>; 2] = Default::default();
    let mut barrel_bands: [Vec<mesh_line_merge::Band>; 2] = Default::default();
    for barrel in &barrels {
        let Some(round) = barrel.round.as_ref().filter(|round| round.pitch.is_none()) else {
            continue;
        };
        let radii: Vec<_> = round.circles(barrel.at).map(|(_, circle, _)| circle.radius).collect();
        if radii.is_empty() {
            continue;
        }
        let radius = radii.iter().copied().fold(0., f64::max);
        let local = round_window_step(step, round.drill, radii.iter().copied());
        let local = if refine_via == Some(barrel.id.as_str()) { 0.5 * local } else { local };
        for (axis, points) in [&mut xp, &mut yp].into_iter().enumerate() {
            let center = barrel.at[axis];
            let [low, high] = [bounds[2 * axis], bounds[2 * axis + 1]];
            let lo = (center - radius).max(low);
            let hi = (center + radius).min(high);
            xy_windows[axis].push((lo, hi, local));
            if merge_helper_lines {
                window_centers[axis].push(points.len());
            }
            points.push(center);
            for &r in &radii {
                points.extend([(center - r).max(low), (center + r).min(high)]);
            }
        }
    }
    for barrel in &barrels {
        if barrel.round.is_none() {
            xp.extend([barrel.bounds[0], barrel.bounds[1]]);
            yp.extend([barrel.bounds[2], barrel.bounds[3]]);
        }
        if let Some(round)=&barrel.round {
            if let Some(pitch)=round.pitch {
                let radius=round.circles(barrel.at).map(|(_,c,_)|c.radius).fold(round.drill/2.,f64::max);
                let n=((radius+pitch)/pitch+1e-9).floor() as i32;
                xp.extend((-n..=n).map(|i|barrel.at[0]+i as f64*pitch));
                yp.extend((-n..=n).map(|i|barrel.at[1]+i as f64*pitch));
            } else {
                let side = geometry::via::equivalent_square(round.drill / 2.)?.square_side_mm;
                for (axis, points) in [&mut xp, &mut yp].into_iter().enumerate() {
                    let center = barrel.at[axis];
                    let local = xy_windows[axis].iter().filter(|&&(lo, hi, _)| {
                        center >= lo - BOUNDS_TOLERANCE_MM && center <= hi + BOUNDS_TOLERANCE_MM
                    }).map(|&(_, _, h)| h).min_by(f64::total_cmp);
                    let half = local.map_or(geometry::via::ROUND_BARREL_LINE_FRACTION * side / 2.,
                        |h| side / 2. - geometry::via::ROUND_BARREL_BAND_OFFSET_CELLS * h);
                    if merge_helper_lines {
                        barrel_bands[axis].push(mesh_line_merge::Band { start: points.len(), center });
                    }
                    points.extend([center - half, center + half]);
                }
            }
        }
        if barrel.model_report.is_some() || barrel.round.is_some() { z_lines.extend([barrel.bounds[4], barrel.bounds[5]]); }
    }
    let mut merged_lines = Vec::new();
    if merge_helper_lines {
        for (axis, points) in [&mut xp, &mut yp].into_iter().enumerate() {
            let axis_bounds = [bounds[2 * axis], bounds[2 * axis + 1]];
            mesh_line_merge::merge_bands(points, &window_centers[axis], &barrel_bands[axis],
                axis_bounds, ["x", "y"][axis], &mut merged_lines)?;
        }
    }
    let minimum_interval = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < BOUNDS_TOLERANCE_MM);
        v.windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min)
    };
    let feature = minimum_interval(&mut xp)
        .min(minimum_interval(&mut yp))
        .min(minimum_interval(&mut z_lines))
        .min(
            dielectrics
                .iter()
                .map(|d| d.high - d.low)
                .fold(f64::INFINITY, f64::min),
        );
    if feature < mesh_line_merge::MIN_FEATURE_MM {
        return Err("Minimum supported planar feature/gap is 0.01 mm".into());
    }
    if z_grading {
        for (i, layer) in layers.iter().enumerate() {
            for offset in [step / 4., 5. * step / 8.] {
                let below = layer.z - offset;
                let above = layer.z + offset;
                if i.checked_sub(1).map_or(below > layer.z - padding, |j| {
                    below > dielectrics[j].low + 0.01 && below < dielectrics[j].high - 0.01
                }) {
                    z_lines.push(below);
                }
                if dielectrics.get(i).map_or(above < layer.z + padding, |dielectric| {
                    above > dielectric.low + 0.01 && above < dielectric.high - 0.01
                }) {
                    z_lines.push(above);
                }
            }
        }
        minimum_interval(&mut z_lines);
    }
    let air_cap = 299792458e3 / declared.last().unwrap() / 20. * factor;
    let graded = [
        super::board_mesh::axis_windows_rule(xp, step, &xy_windows[0], padding, pml, factor, air_cap, window_nearest)?,
        super::board_mesh::axis_windows_rule(yp, step, &xy_windows[1], padding, pml, factor, air_cap, window_nearest)?,
        super::board_mesh::axis(
            z_lines,
            step,
            padding,
            pml,
            factor,
            air_cap,
        )?,
    ];
    let largest_ratio = graded
        .iter()
        .map(|a| a.largest_interior_neighbor_ratio)
        .fold(1., f64::max);
    let minimum_interior = graded
        .iter()
        .map(|a| a.minimum_interior_cell_mm)
        .fold(f64::INFINITY, f64::min);
    let maximum_interior = graded
        .iter()
        .map(|a| a.maximum_interior_cell_mm)
        .fold(0., f64::max);
    let axes = graded.map(|a| a.lines);
    let mut layer_cuts:Vec<_>=(0..layers.len()).map(|_|via_round::LayerCuts::default()).collect();
    let mut layer_windows=vec![Vec::new();layers.len()];
    let mut reference_pads=vec![Vec::new();layers.len()];
    let mut entries=via_round::Entries::default();
    let mm = if has_round { axes.each_ref().map(|a|a.iter().map(|x|x*1e3).collect()) } else { Default::default() };
    if reference {
        let apertures:Vec<_>=port_values.iter().map(|p|p.aperture).collect();
        for b in &mut barrels {
            let Some(round)=&b.round else {continue;};
            let pitch=round.pitch.unwrap();
            let r=round.drill/2.;
            b.bounds[..4].copy_from_slice(&[b.at[0]-r,b.at[0]+r,b.at[1]-r,b.at[1]+r]);
            let span=[b.bounds[4],b.bounds[5]];
            via_compile::check_ports(&b.id,b.bounds[..4].try_into().unwrap(),span,&apertures)?;
            b.reference_columns=via_round::staircase(b.at,r,pitch);
            for (layer,circle,pad) in round.circles(b.at) {
                let i=layers.iter().position(|l|l.id==layer).unwrap();
                let extent=[b.at[0]-circle.radius,b.at[0]+circle.radius,b.at[1]-circle.radius,b.at[1]+circle.radius];
                via_compile::check_ports(&b.id,extent,[layers[i].z,layers[i].z],&apertures)?;
                let target=if pad {&mut reference_pads[i]} else {&mut layer_windows[i]};
                target.extend(via_round::staircase(b.at,circle.radius,pitch));
            }
            b.model_report=Some(round.report.clone());
        }
        for b in &mut barrels {
            let Some(round)=&b.round else {continue;};
            for (i,layer) in layers.iter().enumerate().filter(|(_,l)|l.z>=b.bounds[4]&&l.z<=b.bounds[5]) {
                let copper:Vec<_>=metal[i].iter().flat_map(|&r|via_round::fragments(r,&layer_windows[i]))
                    .chain(reference_pads[i].iter().copied()).collect();
                let landed=b.reference_columns.iter().all(|&r|covers_box(&copper,r));
                let has_antipad=round.antipads.iter().any(|(l,_)|*l==layer.id);
                let expected=i==b.from||i==b.to||round.pads.iter().any(|(l,_)|*l==layer.id)
                    || (!has_antipad && landed);
                if expected {
                    if !landed {
                        return Err(format!("Barrel {} does not land on copper of layer {}",b.id,layer.id));
                    }
                    b.connected.push(i);
                } else if b.reference_columns.iter().any(|r|copper.iter().any(|s|(0..2).all(|a|r[2*a]<=s[2*a+1]+1e-9&&s[2*a]<=r[2*a+1]+1e-9))) {
                    return Err(format!("Barrel {} touches copper of layer {} inside its antipad clearance",b.id,layer.id));
                }
            }
            if b.connected.is_empty() {return Err(format!("Barrel {} must retain at least one complete layer connection after back-drill",b.id));}
        }
    } else if has_round {
        let layer_data:Vec<_>=layers.iter().map(|l|(l.id.as_str(),l.z)).collect();
        let apertures:Vec<_>=port_values.iter().map(|p|p.aperture).collect();
        for b in &barrels {
            if let Some(round)=&b.round {
                round.add_cuts(&b.id,b.at,bounds,&layer_data,&mut layer_cuts)?;
                round.check_windows(&b.id,b.at,&mm,&layer_data,&apertures)?;
            }
        }
        for (layer,cuts) in layer_cuts.iter_mut().enumerate() {
            cuts.add_windows(&mm)?;
            layer_windows[layer]=cuts.windows.iter().map(|&w|via_round::bounds(&mm,w)).collect();
            if !cuts.windows.is_empty() {
                cuts.emit(&mm,via_compile::layer_node(&mm[2],layers[layer].z)?,&metal[layer],&mut entries)?;
            }
        }
        for b in &mut barrels {
            let Some(round)=&b.round else {continue;};
            let span=[b.bounds[4],b.bounds[5]];
            let cal = via_compile::bind_round(round, &b.id, b.at, span, bounds, &mm, &apertures)
                .inspect_err(|reason| {
                    if refine_via.is_none() && merge_helper_lines && via_calibrate::is_mesh_fit_refusal(&b.id, reason) {
                        *refused_via = Some(b.id.clone());
                    }
                })?;
            b.bounds[..4].copy_from_slice(&via_round::bounds(&mm,cal.nodes));
            for (i,layer) in layers.iter().enumerate().filter(|(_,l)|l.z>=span[0]&&l.z<=span[1]) {
                let has_antipad=round.antipads.iter().any(|(l,_)|*l==layer.id);
                let expected=i==b.from||i==b.to||round.pads.iter().any(|(l,_)|*l==layer.id)
                    || (!has_antipad && via_compile::all_nodes_on_copper(&cal,&mm,&layer_cuts[i],&metal[i]));
                if via_compile::layer_contact(&cal,&mm,&layer_cuts[i],&metal[i],expected,&b.id,&layer.id)? {b.connected.push(i);}
            }
            if b.connected.is_empty() {return Err(format!("Barrel {} must retain at least one complete layer connection after back-drill",b.id));}
            let k=[via_compile::layer_node(&mm[2],span[0])?,via_compile::layer_node(&mm[2],span[1])?];
            let skip:Vec<_>=b.connected.iter().map(|&i|via_compile::layer_node(&mm[2],layers[i].z)).collect::<Result<_>>()?;
            cal.emit(k,|z|skip.contains(&z),&mut entries)?;
            b.model_report=Some(via_compile::round_report(round,via_compile::RoundPlacement{at:b.at,span,connected:&b.connected,planes:k},&mm,&cal,&entries));
            b.calibrated=Some(cal);
        }
    }
    check_barrels(&barrels, &polys, &layers, &metal, &port_values, BarrelMesh{axes:&axes,round_axes:&mm,cuts:&layer_cuts})?;
    let mut overrides=(face_certified || (has_round&&!reference)).then(||entries.json()).transpose()?;
    if certified
        && let Some(overrides) = &mut overrides
    {
        overrides["face_clock"] = json!("certified");
    }
    let layer_cells: Vec<Value> = dielectrics
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let low = axes[2].iter().position(|z| *z == d.low * 1e-3).unwrap();
            let high = axes[2].iter().position(|z| *z == d.high * 1e-3).unwrap();
            json!({"from_layer":layers[i].id,"to_layer":layers[i+1].id,
            "z_min_mm":d.low,"z_max_mm":d.high,"cells_z":high-low})
        })
        .collect();
    let counts = axes.each_ref().map(|a| a.len() - 1);
    let cells = counts.iter().product::<usize>();
    if cells as u64 * 800 > memory {
        return Err(format!(
            "Mesh needs {cells} cells; coarsen it or raise the explicit memory budget"
        ));
    }
    let dt = 0.8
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
    let max_sh = entries.magnetic.values().copied().fold(1., f64::max);
    let mut face_dt_scale = if !certified && max_sh > 1.2247 { 1.2247 / max_sh } else { 1. };
    let mut dt = if !certified && max_sh > 1.2247 { dt * face_dt_scale } else { dt };
    let mut steps = (duration * 1e-9 / dt).ceil() as usize;
    if steps > 2_000_000 {
        return Err("Requested horizon exceeds 2000000 time steps; no automatic shortening".into());
    }
    let mut conductors = Vec::new();
    let mut positive = vec![Vec::<String>::new(); ports.len()];
    let mut negative = vec![Vec::<String>::new(); ports.len()];
    for (index, poly) in polys.iter().enumerate() {
        let z = layers[poly.layer].z * 1e-3;
        let fragments;
        let rectangles=if layer_windows[poly.layer].is_empty() { &poly.shape.rectangles } else {
            fragments=poly.shape.rectangles.iter().flat_map(|&r|via_round::fragments(r,&layer_windows[poly.layer])).collect();
            &fragments
        };
        for (j, r) in rectangles.iter().enumerate() {
            let id = format!("board_polygon_{index}_{j}");
            for (i, p) in port_values.iter().enumerate() {
                if intersects(r, &p.aperture) {
                    if poly.layer == p.reference {
                        negative[i].push(id.clone());
                    } else if poly.layer == p.layer && p.owner == index {
                        positive[i].push(id.clone());
                    }
                }
            }
            conductors.push(json!({"id":id,"kind":"sheet","role":"fixed","bounds_m":[r[0]*1e-3,r[1]*1e-3,r[2]*1e-3,r[3]*1e-3,z,z]}));
        }
    }
    for (i, barrel) in barrels.iter().enumerate() {
        for (j,r) in barrel.reference_columns.iter().enumerate() {
            let b=[r[0],r[1],r[2],r[3],barrel.bounds[4],barrel.bounds[5]];
            conductors.push(json!({"id":format!("board_round_ref_{i}_{j}"),"kind":"solid","role":"fixed","bounds_m":b.map(|x|x*1e-3)}));
        }
        if barrel.round.is_some() {continue;}
        conductors.push(json!({"id":format!("board_barrel_{i}"),"kind":"solid","role":"fixed","bounds_m":barrel.bounds.map(|x| x*1e-3)}));
    }
    for (i,pads) in reference_pads.iter().enumerate() {
        for (j,r) in pads.iter().enumerate() {
            let z=layers[i].z*1e-3;
            conductors.push(json!({"id":format!("board_ref_pad_{i}_{j}"),"kind":"sheet","role":"fixed","bounds_m":[r[0]*1e-3,r[1]*1e-3,r[2]*1e-3,r[3]*1e-3,z,z]}));
        }
    }
    if conductors.len() > 262_144 {
        return Err("Lowered board exceeds 262144 conductors".into());
    }
    let source_center = (declared[0] + declared.last().unwrap()) / 2.;
    let source_width = (declared.last().unwrap() - declared[0]).max(source_center * 0.5);
    let conductivity: Vec<f64> = dielectrics
        .iter()
        .map(|d| 2. * std::f64::consts::PI * frequencies[0] * 8.8541878128e-12 * d.er * d.tand)
        .collect();
    // Every dielectric keeps its own geometric box. Equal constitutive values
    // can share the native material record without changing their operator.
    let box_id = |i: usize| {
        if dielectrics.len() == 1 {
            "substrate".to_string()
        } else {
            format!("stack_dielectric_{i}")
        }
    };
    let mut material_owner = Vec::<usize>::new();
    let mut material_for = Vec::<usize>::new();
    for (i, d) in dielectrics.iter().enumerate() {
        let owner = material_owner
            .iter()
            .copied()
            .find(|j| dielectrics[*j].er == d.er && dielectrics[*j].tand == d.tand);
        let owner = owner.unwrap_or_else(|| {
            material_owner.push(i);
            i
        });
        material_for.push(owner);
    }
    if material_owner.len() > 64 {
        return Err("Native stack supports at most 64 distinct dielectric materials".into());
    }
    let materials: Vec<Value> = material_owner.iter().map(|i| {
        let d = &dielectrics[*i];
        json!({"id":box_id(*i),"epsilon_r":d.er,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":conductivity[*i]}})
    }).collect();
    let boxes: Vec<Value> = dielectrics.iter().enumerate().map(|(i,d)|
        json!({"id":box_id(i),"material_id":box_id(material_for[i]),"bounds_m":[bounds[0]*1e-3,bounds[1]*1e-3,bounds[2]*1e-3,bounds[3]*1e-3,d.low*1e-3,d.high*1e-3]})).collect();
    let mut cases = Vec::new();
    let conductor_edges = radius_mm.map(|radius_mm| {
        if let Some(cylinders) = cylinders {
            return json!({"schema":"metaclaw.board-conductor-edges/2","method":crate::edge_hodge::METHOD,
                "radius_m":radius_mm*1e-3,"exclude_cylinders_m":cylinders});
        }
        let exclude_boxes: Vec<_> = barrels.iter().filter_map(|barrel| {
            let round = barrel.round.as_ref()?;
            let radius_max = round.circles(barrel.at).map(|(_, circle, _)| circle.radius)
                .fold(0., f64::max);
            let [x, y] = barrel.at;
            Some([
                (x - radius_max - radius_mm) * 1e-3, (x + radius_max + radius_mm) * 1e-3,
                (y - radius_max - radius_mm) * 1e-3, (y + radius_max + radius_mm) * 1e-3,
                axes[2][0], *axes[2].last().unwrap(),
            ])
        }).collect();
        json!({"schema":"metaclaw.board-conductor-edges/1","method":crate::edge_hodge::METHOD,
            "radius_m":radius_mm*1e-3,"exclude_boxes_m":exclude_boxes})
    });
    for (i, p) in port_values.iter().enumerate() {
        if positive[i].is_empty()
            || positive[i].len() > 262_144
            || negative[i].is_empty()
            || negative[i].len() > 262_144
        {
            return Err("Port contact lowering requires 1..262144 conductors per terminal".into());
        }
        let port = json!({"id":format!("P{}",i+1),"type":"lumped","reference_ohm":p.reference_ohms,"positive_conductor_ids":positive[i],"negative_conductor_ids":negative[i],"sheet_bounds_m":p.aperture.map(|x| x*1e-3),"integration_line_m":[[p.at[0]*1e-3,p.at[1]*1e-3,layers[p.layer].z*1e-3],[p.at[0]*1e-3,p.at[1]*1e-3,layers[p.reference].z*1e-3]],"deembed_m":0.,"representation":port_representation});
        let mut scene = json!({"schema":"metaclaw.antenna-scene/1","id":project_id,"revision":revision,"name":"Drawn planar layout EM","units":"m","provenance":{"compiler":COMPILER,"source_schema":BOARD_INPUT_SCHEMA,"layout_input_schema":STACK_INPUT_SCHEMA},"materials":materials,"dielectrics":boxes,"conductors":conductors,"initial_conductor_ids":[],"ports":[port],"frequencies_hz":frequencies,"targets":frequencies.iter().enumerate().map(|(k,f)| json!({"id":format!("f{k}"),"start_hz":f,"stop_hz":f,"max_s11_db":-1.,"weight":1.})).collect::<Vec<_>>(),"mesh":{"axes_m":{"x":axes[0],"y":axes[1],"z":axes[2]},"pml_cells":pml},"boundary":{"type":"open","padding_m":padding*1e-3}});
        if uniform_e {
            scene["provenance"]["compiler"] = json!(compiler);
        }
        if let Some(overrides)=&overrides {scene["edge_overrides"]=overrides.clone();}
        if let Some(edges) = &conductor_edges {
            scene["provenance"]["compiler"] = json!(compiler);
            scene["conductor_edges"] = edges.clone();
        }
        cases.push(json!({"scene":scene,"candidate":{"id":"drawn","conductor_ids":[]},"settings":{"source_frequency_hz":source_center,"source_width_hz":source_width,"source_amplitude":1.},"resource":{"dt_seconds":dt,"required_time_steps_per_forward":steps}}));
    }
    let mut native = json!({"cases":cases,"design_revision":format!("{project_id}:{revision}"),"compiler_version":compiler,"frequencies_hz":frequencies,"settings":{"device":device,"mode":"direct","precision":"float64","cpu_threads":threads,"chunk_steps":64,"max_wall_s":wall,"memory_limit_bytes":memory,"output_dir":"layout-em-native"}});
    if let Some(selected) = settings.get("excitation_ports") {
        native["settings"]["excitation_ports"] = selected.clone();
    }
    if lean_kernels {
        if device == "cpu" {
            return Err("settings.kernels lean_v1 requires a CUDA device".into());
        }
        native["settings"]["kernels"] = json!(crate::two_port::LEAN_KERNELS);
    }
    if device_sampling {
        if device == "cpu" {
            return Err("settings.sampling device_energy_v1 requires a CUDA device".into());
        }
        native["settings"]["sampling"] = json!(crate::two_port::DEVICE_SAMPLING);
    }
    if !line_modes.is_empty() {
        if device == "cpu" {
            return Err("Line-mode observation requires the CUDA worker; no CPU fallback".into());
        }
        let loss_length = super::mode::loss_length(&line_modes, bounds);
        for plan in &mut line_modes {
            plan["loss_length_m"] = json!(loss_length);
        }
        native["line_mode_probes"] = json!(line_modes);
    }
    if device != "cpu" {
        // The actual queue and executor both cap this request by free device
        // memory. Keep the GPU bound independent of small host budgets, and
        // permit larger host-admitted boards beyond the standalone 4-GiB cap.
        native["settings"]["device_memory_limit_bytes"] = json!(memory.max(4 * 1024 * 1024 * 1024));
    }
    let mut edge_report = None;
    let omega_cert_dt = if certified {
        let (omega, audit) = crate::two_port::face_clock_bound(&native).map_err(|error| error.to_string())?;
        let capped = crate::scene::edge_overrides::clamp_certified_clock(dt, omega);
        face_dt_scale = capped / dt;
        dt = capped;
        steps = (duration * 1e-9 / dt).ceil() as usize;
        if steps > 2_000_000 {
            return Err("Requested horizon exceeds 2000000 time steps; no automatic shortening".into());
        }
        for case in native["cases"].as_array_mut().unwrap() {
            case["resource"]["dt_seconds"] = json!(dt);
            case["resource"]["required_time_steps_per_forward"] = json!(steps);
        }
        let product = omega * dt;
        if let Some(audit) = audit {
            let mut report = audit.to_json();
            report["excluded_segments"] = json!(audit.excluded_segments);
            report["excluded_entities"] = json!(audit.excluded_entities);
            report["omega_dt"] = json!(product);
            report["dt_scale"] = json!(face_dt_scale);
            if edge_v2 {
                report["radius_rule"] = json!("thinnest-dielectric/1");
                report["exclusion"] = json!("cylinders/1");
                report["admitted_segments"] = json!(audit.free_segments - audit.nonplanar_segments_skipped);
            }
            edge_report = Some(report);
        }
        Some(product)
    } else {
        None
    };
    let widths: Vec<f64> = axes
        .iter()
        .flat_map(|a| a.windows(2).map(|w| (w[1] - w[0]) * 1e3))
        .collect();
    let mut compiled = Compiled {
        input: input.clone(),
        native,
        mesh: json!({"resource_resolution":resources.report,"cells_xyz":counts,"cells":cells,"interior_target_cell_mm":step*factor,"minimum_cell_mm":widths.iter().copied().fold(f64::INFINITY,f64::min),"maximum_cell_mm":widths.iter().copied().fold(0.,f64::max),"refinement_factor":factor,"minimum_cells_per_feature":if factor==1. {1} else {2},"mesh_rule":"per-interval-graded/1","largest_interior_neighbor_ratio":largest_ratio,"minimum_interior_cell_mm":minimum_interior,"maximum_interior_cell_mm":maximum_interior,"dt_seconds":dt,"time_steps":steps,"metal_rectangles":conductors.len(),"material_conductivity_s_m":conductivity,"layer_cells":layer_cells,"minimum_antipad_clearance_cells":1,"barrel_connections":barrel_connections(&barrels, &layers, &metal)}),
    };
    let via_reports: Vec<_> = barrels.iter().filter_map(|b| b.model_report.as_ref()).collect();
    if !via_reports.is_empty() { compiled.mesh["via_models"] = json!(via_reports); }
    if has_round && !reference {
        compiled.mesh["face_override_dt_scale"] = json!(face_dt_scale);
    }
    if let Some(product) = omega_cert_dt.filter(|_| face_certified) {
        compiled.mesh["omega_cert_dt"] = json!(product);
    }
    if let Some(report) = edge_report {
        compiled.mesh["conductor_edges"] = report;
        compiled.mesh["metric_rule"] = json!(if edge_v2 { EDGE_METRIC_V2 } else { "singular-hodge-board/1" });
    }
    if z_grading {
        compiled.mesh["mesh_rule"] = json!("per-interval-graded/1+z-copper-quarter/1");
    }
    if window_nearest {
        let rule = format!("{}+window-nearest/1", compiled.mesh["mesh_rule"].as_str().unwrap_or_default());
        compiled.mesh["mesh_rule"] = json!(rule);
    }
    if uniform_e {
        compiled.mesh["port_representation"] = json!(port_representation);
    }
    if !merged_lines.is_empty() {
        compiled.mesh["mesh_line_merge"] = json!({
            "method": mesh_line_merge::METHOD,
            "count": merged_lines.len(),
            "lines": merged_lines,
        });
    }
    Ok(compiled)
}
