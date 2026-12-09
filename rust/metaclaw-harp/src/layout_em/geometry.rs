use super::*;
use serde_json::json;
use std::collections::BTreeSet;

#[path = "via.rs"]
pub mod via;
#[path = "via_compile.rs"]
pub(super) mod via_compile;
#[path = "via_round.rs"]
pub(super) mod via_round;
#[path = "via_calibrate.rs"]
pub(super) mod via_calibrate;

/// Physical source and exact lowering retained beside every native result.
pub struct Compiled {
    pub input: Value,
    pub native: Value,
    pub mesh: Value,
}

#[derive(Clone)]
struct Polygon {
    id: String,
    points: Vec<[f64; 2]>,
}

pub(super) fn inside(p: [f64; 2], vertices: &[[f64; 2]]) -> bool {
    let mut found = false;
    for (a, b) in vertices
        .iter()
        .zip(vertices.iter().cycle().skip(1))
        .take(vertices.len())
    {
        if (a[1] > p[1]) != (b[1] > p[1])
            && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            found = !found;
        }
    }
    found
}

fn polygon(v: &Value) -> Result<Polygon> {
    object(v, &["id", "points_mm"])?;
    let id = identifier(&v["id"])?.to_string();
    let rows = v["points_mm"]
        .as_array()
        .filter(|a| (4..=64).contains(&a.len()))
        .ok_or("An orthogonal polygon needs 4..64 vertices")?;
    let points: Vec<[f64; 2]> = rows.iter().map(numbers).collect::<Result<_>>()?;
    let edges: Vec<_> = points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len())
        .collect();
    if edges.iter().any(|(a, b)| (a[0] == b[0]) == (a[1] == b[1])) {
        return Err("Only nonzero orthogonal polygon edges are supported".into());
    }
    // Reject repeated vertices and intersections rather than guessing a fill rule.
    for (i, (a, b)) in edges.iter().enumerate() {
        for (j, (c, d)) in edges.iter().enumerate().skip(i + 1) {
            if j == i + 1 || (i == 0 && j == edges.len() - 1) {
                continue;
            }
            let overlaps = (0..2)
                .all(|k| a[k].min(b[k]) <= c[k].max(d[k]) && c[k].min(d[k]) <= a[k].max(b[k]));
            if overlaps {
                return Err("Self-intersecting layout polygon refused".into());
            }
        }
    }
    let area: f64 = edges.iter().map(|(a, b)| a[0] * b[1] - a[1] * b[0]).sum();
    if area.abs() < 1e-8 {
        return Err("Zero-area layout polygon refused".into());
    }
    Ok(Polygon { id, points })
}

/// Each authored boundary is retained exactly. Interior intervals are divided
/// uniformly; exterior cells grow at <=1.3 before the separate PML extension.
pub(super) fn axis(
    mut points: Vec<f64>,
    step: f64,
    padding: f64,
    pml: usize,
    factor: f64,
    air_cap: f64,
    max_cells: usize,
) -> Result<Vec<f64>> {
    points.sort_by(f64::total_cmp);
    points.dedup_by(|a, b| (*a - *b).abs() < 1e-10);
    if points.len() < 2 {
        return Err("Layout mesh axis requires at least two distinct points".into());
    }
    let mut out = vec![points[0]];
    for pair in points.windows(2) {
        let base_n = ((pair[1] - pair[0]) / step).ceil().max(3.) as usize;
        let n = if factor == 1. { base_n } else { base_n * 2 };
        if n > max_cells {
            return Err("Layout feature span exceeds the mesh budget".into());
        }
        for k in 1..=n {
            out.push(if k == n {
                pair[1]
            } else {
                pair[0] + (pair[1] - pair[0]) * k as f64 / n as f64
            });
        }
    }
    let left = out[0];
    let right = *out
        .last()
        .ok_or("Layout mesh axis subdivision produced no points")?;
    let edge = (out[1] - out[0]).min(out[out.len() - 1] - out[out.len() - 2]);
    let mut extension = Vec::new();
    let mut distance = 0.;
    let mut cell = edge;
    while distance < padding {
        cell = (cell * 1.3).min(air_cap);
        distance += cell;
        extension.push(distance);
    }
    let pml_step = cell;
    for _ in 0..pml {
        distance += pml_step;
        extension.push(distance);
    }
    let mut all: Vec<f64> = extension.iter().rev().map(|d| (left - d) * 1e-3).collect();
    all.extend(out.into_iter().map(|x| x * 1e-3));
    all.extend(extension.iter().map(|d| (right + d) * 1e-3));
    if all.len() > max_cells + 1 {
        return Err(format!("Layout mesh axis exceeds {max_cells} cells"));
    }
    Ok(all)
}

/// Compile the same physical layout at a declared cell-size multiplier.
pub fn compile(input: &Value, factor: f64, frequencies: &[f64]) -> Result<Compiled> {
    compile_reusing_cylinders(input, factor, frequencies, None)
}

pub(super) fn compile_reusing_cylinders(
    input: &Value,
    factor: f64,
    frequencies: &[f64],
    cylinders: Option<&Value>,
) -> Result<Compiled> {
    p1_column_only(input)?;
    if base_mesh_only(input)? && factor != 1. {
        return Err("Base-only mesh execution requires the base mesh factor.".into());
    }
    // An optional de-embedding block is admitted here and never reaches the lowering.
    super::deembed_request::plan(input)?;
    if input["schema"] == STACK_INPUT_SCHEMA {
        return super::stack::compile(input, factor, frequencies, cylinders);
    }
    if input["schema"] == BOARD_INPUT_SCHEMA {
        return super::board::compile(input, factor, frequencies);
    }
    let mut input_keys = vec![
        "schema",
        "project_id",
        "project_revision",
        "polygons",
        "substrate",
        "ports",
        "conductor_model",
        "frequencies_hz",
        "settings",
    ];
    if input.get(super::deembed_request::KEY).is_some() {
        input_keys.push(super::deembed_request::KEY);
    }
    object(input, &input_keys)?;
    if input["schema"] != INPUT_SCHEMA || input["conductor_model"] != "pec" {
        return Err("This layout EM route requires explicit planar PEC conductors".into());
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
    let maximum_frequency = *declared
        .last()
        .ok_or("At least one authored frequency is required")?;
    let substrate = &input["substrate"];
    object(
        substrate,
        &["epsilon_r", "loss_tangent", "thickness_mm", "bounds_mm"],
    )?;
    let er = number(&substrate["epsilon_r"], 1., 30.)?;
    let tand = number(&substrate["loss_tangent"], 0., 0.2)?;
    let height = number(&substrate["thickness_mm"], 0.05, 20.)?;
    let bounds: [f64; 4] = numbers(&substrate["bounds_mm"])?;
    if bounds[0] >= bounds[1] || bounds[2] >= bounds[3] {
        return Err("Positive substrate/ground dimensions required".into());
    }
    if tand > 0. && frequencies.len() != 1 {
        return Err(
            "Loss tangent is solved separately at each frequency, not used as a broadband material"
                .into(),
        );
    }
    let settings = &input["settings"];
    object(
        settings,
        &[
            "max_cell_mm",
            "duration_ns",
            "air_padding_mm",
            "pml_cells",
            "cpu_threads",
            "max_wall_s",
            "memory_limit_mb",
        ],
    )?;
    let step = number(&settings["max_cell_mm"], 0.025, 5.)?;
    let padding = number(&settings["air_padding_mm"], 0.5, 100.)?;
    let pml = integer(&settings["pml_cells"], 4, 16)? as usize;
    let threads = integer(&settings["cpu_threads"], 1, 16)?;
    let duration = number(&settings["duration_ns"], 0.1, 100.)?;
    let wall = number(&settings["max_wall_s"], 1., 3600.)?;
    let memory = integer(&settings["memory_limit_mb"], 64, 8192)? * 1024 * 1024;
    // Explicit wavelength admission and at least three cells across the gap.
    let wavelength_mm = 299792458e3 / (maximum_frequency * er.sqrt());
    let step = step.min(height / 3.).min(wavelength_mm / 20.);
    let polys: Vec<_> = input["polygons"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or("One to 64 conductor polygons required")?
        .iter()
        .map(polygon)
        .collect::<Result<_>>()?;
    let mut ids = BTreeSet::new();
    if polys.iter().any(|p| !ids.insert(&p.id)) {
        return Err("Duplicate polygon identifier".into());
    }
    if polys
        .iter()
        .flat_map(|p| &p.points)
        .any(|p| p[0] < bounds[0] || p[0] > bounds[1] || p[1] < bounds[2] || p[1] > bounds[3])
    {
        return Err("Conductor lies outside the explicit finite substrate/ground".into());
    }
    let ports = input["ports"]
        .as_array()
        .filter(|p| p.len() == 2)
        .ok_or("Exactly two 50-ohm gap ports are required")?;
    let mut xp = vec![bounds[0], bounds[1]];
    let mut yp = vec![bounds[2], bounds[3]];
    for p in &polys {
        for v in &p.points {
            xp.push(v[0]);
            yp.push(v[1]);
        }
    }
    let mut port_values = Vec::new();
    for (i, p) in ports.iter().enumerate() {
        object(
            p,
            &[
                "id",
                "polygon_id",
                "at_mm",
                "width_mm",
                "axis",
                "reference_ohms",
            ],
        )?;
        if p["id"] != format!("P{}", i + 1) || p["reference_ohms"].as_f64() != Some(50.) {
            return Err("Port order must be P1/P2 with 50-ohm reference impedance".into());
        }
        let owner = identifier(&p["polygon_id"])?;
        let poly = polys
            .iter()
            .find(|q| q.id == owner)
            .ok_or("Port polygon is missing")?;
        let at: [f64; 2] = numbers(&p["at_mm"])?;
        let width = number(&p["width_mm"], 0.05, 100.)?;
        let along_x = match p["axis"].as_str() {
            Some("x") => true,
            Some("y") => false,
            _ => return Err("Port axis must be x or y".into()),
        };
        let a = usize::from(!along_x);
        let transverse = 1 - a;
        // Source contact must be an authored straight edge over its full width.
        let attached = poly
            .points
            .iter()
            .zip(poly.points.iter().cycle().skip(1))
            .take(poly.points.len())
            .any(|(v, w)| {
                (v[a] - at[a]).abs() <= 1e-9
                    && (w[a] - at[a]).abs() <= 1e-9
                    && v[transverse].min(w[transverse]) <= at[transverse] - width / 2. + 1e-9
                    && v[transverse].max(w[transverse]) >= at[transverse] + width / 2. - 1e-9
            });
        if !attached {
            return Err("Gap port must span an authored conductor edge".into());
        }
        xp.push(at[0]);
        yp.push(at[1]);
        if along_x {
            yp.extend([at[1] - width / 2., at[1] + width / 2.]);
        } else {
            xp.extend([at[0] - width / 2., at[0] + width / 2.]);
        }
        let b = if along_x {
            [
                at[0],
                at[0],
                at[1] - width / 2.,
                at[1] + width / 2.,
                0.,
                height,
            ]
        } else {
            [
                at[0] - width / 2.,
                at[0] + width / 2.,
                at[1],
                at[1],
                0.,
                height,
            ]
        };
        port_values.push((owner.to_string(), at, b));
    }
    if (0..3).all(|a| {
        port_values[0].2[a * 2] <= port_values[1].2[a * 2 + 1] + 1e-9
            && port_values[1].2[a * 2] <= port_values[0].2[a * 2 + 1] + 1e-9
    }) {
        return Err("Touching or overlapping ports refused".into());
    }
    let minimum_interval = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        v.windows(2)
            .map(|w| w[1] - w[0])
            .fold(f64::INFINITY, f64::min)
    };
    let feature = minimum_interval(xp.clone())
        .min(minimum_interval(yp.clone()))
        .min(height);
    if feature < 0.01 {
        return Err("Minimum supported planar feature/gap is 0.01 mm".into());
    }
    let step = step.min(feature / 3.);
    let air_cap = 299792458e3 / maximum_frequency / 20. * factor;
    let axes = [
        axis(xp, step, padding, pml, factor, air_cap, 512)?,
        axis(yp, step, padding, pml, factor, air_cap, 512)?,
        axis(vec![0., height], step, padding, pml, factor, air_cap, 512)?,
    ];
    let counts = axes.each_ref().map(|a| a.len() - 1);
    let cells = counts.iter().product::<usize>();
    if cells > 1_500_000 || cells as u64 * 800 > memory {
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
    let steps = (duration * 1e-9 / dt).ceil() as usize;
    if steps > 200_000 {
        return Err("Requested horizon exceeds 200000 time steps; no automatic shortening".into());
    }
    // Raster only bounded orthogonal polygons; all corners are exact mesh lines.
    let mut conductors = vec![
        json!({"id":"layout_ground","kind":"sheet","role":"fixed","bounds_m":[bounds[0]*1e-3,bounds[1]*1e-3,bounds[2]*1e-3,bounds[3]*1e-3,0.,0.]}),
    ];
    let mut contacts = Vec::new();
    for poly in &polys {
        let mut local = Vec::new();
        for (j, y) in axes[1].windows(2).enumerate() {
            let mut start = None;
            for i in 0..=counts[0] {
                let fill = i < counts[0]
                    && inside(
                        [(axes[0][i] + axes[0][i + 1]) * 500., (y[0] + y[1]) * 500.],
                        &poly.points,
                    );
                if fill && start.is_none() {
                    start = Some(i);
                }
                if !fill
                    && let Some(s) = start.take()
                {
                    let id = format!("{}_{j}_{s}", poly.id);
                    let bb = [
                        axes[0][s],
                        axes[0][i],
                        y[0],
                        y[1],
                        height * 1e-3,
                        height * 1e-3,
                    ];
                    for (port, (owner, _, aperture)) in port_values.iter().enumerate() {
                        if owner == &poly.id
                            && (0..2).all(|a| {
                                aperture[a * 2] * 1e-3 <= bb[a * 2 + 1] + 1e-12
                                    && bb[a * 2] <= aperture[a * 2 + 1] * 1e-3 + 1e-12
                            })
                        {
                            contacts.push((port, id.clone()));
                        }
                    }
                    local.push(json!({"id":id,"kind":"sheet","role":"fixed","bounds_m":bb}));
                }
            }
        }
        conductors.extend(local);
    }
    if conductors.len() > 4096 {
        return Err("Lowered layout exceeds 4096 rectangular metal sheets".into());
    }
    let source_center = (declared[0] + maximum_frequency) / 2.;
    let source_width = (maximum_frequency - declared[0]).max(source_center * 0.5);
    let sigma = 2. * std::f64::consts::PI * frequencies[0] * 8.8541878128e-12 * er * tand;
    let mut cases = Vec::new();
    for (i, (_, at, b)) in port_values.iter().enumerate() {
        let positive: Vec<_> = contacts
            .iter()
            .filter(|(k, _)| *k == i)
            .map(|(_, id)| id)
            .collect();
        if positive.is_empty() || positive.len() > 64 {
            return Err("Port contact lowering failed".into());
        }
        let port = json!({"id":format!("P{}",i+1),"type":"lumped","reference_ohm":50.,"positive_conductor_ids":positive,"negative_conductor_ids":["layout_ground"],"sheet_bounds_m":b.map(|x|x*1e-3),"integration_line_m":[[at[0]*1e-3,at[1]*1e-3,height*1e-3],[at[0]*1e-3,at[1]*1e-3,0.]],"deembed_m":0.,"representation":"uniform_current_profile_v1"});
        let scene = json!({"schema":"metaclaw.antenna-scene/1","id":project_id,"revision":revision,"name":"Drawn planar layout EM","units":"m","provenance":{"compiler":COMPILER,"source_schema":INPUT_SCHEMA},"materials":[{"id":"substrate","epsilon_r":er,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":sigma}}],"dielectrics":[{"id":"substrate","material_id":"substrate","bounds_m":[bounds[0]*1e-3,bounds[1]*1e-3,bounds[2]*1e-3,bounds[3]*1e-3,0.,height*1e-3]}],"conductors":conductors,"initial_conductor_ids":[],"ports":[port],"frequencies_hz":frequencies,"targets":frequencies.iter().enumerate().map(|(k,f)|json!({"id":format!("f{k}"),"start_hz":f,"stop_hz":f,"max_s11_db":-1.,"weight":1.})).collect::<Vec<_>>(),"mesh":{"axes_m":{"x":axes[0],"y":axes[1],"z":axes[2]},"pml_cells":pml},"boundary":{"type":"open","padding_m":padding*1e-3}});
        cases.push(json!({"scene":scene,"candidate":{"id":"drawn","conductor_ids":[]},"settings":{"source_frequency_hz":source_center,"source_width_hz":source_width,"source_amplitude":1.},"resource":{"dt_seconds":dt,"required_time_steps_per_forward":steps}}));
    }
    let native = json!({"cases":cases,"design_revision":format!("{project_id}:{revision}"),"compiler_version":COMPILER,"frequencies_hz":frequencies,"settings":{"device":"cpu","mode":"direct","precision":"float64","cpu_threads":threads,"chunk_steps":64,"max_wall_s":wall,"memory_limit_bytes":memory,"output_dir":"layout-em-native"}});
    let widths: Vec<f64> = axes
        .iter()
        .flat_map(|a| a.windows(2).map(|w| (w[1] - w[0]) * 1e3))
        .collect();
    Ok(Compiled {
        input: input.clone(),
        native,
        mesh: json!({"cells_xyz":counts,"cells":cells,"interior_target_cell_mm":step*factor,"minimum_cell_mm":widths.iter().copied().fold(f64::INFINITY,f64::min),"maximum_cell_mm":widths.iter().copied().fold(0.,f64::max),"refinement_factor":factor,"minimum_cells_per_feature":if factor==1.{3}else{6},"dt_seconds":dt,"time_steps":steps,"metal_rectangles":conductors.len(),"material_conductivity_s_m":sigma}),
    })
}
