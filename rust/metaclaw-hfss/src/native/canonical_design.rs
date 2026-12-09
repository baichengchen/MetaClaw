//! Original canonical filter and hollow-cell builders. Their explicitly ideal
//! PEC sheets are separate capabilities from the finite-copper patch campaign.
//! Reconstruct physical source sections from the original request before any
//! native operation; metadata names cannot admit a changed physical scene.
use super::{
    materials::Material,
    scene::{self, a, check, close, id, keys, n, s, Mesh, Plan, Port, Setup, Solid, Sweep},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// The old constructor delegates radiation padding/name to AEDT. Preserve that
/// choice and verify the *observed* enclosing box instead of inventing padding.
pub fn observed_open_region(
    plan: &Plan,
    solid_names: &Value,
    boundaries: &Value,
    bounds: &Value,
) -> Result<(Solid, String), String> {
    check(
        plan.canonical
            .as_ref()
            .is_some_and(|p| p.native_open_region),
        "Vendor open region not requested",
    )?;
    let names = a(solid_names)?;
    let mut unique = BTreeSet::new();
    for name in names {
        check(unique.insert(s(name)?), "Duplicate native solid")?;
    }
    for solid in &plan.solids {
        check(
            unique.remove(solid.id.as_str()),
            "Original native solid absent",
        )?;
    }
    check(
        unique.len() == 1,
        "Exactly one generated vendor region required",
    )?;
    let name = unique.into_iter().next().ok_or("Native region absent")?;
    check(super::name(name), "Native region name invalid")?;
    let bb = a(bounds)?;
    check(bb.len() == 6, "Native region bounds incomplete")?;
    let mut d = [0.; 6];
    for (i, v) in bb.iter().enumerate() {
        d[i] = super::quantity::value(v, "", false, false)?;
    }
    for k in 0..3 {
        check(
            d[k] < d[k + 3] && d[k] < plan.exterior_mm[k] && d[k + 3] > plan.exterior_mm[k + 3],
            "Native radiation region does not strictly enclose every physical sheet/solid",
        )?;
    }
    let roster = a(boundaries)?;
    check(roster.len() % 2 == 0, "Native boundary registry incomplete")?;
    let radiation = roster
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|x| x[1] == "Radiation")
        .collect::<Vec<_>>();
    check(
        radiation.len() == 1,
        "Exactly one native Radiation boundary required",
    )?;
    let boundary = id(&radiation[0][0])?;
    Ok((
        Solid {
            id: name.into(),
            bounds_mm: d,
            material: "vacuum".into(),
            solve_inside: true,
        },
        boundary,
    ))
}
pub async fn read_open_region(
    c: &mut super::scripting::Client,
    editor: &super::wire::Service,
    boundary: &super::wire::Service,
    plan: &Plan,
) -> Result<(Solid, String), String> {
    use super::wire::Method as M;
    let names = scene::call(c, editor, M::GetObjectsInGroup, vec![json!("Solids")]).await?;
    let extra = a(&names)?
        .iter()
        .filter(|n| !plan.solids.iter().any(|s| *n == &json!(s.id)))
        .collect::<Vec<_>>();
    check(
        extra.len() == 1,
        "One vendor-generated open region required",
    )?;
    let bounds = scene::call(c, editor, M::GetObjectBoundingBox, vec![extra[0].clone()]).await?;
    let roster = scene::call(c, boundary, M::GetBoundaries, vec![]).await?;
    observed_open_region(plan, &names, &roster, &bounds)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sheet {
    pub id: String,
    pub boundary: String,
    pub bounds_mm: [f64; 6],
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Policy {
    pub kind: String,
    pub perfect_sheets: Vec<Sheet>,
    /// The original filter uses vendor CreateOpenRegion, without invented
    /// explicit padding. The original hollow cell uses an explicit air box.
    pub native_open_region: bool,
    pub preserve_native_source_defaults: bool,
    pub resource_policy: Value,
}

fn number(v: &Value, lo: f64, hi: f64) -> Result<f64, String> {
    let x = n(v)?;
    check(
        (lo..=hi).contains(&x),
        "Canonical request scalar outside original range",
    )?;
    Ok(x)
}
fn points(v: &Value) -> Result<u64, String> {
    let x = v.as_u64().ok_or("Integer sweep count required")?;
    check(
        (3..=101).contains(&x) && x % 2 == 1,
        "Original odd 3..101 sweep required",
    )?;
    Ok(x)
}
fn value_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a
            .as_f64()
            .zip(b.as_f64())
            .is_some_and(|(a, b)| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.)),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| value_equal(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, a)| b.get(k).is_some_and(|b| value_equal(a, b)))
        }
        _ => a == b,
    }
}
fn exact(actual: &Value, expected: &Value, name: &str) -> Result<(), String> {
    check(
        value_equal(actual, expected),
        &format!("Canonical request/source {name} differs"),
    )
}
fn frame(name: &str, center: [f64; 3]) -> Value {
    json!({"id":name,"parent":if name=="world" {Value::Null}else{json!("world")},"transform":{"translation":center,"rotation":{"kind":"euler_xyz","value":[0.,0.,0.]},"scale":[1.,1.,1.]}})
}
struct Builder {
    frames: Vec<Value>,
    nodes: Vec<Value>,
    boundaries: Vec<Value>,
    excitations: Vec<Value>,
    solids: Vec<Solid>,
    sheets: Vec<Sheet>,
    ports: Vec<Port>,
    mesh: Vec<Mesh>,
    refinements: Vec<Value>,
    material: String,
}
impl Builder {
    fn new(material: String) -> Self {
        Self {
            frames: vec![frame("world", [0.; 3])],
            nodes: vec![],
            boundaries: vec![],
            excitations: vec![],
            solids: vec![],
            sheets: vec![],
            ports: vec![],
            mesh: vec![],
            refinements: vec![],
            material,
        }
    }
    fn node(
        &mut self,
        name: &str,
        center: [f64; 3],
        size: &[f64],
        plane: Option<&str>,
        material: bool,
        pec: bool,
    ) {
        let f = format!("frame_{name}");
        self.frames.push(frame(&f, center));
        let mut params = json!({"size":size});
        if let Some(orientation) = plane {
            params["orientation"] = json!(orientation);
        }
        self.nodes.push(json!({"id":name,"kind":"object","label":name,"semantic_tags":[],"frame":f,"geometry":{"kind":if plane.is_some(){"plane"}else{"box"},"parameters":params},"material_slots":if material {json!([{"slot":"body","material_id":self.material}])}else{json!([])}}));
        let mut d = [0.; 3];
        if let Some(plane) = plane {
            let axes = match plane {
                "XY" => [0, 1],
                "YZ" => [1, 2],
                _ => [2, 0],
            };
            d[axes[0]] = size[0];
            d[axes[1]] = size[1];
        } else {
            d.copy_from_slice(size);
        }
        let bounds =
            std::array::from_fn(|k| center[k % 3] + if k < 3 { -d[k] / 2. } else { d[k % 3] / 2. });
        if plane.is_none() {
            self.solids.push(Solid {
                id: name.into(),
                bounds_mm: bounds,
                material: self.material.clone(),
                solve_inside: true,
            });
        }
        if pec {
            let boundary = format!("pec_{name}");
            self.boundaries.push(json!({"id":boundary,"kind":"pec","target":name,"properties":{"assignment":"object"}}));
            self.sheets.push(Sheet {
                id: name.into(),
                boundary,
                bounds_mm: bounds,
            });
        }
    }
    fn mesh(&mut self, name: &str, target: &str, size: f64, inside: Option<bool>) {
        let mut v = json!({"id":name,"target":target,"max_cell_size":{"value":size,"unit":"mm"}});
        if let Some(x) = inside {
            v["inside_selection"] = json!(x);
        }
        self.refinements.push(v);
        self.mesh.push(Mesh {
            id: name.into(),
            target: target.into(),
            max_length_mm: size,
            inside: inside.unwrap_or(true),
        });
    }
}

/// Exact x-slab partition from filterlib.canonical_hfss, with the original
/// self-touch/crossing and area checks. No diagonal-edge approximation exists.
pub fn orthogonal_rectangles(raw: &Value) -> Result<Vec<[f64; 4]>, String> {
    let p = a(raw)?;
    check(
        (3..=256).contains(&p.len()),
        "Original polygon point bound exceeded",
    )?;
    let mut pts = Vec::new();
    for p in p {
        let p = a(p)?;
        check(p.len() == 2, "Two polygon coordinates required")?;
        pts.push([n(&p[0])?, n(&p[1])?]);
    }
    if pts.first() == pts.last() {
        pts.pop();
    }
    check(pts.len() >= 4, "Orthogonal polygon has too few vertices")?;
    let edges: Vec<_> = pts
        .iter()
        .copied()
        .zip(pts.iter().copied().cycle().skip(1))
        .take(pts.len())
        .collect();
    check(
        edges
            .iter()
            .all(|(a, b)| a != b && (a[0] == b[0] || a[1] == b[1])),
        "Nondegenerate orthogonal polygon required",
    )?;
    for (i, (a, b)) in edges.iter().enumerate() {
        for (j, (c, d)) in edges.iter().enumerate().skip(i + 1) {
            if j == i + 1 || (i == 0 && j == edges.len() - 1) {
                continue;
            }
            check(
                !(0..2).all(|k| {
                    a[k].min(b[k]).max(c[k].min(d[k])) <= a[k].max(b[k]).min(c[k].max(d[k]))
                }),
                "Polygon crossing or nonadjacent touch",
            )?;
        }
    }
    let mut xs: Vec<_> = pts.iter().map(|p| p[0]).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    let mut result = vec![];
    for pair in xs.windows(2) {
        let [x0, x1] = [pair[0], pair[1]];
        let x = (x0 + x1) / 2.;
        let mut ys: Vec<_> = edges
            .iter()
            .filter(|(a, b)| a[1] == b[1] && a[0].min(b[0]) < x && x < a[0].max(b[0]))
            .map(|(a, _)| a[1])
            .collect();
        ys.sort_by(f64::total_cmp);
        check(ys.len() % 2 == 0, "Unpaired polygon crossing")?;
        for pair in ys.as_chunks::<2>().0 {
            check(pair[1] > pair[0], "Zero polygon area")?;
            result.push([x0, pair[0], x1, pair[1]]);
        }
    }
    let area = edges
        .iter()
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum::<f64>()
        .abs()
        / 2.;
    let total = result
        .iter()
        .map(|r| (r[2] - r[0]) * (r[3] - r[1]))
        .sum::<f64>();
    check(
        !result.is_empty() && (area - total).abs() <= 1e-9 * area.max(1.),
        "Polygon partition area mismatch",
    )?;
    Ok(result)
}

pub fn lower(p: &scene::Preparation) -> Result<Plan, String> {
    let v = &p.simir;
    let meta = &v["metadata"]["canonical_design"];
    keys(
        meta,
        &["kind", "request", "request_sha256", "request_encoding"],
    )?;
    let kind = s(&meta["kind"])?;
    check(
        matches!(kind, "planar_filter" | "hollow_cube_unit_cell"),
        "Canonical family not supported by this builder",
    )?;
    check(
        meta["request_encoding"] == "metaclaw.hfss-native-yaml/3",
        "Fresh canonical source encoding required",
    )?;
    check(
        p.schema == scene::SCHEMA
            && p.run_root.is_absolute()
            && super::name(&p.project_name)
            && super::name(&p.design_name),
        "Owned canonical path/name/schema required",
    )?;
    super::reject_links(&p.run_root)?;
    check(
        !p.run_root
            .to_string_lossy()
            .split(['/', '\\'])
            .any(|x| matches!(x, "." | "..")),
        "Canonical path traversal refused",
    )?;
    check(
        p.project_path().to_string_lossy().encode_utf16().count() + 100 <= 240,
        "Canonical vendor path budget exceeded",
    )?;
    keys(
        v,
        &[
            "schema",
            "metadata",
            "units",
            "frames",
            "materials",
            "nodes",
            "relations",
            "boundaries",
            "excitations",
            "sensors",
            "studies",
            "parameters",
            "adapter_policy",
        ],
    )?;
    exact(
        &v["schema"],
        &json!({"name":"metaclaw.simir","version":"0.1"}),
        "schema",
    )?;
    exact(
        &v["units"],
        &json!({"length":"mm","frequency":"GHz","angle":"deg","time":"ns","temperature":"K"}),
        "units",
    )?;
    for key in ["relations", "sensors"] {
        exact(&v[key], &json!([]), key)?;
    }
    check(
        v["parameters"].is_null(),
        "Canonical original builder has no parameter expressions",
    )?;
    for key in [
        "procedural_generation",
        "antenna_finite_conductivity",
        "antenna_finite_volume",
        "rfic_finite_volume",
    ] {
        check(
            v["metadata"][key].is_null(),
            "Canonical family cannot ignore another physics override",
        )?;
    }
    exact(
        &v["adapter_policy"],
        &json!({"preferred_targets":["hfss"],"accuracy_mode":"engineering","require_loss_report":true,"allow_surrogates":false}),
        "adapter policy",
    )?;
    let request = &meta["request"];
    let mats = a(&v["materials"])?;
    check(mats.len() == 1, "One declared dielectric required")?;
    let material = Material::from_simir(&mats[0])?;
    check(
        mats[0]["backend_names"] == json!({})
            && material.relative_permeability == 1.
            && material.conductivity_s_m == 0.,
        "Canonical original dielectric law/backend mapping differs",
    )?;
    let mut b = Builder::new(id(&mats[0]["id"])?);
    let frequency;
    let start;
    let stop;
    let count;
    let mut cell = None;
    let exterior;
    if kind == "planar_filter" {
        keys(request, &["geometry", "conductor_model", "sweep_points"])?;
        check(
            request["conductor_model"] == "ideal_pec_sheet",
            "Filter requires its explicit original ideal PEC sheet model",
        )?;
        let g = &request["geometry"];
        check(
            g["schema"] == "metaclaw.filter-geometry/1.0" && g["units"] == "mm",
            "Original filter geometry schema/units required",
        )?;
        let w = number(&g["board"]["w_mm"], 1e-4, 10000.)?;
        let l = number(&g["board"]["l_mm"], 1e-4, 10000.)?;
        let h = number(&g["substrate"]["h_mm"], 1e-5, 100.)?;
        check(
            close(
                material.relative_permittivity,
                number(&g["substrate"]["er"], 1., 100.)?,
            ) && close(
                material.dielectric_loss_tangent,
                number(&g["substrate"]["tand"], 0., 1.)?,
            ) && mats[0]["name"] == g["substrate"]["name"],
            "Filter dielectric differs from request",
        )?;
        frequency = number(&g["meta"]["f0_hz"], 1e6, 1e11)?;
        let bw = number(&g["meta"]["bw_hz"], 1e3, frequency)?;
        start = (frequency - 2. * bw).max(frequency / 10.);
        stop = frequency + 2. * bw;
        count = points(&request["sweep_points"])?;
        b.node(
            "substrate",
            [w / 2., l / 2., h / 2.],
            &[w, l, h],
            None,
            true,
            false,
        );
        b.node(
            "ground",
            [w / 2., l / 2., 0.],
            &[w, l],
            Some("XY"),
            false,
            true,
        );
        b.mesh("substrate_thickness", "substrate", h / 2., None);
        let shapes = a(&g["shapes"])?;
        check(
            (1..=128).contains(&shapes.len()),
            "Original shape budget exceeded",
        )?;
        let mut shape_ids = BTreeSet::new();
        let mut vertices = 0;
        let mut parts = vec![];
        for (i, shape) in shapes.iter().enumerate() {
            check(
                shape["type"] == "polygon"
                    && shape["layer"] == "top"
                    && shape_ids.insert(s(&shape["id"])?),
                "Distinct original top polygons required",
            )?;
            vertices += a(&shape["points_mm"])?.len();
            check(vertices <= 4096, "Original total vertex budget exceeded")?;
            for point in a(&shape["points_mm"])? {
                number(&point[0], 0., w)?;
                number(&point[1], 0., l)?;
            }
            for (j, r) in orthogonal_rectangles(&shape["points_mm"])?
                .into_iter()
                .enumerate()
            {
                let name = format!("trace_{i}_{j}");
                b.node(
                    &name,
                    [(r[0] + r[2]) / 2., (r[1] + r[3]) / 2., h],
                    &[r[2] - r[0], r[3] - r[1]],
                    Some("XY"),
                    false,
                    true,
                );
                b.mesh(
                    &format!("mesh_{name}"),
                    &name,
                    (r[2] - r[0]).min(r[3] - r[1]) / 2.,
                    Some(false),
                );
                parts.push((name, r));
            }
        }
        let ports = a(&g["ports"])?;
        check(ports.len() == 2, "Exactly two original edge ports required")?;
        let mut port_ids = BTreeSet::new();
        for (i, port) in ports.iter().enumerate() {
            check(
                port_ids.insert(s(&port["id"])?),
                "Duplicate original port ID",
            )?;
            let x = number(&port["x_mm"], 0., w)?;
            let y = number(&port["y_mm"], 0., l)?;
            let width = number(&port["width_mm"], 1e-6, w.max(l))?;
            let edge = s(&port["edge"])?;
            check(
                matches!(edge, "west" | "east" | "south" | "north"),
                "Original board edge required",
            )?;
            let vertical = matches!(edge, "west" | "east");
            let (fixed, e, span, limit) = if vertical {
                (x, if edge == "west" { 0. } else { w }, y, l)
            } else {
                (y, if edge == "south" { 0. } else { l }, x, w)
            };
            check(
                (fixed - e).abs() <= 1e-9
                    && span - width / 2. >= -1e-6
                    && span + width / 2. <= limit + 1e-6,
                "Port must contact exact board edge",
            )?;
            let matches: Vec<_> = parts
                .iter()
                .filter(|(_, r)| {
                    if vertical {
                        (x - if edge == "west" { r[0] } else { r[2] }).abs() < 1e-6
                            && r[1] <= y - width / 2. + 1e-6
                            && r[3] >= y + width / 2. - 1e-6
                    } else {
                        (y - if edge == "south" { r[1] } else { r[3] }).abs() < 1e-6
                            && r[0] <= x - width / 2. + 1e-6
                            && r[2] >= x + width / 2. - 1e-6
                    }
                })
                .collect();
            check(
                matches.len() == 1,
                "Port must contact exactly one full-width trace rectangle",
            )?;
            let sheet = format!("port_sheet_{}", i + 1);
            let name = format!("P{}", i + 1);
            let orientation = if vertical { "YZ" } else { "ZX" };
            b.node(
                &sheet,
                [x, y, h / 2.],
                &if vertical { [width, h] } else { [h, width] },
                Some(orientation),
                false,
                false,
            );
            b.mesh(
                &format!("mesh_{sheet}"),
                &sheet,
                width.min(h) / 2.,
                Some(false),
            );
            b.excitations.push(json!({"id":name,"kind":"lumped_port","frame":"world","target_node":sheet,"frequency":{"value":frequency/1e9,"unit":"GHz"},"waveform":{"integration_line":{"start":[x,y,h],"end":[x,y,0.]},"signal_node":matches[0].0,"reference_node":"ground","impedance":{"value":50,"unit":"ohm"},"renormalize":true,"deembed":false}}));
            b.ports.push(Port {
                id: name,
                sheet,
                bounds_mm: if vertical {
                    [x, y - width / 2., 0., x, y + width / 2., h]
                } else {
                    [x - width / 2., y, 0., x + width / 2., y, h]
                },
                line_mm: [[x, y, h], [x, y, 0.]],
                signal: matches[0].0.clone(),
                reference: "ground".into(),
                impedance_ohm: 50.,
                power_w: 0.,
                phase_deg: 0.,
            });
        }
        b.boundaries.push(json!({"id":"open_region","kind":"radiation","target":"domain","properties":{"all_sides":true}}));
        exterior = [0., 0., 0., w, l, h];
    } else {
        keys(
            request,
            &[
                "frequency_ghz",
                "edge_lambda",
                "void_lambda",
                "pitch_lambda",
                "material_name",
                "eps_r",
                "loss_tangent",
                "sweep_points",
            ],
        )?;
        let f = number(&request["frequency_ghz"], 1., 100.)?;
        frequency = f * 1e9;
        start = 0.9 * frequency;
        stop = 1.1 * frequency;
        count = points(&request["sweep_points"])?;
        let edge = number(&request["edge_lambda"], 0.05, 0.9)?;
        let void = number(&request["void_lambda"], 0.001, 0.89)?;
        let pitch = number(&request["pitch_lambda"], 0.05, 2.)?;
        check(
            void < edge && edge <= pitch,
            "Hollow dimensions require void < edge <= pitch",
        )?;
        let name = s(&request["material_name"])?;
        check(
            !name.trim().is_empty() && name.len() <= 64 && !name.chars().any(char::is_control),
            "Original printable material name required",
        )?;
        check(
            close(
                material.relative_permittivity,
                number(&request["eps_r"], 1., 100.)?,
            ) && close(
                material.dielectric_loss_tangent,
                number(&request["loss_tangent"], 0., 1.)?,
            ) && mats[0]["name"] == name.trim(),
            "Hollow dielectric differs from request",
        )?;
        let lam = 299792458. / frequency * 1000.;
        let e = edge * lam;
        let v = void * lam;
        let p = pitch * lam;
        let wall = (e - v) / 2.;
        let slabs = [
            ([0., 0., wall / 2.], [e, e, wall]),
            ([0., 0., e - wall / 2.], [e, e, wall]),
            ([-((e + v) / 4.), 0., e / 2.], [wall, e, v]),
            ([(e + v) / 4., 0., e / 2.], [wall, e, v]),
            ([0., -((e + v) / 4.), e / 2.], [v, wall, v]),
            ([0., (e + v) / 4., e / 2.], [v, wall, v]),
        ];
        for (i, (center, size)) in slabs.into_iter().enumerate() {
            let name = format!("dielectric_wall_{i}");
            b.node(&name, center, &size, None, true, false);
            b.mesh(
                &format!("mesh_wall_{i}"),
                &name,
                size.into_iter().fold(f64::INFINITY, f64::min) / 2.,
                None,
            );
        }
        b.node("ground", [0., 0., 0.], &[p, p], Some("XY"), false, true);
        b.boundaries.push(json!({"id":"periodic_xy","kind":"periodic","target":"domain","properties":{"axes":["x","y"],"phase_delay":"UseScanAngle","phase_delay_param1":"0deg","phase_delay_param2":"0deg"}}));
        b.excitations.push(json!({"id":"P1","kind":"floquet_port","frame":"world","frequency":{"value":f,"unit":"GHz"},"polarization":"TE","waveform":{"location":"top","modes":2,"renormalize":false,"port_offset":{"value":lam/4.,"unit":"mm"},"deembed_distance":{"value":lam/4.,"unit":"mm"}}}));
        exterior = [-p / 2., -p / 2., 0., p / 2., p / 2., e + lam / 4.];
        cell=Some(super::unitcell::Plan{boundary_id:"periodic_xy".into(),exterior_mm:exterior,ports:vec![super::unitcell::Port{id:"P1".into(),location:"top".into(),lattice_origin_mm:[-p/2.,-p/2.,e+lam/4.],lattice_a_end_mm:[p/2.,-p/2.,e+lam/4.],lattice_b_end_mm:[-p/2.,p/2.,e+lam/4.],modes:2,deembed_mm:lam/4.}],required_export_source_basis:Value::Null,source_policy:"Preserve native source defaults, exact readback before/after; no requested unit-source basis".into(),reverse_v:true,additional_boundaries:vec!["pec_ground".into()]});
    }
    for (key, expected) in [
        ("frames", json!(b.frames)),
        ("nodes", json!(b.nodes)),
        ("boundaries", json!(b.boundaries)),
        ("excitations", json!(b.excitations)),
    ] {
        exact(&v[key], &expected, key)?;
    }
    let studies = a(&v["studies"])?;
    check(studies.len() == 1, "One original canonical study required")?;
    let study = &studies[0];
    let resources = &study["solver_hints"]["resource_policy"];
    keys(
        resources,
        &[
            "policy_id",
            "policy_uri",
            "policy_sha256",
            "policy_byte_count",
            "requested_tasks",
            "requested_cores",
            "requested_gpus",
            "require_vendor_actual_equals_requested",
            "require_configuration_restoration",
        ],
    )?;
    check(
        resources["policy_id"] == "hfss-acquisition-resource-ramp-v1"
            && resources["requested_tasks"] == 1
            && resources["requested_cores"] == 4
            && resources["requested_gpus"] == 0
            && resources["require_vendor_actual_equals_requested"] == true
            && resources["require_configuration_restoration"] == true,
        "Original canonical HPC/resource contract required",
    )?;
    let expected = json!({"id":"study_design","kind":"fem_frequency_domain","target_nodes":b.nodes.iter().map(|n|n["id"].clone()).collect::<Vec<_>>(),"frequency":{"value":frequency/1e9,"unit":"GHz"},"mesh":{"resolution":"adaptive","local_refinements":b.refinements},"solver_hints":{"hfss_solution_type":"modal","evidence_policy":{"max_delta_s":0.02,"minimum_passes":2,"minimum_converged_passes":2,"maximum_passes":12,"percent_refinement":30,"basis_order":1,"current_adapter_applies_setup_policy":true},"resource_policy":resources},"sweeps":[{"name":"DesignSweep","start":{"value":start/1e9,"unit":"GHz"},"stop":{"value":stop/1e9,"unit":"GHz"},"points":count,"sweep_type":"Discrete"}],"outputs":[{"kind":"s_parameters","target":"full_network","format":"touchstone","properties":{"sweep":"DesignSweep"}},{"kind":"s_parameters","target":"S11","format":"csv","properties":{"report_name":"Design_S11","expression":"dB(S(1,1))","setup_sweep":"DesignSweep"}}]});
    exact(
        study,
        &expected,
        "complete study/setup/resource/output contract",
    )?;
    check(
        b.sheets.len() + b.solids.len() + b.ports.len() <= 96,
        "Canonical scene exceeds admitted native object/readback budget of 96; source remains valid but this worker cannot prepare it",
    )?;
    Ok(Plan{family:kind.into(),materials:vec![material],solids:b.solids,ports:b.ports,radiation_id:if kind=="planar_filter"{"open_region"}else{"periodic_xy"}.into(),exterior_mm:exterior,mesh:b.mesh,setup:Setup{id:"study_design".into(),frequency_hz:frequency,max_delta_s:0.02,maximum_passes:12,minimum_passes:2,minimum_converged_passes:2,percent_refinement:30.,basis_order:1,sweeps:vec![Sweep{name:"DesignSweep".into(),start_hz:start,stop_hz:stop,points:count,save_fields:true,save_rad_fields:false}]},requested_outputs:study["outputs"].clone(),material_assignment_policy:"Original declared ideal PEC sheets and constant lossy dielectric; distinct from finite-copper benchmark".into(),conductor_contacts:vec![],far_field_spheres:vec![],unit_cell:cell,canonical:Some(Policy{kind:kind.into(),perfect_sheets:b.sheets,native_open_region:kind=="planar_filter",preserve_native_source_defaults:true,resource_policy:resources.clone()})})
}
