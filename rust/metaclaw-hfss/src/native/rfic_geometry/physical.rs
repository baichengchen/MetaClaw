//! Exact original RFIC polygon partition and signed rectangular aperture math.
//! No meshing, bounding-box replacement, geometry fitting or native admission.
use super::{array, check, number, vector};
use serde_json::{Value, json};

fn intersects(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    (0..2).all(|k| a[k].min(b[k]).max(c[k].min(d[k])) <= a[k].max(b[k]).min(c[k].max(d[k])))
}
fn ring(value: &Value) -> Result<Vec<[f64; 2]>, String> {
    let mut points = array(value)?
        .iter()
        .map(vector::<2>)
        .collect::<Result<Vec<_>, _>>()?;
    if points.first() == points.last() && !points.is_empty() {
        points.pop();
    }
    check(
        (4..=2048).contains(&points.len()),
        "Bounded rectilinear ring required",
    )?;
    for (i, a) in points.iter().enumerate() {
        check(!points[..i].contains(a), "Duplicate polygon vertex")?;
        let b = points[(i + 1) % points.len()];
        check(
            (a[0] == b[0]) != (a[1] == b[1]),
            "Only exact rectilinear polygons admitted",
        )?;
        for j in i + 2..points.len() {
            if i == 0 && j == points.len() - 1 {
                continue;
            }
            check(
                !intersects(*a, b, points[j], points[(j + 1) % points.len()]),
                "Self-intersecting polygon",
            )?;
        }
    }
    Ok(points)
}
fn inside(p: [f64; 2], ring: &[[f64; 2]]) -> bool {
    ring.iter()
        .enumerate()
        .filter(|(i, a)| {
            let b = ring[(i + 1) % ring.len()];
            a[0] == b[0] && a[0] > p[0] && a[1].min(b[1]) <= p[1] && p[1] < a[1].max(b[1])
        })
        .count()
        % 2
        == 1
}
/// Original scan-line partition. Output order and merging match hfss60.py.
pub fn rectilinear_prisms(
    outer: &Value,
    holes: &Value,
    z: f64,
    thickness: f64,
) -> Result<Vec<[f64; 6]>, String> {
    check(
        z.is_finite() && thickness.is_finite() && thickness > 0. && (z + thickness).is_finite(),
        "Finite positive extrusion required",
    )?;
    let mut rings = vec![ring(outer)?];
    check(
        array(holes)?.len() <= 64,
        "Polygon hole count exceeds bound",
    )?;
    for h in array(holes)? {
        rings.push(ring(h)?);
    }
    check(
        rings.iter().map(Vec::len).sum::<usize>() <= 4096,
        "Combined polygon edge count exceeds bound",
    )?;
    for (i, r) in rings.iter().enumerate() {
        for other in &rings[i + 1..] {
            for (a, p) in r.iter().enumerate() {
                for (b, q) in other.iter().enumerate() {
                    check(
                        !intersects(*p, r[(a + 1) % r.len()], *q, other[(b + 1) % other.len()]),
                        "Polygon rings intersect or touch",
                    )?;
                }
            }
        }
        if i > 0 {
            check(inside(r[0], &rings[0]), "Hole is not interior")?;
            for other in &rings[i + 1..] {
                check(
                    !inside(r[0], other) && !inside(other[0], r),
                    "Nested holes are not admitted",
                )?;
            }
        }
    }
    let mut xs = rings.iter().flatten().map(|p| p[0]).collect::<Vec<_>>();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    let mut boxes: Vec<[f64; 6]> = vec![];
    let mut active: Vec<([f64; 2], usize)> = vec![];
    for span in xs.windows(2) {
        let mid = (span[0] + span[1]) / 2.;
        let mut ys = vec![];
        for r in &rings {
            for (i, a) in r.iter().enumerate() {
                let b = r[(i + 1) % r.len()];
                if a[1] == b[1] && a[0].min(b[0]) < mid && mid < a[0].max(b[0]) {
                    ys.push(a[1]);
                }
            }
        }
        ys.sort_by(f64::total_cmp);
        check(ys.len().is_multiple_of(2), "Invalid scan-line parity")?;
        let mut current = vec![];
        for y in ys.as_chunks::<2>().0 {
            let interval = [y[0], y[1]];
            let index = if let Some((_, i)) = active.iter().find(|(k, _)| *k == interval) {
                boxes[*i][3] = span[1];
                *i
            } else {
                check(boxes.len() < 65536, "Exact primitive count exceeds bound")?;
                boxes.push([span[0], y[0], z, span[1], y[1], z + thickness]);
                boxes.len() - 1
            };
            current.push((interval, index));
        }
        active = current;
    }
    check(!boxes.is_empty(), "Polygon has no area")?;
    Ok(boxes)
}
pub fn subtract_box(body: [f64; 6], cut: [f64; 6]) -> Vec<[f64; 6]> {
    let lo: [f64; 3] = std::array::from_fn(|k| body[k].max(cut[k]));
    let hi: [f64; 3] = std::array::from_fn(|k| body[k + 3].min(cut[k + 3]));
    if (0..3).any(|k| lo[k] >= hi[k]) {
        return vec![body];
    }
    let mut result = vec![];
    let mut core = body;
    for axis in 0..3 {
        if core[axis] < lo[axis] {
            let mut slab = core;
            slab[axis + 3] = lo[axis];
            result.push(slab);
            core[axis] = lo[axis];
        }
        if core[axis + 3] > hi[axis] {
            let mut slab = core;
            slab[axis] = hi[axis];
            result.push(slab);
            core[axis + 3] = hi[axis];
        }
    }
    result
}
pub fn geometry_manifest(scene: &Value) -> Result<Value, String> {
    check(
        scene["schema"] == "metahz.rfic-physical60/1"
            && scene["units"] == "um"
            && scene["numerical_geometry"]["units"] == "um",
        "Canonical physical60 scene in um required",
    )?;
    let geometry = &scene["numerical_geometry"];
    let rows = array(&geometry["conductors"])?
        .iter()
        .map(|v| ("conductor", v))
        .chain(
            array(&geometry["background_volumes"])?
                .iter()
                .map(|v| ("background", v)),
        )
        .collect::<Vec<_>>();
    check(
        !rows.is_empty() && rows.len() <= 2048,
        "Bounded nonempty physical body roster required",
    )?;
    let exclusion = &scene["partition"]["bn"]["exclusion_volume"];
    let cut = if exclusion.is_null() {
        None
    } else {
        Some(vector::<6>(&exclusion["bounds_um"])?)
    };
    if let Some(c) = cut {
        check(
            (0..3).all(|k| c[k] < c[k + 3]),
            "Positive compact exclusion volume required",
        )?;
    }
    let mut objects = vec![];
    let mut ids = std::collections::BTreeSet::new();
    for (index, (role, row)) in rows.iter().enumerate() {
        let id = row["object_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("Physical object identity absent")?;
        check(ids.insert(id), "Duplicate physical object ID")?;
        let eps = number(&row["relative_permittivity"])?;
        let mu = if row["relative_permeability"].is_null() && *role == "conductor" {
            1.
        } else {
            number(&row["relative_permeability"])?
        };
        let sigma = number(&row["conductivity_S_m"])?;
        let loss = if row["loss_tangent"].is_null() && *role == "conductor" {
            0.
        } else {
            number(&row["loss_tangent"])?
        };
        check(
            eps > 0.
                && mu > 0.
                && loss >= 0.
                && sigma >= 0.
                && (*role != "conductor" || sigma > 0.),
            "Finite passive material required",
        )?;
        let mut boxes = rectilinear_prisms(
            &row["outer_um"],
            &row["holes_um"],
            number(&row["z_min_um"])?,
            number(&row["thickness_um"])?,
        )?;
        if let Some(c) = cut {
            if *role == "conductor" {
                check(
                    !boxes
                        .iter()
                        .any(|b| (0..3).all(|k| b[k].max(c[k]) < b[k + 3].min(c[k + 3]))),
                    "Conductor intersects excluded compact interior",
                )?;
            }
            if *role == "background" && array(&exclusion["object_ids"])?.iter().any(|v| v == id) {
                boxes = boxes.into_iter().flat_map(|b| subtract_box(b, c)).collect();
            }
        }
        for (part, bounds) in boxes.iter().enumerate() {
            check(
                objects.len() < 65536,
                "Physical primitive count exceeds bound",
            )?;
            objects.push(json!({"native_id":format!("body_{index}_{part}"),"canonical_object_id":id,"role":role,"layer_id":row["layer_id"],"net_id":row["net_id"],"bounds_um":bounds,"material":{"relative_permittivity":eps,"relative_permeability":mu,"conductivity_S_m":sigma,"loss_tangent":loss},"volume_um3":(0..3).map(|k|bounds[k+3]-bounds[k]).product::<f64>()}));
        }
    }
    check(!objects.is_empty(), "No EM-owned geometry remains")?;
    Ok(
        json!({"schema":"metaclaw.rfic60-hfss-geometry/1","candidate_id":scene["candidate_id"],"geometry_revision":scene["revision"],"canonical_object_count":rows.len(),"native_primitive_count":objects.len(),"units":"um","objects":objects,"method":"exact_rectilinear_polygon_partition","uses_pngf_voxel_geometry":false,"compact_background_exclusion":exclusion,"compact_exclusion_numerical_fill":if cut.is_some(){json!("vacuum_fixture_no_physical_field_admission")}else{Value::Null},"compact_interiors":scene["partition"],"native_execution_verified":false}),
    )
}
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
/// Numerical comparison only. Its caller must independently establish native
/// observation ownership; requested values cannot prove a vendor readback.
pub fn check_native_geometry(
    manifest: &Value,
    observed: &Value,
    coordinate_tolerance_um: f64,
    volume_relative_tolerance: f64,
) -> Result<Value, String> {
    check(
        coordinate_tolerance_um.is_finite()
            && coordinate_tolerance_um > 0.
            && volume_relative_tolerance.is_finite()
            && volume_relative_tolerance > 0.,
        "Positive finite geometry readback tolerances required",
    )?;
    let expected = array(&manifest["objects"])?;
    let rows = array(observed)?;
    check(
        expected.len() == rows.len(),
        "Native geometry inventory differs",
    )?;
    let mut actual = std::collections::BTreeMap::new();
    for row in rows {
        let id = row["native_id"]
            .as_str()
            .ok_or("Native object identity absent")?;
        check(
            actual.insert(id, row).is_none(),
            "Duplicate native geometry readback",
        )?;
    }
    let mut comparisons = vec![];
    let mut failures = vec![];
    for row in expected {
        let key = row["native_id"]
            .as_str()
            .ok_or("Expected object identity absent")?;
        let readback = actual.get(key).ok_or("Native geometry inventory differs")?;
        let b = vector::<6>(&readback["bounds_um"])?;
        let wanted = vector::<6>(&row["bounds_um"])?;
        let delta = b
            .iter()
            .zip(wanted)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        let volume = number(&readback["volume_um3"])?;
        let reference = number(&row["volume_um3"])?;
        check(
            volume > 0. && reference > 0.,
            "Positive native/reference volume required",
        )?;
        let error = (volume / reference - 1.).abs();
        let material_matches = readback["material"] == row["material"];
        let passed = delta <= coordinate_tolerance_um
            && error <= volume_relative_tolerance
            && material_matches;
        comparisons.push(json!({"native_id":key,"maximum_coordinate_error_um":delta,"relative_volume_error":error,"material_matches":material_matches,"passed":passed}));
        if !passed {
            failures.push(key);
        }
    }
    Ok(
        json!({"schema":"metaclaw.rfic60-hfss-geometry-readback/1","passed":failures.is_empty(),"comparisons":comparisons,"failed_native_ids":failures,"native_execution_verified":false}),
    )
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
/// Exact cyclic rectangle, winding, signed in-plane line and world XYZ frame.
pub fn planar_rectangle(aperture: &Value, plane: &Value, line: &Value) -> Result<Value, String> {
    let vertices = array(aperture)?
        .iter()
        .map(vector::<3>)
        .collect::<Result<Vec<_>, _>>()?;
    check(
        vertices.len() == 4,
        "Four rectangular aperture vertices required",
    )?;
    let eu = sub(vertices[1], vertices[0]);
    let ev = sub(vertices[3], vertices[0]);
    let width = norm(eu);
    let height = norm(ev);
    let tol = 1e-9_f64.max(width.max(height) * 1e-10);
    check(
        width.is_finite() && height.is_finite() && width.min(height) > tol,
        "Degenerate aperture",
    )?;
    let u = eu.map(|v| v / width);
    let v = ev.map(|v| v / height);
    check(
        dot(u, v).abs() <= 1e-10 && norm(sub(sub(sub(vertices[2], vertices[0]), eu), ev)) <= tol,
        "Exact cyclic planar rectangle required",
    )?;
    let normal = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let low: [f64; 3] =
        std::array::from_fn(|k| vertices.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
    let high: [f64; 3] = std::array::from_fn(|k| {
        vertices
            .iter()
            .map(|p| p[k])
            .fold(f64::NEG_INFINITY, f64::max)
    });
    let p = plane.as_object().ok_or("Physical reference plane absent")?;
    let mut legacy = None;
    if p.len() == 2 && p.contains_key("axis") && p.contains_key("position_um") {
        let fixed = (0..3).filter(|i| low[*i] == high[*i]).collect::<Vec<_>>();
        check(fixed.len() == 1, "Reference plane axis differs")?;
        let axis = fixed[0];
        check(
            plane["axis"] == ["x", "y", "z"][axis] && number(&plane["position_um"])? == low[axis],
            "Exact reference plane required",
        )?;
        let axes = (0..3).filter(|i| *i != axis).collect::<Vec<_>>();
        if vertices
            .iter()
            .all(|p| axes.iter().all(|k| p[*k] == low[*k] || p[*k] == high[*k]))
        {
            legacy = Some(axis);
        }
    } else if p.len() == 2 && p.contains_key("origin_um") && p.contains_key("normal") {
        let origin = vector::<3>(&plane["origin_um"])?;
        let declared = vector::<3>(&plane["normal"])?;
        check(
            (norm(declared) - 1.).abs() <= 1e-10
                && norm(sub(declared, normal)) <= 1e-10
                && dot(sub(origin, vertices[0]), normal).abs() <= tol,
            "Reference plane winding or origin differs",
        )?;
    } else {
        return Err("Explicit axis/position or origin/normal plane required".into());
    }
    check(
        array(line)?.len() == 2,
        "Signed integration line needs two endpoints",
    )?;
    for p in array(line)? {
        let local = sub(vector::<3>(p)?, vertices[0]);
        check(
            dot(local, normal).abs() <= tol
                && dot(local, u) >= -tol
                && dot(local, u) <= width + tol
                && dot(local, v) >= -tol
                && dot(local, v) <= height + tol,
            "Integration line lies outside aperture",
        )?;
    }
    let ry = (-u[2]).clamp(-1., 1.).asin();
    let (rx, rz) = if ry.cos().abs() > 1e-12 {
        (v[2].atan2(normal[2]), u[1].atan2(u[0]))
    } else {
        ((-normal[1]).atan2(v[1]), 0.)
    };
    let center: [f64; 3] = std::array::from_fn(|k| vertices.iter().map(|p| p[k]).sum::<f64>() / 4.);
    Ok(
        json!({"vertices_um":vertices,"center_um":center,"size_um":[width,height],"normal":normal,"rotation_xyz_deg":[rx.to_degrees(),ry.to_degrees(),rz.to_degrees()],"legacy_axis":legacy}),
    )
}
