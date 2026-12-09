//! Static cross-level diagnostics of the cube lowering: nesting, physical nodes,
//! PEC correspondence and the lowered edge census.
//!
//! Port of `refinement.py`. Nothing here propagates. Every function works on
//! the exact axes and scenes of [`super::scene`] and answers one question about
//! a mesh level or a pair of levels: are the axes nested, are all physical
//! coordinates grid nodes, does every coarse PEC edge map onto fine PEC edges
//! of the same conductor, is the port the same declared aperture with the same
//! total voltage weight and unit current, do the compiled dielectric masses
//! conserve the declared permittivity/conductivity volume integrals, and what
//! is the discrete electrostatic capacitance of the driven terminal on the
//! compiled masses and PEC mask (the zero-frequency limit of the same discrete
//! operator with the outer truncation wall grounded).
//!
//! The lowering is the shared Rust scene lowering; the port weights repeat the
//! original area-weighted column arithmetic on its source edges; masses, losses,
//! the PEC mask and the port edges come from the scene route's FP64
//! preparation ([`ScenePlan::prepare_forward_f64`]). The electrostatic value is
//! a diagnostic of spatial sensitivity: not an RF result, not a convergence
//! proof and not a gate.
use super::{Result, py_eq, scene as S};
use crate::physical::EPS0;
use crate::scene::ScenePlan;
use crate::scene::float64::PreparedScene64;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const DIAGNOSTIC_VERSION: &str = "metaclaw.harp-metamaterial-refinement-diagnostics/1";

pub type Edge = [usize; 4];

fn sorted_difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    let other: BTreeSet<u64> = b.iter().map(|v| key(*v)).collect();
    let mut out: Vec<f64> = a
        .iter()
        .copied()
        .filter(|v| !other.contains(&key(*v)))
        .collect();
    out.sort_by(f64::total_cmp);
    out.dedup_by(|x, y| key(*x) == key(*y));
    out
}
/// Python float hash/equality key: -0.0 and 0.0 are one key.
fn key(v: f64) -> u64 {
    if v == 0. { 0 } else { v.to_bits() }
}

/// Axes of `coarse_level` are a subset of `fine_level`; outer extent and CPML cells are identical.
pub fn nesting(
    coarse_level: usize,
    fine_level: usize,
    exterior_extra_cells: usize,
) -> Result<Value> {
    let a = S::mesh_axes_m(coarse_level, exterior_extra_cells)?;
    let b = S::mesh_axes_m(fine_level, exterior_extra_cells)?;
    let missing: Vec<Vec<f64>> = (0..3).map(|q| sorted_difference(&a[q], &b[q])).collect();
    let pml = S::PML_CELLS;
    let outer = (0..3).all(|q| a[q][0] == b[q][0] && a[q][a[q].len() - 1] == b[q][b[q].len() - 1]);
    let cpml = (0..3).all(|q| {
        let (x, y) = (&a[q], &b[q]);
        x.len() > pml
            && y.len() > pml
            && x[..=pml] == y[..=pml]
            && x[x.len() - pml - 1..] == y[y.len() - pml - 1..]
    });
    Ok(
        json!({"coarse_level":coarse_level,"fine_level":fine_level,"nested":missing.iter().all(Vec::is_empty),
        "missing_nodes_m":missing,"outer_extent_equal":outer,"cpml_nodes_equal":cpml}),
    )
}

fn axes_of(scene: &Value) -> Result<[Vec<f64>; 3]> {
    let mut axes: [Vec<f64>; 3] = Default::default();
    for (q, name) in ["x", "y", "z"].iter().enumerate() {
        axes[q] = scene["mesh"]["axes_m"][name]
            .as_array()
            .ok_or("scene mesh axes required")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or_else(|| "mesh axes must be numbers".to_owned())
            })
            .collect::<Result<_>>()?;
    }
    Ok(axes)
}
fn bounds(value: &Value) -> Result<[f64; 6]> {
    let raw = value
        .as_array()
        .filter(|b| b.len() == 6)
        .ok_or("bounds_m must hold six numbers")?;
    let mut out = [0.; 6];
    for (i, v) in raw.iter().enumerate() {
        out[i] = v.as_f64().ok_or("bounds_m must hold six numbers")?;
    }
    Ok(out)
}
fn rows<'a>(scene: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    scene[key]
        .as_array()
        .ok_or_else(|| format!("scene {key} must be a list"))
}

/// Every declared physical coordinate is exactly one mesh node (lists the misses).
pub fn physical_nodes(scene: &Value) -> Result<Value> {
    let axes = axes_of(scene)?;
    let mut all = Vec::new();
    for row in rows(scene, "conductors")?
        .iter()
        .chain(rows(scene, "dielectrics")?)
    {
        all.push(bounds(&row["bounds_m"])?);
    }
    all.push(bounds(&scene["ports"][0]["sheet_bounds_m"])?);
    let mut missing: Vec<(usize, f64)> = Vec::new();
    for b in &all {
        for q in 0..3 {
            for s in 0..2 {
                let value = b[2 * q + s];
                if !axes[q].contains(&value) {
                    missing.push((q, value));
                }
            }
        }
    }
    missing.sort_by(|x, y| x.0.cmp(&y.0).then(x.1.total_cmp(&y.1)));
    missing.dedup_by(|x, y| x.0 == y.0 && key(x.1) == key(y.1));
    Ok(json!({"coordinates_checked":6*all.len(),
        "missing":missing.iter().map(|(q, v)| json!([q, v])).collect::<Vec<_>>()}))
}

fn node(axis: &[f64], value: f64) -> Result<usize> {
    let matches: Vec<usize> = (0..axis.len())
        .filter(|&i| (axis[i] - value).abs() <= 1e-12)
        .collect();
    if matches.len() != 1 {
        return Err(
            "Every physical boundary must coincide with exactly one declared mesh node".into(),
        );
    }
    Ok(matches[0])
}

/// Whole Yee edges in a closed solid or tangential to a zero-thickness sheet,
/// in the Python lowerer's order (component, then x, y, z).
pub fn box_edges(axes: &[Vec<f64>; 3], b: [f64; 6]) -> Result<Vec<Edge>> {
    let mut index = [[0usize; 2]; 3];
    for q in 0..3 {
        index[q] = [node(&axes[q], b[2 * q])?, node(&axes[q], b[2 * q + 1])?];
    }
    let mut out = Vec::new();
    for c in 0..3 {
        if index[c][0] == index[c][1] {
            continue;
        }
        let end = |q: usize| index[q][1] + usize::from(q != c);
        for x in index[0][0]..end(0) {
            for y in index[1][0]..end(1) {
                for z in index[2][0]..end(2) {
                    out.push([c, x, y, z]);
                }
            }
        }
    }
    Ok(out)
}

fn segment(axes: &[Vec<f64>; 3], edge: Edge) -> (usize, [f64; 3], [f64; 3]) {
    let c = edge[0];
    let start = [axes[0][edge[1]], axes[1][edge[2]], axes[2][edge[3]]];
    let mut end = start;
    end[c] = axes[c][edge[1 + c] + 1];
    (c, start, end)
}

/// Every coarse PEC edge of every conductor is covered by fine PEC edges of the same conductor.
pub fn pec_correspondence(coarse_scene: &Value, fine_scene: &Value) -> Result<Value> {
    let coarse_axes = axes_of(coarse_scene)?;
    let fine_axes = axes_of(fine_scene)?;
    let index: Vec<BTreeMap<u64, usize>> = fine_axes
        .iter()
        .map(|axis| axis.iter().enumerate().map(|(i, v)| (key(*v), i)).collect())
        .collect();
    let fine_conductors: BTreeMap<&str, &Value> = rows(fine_scene, "conductors")?
        .iter()
        .map(|r| (r["id"].as_str().unwrap_or_default(), r))
        .collect();
    let mut violations: Vec<Value> = Vec::new();
    let (mut coarse_total, mut fine_total, mut outside) = (0usize, 0usize, 0usize);
    let coarse_rows = rows(coarse_scene, "conductors")?;
    for row in coarse_rows {
        let id = row["id"].as_str().ok_or("conductor id must be text")?;
        let other = fine_conductors
            .get(id)
            .ok_or_else(|| format!("fine scene lacks conductor {id}"))?;
        if !py_eq(&other["bounds_m"], &row["bounds_m"]) || !py_eq(&other["role"], &row["role"]) {
            violations.push(json!(["bounds_or_role", id]));
            continue;
        }
        let declared = bounds(&other["bounds_m"])?;
        let Ok(fine_list) = box_edges(&fine_axes, declared) else {
            violations.push(json!(["fine_bounds_not_on_grid", id]));
            continue;
        };
        let fine: BTreeSet<Edge> = fine_list.iter().copied().collect();
        let coarse = box_edges(&coarse_axes, bounds(&row["bounds_m"])?)?;
        coarse_total += coarse.len();
        fine_total += fine.len();
        for &edge in &coarse {
            let (c, start, end) = segment(&coarse_axes, edge);
            let lookup: Option<Vec<usize>> = (0..3)
                .map(|q| index[q].get(&key(start[q])).copied())
                .collect();
            let last = index[c].get(&key(end[c])).copied();
            let (Some(mut position), Some(last)) = (lookup, last) else {
                violations.push(json!(["coarse_node_missing_on_fine_mesh", id, edge]));
                continue;
            };
            while position[c] < last {
                if !fine.contains(&[c, position[0], position[1], position[2]]) {
                    violations.push(json!(["uncovered", id, edge]));
                    break;
                }
                position[c] += 1;
            }
        }
        for &edge in &fine {
            let (_, start, end) = segment(&fine_axes, edge);
            if [start, end]
                .iter()
                .any(|p| (0..3).any(|q| !(declared[2 * q] <= p[q] && p[q] <= declared[2 * q + 1])))
            {
                outside += 1;
            }
        }
    }
    let count = violations.len();
    violations.truncate(20);
    Ok(
        json!({"conductors":coarse_rows.len(),"coarse_edges":coarse_total,"fine_edges":fine_total,
        "fine_edges_outside_declared_bounds":outside,"violations":violations,"violation_count":count}),
    )
}

/// Lowered edge census of one scene and tile set through the shared Rust
/// compiler (the `lowering` part of the Python `level_report`).
pub fn lowering(scene: &Value, tile_ids: &[String]) -> Result<Value> {
    let plan = ScenePlan::from_request(scene, None, &json!({}))?;
    let support = plan.catalogue_support()?;
    let mut sorted = tile_ids.to_vec();
    sorted.sort();
    let mask = support.candidate_mask(&sorted)?;
    Ok(
        json!({"design_edges":support.design_edges().len(),"fixed_pec_edges":support.fixed_pec_edges().len(),
        "selected_design_edges":mask.iter().filter(|b| **b).count(),
        "protected_conductor_ids":support.protected_conductor_ids()}),
    )
}

// ---------------------------------------------------------------------------
// Port, material and electrostatic diagnostics
// ---------------------------------------------------------------------------

/// `np.sum` of a contiguous float64 array: the reduction visits 8192-element
/// buffers in order (accumulator starting at zero) and sums each buffer with
/// numpy's `pairwise_sum` (checked against NumPy 1.26 on 20000 and 100003
/// random values: bitwise equal; one unblocked pairwise pass is not).
fn np_sum(a: &[f64]) -> f64 {
    a.chunks(8192)
        .fold(0., |acc, block| acc + pairwise_sum(block))
}

/// numpy `pairwise_sum` (8-way unrolled blocks of at most 128 values).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.;
        for x in a {
            res += *x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// Python builtin `sum` (left fold from integer zero).
fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0., |a, b| a + b)
}

/// The lowered port exactly as `workspace_geometry.lower_scene` computes it
/// (`port_convention='positive_to_negative'`): source edges in sorted order,
/// their voltage weights and impressed current densities.
pub struct LoweredPort {
    pub axis: usize,
    pub edges: Vec<Edge>,
    pub voltage_weights_m: Vec<f64>,
    pub current_density_a_per_m2: Vec<f64>,
}

/// Port part of the lowering: the source edges come from the shared Rust
/// lowering ([`crate::scene::CatalogueSupport`]); the area-weighted parallel
/// column fractions follow the original arithmetic and summation order.
pub fn lowered_port(scene: &Value) -> Result<LoweredPort> {
    let axes = axes_of(scene)?;
    let plan = ScenePlan::from_request(scene, None, &json!({}))?;
    let support = plan.catalogue_support()?;
    let design = support.design_edges();
    let edges: Vec<Edge> = support.source_edges().iter().map(|&i| design[i]).collect();
    let port = &scene["ports"][0];
    let line = port["integration_line_m"]
        .as_array()
        .filter(|l| l.len() == 2)
        .ok_or("port integration line must hold two points")?;
    let start: Vec<f64> = line[0]
        .as_array()
        .ok_or("port integration line points must be lists")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect();
    let end: Vec<f64> = line[1]
        .as_array()
        .ok_or("port integration line points must be lists")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(f64::NAN))
        .collect();
    let varying: Vec<usize> = (0..3).filter(|&q| start[q] != end[q]).collect();
    if varying.len() != 1 || edges.is_empty() {
        return Err("The native lumped port requires an axis-aligned integration line".into());
    }
    let direction = varying[0];
    let polarity = if end[direction] > start[direction] {
        1.
    } else {
        -1.
    };
    let bounds = bounds(&port["sheet_bounds_m"])?;
    let key = |e: &Edge| -> (usize, usize) {
        let t: Vec<usize> = (0..3)
            .filter(|&q| q != direction)
            .map(|q| e[1 + q])
            .collect();
        (t[0], t[1])
    };
    // Insertion-ordered columns (Python dict) so the area sum keeps its order.
    let mut columns: Vec<((usize, usize), f64)> = Vec::new();
    for e in &edges {
        let mut area = 1.;
        for q in (0..3).filter(|&q| q != direction) {
            let index = e[1 + q];
            let mut lo = (axes[q][index - 1] + axes[q][index]) / 2.;
            let mut hi = (axes[q][index] + axes[q][index + 1]) / 2.;
            if bounds[2 * q] != bounds[2 * q + 1] {
                lo = lo.max(bounds[2 * q]);
                hi = hi.min(bounds[2 * q + 1]);
            }
            area *= hi - lo;
        }
        match columns.iter_mut().find(|(k, _)| *k == key(e)) {
            Some(slot) => slot.1 = area,
            None => columns.push((key(e), area)),
        }
    }
    let total = py_sum(columns.iter().map(|(_, a)| *a));
    let mut weights = Vec::with_capacity(edges.len());
    let mut density = Vec::with_capacity(edges.len());
    for e in &edges {
        let fraction = columns
            .iter()
            .find(|(k, _)| *k == key(e))
            .map_or(0., |c| c.1)
            / total;
        let i = e[1 + direction];
        let mut dual = 1.;
        for q in (0..3).filter(|&q| q != direction) {
            let index = e[1 + q];
            dual *= (axes[q][index + 1] - axes[q][index - 1]) / 2.;
        }
        density.push(-polarity * fraction / dual);
        weights.push(polarity * fraction * (axes[direction][i + 1] - axes[direction][i]));
    }
    Ok(LoweredPort {
        axis: direction,
        edges,
        voltage_weights_m: weights,
        current_density_a_per_m2: density,
    })
}

const AXIS_NAMES: [&str; 3] = ["x", "y", "z"];

/// The lowered port of one level in physical terms (`port_description`).
pub fn port_description(scene: &Value) -> Result<Value> {
    let axes = axes_of(scene)?;
    let port = lowered_port(scene)?;
    let direction = port.axis;
    let b = bounds(&scene["ports"][0]["sheet_bounds_m"])?;
    let edges = &port.edges;
    let normal = (0..3)
        .find(|&q| q != direction && b[2 * q] == b[2 * q + 1])
        .ok_or("port sheet has no zero-thickness normal axis")?;
    let width_axis = 3 - direction - normal;
    let plane = edges[0][1 + normal];
    let thickness = (axes[normal][plane + 1] - axes[normal][plane - 1]) / 2.;
    let mut columns: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut layers: Vec<(usize, f64)> = Vec::new();
    for ((edge, &weight), &density) in edges
        .iter()
        .zip(&port.voltage_weights_m)
        .zip(&port.current_density_a_per_m2)
    {
        let column = edge[1 + width_axis];
        match columns.iter_mut().find(|(k, _)| *k == column) {
            Some(slot) => slot.1.push(weight),
            None => columns.push((column, vec![weight])),
        }
        let mut dual = 1.;
        for q in (0..3).filter(|&q| q != direction) {
            dual *= (axes[q][edge[1 + q] + 1] - axes[q][edge[1 + q] - 1]) / 2.;
        }
        let layer = edge[1 + direction];
        match layers.iter_mut().find(|(k, _)| *k == layer) {
            Some(slot) => slot.1 += density * dual,
            None => layers.push((layer, density * dual)),
        }
    }
    let total = py_sum(port.voltage_weights_m.iter().copied());
    let mut fractions: Vec<(usize, f64)> = columns
        .iter()
        .map(|(k, v)| (*k, py_sum(v.iter().copied()) / total))
        .collect();
    fractions.sort_by_key(|(k, _)| *k);
    let mut currents: Vec<f64> = layers.iter().map(|(_, c)| *c).collect();
    currents.sort_by(f64::total_cmp);
    let segments: Vec<(usize, [f64; 3], [f64; 3])> =
        edges.iter().map(|e| segment(&axes, *e)).collect();
    let extent: Vec<Value> = (0..3)
        .map(|q| {
            let values = segments.iter().flat_map(|(_, s, e)| [s[q], e[q]]);
            let lo = values
                .clone()
                .fold(f64::INFINITY, |a, v| if v < a { v } else { a });
            let hi = values.fold(f64::NEG_INFINITY, |a, v| if v > a { v } else { a });
            json!([lo, hi])
        })
        .collect();
    Ok(
        json!({"axis": AXIS_NAMES[direction], "normal_axis": AXIS_NAMES[normal], "source_edges": edges.len(),
        "columns": columns.len(), "series_edges_per_column": layers.len(),
        "total_voltage_weight_m": total, "gap_length_m": b[2 * direction + 1] - b[2 * direction],
        "aperture_width_m": b[2 * width_axis + 1] - b[2 * width_axis],
        "current_per_layer_a": currents,
        "column_fractions": fractions.iter().map(|(_, f)| *f).collect::<Vec<_>>(),
        "column_positions_m": fractions.iter().map(|(k, _)| axes[width_axis][*k]).collect::<Vec<_>>(),
        "source_sheet_thickness_m": thickness, "source_region_extent_m": extent,
        "note": "the declared aperture, total voltage weight and unit current are level-independent; the source sheet thickness is one dual cell along the aperture normal and therefore halves with each refinement of that axis"}),
    )
}

/// The diagnostic compile of `_compiled`: the candidate's FP64 scene preparation
/// (generous resource settings, PEC of the selected tiles installed).
pub fn compiled(scene: &Value, tile_ids: &[String]) -> Result<(ScenePlan, PreparedScene64)> {
    let mut sorted = tile_ids.to_vec();
    sorted.sort();
    let candidate = json!({"id": "diagnostic", "conductor_ids": sorted});
    let settings = json!({"duration_ns": 20., "time_steps": 1_000_000_000u64, "host_memory_bytes": 1u64 << 40,
                          "device_memory_bytes": 1u64 << 40, "storage_bytes": 1u64 << 40});
    let plan = ScenePlan::from_request(scene, Some(&candidate), &settings)?;
    let prepared = plan.prepare_forward_f64(0)?;
    Ok((plan, prepared))
}

/// Component, physical grid index, length and control volume of every stored
/// electric state (`_electric_geometry`; `field_observer._decode` and
/// `control_volumes`).
pub fn electric_geometry(
    mesh: &crate::physical::PhysicalMesh,
) -> (Vec<usize>, Vec<[usize; 3]>, Vec<f64>, Vec<f64>) {
    let ne = mesh.layout.count(true);
    let axes = &mesh.axes;
    let widths: Vec<Vec<f64>> = axes
        .iter()
        .map(|a| a.windows(2).map(|w| w[1] - w[0]).collect())
        .collect();
    let duals: Vec<Vec<f64>> = axes
        .iter()
        .map(|a| {
            let n = a.len();
            (0..n)
                .map(|i| {
                    let low = if i == 0 { a[0] } else { (a[i - 1] + a[i]) / 2. };
                    let high = if i + 1 == n {
                        a[n - 1]
                    } else {
                        (a[i] + a[i + 1]) / 2.
                    };
                    high - low
                })
                .collect()
        })
        .collect();
    let mut component = Vec::with_capacity(ne);
    let mut grid = Vec::with_capacity(ne);
    let mut length = Vec::with_capacity(ne);
    let mut volume = Vec::with_capacity(ne);
    for t in 0..ne {
        let (c, local) = mesh.layout.decode(t, true);
        let g: [usize; 3] = core::array::from_fn(|a| local[a] + usize::from(a != c));
        component.push(c);
        grid.push(g);
        length.push(widths[c][g[c]]);
        let mut v = 1.;
        for a in 0..3 {
            v *= if a != c {
                duals[a][g[a].min(duals[a].len() - 1)]
            } else {
                widths[a][g[a].min(widths[a].len() - 1)]
            };
        }
        volume.push(v);
    }
    (component, grid, length, volume)
}

/// Compiled electric masses against the declared dielectric boxes, per field
/// component (`material_conservation`).
pub fn material_conservation(scene: &Value) -> Result<Value> {
    let (_, prepared) = compiled(scene, &[])?;
    let mesh = &prepared.mesh;
    let (component, _, _, volume) = electric_geometry(mesh);
    let materials: BTreeMap<&str, &Value> = rows(scene, "materials")?
        .iter()
        .map(|m| (m["id"].as_str().unwrap_or_default(), m))
        .collect();
    let (mut expected_eps, mut expected_sigma) = (0., 0.);
    for d in rows(scene, "dielectrics")? {
        let b = bounds(&d["bounds_m"])?;
        let size = (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4]);
        let material = materials
            .get(d["material_id"].as_str().unwrap_or_default())
            .ok_or("dielectric material is not declared")?;
        expected_eps += (material["epsilon_r"]
            .as_f64()
            .ok_or("epsilon_r must be a number")?
            - 1.)
            * size;
        expected_sigma += material["loss"]["sigma_s_m"]
            .as_f64()
            .ok_or("sigma_s_m must be a number")?
            * size;
    }
    let mut out = Vec::new();
    let mut worst = f64::NEG_INFINITY;
    for (c, axis) in AXIS_NAMES.iter().enumerate() {
        let pick: Vec<usize> = (0..component.len())
            .filter(|&i| component[i] == c)
            .collect();
        let excess_terms: Vec<f64> = pick
            .iter()
            .map(|&i| mesh.mass[i] / EPS0 - volume[i])
            .collect();
        let sigma_terms: Vec<f64> = pick.iter().map(|&i| mesh.loss[i] * mesh.mass[i]).collect();
        let excess = np_sum(&excess_terms);
        let sigma = np_sum(&sigma_terms);
        let relative = excess / expected_eps - 1.;
        if relative.abs() > worst || worst.is_nan() {
            worst = relative.abs();
        }
        out.push(json!({"component": format!("E{axis}"), "excess_permittivity_volume_m3": excess,
            "relative_error": relative, "conductivity_volume_s_m2": sigma,
            "conductivity_relative_error": if expected_sigma != 0. { json!(sigma / expected_sigma - 1.) } else { Value::Null }}));
    }
    Ok(
        json!({"expected_excess_permittivity_volume_m3": expected_eps,
        "expected_conductivity_volume_s_m2": expected_sigma, "components": out, "maximum_relative_error": worst}),
    )
}

/// SciPy `cg(A, b, rtol=rtol, maxiter=maxiter)` with x0 = 0 and no
/// preconditioner: the residual 2-norm is checked against rtol*||b|| before
/// every iteration. Returns the iterate and SciPy's `info` (0 or maxiter).
fn conjugate_gradient(
    matvec: impl Fn(&[f64], &mut [f64]),
    b: &[f64],
    rtol: f64,
    maxiter: usize,
) -> (Vec<f64>, usize) {
    let n = b.len();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
    let mut x = vec![0.; n];
    let bnrm2 = norm(b);
    if bnrm2 == 0. {
        return (b.to_vec(), 0);
    }
    let atol = rtol * bnrm2;
    let mut r = b.to_vec();
    let mut p = vec![0.; n];
    let mut q = vec![0.; n];
    let mut rho_prev = 0.;
    for iteration in 0..maxiter {
        if norm(&r) < atol {
            return (x, 0);
        }
        let rho = dot(&r, &r);
        if iteration > 0 {
            let beta = rho / rho_prev;
            for (pi, ri) in p.iter_mut().zip(&r) {
                *pi = *pi * beta + ri;
            }
        } else {
            p.copy_from_slice(&r);
        }
        matvec(&p, &mut q);
        let alpha = rho / dot(&p, &q);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * q[i];
        }
        rho_prev = rho;
    }
    (x, maxiter)
}

/// Discrete electrostatic capacitance between the positive terminal copper and
/// the grounded conductors (`static_capacitance`): compiled masses and PEC mask
/// of the candidate, PEC-connected nodes sharing one potential, the signal group
/// at 1 V and the return/ground group and outer wall at 0 V; the Jacobi-scaled
/// system is solved by conjugate gradients with SciPy's stopping rule. A
/// zero-frequency diagnostic of spatial sensitivity only; not an RF result.
pub fn static_capacitance(
    scene: &Value,
    tile_ids: &[String],
    rtol: f64,
    maxiter: usize,
) -> Result<Value> {
    let (plan, prepared) = compiled(scene, tile_ids)?;
    let mesh = &prepared.mesh;
    let axes = axes_of(scene)?;
    let shape = [axes[0].len(), axes[1].len(), axes[2].len()];
    let (component, grid, length, _) = electric_geometry(mesh);
    let pec: Vec<bool> = mesh.pec.iter().map(|&p| p != 0).collect();
    let stride = [shape[1] * shape[2], shape[2], 1];
    let a: Vec<usize> = grid
        .iter()
        .map(|g| g[0] * stride[0] + g[1] * stride[1] + g[2] * stride[2])
        .collect();
    let b: Vec<usize> = a
        .iter()
        .zip(&component)
        .map(|(x, &c)| x + stride[c])
        .collect();
    let count = shape[0] * shape[1] * shape[2];
    let mut parent: Vec<usize> = (0..=count).collect();
    let wall = count;
    fn find(parent: &mut [usize], mut n: usize) -> usize {
        let mut root = n;
        while parent[root] != root {
            root = parent[root];
        }
        while parent[n] != root {
            let next = parent[n];
            parent[n] = root;
            n = next;
        }
        root
    }
    for x in 0..shape[0] {
        for y in 0..shape[1] {
            for z in 0..shape[2] {
                let outer = [x, y, z]
                    .iter()
                    .zip(&shape)
                    .any(|(i, s)| *i == 0 || *i == s - 1);
                if outer {
                    parent[x * stride[0] + y * stride[1] + z] = wall;
                }
            }
        }
    }
    for i in (0..pec.len()).filter(|&i| pec[i]) {
        let rx = find(&mut parent, a[i]);
        let ry = find(&mut parent, b[i]);
        if rx != ry {
            parent[rx] = ry;
        }
    }
    let conductors: BTreeMap<&str, &Value> = rows(scene, "conductors")?
        .iter()
        .map(|r| (r["id"].as_str().unwrap_or_default(), r))
        .collect();
    let port = &scene["ports"][0];
    let mut terminal = |field: &str| -> Result<usize> {
        let id = port[field][0]
            .as_str()
            .ok_or("port terminal ids must be text")?;
        let row = conductors
            .get(id)
            .ok_or("port terminal conductor is not declared")?;
        let edge = *box_edges(&axes, bounds(&row["bounds_m"])?)?
            .first()
            .ok_or("terminal conductor has no edges")?;
        Ok(find(
            &mut parent,
            edge[1] * stride[0] + edge[2] * stride[1] + edge[3] * stride[2],
        ))
    };
    let positive = terminal("positive_conductor_ids")?;
    let negative = terminal("negative_conductor_ids")?;
    let ground_wall = find(&mut parent, wall);
    if positive == negative || positive == ground_wall {
        return Err(
            "positive terminal is galvanically connected to ground or the outer wall".into(),
        );
    }
    let roots: Vec<usize> = (0..count).map(|n| find(&mut parent, n)).collect();
    let (mut ra, mut rb, mut w, mut live_index) = (vec![], vec![], vec![], vec![]);
    for i in (0..pec.len()).filter(|&i| !pec[i]) {
        let (x, y) = (roots[a[i]], roots[b[i]]);
        if x != y {
            ra.push(x);
            rb.push(y);
            w.push(mesh.mass[i] / (length[i] * length[i]));
            live_index.push(i);
        }
    }
    let fixed = |r: usize| r == positive || r == negative || r == ground_wall;
    let mut unique: Vec<usize> = ra.iter().chain(&rb).copied().collect();
    unique.sort_unstable();
    unique.dedup();
    let free: Vec<usize> = unique.into_iter().filter(|&r| !fixed(r)).collect();
    let mut position = vec![-1i64; count + 1];
    for (k, &r) in free.iter().enumerate() {
        position[r] = k as i64;
    }
    let mut value = vec![0.; count + 1];
    value[positive] = 1.;
    let n = free.len();
    let mut diagonal = vec![0.; n];
    for (k, &r) in ra.iter().enumerate() {
        if position[r] >= 0 {
            diagonal[position[r] as usize] += w[k];
        }
    }
    let mut diagonal_b = vec![0.; n];
    for (k, &r) in rb.iter().enumerate() {
        if position[r] >= 0 {
            diagonal_b[position[r] as usize] += w[k];
        }
    }
    for (d, e) in diagonal.iter_mut().zip(&diagonal_b) {
        *d += e;
    }
    // Off-diagonal couplings: diags(d) - A - B with A = coo(w, (pa, pb)) and
    // B = coo(w, (pb, pa)), each summing its duplicates in input order.
    let mut forward: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    let mut backward: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n];
    let mut rhs_a = vec![0.; n];
    let mut rhs_b = vec![0.; n];
    for k in 0..w.len() {
        let (pa, pb) = (position[ra[k]], position[rb[k]]);
        if pa >= 0 && pb >= 0 {
            *forward[pa as usize].entry(pb as usize).or_insert(0.) += w[k];
            *backward[pb as usize].entry(pa as usize).or_insert(0.) += w[k];
        } else if pa >= 0 {
            rhs_a[pa as usize] += w[k] * value[rb[k]];
        } else if pb >= 0 {
            rhs_b[pb as usize] += w[k] * value[ra[k]];
        }
    }
    let rhs: Vec<f64> = rhs_a.iter().zip(&rhs_b).map(|(x, y)| x + y).collect();
    let mut indptr = vec![0usize; n + 1];
    let mut columns = Vec::new();
    let mut entries = Vec::new();
    for row in 0..n {
        let mut coupling: BTreeMap<usize, f64> = BTreeMap::new();
        for (&col, &v) in &forward[row] {
            coupling.insert(col, -v);
        }
        for (&col, &v) in &backward[row] {
            let entry = coupling.entry(col).or_insert(0.);
            *entry -= v;
        }
        let mut placed = false;
        for (&col, &v) in &coupling {
            if !placed && col > row {
                columns.push(row);
                entries.push(diagonal[row]);
                placed = true;
            }
            columns.push(col);
            entries.push(v);
        }
        if !placed {
            columns.push(row);
            entries.push(diagonal[row]);
        }
        indptr[row + 1] = columns.len();
    }
    let multiply = |x: &[f64], out: &mut [f64]| {
        for row in 0..n {
            let mut s = 0.;
            for k in indptr[row]..indptr[row + 1] {
                s += entries[k] * x[columns[k]];
            }
            out[row] = s;
        }
    };
    let scale: Vec<f64> = diagonal.iter().map(|d| 1. / d.sqrt()).collect();
    let scaled_rhs: Vec<f64> = rhs.iter().zip(&scale).map(|(r, s)| r * s).collect();
    // diags(scale) @ matrix @ diags(scale), assembled explicitly as SciPy does.
    let mut scaled = entries.clone();
    for row in 0..n {
        for k in indptr[row]..indptr[row + 1] {
            scaled[k] = (scale[row] * entries[k]) * scale[columns[k]];
        }
    }
    let (solution, info) = conjugate_gradient(
        |x, out| {
            for row in 0..n {
                let mut s = 0.;
                for k in indptr[row]..indptr[row + 1] {
                    s += scaled[k] * x[columns[k]];
                }
                out[row] = s;
            }
        },
        &scaled_rhs,
        rtol,
        maxiter,
    );
    if info != 0 {
        return Err(format!(
            "electrostatic solve did not reach rtol {rtol} within {maxiter} iterations (info {info})"
        ));
    }
    let mut potential = value.clone();
    for (k, &r) in free.iter().enumerate() {
        potential[r] = solution[k] * scale[k];
    }
    let energy: Vec<f64> = (0..w.len())
        .map(|k| {
            let drop = potential[ra[k]] - potential[rb[k]];
            w[k] * (drop * drop)
        })
        .collect();
    let capacitance = np_sum(&energy);
    let source: std::collections::BTreeSet<usize> = prepared.indices.iter().copied().collect();
    let source_energy: Vec<f64> = live_index
        .iter()
        .zip(&energy)
        .filter(|(i, _)| source.contains(i))
        .map(|(_, e)| *e)
        .collect();
    let free_potential: Vec<f64> = free.iter().map(|&r| potential[r]).collect();
    let mut product = vec![0.; n];
    multiply(&free_potential, &mut product);
    let residual_norm = product
        .iter()
        .zip(&rhs)
        .map(|(p, r)| (p - r) * (p - r))
        .sum::<f64>()
        .sqrt();
    let rhs_norm = rhs.iter().map(|r| r * r).sum::<f64>().sqrt();
    let residual = residual_norm / rhs_norm.max(1e-300);
    Ok(
        json!({"version": DIAGNOSTIC_VERSION, "capacitance_f": capacitance, "capacitance_pf": capacitance * 1e12,
        "source_edge_self_capacitance_pf": np_sum(&source_energy) * 1e12,
        "unknowns": n, "relative_residual": residual, "grid_cells": plan.resource()["grid_cells"],
        "mesh_level": scene["provenance"].get("mesh_level").cloned().unwrap_or(Value::Null),
        "selected_tiles": tile_ids.len(),
        "definition": "sum over non-PEC electric states of (mass/length^2) (delta phi)^2 at 1 V; outer truncation wall grounded",
        "scope": "zero-frequency limit of the compiled discrete operator; diagnostic of spatial sensitivity only; not an RF result or a gate"}),
    )
}

/// All static diagnostics of one level, and against level 0 and the nested
/// parent when level > 0 (`level_report`). `loss_model` None uses the 2.45 GHz
/// conductivity anchor.
pub fn level_report(
    level: usize,
    tile_ids: &[String],
    loss_model: Option<&Value>,
    exterior_extra_cells: usize,
    electrostatic: bool,
) -> Result<Value> {
    let anchor = json!({"kind": "conductivity_anchor", "anchor_hz": 2.45e9});
    let loss = loss_model.unwrap_or(&anchor);
    let build = |l: usize| S::build_scene(loss, &[], l, exterior_extra_cells, 0, None);
    let scene = build(level)?;
    let mut report = json!({"version": DIAGNOSTIC_VERSION,
        "census": S::mesh_census(level, exterior_extra_cells, 20., 1.)?,
        "physical_nodes": physical_nodes(&scene)?, "lowering": lowering(&scene, tile_ids)?,
        "port": port_description(&scene)?, "material": material_conservation(&scene)?});
    if level > 0 {
        let parent = S::MESH_PARENT
            .get(level)
            .copied()
            .flatten()
            .ok_or("mesh level has no nested parent")?;
        let base = build(0)?;
        let previous = build(parent)?;
        report["nesting"] = json!({"parent_level": parent,
            "in_previous_level": nesting(parent, level, exterior_extra_cells)?,
            "contract_mesh": nesting(0, level, exterior_extra_cells)?});
        report["pec_correspondence"] = json!({"against_level_0": pec_correspondence(&base, &scene)?,
            "against_previous_level": pec_correspondence(&previous, &scene)?});
    }
    if electrostatic {
        report["electrostatic"] = static_capacitance(&scene, tile_ids, 1e-10, 20000)?;
    }
    Ok(report)
}
