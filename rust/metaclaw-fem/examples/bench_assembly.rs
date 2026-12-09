//! Release benchmark for the symbolic and numeric H(curl) assembly stages.

use metaclaw_fem::fem::assemble::{CurlCurlMassKernel, assemble_matrix, color_and_pattern};
use metaclaw_fem::fem::hcurl_tet::{hcurl_tet_layout, hcurl_tet_ndof};
use metaclaw_fem::fem::tables::TableCache;
use metaclaw_fem::fem::{DofKind, DofMap, Entity, HCurlFamily, TetOrders};
use metaclaw_fem::mesh::Topology;
use metaclaw_fem::mesh::structured::{StructuredSpec, structured_tet_mesh};
use metaclaw_fem::mesh::topology::build_topology;
use metaclaw_fem::{C64, FemError, Result, par};
use serde_json::json;
use std::str::FromStr;
use std::time::Instant;

fn argument<T: FromStr>(
    args: &mut impl Iterator<Item = String>,
    name: &str,
    default: T,
) -> Result<T> {
    args.next().map_or(Ok(default), |value| {
        value
            .parse()
            .map_err(|_| FemError::Invalid(format!("invalid {name} {value:?}")))
    })
}

// The benchmark has its own uniform D-13 numbering so it can run before
// the W2-11 space builder lands.
fn uniform_dofmap(topo: &Topology, orders: TetOrders) -> Result<DofMap> {
    let layout = hcurl_tet_layout(HCurlFamily::Ned2, &orders)?;
    let higher_edge_orders: Vec<_> = layout
        .iter()
        .filter(|dof| dof.entity == Entity::Edge(0) && dof.kind != DofKind::Whitney)
        .map(|dof| dof.order)
        .collect();
    let face_orders: Vec<_> = layout
        .iter()
        .filter(|dof| dof.entity == Entity::Face(0))
        .map(|dof| dof.order)
        .collect();
    let cell_orders: Vec<_> = layout
        .iter()
        .filter(|dof| dof.entity == Entity::Cell)
        .map(|dof| dof.order)
        .collect();

    let nedge = topo.edges.len();
    let nface = topo.faces.len();
    let ntet = topo.tet_edges.len();
    // The topology uses u32 entity indices. Widen before sizing the DOF arrays.
    let face_start = nedge as u64 * (1 + higher_edge_orders.len() as u64);
    let cell_start = face_start + nface as u64 * face_orders.len() as u64;
    let ndof = cell_start + ntet as u64 * cell_orders.len() as u64;
    let capacity_error = || FemError::Refused("benchmark DOF map is too large".into());
    let ndof = u32::try_from(ndof).map_err(|_| capacity_error())? as usize;
    let elem_len = ntet.checked_mul(layout.len()).ok_or_else(capacity_error)?;
    let mut map = DofMap {
        ndof,
        elem_ptr: Vec::with_capacity(ntet + 1),
        elem_dofs: Vec::with_capacity(elem_len),
        elem_orders: vec![orders; ntet],
        dof_entity: Vec::with_capacity(ndof),
        dof_order: Vec::with_capacity(ndof),
        free: vec![true; ndof],
    };
    for (kind, count, modes) in [
        (0, nedge, &[0][..]),
        (0, nedge, higher_edge_orders.as_slice()),
        (1, nface, face_orders.as_slice()),
        (2, ntet, cell_orders.as_slice()),
    ] {
        for entity in 0..count {
            for &order in modes {
                map.dof_entity.push((kind, entity as u32));
                map.dof_order.push(order);
            }
        }
    }

    map.elem_ptr.push(0);
    for (tet, (edges, faces)) in topo.tet_edges.iter().zip(&topo.tet_faces).enumerate() {
        for dof in &layout {
            let index = usize::from(dof.index);
            let global = match dof.entity {
                Entity::Edge(e) if dof.kind == DofKind::Whitney => edges[usize::from(e)] as usize,
                Entity::Edge(e) => {
                    nedge + edges[usize::from(e)] as usize * higher_edge_orders.len() + index - 1
                }
                Entity::Face(f) => {
                    face_start as usize + faces[usize::from(f)] as usize * face_orders.len() + index
                }
                Entity::Cell => cell_start as usize + tet * cell_orders.len() + index,
                Entity::Vertex(_) => {
                    return Err(FemError::Invalid(
                        "H(curl) layout contains a vertex DOF".into(),
                    ));
                }
            };
            map.elem_dofs.push(global as u32);
        }
        map.elem_ptr.push(map.elem_dofs.len());
    }
    Ok(map)
}

fn benchmark(cells: usize, order: u8, threads: usize) -> Result<()> {
    let total_start = Instant::now();
    let axis: Vec<_> = (0..=cells).map(|i| i as f64 / cells as f64).collect();
    let mesh = structured_tet_mesh(&StructuredSpec {
        x: axis.clone(),
        y: axis.clone(),
        z: axis,
        background_region: 0,
        boxes: Vec::new(),
        region_names: vec!["volume".into()],
        void_regions: Vec::new(),
        outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(String::from),
    })?;
    let topology = build_topology(&mesh)?;
    let map = uniform_dofmap(&topology, TetOrders::uniform(order))?;
    drop(topology);

    let start = Instant::now();
    let mut tables = TableCache::new(HCurlFamily::Ned2, (2 * u32::from(order)).max(2));
    tables.prepare(&mesh.tets, &map.elem_orders)?;
    let tables_seconds = start.elapsed().as_secs_f64();

    let start = Instant::now();
    let plan = color_and_pattern(&map)?;
    let pattern_and_colouring_seconds = start.elapsed().as_secs_f64();

    let coefficients = vec![C64::new(1.0, 0.0); mesh.tets.len()];
    let kernel = CurlCurlMassKernel {
        mesh: &mesh,
        map: &map,
        tables: &tables,
        curl_coeff: &coefficients,
        mass_coeff: &coefficients,
    };
    let start = Instant::now();
    let matrix = assemble_matrix(&plan, &map, Some(&kernel), &[], &[], threads)?;
    let numeric_seconds = start.elapsed().as_secs_f64();
    println!(
        "{}",
        json!({
            "cells_per_axis": cells,
            "order": order,
            "threads": threads,
            "ndof": map.ndof,
            "nnz": matrix.nnz(),
            "colours": plan.colors.len(),
            "tables_seconds": tables_seconds,
            "pattern_and_colouring_seconds": pattern_and_colouring_seconds,
            "numeric_seconds": numeric_seconds,
            "total_seconds": total_start.elapsed().as_secs_f64(),
        })
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let cells = argument(&mut args, "cells per axis", 30_usize)?;
    let order = argument(&mut args, "order", 2_u8)?;
    let threads = argument(&mut args, "thread count", 4_usize)?;
    if cells == 0 || args.next().is_some() {
        return Err(FemError::Invalid(
            "expected a positive cell count and at most three arguments".into(),
        ));
    }
    if cells
        .checked_pow(3)
        .is_none_or(|cubes| cubes > (u32::MAX as usize - 1) / 6)
    {
        return Err(FemError::Refused(
            "structured grid exceeds u32 tetrahedron indexing".into(),
        ));
    }
    hcurl_tet_ndof(HCurlFamily::Ned2, &TetOrders::uniform(order))?;
    par::with_threads(threads, || benchmark(cells, order, threads))?
}
