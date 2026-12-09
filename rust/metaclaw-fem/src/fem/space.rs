//! Global degree-of-freedom numbering for tetrahedral and triangular spaces.

use super::h1_tet::{MAX_H1_ORDER, h1_tet_layout};
use super::h1_tri::h1_tri_layout;
use super::hcurl_tet::{MAX_HCURL_ORDER, hcurl_tet_layout};
use super::hcurl_tri::hcurl_tri_layout;
use super::{DofMap, Entity, HCurlFamily, LocalDof, SpaceSpec, TetOrders, TriOrders};
use crate::mesh::{TET_EDGES, TET_FACES, TRI_EDGES, TetMesh, Topology, Topology2, TriMesh2};
use crate::{FemError, NONE, Result, par};

/// Edge DOF entity kind in [`DofMap::dof_entity`].
pub const KIND_EDGE: u8 = 0;
/// Face DOF entity kind in [`DofMap::dof_entity`].
pub const KIND_FACE: u8 = 1;
/// Cell DOF entity kind in [`DofMap::dof_entity`].
pub const KIND_CELL: u8 = 2;
/// Vertex DOF entity kind in [`DofMap::dof_entity`].
pub const KIND_VERTEX: u8 = 3;

const ENTITY_KINDS: [u8; 4] = [KIND_VERTEX, KIND_EDGE, KIND_FACE, KIND_CELL];

/// Global orders for the edges, faces and cells of an H(curl) space.
pub struct EntityOrders {
    /// Orders in global edge index order.
    pub edge: Vec<u8>,
    /// Orders in global face index order.
    pub face: Vec<u8>,
    /// Orders in tetrahedron index order.
    pub cell: Vec<u8>,
}

/// Selects the basis for an element's local layout.
#[derive(Clone, Copy)]
pub enum SpaceKind {
    /// Tetrahedral H(curl) basis of the given family.
    HCurlTet(HCurlFamily),
    /// Tetrahedral H1 basis.
    H1Tet,
    /// Triangular H(curl) basis of the given family.
    HCurlTri(HCurlFamily),
    /// Triangular H1 basis.
    H1Tri,
}

impl SpaceKind {
    fn layout(self, orders: &TetOrders) -> Result<Vec<LocalDof>> {
        match self {
            Self::HCurlTet(family) => hcurl_tet_layout(family, orders),
            Self::H1Tet => h1_tet_layout(orders),
            Self::HCurlTri(family) => hcurl_tri_layout(family, &tri_orders(orders)),
            Self::H1Tri => h1_tri_layout(&tri_orders(orders)),
        }
    }

    fn split_edges(self) -> bool {
        matches!(self, Self::HCurlTet(_) | Self::HCurlTri(_))
    }
}

/// Decode the active triangle entity orders stored in a triangle DOF map.
pub fn tri_orders(o: &TetOrders) -> TriOrders {
    let [a, b, c, ..] = o.edge;
    TriOrders {
        edge: [a, b, c],
        cell: o.cell,
    }
}

/// Return the local basis layout of element `e` for the selected space.
pub fn element_layout(kind: SpaceKind, map: &DofMap, e: usize) -> Result<Vec<LocalDof>> {
    let orders = map
        .elem_orders
        .get(e)
        .ok_or_else(|| FemError::Invalid(format!("element {e} is out of range for the DOF map")))?;
    kind.layout(orders)
}

/// Return the full-to-free and free-to-full indices, with free DOFs in ascending order.
///
/// Constrained DOFs have full-to-free index [`NONE`].
pub fn free_numbering(map: &DofMap) -> (Vec<u32>, Vec<u32>) {
    let mut free_to_full = Vec::new();
    let full_to_free = map
        .free
        .iter()
        .enumerate()
        .map(|(full, &free)| {
            if free {
                let next = free_to_full.len() as u32;
                free_to_full.push(full as u32);
                next
            } else {
                NONE
            }
        })
        .collect();
    (full_to_free, free_to_full)
}

fn topology_mismatch(detail: &str) -> FemError {
    FemError::Invalid(format!("topology does not match the mesh: {detail}"))
}

fn require_elements(count: usize) -> Result<()> {
    if count == 0 {
        return Err(FemError::Invalid("mesh has no elements".into()));
    }
    Ok(())
}

fn sorted<const N: usize>(mut vertices: [u32; N]) -> [u32; N] {
    vertices.sort_unstable();
    vertices
}

fn validate_incidence<const C: usize, const N: usize, const K: usize>(
    cells: &[[u32; C]],
    local_entities: &[[usize; N]; K],
    indices: &[[u32; K]],
    vertices: &[[u32; N]],
    name: &str,
) -> Result<()> {
    if cells.len() != indices.len() || vertices.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(topology_mismatch(name));
    }
    let mut used = vec![false; vertices.len()];
    for (cell, row) in cells.iter().zip(indices) {
        for (&id, local) in row.iter().zip(local_entities) {
            let expected = sorted(local.map(|v| cell[v]));
            if vertices.get(id as usize) != Some(&expected) {
                return Err(topology_mismatch(name));
            }
            used[id as usize] = true;
        }
    }
    if used.contains(&false) {
        return Err(topology_mismatch(name));
    }
    Ok(())
}

struct BoundaryFace {
    face: usize,
    edges: [u32; 3],
}

fn tet_boundary_faces(mesh: &TetMesh, topo: &Topology) -> Result<Vec<BoundaryFace>> {
    require_elements(mesh.tets.len())?;
    if topo.boundary_tri_face.len() != mesh.boundary_tris.len()
        || topo.face_tets.len() != topo.faces.len()
    {
        return Err(topology_mismatch(
            "tetrahedron boundary or face incidence length",
        ));
    }
    mesh.validate_basic()?;
    validate_incidence(
        &mesh.tets,
        &TET_EDGES,
        &topo.tet_edges,
        &topo.edges,
        "tetrahedron edges",
    )?;
    validate_incidence(
        &mesh.tets,
        &TET_FACES,
        &topo.tet_faces,
        &topo.faces,
        "tetrahedron faces",
    )?;
    mesh.boundary_tris
        .iter()
        .zip(&topo.boundary_tri_face)
        .map(|(&tri, &face)| {
            let key = sorted(tri);
            let f = face as usize;
            if topo.faces.get(f) != Some(&key) {
                return Err(topology_mismatch("boundary triangle face"));
            }
            let owner = topo.face_tets[f][0] as usize;
            if !topo
                .tet_faces
                .get(owner)
                .is_some_and(|row| row.contains(&face))
            {
                return Err(topology_mismatch("boundary triangle face owner"));
            }
            let mut edges = [0; 3];
            for (out, pair) in edges.iter_mut().zip(TRI_EDGES) {
                let vertices = pair.map(|v| key[v]);
                *out = topo.tet_edges[owner]
                    .iter()
                    .copied()
                    .find(|&edge| topo.edges[edge as usize] == vertices)
                    .ok_or_else(|| topology_mismatch("boundary triangle edge"))?;
            }
            Ok(BoundaryFace { face: f, edges })
        })
        .collect()
}

fn validate_tri_topology(mesh: &TriMesh2, topo: &Topology2) -> Result<()> {
    require_elements(mesh.tris.len())?;
    if topo.boundary_edge_index.len() != mesh.boundary_edges.len()
        || topo.edge_tris.len() != topo.edges.len()
    {
        return Err(topology_mismatch(
            "triangle boundary or edge incidence length",
        ));
    }
    mesh.validate_basic()?;
    validate_incidence(
        &mesh.tris,
        &TRI_EDGES,
        &topo.tri_edges,
        &topo.edges,
        "triangle edges",
    )?;
    for (&edge, &id) in mesh.boundary_edges.iter().zip(&topo.boundary_edge_index) {
        if topo.edges.get(id as usize) != Some(&sorted(edge)) {
            return Err(topology_mismatch("boundary edge"));
        }
    }
    Ok(())
}

fn label_mask(count: usize, labels: &[u32]) -> Result<Vec<bool>> {
    let mut mask = vec![false; count];
    for &label in labels {
        let entry = mask
            .get_mut(label as usize)
            .ok_or_else(|| FemError::Invalid(format!("Dirichlet label {label} is out of range")))?;
        *entry = true;
    }
    Ok(mask)
}

fn check_order(order: u8, maximum: u8, name: &str) -> Result<()> {
    if order > maximum {
        return Err(FemError::Refused(format!(
            "{name} order {order} exceeds maximum {maximum}"
        )));
    }
    Ok(())
}

fn tet_hcurl_orders(
    mesh: &TetMesh,
    topo: &Topology,
    boundary: &[BoundaryFace],
    spec: &SpaceSpec,
) -> Result<EntityOrders> {
    check_order(spec.base_order, MAX_HCURL_ORDER, "H(curl) base")?;
    let mut by_label = vec![None; mesh.boundary_names.len()];
    let mut has_zero = spec.base_order == 0;
    for &(label, order) in &spec.boundary_orders {
        check_order(order, MAX_HCURL_ORDER, "H(curl) boundary")?;
        let entry = by_label.get_mut(label as usize).ok_or_else(|| {
            FemError::Invalid(format!("boundary order label {label} is out of range"))
        })?;
        if entry.is_some_and(|previous| previous != order) {
            return Err(FemError::Invalid(format!(
                "conflicting orders for boundary label {label}"
            )));
        }
        *entry = Some(order);
        has_zero |= order == 0;
    }
    if spec.family == HCurlFamily::Ned1 && has_zero {
        return Err(FemError::Invalid(
            "Ned1 entity orders must be positive".into(),
        ));
    }

    let mut edge = vec![None; topo.edges.len()];
    let mut face = vec![None; topo.faces.len()];
    for (trace, &label) in boundary.iter().zip(&mesh.boundary_label) {
        if let Some(order) = by_label[label as usize] {
            face[trace.face] = face[trace.face].max(Some(order));
            for id in trace.edges {
                edge[id as usize] = edge[id as usize].max(Some(order));
            }
        }
    }
    let use_base = |candidate: Option<u8>| candidate.unwrap_or(spec.base_order);
    Ok(EntityOrders {
        edge: edge.into_iter().map(use_base).collect(),
        face: face.into_iter().map(use_base).collect(),
        cell: vec![spec.base_order; mesh.tets.len()],
    })
}

/// Compute H(curl) entity orders from the base order and labeled face overrides.
pub fn hcurl_entity_orders(
    mesh: &TetMesh,
    topo: &Topology,
    spec: &SpaceSpec,
) -> Result<EntityOrders> {
    let boundary = tet_boundary_faces(mesh, topo)?;
    label_mask(mesh.boundary_names.len(), &spec.dirichlet_labels)?;
    tet_hcurl_orders(mesh, topo, &boundary, spec)
}

fn tet_constraints(
    mesh: &TetMesh,
    topo: &Topology,
    boundary: &[BoundaryFace],
    labels: &[bool],
    include_vertices: bool,
) -> [Vec<bool>; 4] {
    let mut edges = vec![false; topo.edges.len()];
    let mut faces = vec![false; topo.faces.len()];
    let mut vertices = vec![
        false;
        if include_vertices {
            mesh.points.len()
        } else {
            0
        }
    ];
    for (trace, &label) in boundary.iter().zip(&mesh.boundary_label) {
        if labels[label as usize] {
            faces[trace.face] = true;
            for id in trace.edges {
                edges[id as usize] = true;
            }
            if include_vertices {
                for id in topo.faces[trace.face] {
                    vertices[id as usize] = true;
                }
            }
        }
    }
    [edges, faces, Vec::new(), vertices]
}

fn vertex_orders<const N: usize>(point_count: usize, cells: &[[u32; N]]) -> Vec<u8> {
    let mut orders = vec![0; point_count];
    for &vertex in cells.iter().flatten() {
        orders[vertex as usize] = 1;
    }
    orders
}

/// Build a deterministic global H(curl) DOF map for a tetrahedral mesh.
pub fn build_hcurl_space(mesh: &TetMesh, topo: &Topology, spec: &SpaceSpec) -> Result<DofMap> {
    let boundary = tet_boundary_faces(mesh, topo)?;
    let labels = label_mask(mesh.boundary_names.len(), &spec.dirichlet_labels)?;
    let orders = tet_hcurl_orders(mesh, topo, &boundary, spec)?;
    let constraints = tet_constraints(mesh, topo, &boundary, &labels, false);
    let elem_orders = topo
        .tet_edges
        .iter()
        .zip(&topo.tet_faces)
        .zip(&orders.cell)
        .map(|((edges, faces), &cell)| TetOrders {
            edge: edges.map(|id| orders.edge[id as usize]),
            face: faces.map(|id| orders.face[id as usize]),
            cell,
        })
        .collect();
    build_map(
        SpaceKind::HCurlTet(spec.family),
        elem_orders,
        [orders.edge, orders.face, orders.cell, Vec::new()],
        &constraints,
        |e| [&topo.tet_edges[e], &topo.tet_faces[e], &[], &[]],
    )
}

/// Build a uniform global H1 DOF map for a tetrahedral mesh.
pub fn build_h1_space(
    mesh: &TetMesh,
    topo: &Topology,
    order: u8,
    dirichlet_labels: &[u32],
) -> Result<DofMap> {
    let boundary = tet_boundary_faces(mesh, topo)?;
    check_order(order, MAX_H1_ORDER, "H1")?;
    if order == 0 {
        return Err(FemError::Invalid("H1 order must be positive".into()));
    }
    let labels = label_mask(mesh.boundary_names.len(), dirichlet_labels)?;
    let constraints = tet_constraints(mesh, topo, &boundary, &labels, true);
    build_map(
        SpaceKind::H1Tet,
        vec![TetOrders::uniform(order); mesh.tets.len()],
        [
            vec![order; topo.edges.len()],
            vec![order; topo.faces.len()],
            vec![order; mesh.tets.len()],
            vertex_orders(mesh.points.len(), &mesh.tets),
        ],
        &constraints,
        |e| [&topo.tet_edges[e], &topo.tet_faces[e], &[], &mesh.tets[e]],
    )
}

fn encode_tri_orders(order: u8) -> TetOrders {
    TetOrders {
        edge: [order, order, order, 0, 0, 0],
        face: [0; 4],
        cell: order,
    }
}

/// Build a Ned2 H(curl) space of order `order` and an H1 space of order `order + 1`.
///
/// Both spaces use the element numbering of `mesh.tris`.
pub fn build_tri_spaces(
    mesh: &TriMesh2,
    topo: &Topology2,
    order: u8,
    dirichlet_labels: &[u32],
) -> Result<(DofMap, DofMap)> {
    validate_tri_topology(mesh, topo)?;
    check_order(order, MAX_HCURL_ORDER, "triangle H(curl)")?;
    let labels = label_mask(mesh.boundary_names.len(), dirichlet_labels)?;
    let mut edges = vec![false; topo.edges.len()];
    let mut vertices = vec![false; mesh.points.len()];
    for (&edge, &label) in topo.boundary_edge_index.iter().zip(&mesh.boundary_label) {
        if labels[label as usize] {
            edges[edge as usize] = true;
            for id in topo.edges[edge as usize] {
                vertices[id as usize] = true;
            }
        }
    }

    let n = mesh.tris.len();
    let hcurl = build_map(
        SpaceKind::HCurlTri(HCurlFamily::Ned2),
        vec![encode_tri_orders(order); n],
        [
            vec![order; topo.edges.len()],
            Vec::new(),
            vec![order; n],
            Vec::new(),
        ],
        &[edges.clone(), Vec::new(), Vec::new(), Vec::new()],
        |e| [&topo.tri_edges[e], &[], &[], &[]],
    )?;
    let p = order + 1;
    let h1 = build_map(
        SpaceKind::H1Tri,
        vec![encode_tri_orders(p); n],
        [
            vec![p; topo.edges.len()],
            Vec::new(),
            vec![p; n],
            vertex_orders(mesh.points.len(), &mesh.tris),
        ],
        &[edges, Vec::new(), Vec::new(), vertices],
        |e| [&topo.tri_edges[e], &[], &[], &mesh.tris[e]],
    )?;
    Ok((hcurl, h1))
}

// Every function of an entity is determined by its order and basis family.
// Sample the basis layouts once per order to get the metadata for numbering.
fn mode_orders(kind: SpaceKind) -> Result<Vec<[Vec<u8>; 4]>> {
    let min = u8::from(matches!(
        kind,
        SpaceKind::HCurlTet(HCurlFamily::Ned1)
            | SpaceKind::HCurlTri(HCurlFamily::Ned1)
            | SpaceKind::H1Tet
            | SpaceKind::H1Tri
    ));
    let max = if kind.split_edges() {
        MAX_HCURL_ORDER
    } else {
        MAX_H1_ORDER
    };
    let mut by_order = Vec::with_capacity(usize::from(max) + 1);
    if min == 1 {
        by_order.push(Default::default());
    }
    for order in min..=max {
        let mut modes: [Vec<u8>; 4] = Default::default();
        for dof in kind.layout(&TetOrders::uniform(order))? {
            let entity_kind = match dof.entity {
                Entity::Vertex(0) => KIND_VERTEX,
                Entity::Edge(0) => KIND_EDGE,
                Entity::Face(0) => KIND_FACE,
                Entity::Cell => KIND_CELL,
                _ => continue,
            };
            modes[usize::from(entity_kind)].push(dof.order);
        }
        by_order.push(modes);
    }
    Ok(by_order)
}

struct Numbering {
    offsets: [Vec<u32>; 4],
    split_edges: bool,
}

impl Numbering {
    fn append_element(
        &self,
        plan: &[(u8, usize, usize)],
        ids: [&[u32]; 4],
        cell: usize,
        dofs: &mut Vec<u32>,
    ) -> Result<()> {
        for &(kind, local, count) in plan {
            let k = usize::from(kind);
            let global = if kind == KIND_CELL {
                cell
            } else {
                ids[k][local] as usize
            };
            let offsets = &self.offsets[k];
            let start = offsets[global];
            let end = offsets[global + 1];
            let first_edge = self.split_edges && kind == KIND_EDGE;
            if (end - start) as usize + usize::from(first_edge) != count {
                return Err(FemError::Numerical(format!(
                    "element {cell} disagrees on DOF count for entity kind {kind}, index {global}"
                )));
            }
            if first_edge {
                dofs.push(global as u32);
            }
            dofs.extend(start..end);
        }
        Ok(())
    }
}

fn append_modes(
    map: &mut DofMap,
    kind: u8,
    entity: usize,
    orders: &[u8],
    constrained: bool,
) -> Result<()> {
    if orders.len() > (NONE as usize).saturating_sub(map.dof_order.len()) {
        return Err(FemError::Refused(
            "global DOF count exceeds u32 indexing".into(),
        ));
    }
    map.dof_entity
        .extend(std::iter::repeat_n((kind, entity as u32), orders.len()));
    map.dof_order.extend_from_slice(orders);
    map.free
        .extend(std::iter::repeat_n(!constrained, orders.len()));
    Ok(())
}

fn number_entities(
    kind: SpaceKind,
    entity_orders: &[Vec<u8>; 4],
    constrained: &[Vec<bool>; 4],
    map: &mut DofMap,
) -> Result<Numbering> {
    let mode_orders = mode_orders(kind)?;
    let split_edges = kind.split_edges();
    let mut offsets: [Vec<u32>; 4] = Default::default();
    let fixed = |k: usize, entity: usize| constrained[k].get(entity).copied().unwrap_or(false);
    if split_edges {
        let k = usize::from(KIND_EDGE);
        for (edge, &order) in entity_orders[k].iter().enumerate() {
            append_modes(
                map,
                KIND_EDGE,
                edge,
                &mode_orders[usize::from(order)][k][..1],
                fixed(k, edge),
            )?;
        }
    }
    for entity_kind in ENTITY_KINDS {
        let k = usize::from(entity_kind);
        let skip = usize::from(split_edges && entity_kind == KIND_EDGE);
        let block = &mut offsets[k];
        block.reserve(entity_orders[k].len() + 1);
        for (entity, &order) in entity_orders[k].iter().enumerate() {
            block.push(map.dof_order.len() as u32);
            let orders = &mode_orders[usize::from(order)][k][skip..];
            append_modes(map, entity_kind, entity, orders, fixed(k, entity))?;
        }
        block.push(map.dof_order.len() as u32);
    }
    map.ndof = map.dof_order.len();
    Ok(Numbering {
        offsets,
        split_edges,
    })
}

// Include zero-length local blocks so every occurrence of a shared entity is
// checked against its global count, even when the basis contributes no modes.
fn element_plan(
    kind: SpaceKind,
    orders: &TetOrders,
    sizes: [usize; 4],
) -> Result<Vec<(u8, usize, usize)>> {
    let layout = kind.layout(orders)?;
    let mut remaining = layout.as_slice();
    let mut plan = Vec::new();
    for k in ENTITY_KINDS {
        for local in 0..sizes[usize::from(k)] {
            let entity = match k {
                KIND_VERTEX => Entity::Vertex(local as u8),
                KIND_EDGE => Entity::Edge(local as u8),
                KIND_FACE => Entity::Face(local as u8),
                _ => Entity::Cell,
            };
            let count = remaining
                .iter()
                .take_while(|dof| dof.entity == entity)
                .count();
            plan.push((k, local, count));
            remaining = &remaining[count..];
        }
    }
    if !remaining.is_empty() {
        return Err(FemError::Numerical(
            "local basis layout disagrees with entity blocks".into(),
        ));
    }
    Ok(plan)
}

fn build_map<'a>(
    kind: SpaceKind,
    elem_orders: Vec<TetOrders>,
    entity_orders: [Vec<u8>; 4],
    constrained: &[Vec<bool>; 4],
    connectivity: impl Fn(usize) -> [&'a [u32]; 4] + Sync,
) -> Result<DofMap> {
    let mut map = DofMap {
        elem_orders,
        ..DofMap::default()
    };
    let numbering = number_entities(kind, &entity_orders, constrained, &mut map)?;
    let chunks = par::map_chunks(map.elem_orders.len(), par::DEFAULT_CHUNK, |range| {
        let mut previous = None;
        let mut plan = Vec::new();
        let mut ptr = Vec::with_capacity(range.len());
        let mut dofs = Vec::new();
        for e in range {
            let ids = connectivity(e);
            let orders = &map.elem_orders[e];
            if previous != Some(orders) {
                let mut sizes = ids.map(<[u32]>::len);
                sizes[usize::from(KIND_CELL)] = 1;
                plan = element_plan(kind, orders, sizes)?;
                previous = Some(orders);
            }
            numbering.append_element(&plan, ids, e, &mut dofs)?;
            ptr.push(dofs.len());
        }
        Ok((ptr, dofs))
    });

    let mut chunks: Vec<_> = chunks.into_iter().collect::<Result<_>>()?;
    let total = chunks.iter().try_fold(0usize, |sum, (_, dofs)| {
        sum.checked_add(dofs.len())
            .ok_or_else(|| FemError::Refused("element DOF count overflow".into()))
    })?;
    map.elem_ptr.reserve(map.elem_orders.len() + 1);
    map.elem_ptr.push(0);
    map.elem_dofs.try_reserve_exact(total).map_err(|error| {
        FemError::Refused(format!("cannot allocate element DOF indices: {error}"))
    })?;
    for (ptr, dofs) in &mut chunks {
        let start = map.elem_dofs.len();
        map.elem_ptr.extend(ptr.iter().map(|offset| start + offset));
        map.elem_dofs.append(dofs);
    }
    Ok(map)
}
