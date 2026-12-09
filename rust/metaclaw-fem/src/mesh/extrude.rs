//! Layered tetrahedral extrusion of a planar triangular mesh.

use super::{
    TET_FACES, TRI_EDGES, TetMesh, TriMesh2,
    predicates::{orient2d, orient3d},
};
use crate::{FemError, Result, par};
use std::collections::{BTreeMap, BTreeSet};

/// Material or void assignment for a base region in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerRegion {
    /// Index into the solid region name table.
    Solid(u32),
    /// Index into the void name table.
    Void(u32),
}

/// A contiguous z interval with a fixed material assignment.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// Lower z coordinate.
    pub z0: f64,
    /// Upper z coordinate.
    pub z1: f64,
    /// Number of uniform subdivisions.
    pub divisions: u32,
    /// Assignments indexed by base region ID.
    pub regions: Vec<LayerRegion>,
}

/// Base mesh, layers and label tables for an extrusion.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtrudeSpec {
    /// Counter-clockwise planar mesh with labelled exterior edges.
    pub base: TriMesh2,
    /// Layers in increasing z order.
    pub layers: Vec<Layer>,
    /// Names indexed by solid region ID.
    pub region_names: Vec<String>,
    /// Names indexed by void ID.
    pub void_names: Vec<String>,
    /// Label for the lowest plane of the stack.
    pub bottom_name: String,
    /// Label for the highest plane of the stack.
    pub top_name: String,
}

#[derive(Default)]
struct BaseEdge {
    triangles: [Option<usize>; 2],
    label: Option<u32>,
}

const PRISM_TETS: [[usize; 4]; 3] = [[0, 1, 2, 5], [0, 1, 4, 5], [0, 3, 4, 5]];
const MAX_INDEXED: usize = u32::MAX as usize - 1;

fn base_edges(base: &TriMesh2) -> Result<BTreeMap<[u32; 2], BaseEdge>> {
    base.validate_basic()?;
    let mut edges = BTreeMap::<_, BaseEdge>::new();
    for (i, &triangle) in base.tris.iter().enumerate() {
        let [a, b, c] = triangle.map(|v| base.points[v as usize]);
        if orient2d(a, b, c) <= 0.0 {
            return Err(FemError::Invalid(format!(
                "extrusion base triangle {i} must be counter-clockwise"
            )));
        }
        for local in TRI_EDGES {
            let mut key = local.map(|v| triangle[v]);
            key.sort_unstable();
            let edge = edges.entry(key).or_default();
            let slot = edge
                .triangles
                .iter_mut()
                .find(|entry| entry.is_none())
                .ok_or_else(|| {
                    FemError::Invalid(format!(
                        "extrusion base edge {key:?} has more than two incident triangles"
                    ))
                })?;
            *slot = Some(i);
        }
    }
    for (&key, &label) in base.boundary_edges.iter().zip(&base.boundary_label) {
        let mut key = key;
        key.sort_unstable();
        if let Some(edge) = edges.get_mut(&key)
            && edge.label.replace(label).is_some_and(|old| old != label)
        {
            return Err(FemError::Invalid(format!(
                "extrusion base edge {key:?} has conflicting labels"
            )));
        }
    }
    for (key, edge) in &edges {
        if edge.triangles[1].is_none() && edge.label.is_none() {
            return Err(FemError::Invalid(format!(
                "extrusion exterior base edge {key:?} has no label"
            )));
        }
    }
    Ok(edges)
}

struct SolidLayer {
    triangles: Vec<(usize, u32)>,
    vertices: BTreeSet<u32>,
}

fn solid_layers(spec: &ExtrudeSpec) -> Result<(Vec<SolidLayer>, usize)> {
    if spec.layers.is_empty() {
        return Err(FemError::Invalid(
            "extrusion requires at least one layer".into(),
        ));
    }
    let mut solids = Vec::with_capacity(spec.layers.len());
    let mut total_tets = 0;
    for (i, layer) in spec.layers.iter().enumerate() {
        if !layer.z0.is_finite()
            || !layer.z1.is_finite()
            || layer.z0 >= layer.z1
            || layer.divisions == 0
        {
            return Err(FemError::Invalid(format!(
                "extrusion layer {i} requires finite increasing z bounds and a positive division count"
            )));
        }
        if i > 0 && spec.layers[i - 1].z1 != layer.z0 {
            return Err(FemError::Invalid(format!(
                "extrusion layer {i} is not contiguous with its predecessor"
            )));
        }
        if layer.regions.len() != spec.base.region_names.len()
            || layer.regions.iter().any(|&r| match r {
                LayerRegion::Solid(id) => id as usize >= spec.region_names.len(),
                LayerRegion::Void(id) => id as usize >= spec.void_names.len(),
            })
        {
            return Err(FemError::Invalid(format!(
                "extrusion layer {i} has an invalid region assignment"
            )));
        }
        let mut solid = SolidLayer {
            triangles: Vec::new(),
            vertices: BTreeSet::new(),
        };
        for (triangle, &base_region) in spec.base.tri_region.iter().enumerate() {
            if let LayerRegion::Solid(region) = layer.regions[base_region as usize] {
                solid.triangles.push((triangle, region));
                solid.vertices.extend(spec.base.tris[triangle]);
            }
        }
        if solid.triangles.len() > (MAX_INDEXED - total_tets) / 3 / layer.divisions as usize {
            return Err(FemError::Refused(
                "extrusion exceeds u32 tetrahedron indexing".into(),
            ));
        }
        total_tets += solid.triangles.len() * layer.divisions as usize * 3;
        solids.push(solid);
    }
    Ok((solids, total_tets))
}

struct Plane {
    first_id: u32,
    vertices: Vec<u32>,
}

impl Plane {
    fn id(&self, vertex: u32) -> u32 {
        let rank = self
            .vertices
            .binary_search(&vertex)
            .expect("solid prism vertex marked on plane");
        self.first_id + rank as u32
    }
}

fn add_plane(mesh: &mut TetMesh, base: &TriMesh2, z: f64, vertices: Vec<u32>) -> Result<Plane> {
    if vertices.len() > MAX_INDEXED - mesh.points.len() {
        return Err(FemError::Refused(
            "extrusion exceeds u32 point indexing".into(),
        ));
    }
    let first_id = mesh.points.len() as u32;
    mesh.points.extend(vertices.iter().map(|&v| {
        let [x, y] = base.points[v as usize];
        [x, y, z]
    }));
    Ok(Plane { first_id, vertices })
}

#[derive(Clone, Copy)]
enum Boundary {
    Fixed(u32),
    Interface(u32, u32),
}

struct SlabLabels {
    bottom: Option<Boundary>,
    top: Option<Boundary>,
    sides: [Option<Boundary>; 3],
}

impl SlabLabels {
    fn face(&self, [a, b, c]: [usize; 3]) -> Option<Boundary> {
        if a < 3 && b < 3 && c < 3 {
            return self.bottom;
        }
        if a >= 3 && b >= 3 && c >= 3 {
            return self.top;
        }
        let [a, b, c] = [a % 3, b % 3, c % 3];
        if a != b && b != c && a != c {
            return None;
        }
        // The side is opposite the one missing base vertex.
        self.sides[3 - a.min(b).min(c) - a.max(b).max(c)]
    }
}

fn between(
    current: (usize, u32),
    neighbor: Option<(usize, LayerRegion)>,
    edge_label: Option<u32>,
    void_offset: u32,
) -> Option<Boundary> {
    if let Some((_, LayerRegion::Void(id))) = neighbor {
        return Some(Boundary::Fixed(void_offset + id));
    }
    if let Some(id) = edge_label {
        return neighbor
            .is_none_or(|(triangle, _)| current.0 < triangle)
            .then_some(Boundary::Fixed(2 + id));
    }
    if let Some((triangle, LayerRegion::Solid(region))) = neighbor
        && current.0 < triangle
        && current.1 != region
    {
        return Some(Boundary::Interface(current.1, region));
    }
    None
}

/// Extrude the solid prisms into a conforming and deterministically ordered tetrahedral mesh.
pub fn extrude(spec: &ExtrudeSpec) -> Result<TetMesh> {
    let edges = base_edges(&spec.base)?;
    let (solids, total_tets) = solid_layers(spec)?;
    let fixed_count = 2_usize
        .saturating_add(spec.base.boundary_names.len())
        .saturating_add(spec.void_names.len());
    if fixed_count > MAX_INDEXED {
        return Err(FemError::Refused(
            "extrusion boundary labels exceed u32 indexing".into(),
        ));
    }
    let void_offset = (2 + spec.base.boundary_names.len()) as u32;
    let mut mesh = TetMesh {
        region_names: spec.region_names.clone(),
        boundary_names: vec![spec.bottom_name.clone(), spec.top_name.clone()],
        ..TetMesh::default()
    };
    mesh.boundary_names
        .extend_from_slice(&spec.base.boundary_names);
    mesh.boundary_names.extend_from_slice(&spec.void_names);
    if total_tets == 0 {
        return Ok(mesh);
    }

    let mut planes = Vec::new();
    // Entries retain their global layer and subdivision even when void layers are skipped.
    let mut slabs = Vec::new();
    for (layer_id, (layer, solid)) in spec.layers.iter().zip(&solids).enumerate() {
        if solid.triangles.is_empty() {
            continue;
        }
        let mut previous_z = layer.z0;
        let mut lower = if layer_id > 0 && !solids[layer_id - 1].triangles.is_empty() {
            planes.len() - 1
        } else {
            planes.push(add_plane(
                &mut mesh,
                &spec.base,
                layer.z0,
                solid.vertices.iter().copied().collect(),
            )?);
            planes.len() - 1
        };
        for s in 1..=layer.divisions {
            let end = s == layer.divisions;
            let z = if end {
                layer.z1
            } else {
                let z =
                    layer.z0 + (layer.z1 - layer.z0) * f64::from(s) / f64::from(layer.divisions);
                if z.is_finite() {
                    z
                } else {
                    let fraction = f64::from(s) / f64::from(layer.divisions);
                    layer.z0 * (1.0 - fraction) + layer.z1 * fraction
                }
            };
            if !z.is_finite() || z <= previous_z || (!end && z >= layer.z1) {
                return Err(FemError::Numerical(format!(
                    "extrusion layer {layer_id} has unrepresentable plane spacing"
                )));
            }
            let vertices = match solids.get(layer_id + 1).filter(|_| end) {
                Some(next) => solid.vertices.union(&next.vertices).copied().collect(),
                None => solid.vertices.iter().copied().collect(),
            };
            let upper = planes.len();
            planes.push(add_plane(&mut mesh, &spec.base, z, vertices)?);
            slabs.push((layer_id, s, lower, upper));
            lower = upper;
            previous_z = z;
        }
    }

    let chunks = par::map_chunks(slabs.len(), 1, |chunk| {
        let (layer_id, s, lower, upper) = slabs[chunk.start];
        let layer = &spec.layers[layer_id];
        let solid = &solids[layer_id];
        let mut tets = Vec::with_capacity(solid.triangles.len() * 3);
        let mut labels = Vec::new();
        for &(triangle, region) in &solid.triangles {
            let mut vertices = spec.base.tris[triangle];
            vertices.sort_unstable();
            let base_region = spec.base.tri_region[triangle] as usize;
            let lower_ids = vertices.map(|v| planes[lower].id(v));
            let upper_ids = vertices.map(|v| planes[upper].id(v));
            let ids = [
                lower_ids[0],
                lower_ids[1],
                lower_ids[2],
                upper_ids[0],
                upper_ids[1],
                upper_ids[2],
            ];
            let bottom = if s != 1 {
                None
            } else if layer_id == 0 {
                Some(Boundary::Fixed(0))
            } else {
                // The lower prism owns a solid-solid horizontal interface.
                match spec.layers[layer_id - 1].regions[base_region] {
                    LayerRegion::Void(id) => Some(Boundary::Fixed(void_offset + id)),
                    LayerRegion::Solid(_) => None,
                }
            };
            let top = if s != layer.divisions {
                None
            } else if let Some(next) = spec.layers.get(layer_id + 1) {
                match next.regions[base_region] {
                    LayerRegion::Void(id) => Some(Boundary::Fixed(void_offset + id)),
                    LayerRegion::Solid(other) if other != region => {
                        Some(Boundary::Interface(region, other))
                    }
                    LayerRegion::Solid(_) => None,
                }
            } else {
                Some(Boundary::Fixed(1))
            };
            let boundaries = SlabLabels {
                bottom,
                top,
                sides: TRI_EDGES.map(|edge| {
                    let edge = &edges[&edge.map(|v| vertices[v])];
                    let neighbor = edge
                        .triangles
                        .into_iter()
                        .flatten()
                        .find(|&other| other != triangle)
                        .map(|other| (other, layer.regions[spec.base.tri_region[other] as usize]));
                    between((triangle, region), neighbor, edge.label, void_offset)
                }),
            };
            for mut local in PRISM_TETS {
                let [a, b, c, d] = local.map(|v| mesh.points[ids[v] as usize]);
                if orient3d(a, b, c, d) <= 0.0 {
                    local.swap(2, 3);
                }
                let tet = local.map(|v| ids[v]);
                tets.push((tet, region));
                for face in TET_FACES {
                    if let Some(label) = boundaries.face(face.map(|v| local[v])) {
                        labels.push((face.map(|v| tet[v]), label));
                    }
                }
            }
        }
        (tets, labels)
    });

    let name = |r: u32| &spec.region_names[r as usize];
    let interface = |a, b| {
        let (a, b) = (name(a), name(b));
        format!("iface:{}|{}", a.min(b), a.max(b))
    };
    let mut interfaces = BTreeMap::new();
    for (_, labels) in &chunks {
        for &(_, label) in labels {
            if let Boundary::Interface(a, b) = label {
                interfaces.insert(interface(a, b), 0);
            }
        }
    }
    for (name, id) in &mut interfaces {
        *id = u32::try_from(mesh.boundary_names.len()).map_err(|_| {
            FemError::Refused("extrusion boundary labels exceed u32 indexing".into())
        })?;
        mesh.boundary_names.push(name.clone());
    }
    mesh.tets.reserve(total_tets);
    mesh.tet_region.reserve(total_tets);
    for (tets, labels) in chunks {
        for (tet, region) in tets {
            mesh.tets.push(tet);
            mesh.tet_region.push(region);
        }
        for (face, label) in labels {
            let id = match label {
                Boundary::Fixed(id) => id,
                Boundary::Interface(a, b) => interfaces[&interface(a, b)],
            };
            mesh.boundary_tris.push(face);
            mesh.boundary_label.push(id);
        }
    }
    Ok(mesh)
}
