//! Structured tetrahedral meshes on rectilinear grids.

use super::{TET_FACES, TetMesh, predicates::orient3d};
use crate::{FemError, Point3, Result, par};
use std::collections::{BTreeMap, BTreeSet};

/// An axis-aligned region with endpoints on the grid.
#[derive(Clone, Debug, PartialEq)]
pub struct BoxRegion {
    /// Lower corner.
    pub min: Point3,
    /// Upper corner.
    pub max: Point3,
    /// Index into the region name table.
    pub region: u32,
}

/// Grid, material regions and outer labels for a structured mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuredSpec {
    /// Strictly increasing x grid lines.
    pub x: Vec<f64>,
    /// Strictly increasing y grid lines.
    pub y: Vec<f64>,
    /// Strictly increasing z grid lines.
    pub z: Vec<f64>,
    /// Region of cells outside all boxes.
    pub background_region: u32,
    /// Region overrides in order of increasing priority.
    pub boxes: Vec<BoxRegion>,
    /// Names indexed by region ID.
    pub region_names: Vec<String>,
    /// Region IDs whose cells are omitted.
    pub void_regions: Vec<u32>,
    /// Boundary names in xmin, xmax, ymin, ymax, zmin, zmax order.
    pub outer_names: [String; 6],
}

/// Grid lines on [a, b] with target size h(x) = min(h_max, min_i (h_i + grading * |x - x_i|)).
pub fn graded_axis(
    a: f64,
    b: f64,
    h_max: f64,
    refine: &[(f64, f64)],
    grading: f64,
) -> Result<Vec<f64>> {
    if ![a, b, h_max, grading].iter().all(|x| x.is_finite())
        || a >= b
        || h_max <= 0.0
        || grading <= 0.0
        || refine
            .iter()
            .any(|&(x, h)| !x.is_finite() || !h.is_finite() || x < a || x > b || h <= 0.0)
    {
        return Err(FemError::Invalid(
            "invalid graded-axis interval, step, grading or refinement".into(),
        ));
    }

    let mut breaks: Vec<_> = refine.iter().map(|&(x, _)| x).collect();
    breaks.extend([a, b]);
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    breaks[0] = a;
    let last = breaks.len() - 1;
    breaks[last] = b;
    let mut lines = vec![a];
    let mut steps = Vec::new();
    for interval in breaks.windows(2) {
        let [start, end] = [interval[0], interval[1]];
        steps.clear();
        let mut x = start;
        let mut sum = 0.0;
        loop {
            let h = refine.iter().fold(h_max, |limit, &(location, size)| {
                limit.min(size + grading * (x - location).abs())
            });
            let next = x + h;
            if next <= x {
                return Err(FemError::Numerical(
                    "graded-axis step cannot advance".into(),
                ));
            }
            sum += h;
            steps.push(h);
            if next >= end {
                break;
            }
            x = next;
        }
        let scale = (end - start) / sum;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FemError::Numerical(
                "graded-axis step scaling is not representable".into(),
            ));
        }
        let mut offset = 0.0;
        for &h in &steps[..steps.len() - 1] {
            offset += h;
            let line = start + offset * scale;
            if line <= lines[lines.len() - 1] || line >= end {
                return Err(FemError::Numerical(
                    "scaled graded-axis lines are not strictly increasing".into(),
                ));
            }
            lines.push(line);
        }
        lines.push(end);
    }
    Ok(lines)
}

#[derive(Clone, Copy)]
enum Boundary {
    Outer(usize),
    Interface(u32, u32),
    Wall(u32),
}

const PERMUTATIONS: [[usize; 2]; 6] = [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]];
const MAX_INDEXED: usize = u32::MAX as usize - 1;

fn index(xyz: [usize; 3], shape: [usize; 3]) -> usize {
    (xyz[2] * shape[1] + xyz[1]) * shape[0] + xyz[0]
}

fn corner(cell: [usize; 3], bits: usize) -> [usize; 3] {
    std::array::from_fn(|axis| cell[axis] + ((bits >> axis) & 1))
}

fn grid_storage<T: Clone>(shape: [usize; 3], value: T) -> Result<Vec<T>> {
    let count = shape
        .into_iter()
        .try_fold(1_usize, usize::checked_mul)
        .ok_or_else(|| FemError::Refused("structured grid size overflows usize".into()))?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| {
        FemError::Refused("structured grid storage exceeds available capacity".into())
    })?;
    values.resize(count, value);
    Ok(values)
}

fn line_index(axis: &[f64], bound: f64) -> Result<usize> {
    axis.binary_search_by(|line| line.partial_cmp(&bound).unwrap_or(std::cmp::Ordering::Less))
        .map_err(|_| FemError::Invalid("structured box bound is not on a grid line".into()))
}

fn cell_boundaries(
    cell: [usize; 3],
    shape: [usize; 3],
    regions: &[u32],
    voids: &BTreeSet<u32>,
) -> [Option<Boundary>; 6] {
    let current = index(cell, shape);
    std::array::from_fn(|side| {
        let axis = side / 2;
        let mut neighbor = cell;
        let coordinate = cell[axis];
        neighbor[axis] = if side % 2 == 0 {
            match coordinate.checked_sub(1) {
                Some(lower) => lower,
                None => return Some(Boundary::Outer(side)),
            }
        } else if coordinate + 1 == shape[axis] {
            return Some(Boundary::Outer(side));
        } else {
            coordinate + 1
        };
        let other = index(neighbor, shape);
        if voids.contains(&regions[other]) {
            Some(Boundary::Wall(regions[other]))
        } else if current < other && regions[current] != regions[other] {
            Some(Boundary::Interface(regions[current], regions[other]))
        } else {
            None
        }
    })
}

/// Generate a conforming Kuhn tetrahedral mesh of the solid grid cells.
pub fn structured_tet_mesh(spec: &StructuredSpec) -> Result<TetMesh> {
    let axes = [&spec.x, &spec.y, &spec.z];
    if axes.iter().any(|axis| {
        axis.len() < 2
            || axis.iter().any(|x| !x.is_finite())
            || axis.windows(2).any(|w| w[0] >= w[1])
    }) {
        return Err(FemError::Invalid(
            "structured axes require at least two finite, strictly increasing grid lines".into(),
        ));
    }
    let valid_region = |region: u32| (region as usize) < spec.region_names.len();
    if !valid_region(spec.background_region) || spec.void_regions.iter().any(|&r| !valid_region(r))
    {
        return Err(FemError::Invalid(
            "structured background or void region index out of range".into(),
        ));
    }
    let mut boxes = Vec::with_capacity(spec.boxes.len());
    for region in &spec.boxes {
        if !valid_region(region.region) {
            return Err(FemError::Invalid(
                "structured box region index out of range".into(),
            ));
        }
        let mut bounds = [0..0, 0..0, 0..0];
        for (axis, lines) in axes.iter().enumerate() {
            let lower = line_index(lines, region.min[axis])?;
            let upper = line_index(lines, region.max[axis])?;
            if lower >= upper {
                return Err(FemError::Invalid(
                    "structured box minimum must precede its maximum".into(),
                ));
            }
            bounds[axis] = lower..upper;
        }
        boxes.push((bounds, region.region));
    }

    let grid_shape = axes.map(Vec::len);
    let cell_shape = grid_shape.map(|len| len - 1);
    let [nx, ny, nz] = cell_shape;
    let voids: BTreeSet<_> = spec.void_regions.iter().copied().collect();
    let mut regions = grid_storage(cell_shape, spec.background_region)?;
    // With grid-aligned bounds a cell centre is inside exactly when the
    // cell is in these index ranges, including for adjacent floating-point lines.
    for ([x, y, z], region) in boxes {
        for k in z {
            for j in y.clone() {
                let start = index([0, j, k], cell_shape);
                regions[start + x.start..start + x.end].fill(region);
            }
        }
    }
    let solids = regions.iter().filter(|r| !voids.contains(r)).count();
    if solids == 0 {
        return Err(FemError::Geometry(
            "structured grid has no solid cells".into(),
        ));
    }
    if solids > MAX_INDEXED / 6 {
        return Err(FemError::Refused(
            "structured grid exceeds u32 tetrahedron indexing".into(),
        ));
    }

    let mut point_ids = grid_storage(grid_shape, u32::MAX)?;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let cell = [i, j, k];
                if !voids.contains(&regions[index(cell, cell_shape)]) {
                    for bits in 0..8 {
                        point_ids[index(corner(cell, bits), grid_shape)] = 0;
                    }
                }
            }
        }
    }
    let mut mesh = TetMesh {
        region_names: spec.region_names.clone(),
        boundary_names: spec.outer_names.to_vec(),
        ..TetMesh::default()
    };
    for (linear, id) in point_ids.iter_mut().enumerate().filter(|(_, id)| **id == 0) {
        if mesh.points.len() == MAX_INDEXED {
            return Err(FemError::Refused(
                "structured grid exceeds u32 point indexing".into(),
            ));
        }
        *id = mesh.points.len() as u32;
        let [gx, gy, _] = grid_shape;
        mesh.points.push([
            spec.x[linear % gx],
            spec.y[linear / gx % gy],
            spec.z[linear / gx / gy],
        ]);
    }

    let slabs = par::map_chunks(nz, 1, |slab| {
        let k = slab.start;
        let mut tets = Vec::new();
        let mut tet_regions = Vec::new();
        let mut labels = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let cell = [i, j, k];
                let region = regions[index(cell, cell_shape)];
                if voids.contains(&region) {
                    continue;
                }
                let boundaries = cell_boundaries(cell, cell_shape, &regions, &voids);
                let ids: [u32; 8] =
                    std::array::from_fn(|bits| point_ids[index(corner(cell, bits), grid_shape)]);
                for [a, b] in PERMUTATIONS {
                    let mut bits = [0, 1 << a, (1 << a) | (1 << b), 7];
                    let [p, q, r, s] = bits.map(|v| mesh.points[ids[v] as usize]);
                    if orient3d(p, q, r, s) <= 0.0 {
                        bits.swap(2, 3);
                    }
                    let tet = bits.map(|v| ids[v]);
                    tets.push(tet);
                    tet_regions.push(region);
                    for face in TET_FACES {
                        let [u, v, w] = face.map(|local| bits[local]);
                        for (side, label) in boundaries.iter().enumerate() {
                            let mask = 1 << (side / 2);
                            let value = if side % 2 == 0 { u | v | w } else { u & v & w };
                            if let Some(label) = label
                                && (value & mask != 0) == (side % 2 != 0)
                            {
                                labels.push((face.map(|local| tet[local]), *label));
                            }
                        }
                    }
                }
            }
        }
        (tets, tet_regions, labels)
    });

    let mut interfaces = BTreeMap::new();
    let mut walls = BTreeMap::new();
    let name = |r: u32| &spec.region_names[r as usize];
    let interface = |a, b| {
        let (a, b) = (name(a), name(b));
        format!("iface:{}|{}", a.min(b), a.max(b))
    };
    for (_, _, labels) in &slabs {
        for &(_, label) in labels {
            match label {
                Boundary::Interface(a, b) => {
                    interfaces.insert(interface(a, b), 0);
                }
                Boundary::Wall(r) => {
                    walls.insert(format!("wall:{}", name(r)), 0);
                }
                Boundary::Outer(_) => {}
            }
        }
    }
    for (name, id) in interfaces.iter_mut().chain(&mut walls) {
        *id = u32::try_from(mesh.boundary_names.len()).map_err(|_| {
            FemError::Refused("structured boundary labels exceed u32 indexing".into())
        })?;
        mesh.boundary_names.push(name.clone());
    }
    mesh.tets.reserve(solids * 6);
    mesh.tet_region.reserve(solids * 6);
    for (tets, regions, labels) in slabs {
        mesh.tets.extend(tets);
        mesh.tet_region.extend(regions);
        for (triangle, label) in labels {
            let id = match label {
                Boundary::Outer(side) => side as u32,
                Boundary::Interface(a, b) => interfaces[&interface(a, b)],
                Boundary::Wall(r) => walls[&format!("wall:{}", name(r))],
            };
            mesh.boundary_tris.push(triangle);
            mesh.boundary_label.push(id);
        }
    }
    Ok(mesh)
}
