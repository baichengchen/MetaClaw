//! Exact analytical planar lens geometry exports: the indexed column-union
//! solid, its edge topology, the STL encodings, the flat PEC backing record
//! and zone-plate pixel outlines.
//!
//! Port of python/metaclaw_solvers/lens/geometry.py (`indexed_mesh`,
//! `mesh_topology`, `_write_binary_stl`, the ASCII STL branch of
//! `export_geometry`, `pec_backing_record`, `pixel_outlines` and
//! `zone_plate_pattern`). Every evaluated cell column is kept: nothing is
//! decimated, welded by a tolerance or substituted. Vertices are shared by
//! exact local coordinates before the pose is applied; adjacent vertical
//! boundaries keep every height subdivision and interior walls are omitted.
//! The reflective dielectric keeps the original zero-thickness lossless PEC
//! backing assumption and the zone plate its zero-thickness PEC screen; ideal
//! phase sheets have no geometry here and remain nonfabricable.
use crate::{planar_geometry::lens_grid, planar_weights::transform_points};
use metaclaw_contracts::ApiError;
use serde_json::{Value, json};
use std::collections::HashMap;

type Result<T> = std::result::Result<T, ApiError>;

/// Largest binary geometry artifact (STL bytes or expanded indexed arrays).
pub const MAX_GEOMETRY_BYTES: usize = 64 * 1024 * 1024;
/// Largest face count whose binary STL fits [`MAX_GEOMETRY_BYTES`].
pub const MAX_STL_FACES: usize = (MAX_GEOMETRY_BYTES - 84) / 50;
/// Binary STL header text, padded with spaces to 80 bytes.
pub const STL_HEADER: &str =
    "MetaHz physical solid; world millimetres; geometry.npz holds exact SI float64";
/// ASCII STL solid name.
pub const STL_SOLID_NAME: &str = "evaluated_lens_world_millimetres";
/// The original ASCII STL is written in Python text mode, so its newline is
/// the platform `os.linesep`.
pub const STL_LINE_END: &str = if cfg!(windows) { "\r\n" } else { "\n" };
const MAX_AXIS: usize = 64;

/// Shared-vertex boundary of an exact column union in world metres.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexedMesh {
    /// World vertex positions in first-use order.
    pub vertices: Vec<[f64; 3]>,
    /// Outward-wound triangles indexing `vertices`.
    pub faces: Vec<[u32; 3]>,
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(message))
}

/// `(nx, ny, width, height)` of a lens cell grid.
pub(crate) fn cell_grid(lens: &Value) -> Result<(usize, usize, f64, f64)> {
    let message = "Physical solid needs finite positive cell extents and nonnegative heights";
    let shape = lens
        .get("grid_shape")
        .and_then(Value::as_array)
        .filter(|s| s.len() == 2)
        .ok_or_else(|| ApiError::invalid("lens.grid_shape must contain nx and ny"))?;
    let axis = |v: &Value| {
        v.as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| (1..=MAX_AXIS).contains(n))
    };
    let (Some(nx), Some(ny)) = (axis(&shape[0]), axis(&shape[1])) else {
        return invalid(message);
    };
    let size = lens
        .get("size_m")
        .and_then(Value::as_array)
        .filter(|s| s.len() == 2)
        .ok_or_else(|| ApiError::invalid("lens.size_m must contain width and height"))?;
    let (Some(width), Some(height)) = (size[0].as_f64(), size[1].as_f64()) else {
        return invalid(message);
    };
    if !width.is_finite() || !height.is_finite() || width.min(height) <= 0.0 {
        return invalid(message);
    }
    Ok((nx, ny, width, height))
}

/// One number per cell of `lens[key]`, in cell order.
pub(crate) fn cell_values(lens: &Value, key: &str, count: usize) -> Result<Vec<f64>> {
    let values = lens
        .get(key)
        .and_then(Value::as_array)
        .filter(|v| v.len() == count)
        .ok_or_else(|| ApiError::invalid(format!("lens.{key} must hold one number per cell")))?;
    values
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| ApiError::invalid(format!("lens.{key} must be numeric")))
        })
        .collect()
}

fn lens_id(lens: &Value) -> Result<&str> {
    lens.get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("lens.id must be a string"))
}

fn lens_transform(lens: &Value) -> Result<&Value> {
    lens.get("transform")
        .filter(|t| t.is_object())
        .ok_or_else(|| ApiError::invalid("lens must contain an explicit transform"))
}

/// Grid lines `i * extent / n - extent / 2`, the original operation order.
fn grid_lines(n: usize, extent: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| i as f64 * extent / n as f64 - extent / 2.0)
        .collect()
}

struct Solid {
    nx: usize,
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// Sorted distinct heights (with 0) of the cells touching each grid corner.
    levels: Vec<Vec<f64>>,
    vertices: Vec<[f64; 3]>,
    ids: HashMap<[u64; 3], u32>,
    faces: Vec<[u32; 3]>,
    face_cells: Option<Vec<u32>>,
    current_cell: u32,
    max_faces: usize,
}

impl Solid {
    fn index(&mut self, point: [f64; 3]) -> u32 {
        // Python tuple keys: equal floats (including -0.0 == 0.0) share a vertex
        // and the first-seen coordinates are retained.
        let key = point.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        if let Some(&index) = self.ids.get(&key) {
            return index;
        }
        let index = self.vertices.len() as u32;
        self.ids.insert(key, index);
        self.vertices.push(point);
        index
    }

    fn triangle(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Result<()> {
        if self.faces.len() >= self.max_faces {
            return invalid(
                "Physical solid exceeds the 64 MiB binary STL artifact limit; geometry was not decimated",
            );
        }
        let face = [self.index(a), self.index(b), self.index(c)];
        self.faces.push(face);
        if let Some(cells) = &mut self.face_cells {
            cells.push(self.current_cell);
        }
        Ok(())
    }

    /// One planar face given by grid corners `(ix, iy, z)`. Vertical edges are
    /// subdivided at every height of the cells sharing that corner and fanned
    /// from the face centre, so no T-junction or degenerate triangle arises.
    fn quad(&mut self, corners: [(usize, usize, f64); 4]) -> Result<()> {
        let points = corners.map(|(ix, iy, z)| [self.xs[ix], self.ys[iy], z]);
        let mut polygon = Vec::with_capacity(8);
        for k in 0..4 {
            let (start, end) = (corners[k], corners[(k + 1) % 4]);
            polygon.push(points[k]);
            if start.0 == end.0 && start.1 == end.1 && start.2 != end.2 {
                let (low, high) = (start.2.min(end.2), start.2.max(end.2));
                let mut between: Vec<f64> = self.levels[start.1 * (self.nx + 1) + start.0]
                    .iter()
                    .copied()
                    .filter(|z| low < *z && *z < high)
                    .collect();
                if end.2 < start.2 {
                    between.reverse();
                }
                polygon.extend(between.into_iter().map(|z| [points[k][0], points[k][1], z]));
            }
        }
        if polygon.len() == 4 {
            self.triangle(points[0], points[1], points[2])?;
            return self.triangle(points[0], points[2], points[3]);
        }
        // np.mean(axis=0) over four rows: sequential row sum, then / 4.
        let centre: [f64; 3] = std::array::from_fn(|i| {
            (((points[0][i] + points[1][i]) + points[2][i]) + points[3][i]) / 4.0
        });
        for i in 0..polygon.len() {
            self.triangle(centre, polygon[i], polygon[(i + 1) % polygon.len()])?;
        }
        Ok(())
    }
}

/// Shared-vertex boundary of the exact column union, in world metres (port of
/// `indexed_mesh`). Cells outside a circular footprint get zero height first.
/// A reflective lens is mirrored to local -z (toward the source) with reversed
/// winding so its faces stay outward. At most `max_faces` faces are produced;
/// beyond that the export fails instead of decimating.
pub fn indexed_mesh(lens: &Value, max_faces: usize) -> Result<IndexedMesh> {
    build_mesh(lens, max_faces, false).map(|(mesh, _)| mesh)
}

/// The same exact solid plus the originating y-major cell for every triangle.
/// This allows material/phase overlays without guessing ownership from posed
/// face centroids. Ordinary numerical exports do not allocate this extra list.
pub fn indexed_mesh_with_cells(lens: &Value, max_faces: usize) -> Result<(IndexedMesh, Vec<u32>)> {
    build_mesh(lens, max_faces, true)
}

fn build_mesh(lens: &Value, max_faces: usize, cells: bool) -> Result<(IndexedMesh, Vec<u32>)> {
    let (nx, ny, width, height) = cell_grid(lens)?;
    let mut h = cell_values(lens, "thickness_m", nx * ny)?;
    match lens.get("shape").and_then(Value::as_str) {
        Some("circle") => {
            for y in 0..ny {
                for x in 0..nx {
                    let ax = ((x as f64 + 0.5) / nx as f64 - 0.5) * 2.0;
                    let ay = ((y as f64 + 0.5) / ny as f64 - 0.5) * 2.0;
                    if ax * ax + ay * ay > 1.0 {
                        h[y * nx + x] = 0.0;
                    }
                }
            }
        }
        Some("rectangle") => {}
        _ => return invalid("lens.shape must be rectangle or circle"),
    }
    if h.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return invalid(
            "Physical solid needs finite positive cell extents and nonnegative heights",
        );
    }
    let mut levels = Vec::with_capacity((nx + 1) * (ny + 1));
    for iy in 0..=ny {
        for ix in 0..=nx {
            let mut set = vec![0.0];
            for y in [iy.wrapping_sub(1), iy] {
                for x in [ix.wrapping_sub(1), ix] {
                    if x < nx && y < ny {
                        let v = h[y * nx + x];
                        set.push(if v == 0.0 { 0.0 } else { v });
                    }
                }
            }
            set.sort_by(f64::total_cmp);
            set.dedup();
            levels.push(set);
        }
    }
    let mut solid = Solid {
        nx,
        xs: grid_lines(nx, width),
        ys: grid_lines(ny, height),
        levels,
        vertices: Vec::new(),
        ids: HashMap::new(),
        faces: Vec::new(),
        face_cells: cells.then(Vec::new),
        current_cell: 0,
        max_faces,
    };
    for y in 0..ny {
        for x in 0..nx {
            let z = h[y * nx + x];
            if z <= 0.0 {
                continue;
            }
            solid.current_cell = (y * nx + x) as u32;
            solid.quad([(x, y, z), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z)])?;
            solid.quad([
                (x, y + 1, 0.0),
                (x + 1, y + 1, 0.0),
                (x + 1, y, 0.0),
                (x, y, 0.0),
            ])?;
            let z0 = if x > 0 { h[y * nx + x - 1] } else { 0.0 };
            if z > z0 {
                solid.quad([(x, y, z0), (x, y, z), (x, y + 1, z), (x, y + 1, z0)])?;
            }
            let z0 = if x + 1 < nx { h[y * nx + x + 1] } else { 0.0 };
            if z > z0 {
                solid.quad([
                    (x + 1, y + 1, z0),
                    (x + 1, y + 1, z),
                    (x + 1, y, z),
                    (x + 1, y, z0),
                ])?;
            }
            let z0 = if y > 0 { h[(y - 1) * nx + x] } else { 0.0 };
            if z > z0 {
                solid.quad([(x + 1, y, z0), (x + 1, y, z), (x, y, z), (x, y, z0)])?;
            }
            let z0 = if y + 1 < ny { h[(y + 1) * nx + x] } else { 0.0 };
            if z > z0 {
                solid.quad([
                    (x, y + 1, z0),
                    (x, y + 1, z),
                    (x + 1, y + 1, z),
                    (x + 1, y + 1, z0),
                ])?;
            }
        }
    }
    let (mut local, mut faces) = (solid.vertices, solid.faces);
    if lens.get("interaction").and_then(Value::as_str) == Some("reflective") {
        // The dielectric extends from the flat PEC plane (local z = 0) toward
        // the source (local -z); mirroring keeps outward winding by reversal.
        for v in &mut local {
            v[2] *= -1.0;
        }
        for face in &mut faces {
            face.reverse();
        }
    }
    let vertices = transform_points(&local, lens_transform(lens)?)?;
    Ok((IndexedMesh { vertices, faces }, solid.face_cells.unwrap_or_default()))
}

/// Distinguishes open edges from exact diagonal contacts in a column union
/// (port of `mesh_topology`).
pub fn mesh_topology(faces: &[[u32; 3]]) -> Value {
    let mut edges: HashMap<(u32, u32), (u64, i64)> = HashMap::with_capacity(faces.len() * 2);
    for face in faces {
        for (a, b) in [(face[0], face[1]), (face[1], face[2]), (face[2], face[0])] {
            let entry = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += if a < b { 1 } else { -1 };
        }
    }
    json!({
        "boundary_edge_count": edges.values().filter(|e| e.0 == 1).count(),
        "edge_contact_count": edges.values().filter(|e| e.0 > 2).count(),
        "oriented_boundary_balanced": edges.values().all(|e| e.1 == 0),
        "closed_two_manifold_edges": edges.values().all(|e| e.0 == 2),
    })
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `np.cross` operation order.
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: [f64; 3]) -> f64 {
    ((a[0] * a[0] + a[1] * a[1]) + a[2] * a[2]).sqrt()
}

/// Face corners in world millimetres (`vertices_m[face] * 1000`).
fn face_mm(vertices: &[[f64; 3]], face: &[u32; 3]) -> Result<[[f64; 3]; 3]> {
    let mut out = [[0.0; 3]; 3];
    for (slot, &index) in out.iter_mut().zip(face) {
        let v = vertices
            .get(index as usize)
            .ok_or_else(|| ApiError::invalid("Face index outside the vertex table"))?;
        *slot = v.map(|c| c * 1000.0);
    }
    Ok(out)
}

/// Binary STL in world millimetres (port of `_write_binary_stl`). Returns the
/// bytes and the largest float32 coordinate rounding in metres. STL float32
/// millimetres are not the SI authority; geometry.npz holds exact float64.
pub fn binary_stl(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Result<(Vec<u8>, f64)> {
    if faces.len() > MAX_STL_FACES || 84 + 50 * faces.len() > MAX_GEOMETRY_BYTES {
        return invalid("Physical solid exceeds the 64 MiB STL artifact limit");
    }
    let mut out = Vec::with_capacity(84 + 50 * faces.len());
    out.extend(STL_HEADER.as_bytes());
    out.resize(80, b' ');
    out.extend((faces.len() as u32).to_le_bytes());
    let mut maximum = 0.0f64;
    for face in faces {
        let xyz = face_mm(vertices, face)?;
        let normal = cross(sub(xyz[1], xyz[0]), sub(xyz[2], xyz[0]));
        let length = norm(normal);
        if xyz.iter().flatten().any(|v| !v.is_finite()) || !length.is_finite() || length <= 0.0 {
            return invalid("Physical solid contains a nonfinite or degenerate triangle");
        }
        let rounded = xyz.map(|p| p.map(|c| c as f32));
        let back = rounded.map(|p| p.map(f64::from));
        let area = norm(cross(sub(back[1], back[0]), sub(back[2], back[0])));
        if !area.is_finite() || area <= 0.0 {
            return invalid(
                "STL float32 coordinates collapse a physical face; use the exact indexed SI geometry",
            );
        }
        for (p, q) in back.iter().zip(&xyz) {
            for (a, b) in p.iter().zip(q) {
                maximum = maximum.max((a - b).abs());
            }
        }
        for c in normal {
            out.extend(((c / length) as f32).to_le_bytes());
        }
        for p in rounded {
            for c in p {
                out.extend(c.to_le_bytes());
            }
        }
        out.extend(0u16.to_le_bytes());
    }
    Ok((out, maximum / 1000.0))
}

/// ASCII STL in world millimetres with `.12g` numbers (the original small-solid
/// branch of `export_geometry`). The original skipped zero-area facets; they
/// cannot arise from a valid column union, so one is refused here instead of
/// silently dropped.
pub fn ascii_stl(vertices: &[[f64; 3]], faces: &[[u32; 3]]) -> Result<Vec<u8>> {
    let nl = STL_LINE_END;
    let mut out = format!("solid {STL_SOLID_NAME}{nl}");
    for face in faces {
        let xyz = face_mm(vertices, face)?;
        let normal = cross(sub(xyz[1], xyz[0]), sub(xyz[2], xyz[0]));
        let length = norm(normal);
        if !length.is_finite() || length <= 0.0 {
            return invalid("Physical solid contains a nonfinite or degenerate triangle");
        }
        let normal = normal.map(|c| c / length);
        let line = |v: [f64; 3]| v.map(format_g12).join(" ");
        out.push_str(&format!(
            " facet normal {}{nl}  outer loop{nl}",
            line(normal)
        ));
        for p in xyz {
            out.push_str(&format!("   vertex {}{nl}", line(p)));
        }
        out.push_str(&format!("  endloop{nl} endfacet{nl}"));
        if out.len() > MAX_GEOMETRY_BYTES {
            return invalid("Physical solid exceeds the 64 MiB STL artifact limit");
        }
    }
    out.push_str(&format!("endsolid {STL_SOLID_NAME}{nl}"));
    Ok(out.into_bytes())
}

/// Flat PEC plane at the lens reference plane behind the dielectric; the
/// original zero-thickness lossless conductor assumption (port of
/// `pec_backing_record`).
pub fn pec_backing_record(lens: &Value) -> Result<Value> {
    let (nx, ny, width, height) = cell_grid(lens)?;
    let grid = lens_grid(lens, 1)?;
    let (Some(min_x), Some(max_x), Some(min_y), Some(max_y)) = (
        grid.cells.iter().map(|c| c % nx).min(),
        grid.cells.iter().map(|c| c % nx).max(),
        grid.cells.iter().map(|c| c / nx).min(),
        grid.cells.iter().map(|c| c / nx).max(),
    ) else {
        return invalid("A PEC backing needs at least one active cell");
    };
    let x0 = min_x as f64 * width / nx as f64 - width / 2.0;
    let x1 = (max_x + 1) as f64 * width / nx as f64 - width / 2.0;
    let y0 = min_y as f64 * height / ny as f64 - height / 2.0;
    let y1 = (max_y + 1) as f64 * height / ny as f64 - height / 2.0;
    let local = [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]];
    let world = transform_points(&local, lens_transform(lens)?)?;
    let mut unique = grid.cells.clone();
    unique.sort_unstable();
    unique.dedup();
    Ok(json!({
        "lens_id": lens_id(lens)?,
        "plane": "lens local z = 0 (flat)",
        "material": "PEC (lossless perfect electric conductor assumption)",
        "thickness_m": 0.0,
        "thickness_assumption": "zero-thickness conductor; finite conductivity and plate thickness are not modeled",
        "dielectric_side": "lens local -z (toward the source)",
        "footprint_local_m": local.iter().map(|p| [p[0], p[1]]).collect::<Vec<_>>(),
        "footprint_world_m": world,
        "footprint_note": "bounding rectangle of the active cell union; a circular footprint is the union of its active cells",
        "active_cells": unique.len(),
    }))
}

/// Insertion-ordered start-corner -> end-corner edge lists (Python dict order).
struct EdgeMap {
    keys: Vec<[i64; 2]>,
    targets: Vec<Vec<[i64; 2]>>,
    alive: Vec<bool>,
    slots: HashMap<[i64; 2], usize>,
    live: usize,
}

impl EdgeMap {
    fn add(&mut self, a: [i64; 2], b: [i64; 2]) {
        let slot = match self.slots.get(&a) {
            Some(&slot) => slot,
            None => {
                self.keys.push(a);
                self.targets.push(Vec::new());
                self.alive.push(true);
                self.slots.insert(a, self.keys.len() - 1);
                self.live += 1;
                self.keys.len() - 1
            }
        };
        self.targets[slot].push(b);
    }
}

/// Closed boundary loops of an opaque pixel union in grid-corner coordinates
/// (port of `pixel_outlines`; `opaque` is row-major `ny x nx`). Loops keep the
/// opaque region on their left: outer boundaries run counter-clockwise and
/// holes clockwise. Diagonally touching pixels stay in separate loops (a left
/// turn is preferred at shared corners).
pub fn pixel_outlines(opaque: &[bool], nx: usize, ny: usize) -> Result<Vec<Vec<[i64; 2]>>> {
    if nx == 0 || ny == 0 || nx > MAX_AXIS || ny > MAX_AXIS || opaque.len() != nx * ny {
        return invalid("Opaque pixel mask must match a 1..64 cell grid");
    }
    let at = |x: usize, y: usize| opaque[y * nx + x];
    let mut edges = EdgeMap {
        keys: Vec::new(),
        targets: Vec::new(),
        alive: Vec::new(),
        slots: HashMap::new(),
        live: 0,
    };
    for y in 0..ny {
        for x in 0..nx {
            if !at(x, y) {
                continue;
            }
            let (xi, yi) = (x as i64, y as i64);
            if y == 0 || !at(x, y - 1) {
                edges.add([xi, yi], [xi + 1, yi]);
            }
            if x == nx - 1 || !at(x + 1, y) {
                edges.add([xi + 1, yi], [xi + 1, yi + 1]);
            }
            if y == ny - 1 || !at(x, y + 1) {
                edges.add([xi + 1, yi + 1], [xi, yi + 1]);
            }
            if x == 0 || !at(x - 1, y) {
                edges.add([xi, yi + 1], [xi, yi]);
            }
        }
    }
    let limit = 4 * nx * ny + 4;
    let mut loops = Vec::new();
    let mut first = 0;
    while edges.live > 0 {
        while !edges.alive[first] {
            first += 1;
        }
        let start = edges.keys[first];
        let (mut path, mut current, mut incoming) = (vec![start], start, None::<[i64; 2]>);
        loop {
            let slot = edges
                .slots
                .get(&current)
                .copied()
                .filter(|s| edges.alive[*s])
                .ok_or_else(|| ApiError::invalid("Opaque pixel boundary is not closed"))?;
            let options = &mut edges.targets[slot];
            let following = match incoming {
                Some(previous) if options.len() != 1 => {
                    let turn_in = [current[0] - previous[0], current[1] - previous[1]];
                    let cross = |o: &[i64; 2]| {
                        turn_in[0] * (o[1] - current[1]) - turn_in[1] * (o[0] - current[0])
                    };
                    let mut best = 0;
                    for k in 1..options.len() {
                        if cross(&options[k]) > cross(&options[best]) {
                            best = k;
                        }
                    }
                    options.remove(best)
                }
                _ => options.remove(0),
            };
            if options.is_empty() {
                edges.alive[slot] = false;
                edges.live -= 1;
            }
            incoming = Some(current);
            current = following;
            if current == start {
                break;
            }
            path.push(current);
            if path.len() > limit {
                return invalid("Opaque pixel boundary is not closed");
            }
        }
        loops.push(path);
    }
    Ok(loops)
}

/// Binary zone-plate mask (1 open, 0 opaque) in cell order.
pub(crate) fn binary_mask(lens: &Value, count: usize) -> Result<Vec<u8>> {
    cell_values(lens, "mask", count)?
        .into_iter()
        .map(|m| match m {
            0.0 => Ok(0),
            1.0 => Ok(1),
            _ => invalid("Zone-plate mask must be binary"),
        })
        .collect()
}

/// Thin-screen zone-plate pixel pattern with opaque outlines in lens-local and
/// world metres (port of `zone_plate_pattern`). No solid is claimed.
pub fn zone_plate_pattern(lens: &Value, run_id: &str, candidate_id: &str) -> Result<Value> {
    let (nx, ny, width, height) = cell_grid(lens)?;
    let grid = lens_grid(lens, 1)?;
    let mut active = vec![false; nx * ny];
    for &cell in &grid.cells {
        active[cell] = true;
    }
    let mask = binary_mask(lens, nx * ny)?;
    let opaque: Vec<bool> = (0..nx * ny).map(|i| mask[i] == 0 && active[i]).collect();
    let id = lens_id(lens)?;
    let transform = lens_transform(lens)?;
    let mut polylines = Vec::new();
    for (index, path) in pixel_outlines(&opaque, nx, ny)?.into_iter().enumerate() {
        let local: Vec<[f64; 2]> = path
            .iter()
            .map(|&[ix, iy]| {
                [
                    ix as f64 * width / nx as f64 - width / 2.0,
                    iy as f64 * height / ny as f64 - height / 2.0,
                ]
            })
            .collect();
        let mut sum = 0.0;
        for k in 0..local.len() {
            let (a, b) = (local[k], local[(k + 1) % local.len()]);
            sum += a[0] * b[1] - b[0] * a[1];
        }
        let area = 0.5 * sum;
        let planar: Vec<[f64; 3]> = local.iter().map(|p| [p[0], p[1], 0.0]).collect();
        let world = transform_points(&planar, transform)?;
        polylines.push(json!({
            "id": format!("{id}-outline-{index}"),
            "closed": true,
            "orientation": if area > 0.0 { "ccw_outer_opaque_boundary" } else { "cw_hole_open_inside_opaque" },
            "vertex_count": local.len(),
            "vertices_local_m": local,
            "vertices_world_m": world,
        }));
    }
    Ok(json!({
        "schema": "metahz.lens-zone-plate-pattern/v1", "run_id": run_id, "candidate_id": candidate_id,
        "lens_id": id, "family": "metal_zone_plate", "interaction": lens["interaction"],
        "approximation": "thin-screen binary amplitude mask (Kirchhoff): zero-thickness PEC pixels opaque, open pixels t = 1; pixelated Fresnel zones from the actual incident phase and target at the reference frequency",
        "units": "m", "local_frame": "lens local XY at z = 0; world = rotation(Rx,Ry,Rz) local + position", "world_transform": transform,
        "grid_shape": lens["grid_shape"], "size_m": lens["size_m"], "cell_pitch_m": [width / nx as f64, height / ny as f64],
        "mask_row_major": mask, "mask_convention": "1 open, 0 opaque PEC; inactive cells outside a circular footprint are open (bypass)",
        "open_cells": (0..nx * ny).filter(|&i| mask[i] == 1 && active[i]).count(),
        "opaque_cells": opaque.iter().filter(|o| **o).count(),
        "polylines": polylines,
        "note": "Polylines outline opaque pixel unions; no solid/STL is claimed for a zero-thickness screen.",
    }))
}

fn digits_and_exponent(text: &str) -> (bool, String, i32) {
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    let (negative, mantissa) = match mantissa.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, mantissa),
    };
    let digits = mantissa.chars().filter(|c| *c != '.').collect();
    (negative, digits, exponent.parse().unwrap_or(0))
}

fn trim_fraction(mut text: String) -> String {
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    text
}

fn exponent_suffix(exponent: i32) -> String {
    format!(
        "e{}{:02}",
        if exponent < 0 { '-' } else { '+' },
        exponent.abs()
    )
}

/// Python `repr(float)` (and `str` of a NumPy float64): shortest round-trip
/// digits, positional for decimal exponents -4..16, otherwise `1.5e-05`.
pub fn py_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    let (negative, digits, exponent) = digits_and_exponent(&format!("{value:e}"));
    let sign = if negative { "-" } else { "" };
    let point = exponent + 1;
    if point <= -4 || point > 16 {
        let fraction = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        return format!(
            "{sign}{}{fraction}{}",
            &digits[..1],
            exponent_suffix(exponent)
        );
    }
    if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
    } else if (point as usize) < digits.len() {
        let point = point as usize;
        format!("{sign}{}.{}", &digits[..point], &digits[point..])
    } else {
        format!(
            "{sign}{digits}{}.0",
            "0".repeat(point as usize - digits.len())
        )
    }
}

/// Python `f"{value:.12g}"`.
pub fn format_g12(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    let (negative, digits, exponent) = digits_and_exponent(&format!("{value:.11e}"));
    let sign = if negative { "-" } else { "" };
    let body = if !(-4..12).contains(&exponent) {
        format!(
            "{}{}",
            trim_fraction(format!("{}.{}", &digits[..1], &digits[1..])),
            exponent_suffix(exponent)
        )
    } else if exponent >= 0 {
        let point = exponent as usize + 1;
        trim_fraction(format!("{}.{}", &digits[..point], &digits[point..]))
    } else {
        trim_fraction(format!(
            "0.{}{digits}",
            "0".repeat((-exponent - 1) as usize)
        ))
    };
    format!("{sign}{body}")
}
