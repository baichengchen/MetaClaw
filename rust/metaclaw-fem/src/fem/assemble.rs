//! Deterministic symbolic and numeric finite-element assembly.

use std::ops::Range;

use super::hcurl_tet::{hcurl_tet_eval, hcurl_tet_layout};
use super::quadrature::tri_rule;
use super::tables::{TableCache, permutation_class};
use super::{
    DofMap, ElementKernel, ElementVectorKernel, Entity, FaceKernel, FaceVectorKernel, HCurlFamily,
    TetAffine, TetOrders,
};
use crate::mesh::{TET_EDGES, TET_FACES, TetMesh, Topology};
use crate::sparse::Csr;
use crate::sparse::pattern::{Pattern, color_elements, element_pattern};
use crate::{C64, FemError, NONE, Result, par};

const SYMBOLIC_CHUNK: usize = 256;
const NUMERIC_CHUNK: usize = 64;

/// Symbolic matrix assembly data for one element DOF map.
pub struct AssemblyPlan {
    /// Union of element blocks in canonical CSR form.
    pub pattern: Pattern,
    /// Deterministic greedy colours. Elements within a colour share no DOFs.
    pub colors: Vec<Vec<u32>>,
    /// CSR positions of element blocks, row-major within each block.
    pub positions: Vec<usize>,
    /// Offsets into `positions` for each element and the end sentinel.
    pub position_ptr: Vec<usize>,
}

impl AssemblyPlan {
    fn block(&self, e: usize) -> &[usize] {
        &self.positions[self.position_ptr[e]..self.position_ptr[e + 1]]
    }
}

fn check_offsets(ptr: &[usize], len: usize, name: &str) -> Result<()> {
    if ptr.first() != Some(&0) || ptr.last() != Some(&len) || ptr.windows(2).any(|p| p[0] > p[1]) {
        return Err(FemError::Invalid(format!("invalid {name} offsets")));
    }
    Ok(())
}

fn check_map_lengths(map: &DofMap) -> Result<()> {
    check_offsets(&map.elem_ptr, map.elem_dofs.len(), "element DOF")?;
    if map.elem_orders.len() != map.elem_ptr.len() - 1
        || map.dof_entity.len() != map.ndof
        || map.dof_order.len() != map.ndof
        || map.free.len() != map.ndof
    {
        return Err(FemError::Invalid("inconsistent DOF map lengths".into()));
    }
    Ok(())
}

fn element_dofs(map: &DofMap, e: usize) -> &[u32] {
    &map.elem_dofs[map.elem_ptr[e]..map.elem_ptr[e + 1]]
}

fn check_map(map: &DofMap) -> Result<()> {
    check_map_lengths(map)?;
    let mut seen = vec![0; map.ndof];
    for e in 0..map.elem_orders.len() {
        for &dof in element_dofs(map, e) {
            let stamp = seen.get_mut(dof as usize).ok_or_else(|| {
                FemError::Invalid(format!("element {e} DOF {dof} is out of range"))
            })?;
            if *stamp == e + 1 {
                return Err(FemError::Invalid(format!("element {e} repeats DOF {dof}")));
            }
            *stamp = e + 1;
        }
    }
    Ok(())
}

fn zero_buffer<T: Clone + Default>(len: usize, name: &str) -> Result<Vec<T>> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|error| {
        FemError::Refused(format!("cannot allocate {len} {name} entries: {error}"))
    })?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

fn fill_positions(
    map: &DofMap,
    pattern: &Pattern,
    elements: Range<usize>,
    positions: &mut [usize],
) -> Result<()> {
    let mut slots = positions.iter_mut();
    for e in elements {
        let dofs = element_dofs(map, e);
        for &i in dofs {
            for &j in dofs {
                let position = pattern.position(i, j).ok_or_else(|| {
                    FemError::Invalid(format!("CSR entry ({i}, {j}) missing for element {e}"))
                })?;
                if let Some(slot) = slots.next() {
                    *slot = position;
                }
            }
        }
    }
    debug_assert!(slots.next().is_none());
    Ok(())
}

/// Build the CSR pattern, element colours and local scatter positions.
pub fn color_and_pattern(map: &DofMap) -> Result<AssemblyPlan> {
    check_map_lengths(map)?;
    let pattern = element_pattern(map.ndof, &map.elem_ptr, &map.elem_dofs)?;
    let colors = color_elements(map.ndof, &map.elem_ptr, &map.elem_dofs)?;
    let nelements = map.elem_orders.len();
    let mut position_ptr = Vec::with_capacity(map.elem_ptr.len());
    position_ptr.push(0_usize);
    let mut total = 0_usize;
    for ptr in map.elem_ptr.windows(2) {
        let n = ptr[1] - ptr[0];
        total = n
            .checked_mul(n)
            .and_then(|size| total.checked_add(size))
            .ok_or_else(|| {
                FemError::Refused("element block positions exceed usize capacity".into())
            })?;
        position_ptr.push(total);
    }
    let mut positions = zero_buffer(total, "element block position")?;
    // Give each fixed element chunk a disjoint slice of the final position array.
    let mut chunks = Vec::with_capacity(nelements.div_ceil(SYMBOLIC_CHUNK));
    let mut remaining = positions.as_mut_slice();
    for start in (0..nelements).step_by(SYMBOLIC_CHUNK) {
        let end = (start + SYMBOLIC_CHUNK).min(nelements);
        let (chunk, tail) = remaining.split_at_mut(position_ptr[end] - position_ptr[start]);
        chunks.push((start..end, chunk, Ok(())));
        remaining = tail;
    }
    par::for_each_mut(&mut chunks, 1, |_, chunk| {
        let (elements, positions, status) = &mut chunk[0];
        *status = fill_positions(map, &pattern, elements.clone(), positions);
    });
    for (_, _, status) in chunks {
        status?;
    }
    Ok(AssemblyPlan {
        pattern,
        colors,
        positions,
        position_ptr,
    })
}

fn check_plan(plan: &AssemblyPlan, map: &DofMap) -> Result<()> {
    let pattern = &plan.pattern;
    if pattern.nrows != map.ndof
        || pattern.indptr.len().checked_sub(1) != Some(map.ndof)
        || plan.position_ptr.len() != map.elem_ptr.len()
    {
        return Err(FemError::Invalid(
            "assembly plan and DOF map dimensions differ".into(),
        ));
    }
    check_offsets(&pattern.indptr, pattern.nnz(), "assembly CSR row")?;
    check_offsets(&plan.position_ptr, plan.positions.len(), "element position")?;
    let mut colored = vec![false; map.elem_orders.len()];
    let mut last_color = vec![0; map.ndof];
    for (color, elements) in plan.colors.iter().enumerate() {
        for &e in elements {
            let e = e as usize;
            let marked = colored.get_mut(e).ok_or_else(|| {
                FemError::Invalid(format!("colour {color} contains out-of-range element {e}"))
            })?;
            if *marked {
                return Err(FemError::Invalid(format!(
                    "element {e} appears more than once in colours"
                )));
            }
            *marked = true;
            for &dof in element_dofs(map, e) {
                let stamp = &mut last_color[dof as usize];
                if *stamp == color + 1 {
                    return Err(FemError::Invalid(format!(
                        "colour {color} repeats DOF {dof}"
                    )));
                }
                *stamp = color + 1;
            }
        }
    }
    if let Some(e) = colored.iter().position(|&present| !present) {
        return Err(FemError::Invalid(format!(
            "element {e} missing from colours"
        )));
    }
    for status in par::map_chunks(map.ndof, SYMBOLIC_CHUNK, |rows| {
        for row in rows {
            let cols = &pattern.indices[pattern.indptr[row]..pattern.indptr[row + 1]];
            if cols.last().is_some_and(|&c| c as usize >= map.ndof)
                || cols.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(FemError::Invalid(format!("invalid assembly CSR row {row}")));
            }
        }
        Ok(())
    }) {
        status?;
    }
    for status in par::map_chunks(map.elem_orders.len(), SYMBOLIC_CHUNK, |elements| {
        for e in elements {
            let dofs = element_dofs(map, e);
            let positions = plan.block(e);
            let n = dofs.len();
            if n.checked_mul(n) != Some(positions.len()) {
                return Err(FemError::Invalid(format!(
                    "element {e} position block length differs from its DOF count"
                )));
            }
            let mut positions = positions.iter();
            for &i in dofs {
                let i = i as usize;
                let row = pattern.indptr[i]..pattern.indptr[i + 1];
                for (&j, &pos) in dofs.iter().zip(positions.by_ref()) {
                    if !row.contains(&pos) || pattern.indices[pos] != j {
                        return Err(FemError::Invalid(format!(
                            "wrong CSR position for element {e}, entry ({i}, {j})"
                        )));
                    }
                }
            }
        }
        Ok(())
    }) {
        status?;
    }
    Ok(())
}

fn check_owners<K: ?Sized>(map: &DofMap, faces: &[(&[u32], &K)], owners: &[u32]) -> Result<()> {
    for (b, &e) in owners.iter().enumerate() {
        if e as usize >= map.elem_orders.len() {
            return Err(FemError::Invalid(format!(
                "boundary triangle {b} has out-of-range owner {e}"
            )));
        }
    }
    if let Some(b) = faces
        .iter()
        .flat_map(|(list, _)| *list)
        .find(|&&b| b as usize >= owners.len())
    {
        return Err(FemError::Invalid(format!(
            "boundary triangle {b} has no owner entry"
        )));
    }
    Ok(())
}

fn check_finite(values: &[C64], domain: &str, index: usize) -> Result<()> {
    if values.iter().any(|&value| !value.is_finite()) {
        return Err(FemError::Numerical(format!(
            "nonfinite kernel output for {domain} {index}"
        )));
    }
    Ok(())
}

fn compute_chunk(
    elements: impl Iterator<Item = usize> + Clone,
    ptr: &[usize],
    compute: impl Fn(usize, &mut [C64]) -> Result<()>,
) -> Result<Vec<C64>> {
    let length = elements.clone().map(|e| ptr[e + 1] - ptr[e]).sum();
    // Each element gets its own zeroed block in the chunk buffer. Its scatter
    // indices are implicit in the element list and the symbolic plan.
    let mut values = zero_buffer(length, "local element value")?;
    let mut rest = values.as_mut_slice();
    for e in elements {
        let (local, remaining) = rest.split_at_mut(ptr[e + 1] - ptr[e]);
        compute(e, local)?;
        check_finite(local, "element", e)?;
        rest = remaining;
    }
    Ok(values)
}

fn scatter(data: &mut [C64], indices: impl IntoIterator<Item = usize>, values: &[C64]) {
    for (pos, &value) in indices.into_iter().zip(values) {
        data[pos] += value;
    }
}

/// Assemble volume terms in colour order, followed by face terms in list order.
pub fn assemble_matrix(
    plan: &AssemblyPlan,
    map: &DofMap,
    volume: Option<&dyn ElementKernel>,
    faces: &[(&[u32], &dyn FaceKernel)],
    owners: &[u32],
    threads: usize,
) -> Result<Csr<C64>> {
    par::with_threads(threads, || {
        check_map(map)?;
        check_plan(plan, map)?;
        check_owners(map, faces, owners)?;
        let mut data = zero_buffer(plan.pattern.nnz(), "assembled matrix")?;
        if let Some(kernel) = volume {
            for elements in &plan.colors {
                let chunks = par::map_chunks(elements.len(), NUMERIC_CHUNK, |range| {
                    compute_chunk(
                        elements[range].iter().map(|&e| e as usize),
                        &plan.position_ptr,
                        |e, local| kernel.compute(e, local),
                    )
                });
                for (elements, values) in elements.chunks(NUMERIC_CHUNK).zip(chunks) {
                    let positions = elements
                        .iter()
                        .flat_map(|&e| plan.block(e as usize).iter().copied());
                    scatter(&mut data, positions, &values?);
                }
            }
        }
        let face_size = faces
            .iter()
            .flat_map(|(list, _)| *list)
            .map(|&b| plan.block(owners[b as usize] as usize).len())
            .max()
            .unwrap_or(0);
        let mut local = zero_buffer(face_size, "local face matrix")?;
        for &(list, kernel) in faces {
            for &b in list {
                let b = b as usize;
                let block = plan.block(owners[b] as usize);
                let local = &mut local[..block.len()];
                local.fill(C64::default());
                kernel.compute(b, local)?;
                check_finite(local, "boundary triangle", b)?;
                scatter(&mut data, block.iter().copied(), local);
            }
        }
        check_assembled_finite(&data)?;
        Ok(Csr {
            nrows: plan.pattern.nrows,
            ncols: plan.pattern.nrows,
            indptr: plan.pattern.indptr.clone(),
            indices: plan.pattern.indices.clone(),
            data,
        })
    })?
}

/// Assemble volume loads in element order, followed by face loads in list order.
pub fn assemble_vector(
    map: &DofMap,
    volume: Option<&dyn ElementVectorKernel>,
    faces: &[(&[u32], &dyn FaceVectorKernel)],
    owners: &[u32],
    threads: usize,
) -> Result<Vec<C64>> {
    par::with_threads(threads, || {
        check_map(map)?;
        check_owners(map, faces, owners)?;
        let mut data = zero_buffer(map.ndof, "assembled vector")?;
        if let Some(kernel) = volume {
            let chunks = par::map_chunks(map.elem_orders.len(), NUMERIC_CHUNK, |elements| {
                compute_chunk(elements, &map.elem_ptr, |e, local| kernel.compute(e, local))
            });
            for (c, values) in chunks.into_iter().enumerate() {
                let start = c * NUMERIC_CHUNK;
                let end = (start + NUMERIC_CHUNK).min(map.elem_orders.len());
                let dofs = &map.elem_dofs[map.elem_ptr[start]..map.elem_ptr[end]];
                scatter(&mut data, dofs.iter().map(|&d| d as usize), &values?);
            }
        }
        let face_size = faces
            .iter()
            .flat_map(|(list, _)| *list)
            .map(|&b| element_dofs(map, owners[b as usize] as usize).len())
            .max()
            .unwrap_or(0);
        let mut local = zero_buffer(face_size, "local face load")?;
        for &(list, kernel) in faces {
            for &b in list {
                let b = b as usize;
                let dofs = element_dofs(map, owners[b] as usize);
                let local = &mut local[..dofs.len()];
                local.fill(C64::default());
                kernel.compute(b, local)?;
                check_finite(local, "boundary triangle", b)?;
                scatter(&mut data, dofs.iter().map(|&d| d as usize), local);
            }
        }
        check_assembled_finite(&data)?;
        Ok(data)
    })?
}

fn check_assembled_finite(data: &[C64]) -> Result<()> {
    let chunks = par::map_chunks(data.len(), par::DEFAULT_CHUNK, |range| {
        data[range].iter().all(|&value| value.is_finite())
    });
    if !chunks.into_iter().all(|finite| finite) {
        return Err(FemError::Numerical("nonfinite assembled sum".into()));
    }
    Ok(())
}

/// Return the first owning tet for every boundary triangle, with `NONE`
/// for any triangle whose face index is absent from the topology.
pub fn boundary_owners(topo: &Topology) -> Vec<u32> {
    topo.boundary_tri_face
        .iter()
        .map(|&f| {
            topo.face_tets
                .get(f as usize)
                .map_or(NONE, |owners| owners[0])
        })
        .collect()
}

fn local_order<'a>(
    map: &'a DofMap,
    mesh: &TetMesh,
    e: usize,
    size: usize,
) -> Result<(&'a TetOrders, usize)> {
    if map.elem_orders.len() != mesh.tets.len()
        || map.elem_ptr.len().checked_sub(1) != Some(mesh.tets.len())
    {
        return Err(FemError::Invalid(
            "mesh and DOF map element lengths differ".into(),
        ));
    }
    let order = map
        .elem_orders
        .get(e)
        .ok_or_else(|| FemError::Invalid(format!("element {e} is out of range")))?;
    let dofs = map
        .elem_dofs
        .get(map.elem_ptr[e]..map.elem_ptr[e + 1])
        .ok_or_else(|| FemError::Invalid(format!("invalid DOF offsets for element {e}")))?;
    if dofs.len().checked_mul(dofs.len()) != Some(size) {
        return Err(FemError::Invalid(format!(
            "wrong local matrix length for element {e}"
        )));
    }
    Ok((order, dofs.len()))
}

fn tet_affine(mesh: &TetMesh, gids: &[u32; 4], e: usize) -> Result<TetAffine> {
    let mut vertices = [[0.0; 3]; 4];
    for (v, &gid) in vertices.iter_mut().zip(gids) {
        *v = *mesh.points.get(gid as usize).ok_or_else(|| {
            FemError::Invalid(format!("element {e} vertex {gid} is out of range"))
        })?;
    }
    TetAffine::new(vertices)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn metric([a, b, c]: [[f64; 3]; 3]) -> [f64; 6] {
    [
        dot(a, a),
        dot(b, b),
        dot(c, c),
        2.0 * dot(a, b),
        2.0 * dot(a, c),
        2.0 * dot(b, c),
    ]
}

fn contract(g: &[f64; 6], m: &[f64; 6]) -> f64 {
    g.iter().zip(m).map(|(g, m)| g * m).sum()
}

/// Per-element constant-coefficient combination of curl-curl and mass terms.
pub struct CurlCurlMassKernel<'a> {
    /// Volume mesh.
    pub mesh: &'a TetMesh,
    /// Local H(curl) layouts and element orders.
    pub map: &'a DofMap,
    /// Prepared reference values, curls and moments.
    pub tables: &'a TableCache,
    /// Complex multipliers for curl-curl, indexed by tet.
    pub curl_coeff: &'a [C64],
    /// Complex multipliers for mass, indexed by tet.
    pub mass_coeff: &'a [C64],
}

impl ElementKernel for CurlCurlMassKernel<'_> {
    fn compute(&self, e: usize, local: &mut [C64]) -> Result<()> {
        let nelements = self.mesh.tets.len();
        if self.curl_coeff.len() != nelements || self.mass_coeff.len() != nelements {
            return Err(FemError::Invalid(
                "curl and mass coefficient lengths must match tetrahedra".into(),
            ));
        }
        let (orders, n) = local_order(self.map, self.mesh, e, local.len())?;
        let gids = &self.mesh.tets[e];
        let table = self.tables.get(orders, permutation_class(gids)?)?;
        if n != table.ndof {
            return Err(FemError::Invalid(format!(
                "element {e} DOF count differs from its table"
            )));
        }
        let affine = tet_affine(self.mesh, gids, e)?;
        let [v0, v1, v2, v3] = affine.vertices;
        let [_g0, g1, g2, g3] = affine.grad_lambda;
        let det = affine.det_j.abs();
        let curl_metric = metric([sub(v1, v0), sub(v2, v0), sub(v3, v0)]);
        let mass_metric = metric([g1, g2, g3]);
        let a = self.curl_coeff[e];
        let b = self.mass_coeff[e];
        for i in 0..n {
            let start = i * n + i;
            let end = (i + 1) * n;
            let (curls, _) = table.curl_moments[start * 6..end * 6].as_chunks::<6>();
            let (values, _) = table.value_moments[start * 6..end * 6].as_chunks::<6>();
            for ((j, curl), value) in (i..n).zip(curls).zip(values) {
                let k = contract(&curl_metric, curl) / det;
                let m = contract(&mass_metric, value) * det;
                let entry = a * k + b * m;
                if !entry.is_finite() {
                    return Err(FemError::Numerical(format!(
                        "nonfinite curl-curl or mass entry for element {e}"
                    )));
                }
                local[i * n + j] = entry;
                local[j * n + i] = entry;
            }
        }
        Ok(())
    }
}

/// Per-boundary-triangle tangential H(curl) mass with a constant multiplier.
pub struct TangentialMassKernel<'a> {
    /// Mesh with the boundary triangles to integrate.
    pub mesh: &'a TetMesh,
    /// Local H(curl) layouts and element orders.
    pub map: &'a DofMap,
    /// H(curl) basis family.
    pub family: HCurlFamily,
    /// Complex multipliers indexed by boundary triangle.
    pub coeff: &'a [C64],
    /// Triangle quadrature degree.
    pub rule_degree: u32,
}

impl FaceKernel for TangentialMassKernel<'_> {
    fn compute(&self, b: usize, local: &mut [C64]) -> Result<()> {
        if self.coeff.len() != self.mesh.boundary_tris.len() {
            return Err(FemError::Invalid(
                "tangential coefficients must match boundary triangles".into(),
            ));
        }
        let vertices =
            self.mesh.boundary_tris.get(b).ok_or_else(|| {
                FemError::Invalid(format!("boundary triangle {b} is out of range"))
            })?;
        let [a, c, d] = *vertices;
        if a == c || a == d || c == d {
            return Err(FemError::Invalid(format!(
                "boundary triangle {b} repeats a vertex"
            )));
        }
        // Topology uses the lowest incident tet as owner, including on interfaces.
        let (e, gids) = self
            .mesh
            .tets
            .iter()
            .enumerate()
            .find(|(_, gids)| vertices.iter().all(|v| gids.contains(v)))
            .ok_or_else(|| FemError::Invalid(format!("boundary triangle {b} has no owning tet")))?;
        let k = gids
            .iter()
            .position(|v| !vertices.contains(v))
            .ok_or_else(|| {
                FemError::Invalid(format!("boundary triangle {b} has no opposite vertex"))
            })?;
        let face = TET_FACES[k];
        let (orders, n) = local_order(self.map, self.mesh, e, local.len())?;
        let layout = hcurl_tet_layout(self.family, orders)?;
        if layout.len() != n {
            return Err(FemError::Invalid(format!(
                "element {e} DOF count differs from its face kernel layout"
            )));
        }
        let affine = tet_affine(self.mesh, gids, e)?;
        let [x, y, z] = face.map(|i| affine.vertices[i]);
        let cross = cross(sub(y, x), sub(z, x));
        let twice_area = cross[0].hypot(cross[1]).hypot(cross[2]);
        if twice_area <= 0.0 || !twice_area.is_finite() {
            return Err(FemError::Geometry(format!(
                "invalid area for boundary triangle {b}"
            )));
        }
        let normal = cross.map(|x| x / twice_area);
        let trace: Vec<_> = layout
            .iter()
            .enumerate()
            .filter_map(|(i, dof)| {
                match dof.entity {
                    Entity::Edge(edge) => TET_EDGES[edge as usize].iter().all(|v| face.contains(v)),
                    Entity::Face(f) => f as usize == k,
                    _ => false,
                }
                .then_some(i)
            })
            .collect();
        let rule = tri_rule(self.rule_degree)?;
        let mut values = vec![[0.0; 3]; n];
        let mut curls = vec![[0.0; 3]; n];
        local.fill(C64::default());
        for (&triangle_lambda, &w) in rule.points.iter().zip(&rule.weights) {
            let mut lambda = [0.0; 4];
            for (vertex, value) in face.into_iter().zip(triangle_lambda) {
                lambda[vertex] = value;
            }
            hcurl_tet_eval(
                self.family,
                orders,
                gids,
                &affine,
                lambda,
                &mut values,
                &mut curls,
            )?;
            let weight = self.coeff[b] * (w * twice_area);
            for (ii, &i) in trace.iter().enumerate() {
                let inormal = dot(values[i], normal);
                for &j in &trace[ii..] {
                    local[i * n + j] +=
                        weight * (dot(values[i], values[j]) - inormal * dot(values[j], normal));
                }
            }
        }
        for (ii, &i) in trace.iter().enumerate() {
            for &j in &trace[ii + 1..] {
                local[j * n + i] = local[i * n + j];
            }
        }
        check_finite(local, "boundary triangle", b)
    }
}
