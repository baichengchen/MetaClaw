//! Direct transfer of 2D waveguide fields to a tetrahedral port trace.

use super::waveguide::{Element, FieldElement, ModeProblem, ModeSet, checked_mode};
use crate::fem::assemble::boundary_owners;
use crate::fem::hcurl_tet::{hcurl_tet_eval, hcurl_tet_layout};
use crate::fem::quadrature::tri_rule;
use crate::fem::{DofMap, Entity, HCurlFamily, Rule2, TetAffine, TetOrders, TriAffine};
use crate::mesh::predicates::orient2d_sign;
use crate::mesh::{TET_EDGES, TET_FACES, TetMesh, Topology, TriMesh2};
use crate::{C64, FemError, NONE, Point2, Point3, Result};
use nalgebra::{DMatrix, DVector};

const MAX_PORT_DOFS: usize = 20_000;

/// Right-handed orthonormal map from the mode coordinates to physical space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PortFrame {
    /// Physical origin of the 2D mode coordinates.
    pub origin: Point3,
    /// Unit vector along the first transverse coordinate.
    pub tangent_u: Point3,
    /// Unit vector along the second transverse coordinate.
    pub tangent_v: Point3,
    /// Inward unit normal, along the direction of incident propagation.
    pub incident_normal: Point3,
    /// Maximum allowed distance of a quadrature point from the port plane.
    pub plane_tolerance_m: f64,
}

impl PortFrame {
    fn basis(&self) -> [Point3; 3] {
        [self.tangent_u, self.tangent_v, self.incident_normal]
    }

    fn validate(&self) -> Result<()> {
        let basis = self.basis();
        if !basis
            .iter()
            .flatten()
            .chain(&self.origin)
            .all(|x| x.is_finite())
            || !self.plane_tolerance_m.is_finite()
            || self.plane_tolerance_m <= 0.0
        {
            return Err(FemError::Invalid(
                "port frame needs finite vectors and a positive finite plane tolerance".into(),
            ));
        }
        let gram_error: f64 = basis
            .iter()
            .enumerate()
            .flat_map(|(i, &a)| {
                basis
                    .iter()
                    .enumerate()
                    .map(move |(j, &b)| (dot(a, b) - f64::from(i == j)).powi(2))
            })
            .sum();
        let det = dot(cross(basis[0], basis[1]), basis[2]);
        if !(gram_error <= 1e-24 && (det - 1.0).abs() <= 1e-12) {
            return Err(FemError::Invalid(
                "port frame must be right-handed and orthonormal to 1e-12".into(),
            ));
        }
        Ok(())
    }

    fn rotate(&self, v: [C64; 3]) -> [C64; 3] {
        let [u, w, n] = self.basis();
        std::array::from_fn(|d| v[0] * u[d] + v[1] * w[d] + v[2] * n[d])
    }
}

/// Projected electric trace, direct magnetic load, and transfer diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct PortTransfer {
    /// Boundary label of the receiving port.
    pub port_label: u32,
    /// Full-numbering DOFs with a geometric trace on the port, in ascending order.
    /// This includes constrained DOFs and DOFs with zero modal coefficients.
    pub port_dofs: Vec<u32>,
    /// Full-numbering electric projection, zero off the free port DOFs.
    pub electric_trace: Vec<C64>,
    /// Full-numbering integral of (outward normal × incident H) against each basis function.
    pub magnetic_load: Vec<C64>,
    /// Complex pairing of the electric trace with the magnetic load.
    pub flux: C64,
    /// Relative L2 error of the constrained electric projection.
    pub electric_relative_projection_error: f64,
    /// Incident power on the original mode mesh.
    pub expected_power_w: f64,
    /// Half the real part of the transferred flux.
    pub actual_power_w: f64,
}

fn sub(a: Point3, b: Point3) -> Point3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn dot(a: Point3, b: Point3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn complex_dot(a: [C64; 3], b: Point3) -> C64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Point2,
    max: Point2,
}

impl Bounds {
    fn point(p: Point2) -> Self {
        Self { min: p, max: p }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: std::array::from_fn(|d| self.min[d].min(other.min[d])),
            max: std::array::from_fn(|d| self.max[d].max(other.max[d])),
        }
    }

    fn contains(self, p: Point2) -> bool {
        (0..2).all(|d| self.min[d] <= p[d] && p[d] <= self.max[d])
    }
}

struct TriangleLocator {
    bounds: Bounds,
    width: Point2,
    side: usize,
    bins: Vec<Vec<usize>>,
    wide: Vec<usize>,
    triangles: Vec<(Bounds, TriAffine)>,
}

impl TriangleLocator {
    fn new(mesh: &TriMesh2) -> Result<Self> {
        mesh.validate_basic()?;
        let triangles = mesh
            .tris
            .iter()
            .enumerate()
            .map(|(i, tri)| {
                let v = tri.map(|id| mesh.points[id as usize]);
                if orient2d_sign(v[0], v[1], v[2]) != 1 {
                    return Err(FemError::Geometry(format!(
                        "mode triangle {i} must be counter-clockwise"
                    )));
                }
                let [a, b, c] = v.map(Bounds::point);
                let bounds = a.union(b).union(c);
                Ok((bounds, TriAffine::new(v)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let bounds = triangles
            .iter()
            .map(|entry| entry.0)
            .reduce(Bounds::union)
            .ok_or_else(|| FemError::Invalid("mode mesh has no triangles".into()))?;
        let width = std::array::from_fn(|d| bounds.max[d] - bounds.min[d]);
        if width.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(FemError::Geometry("invalid mode mesh extents".into()));
        }
        let side = triangles.len().isqrt();
        let mut locator = Self {
            bounds,
            width,
            side,
            bins: vec![Vec::new(); side * side],
            wide: Vec::new(),
            triangles,
        };
        for (i, &(bounds, _)) in locator.triangles.iter().enumerate() {
            let [x0, y0] = locator.cell(bounds.min);
            let [x1, y1] = locator.cell(bounds.max);
            // Avoid replicating a large triangle across an unbounded number of bins.
            if (x1 - x0 + 1) * (y1 - y0 + 1) > 64 {
                locator.wide.push(i);
                continue;
            }
            for y in y0..=y1 {
                for x in x0..=x1 {
                    locator.bins[y * side + x].push(i);
                }
            }
        }
        Ok(locator)
    }

    fn cell(&self, p: Point2) -> [usize; 2] {
        std::array::from_fn(|d| {
            let scaled = (p[d] - self.bounds.min[d]) / self.width[d] * self.side as f64;
            (scaled as usize).min(self.side - 1)
        })
    }

    fn locate(&self, p: Point2) -> Result<(usize, [f64; 3])> {
        let outside = || FemError::Invalid(format!("port point {p:?} is outside the mode mesh"));
        if !self.bounds.contains(p) {
            return Err(outside());
        }
        let [x, y] = self.cell(p);
        let contains = |&i: &usize| {
            let (bounds, affine) = &self.triangles[i];
            let [a, b, c] = affine.vertices;
            bounds.contains(p)
                && [(a, b), (b, c), (c, a)]
                    .into_iter()
                    .all(|(a, b)| orient2d_sign(a, b, p) >= 0)
        };
        // Both lists are in triangle order. Exact containment also admits shared edges.
        let bin = self.bins[y * self.side + x].iter().copied().find(contains);
        let wide = self
            .wide
            .iter()
            .copied()
            .take_while(|&i| bin.is_none_or(|best| i < best))
            .find(contains);
        let t = wide.or(bin).ok_or_else(outside)?;
        let raw = self.triangles[t].1.lambda_at(p);
        if raw.iter().any(|v| !v.is_finite()) {
            return Err(FemError::Numerical(format!(
                "invalid barycentric coordinates at mode triangle {t}"
            )));
        }
        let lambda = raw.map(|v| v.clamp(0.0, 1.0));
        let sum: f64 = lambda.iter().sum();
        if sum <= 0.0 {
            return Err(FemError::Numerical(format!(
                "invalid barycentric sum at mode triangle {t}"
            )));
        }
        Ok((t, lambda.map(|v| v / sum)))
    }
}

struct Face {
    tet: [u32; 4],
    affine: TetAffine,
    orders: TetOrders,
    local_face: [usize; 3],
    normal: Point3,
    twice_area: f64,
    n_basis: usize,
    trace: Vec<(usize, usize)>,
}

impl Face {
    fn new(
        mesh: &TetMesh,
        map: &DofMap,
        family: HCurlFamily,
        vertices: [u32; 3],
        owner: usize,
        frame: &PortFrame,
    ) -> Result<Self> {
        let &tet = mesh
            .tets
            .get(owner)
            .filter(|tet| vertices.iter().all(|v| tet.contains(v)))
            .ok_or_else(|| FemError::Invalid("invalid port face owner".into()))?;
        let opposite = tet
            .iter()
            .position(|v| !vertices.contains(v))
            .ok_or_else(|| FemError::Invalid("port face owner has no opposite vertex".into()))?;
        let affine = TetAffine::new(tet.map(|id| mesh.points[id as usize]))?;
        let local_face = TET_FACES[opposite];
        let [a, b, c] = local_face.map(|i| affine.vertices[i]);
        let area_vector = cross(sub(b, a), sub(c, a));
        let twice_area = area_vector[0].hypot(area_vector[1]).hypot(area_vector[2]);
        if !twice_area.is_finite() || twice_area <= 0.0 {
            return Err(FemError::Geometry("invalid area of port triangle".into()));
        }
        // For a positively oriented tet, the ascending face points outward
        // when the omitted vertex has even index.
        let sign = if opposite.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let normal = area_vector.map(|v| (v / twice_area) * sign);
        if dot(normal, frame.incident_normal) > -1.0 + 1e-10 {
            return Err(FemError::Invalid(
                "incident normal must oppose the outward port normal".into(),
            ));
        }

        let orders = map.elem_orders[owner];
        let layout = hcurl_tet_layout(family, &orders)?;
        let dofs = map
            .elem_dofs
            .get(map.elem_ptr[owner]..map.elem_ptr[owner + 1])
            .filter(|dofs| dofs.len() == layout.len())
            .ok_or_else(|| {
                FemError::Invalid("port owner DOF map does not match its basis".into())
            })?;
        let trace = layout
            .iter()
            .zip(dofs)
            .enumerate()
            .filter_map(|(i, (basis, &dof))| {
                let on_face = match basis.entity {
                    Entity::Edge(e) => TET_EDGES[e as usize].iter().all(|v| local_face.contains(v)),
                    Entity::Face(f) => f as usize == opposite,
                    _ => false,
                };
                on_face.then_some((i, dof as usize))
            })
            .collect();
        Ok(Self {
            tet,
            affine,
            orders,
            local_face,
            normal,
            twice_area,
            n_basis: layout.len(),
            trace,
        })
    }
}

struct PortQuadrature<'a> {
    faces: Vec<Face>,
    family: HCurlFamily,
    frame: &'a PortFrame,
    rule: Rule2,
}

impl PortQuadrature<'_> {
    fn for_each(
        &self,
        mut source: impl FnMut(Point2) -> Result<([C64; 3], [C64; 3])>,
        mut visit: impl FnMut(&Face, f64, &[Point3], [C64; 3], [C64; 3]),
    ) -> Result<()> {
        let mut values = Vec::new();
        let mut curls = Vec::new();
        let mut shapes = Vec::new();
        let axes = self.frame.basis();
        for face in &self.faces {
            values.resize(face.n_basis, [0.0; 3]);
            curls.resize(face.n_basis, [0.0; 3]);
            shapes.resize(face.trace.len(), [0.0; 3]);
            let [a, b, c] = face.local_face.map(|i| face.affine.vertices[i]);
            let offset = sub(a, self.frame.origin);
            let ab = sub(b, a);
            let ac = sub(c, a);
            for (&l, &w) in self.rule.points.iter().zip(&self.rule.weights) {
                let mut lambda = [0.0; 4];
                for (vertex, value) in face.local_face.into_iter().zip(l) {
                    lambda[vertex] = value;
                }
                let relative = std::array::from_fn(|d| offset[d] + l[1] * ab[d] + l[2] * ac[d]);
                let [u, v, distance] = axes.map(|axis| dot(axis, relative));
                if !distance.is_finite() || distance.abs() > self.frame.plane_tolerance_m {
                    return Err(FemError::Invalid(
                        "port quadrature point is off the declared plane".into(),
                    ));
                }
                let (e, h) = source([u, v])?;
                let e = self.frame.rotate(e);
                let h = self.frame.rotate(h);
                let en = complex_dot(e, face.normal);
                let tangential_e = std::array::from_fn(|d| e[d] - en * face.normal[d]);
                let [nx, ny, nz] = face.normal;
                let cross_h = [
                    h[2] * ny - h[1] * nz,
                    h[0] * nz - h[2] * nx,
                    h[1] * nx - h[0] * ny,
                ];
                hcurl_tet_eval(
                    self.family,
                    &face.orders,
                    &face.tet,
                    &face.affine,
                    lambda,
                    &mut values,
                    &mut curls,
                )?;
                for (shape, &(i, _)) in shapes.iter_mut().zip(&face.trace) {
                    let vn = dot(values[i], face.normal);
                    *shape = std::array::from_fn(|d| values[i][d] - vn * face.normal[d]);
                }
                let weight = w * face.twice_area;
                if !weight.is_finite()
                    || weight <= 0.0
                    || shapes.iter().flatten().any(|v| !v.is_finite())
                    || tangential_e.iter().chain(&cross_h).any(|v| !v.is_finite())
                {
                    return Err(FemError::Numerical(
                        "nonfinite or degenerate port quadrature".into(),
                    ));
                }
                visit(face, weight, &shapes, tangential_e, cross_h);
            }
        }
        Ok(())
    }
}

/// Transfer original 2D mode fields by deterministic face quadrature.
/// The electric projection uses the PEC-constrained trace space.
#[allow(clippy::too_many_arguments)]
pub fn transfer_mode(
    mesh3: &TetMesh,
    topo3: &Topology,
    map3: &DofMap,
    family: HCurlFamily,
    port_label: u32,
    mode_problem: &ModeProblem<'_>,
    modes: &ModeSet,
    mode: usize,
    frame: &PortFrame,
    rule_degree: u32,
    threads: usize,
) -> Result<PortTransfer> {
    frame.validate()?;
    mesh3.validate_basic()?;
    if port_label as usize >= mesh3.boundary_names.len() || threads == 0 {
        return Err(FemError::Invalid(
            "transfer requires a valid port label and positive thread count".into(),
        ));
    }
    if map3.free.len() != map3.ndof
        || map3.elem_orders.len() != mesh3.tets.len()
        || map3.elem_ptr.len().checked_sub(1) != Some(mesh3.tets.len())
        || map3.elem_ptr.first() != Some(&0)
        || map3.elem_ptr.last() != Some(&map3.elem_dofs.len())
        || map3.elem_dofs.iter().any(|&d| d as usize >= map3.ndof)
        || topo3.boundary_tri_face.len() != mesh3.boundary_tris.len()
        || topo3.face_tets.len() != topo3.faces.len()
    {
        return Err(FemError::Invalid(
            "port mesh, topology, and DOF map dimensions differ".into(),
        ));
    }
    let selected_mode = checked_mode(modes, mode)?;
    let expected_power_w = selected_mode.power.re;
    if !selected_mode.power.is_finite() || expected_power_w <= 0.0 {
        return Err(FemError::Refused(
            "source mode needs finite positive incident power".into(),
        ));
    }
    let rule = tri_rule(rule_degree)?;
    let owners = boundary_owners(topo3);
    let mut faces = Vec::new();
    let mut seen_faces = vec![false; topo3.faces.len()];
    let mut on_port = vec![false; map3.ndof];
    for (b, &label) in mesh3.boundary_label.iter().enumerate() {
        if label != port_label {
            continue;
        }
        let f = topo3.boundary_tri_face[b] as usize;
        let mut vertices = mesh3.boundary_tris[b];
        vertices.sort_unstable();
        if topo3.faces.get(f) != Some(&vertices)
            || topo3.face_tets[f][1] != NONE
            || vertices.windows(2).any(|pair| pair[0] == pair[1])
            || seen_faces[f]
        {
            return Err(FemError::Invalid(format!(
                "port triangle {b} must have one exterior owner and a unique face"
            )));
        }
        seen_faces[f] = true;
        let face = Face::new(mesh3, map3, family, vertices, owners[b] as usize, frame)?;
        for &(_, d) in &face.trace {
            on_port[d] = true;
        }
        faces.push(face);
    }
    if faces.is_empty() {
        return Err(FemError::Invalid(
            "port label has no exterior triangles".into(),
        ));
    }
    let port_count = on_port.iter().filter(|&&flag| flag).count();
    if port_count > MAX_PORT_DOFS {
        return Err(FemError::Refused(format!(
            "port trace exceeds {MAX_PORT_DOFS} DOFs"
        )));
    }
    let mut port_dofs = Vec::with_capacity(port_count);
    let mut free_index = vec![None; map3.ndof];
    let mut n = 0;
    for (d, is_port) in on_port.into_iter().enumerate() {
        if is_port {
            port_dofs.push(
                u32::try_from(d)
                    .map_err(|_| FemError::Refused("port DOF exceeds u32 indexing".into()))?,
            );
            if map3.free[d] {
                free_index[d] = Some(n);
                n += 1;
            }
        }
    }
    if n == 0 {
        return Err(FemError::Refused(
            "port has no free electric trace DOFs".into(),
        ));
    }

    let locator = TriangleLocator::new(mode_problem.mesh)?;
    let mut field_elements: Vec<Option<FieldElement>> =
        (0..locator.triangles.len()).map(|_| None).collect();
    let mut source = |p| {
        let (t, lambda) = locator.locate(p)?;
        let slot = &mut field_elements[t];
        // Use the same field evaluator as mode_fields_at and reuse its local buffers.
        if slot.is_none() {
            *slot = Some(FieldElement::new(
                mode_problem,
                modes,
                selected_mode,
                t,
                Element::new(mode_problem.mesh, t)?,
            )?);
        }
        slot.as_mut()
            .ok_or_else(|| FemError::Numerical("missing mode field evaluator".into()))?
            .fields(lambda)
    };
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(n * n)
        .map_err(|_| FemError::Refused("cannot allocate dense port trace mass".into()))?;
    storage.resize(n * n, 0.0);
    let mut mass = DMatrix::from_vec(n, n, storage);
    let mut e_load = vec![C64::ZERO; n];
    let mut magnetic_load = vec![C64::ZERO; map3.ndof];
    let quadrature = PortQuadrature {
        faces,
        family,
        frame,
        rule,
    };
    quadrature.for_each(&mut source, |face, weight, shapes, e, cross_h| {
        for (i, (_, d)) in face.trace.iter().copied().enumerate() {
            magnetic_load[d] += complex_dot(cross_h, shapes[i]) * weight;
            let Some(row) = free_index[d] else { continue };
            e_load[row] += complex_dot(e, shapes[i]) * weight;
            for (j, &(_, cd)) in face.trace.iter().enumerate().skip(i) {
                if let Some(col) = free_index[cd] {
                    let value = weight * dot(shapes[i], shapes[j]);
                    mass[(row, col)] += value;
                    if row != col {
                        mass[(col, row)] += value;
                    }
                }
            }
        }
    })?;
    if mass.iter().any(|v| !v.is_finite())
        || e_load.iter().chain(&magnetic_load).any(|v| !v.is_finite())
    {
        return Err(FemError::Numerical(
            "nonfinite port mass or load integral".into(),
        ));
    }
    let mut re = DVector::from_iterator(n, e_load.iter().map(|z| z.re));
    let mut im = DVector::from_iterator(n, e_load.iter().map(|z| z.im));
    let lu = mass.lu();
    if !lu.solve_mut(&mut re) || !lu.solve_mut(&mut im) {
        return Err(FemError::Numerical(
            "singular electric port trace mass".into(),
        ));
    }
    let mut electric_trace = vec![C64::ZERO; map3.ndof];
    for &d in &port_dofs {
        let d = d as usize;
        if let Some(i) = free_index[d] {
            electric_trace[d] = C64::new(re[i], im[i]);
        }
    }
    let flux: C64 = port_dofs
        .iter()
        .map(|&d| electric_trace[d as usize].conj() * magnetic_load[d as usize])
        .sum();
    if !flux.is_finite() || electric_trace.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Numerical(
            "nonfinite port projection or flux".into(),
        ));
    }
    if flux.re <= 0.0 {
        return Err(FemError::Refused(
            "transferred mode has nonpositive incident flux".into(),
        ));
    }
    let (mut error, mut energy) = (0.0, 0.0);
    quadrature.for_each(&mut source, |face, weight, shapes, e, _| {
        let mut delta = e;
        for (&(_, d), &shape) in face.trace.iter().zip(shapes) {
            for (v, shape) in delta.iter_mut().zip(shape) {
                *v -= electric_trace[d] * shape;
            }
        }
        error += weight * delta.iter().map(C64::norm_sqr).sum::<f64>();
        energy += weight * e.iter().map(C64::norm_sqr).sum::<f64>();
    })?;
    let electric_relative_projection_error = (error / energy).sqrt();
    if !energy.is_finite() || !electric_relative_projection_error.is_finite() {
        return Err(FemError::Numerical(
            "invalid electric port projection error integral".into(),
        ));
    }
    Ok(PortTransfer {
        port_label,
        port_dofs,
        electric_trace,
        magnetic_load,
        flux,
        electric_relative_projection_error,
        expected_power_w,
        actual_power_w: flux.re / 2.0,
    })
}
