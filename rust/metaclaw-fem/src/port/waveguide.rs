//! Mixed transverse/longitudinal port modes for peak exp(+j omega t - j beta z) phasors.

use super::observables::integrated_power;
use crate::fem::h1_tri::{h1_tri_eval, h1_tri_ndof};
use crate::fem::hcurl_tri::{hcurl_tri_eval, hcurl_tri_ndof};
use crate::fem::quadrature::{seg_rule, tri_rule};
use crate::fem::space::{build_tri_spaces, free_numbering, tri_orders};
use crate::fem::{DofMap, HCurlFamily, Rule1, Rule2, TriAffine, TriOrders};
use crate::mesh::{TRI_EDGES, Topology2, TriMesh2};
use crate::solve::dense::DenseFactory;
use crate::solve::eigen::{EigenOptions, shift_invert_eigs};
use crate::solve::{LinearSolver, SolverFactory};
use crate::sparse::{Csr, ops::norm2};
use crate::{C64, EPS0, FemError, MU0, NONE, Point2, Result, Scalar, par};
use std::f64::consts::TAU;

const ZERO: C64 = C64::new(0.0, 0.0);
const J: C64 = C64::new(0.0, 1.0);
const NED2: HCurlFamily = HCurlFamily::Ned2;

/// Isotropic relative material parameters evaluated at the mode frequency.
#[derive(Clone, Copy, Debug)]
pub struct ModeMaterial {
    /// Complex relative permittivity.
    pub eps: C64,
    /// Real relative permeability.
    pub mu_r: f64,
}

/// Boundary condition on a cross-section edge.
#[derive(Clone, Copy, Debug)]
pub enum WallKind {
    /// Perfect electric conductor, essential in both spaces.
    Pec,
    /// Natural boundary condition, also used for labelled material interfaces.
    Pmc,
    /// Scalar Leontovich surface impedance in ohms.
    Impedance(C64),
}

/// Mesh, frequency, and coefficients of a waveguide eigenproblem.
#[derive(Debug)]
pub struct ModeProblem<'a> {
    /// Cross-section in metres.
    pub mesh: &'a TriMesh2,
    /// Edge topology of the cross-section.
    pub topo: &'a Topology2,
    /// Ned2 order, paired with H1 order one higher.
    pub order: u8,
    /// Positive frequency in hertz.
    pub frequency_hz: f64,
    /// Material parameters indexed by region.
    pub materials: Vec<ModeMaterial>,
    /// Wall kinds indexed by boundary label.
    pub walls: Vec<WallKind>,
}

/// Target, admission thresholds and computational settings.
#[derive(Clone, Debug)]
pub struct ModeOptions {
    /// Shift expressed in beta squared.
    pub target_beta_squared: C64,
    /// Number of candidate eigenpairs nearest the shift.
    pub candidates: usize,
    /// Number of admitted modes requested.
    pub modes: usize,
    /// Positive real incident power for normalization in watts.
    pub power_w: f64,
    /// Maximum relative residual of the original pencil.
    pub residual_tolerance: f64,
    /// Retain finite nonzero-beta modes outside propagating power admission.
    pub admit_evanescent: bool,
    /// Largest free-DOF count to factor with dense LU.
    pub dense_limit: usize,
    /// Number of workers for deterministic FEM operations.
    pub threads: usize,
}

impl Default for ModeOptions {
    fn default() -> Self {
        Self {
            target_beta_squared: ZERO,
            candidates: 4,
            modes: 1,
            power_w: 1.0,
            residual_tolerance: 1e-10,
            admit_evanescent: false,
            dense_limit: 4000,
            threads: 1,
        }
    }
}

/// An eigenmode with peak-phasor fields and a fixed coefficient phase.
///
/// Modes admitted outside positive propagating power normalization retain
/// their unit free coefficient norm.
#[derive(Clone, Debug)]
pub struct WaveguideMode {
    /// Propagation constant, with nonnegative real part.
    pub beta: C64,
    /// Negative of the generalized eigenvalue.
    pub beta_squared: C64,
    /// Frequency in hertz.
    pub frequency_hz: f64,
    /// Full-numbering coefficients of beta times the transverse electric field.
    pub u: Vec<C64>,
    /// Full-numbering coefficients of minus j times the axial electric field.
    pub p: Vec<C64>,
    /// Complex power including the peak-phasor factor of one half.
    pub power: C64,
    /// Relative residual in the original pencil.
    pub relative_residual: f64,
    /// Index of the largest coefficient in the combined free numbering.
    pub pivot: usize,
}

/// Admitted modes in increasing distance from the target beta squared.
#[derive(Debug)]
pub struct ModeSet {
    /// Transverse DOF map.
    pub hcurl: DofMap,
    /// Longitudinal DOF map.
    pub h1: DofMap,
    /// Admitted modes.
    pub modes: Vec<WaveguideMode>,
    /// Reasons for rejected candidates, in search order.
    pub rejected: Vec<String>,
    /// Dimension of the restricted pencil.
    pub free_dofs: usize,
    /// Name of the shifted factorization.
    pub path: String,
}

fn invalid(message: &str) -> FemError {
    FemError::Invalid(message.into())
}

fn omega(frequency: f64) -> Result<f64> {
    let omega = TAU * frequency;
    if !omega.is_finite() || omega <= 0.0 {
        return Err(invalid(
            "waveguide frequency must give a finite positive omega",
        ));
    }
    Ok(omega)
}

/// Triangle geometry for the basis evaluators.
pub(super) struct Element {
    gids: [u32; 3],
    /// Affine map of the triangle.
    pub(super) affine: TriAffine,
}

impl Element {
    /// Read triangle connectivity and construct its positive affine map.
    pub(super) fn new(mesh: &TriMesh2, t: usize) -> Result<Self> {
        let &gids = mesh
            .tris
            .get(t)
            .ok_or_else(|| invalid("triangle index out of range"))?;
        let point = |i: usize| {
            mesh.points
                .get(gids[i] as usize)
                .copied()
                .ok_or_else(|| invalid("triangle vertex index out of range"))
        };
        Ok(Self {
            gids,
            affine: TriAffine::new([point(0)?, point(1)?, point(2)?])?,
        })
    }
}

struct Basis {
    u_order: TriOrders,
    p_order: TriOrders,
    u: Vec<Point2>,
    curl: Vec<f64>,
    p: Vec<f64>,
    grad: Vec<Point2>,
}

impl Basis {
    fn new(hcurl: &DofMap, h1: &DofMap, t: usize) -> Result<Self> {
        let order = |map: &DofMap| {
            map.elem_orders
                .get(t)
                .map(tri_orders)
                .ok_or_else(|| invalid("triangle index out of range in mode DOF map"))
        };
        let u_order = order(hcurl)?;
        let p_order = order(h1)?;
        let nu = hcurl_tri_ndof(NED2, &u_order)?;
        let np = h1_tri_ndof(&p_order)?;
        Ok(Self {
            u_order,
            p_order,
            u: vec![[0.0; 2]; nu],
            curl: vec![0.0; nu],
            p: vec![0.0; np],
            grad: vec![[0.0; 2]; np],
        })
    }

    fn eval(&mut self, element: &Element, lambda: [f64; 3]) -> Result<()> {
        hcurl_tri_eval(
            NED2,
            &self.u_order,
            &element.gids,
            &element.affine,
            lambda,
            &mut self.u,
            &mut self.curl,
        )?;
        h1_tri_eval(
            &self.p_order,
            &element.gids,
            &element.affine,
            lambda,
            &mut self.p,
            &mut self.grad,
        )
    }
}

fn local_dofs(map: &DofMap, t: usize, count: usize) -> Result<&[u32]> {
    let dofs = map
        .elem_ptr
        .get(t..=t + 1)
        .and_then(|ptr| map.elem_dofs.get(ptr[0]..ptr[1]))
        .filter(|dofs| dofs.len() == count);
    dofs.ok_or_else(|| invalid("triangle DOF map does not match basis size"))
}

fn material(problem: &ModeProblem<'_>, t: usize) -> Result<ModeMaterial> {
    let Some(&mat) = problem
        .mesh
        .tri_region
        .get(t)
        .and_then(|&region| problem.materials.get(region as usize))
    else {
        return Err(invalid("missing waveguide material for triangle"));
    };
    if !mat.eps.is_finite() || !mat.mu_r.is_finite() || mat.mu_r <= 0.0 {
        return Err(invalid(
            "waveguide material needs finite eps and positive finite mu_r",
        ));
    }
    Ok(mat)
}

fn dot2(a: Point2, b: Point2) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

/// Read a labelled edge and its unique material-side triangle and local edge.
pub(super) fn exterior_edge(problem: &ModeProblem<'_>, edge: usize) -> Result<(usize, usize)> {
    let (mesh, topo) = (problem.mesh, problem.topo);
    let Some((&vertices, &id)) = mesh
        .boundary_edges
        .get(edge)
        .zip(topo.boundary_edge_index.get(edge))
    else {
        return Err(invalid("boundary-edge index out of range"));
    };
    let mut key = vertices;
    key.sort_unstable();
    let id_num = id as usize;
    if topo.edges.get(id_num) != Some(&key) || key[0] == key[1] {
        return Err(invalid("boundary edge does not match topology"));
    }
    let Some(&[t, NONE]) = topo.edge_tris.get(id_num) else {
        return Err(invalid(
            "boundary edge must have exactly one material-side triangle",
        ));
    };
    let t = t as usize;
    let Some(local) = topo
        .tri_edges
        .get(t)
        .and_then(|row| row.iter().position(|&e| e == id))
    else {
        return Err(invalid(
            "boundary edge is missing from its material-side triangle",
        ));
    };
    let gids = mesh
        .tris
        .get(t)
        .ok_or_else(|| invalid("boundary triangle index out of range"))?;
    let mut actual = TRI_EDGES[local].map(|v| gids[v]);
    actual.sort_unstable();
    if actual != key {
        return Err(invalid("boundary edge vertices do not match triangle"));
    }
    Ok((t, local))
}

#[derive(Clone, Copy)]
struct Surface {
    local_edge: usize,
    coefficient: C64,
}

type Pencils = (Csr<C64>, Csr<C64>, DofMap, DofMap);

// The space builder verifies edge connectivity and label indices. Check the
// reverse incidence used to distinguish wall edges from material interfaces.
fn validate_wall_topology(topo: &Topology2) -> Result<()> {
    let mut incidence = vec![[NONE; 2]; topo.edges.len()];
    for (t, row) in topo.tri_edges.iter().enumerate() {
        let t = u32::try_from(t)
            .ok()
            .filter(|&t| t != NONE)
            .ok_or_else(|| invalid("triangle index exceeds waveguide topology range"))?;
        for &edge in row {
            let owners = &mut incidence[edge as usize];
            match *owners {
                [NONE, NONE] => owners[0] = t,
                [first, NONE] if first != t => owners[1] = t,
                _ => return Err(invalid("invalid waveguide triangle incidence at edge")),
            }
        }
    }
    if incidence != topo.edge_tris {
        return Err(invalid(
            "waveguide topology edge incidence does not match triangles",
        ));
    }
    let mut labelled = vec![false; incidence.len()];
    for &edge in &topo.boundary_edge_index {
        if std::mem::replace(&mut labelled[edge as usize], true) {
            return Err(invalid("duplicate waveguide boundary edge"));
        }
    }
    if incidence
        .iter()
        .zip(labelled)
        .any(|(owners, labelled)| owners[1] == NONE && !labelled)
    {
        return Err(invalid("missing wall label on an exterior waveguide edge"));
    }
    Ok(())
}

/// Assemble the complex-symmetric free-DOF pencil A x = -beta^2 B x.
///
/// Product ordering places free H(curl) coefficients before free H1 coefficients.
pub fn mode_pencil(p: &ModeProblem<'_>, threads: usize) -> Result<Pencils> {
    par::with_threads(threads, || assemble(p))?
}

fn assemble(p: &ModeProblem<'_>) -> Result<Pencils> {
    let omega = omega(p.frequency_hz)?;
    let k0_squared = (omega * EPS0) * (omega * MU0);
    if !k0_squared.is_finite() || k0_squared == 0.0 {
        return Err(invalid(
            "waveguide frequency gives an invalid vacuum wavenumber",
        ));
    }
    if p.walls.len() != p.mesh.boundary_names.len() {
        return Err(invalid("supply a wall kind for each boundary label"));
    }
    if p.materials.len() != p.mesh.region_names.len() {
        return Err(invalid("supply material parameters for each region"));
    }
    let mut pec = Vec::new();
    let mut admittance = Vec::with_capacity(p.walls.len());
    for (label, wall) in p.walls.iter().enumerate() {
        let coefficient = match *wall {
            WallKind::Pec => {
                pec.push(
                    u32::try_from(label).map_err(|_| invalid("boundary label index overflow"))?,
                );
                ZERO
            }
            WallKind::Pmc => ZERO,
            WallKind::Impedance(z) => {
                if !z.is_finite() || z == ZERO {
                    return Err(invalid("wall impedance must be finite and nonzero"));
                }
                let coefficient = J * (omega * MU0) / z;
                if !coefficient.is_finite() {
                    return Err(invalid("nonfinite surface admittance"));
                }
                coefficient
            }
        };
        admittance.push(coefficient);
    }
    let (hcurl, h1) = build_tri_spaces(p.mesh, p.topo, p.order, &pec)?;
    validate_wall_topology(p.topo)?;
    let mut surfaces = vec![Vec::new(); p.mesh.tris.len()];
    for (edge, &label) in p.mesh.boundary_label.iter().enumerate() {
        let wall = p.walls[label as usize];
        if matches!(wall, WallKind::Pmc) {
            continue;
        }
        let (t, local_edge) = exterior_edge(p, edge)?;
        if matches!(wall, WallKind::Impedance(_)) {
            surfaces[t].push(Surface {
                local_edge,
                coefficient: admittance[label as usize],
            });
        }
    }

    let (u_free, u_full) = free_numbering(&hcurl);
    let (mut p_free, p_full) = free_numbering(&h1);
    let n = u_full.len() + p_full.len();
    if n >= NONE as usize {
        return Err(FemError::Refused(
            "waveguide free DOF count exceeds u32 indexing".into(),
        ));
    }
    for i in p_free.iter_mut().filter(|i| **i != NONE) {
        *i += u_full.len() as u32;
    }
    let degree = 2 * u32::from(p.order) + 2;
    let assembly = PencilAssembly {
        p,
        hcurl: &hcurl,
        h1: &h1,
        u_free,
        p_free,
        k0_squared,
        area_rule: tri_rule(degree)?,
        edge_rule: seg_rule(degree)?,
    };
    let chunks = par::map_chunks(p.mesh.tris.len(), 32, |range| -> Result<_> {
        let mut triplets = PencilTriplets::default();
        for t in range {
            assembly.element(t, &surfaces[t], &mut triplets)?;
        }
        Ok(triplets)
    });
    let mut entries = PencilTriplets::default();
    for chunk in chunks {
        let chunk: PencilTriplets = chunk?;
        entries.a.extend(chunk.a);
        entries.b.extend(chunk.b);
    }
    let a = symmetric_csr(n, entries.a)?;
    let b = symmetric_csr(n, entries.b)?;
    Ok((a, b, hcurl, h1))
}

#[derive(Default)]
struct PencilTriplets {
    a: Vec<(u32, u32, C64)>,
    b: Vec<(u32, u32, C64)>,
}

fn symmetric_csr(n: usize, mut entries: Vec<(u32, u32, C64)>) -> Result<Csr<C64>> {
    entries.sort_by_key(|&(i, j, _)| (i, j));
    let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
    for group in entries.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let (i, j, _) = group[0];
        let value: C64 = group.iter().map(|e| e.2).sum();
        if value == ZERO {
            continue;
        }
        rows.push(i);
        cols.push(j);
        values.push(value);
        if i != j {
            rows.push(j);
            cols.push(i);
            values.push(value);
        }
    }
    let matrix = Csr::from_triplets(n, n, &rows, &cols, &values)?;
    if !matrix.all_finite() {
        return Err(FemError::Numerical("nonfinite waveguide pencil".into()));
    }
    Ok(matrix)
}

struct PencilAssembly<'a, 'mesh> {
    p: &'a ModeProblem<'mesh>,
    hcurl: &'a DofMap,
    h1: &'a DofMap,
    u_free: Vec<u32>,
    p_free: Vec<u32>,
    k0_squared: f64,
    area_rule: Rule2,
    edge_rule: Rule1,
}

impl PencilAssembly<'_, '_> {
    fn element(&self, t: usize, surfaces: &[Surface], triplets: &mut PencilTriplets) -> Result<()> {
        let element = Element::new(self.p.mesh, t)?;
        let m = material(self.p, t)?;
        let mut basis = Basis::new(self.hcurl, self.h1, t)?;
        let nu = basis.u.len();
        let np = basis.p.len();
        let u = local_dofs(self.hcurl, t, nu)?;
        let p = local_dofs(self.h1, t, np)?;
        let active_u: Vec<_> = active(u, &self.u_free).collect();
        let active_p: Vec<_> = active(p, &self.p_free).collect();
        let n = nu + np;
        let mut mass = vec![0.0; n * n];
        let mut energy = vec![0.0; n * n];
        for (&lambda, &weight) in self.area_rule.points.iter().zip(&self.area_rule.weights) {
            basis.eval(&element, lambda)?;
            let w = weight * element.affine.det_j;
            for (ii, &(i, _)) in active_u.iter().enumerate() {
                for &(j, _) in &active_u[ii..] {
                    mass[i * n + j] += w * dot2(basis.u[i], basis.u[j]);
                    energy[i * n + j] += w * basis.curl[i] * basis.curl[j];
                }
                for &(j, _) in &active_p {
                    energy[i * n + nu + j] += w * dot2(basis.u[i], basis.grad[j]);
                }
            }
            for (ii, &(i, _)) in active_p.iter().enumerate() {
                for &(j, _) in &active_p[ii..] {
                    mass[(nu + i) * n + nu + j] += w * basis.p[i] * basis.p[j];
                    energy[(nu + i) * n + nu + j] += w * dot2(basis.grad[i], basis.grad[j]);
                }
            }
        }

        let mut wall = vec![ZERO; n * n];
        for &surface in surfaces {
            self.surface(&element, &mut basis, surface, &mut wall)?;
        }

        let eps = m.eps * self.k0_squared;
        let inv_mu = 1.0 / m.mu_r;
        for (ii, &(i, row)) in active_u.iter().enumerate() {
            for &(j, col) in &active_u[ii..] {
                let slot = i * n + j;
                push(
                    &mut triplets.a,
                    row,
                    col,
                    wall[slot] + energy[slot] * inv_mu - eps * mass[slot],
                );
                push(
                    &mut triplets.b,
                    row,
                    col,
                    C64::new(mass[slot] * inv_mu, 0.0),
                );
            }
            for &(j, col) in &active_p {
                push(
                    &mut triplets.b,
                    row,
                    col,
                    C64::new(energy[i * n + nu + j] * inv_mu, 0.0),
                );
            }
        }
        for (ii, &(i, row)) in active_p.iter().enumerate() {
            for &(j, col) in &active_p[ii..] {
                let slot = (nu + i) * n + nu + j;
                push(
                    &mut triplets.b,
                    row,
                    col,
                    wall[slot] + energy[slot] * inv_mu - eps * mass[slot],
                );
            }
        }
        Ok(())
    }

    fn surface(
        &self,
        element: &Element,
        basis: &mut Basis,
        surface: Surface,
        matrix: &mut [C64],
    ) -> Result<()> {
        let [a, b] = TRI_EDGES[surface.local_edge];
        let [x, y] = [a, b].map(|i| element.affine.vertices[i]);
        let delta = [y[0] - x[0], y[1] - x[1]];
        let length = delta[0].hypot(delta[1]);
        if !length.is_finite() || length == 0.0 {
            return Err(FemError::Geometry("invalid impedance edge length".into()));
        }
        let tangent = delta.map(|v| v / length);
        let nu = basis.u.len();
        let n = nu + basis.p.len();
        let mut trace = vec![0.0; nu];
        for (&[s, t], &weight) in self.edge_rule.points.iter().zip(&self.edge_rule.weights) {
            let mut lambda = [0.0; 3];
            lambda[a] = s;
            lambda[b] = t;
            basis.eval(element, lambda)?;
            for (trace, &u) in trace.iter_mut().zip(&basis.u) {
                *trace = dot2(tangent, u);
            }
            let w = length * weight;
            for (offset, values) in [(0, trace.as_slice()), (nu, basis.p.as_slice())] {
                for (i, &a) in values.iter().enumerate() {
                    for (j, &b) in values.iter().enumerate().skip(i) {
                        matrix[(offset + i) * n + offset + j] += surface.coefficient * (w * a * b);
                    }
                }
            }
        }
        Ok(())
    }
}

fn active<'a>(dofs: &'a [u32], free: &'a [u32]) -> impl Iterator<Item = (usize, u32)> + 'a {
    dofs.iter().enumerate().filter_map(|(i, &full)| {
        let index = free[full as usize];
        (index != NONE).then_some((i, index))
    })
}

fn push(entries: &mut Vec<(u32, u32, C64)>, i: u32, j: u32, value: C64) {
    if value != ZERO {
        entries.push((i.min(j), i.max(j), value));
    }
}

fn factor(shifted: &Csr<C64>, limit: usize) -> Result<Box<dyn LinearSolver<C64>>> {
    if shifted.nrows <= limit {
        return DenseFactory { max_n: limit }.factor(shifted);
    }
    #[cfg(feature = "harp-lu")]
    {
        // The external factorization uses a fixed worker count.
        crate::solve::direct::HarpLuFactory {
            threads: 1,
            ..Default::default()
        }
        .factor(shifted)
    }
    #[cfg(not(feature = "harp-lu"))]
    Err(FemError::Refused(format!(
        "waveguide pencil of {} free DOFs exceeds dense limit {limit}; enable harp-lu",
        shifted.nrows
    )))
}

/// Solve for modes near the supplied target using general complex shift-invert.
pub fn solve_modes(p: &ModeProblem<'_>, o: &ModeOptions) -> Result<ModeSet> {
    if !o.target_beta_squared.is_finite() {
        return Err(invalid("target beta squared must be finite"));
    }
    if !o.power_w.is_finite() || o.power_w <= 0.0 {
        return Err(invalid("incident power must be finite and positive"));
    }
    if !o.residual_tolerance.is_finite() || o.residual_tolerance <= 0.0 {
        return Err(invalid(
            "eigen residual tolerance must be finite and positive",
        ));
    }
    if o.modes == 0 || o.modes > o.candidates {
        return Err(invalid("require 0 < modes <= candidates"));
    }
    par::with_threads(o.threads, || solve(p, o))?
}

fn solve(p: &ModeProblem<'_>, o: &ModeOptions) -> Result<ModeSet> {
    let (a, b, hcurl, h1) = assemble(p)?;
    let n = a.nrows;
    if n.saturating_sub(o.candidates) <= 2 {
        return Err(FemError::Refused(
            "too few free DOFs for requested eigenpairs".into(),
        ));
    }
    let shifted = a.add_scaled(C64::new(1.0, 0.0), &b, o.target_beta_squared)?;
    let inverse = factor(&shifted, o.dense_limit)?;
    let mut opts = EigenOptions::new(o.candidates);
    opts.tol = opts.tol.min(o.residual_tolerance * 0.01).max(f64::EPSILON);
    let eig = shift_invert_eigs(
        &a,
        &b,
        inverse.as_ref(),
        -o.target_beta_squared,
        &opts,
        None,
    )?;
    let mut set = ModeSet {
        hcurl,
        h1,
        modes: Vec::new(),
        rejected: Vec::new(),
        free_dofs: n,
        path: inverse.name().into(),
    };
    let (_, u_full) = free_numbering(&set.hcurl);
    let (_, p_full) = free_numbering(&set.h1);
    let mut ax = vec![ZERO; n];
    let mut bx = vec![ZERO; n];
    for pair in eig.pairs {
        let beta_squared = -pair.value;
        let mut beta = beta_squared.sqrt();
        if beta.re < 0.0 {
            beta = -beta;
        }
        let scale = beta.norm().max(1.0);
        let propagating = beta.re > 1e-10 * scale && beta.im <= 1e-9 * scale;
        if !beta.is_finite() || beta.norm() < 1e-12 || (!propagating && !o.admit_evanescent) {
            set.rejected.push("nonpropagating".into());
            continue;
        }

        let x = &pair.vector;
        a.matvec(x, &mut ax)?;
        b.matvec(x, &mut bx)?;
        let denominator = norm2(&ax) + beta_squared.norm() * norm2(&bx);
        for (a, b) in ax.iter_mut().zip(&bx) {
            *a += beta_squared * b;
        }
        let relative_residual = norm2(&ax) / denominator;
        if !denominator.is_finite()
            || !relative_residual.is_finite()
            || relative_residual > o.residual_tolerance
        {
            set.rejected.push("eigen_residual".into());
            continue;
        }

        let pivot = (1..x.len()).fold(0, |i, j| {
            if x[j].norm_sqr() > x[i].norm_sqr() {
                j
            } else {
                i
            }
        });
        let phase = x[pivot].conj() / x[pivot].norm();
        let mut mode = WaveguideMode {
            beta,
            beta_squared,
            frequency_hz: p.frequency_hz,
            u: expand(set.hcurl.ndof, &u_full, &x[..u_full.len()], phase),
            p: expand(set.h1.ndof, &p_full, &x[u_full.len()..], phase),
            power: ZERO,
            relative_residual,
            pivot,
        };
        let power = match integrated_power(p, &set, &mode) {
            Ok(power) => power,
            Err(FemError::Numerical(_)) => {
                set.rejected.push("nonfinite_mode_power".into());
                continue;
            }
            Err(error) => return Err(error),
        };
        if power.re <= 0.0 && !o.admit_evanescent {
            set.rejected.push("nonpositive_incident_power".into());
            continue;
        }
        if propagating && power.re > 0.0 {
            let factor = o.power_w.sqrt() / power.re.sqrt();
            for coefficient in mode.u.iter_mut().chain(&mut mode.p) {
                *coefficient *= factor;
            }
            mode.power = integrated_power(p, &set, &mode)?;
            if (mode.power.re - o.power_w).abs() > 1e-9 * o.power_w {
                return Err(FemError::Numerical(
                    "mode power normalization failed".into(),
                ));
            }
        } else {
            mode.power = power;
        }
        set.modes.push(mode);
        if set.modes.len() == o.modes {
            return Ok(set);
        }
    }
    Err(FemError::Refused(format!(
        "insufficient admitted modes: wanted {}, found {}; rejected {:?}",
        o.modes,
        set.modes.len(),
        set.rejected
    )))
}

fn expand(n: usize, full: &[u32], x: &[C64], phase: C64) -> Vec<C64> {
    let mut out = vec![ZERO; n];
    for (&i, &value) in full.iter().zip(x) {
        out[i as usize] = value * phase;
    }
    out
}

/// Select a mode and verify the coefficient arrays match the product maps.
pub(super) fn checked_mode(set: &ModeSet, mode: usize) -> Result<&WaveguideMode> {
    let mode = set
        .modes
        .get(mode)
        .ok_or_else(|| invalid("mode index out of range"))?;
    if mode.u.len() != set.hcurl.ndof || mode.p.len() != set.h1.ndof {
        return Err(invalid("mode coefficient lengths do not match DOF maps"));
    }
    Ok(mode)
}

/// Local data and scratch buffers for repeated field evaluations.
pub(super) struct FieldElement {
    element: Element,
    basis: Basis,
    u: Vec<C64>,
    p: Vec<C64>,
    inv_beta: C64,
    h_scale: f64,
}

impl FieldElement {
    /// Gather an element's coefficients and physical scales.
    pub(super) fn new(
        problem: &ModeProblem<'_>,
        set: &ModeSet,
        mode: &WaveguideMode,
        t: usize,
        element: Element,
    ) -> Result<Self> {
        let basis = Basis::new(&set.hcurl, &set.h1, t)?;
        let gather = |map, n, x: &[C64]| {
            local_dofs(map, t, n)?
                .iter()
                .map(|&i| {
                    x.get(i as usize)
                        .copied()
                        .ok_or_else(|| invalid("mode DOF index out of range"))
                })
                .collect::<Result<Vec<_>>>()
        };
        let u = gather(&set.hcurl, basis.u.len(), &mode.u)?;
        let p = gather(&set.h1, basis.p.len(), &mode.p)?;
        if mode.frequency_hz != problem.frequency_hz || !mode.beta.is_finite() || mode.beta == ZERO
        {
            return Err(invalid(
                "mode needs finite nonzero beta and matching frequency",
            ));
        }
        let inv_beta = C64::new(1.0, 0.0) / mode.beta;
        let h_scale = 1.0 / (omega(mode.frequency_hz)? * MU0 * material(problem, t)?.mu_r);
        Ok(Self {
            element,
            basis,
            u,
            p,
            inv_beta,
            h_scale,
        })
    }

    /// Evaluate full E and H phasors on this material side.
    pub(super) fn fields(&mut self, lambda: [f64; 3]) -> Result<([C64; 3], [C64; 3])> {
        self.basis.eval(&self.element, lambda)?;
        let (mut u, mut curl, mut p, mut grad) = ([ZERO; 2], ZERO, ZERO, [ZERO; 2]);
        for ((&coef, &val), &c) in self.u.iter().zip(&self.basis.u).zip(&self.basis.curl) {
            u[0] += coef * val[0];
            u[1] += coef * val[1];
            curl += coef * c;
        }
        for ((&coef, &val), &g) in self.p.iter().zip(&self.basis.p).zip(&self.basis.grad) {
            p += coef * val;
            grad[0] += coef * g[0];
            grad[1] += coef * g[1];
        }
        let e = [u[0] * self.inv_beta, u[1] * self.inv_beta, J * p];
        let h =
            [-(u[1] + grad[1]), u[0] + grad[0], J * curl * self.inv_beta].map(|v| v * self.h_scale);
        if e.iter().chain(&h).any(|&v| !v.is_finite()) {
            return Err(FemError::Numerical(
                "nonfinite waveguide mode fields".into(),
            ));
        }
        Ok((e, h))
    }
}

/// Evaluate the peak electric and magnetic phasors at a barycentric triangle point.
pub fn mode_fields_at(
    p: &ModeProblem<'_>,
    set: &ModeSet,
    mode: usize,
    t: usize,
    lambda: [f64; 3],
) -> Result<([C64; 3], [C64; 3])> {
    if lambda.iter().any(|&v| !(-1e-12..=1.0 + 1e-12).contains(&v))
        || (lambda.iter().sum::<f64>() - 1.0).abs() > 1e-12
    {
        return Err(invalid("invalid mode evaluation barycentric coordinates"));
    }
    let mode = checked_mode(set, mode)?;
    FieldElement::new(p, set, mode, t, Element::new(p.mesh, t)?)?.fields(lambda)
}
