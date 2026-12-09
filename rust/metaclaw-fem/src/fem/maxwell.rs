//! Affine H(curl) Maxwell forms and lossless cavity eigensolves.

use nalgebra::linalg::{Cholesky, SymmetricEigen};
use nalgebra::{DMatrix, DVector};
use std::f64::consts::TAU;

use super::assemble::{
    CurlCurlMassKernel, TangentialMassKernel, assemble_matrix, boundary_owners, color_and_pattern,
};
use super::materials::Material;
use super::space::{KIND_CELL, KIND_EDGE, KIND_FACE, free_numbering};
use super::tables::TableCache;
use super::{DofMap, FaceKernel, HCurlFamily};
use crate::mesh::{TRI_EDGES, TetMesh, Topology};
use crate::solve::eigen::EigenPair;
use crate::sparse::Csr;
use crate::{C64, EPS0, FemError, MU0, NONE, Result, par};

/// Physical condition associated with a mesh boundary label.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundaryKind {
    /// Perfect electric conductor with constrained tangential DOFs.
    Pec,
    /// Leontovich surface impedance in ohms.
    SurfaceImpedance(C64),
    /// Radiation admittance in siemens.
    RadiationAdmittance(C64),
    /// Port identifier for subsequent modal termination.
    Port(u32),
    /// Material interface with no explicit surface term.
    Interface,
}

/// Inputs for Maxwell assembly on a tetrahedral mesh.
pub struct MaxwellProblem<'a> {
    /// Geometry and region and boundary indices.
    pub mesh: &'a TetMesh,
    /// Incidence for this mesh.
    pub topo: &'a Topology,
    /// Driving frequency in hertz.
    pub frequency_hz: f64,
    /// H(curl) family used by the DOF map.
    pub family: HCurlFamily,
    /// Physical materials indexed by mesh region.
    pub materials: Vec<Material>,
    /// Boundary conditions indexed by mesh boundary label.
    pub boundaries: Vec<BoundaryKind>,
}

/// Return the PEC label indices in ascending order for the space specification.
pub fn dirichlet_labels(p: &MaxwellProblem<'_>) -> Vec<u32> {
    p.boundaries
        .iter()
        .enumerate()
        .filter_map(|(label, kind)| (*kind == BoundaryKind::Pec).then_some(label as u32))
        .collect()
}

fn validate(p: &MaxwellProblem<'_>, map: &DofMap) -> Result<()> {
    let mesh = p.mesh;
    let topo = p.topo;
    mesh.validate_basic()?;
    if p.materials.len() != mesh.region_names.len() {
        return Err(FemError::Invalid("every region needs one material".into()));
    }
    for material in &p.materials {
        material.validate()?;
    }
    if p.boundaries.len() != mesh.boundary_names.len() {
        return Err(FemError::Invalid(
            "unlabelled boundary condition: expected one kind per boundary label".into(),
        ));
    }
    for (name, kind) in mesh.boundary_names.iter().zip(&p.boundaries) {
        match *kind {
            BoundaryKind::SurfaceImpedance(z)
                if !z.is_finite() || z == C64::default() || z.re < 0.0 =>
            {
                return Err(FemError::Invalid(format!(
                    "boundary {name} needs a finite nonzero surface impedance with nonnegative real part"
                )));
            }
            BoundaryKind::RadiationAdmittance(y) if !y.is_finite() => {
                return Err(FemError::Invalid(format!(
                    "boundary {name} needs a finite radiation admittance"
                )));
            }
            _ => {}
        }
    }
    if map.elem_orders.len() != mesh.tets.len()
        || map.free.len() != map.ndof
        || map.dof_entity.len() != map.ndof
    {
        return Err(FemError::Invalid("Maxwell DOF map length mismatch".into()));
    }
    if topo.tet_edges.len() != mesh.tets.len()
        || topo.tet_faces.len() != mesh.tets.len()
        || topo.face_tets.len() != topo.faces.len()
        || topo.boundary_tri_face.len() != mesh.boundary_tris.len()
    {
        return Err(FemError::Invalid(
            "Maxwell mesh and topology size mismatch".into(),
        ));
    }

    let mut free_edges = vec![false; topo.edges.len()];
    let mut free_faces = vec![false; topo.faces.len()];
    for (&(kind, entity), &free) in map.dof_entity.iter().zip(&map.free) {
        let entity = entity as usize;
        let flag = match kind {
            KIND_EDGE => free_edges.get_mut(entity),
            KIND_FACE => free_faces.get_mut(entity),
            KIND_CELL if entity < mesh.tets.len() => continue,
            _ => None,
        }
        .ok_or_else(|| {
            FemError::Invalid(format!("invalid H(curl) DOF entity ({kind}, {entity})"))
        })?;
        *flag |= free;
    }

    // The topology's sorted edge roster serves as the edge-to-index lookup.
    if topo.edges.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(FemError::Invalid(
            "Maxwell topology edges must be sorted and unique".into(),
        ));
    }
    let mut labelled = vec![false; topo.faces.len()];
    for ((&tri, &label), &face) in mesh
        .boundary_tris
        .iter()
        .zip(&mesh.boundary_label)
        .zip(&topo.boundary_tri_face)
    {
        let mut vertices = tri;
        vertices.sort_unstable();
        let f = face as usize;
        if topo.faces.get(f) != Some(&vertices) {
            return Err(FemError::Invalid(
                "Maxwell boundary triangle does not match its topology face".into(),
            ));
        }
        let [owner, neighbor] = topo.face_tets[f];
        let owns_face = |tet: u32| {
            mesh.tets
                .get(tet as usize)
                .is_some_and(|gids| vertices.iter().all(|v| gids.contains(v)))
        };
        if !owns_face(owner) || (neighbor != NONE && (neighbor <= owner || !owns_face(neighbor))) {
            return Err(FemError::Invalid(
                "Maxwell boundary face has invalid topology owners".into(),
            ));
        }
        labelled[f] = true;
        if p.boundaries[label as usize] == BoundaryKind::Pec {
            let mut has_free = free_faces[f];
            for pair in TRI_EDGES {
                let edge = topo
                    .edges
                    .binary_search(&pair.map(|v| vertices[v]))
                    .map_err(|_| {
                        FemError::Invalid("Maxwell PEC face has a missing topology edge".into())
                    })?;
                has_free |= free_edges[edge];
            }
            if has_free {
                return Err(FemError::Invalid(format!(
                    "PEC boundary {} has free DOFs",
                    mesh.boundary_names[label as usize]
                )));
            }
        }
    }
    if let Some(f) = topo
        .face_tets
        .iter()
        .zip(labelled)
        .position(|(tets, has_label)| tets[1] == NONE && !has_label)
    {
        return Err(FemError::Invalid(format!(
            "unlabelled exterior topology face {f}"
        )));
    }
    Ok(())
}

fn prepare_tables(p: &MaxwellProblem<'_>, map: &DofMap) -> Result<(TableCache, u32)> {
    let pmax = map
        .elem_orders
        .iter()
        .flat_map(|orders| {
            orders
                .edge
                .into_iter()
                .chain(orders.face)
                .chain([orders.cell])
        })
        .max()
        .unwrap_or(0) as u32;
    let mut tables = TableCache::new(p.family, (2 * pmax).max(2));
    tables.prepare(&p.mesh.tets, &map.elem_orders)?;
    Ok((tables, pmax))
}

fn inverse_mu(p: &MaxwellProblem<'_>) -> Result<Vec<C64>> {
    p.mesh
        .tet_region
        .iter()
        .map(|&region| {
            let region = region as usize;
            let inverse = p.materials[region].mu_r.recip();
            if !inverse.is_finite() {
                return Err(FemError::Numerical(format!(
                    "inverse relative permeability for region {} is nonfinite",
                    p.mesh.region_names[region]
                )));
            }
            Ok(C64::new(inverse, 0.0))
        })
        .collect()
}

/// Assemble K - k0² M_eps and the surface terms with full DOF numbering.
/// PEC constraints are enforced when the caller restricts to free DOFs.
pub fn assemble_maxwell(p: &MaxwellProblem<'_>, map: &DofMap, threads: usize) -> Result<Csr<C64>> {
    if !p.frequency_hz.is_finite() || p.frequency_hz <= 0.0 {
        return Err(FemError::Invalid(
            "Maxwell frequency must be finite and positive".into(),
        ));
    }
    validate(p, map)?;
    let omega = TAU * p.frequency_hz;
    let k0_squared = omega.powi(2) * EPS0 * MU0;
    if !k0_squared.is_finite() {
        return Err(FemError::Numerical(
            "nonfinite Maxwell vacuum wavenumber squared".into(),
        ));
    }
    let region_mass = p
        .materials
        .iter()
        .map(|material| Ok(material.epsilon(p.frequency_hz)? * -k0_squared))
        .collect::<Result<Vec<_>>>()?;
    let mass_coeff: Vec<_> = p
        .mesh
        .tet_region
        .iter()
        .map(|&r| region_mass[r as usize])
        .collect();
    let curl_coeff = inverse_mu(p)?;

    let omega_mu = omega * MU0;
    let j_omega_mu = C64::new(0.0, omega_mu);
    let mut triangles = Vec::new();
    let mut coeff = vec![C64::default(); p.mesh.boundary_tris.len()];
    for (b, (&label, value)) in p.mesh.boundary_label.iter().zip(&mut coeff).enumerate() {
        *value = match p.boundaries[label as usize] {
            BoundaryKind::SurfaceImpedance(z) => {
                // Scale the denominator before forming its squared magnitude.
                let scale = z.re.abs().max(z.im.abs());
                let unit = z / scale;
                (C64::new(unit.im, unit.re) / unit.norm_sqr()) * (omega_mu / scale)
            }
            BoundaryKind::RadiationAdmittance(y) => j_omega_mu * y,
            _ => continue,
        };
        triangles.push(u32::try_from(b).map_err(|_| {
            FemError::Refused("Maxwell boundary triangle index exceeds u32".into())
        })?);
    }

    par::with_threads(threads, || {
        let (tables, pmax) = prepare_tables(p, map)?;
        let plan = color_and_pattern(map)?;
        let volume = CurlCurlMassKernel {
            mesh: p.mesh,
            map,
            tables: &tables,
            curl_coeff: &curl_coeff,
            mass_coeff: &mass_coeff,
        };
        let boundary = TangentialMassKernel {
            mesh: p.mesh,
            map,
            family: p.family,
            coeff: &coeff,
            rule_degree: 2 * pmax + 2,
        };
        let faces: [(&[u32], &dyn FaceKernel); 1] = [(&triangles, &boundary)];
        assemble_matrix(
            &plan,
            map,
            Some(&volume),
            &faces,
            &boundary_owners(p.topo),
            threads,
        )
    })?
}

/// Assemble the lossless cavity pencil K x = k² M x with full DOF numbering.
pub fn assemble_cavity_pencil(
    p: &MaxwellProblem<'_>,
    map: &DofMap,
    threads: usize,
) -> Result<(Csr<C64>, Csr<C64>)> {
    validate(p, map)?;
    for (name, material) in p.mesh.region_names.iter().zip(&p.materials) {
        if material.loss_tangent != 0.0 || material.conductivity_s_m != 0.0 {
            return Err(FemError::Refused(format!(
                "cavity region {name} has material loss"
            )));
        }
    }
    let curl_coeff = inverse_mu(p)?;
    par::with_threads(threads, || {
        let (tables, _) = prepare_tables(p, map)?;
        let plan = color_and_pattern(map)?;
        let zeros = vec![C64::default(); p.mesh.tets.len()];
        let mass_coeff: Vec<_> = p
            .mesh
            .tet_region
            .iter()
            .map(|&r| C64::new(p.materials[r as usize].epsilon_r, 0.0))
            .collect();
        let stiffness = CurlCurlMassKernel {
            mesh: p.mesh,
            map,
            tables: &tables,
            curl_coeff: &curl_coeff,
            mass_coeff: &zeros,
        };
        let mass = CurlCurlMassKernel {
            curl_coeff: &zeros,
            mass_coeff: &mass_coeff,
            ..stiffness
        };
        let k = assemble_matrix(&plan, map, Some(&stiffness), &[], &[], threads)?;
        let m = assemble_matrix(&plan, map, Some(&mass), &[], &[], threads)?;
        Ok((k, m))
    })?
}

/// Extract the rows and columns of the free DOFs in ascending order.
pub fn restrict_free(a: &Csr<C64>, map: &DofMap) -> Result<Csr<C64>> {
    if a.nrows != map.ndof || a.ncols != map.ndof || map.free.len() != map.ndof {
        return Err(FemError::Invalid(
            "matrix and free-DOF dimensions differ".into(),
        ));
    }
    if u32::try_from(map.ndof).is_err() {
        return Err(FemError::Refused("DOF count exceeds u32 numbering".into()));
    }
    let (_, free) = free_numbering(map);
    a.submatrix(&free, &free)
}

/// Maximum relative residual against the original cavity pencil (O6).
pub const CAVITY_RESIDUAL_LIMIT: f64 = 1e-10;

/// Spectrum selection for a lossless cavity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CavityTarget {
    /// The lowest positive modes. A sparse solve requires 0 < shift < lambda_1.
    /// The dense path only uses the shift for input validation.
    Lowest {
        /// Prescribed shift for the sparse factorization.
        shift: f64,
    },
    /// The modes closest to the shift, with multiplicity, in a closed positive band.
    /// The shift must belong to the band. A singular factorization is a numerical error.
    Interior {
        /// Prescribed shift, also used to rank candidates by absolute distance.
        shift: f64,
        /// Inclusive lower band endpoint.
        lower: f64,
        /// Inclusive upper band endpoint.
        upper: f64,
    },
}

impl CavityTarget {
    #[cfg(feature = "harp-lu")]
    fn shift(self) -> f64 {
        match self {
            Self::Lowest { shift } | Self::Interior { shift, .. } => shift,
        }
    }

    fn validate(self) -> Result<()> {
        match self {
            Self::Lowest { shift } if shift.is_finite() => Ok(()),
            Self::Interior {
                shift,
                lower,
                upper,
            } if lower.is_finite() && upper.is_finite() && 0.0 < lower
                && lower <= shift && shift <= upper => Ok(()),
            _ => Err(FemError::Invalid(
                "cavity target needs a finite shift and an ordered positive interior band containing the shift".into(),
            )),
        }
    }

    fn priority(self, value: f64) -> Option<f64> {
        if !value.is_finite() || value <= 0.0 {
            return None;
        }
        match self {
            Self::Lowest { .. } => Some(value),
            Self::Interior {
                shift,
                lower,
                upper,
            } => {
                // Allow rounding at closed endpoints after the eigensolve and
                // the Rayleigh quotient independently round the same value.
                let slack = 32.0 * f64::EPSILON;
                (value >= lower - slack * lower && value <= upper + slack * upper)
                    .then_some((value - shift).abs())
            }
        }
    }
}

/// Sorted cavity eigenvalues and verified residuals.
pub struct CavityEigen {
    /// Eigenvalues k² in ascending order.
    pub values: Vec<f64>,
    /// Relative original-pencil residual for each eigenvalue.
    pub residuals: Vec<f64>,
    /// Gradient null-space dimension on the dense path.
    pub null_count: Option<usize>,
    /// Solver path used.
    pub path: String,
}

/// Certified eigenpairs of an already free-restricted cavity pencil.
pub struct CavityEigenpairs {
    /// Positive eigenpairs in ascending order, with Euclidean unit vectors
    /// in the pencil's numbering and residuals measured against its K and M.
    pub pairs: Vec<EigenPair>,
    /// Gradient null-space dimension, when the dense path determines it.
    pub null_count: Option<usize>,
    /// Total positive dimension across the whole spectrum, when known.
    pub physical_count: Option<usize>,
    /// Solver path used.
    pub path: String,
}

impl CavityEigenpairs {
    /// Discard vectors and retain the values and original-pencil certificates.
    pub fn into_summary(self) -> CavityEigen {
        let (values, residuals) = self
            .pairs
            .into_iter()
            .map(|pair| (pair.value.re, pair.relative_residual))
            .unzip();
        CavityEigen {
            values,
            residuals,
            null_count: self.null_count,
            path: self.path,
        }
    }
}

/// Solve for the lowest positive modes of an already free-restricted cavity pencil.
/// Above dense_limit, sigma must lie strictly between zero and the first positive mode.
pub fn cavity_eigenvalues(
    k: &Csr<C64>,
    m: &Csr<C64>,
    nev: usize,
    sigma: f64,
    dense_limit: usize,
) -> Result<CavityEigen> {
    Ok(cavity_eigenpairs(
        k,
        m,
        nev,
        CavityTarget::Lowest { shift: sigma },
        dense_limit,
    )?
    .into_summary())
}

/// Solve an already free-restricted real symmetric cavity pencil with PSD K
/// and positive definite M. Use dense Cholesky reduction through dense_limit
/// and gradient-filtered block shift-invert at the prescribed shift above it.
/// On the dense path the result may contain fewer than nev pairs if the whole
/// eligible spectrum is smaller. The sparse path requires nev certified pairs.
/// An interior solve supplies candidate vectors and does not certify a band count.
pub fn cavity_eigenpairs(
    k: &Csr<C64>,
    m: &Csr<C64>,
    nev: usize,
    target: CavityTarget,
    dense_limit: usize,
) -> Result<CavityEigenpairs> {
    target.validate()?;
    if nev == 0 {
        return Err(FemError::Invalid("cavity nev must be positive".into()));
    }
    if k.nrows <= dense_limit {
        validate_cavity_pencil(k, m)?;
        dense_cavity(k, m, nev, target)
    } else {
        sparse_cavity(k, m, nev, target)
    }
}

fn validate_cavity_pencil(k: &Csr<C64>, m: &Csr<C64>) -> Result<()> {
    let n = k.nrows;
    if k.ncols != n || m.nrows != n || m.ncols != n {
        return Err(FemError::Invalid(
            "cavity pencil requires equally sized square matrices".into(),
        ));
    }
    validate_real_symmetric(k, "K")?;
    validate_real_symmetric(m, "M")
}

fn validate_real_symmetric(a: &Csr<C64>, name: &str) -> Result<()> {
    a.validate()?;
    for (row, offsets) in a.indptr.windows(2).enumerate() {
        for p in offsets[0]..offsets[1] {
            let value = a.data[p];
            if !value.is_finite() || value.im != 0.0 || value != a.get(a.indices[p] as usize, row) {
                return Err(FemError::Refused(format!(
                    "cavity matrix {name} must be finite and real symmetric"
                )));
            }
        }
    }
    Ok(())
}

fn dense_cavity(
    k: &Csr<C64>,
    m: &Csr<C64>,
    nev: usize,
    target: CavityTarget,
) -> Result<CavityEigenpairs> {
    let n = k.nrows;
    let mut result = CavityEigenpairs {
        pairs: Vec::new(),
        null_count: Some(n),
        physical_count: Some(0),
        path: "dense_cholesky".into(),
    };
    if n == 0 {
        return Ok(result);
    }
    let dense = |a: &Csr<C64>| -> Result<DMatrix<f64>> {
        let row_major = a.to_dense()?;
        Ok(DMatrix::from_fn(n, n, |i, j| row_major[i * n + j].re))
    };
    let lower = Cholesky::new(dense(m)?)
        .ok_or_else(|| FemError::Numerical("cavity mass M is not positive definite".into()))?
        .unpack();
    let reduction_failed = || FemError::Numerical("cavity Cholesky reduction failed".into());
    let left = lower
        .solve_lower_triangular(&dense(k)?)
        .ok_or_else(reduction_failed)?;
    let mut reduced = lower
        .solve_lower_triangular(&left.transpose())
        .ok_or_else(reduction_failed)?;
    // The last solve gives C^T. Average both triangles before decomposition.
    for i in 0..n {
        for j in 0..i {
            let value = 0.5 * reduced[(i, j)] + 0.5 * reduced[(j, i)];
            reduced[(i, j)] = value;
            reduced[(j, i)] = value;
        }
    }
    if reduced.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Numerical(
            "nonfinite Cholesky-reduced cavity pencil".into(),
        ));
    }
    let eig = SymmetricEigen::try_new(reduced, f64::EPSILON, n.saturating_mul(100))
        .ok_or_else(|| FemError::Numerical("dense cavity eigensolver failed to converge".into()))?;
    if eig.eigenvalues.iter().any(|v| !v.is_finite()) {
        return Err(FemError::Numerical(
            "nonfinite dense cavity eigenvalue".into(),
        ));
    }

    // Identify the numerical kernel by a backward-error-scaled rank check
    // before using the first physical eigenvalue as the O4 reference scale.
    let scale = eig.eigenvalues.amax();
    let rank_tol = (8.0 * f64::EPSILON * n as f64) * scale;
    if eig.eigenvalues.iter().any(|&value| value < -rank_tol) {
        return Err(FemError::Numerical(
            "cavity stiffness K has a negative eigenvalue outside its numerical kernel".into(),
        ));
    }
    let physical_count = eig.eigenvalues.iter().filter(|&&v| v > rank_tol).count();
    result.physical_count = Some(physical_count);
    if physical_count == 0 {
        return Ok(result);
    }
    let o4_cut = 1e-8
        * eig
            .eigenvalues
            .iter()
            .copied()
            .filter(|&value| value > rank_tol)
            .fold(f64::INFINITY, f64::min);
    // Numerical kernel eigenvalues represent zero at the rank-check precision.
    // Apply the O4 cutoff to this identified block, with zeros counted even if
    // the cutoff underflows on an unusually small pencil.
    result.null_count = Some(
        eig.eigenvalues
            .iter()
            .filter(|&&value| {
                let ranked_value = if value.abs() <= rank_tol { 0.0 } else { value };
                ranked_value == 0.0 || ranked_value.abs() < o4_cut
            })
            .count(),
    );

    let mut candidates: Vec<_> = eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter(|&(_, &value)| value > rank_tol)
        .filter_map(|(index, &value)| target.priority(value).map(|priority| (index, priority)))
        .collect();
    candidates.sort_by(|&(i, a), &(j, b)| {
        a.total_cmp(&b)
            .then_with(|| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]))
    });

    let upper = lower.transpose();
    for (i, _) in candidates.into_iter().take(nev) {
        let mut y = eig.eigenvectors.column(i).into_owned();
        let lambda = eig.eigenvalues[i];
        for refinement in 0..=2 {
            let x = upper.solve_upper_triangular(&y).ok_or_else(|| {
                FemError::Numerical("cavity eigenvector back-transform failed".into())
            })?;
            let pair = cavity_pair(k, m, x.as_slice(), lambda)?;
            if pair.relative_residual <= CAVITY_RESIDUAL_LIMIT
                && target.priority(pair.value.re).is_some()
            {
                result.pairs.push(pair);
                break;
            }
            if refinement == 2 {
                return Err(FemError::Numerical(format!(
                    "dense cavity could not certify eigenvalue {} in the requested spectrum (relative residual {:.3e})",
                    pair.value.re, pair.relative_residual,
                )));
            }
            // Correct the original residual in the computed eigenspace, omitting
            // the target cluster where the complementary inverse is singular.
            let mut kx = vec![C64::ZERO; n];
            let mut mx = vec![C64::ZERO; n];
            k.matvec(&pair.vector, &mut kx)?;
            m.matvec(&pair.vector, &mut mx)?;
            let residual = DVector::from_iterator(
                n,
                kx.iter().zip(mx).map(|(a, b)| a.re - pair.value.re * b.re),
            );
            let reduced_residual = lower
                .solve_lower_triangular(&residual)
                .ok_or_else(reduction_failed)?;
            let mut coeff = eig.eigenvectors.tr_mul(&reduced_residual);
            for (c, &value) in coeff.iter_mut().zip(&eig.eigenvalues) {
                let gap = value - pair.value.re;
                *c = if gap.abs() <= rank_tol { 0.0 } else { *c / gap };
            }
            // Keep the residual and correction on the same scale as y.
            y.unscale_mut(x.norm());
            y -= &eig.eigenvectors * coeff;
        }
    }
    result
        .pairs
        .sort_by(|a, b| a.value.re.total_cmp(&b.value.re));
    Ok(result)
}

fn cavity_pair(k: &Csr<C64>, m: &Csr<C64>, x: &[f64], estimate: f64) -> Result<EigenPair> {
    let norm = x.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
    if !norm.is_finite() || norm == 0.0 {
        return Err(FemError::Numerical(
            "invalid cavity eigenvector norm".into(),
        ));
    }
    let sign = x
        .iter()
        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
        .map_or(1.0, |v| v.signum());
    let vector: Vec<_> = x.iter().map(|&x| C64::new(sign * x / norm, 0.0)).collect();
    let mut kx = vec![C64::ZERO; k.nrows];
    let mut mx = vec![C64::ZERO; m.nrows];
    k.matvec(&vector, &mut kx)?;
    m.matvec(&vector, &mut mx)?;
    let dot = |other: &[C64]| {
        vector
            .iter()
            .zip(other)
            .map(|(a, b)| a.re * b.re)
            .sum::<f64>()
    };
    let mass_energy = dot(&mx);
    if !mass_energy.is_finite() || mass_energy <= 0.0 {
        return Err(FemError::Numerical(
            "nonpositive cavity eigenvector mass".into(),
        ));
    }
    let quotient = dot(&kx) / mass_energy;
    let mass = mx.iter().fold(0.0_f64, |norm, v| norm.hypot(v.re));
    let relative_residual = |value: f64| {
        let denominator = value * mass;
        if !denominator.is_finite() || denominator <= 0.0 {
            return f64::INFINITY;
        }
        kx.iter()
            .zip(&mx)
            .fold(0.0_f64, |norm, (a, b)| norm.hypot(a.re - value * b.re))
            / denominator
    };
    let mut value = quotient;
    let mut residual = relative_residual(value);
    let estimate_residual = relative_residual(estimate);
    if estimate_residual < residual {
        value = estimate;
        residual = estimate_residual;
    }
    Ok(EigenPair {
        value: C64::new(value, 0.0),
        vector,
        relative_residual: residual,
    })
}

#[cfg(feature = "harp-lu")]
fn sparse_cavity(
    k: &Csr<C64>,
    m: &Csr<C64>,
    nev: usize,
    target: CavityTarget,
) -> Result<CavityEigenpairs> {
    CavityShiftInvert::new(k, m, target.shift())?.eigenpairs(nev, target)
}

#[cfg(not(feature = "harp-lu"))]
fn sparse_cavity(
    k: &Csr<C64>,
    m: &Csr<C64>,
    _: usize,
    _: CavityTarget,
) -> Result<CavityEigenpairs> {
    validate_cavity_pencil(k, m)?;
    Err(FemError::Refused(
        "sparse cavity path needs feature harp-lu".into(),
    ))
}

/// A reusable factorization of a free-restricted cavity pencil at one positive shift.
#[cfg(feature = "harp-lu")]
pub struct CavityShiftInvert<'a> {
    k: &'a Csr<C64>,
    m: &'a Csr<C64>,
    shift: f64,
    inverse: Box<dyn crate::solve::LinearSolver<C64>>,
}

#[cfg(feature = "harp-lu")]
impl<'a> CavityShiftInvert<'a> {
    /// Validate the pencil and factor K - shift M at the prescribed shift.
    pub fn new(k: &'a Csr<C64>, m: &'a Csr<C64>, shift: f64) -> Result<Self> {
        use crate::solve::{SolverFactory, direct::HarpLuFactory};
        if !shift.is_finite() || shift <= 0.0 {
            return Err(FemError::Invalid(
                "sparse cavity needs a finite positive shift".into(),
            ));
        }
        validate_cavity_pencil(k, m)?;
        let shifted = k.add_scaled(C64::ONE, m, C64::new(-shift, 0.0))?;
        let inverse = HarpLuFactory::default().factor(&shifted)?;
        Ok(Self {
            k,
            m,
            shift,
            inverse,
        })
    }

    /// Solve a target at this factorization's shift. Reuse this object to
    /// expand a request or query another band with the same shift.
    pub fn eigenpairs(&self, nev: usize, target: CavityTarget) -> Result<CavityEigenpairs> {
        use crate::solve::eigen::symmetric_block_ritz;

        target.validate()?;
        if target.shift() != self.shift || nev == 0 {
            return Err(FemError::Invalid(
                "cavity target must use the factorized shift and positive nev".into(),
            ));
        }
        let n = self.k.nrows;
        if nev > n {
            return Err(FemError::Numerical(format!(
                "requested {nev} cavity eigenpairs from a pencil of dimension {n}"
            )));
        }
        let lowest = matches!(target, CavityTarget::Lowest { .. });
        let lambda = |theta: f64| {
            if lowest {
                self.shift * (1.0 + (1.0 + (1.0 + 4.0 * theta).sqrt()) / (2.0 * theta))
            } else {
                self.shift * (theta / (theta - 1.0))
            }
        };
        let mut certified = 0;
        let mut worst = 0.0_f64;
        for (refine, width, cycles) in [(false, 3_usize, 12), (true, 5, 24)] {
            let ncv = nev.saturating_mul(width).saturating_add(12).min(n);
            let mut input = vec![C64::ZERO; n];
            let mut rhs = vec![C64::ZERO; n];
            let mut output = vec![C64::ZERO; n];
            let mut refinement = refine.then(|| [vec![C64::ZERO; n], vec![C64::ZERO; n]]);
            let mut solve = |rhs: &mut [C64], output: &mut [C64]| -> Result<()> {
                self.inverse.solve(rhs, output)?;
                if let Some([correction, mass_output]) = &mut refinement {
                    self.m.matvec(output, mass_output)?;
                    self.k.matvec(output, correction)?;
                    for ((r, kx), mx) in rhs.iter_mut().zip(&*correction).zip(&*mass_output) {
                        *r -= kx - self.shift * mx;
                    }
                    self.inverse.solve(rhs, correction)?;
                    for (x, delta) in output.iter_mut().zip(correction) {
                        *x += *delta;
                    }
                }
                Ok(())
            };

            // T = (K - shift M)^-1 K is self-adjoint in the mass metric.
            // Its eigenvalues are zero on gradients and lambda/(lambda-shift)
            // on physical modes. Below the spectrum we use T(T-I), applying
            // the second factor as shift (K - shift M)^-1 M to avoid cancellation.
            // Its physical values lambda*shift/(lambda-shift)^2 decrease
            // with lambda above the shift and separate better from one another.
            let apply = |x: &[f64], y: &mut [f64]| -> Result<()> {
                for (input, x) in input.iter_mut().zip(x) {
                    *input = C64::new(*x, 0.0);
                }
                self.k.matvec(&input, &mut rhs)?;
                solve(&mut rhs, &mut output)?;
                if lowest {
                    self.m.matvec(&output, &mut rhs)?;
                    for r in &mut rhs {
                        *r *= self.shift;
                    }
                    solve(&mut rhs, &mut output)?;
                }
                for (y, output) in y.iter_mut().zip(&output) {
                    *y = output.re;
                }
                Ok(())
            };
            let mass = |x: &[f64], y: &mut [f64]| -> Result<()> {
                for (row, y) in y.iter_mut().enumerate() {
                    *y = (self.m.indptr[row]..self.m.indptr[row + 1])
                        .map(|i| self.m.data[i].re * x[self.m.indices[i] as usize])
                        .sum();
                }
                Ok(())
            };
            let priority = |theta: f64, scale: f64| {
                // The mass-orthogonal Rayleigh projection can round a null
                // Ritz value to either side of zero. Remove both signs before
                // mapping candidates back to the positive spectrum.
                let threshold = (64.0 * f64::EPSILON) * scale;
                let physical = if lowest {
                    theta > threshold
                } else {
                    theta > 1.0 || theta < -threshold
                };
                if physical {
                    target.priority(lambda(theta))
                } else {
                    None
                }
            };
            let certify = |theta, x: &[f64]| -> Result<Option<EigenPair>> {
                let pair = cavity_pair(self.k, self.m, x, lambda(theta))?;
                worst = worst.max(pair.relative_residual);
                if lowest
                    && pair.value.re <= self.shift
                    && pair.relative_residual <= CAVITY_RESIDUAL_LIMIT
                {
                    return Err(FemError::Invalid(
                        "lowest cavity shift reaches above a certified positive mode".into(),
                    ));
                }
                let accepted = pair.relative_residual <= CAVITY_RESIDUAL_LIMIT
                    && target.priority(pair.value.re).is_some();
                certified += usize::from(accepted);
                Ok(accepted.then_some(pair))
            };
            if let Some(mut pairs) =
                symmetric_block_ritz(n, nev, ncv, cycles, apply, mass, priority, certify)?
            {
                pairs.sort_by(|a, b| a.value.re.total_cmp(&b.value.re));
                return Ok(CavityEigenpairs {
                    pairs,
                    null_count: None,
                    physical_count: None,
                    path: "sparse_shift_invert".into(),
                });
            }
        }
        Err(FemError::Numerical(format!(
            "sparse cavity could not obtain {nev} certified eigenpairs at shift {} ({} accepted Ritz candidates across retries, worst attempted relative residual {:.3e})",
            self.shift, certified, worst,
        )))
    }
}
