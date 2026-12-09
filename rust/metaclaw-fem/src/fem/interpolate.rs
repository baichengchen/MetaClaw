//! Pointwise H(curl) fields, mass projection and integrated errors.

use super::hcurl_tet::{hcurl_tet_eval, hcurl_tet_ndof};
use super::quadrature::tet_rule;
use super::{DofMap, HCurlFamily, TetAffine, TetOrders};
use crate::mesh::TetMesh;
use crate::mesh::locate::{PointLocation, TetLocator, face_clearance};
use crate::solve::LinearSolver;
use crate::solve::dense::DenseLu;
use crate::solve::krylov::{KrylovOptions, gmres};
use crate::solve::precond::Jacobi;
use crate::sparse::pattern::element_pattern;
use crate::{C64, FemError, MU0, NONE, Point3, Result, par};
use std::f64::consts::TAU;

const POINT_CHUNK: usize = 1024;
const ELEMENT_CHUNK: usize = 16;
const ZERO: C64 = C64::new(0.0, 0.0);
const J: C64 = C64::new(0.0, 1.0);
const NAN_FIELD: [C64; 3] = [C64::new(f64::NAN, f64::NAN); 3];
type FieldPair = ([C64; 3], [C64; 3]);

/// Admission status of a field sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleStatus {
    /// The fields were evaluated in the containing tetrahedron.
    Ok,
    /// No tetrahedron contains the point.
    Outside,
    /// The point is closer than the requested clearance to a face plane.
    Skeleton,
    /// The containing tetrahedron has a different region than requested.
    RegionMismatch,
}

/// Pointwise fields and their admission statuses in request order.
pub struct FieldSamples {
    /// Admission status for each point.
    pub status: Vec<SampleStatus>,
    /// Containing tetrahedron for accepted points, or `NONE`.
    pub tet: Vec<u32>,
    /// Electric field, with complex NaNs for rejected points.
    pub e: Vec<[C64; 3]>,
    /// Curl of the electric field, with complex NaNs for rejected points.
    pub curl_e: Vec<[C64; 3]>,
    /// Magnetic field, with complex NaNs for rejected points.
    pub h: Vec<[C64; 3]>,
}

/// Inputs for sampling a discrete field in a tetrahedral mesh.
pub struct FieldRequest<'a> {
    /// Mesh geometry and material regions.
    pub mesh: &'a TetMesh,
    /// Global-to-local field coefficient mapping.
    pub map: &'a DofMap,
    /// H(curl) basis family.
    pub family: HCurlFamily,
    /// Global electric field coefficients.
    pub coefficients: &'a [C64],
    /// Sampling points in metres.
    pub points: &'a [Point3],
    /// Optional expected region for each point, or an empty slice.
    pub expected_region: &'a [u32],
    /// Minimum distance in metres from the face planes of the containing tet.
    pub clearance_m: f64,
    /// Positive frequency in hertz.
    pub frequency_hz: f64,
    /// Complex relative permeability per region, with Re > 0 and Im <= 0.
    pub mu_r: &'a [C64],
}

struct Sample {
    status: SampleStatus,
    tet: u32,
    e: [C64; 3],
    curl_e: [C64; 3],
    h: [C64; 3],
}

impl Sample {
    fn rejected(status: SampleStatus) -> Self {
        Self {
            status,
            tet: NONE,
            e: NAN_FIELD,
            curl_e: NAN_FIELD,
            h: NAN_FIELD,
        }
    }
}

/// Evaluate electric and magnetic fields at admitted points in input order.
pub fn evaluate_fields(
    locator: &TetLocator,
    req: &FieldRequest<'_>,
    threads: usize,
) -> Result<FieldSamples> {
    check_coefficient_count(req.map, req.coefficients)?;
    check_element_map(req.mesh, req.map)?;
    if !req.frequency_hz.is_finite() || req.frequency_hz <= 0.0 {
        return Err(FemError::Invalid(
            "field frequency must be finite and positive".into(),
        ));
    }
    if !req.clearance_m.is_finite() || req.clearance_m < 0.0 {
        return Err(FemError::Invalid(
            "field clearance must be finite and nonnegative".into(),
        ));
    }
    let count = req.points.len();
    if !req.expected_region.is_empty() && req.expected_region.len() != count {
        return Err(FemError::Invalid(
            "expected region count differs from point count".into(),
        ));
    }
    if req.mu_r.len() != req.mesh.region_names.len()
        || req
            .mu_r
            .iter()
            .any(|&mu| !finite(mu) || mu.re <= 0.0 || mu.im > 0.0)
    {
        return Err(FemError::Invalid(
            "relative permeability requires one finite passive value per region".into(),
        ));
    }
    let omega = TAU * req.frequency_hz;
    if !omega.is_finite() {
        return Err(FemError::Numerical(
            "field angular frequency overflow".into(),
        ));
    }
    let chunks = par::with_threads(threads, || {
        par::map_chunks(count, POINT_CHUNK, |range| {
            range
                .map(|i| sample(locator, req, omega, i))
                .collect::<Result<Vec<_>>>()
        })
    })?;
    let mut output = FieldSamples {
        status: Vec::with_capacity(count),
        tet: Vec::with_capacity(count),
        e: Vec::with_capacity(count),
        curl_e: Vec::with_capacity(count),
        h: Vec::with_capacity(count),
    };
    for chunk in chunks {
        for sample in chunk? {
            output.status.push(sample.status);
            output.tet.push(sample.tet);
            output.e.push(sample.e);
            output.curl_e.push(sample.curl_e);
            output.h.push(sample.h);
        }
    }
    Ok(output)
}

fn sample(locator: &TetLocator, req: &FieldRequest<'_>, omega: f64, i: usize) -> Result<Sample> {
    let point = req.points[i];
    let PointLocation::Inside { tet, lambda } = locator.locate(req.mesh, point)? else {
        return Ok(Sample::rejected(SampleStatus::Outside));
    };
    if req.clearance_m > 0.0 {
        let clearance = face_clearance(req.mesh, tet, point);
        if !clearance.is_finite() {
            return Err(FemError::Numerical(format!(
                "invalid face clearance in tetrahedron {tet}"
            )));
        }
        if clearance < req.clearance_m {
            return Ok(Sample::rejected(SampleStatus::Skeleton));
        }
    }
    let region = *req
        .mesh
        .tet_region
        .get(tet as usize)
        .ok_or_else(|| FemError::Invalid(format!("missing region for tetrahedron {tet}")))?;
    let mu_r = *req.mu_r.get(region as usize).ok_or_else(|| {
        FemError::Invalid(format!(
            "tetrahedron {tet} has out-of-range region {region}"
        ))
    })?;
    if req
        .expected_region
        .get(i)
        .is_some_and(|&expected| expected != region)
    {
        return Ok(Sample::rejected(SampleStatus::RegionMismatch));
    }
    let (e, curl_e) = eval_hcurl_at(
        req.mesh,
        req.map,
        req.family,
        req.coefficients,
        tet as usize,
        lambda,
    )?;
    let h = curl_e.map(|curl| J * curl / (omega * MU0 * mu_r));
    if h.iter().any(|&value| !finite(value)) {
        return Err(FemError::Numerical(format!(
            "nonfinite magnetic field in tetrahedron {tet}"
        )));
    }
    Ok(Sample {
        status: SampleStatus::Ok,
        tet,
        e,
        curl_e,
        h,
    })
}

fn finite(value: C64) -> bool {
    value.re.is_finite() && value.im.is_finite()
}

fn check_coefficient_count(map: &DofMap, coefficients: &[C64]) -> Result<()> {
    if map.ndof != coefficients.len() {
        return Err(FemError::Invalid(
            "field coefficient count differs from DOF count".into(),
        ));
    }
    Ok(())
}

fn element_dofs(map: &DofMap, t: usize) -> Result<&[u32]> {
    let invalid = || FemError::Invalid(format!("invalid DOF offsets for tetrahedron {t}"));
    let start = *map.elem_ptr.get(t).ok_or_else(invalid)?;
    let end = *map.elem_ptr.get(t + 1).ok_or_else(invalid)?;
    let dofs = map.elem_dofs.get(start..end).ok_or_else(invalid)?;
    if dofs.iter().any(|&dof| dof as usize >= map.ndof) {
        return Err(FemError::Invalid(format!(
            "out-of-range DOF in tetrahedron {t}"
        )));
    }
    Ok(dofs)
}

struct Element<'a> {
    gids: [u32; 4],
    orders: &'a TetOrders,
    affine: TetAffine,
    dofs: &'a [u32],
}

impl<'a> Element<'a> {
    fn new(mesh: &TetMesh, map: &'a DofMap, family: HCurlFamily, t: usize) -> Result<Self> {
        let gids = *mesh
            .tets
            .get(t)
            .ok_or_else(|| FemError::Invalid(format!("tetrahedron {t} is out of range")))?;
        let mut vertices = [[0.0; 3]; 4];
        for (vertex, id) in vertices.iter_mut().zip(gids) {
            *vertex = *mesh.points.get(id as usize).ok_or_else(|| {
                FemError::Invalid(format!("tetrahedron {t} references missing vertex {id}"))
            })?;
        }
        let affine = TetAffine::new(vertices)?;
        if affine.grad_lambda.iter().flatten().any(|x| !x.is_finite()) {
            return Err(FemError::Numerical(format!(
                "nonfinite barycentric gradient in tetrahedron {t}"
            )));
        }
        let orders = map.elem_orders.get(t).ok_or_else(|| {
            FemError::Invalid(format!("missing basis orders for tetrahedron {t}"))
        })?;
        let dofs = element_dofs(map, t)?;
        if dofs.len() != hcurl_tet_ndof(family, orders)? {
            return Err(FemError::Invalid(format!(
                "DOF layout size mismatch in tetrahedron {t}"
            )));
        }
        Ok(Self {
            gids,
            orders,
            affine,
            dofs,
        })
    }

    fn basis(
        &self,
        family: HCurlFamily,
        lambda: [f64; 4],
        values: &mut [Point3],
        curls: &mut [Point3],
    ) -> Result<()> {
        hcurl_tet_eval(
            family,
            self.orders,
            &self.gids,
            &self.affine,
            lambda,
            values,
            curls,
        )
    }

    fn sum_field(
        &self,
        coefficients: &[C64],
        values: &[Point3],
        curls: &[Point3],
    ) -> Result<FieldPair> {
        let mut e = [ZERO; 3];
        let mut curl_e = [ZERO; 3];
        for ((&dof, value), curl) in self.dofs.iter().zip(values).zip(curls) {
            let c = coefficients[dof as usize];
            for d in 0..3 {
                e[d] += c * value[d];
                curl_e[d] += c * curl[d];
            }
        }
        if e.iter().chain(&curl_e).any(|&v| !finite(v)) {
            return Err(FemError::Numerical(
                "nonfinite discrete H(curl) field".into(),
            ));
        }
        Ok((e, curl_e))
    }
}

/// Evaluate the electric field and its curl in the given tet at barycentric coordinates.
pub fn eval_hcurl_at(
    mesh: &TetMesh,
    map: &DofMap,
    family: HCurlFamily,
    coefficients: &[C64],
    t: usize,
    lambda: [f64; 4],
) -> Result<([C64; 3], [C64; 3])> {
    check_coefficient_count(map, coefficients)?;
    if lambda.iter().any(|x| !x.is_finite()) {
        return Err(FemError::Invalid("nonfinite barycentric coordinate".into()));
    }
    let element = Element::new(mesh, map, family, t)?;
    let mut values = vec![[0.0; 3]; element.dofs.len()];
    let mut curls = vec![[0.0; 3]; element.dofs.len()];
    element.basis(family, lambda, &mut values, &mut curls)?;
    element.sum_field(coefficients, &values, &curls)
}

fn check_element_map(mesh: &TetMesh, map: &DofMap) -> Result<()> {
    if map.elem_orders.len() != mesh.tets.len()
        || map.elem_ptr.len() != mesh.tets.len() + 1
        || map.elem_ptr.first() != Some(&0)
        || map.elem_ptr.last() != Some(&map.elem_dofs.len())
    {
        return Err(FemError::Invalid(
            "element DOF map does not match the mesh".into(),
        ));
    }
    Ok(())
}

struct LocalProjection {
    mass: Vec<f64>,
    load: Vec<C64>,
}

fn dot(a: Point3, b: Point3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn project_element(
    element: &Element<'_>,
    family: HCurlFamily,
    rule: &super::Rule3,
    f: &(dyn Fn(Point3) -> [C64; 3] + Sync),
    local: &[usize],
) -> Result<LocalProjection> {
    let n = local.len();
    let mut result = LocalProjection {
        mass: vec![0.0; n * n],
        load: vec![ZERO; n],
    };
    if n == 0 {
        return Ok(result);
    }
    let mut values = vec![[0.0; 3]; element.dofs.len()];
    let mut curls = vec![[0.0; 3]; element.dofs.len()];
    for (&lambda, &weight) in rule.points.iter().zip(&rule.weights) {
        element.basis(family, lambda, &mut values, &mut curls)?;
        let field = f(element.affine.point_at(lambda));
        if field.iter().any(|&value| !finite(value)) {
            return Err(FemError::Invalid(
                "nonfinite field supplied for H(curl) projection".into(),
            ));
        }
        let scale = weight * element.affine.det_j;
        for (i, &a) in local.iter().enumerate() {
            let v = values[a];
            result.load[i] += (field[0] * v[0] + field[1] * v[1] + field[2] * v[2]) * scale;
            for (j, &b) in local[..=i].iter().enumerate() {
                result.mass[i * n + j] += scale * dot(v, values[b]);
            }
        }
    }
    Ok(result)
}

/// Project a vector field onto the listed H(curl) DOFs.
/// Returns a global coefficient vector with zeros outside the selected DOFs.
pub fn l2_project_hcurl(
    mesh: &TetMesh,
    map: &DofMap,
    family: HCurlFamily,
    f: &(dyn Fn(Point3) -> [C64; 3] + Sync),
    dofs: &[u32],
    rule_degree: u32,
    threads: usize,
) -> Result<Vec<C64>> {
    mesh.validate_basic()?;
    check_element_map(mesh, map)?;
    let rule = tet_rule(rule_degree)?;
    let mut selected = dofs.to_vec();
    selected.sort_unstable();
    if selected.last().is_some_and(|&dof| dof as usize >= map.ndof)
        || selected.windows(2).any(|pair| pair[0] == pair[1])
    {
        return Err(FemError::Invalid(
            "H(curl) projection subset contains repeated or out-of-range DOFs".into(),
        ));
    }
    par::with_threads(threads, || {
        let mut ptr = vec![0];
        let mut cols = Vec::new();
        let mut local = Vec::new();
        for t in 0..mesh.tets.len() {
            for (i, dof) in element_dofs(map, t)?.iter().enumerate() {
                if let Ok(index) = selected.binary_search(dof) {
                    cols.push(index as u32);
                    local.push(i);
                }
            }
            ptr.push(cols.len());
        }
        let n = selected.len();
        let pattern = element_pattern(n, &ptr, &cols)?;
        let mut mass = pattern.to_csr_zeros::<C64>();
        let mut load = vec![ZERO; n];
        // Bound the temporary element matrices and combine in element order.
        const ELEMENT_BATCH: usize = 128;
        for start in (0..mesh.tets.len()).step_by(ELEMENT_BATCH) {
            let count = (mesh.tets.len() - start).min(ELEMENT_BATCH);
            let chunks = par::map_chunks(count, ELEMENT_CHUNK, |range| {
                range
                    .map(|offset| {
                        let t = start + offset;
                        let element = Element::new(mesh, map, family, t)?;
                        let matrix = project_element(
                            &element,
                            family,
                            &rule,
                            f,
                            &local[ptr[t]..ptr[t + 1]],
                        )?;
                        Ok((t, matrix))
                    })
                    .collect::<Result<Vec<_>>>()
            });
            for chunk in chunks {
                for (t, element) in chunk? {
                    let indices = &cols[ptr[t]..ptr[t + 1]];
                    for (i, &row) in indices.iter().enumerate() {
                        load[row as usize] += element.load[i];
                        for (j, &col) in indices.iter().enumerate() {
                            let (a, b) = (i.max(j), i.min(j));
                            let position = pattern.position(row, col).ok_or_else(|| {
                                FemError::Numerical(
                                    "projection mass entry missing from its sparsity pattern"
                                        .into(),
                                )
                            })?;
                            mass.data[position].re += element.mass[a * indices.len() + b];
                        }
                    }
                }
            }
        }
        if !mass.all_finite() || load.iter().any(|&value| !finite(value)) {
            return Err(FemError::Numerical(
                "nonfinite H(curl) mass matrix or load".into(),
            ));
        }
        let x = match n {
            0 => Vec::new(),
            1..=128 => {
                let mut x = vec![ZERO; n];
                DenseLu::new(n, &mass.to_dense()?)?.solve(&load, &mut x)?;
                x
            }
            _ => {
                let mut jacobi = Jacobi::new(&mass)?;
                let options = KrylovOptions {
                    rtol: 1e-13,
                    ..KrylovOptions::default()
                };
                let outcome = gmres(&mass, &load, None, Some(&mut jacobi), &options)?;
                if !outcome.converged {
                    return Err(FemError::Numerical(format!(
                        "H(curl) mass solve did not converge (relative residual {})",
                        outcome.true_relative_residual
                    )));
                }
                outcome.x
            }
        };
        if x.iter().any(|&value| !finite(value)) {
            return Err(FemError::Numerical(
                "nonfinite H(curl) projection solution".into(),
            ));
        }
        let mut coefficients = vec![ZERO; map.ndof];
        for (dof, value) in selected.into_iter().zip(x) {
            coefficients[dof as usize] = value;
        }
        Ok(coefficients)
    })?
}

/// Compute the L2 errors in a discrete field and in its curl by element quadrature.
pub fn hcurl_errors(
    mesh: &TetMesh,
    map: &DofMap,
    family: HCurlFamily,
    coefficients: &[C64],
    exact: &(dyn Fn(Point3) -> FieldPair + Sync),
    rule_degree: u32,
    threads: usize,
) -> Result<(f64, f64)> {
    mesh.validate_basic()?;
    check_element_map(mesh, map)?;
    check_coefficient_count(map, coefficients)?;
    let rule = tet_rule(rule_degree)?;
    let chunks = par::with_threads(threads, || {
        par::map_chunks(mesh.tets.len(), ELEMENT_CHUNK, |range| {
            let mut squared = [0.0; 2];
            for t in range {
                let element = Element::new(mesh, map, family, t)?;
                let mut values = vec![[0.0; 3]; element.dofs.len()];
                let mut curls = vec![[0.0; 3]; element.dofs.len()];
                for (&lambda, &weight) in rule.points.iter().zip(&rule.weights) {
                    element.basis(family, lambda, &mut values, &mut curls)?;
                    let (e, curl_e) = element.sum_field(coefficients, &values, &curls)?;
                    let (reference, reference_curl) = exact(element.affine.point_at(lambda));
                    if reference
                        .iter()
                        .chain(&reference_curl)
                        .any(|&value| !finite(value))
                    {
                        return Err(FemError::Invalid("nonfinite exact field or curl".into()));
                    }
                    let scale = weight * element.affine.det_j;
                    for d in 0..3 {
                        squared[0] += scale * (e[d] - reference[d]).norm_sqr();
                        squared[1] += scale * (curl_e[d] - reference_curl[d]).norm_sqr();
                    }
                }
            }
            Ok(squared)
        })
    })?;
    let mut squared = [0.0; 2];
    for chunk in chunks {
        let [e, curl] = chunk?;
        squared[0] += e;
        squared[1] += curl;
    }
    if squared.iter().any(|x| !x.is_finite()) {
        return Err(FemError::Numerical(
            "nonfinite integrated H(curl) error".into(),
        ));
    }
    Ok((squared[0].sqrt(), squared[1].sqrt()))
}
