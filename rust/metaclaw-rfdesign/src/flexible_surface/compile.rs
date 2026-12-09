use super::{
    Error, Result, Vec3,
    basis::{self, Basis, Sparse},
    geometry::{self, Dimensions, Laminate},
    math::*,
};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub curvature_m_inv: f64,
    pub max_step_m: f64,
    pub mesh_policy: String,
    pub local_refinement: usize,
    pub rotation: [[f64; 3]; 3],
    pub translation_m: Vec3,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            curvature_m_inv: 0.,
            max_step_m: 0.008,
            mesh_policy: "uniform".into(),
            local_refinement: 0,
            rotation: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
            translation_m: [0.; 3],
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Discretization {
    pub mesh: Laminate,
    pub basis: Basis,
    pub conductor_basis_indices: Vec<usize>,
    pub source_face_mask: Vec<bool>,
    pub physical_face_mask: Vec<bool>,
    pub port_vector: Vec<f64>,
    pub overlap: Sparse,
    pub curvature_m_inv: f64,
    pub max_step_m: f64,
}
pub fn compile(c: &Config) -> Result<Discretization> {
    if !c.curvature_m_inv.is_finite()
        || c.curvature_m_inv.abs() > 40.
        || !c.max_step_m.is_finite()
        || c.max_step_m <= 0.
        || c.max_step_m > 0.064
        || !["uniform", "graded", "graded_edge"].contains(&c.mesh_policy.as_str())
        || c.local_refinement > 2
    {
        return Err(Error::domain(
            "Surface mesh policy, refinement or physical bounds unsupported",
        ));
    }
    let r = c.rotation;
    let trans = c.translation_m;
    if r.iter().flatten().chain(&trans).any(|v| !v.is_finite())
        || (dot(r[0], cross(r[1], r[2])) - 1.).abs() > 1e-12
        || (0..3).any(|i| {
            (0..3).any(|j| {
                let a = [r[0][i], r[1][i], r[2][i]];
                let b = [r[0][j], r[1][j], r[2][j]];
                (dot(a, b) - if i == j { 1. } else { 0. }).abs() > 1e-12
            })
        })
    {
        return Err(Error::domain(
            "Surface rigid pose requires proper orthogonal rotation and finite translation",
        ));
    }
    let dims = Dimensions::default();
    let mut mesh = if c.mesh_policy == "uniform" {
        geometry::closed(&dims, c.curvature_m_inv, c.max_step_m, None)?
    } else {
        let (mut u, _) = geometry::axes(&dims, c.max_step_m)?;
        u.extend(geometry::linspace(
            -0.002,
            0.002,
            8 * (1 << c.local_refinement),
        ));
        u = geometry::unique(u);
        let mut v: Vec<f64> = [
            -6., -3., -1.5, -1.25, -1., -0.5, 0., 0.5, 1., 1.25, 1.5, 3., 6.,
        ]
        .iter()
        .map(|v| v * 1e-3)
        .collect();
        if c.mesh_policy == "graded_edge" {
            let edge = geometry::linspace(-0.002, 0.002, 16);
            u.extend([5, 7, 9, 11].map(|i| edge[i]));
            u = geometry::unique(u);
            let mid: Vec<f64> = v.windows(2).map(|p| (p[0] + p[1]) / 2.).collect();
            v.extend([3, 4, 7, 8].map(|i| mid[i]));
            v = geometry::unique(v);
        }
        for _ in 0..c.local_refinement {
            let mid: Vec<f64> = v.windows(2).map(|p| (p[0] + p[1]) / 2.).collect();
            v.extend(mid);
            v = geometry::unique(v);
        }
        geometry::closed(&dims, c.curvature_m_inv, c.max_step_m, Some((&u, &v)))?
    };
    for p in &mut mesh.vertices_m {
        *p = add([dot(r[0], *p), dot(r[1], *p), dot(r[2], *p)], trans);
    }
    let basis = basis::build(&mesh.vertices_m, &mesh.triangles, true)?;
    let source: Vec<bool> = mesh
        .triangles
        .iter()
        .zip(&mesh.interface_ids)
        .map(|(face, id)| {
            *id == 0
                && face.iter().all(|i| {
                    mesh.material_uv_m[*i][0].abs() <= dims.feed_gap_m / 2. + 1e-14
                        && mesh.material_uv_m[*i][1].abs() <= dims.conductor_width_m / 2. + 1e-14
                })
        })
        .collect();
    let physical: Vec<bool> = source
        .iter()
        .zip(&mesh.metal_region_ids)
        .map(|(s, m)| *s || *m != 0)
        .collect();
    let selected: Vec<usize> = basis
        .basis_triangles
        .iter()
        .enumerate()
        .filter(|(_, t)| physical[t[0]] && physical[t[1]])
        .map(|(i, _)| i)
        .collect();
    if selected.is_empty() || !source.contains(&true) {
        return Err(Error::domain(
            "Mesh must contain complete connected PEC/source support",
        ));
    }
    let mut weights = vec![0.; basis.count()];
    let direction = [r[0][0], r[1][0], r[2][0]];
    for (t, is_source) in source.iter().enumerate() {
        if !*is_source {
            continue;
        }
        let tri = basis.triangle_vertices_m[t];
        let center = scale(add(add(tri[0], tri[1]), tri[2]), 1. / 3.);
        for (k, vertex) in tri.iter().enumerate() {
            let index = basis.triangle_basis[t][k];
            if index < 0 {
                return Err(Error::domain("Source support has an open basis edge"));
            }
            weights[index as usize] += dot(sub(center, *vertex), direction)
                * basis.triangle_signs[t][k]
                / (2. * dims.feed_gap_m);
        }
    }
    let port = selected.iter().map(|i| weights[*i]).collect();
    let overlap = basis::overlap(&basis)?;
    Ok(Discretization {
        mesh,
        basis,
        conductor_basis_indices: selected,
        source_face_mask: source,
        physical_face_mask: physical,
        port_vector: port,
        overlap,
        curvature_m_inv: c.curvature_m_inv,
        max_step_m: c.max_step_m,
    })
}
