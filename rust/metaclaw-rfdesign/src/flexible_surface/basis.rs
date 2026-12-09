use super::{C, Error, Result, Triangle, Vec3, math::*, quadrature};
use serde::Serialize;
use std::collections::BTreeMap;
#[derive(Clone, Debug, Serialize)]
pub struct Basis {
    pub vertices_m: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
    pub triangle_vertices_m: Vec<Triangle>,
    pub areas_m2: Vec<f64>,
    pub normals: Vec<Vec3>,
    pub triangle_basis: Vec<[i64; 3]>,
    pub triangle_signs: Vec<[f64; 3]>,
    pub basis_triangles: Vec<[usize; 2]>,
    pub basis_edges: Vec<[usize; 2]>,
}
impl Basis {
    pub fn count(&self) -> usize {
        self.basis_triangles.len()
    }
    pub fn affine_current(&self, coeff: &[C]) -> Result<(Vec<C>, Vec<[C; 3]>)> {
        if coeff.len() != self.count() || coeff.iter().any(|v| !v.finite()) {
            return Err(Error::domain(
                "Current coefficients differ from the RWG space",
            ));
        }
        let mut constant = Vec::with_capacity(self.triangles.len());
        let mut moment = Vec::with_capacity(self.triangles.len());
        for t in 0..self.triangles.len() {
            let mut a = C::ZERO;
            let mut b = [C::ZERO; 3];
            for k in 0..3 {
                let index = self.triangle_basis[t][k];
                if index < 0 {
                    continue;
                }
                let f =
                    coeff[index as usize] * (self.triangle_signs[t][k] / (2. * self.areas_m2[t]));
                a = a + f;
                for (i, value) in b.iter_mut().enumerate() {
                    *value = *value - f * self.triangle_vertices_m[t][k][i];
                }
            }
            constant.push(a);
            moment.push(b);
        }
        Ok((constant, moment))
    }
}
pub fn build(vertices: &[Vec3], faces: &[[usize; 3]], require_closed: bool) -> Result<Basis> {
    if vertices.len() > 400000
        || faces.len() > 800000
        || vertices.iter().flatten().any(|v| !v.is_finite())
        || faces.iter().flatten().any(|i| *i >= vertices.len())
    {
        return Err(Error::domain(
            "Physical vertices/connectivity invalid or exceed bounded mesh policy",
        ));
    }
    let triangles: Vec<Triangle> = faces.iter().map(|f| f.map(|i| vertices[i])).collect();
    let (areas, normals) = quadrature::triangle_geometry(&triangles)?;
    type Incidence = Vec<(usize, usize, [usize; 2])>;
    let mut incidence: BTreeMap<[usize; 2], Incidence> = BTreeMap::new();
    for (t, face) in faces.iter().enumerate() {
        for a in 0..3 {
            let directed = [face[(a + 1) % 3], face[(a + 2) % 3]];
            let mut edge = directed;
            edge.sort();
            incidence.entry(edge).or_default().push((t, a, directed));
        }
    }
    let mut local = vec![[-1; 3]; faces.len()];
    let mut signs = vec![[0.; 3]; faces.len()];
    let mut supports = Vec::new();
    let mut edges = Vec::new();
    for (edge, entries) in incidence {
        if entries.len() != 2 {
            if entries.len() > 2 || require_closed {
                return Err(Error::domain(
                    "RWG mesh requires a consistently oriented two-face interface",
                ));
            }
            continue;
        }
        if entries[0].2 != [entries[1].2[1], entries[1].2[0]] {
            return Err(Error::domain(
                "Neighboring triangles have inconsistent winding",
            ));
        }
        let index = supports.len() as i64;
        supports.push([entries[0].0, entries[1].0]);
        edges.push(edge);
        for (sign, (t, a, _)) in [1., -1.].into_iter().zip(entries) {
            local[t][a] = index;
            signs[t][a] = sign;
        }
    }
    if supports.is_empty() {
        return Err(Error::domain("Mesh contains no full RWG current basis"));
    }
    Ok(Basis {
        vertices_m: vertices.to_vec(),
        triangles: faces.to_vec(),
        triangle_vertices_m: triangles,
        areas_m2: areas,
        normals,
        triangle_basis: local,
        triangle_signs: signs,
        basis_triangles: supports,
        basis_edges: edges,
    })
}
#[derive(Clone, Debug, Serialize)]
pub struct Sparse {
    pub shape: [usize; 2],
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    pub data: Vec<f64>,
}
pub fn overlap(basis: &Basis) -> Result<Sparse> {
    let (points, weights) = quadrature::triangle_samples(&basis.triangle_vertices_m, 2)?;
    let mut entries = BTreeMap::new();
    for t in 0..basis.triangles.len() {
        for a in 0..3 {
            let row = basis.triangle_basis[t][a];
            if row < 0 {
                continue;
            }
            for b in 0..3 {
                let col = basis.triangle_basis[t][b];
                if col < 0 {
                    continue;
                }
                let mut v = 0.;
                for (p, w) in points[t].iter().zip(&weights[t]) {
                    let va = scale(
                        sub(*p, basis.triangle_vertices_m[t][a]),
                        basis.triangle_signs[t][a] / (2. * basis.areas_m2[t]),
                    );
                    let vb = scale(
                        sub(*p, basis.triangle_vertices_m[t][b]),
                        basis.triangle_signs[t][b] / (2. * basis.areas_m2[t]),
                    );
                    v += dot(va, cross(basis.normals[t], vb)) * w;
                }
                *entries.entry((row as usize, col as usize)).or_insert(0.) += v;
            }
        }
    }
    let mut s = Sparse {
        shape: [basis.count(); 2],
        rows: Vec::new(),
        columns: Vec::new(),
        data: Vec::new(),
    };
    for ((row, col), v) in entries {
        if v != 0. {
            s.rows.push(row);
            s.columns.push(col);
            s.data.push(v);
        }
    }
    Ok(s)
}
