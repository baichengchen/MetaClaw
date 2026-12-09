//! Exact material-coordinate laminate geometry; no fields or tuned dimensions.
use super::{Error, Result, Vec3};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Dimensions {
    pub laminate_length_m: f64,
    pub laminate_width_m: f64,
    pub laminate_thickness_m: f64,
    pub conductor_tip_span_m: f64,
    pub conductor_width_m: f64,
    pub feed_gap_m: f64,
    pub rigid_half_width_m: f64,
}
impl Default for Dimensions {
    fn default() -> Self {
        Self {
            laminate_length_m: 0.064,
            laminate_width_m: 0.012,
            laminate_thickness_m: 0.00025,
            conductor_tip_span_m: 0.058,
            conductor_width_m: 0.002,
            feed_gap_m: 0.002,
            rigid_half_width_m: 0.002,
        }
    }
}
impl Dimensions {
    pub fn validate(&self) -> Result<()> {
        if [
            self.laminate_length_m,
            self.laminate_width_m,
            self.laminate_thickness_m,
            self.conductor_tip_span_m,
            self.conductor_width_m,
            self.feed_gap_m,
            self.rigid_half_width_m,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::domain(
                "Physical dimensions must be finite and positive",
            ));
        }
        if self.conductor_tip_span_m >= self.laminate_length_m
            || self.conductor_width_m >= self.laminate_width_m
            || self.feed_gap_m >= self.conductor_tip_span_m
            || self.feed_gap_m / 2. >= self.rigid_half_width_m
            || self.rigid_half_width_m >= self.laminate_length_m / 2.
        {
            return Err(Error::domain(
                "Conductor, feed and rigid island must fit strictly inside the laminate",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub struct Bend {
    pub curvature_m_inv: f64,
    pub rigid_half_width_m: f64,
}
impl Bend {
    pub fn validate(&self, half_length: f64, offset: f64) -> Result<()> {
        if ![
            self.curvature_m_inv,
            self.rigid_half_width_m,
            half_length,
            offset,
        ]
        .iter()
        .all(|v| v.is_finite())
            || self.rigid_half_width_m < 0.
            || half_length <= 0.
            || self.curvature_m_inv.abs() * (half_length - self.rigid_half_width_m).max(0.)
                >= std::f64::consts::FRAC_PI_2
            || 1. - self.curvature_m_inv * offset <= 0.
        {
            return Err(Error::domain(
                "Bend requires finite dimensions, positive offset stretch and wing turn below pi/2",
            ));
        }
        Ok(())
    }
    pub fn coordinates(&self, uv: [f64; 2], offset: f64) -> Result<Vec3> {
        if !uv
            .iter()
            .chain([&offset, &self.curvature_m_inv, &self.rigid_half_width_m])
            .all(|v| v.is_finite())
            || self.rigid_half_width_m < 0.
            || 1. - self.curvature_m_inv * offset <= 0.
        {
            return Err(Error::domain(
                "Bend coordinates require finite material points and positive offset stretch",
            ));
        }
        Ok(self.coordinates_unchecked(uv, offset))
    }
    fn coordinates_unchecked(&self, uv: [f64; 2], offset: f64) -> Vec3 {
        let [u, v] = uv;
        let q = self.curvature_m_inv;
        let a = self.rigid_half_width_m;
        if q == 0. {
            return [u, v, offset];
        }
        let length = (u.abs() - a).max(0.);
        let alpha = q * length;
        let theta = q * u.signum() * length;
        let sinc = |x: f64| if x == 0. { 1. } else { x.sin() / x };
        let x = if u.abs() <= a {
            u
        } else {
            u.signum() * (a + length * sinc(alpha))
        };
        let z = 0.5 * q * length.powi(2) * sinc(alpha / 2.).powi(2);
        [x - offset * theta.sin(), v, z + offset * theta.cos()]
    }
}
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / n as f64;
    (0..=n)
        .map(|i| if i == n { b } else { a + i as f64 * step })
        .collect()
}
pub fn unique(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values.dedup();
    values
}
pub fn axis(lower: f64, upper: f64, step: f64, required: &[f64]) -> Result<Vec<f64>> {
    if ![lower, upper, step].iter().all(|v| v.is_finite())
        || upper <= lower
        || step <= 0.
        || required
            .iter()
            .any(|v| !v.is_finite() || *v < lower || *v > upper)
    {
        return Err(Error::domain(
            "Axis requires finite ordered limits, positive step and internal landmarks",
        ));
    }
    let mut landmarks = vec![lower, upper];
    landmarks.extend_from_slice(required);
    let landmarks = unique(landmarks);
    let mut result = vec![lower];
    for pair in landmarks.windows(2) {
        let count = ((pair[1] - pair[0]) / step - 1e-12).ceil().max(1.);
        if count > 200000. || result.len().saturating_add(count as usize) > 200000 {
            return Err(Error::domain(
                "Material axis exceeds 200000-node operational bound",
            ));
        }
        result.extend(
            linspace(pair[0], pair[1], count as usize)
                .into_iter()
                .skip(1),
        );
    }
    Ok(result)
}
pub fn axes(d: &Dimensions, step: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    d.validate()?;
    Ok((
        axis(
            -d.laminate_length_m / 2.,
            d.laminate_length_m / 2.,
            step,
            &[
                -d.conductor_tip_span_m / 2.,
                -d.rigid_half_width_m,
                -d.feed_gap_m / 2.,
                0.,
                d.feed_gap_m / 2.,
                d.rigid_half_width_m,
                d.conductor_tip_span_m / 2.,
            ],
        )?,
        axis(
            -d.laminate_width_m / 2.,
            d.laminate_width_m / 2.,
            step,
            &[-d.conductor_width_m / 2., 0., d.conductor_width_m / 2.],
        )?,
    ))
}
#[derive(Clone, Debug, Serialize)]
pub struct Laminate {
    pub material_uv_m: Vec<[f64; 2]>,
    pub layer_offsets_m: Vec<f64>,
    pub vertices_m: Vec<Vec3>,
    pub triangles: Vec<[usize; 3]>,
    pub interface_ids: Vec<u8>,
    pub metal_region_ids: Vec<u8>,
    pub protected_face_mask: Vec<bool>,
    pub left_feed_vertex_ids: Vec<usize>,
    pub right_feed_vertex_ids: Vec<usize>,
    pub top_vertex_count: usize,
}
pub fn closed(
    d: &Dimensions,
    q: f64,
    step: f64,
    graded: Option<(&[f64], &[f64])>,
) -> Result<Laminate> {
    d.validate()?;
    let bend = Bend {
        curvature_m_inv: q,
        rigid_half_width_m: d.rigid_half_width_m,
    };
    let half = d.laminate_thickness_m / 2.;
    bend.validate(d.laminate_length_m / 2., half)?;
    bend.validate(d.laminate_length_m / 2., -half)?;
    let (u, v) = if let Some((u, v)) = graded {
        let (required_u, required_v) = axes(d, d.laminate_length_m.max(d.laminate_width_m))?;
        for (knots, required) in [(u, &required_u), (v, &required_v)] {
            if knots.len() < 2
                || knots.iter().any(|x| !x.is_finite())
                || knots.windows(2).any(|p| p[0] >= p[1])
                || knots.first() != required.first()
                || knots.last() != required.last()
                || required.iter().any(|x| !knots.contains(x))
            {
                return Err(Error::domain(
                    "Graded axes must retain exact conductor/feed bounds and rigid joins",
                ));
            }
        }
        (u.to_vec(), v.to_vec())
    } else {
        axes(d, step)?
    };
    let count = u
        .len()
        .checked_mul(v.len())
        .filter(|n| *n <= 200000)
        .ok_or_else(|| Error::domain("Material mesh exceeds 200000-vertex operational bound"))?;
    let (nu, nv) = (u.len(), v.len());
    let uv: Vec<[f64; 2]> = u.iter().flat_map(|u| v.iter().map(|v| [*u, *v])).collect();
    let mut m = Laminate {
        material_uv_m: uv.clone(),
        layer_offsets_m: vec![half; count],
        vertices_m: uv
            .iter()
            .map(|uv| bend.coordinates_unchecked(*uv, half))
            .collect(),
        triangles: Vec::new(),
        interface_ids: Vec::new(),
        metal_region_ids: Vec::new(),
        protected_face_mask: Vec::new(),
        left_feed_vertex_ids: Vec::new(),
        right_feed_vertex_ids: Vec::new(),
        top_vertex_count: count,
    };
    for i in 0..nu - 1 {
        for j in 0..nv - 1 {
            let a = i * nv + j;
            let b = (i + 1) * nv + j;
            m.triangles.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
        }
    }
    let top_faces = m.triangles.len();
    m.interface_ids = vec![0; top_faces];
    for f in m.triangles.clone() {
        m.triangles.push([f[2] + count, f[1] + count, f[0] + count]);
        m.interface_ids.push(1);
    }
    let mut edges = Vec::new();
    for i in 0..nu - 1 {
        edges.push((i * nv, (i + 1) * nv, 4));
    }
    for j in 0..nv - 1 {
        edges.push(((nu - 1) * nv + j, (nu - 1) * nv + j + 1, 3));
    }
    for i in (1..nu).rev() {
        edges.push((i * nv + nv - 1, (i - 1) * nv + nv - 1, 5));
    }
    for j in (1..nv).rev() {
        edges.push((j, j - 1, 2));
    }
    for (a, b, tag) in edges {
        m.triangles
            .extend([[a, a + count, b + count], [a, b + count, b]]);
        m.interface_ids.extend([tag, tag]);
    }
    m.material_uv_m.extend_from_slice(&uv);
    m.layer_offsets_m.extend(vec![-half; count]);
    m.vertices_m
        .extend(uv.iter().map(|uv| bend.coordinates_unchecked(*uv, -half)));
    for (index, face) in m.triangles.iter().enumerate() {
        let width = face
            .iter()
            .all(|i| m.material_uv_m[*i][1].abs() <= d.conductor_width_m / 2.);
        let left = width
            && face.iter().all(|i| {
                let u = m.material_uv_m[*i][0];
                u >= -d.conductor_tip_span_m / 2. && u <= -d.feed_gap_m / 2.
            });
        let right = width
            && face.iter().all(|i| {
                let u = m.material_uv_m[*i][0];
                u >= d.feed_gap_m / 2. && u <= d.conductor_tip_span_m / 2.
            });
        m.metal_region_ids.push(if index < top_faces {
            if left {
                1
            } else if right {
                2
            } else {
                0
            }
        } else {
            0
        });
        m.protected_face_mask.push(
            face.iter()
                .all(|i| m.material_uv_m[*i][0].abs() <= d.rigid_half_width_m),
        );
    }
    for (i, p) in uv.iter().enumerate() {
        if p[1].abs() <= d.conductor_width_m / 2. {
            if p[0] == -d.feed_gap_m / 2. {
                m.left_feed_vertex_ids.push(i);
            }
            if p[0] == d.feed_gap_m / 2. {
                m.right_feed_vertex_ids.push(i);
            }
        }
    }
    Ok(m)
}
