//! Owned Cartesian Yee topology and SI metric normalization (`mesh.py`).
//!
//! Periodic or closed PEC boxes, positive isotropic epsilon/mu and
//! nonnegative instantaneous conductivity are the admitted spatial scope.
//! Arithmetic follows NumPy elementwise order exactly: dual widths, node
//! cumulative sums, `prod(axis=1)` volumes (left to right), and the curl
//! value `(sqrt(V_h/mu)[row] * (+-1/w)) * (1/sqrt(eps V_e))[col]` from the two
//! diagonal sparse products. Index maps enumerate `np.indices` in C order.
use super::csr::Csr;
use super::error::{GenericError, GenericResult};
use serde_json::{Value, json};

pub const EPS0: f64 = 8.8541878128e-12;
pub const MU0: f64 = 1.25663706212e-6;
pub const DEFAULT_MAX_STATES: usize = 2_000_000;

/// `1/sqrt(EPS0*MU0)`.
pub fn c0() -> f64 {
    1. / (EPS0 * MU0).sqrt()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    Pec,
    Periodic,
}
impl Boundary {
    pub fn parse(text: &str) -> GenericResult<Self> {
        match text {
            "pec" => Ok(Self::Pec),
            "periodic" => Ok(Self::Periodic),
            _ => Err(GenericError::value(
                "Only closed PEC and periodic boundaries are qualified here",
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Pec => "pec",
            Self::Periodic => "periodic",
        }
    }
}

/// Scalar broadcast or one value per entry (`np.broadcast_to`).
#[derive(Clone, Debug, PartialEq)]
pub enum Coefficient {
    Scalar(f64),
    Array(Vec<f64>),
}
impl Coefficient {
    fn broadcast(&self, count: usize, name: &str, positive: bool) -> GenericResult<Vec<f64>> {
        let values = match self {
            Self::Scalar(v) => vec![*v; count],
            Self::Array(v) if v.len() == count => v.clone(),
            Self::Array(v) if v.len() == 1 => vec![v[0]; count],
            Self::Array(_) => {
                return Err(GenericError::value(format!(
                    "operands could not be broadcast for {name}"
                )));
            }
        };
        let bad = values
            .iter()
            .any(|&x| !x.is_finite() || if positive { x <= 0. } else { x < 0. });
        if bad {
            return Err(GenericError::value(format!(
                "{name} must be finite and {}",
                if positive { "positive" } else { "nonnegative" }
            )));
        }
        Ok(values)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeshSpec {
    pub shape: [usize; 3],
    pub spacing_m: [Coefficient; 3],
    pub epsilon_r: Coefficient,
    pub mu_r: Coefficient,
    pub conductivity_s_m: Coefficient,
    pub boundary: Boundary,
    pub max_states: usize,
}
impl Default for MeshSpec {
    fn default() -> Self {
        Self {
            shape: [8, 8, 8],
            spacing_m: [
                Coefficient::Scalar(1e-3),
                Coefficient::Scalar(1e-3),
                Coefficient::Scalar(1e-3),
            ],
            epsilon_r: Coefficient::Scalar(1.),
            mu_r: Coefficient::Scalar(1.),
            conductivity_s_m: Coefficient::Scalar(0.),
            boundary: Boundary::Pec,
            max_states: DEFAULT_MAX_STATES,
        }
    }
}
impl MeshSpec {
    pub fn new(shape: [usize; 3], spacing_m: f64, boundary: Boundary) -> Self {
        Self {
            shape,
            spacing_m: [
                Coefficient::Scalar(spacing_m),
                Coefficient::Scalar(spacing_m),
                Coefficient::Scalar(spacing_m),
            ],
            boundary,
            ..Self::default()
        }
    }
    /// The validated case `mesh` object (`build_mesh(**case['mesh'])`).
    pub fn from_case(mesh: &Value) -> GenericResult<Self> {
        let object = mesh
            .as_object()
            .ok_or_else(|| GenericError::value("Mesh has missing or unknown fields"))?;
        let shape_values = object
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| GenericError::value("Mesh shape requires three integers >=2"))?;
        if shape_values.len() != 3 {
            return Err(GenericError::value(
                "shape requires three integer cell counts >= 2",
            ));
        }
        let mut shape = [0usize; 3];
        for (a, v) in shape_values.iter().enumerate() {
            shape[a] = v.as_u64().ok_or_else(|| {
                GenericError::value("shape requires three integer cell counts >= 2")
            })? as usize;
        }
        let spacing = object
            .get("spacing_m")
            .and_then(Value::as_array)
            .ok_or_else(|| GenericError::value("Three metric axes required"))?;
        if spacing.len() != 3 {
            return Err(GenericError::value(
                "three Cartesian spacings or width arrays are required",
            ));
        }
        let coefficient = |v: &Value| -> GenericResult<Coefficient> {
            if let Some(x) = v.as_f64() {
                return Ok(Coefficient::Scalar(x));
            }
            let items = v
                .as_array()
                .ok_or_else(|| GenericError::value("numeric coefficient required"))?;
            Ok(Coefficient::Array(
                items
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .ok_or_else(|| GenericError::value("numeric coefficient required"))
                    })
                    .collect::<GenericResult<_>>()?,
            ))
        };
        let optional = |key: &str, default: f64| -> GenericResult<Coefficient> {
            object
                .get(key)
                .map_or(Ok(Coefficient::Scalar(default)), coefficient)
        };
        Ok(Self {
            shape,
            spacing_m: [
                coefficient(&spacing[0])?,
                coefficient(&spacing[1])?,
                coefficient(&spacing[2])?,
            ],
            epsilon_r: optional("epsilon_r", 1.)?,
            mu_r: optional("mu_r", 1.)?,
            conductivity_s_m: optional("conductivity_s_m", 0.)?,
            boundary: Boundary::parse(
                object
                    .get("boundary")
                    .and_then(Value::as_str)
                    .unwrap_or("pec"),
            )?,
            max_states: DEFAULT_MAX_STATES,
        })
    }
}

/// Immutable assembled mesh. Field state vectors are energy coordinates
/// `sqrt(mass) * field` (sqrt(J)). No `PartialEq`: `ne()` must not resolve
/// to `PartialEq::ne` through `Arc`.
#[derive(Clone, Debug)]
pub struct YeeMesh {
    pub shape: [usize; 3],
    pub axes_m: [Vec<f64>; 3],
    pub widths_m: [Vec<f64>; 3],
    pub boundary: Boundary,
    /// Normalized curl (nh x ne), canonical, FP64.
    pub curl: Csr<f64>,
    pub electric_mass: Vec<f64>,
    pub magnetic_mass: Vec<f64>,
    pub loss_rate: Vec<f64>,
    pub electric_coordinates_m: Vec<[f64; 3]>,
    pub magnetic_coordinates_m: Vec<[f64; 3]>,
    pub electric_components: Vec<u8>,
    pub magnetic_components: Vec<u8>,
    pub electric_volume_m3: Vec<f64>,
    pub magnetic_volume_m3: Vec<f64>,
    pub cfl_dt_s: f64,
}

impl YeeMesh {
    pub fn ne(&self) -> usize {
        self.curl.cols
    }
    pub fn nh(&self) -> usize {
        self.curl.rows
    }

    /// J in A/m^2 -> e derivative; positive J removes field energy.
    /// `current` is row-major (ne x lanes).
    pub fn normalized_current(&self, current: &[f64], lanes: usize) -> GenericResult<Vec<f64>> {
        if current.len() != self.ne() * lanes {
            return Err(GenericError::value(
                "current density must match electric states",
            ));
        }
        Ok(current
            .iter()
            .enumerate()
            .map(|(t, v)| {
                let i = t / lanes;
                v * (-self.electric_volume_m3[i] / self.electric_mass[i].sqrt())
            })
            .collect())
    }

    /// Energy coordinates -> physical E (V/m) and H (A/m) in field precision.
    pub fn physical_fields<T: crate::local_coupling::scalar::Real>(
        &self,
        e: &[T],
        h: &[T],
        lanes: usize,
    ) -> (Vec<T>, Vec<T>) {
        let es: Vec<T> = self
            .electric_mass
            .iter()
            .map(|m| T::from_f64(m.sqrt()))
            .collect();
        let hs: Vec<T> = self
            .magnetic_mass
            .iter()
            .map(|m| T::from_f64(m.sqrt()))
            .collect();
        (
            e.iter()
                .enumerate()
                .map(|(t, &v)| v / es[t / lanes])
                .collect(),
            h.iter()
                .enumerate()
                .map(|(t, &v)| v / hs[t / lanes])
                .collect(),
        )
    }

    pub fn metadata(&self) -> Value {
        json!({
            "topology": "cartesian_yee", "boundary": self.boundary.name(),
            "shape": self.shape, "electric_states": self.ne(),
            "magnetic_states": self.nh(), "curl_nnz": self.curl.nnz(),
            "cfl_dt_s": self.cfl_dt_s,
            "field_coordinates": "E primal edge center; H primary face center",
            "state_units": "sqrt(joule)", "physical_E_units": "V/m", "physical_H_units": "A/m",
            "absorbing_boundary": false, "nonconforming_refinement": false,
            "operator_bytes": self.curl.scipy_bytes(),
            "material_model": "positive instantaneous epsilon/mu; nonnegative conductivity"
        })
    }

    /// The same mesh with a replaced loss vector (test/diagnostic analogue of
    /// `dataclasses.replace`).
    pub fn with_loss_rate(&self, loss_rate: Vec<f64>) -> Self {
        Self {
            loss_rate,
            ..self.clone()
        }
    }
}

fn component_dims(
    shape: [usize; 3],
    boundary: Boundary,
    component: usize,
    electric: bool,
) -> [usize; 3] {
    let mut dims = shape;
    for (axis, d) in dims.iter_mut().enumerate() {
        let grow = if electric {
            boundary == Boundary::Pec && axis != component
        } else {
            boundary == Boundary::Pec && axis == component
        };
        if grow {
            *d += 1;
        }
    }
    dims
}

pub fn build_mesh(spec: &MeshSpec) -> GenericResult<YeeMesh> {
    let shape = spec.shape;
    if shape.iter().any(|&n| n < 2) {
        return Err(GenericError::value(
            "shape requires three integer cell counts >= 2",
        ));
    }
    let count = shape
        .iter()
        .try_fold(1usize, |p, &n| p.checked_mul(n + 1))
        .and_then(|p| p.checked_mul(6));
    if count.is_none_or(|c| c > spec.max_states) {
        return Err(GenericError::memory(
            "Yee state count exceeds the finite mesh admission",
        ));
    }
    let boundary = spec.boundary;
    let mut widths: [Vec<f64>; 3] = Default::default();
    for a in 0..3 {
        widths[a] = spec.spacing_m[a].broadcast(shape[a], "cell width", true)?;
    }
    let nodes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        let mut out = vec![0.];
        let mut sum = 0.;
        for &d in &widths[a] {
            sum += d;
            out.push(sum);
        }
        out
    });
    let duals: [Vec<f64>; 3] = core::array::from_fn(|a| {
        let d = &widths[a];
        let n = d.len();
        match boundary {
            Boundary::Periodic => (0..n)
                .map(|i| (if i == 0 { d[n - 1] } else { d[i - 1] } + d[i]) / 2.)
                .collect(),
            Boundary::Pec => {
                let mut out = vec![d[0] / 2.];
                out.extend((0..n - 1).map(|i| (d[i] + d[i + 1]) / 2.));
                out.push(d[n - 1] / 2.);
                out
            }
        }
    });
    // Electric maps, coordinates and dual volumes.
    let mut maps: Vec<(usize, [usize; 3], Vec<i64>)> = Vec::new();
    let mut e_xyz = Vec::new();
    let mut e_vol = Vec::new();
    let mut e_comp = Vec::new();
    let mut offset = 0usize;
    for component in 0..3 {
        let dims = component_dims(shape, boundary, component, true);
        let total = dims[0] * dims[1] * dims[2];
        let mut index = vec![-1i64; total];
        for (flat, slot) in index.iter_mut().enumerate() {
            let ijk = [
                flat / (dims[1] * dims[2]),
                (flat / dims[2]) % dims[1],
                flat % dims[2],
            ];
            let valid = boundary == Boundary::Periodic
                || (0..3).all(|a| a == component || (ijk[a] > 0 && ijk[a] < shape[a]));
            if !valid {
                continue;
            }
            *slot = offset as i64;
            offset += 1;
            let mut xyz = [0.; 3];
            let mut volume = 0.;
            for a in 0..3 {
                xyz[a] = nodes[a][ijk[a]]
                    + if a == component {
                        widths[a][ijk[a]] / 2.
                    } else {
                        0.
                    };
                let v = if a == component {
                    widths[a][ijk[a]]
                } else {
                    duals[a][ijk[a]]
                };
                volume = if a == 0 { v } else { volume * v };
            }
            e_xyz.push(xyz);
            e_vol.push(volume);
            e_comp.push(component as u8);
        }
        maps.push((component, dims, index));
    }
    let ne = offset;
    // Magnetic coordinates, volumes and raw curl triplets.
    let mut h_xyz = Vec::new();
    let mut h_vol = Vec::new();
    let mut h_comp = Vec::new();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let mut h_offset = 0usize;
    for component in 0..3 {
        let dims = component_dims(shape, boundary, component, false);
        let total = dims[0] * dims[1] * dims[2];
        let decode = |flat: usize| {
            [
                flat / (dims[1] * dims[2]),
                (flat / dims[2]) % dims[1],
                flat % dims[2],
            ]
        };
        for flat in 0..total {
            let ijk = decode(flat);
            let mut xyz = [0.; 3];
            let mut volume = 0.;
            for a in 0..3 {
                xyz[a] = nodes[a][ijk[a]]
                    + if a == component {
                        0.
                    } else {
                        widths[a][ijk[a]] / 2.
                    };
                let v = if a == component {
                    duals[a][ijk[a]]
                } else {
                    widths[a][ijk[a]]
                };
                volume = if a == 0 { v } else { volume * v };
            }
            h_xyz.push(xyz);
            h_vol.push(volume);
            h_comp.push(component as u8);
        }
        // (curl E)_a = d_b E_c - d_c E_b, cyclic (a,b,c); blocks in Python order.
        for (derivative, field, sign) in [
            ((component + 1) % 3, (component + 2) % 3, 1f64),
            ((component + 2) % 3, (component + 1) % 3, -1f64),
        ] {
            let (_, fdims, fmap) = &maps[field];
            for (shift, orientation) in [(0usize, -1f64), (1usize, 1f64)] {
                for flat in 0..total {
                    let ijk = decode(flat);
                    let mut q = ijk;
                    q[derivative] += shift;
                    if boundary == Boundary::Periodic {
                        q[derivative] %= shape[derivative];
                    }
                    let column = fmap[(q[0] * fdims[1] + q[1]) * fdims[2] + q[2]];
                    if column >= 0 {
                        triplets.push((
                            h_offset + flat,
                            column as usize,
                            sign * orientation / widths[derivative][ijk[derivative]],
                        ));
                    }
                }
            }
        }
        h_offset += total;
    }
    let nh = h_offset;
    let eps: Vec<f64> = spec
        .epsilon_r
        .broadcast(ne, "epsilon_r", true)?
        .iter()
        .map(|v| EPS0 * v)
        .collect();
    let mu: Vec<f64> = spec
        .mu_r
        .broadcast(nh, "mu_r", true)?
        .iter()
        .map(|v| MU0 * v)
        .collect();
    let sigma = spec
        .conductivity_s_m
        .broadcast(ne, "conductivity_s_m", false)?;
    let em: Vec<f64> = eps.iter().zip(&e_vol).map(|(a, b)| a * b).collect();
    let hm: Vec<f64> = mu.iter().zip(&h_vol).map(|(a, b)| a * b).collect();
    let raw = Csr::from_triplets(nh, ne, &triplets);
    let left: Vec<f64> = h_vol.iter().zip(&mu).map(|(v, m)| (v / m).sqrt()).collect();
    let right: Vec<f64> = em.iter().map(|m| 1. / m.sqrt()).collect();
    let mut curl = raw;
    for r in 0..nh {
        for k in curl.indptr[r]..curl.indptr[r + 1] {
            curl.data[k] = (left[r] * curl.data[k]) * right[curl.indices[k]];
        }
    }
    let curl = curl.eliminate_zeros();
    let bound = curl.norm_bound();
    let cfl = if bound != 0. {
        2. / bound
    } else {
        f64::INFINITY
    };
    let loss_rate = sigma.iter().zip(&eps).map(|(s, e)| s / e).collect();
    Ok(YeeMesh {
        shape,
        axes_m: nodes,
        widths_m: widths,
        boundary,
        curl,
        electric_mass: em,
        magnetic_mass: hm,
        loss_rate,
        electric_coordinates_m: e_xyz,
        magnetic_coordinates_m: h_xyz,
        electric_components: e_comp,
        magnetic_components: h_comp,
        electric_volume_m3: e_vol,
        magnetic_volume_m3: h_vol,
        cfl_dt_s: cfl,
    })
}

/// `mesh.operator_norm_bound` for any canonical operator.
pub fn operator_norm_bound<V: crate::local_coupling::scalar::Real>(matrix: &Csr<V>) -> f64 {
    matrix.norm_bound()
}
