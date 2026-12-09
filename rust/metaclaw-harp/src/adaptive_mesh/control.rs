//! Positive control with a known answer (Python `LayeredGuideControl`) and
//! the closed-PEC Yee assembly it uses (Python `mesh.build_mesh`, PEC branch).
use super::axis::{AxisRule, AxisSpec, axis_spec};
use super::driver::AdaptiveProblem;
use super::indicator::System;
use super::numeric::{C64, argmin_distance, diff, np_max, np_min, pairwise_sum, unique};
use super::prolongation::MeshFacts;
use super::sparse::Csr;
use super::{Result, error};
use crate::physical::{EPS0, MU0};

/// Closed-PEC Yee mesh in SI-normalized energy coordinates (Python `YeeMesh`
/// fields the control reads).
#[derive(Clone, Debug)]
pub struct PecYeeMesh {
    pub shape: [usize; 3],
    pub nodes: [Vec<f64>; 3],
    /// `nh x ne` normalized curl.
    pub curl: Csr<f64>,
    pub electric_mass: Vec<f64>,
    pub loss_rate: Vec<f64>,
    pub electric_coordinates: Vec<[f64; 3]>,
    pub electric_components: Vec<u8>,
    pub electric_volume: Vec<f64>,
}

impl PecYeeMesh {
    pub fn ne(&self) -> usize {
        self.electric_mass.len()
    }
}

/// Python `build_mesh(shape, widths, epsilon_r=..., conductivity_s_m=...,
/// boundary='pec')` with `mu_r = 1`. Node coordinates are the cumulative sums
/// of the widths from zero, as in the original.
pub fn build_pec_mesh(
    widths: &[Vec<f64>; 3],
    epsilon_r: &[f64],
    conductivity_s_m: &[f64],
) -> Result<PecYeeMesh> {
    let shape: [usize; 3] = core::array::from_fn(|a| widths[a].len());
    if shape.iter().any(|&n| n < 2) {
        return Err(error("shape requires three integer cell counts >= 2"));
    }
    if widths.iter().flatten().any(|w| !w.is_finite() || *w <= 0.) {
        return Err(error("cell width must be finite and positive"));
    }
    let nodes: [Vec<f64>; 3] = core::array::from_fn(|a| {
        let mut out = vec![0.];
        let mut total = 0.;
        for w in &widths[a] {
            total += w;
            out.push(total);
        }
        out
    });
    let duals: [Vec<f64>; 3] = core::array::from_fn(|a| {
        let d = &widths[a];
        let mut out = vec![d[0] / 2.];
        out.extend(d.windows(2).map(|w| (w[0] + w[1]) / 2.));
        out.push(d[d.len() - 1] / 2.);
        out
    });
    // Electric edges: tangential indices strictly inside the PEC box.
    let mut maps: Vec<Vec<i64>> = Vec::with_capacity(3);
    let mut e_xyz = Vec::new();
    let mut e_vol = Vec::new();
    let mut e_comp = Vec::new();
    for c in 0..3 {
        let dims: [usize; 3] = core::array::from_fn(|a| shape[a] + usize::from(a != c));
        let mut index = vec![-1i64; dims[0] * dims[1] * dims[2]];
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let ijk = [i, j, k];
                    if (0..3).any(|a| a != c && (ijk[a] == 0 || ijk[a] == shape[a])) {
                        continue;
                    }
                    index[(i * dims[1] + j) * dims[2] + k] = e_vol.len() as i64;
                    e_xyz.push(core::array::from_fn(|a| {
                        if a == c {
                            nodes[a][ijk[a]] + widths[a][ijk[a]] / 2.
                        } else {
                            nodes[a][ijk[a]]
                        }
                    }));
                    let factor = |a: usize| {
                        if a == c {
                            widths[a][ijk[a]]
                        } else {
                            duals[a][ijk[a]]
                        }
                    };
                    e_vol.push(factor(0) * factor(1) * factor(2));
                    e_comp.push(c as u8);
                }
            }
        }
        maps.push(index);
    }
    let ne = e_vol.len();
    if epsilon_r.len() != ne || conductivity_s_m.len() != ne {
        return Err(error(
            "one epsilon_r and conductivity per electric edge required",
        ));
    }
    if epsilon_r.iter().any(|e| !e.is_finite() || *e <= 0.)
        || conductivity_s_m.iter().any(|s| !s.is_finite() || *s < 0.)
    {
        return Err(error(
            "epsilon_r must be positive and conductivity nonnegative",
        ));
    }
    // Magnetic faces and the raw curl, (curl E)_a = d_b E_c - d_c E_b.
    let mut triplets = Vec::new();
    let mut h_vol = Vec::new();
    for c in 0..3 {
        let dims: [usize; 3] = core::array::from_fn(|a| shape[a] + usize::from(a == c));
        let edims: [[usize; 3]; 3] =
            core::array::from_fn(|f| core::array::from_fn(|a| shape[a] + usize::from(a != f)));
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let ijk = [i, j, k];
                    let row = h_vol.len();
                    let factor = |a: usize| {
                        if a == c {
                            duals[a][ijk[a]]
                        } else {
                            widths[a][ijk[a]]
                        }
                    };
                    h_vol.push(factor(0) * factor(1) * factor(2));
                    for (derivative, field, sign) in [
                        ((c + 1) % 3, (c + 2) % 3, 1.),
                        ((c + 2) % 3, (c + 1) % 3, -1.),
                    ] {
                        for (shift, orientation) in [(0, -1.), (1, 1.)] {
                            let mut at = ijk;
                            at[derivative] += shift;
                            let d = edims[field];
                            if at.iter().zip(&d).any(|(x, n)| x >= n) {
                                continue;
                            }
                            let column = maps[field][(at[0] * d[1] + at[1]) * d[2] + at[2]];
                            if column >= 0 {
                                let value =
                                    sign * orientation / widths[derivative][ijk[derivative]];
                                triplets.push((row, column as usize, value));
                            }
                        }
                    }
                }
            }
        }
    }
    let nh = h_vol.len();
    let electric_mass: Vec<f64> = epsilon_r
        .iter()
        .zip(&e_vol)
        .map(|(e, v)| EPS0 * e * v)
        .collect();
    let row_scale: Vec<f64> = h_vol.iter().map(|v| (v / MU0).sqrt()).collect();
    let column_scale: Vec<f64> = electric_mass.iter().map(|m| 1. / m.sqrt()).collect();
    for t in &mut triplets {
        t.2 = row_scale[t.0] * t.2 * column_scale[t.1];
    }
    let curl = Csr::from_triplets(nh, ne, &triplets, true)?;
    let loss_rate = conductivity_s_m
        .iter()
        .zip(epsilon_r)
        .map(|(s, e)| s / (EPS0 * e))
        .collect();
    Ok(PecYeeMesh {
        shape,
        nodes,
        curl,
        electric_mass,
        loss_rate,
        electric_coordinates: e_xyz,
        electric_components: e_comp,
        electric_volume: e_vol,
    })
}

/// One dielectric layer `[start, stop)` along x with relative permittivity
/// `epsilon_r - i loss`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub start: f64,
    pub stop: f64,
    pub epsilon_r: f64,
    pub loss: f64,
}

/// Closed PEC guide section with a lossy dielectric layer; known answer.
///
/// `E_y = f(x) sin(pi z / Lz)`, uniform in y. The z axis is uniform with `nz`
/// cells, so `sin(pi z_k / Lz)` is an exact discrete eigenvector; the
/// x-continuum limit of the goal `f(x0)` is a transfer-matrix closed form.
/// Adapting x alone (y and z frozen) converges to that semi-discrete answer,
/// which [`LayeredGuideControl::exact`] returns. S is `f(x0)` divided by
/// `|exact|`, so the known answer has unit magnitude.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredGuideControl {
    pub length: f64,
    pub height: f64,
    pub width: f64,
    pub nz: usize,
    pub frequencies: [f64; 1],
    pub source: f64,
    pub layers: Vec<Layer>,
    pub anchors: Vec<f64>,
    /// `1/|exact|`; S values are the goal times this scale.
    pub scale: f64,
}

impl LayeredGuideControl {
    /// The Python defaults: 30 mm x 4 mm x 10 mm, nz = 4, 20 GHz, source at
    /// 6 mm, an `eps 6 - 0.6 i` layer from 12 to 18 mm.
    pub fn default_layers() -> Vec<Layer> {
        vec![
            Layer {
                start: 0.,
                stop: 0.012,
                epsilon_r: 1.,
                loss: 0.,
            },
            Layer {
                start: 0.012,
                stop: 0.018,
                epsilon_r: 6.,
                loss: 0.6,
            },
            Layer {
                start: 0.018,
                stop: 0.03,
                epsilon_r: 1.,
                loss: 0.,
            },
        ]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        length_m: f64,
        height_m: f64,
        width_m: f64,
        nz: usize,
        frequency_hz: f64,
        source_m: f64,
        layers: Vec<Layer>,
    ) -> Self {
        let mut anchors: Vec<f64> = layers.iter().flat_map(|l| [l.start, l.stop]).collect();
        anchors.extend([0., length_m, source_m]);
        let mut control = Self {
            length: length_m,
            height: height_m,
            width: width_m,
            nz,
            frequencies: [frequency_hz],
            source: source_m,
            layers,
            anchors: unique(anchors),
            scale: 1.,
        };
        control.scale = 1. / control.exact().norm();
        control
    }

    pub fn with_layers(layers: Vec<Layer>) -> Self {
        Self::new(0.03, 0.004, 0.01, 4, 20e9, 0.006, layers)
    }

    pub fn axes(&self, x_nodes: &[f64]) -> [Vec<f64>; 3] {
        [
            x_nodes.to_vec(),
            super::numeric::linspace(0., self.height, 3),
            super::numeric::linspace(0., self.width, self.nz + 1),
        ]
    }

    pub fn specs(&self, x_nodes: &[f64]) -> Result<[AxisSpec; 3]> {
        let axes = self.axes(x_nodes);
        let y = &axes[1];
        let z = &axes[2];
        Ok([
            axis_spec(&axes[0], &self.anchors, None)?,
            axis_spec(y, &y[1..y.len() - 1], Some(&[AxisRule::Frozen; 2]))?,
            axis_spec(
                z,
                &z[1..z.len() - 1],
                Some(&vec![AxisRule::Frozen; self.nz]),
            )?,
        ])
    }

    /// Arithmetic `eps'` and `eps''` over each edge's x control length (layer
    /// interfaces lie on nodes): the primal cell for Ex, the dual cell
    /// otherwise.
    fn relative(
        &self,
        positions: &[f64],
        components: &[u8],
        nodes: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let widths = diff(nodes);
        let last_cell = widths.len() - 1;
        let mut real = vec![0.; positions.len()];
        let mut imag = vec![0.; positions.len()];
        for (q, (&p, &component)) in positions.iter().zip(components).enumerate() {
            let cell = (super::numeric::searchsorted_left(nodes, p) as isize - 1)
                .clamp(0, last_cell as isize) as usize;
            let node = super::numeric::searchsorted_left(nodes, p - 1e-9 * self.length)
                .min(nodes.len() - 1);
            let (lo, hi) = if component == 0 {
                (nodes[cell], nodes[(cell + 1).min(nodes.len() - 1)])
            } else {
                let before = if node == 0 { 0. } else { widths[node - 1] };
                let after = if node < widths.len() {
                    widths[node]
                } else {
                    0.
                };
                (p - before / 2., p + after / 2.)
            };
            for layer in &self.layers {
                let fraction =
                    np_max(0., np_min(hi, layer.stop) - np_max(lo, layer.start)) / (hi - lo);
                real[q] += layer.epsilon_r * fraction;
                imag[q] += layer.loss * fraction;
            }
        }
        (real, imag)
    }

    /// The semi-discrete closed-form goal times the S scale.
    pub fn exact(&self) -> C64 {
        let omega = 2. * core::f64::consts::PI * self.frequencies[0];
        let hz = self.width / self.nz as f64;
        let root = 2. / hz * (core::f64::consts::PI * hz / (2. * self.width)).sin();
        let lambda_z = root * root;
        let propagate = |start: f64, stop: f64| -> [C64; 2] {
            let mut state = [C64::new(0., 0.), C64::new(1., 0.)];
            let ordered: Vec<&Layer> = if stop > start {
                self.layers.iter().collect()
            } else {
                self.layers.iter().rev().collect()
            };
            for layer in ordered {
                let a = layer.start.max(start.min(stop));
                let b = layer.stop.min(start.max(stop));
                if b <= a {
                    continue;
                }
                let k2 = omega * omega * MU0 * EPS0;
                let gamma = (C64::new(lambda_z, 0.)
                    - C64::new(k2 * layer.epsilon_r, -k2 * layer.loss))
                .sqrt();
                let d = (b - a) * (stop - start).signum();
                let (ch, sh) = ((gamma * d).cosh(), (gamma * d).sinh());
                state = [
                    ch * state[0] + sh / gamma * state[1],
                    gamma * sh * state[0] + ch * state[1],
                ];
            }
            state
        };
        // -f'' + (lambda_z - k0^2 eps_c) f = -i omega mu0 K delta(x - x0),
        // K = 1 A/m: the jump [f'] = i omega mu0 K joins the two solutions.
        let left = propagate(0., self.source);
        let right = propagate(self.length, self.source);
        let value = C64::new(0., omega * MU0) * left[0] * right[0]
            / (left[0] * right[1] - right[0] * left[1]);
        value * self.scale
    }
}

impl Default for LayeredGuideControl {
    fn default() -> Self {
        Self::with_layers(Self::default_layers())
    }
}

impl AdaptiveProblem for LayeredGuideControl {
    fn frequencies(&self) -> &[f64] {
        &self.frequencies
    }

    fn assemble(&self, axes: &[Vec<f64>; 3], frequency: f64) -> Result<System> {
        let omega = 2. * core::f64::consts::PI * frequency;
        let widths: [Vec<f64>; 3] = core::array::from_fn(|a| diff(&axes[a]));
        let x = &axes[0];
        let probe = build_pec_mesh(
            &widths,
            &vec![1.; edge_count(&widths)],
            &vec![0.; edge_count(&widths)],
        )?;
        let px: Vec<f64> = probe.electric_coordinates.iter().map(|p| p[0]).collect();
        let (real, imag) = self.relative(&px, &probe.electric_components, x);
        let conductivity: Vec<f64> = imag.iter().map(|i| omega * EPS0 * i).collect();
        let mesh = build_pec_mesh(&widths, &real, &conductivity)?;
        let ne = mesh.ne();
        // curl^T curl - omega^2 I + i omega diag(loss rate).
        let mut triplets: Vec<(usize, usize, C64)> = Vec::new();
        for r in 0..mesh.curl.rows {
            let (cols, values) = mesh.curl.row(r);
            for (&i, &a) in cols.iter().zip(values) {
                for (&j, &b) in cols.iter().zip(values) {
                    triplets.push((i, j, C64::new(a * b, 0.)));
                }
            }
        }
        for i in 0..ne {
            triplets.push((i, i, C64::new(-(omega * omega), omega * mesh.loss_rate[i])));
        }
        let matrix = Csr::from_triplets(ne, ne, &triplets, true)?;
        let k = argmin_distance(x, self.source);
        if k == 0 || k + 1 >= x.len() {
            return Err(error("the control source must be an interior x node"));
        }
        let dual = (x[k + 1] - x[k - 1]) / 2.;
        let z = &axes[2];
        let samples: Vec<f64> = z[1..z.len() - 1]
            .iter()
            .map(|v| {
                let s = (core::f64::consts::PI * v / self.width).sin();
                s * s
            })
            .collect();
        let norm = pairwise_sum(&samples) * (axes[1].len() - 1) as f64;
        let mut rhs = vec![C64::new(0., 0.); ne];
        let mut functional = vec![C64::new(0., 0.); ne];
        for e in 0..ne {
            let p = mesh.electric_coordinates[e];
            if mesh.electric_components[e] == 1 && (p[0] - self.source).abs() <= 1e-12 {
                let profile = (core::f64::consts::PI * p[2] / self.width).sin();
                let inverse_root = 1. / mesh.electric_mass[e].sqrt();
                rhs[e] = C64::new(
                    0.,
                    -omega * mesh.electric_volume[e] * inverse_root * (profile / dual),
                );
                functional[e] = C64::new(profile / norm / mesh.electric_mass[e].sqrt(), 0.);
            }
        }
        let facts = MeshFacts::without_pec(axes.clone(), mesh.electric_mass.clone());
        let mut system = System::new(matrix, rhs, functional, Csr::identity(ne), facts);
        system.s_scale = C64::new(self.scale, 0.);
        Ok(system)
    }
}

fn edge_count(widths: &[Vec<f64>; 3]) -> usize {
    let n: [usize; 3] = core::array::from_fn(|a| widths[a].len());
    (0..3)
        .map(|c| {
            (0..3)
                .map(|a| if a == c { n[a] } else { n[a] - 1 })
                .product::<usize>()
        })
        .sum()
}
