//! Convert the normalized, staggered HARP operator into physical FP32 fields.
//! Only the enclosing PEC grid with vacuum Hodge masses and spatially uniform
//! free-edge conduction admits these six 1-D stencil tables.
use super::{MultiTerminalConfig, tiled_abi::TiledMetric};
use metaclaw_harp::{
    Layout,
    physical::{EPS0, MU0},
};

pub(super) struct Mesh {
    pub dims: [usize; 3],
    pub primal: [Vec<f64>; 3],
    pub dual: [Vec<f64>; 3],
}

impl Mesh {
    fn new(layout: &Layout, widths: &[f64]) -> Self {
        let dims = std::array::from_fn(|a| layout.v[a] as usize);
        let primal: [Vec<f64>; 3] = std::array::from_fn(|a| {
            let start = layout.v[28 + a] as usize;
            widths[start..start + dims[a]].to_vec()
        });
        let dual = primal.each_ref().map(|w| {
            let mut v = Vec::with_capacity(w.len() + 1);
            v.push(0.5 * w[0]);
            v.extend(w.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])));
            v.push(0.5 * w[w.len() - 1]);
            v
        });
        Self { dims, primal, dual }
    }

    pub fn index(&self, [x, y, z]: [usize; 3]) -> usize {
        (x * self.dims[1] + y) * self.dims[2] + z
    }

    pub fn volume(&self, electric: bool, c: usize, q: [usize; 3]) -> f64 {
        let width = |a: usize| {
            if (a == c) == electric {
                self.primal[a][q[a]]
            } else {
                self.dual[a][q[a]]
            }
        };
        width(0usize) * width(1) * width(2)
    }
}

fn physical_e(layout: &Layout, i: usize) -> (usize, [usize; 3]) {
    let (c, mut q) = layout.decode32(i, true);
    for (a, x) in q.iter_mut().enumerate() {
        *x += usize::from(a != c);
    }
    (c, q)
}

fn fp32(value: f64) -> Option<f32> {
    let f = value as f32;
    (f.is_finite() && (f != 0. || value == 0.)).then_some(f)
}

fn same_mass(ratio: f64) -> bool {
    // The native mesh takes differences between absolute node midpoints,
    // whereas the dual widths here average adjacent primal interval widths.
    (ratio - 1.).abs() <= 2e-12
}

pub(super) struct Prepared {
    pub mesh: Mesh,
    pub material: Vec<u8>,
    pub h_axis: [Vec<f32>; 3],
    pub e_axis: [Vec<f32>; 3],
    pub damping: f32,
    pub metrics: [Vec<TiledMetric>; 2],
    pub beta: [f64; 2],
    pub spans: [[usize; 2]; 2],
}

impl Prepared {
    /// The caller validates the native shapes, disjoint supports, source and
    /// grid first. A valid operator outside this narrower equivalence class
    /// goes back through the normal dispatcher before acquiring a context.
    pub fn from_valid(c: &MultiTerminalConfig<'_, f64>) -> Option<Self> {
        let f = &c.coefficients;
        if c.terminals.len() != 2
            || c.resistances != [50., 50.]
            || c.terminals.iter().any(|t| t.indices.len() > 32)
            || c.pulse.len() > u32::MAX as usize
            || !super::closed_cavity(f)
        {
            return None;
        }
        let mesh = Mesh::new(&c.layout, f.widths);
        let [nx, ny, nz] = mesh.dims;
        let halo = ny * nz;
        let cells = nx * halo;
        // launch_value uses a 32-bit unsigned logical thread count; a fused
        // electric grid can contain two extra leading CTAs.
        if (halo.div_ceil(256) * nx + 2) * 256 > u32::MAX as usize
            || cells + 2 * halo > i32::MAX as usize
        {
            return None;
        }
        let mut material = vec![7u8; cells];
        let mut spans = [[nx, 0]; 2];
        let mut metrics: [Vec<TiledMetric>; 2] = Default::default();
        let mut beta = [0.; 2];
        let reciprocal = |w: f64| fp32(w.recip()).map(f64::from);
        for (p, terminal) in c.terminals.iter().enumerate() {
            for (&i, &g) in terminal.indices.iter().zip(terminal.g) {
                let (component, q) = physical_e(&c.layout, i);
                if component != 0 || f.pec[i] != 0 || f.ca[i] != 1. || f.cb[i] != c.dt {
                    return None;
                }
                let idx = mesh.index(q);
                if material[idx] & 8 != 0 {
                    return None;
                }
                material[idx] |= 8;
                spans[p][0] = spans[p][0].min(q[0]);
                spans[p][1] = spans[p][1].max(q[0]);
                let ie = f.ie[i];
                let norm = c.dt / (EPS0 * ie);
                let normalized_y = norm * reciprocal(mesh.dual[1][q[1]])?;
                let normalized_z = norm * reciprocal(mesh.dual[2][q[2]])?;
                if !normalized_y.is_finite()
                    || !normalized_z.is_finite()
                    || normalized_y <= 0.
                    || normalized_z <= 0.
                {
                    return None;
                }
                metrics[p].push(TiledMetric {
                    index: idx as u64,
                    coupling: g,
                    ie,
                    normalized_y,
                    normalized_z,
                });
                beta[p] += c.dt * g * g;
            }
            if !beta[p].is_finite() || beta[p] <= 0. {
                return None;
            }
        }
        let mut bulk = None;
        for (i, &ie) in f.ie.iter().enumerate() {
            let (component, q) = physical_e(&c.layout, i);
            let volume = mesh.volume(true, component, q);
            if !same_mass(ie * ie * (EPS0 * volume)) {
                return None;
            }
            if f.pec[i] != 0 {
                continue;
            }
            let tag = &mut material[mesh.index(q)];
            *tag &= !(1 << component);
            if component == 0 && *tag & 8 != 0 {
                continue;
            }
            let pair = (f.ca[i], f.cb[i]);
            if bulk.get_or_insert(pair) != &pair {
                return None;
            }
        }
        for (i, &sh) in f.sh.iter().enumerate() {
            let (component, q) = c.layout.decode32(i, false);
            if !same_mass(sh * sh * MU0 / mesh.volume(false, component, q)) {
                return None;
            }
        }
        let (ca, cb) = bulk.unwrap_or((1., c.dt));
        if ca <= 0. || ca > 1. || cb <= 0. {
            return None;
        }
        let mut h_axis: [Vec<f32>; 3] = Default::default();
        let mut e_axis: [Vec<f32>; 3] = Default::default();
        for a in 0..3 {
            for i in 0..mesh.dims[a] {
                h_axis[a].push(fp32(c.dt / MU0 * reciprocal(mesh.primal[a][i])?)?);
                e_axis[a].push(fp32(cb / EPS0 * reciprocal(mesh.dual[a][i])?)?);
            }
        }
        Some(Self {
            mesh,
            material,
            h_axis,
            e_axis,
            damping: fp32(ca - 1.)?,
            metrics,
            beta,
            spans,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::{
        physical::PhysicalMesh,
        two_port::{FieldCoefficients, Terminal},
    };

    #[test]
    fn tiled_tags_and_sparse_metrics_match_native_staggered_coordinates() {
        let axis = vec![0., 0.0003, 0.0007, 0.0014, 0.0021];
        let mut mesh =
            PhysicalMesh::compile([axis.clone(), axis.clone(), axis], &[], &[], &[]).unwrap();
        let layout = mesh.layout;
        let ex = |q| layout.electric_index(0, q).unwrap();
        let support = [
            [ex([1, 2, 2]), ex([1, 1, 1])],
            [ex([3, 1, 3]), ex([2, 2, 2])],
        ];
        let metal = ex([0, 2, 1]);
        mesh.pec[metal] = 1;
        let terminals = support.each_ref().map(|ids| Terminal {
            indices: ids,
            g: &[1e6, -2e6],
        });
        let dt = 1e-13;
        let mut ca = vec![0.999; mesh.ie.len()];
        let mut cb = vec![dt * 0.9995; mesh.ie.len()];
        for &idx in support.iter().flatten() {
            ca[idx] = 1.;
            cb[idx] = dt;
        }
        let profile = [1., 0., 0.3].repeat(layout.profile_rows());
        let f = FieldCoefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &profile,
            pec: &mesh.pec,
        };
        let c = MultiTerminalConfig {
            layout,
            coefficients: f,
            dt,
            pulse: &[1., 2., 3.],
            terminals: &terminals,
            resistances: &[50., 50.],
            driven: 1,
            threads: 1,
        };
        let prep = Prepared::from_valid(&c).unwrap();
        assert_eq!(prep.spans, [[1, 1], [2, 3]]);
        assert_eq!(prep.material.len(), 64);
        assert_eq!(prep.material[0], 7);
        assert_eq!(prep.material[prep.mesh.index([0, 2, 1])] & 1, 1);
        assert_eq!(prep.material[prep.mesh.index([1, 2, 2])], 8);
        assert_eq!(prep.material.iter().filter(|&&m| m & 8 != 0).count(), 4);
        for (k, t) in terminals.iter().enumerate() {
            for (lane, &idx) in t.indices.iter().enumerate() {
                let (_, q) = physical_e(&layout, idx);
                let m = &prep.metrics[k][lane];
                assert_eq!(m.index as usize, prep.mesh.index(q));
                assert_eq!((m.ie, m.coupling), (mesh.ie[idx], t.g[lane]));
            }
        }

        // Valid native operators outside the specialization must return to the dispatcher.
        let unsupported = |f| {
            Prepared::from_valid(&MultiTerminalConfig {
                coefficients: f,
                ..c
            })
            .is_none()
        };
        let mut nonuniform = ca.clone();
        nonuniform[ex([0, 1, 1])] = 0.7;
        assert!(unsupported(FieldCoefficients {
            ca: &nonuniform,
            ..f
        }));
        let mut lossy_port = cb.clone();
        lossy_port[support[0][0]] *= 0.9;
        assert!(unsupported(FieldCoefficients {
            cb: &lossy_port,
            ..f
        }));
        let mut dielectric = mesh.ie.clone();
        dielectric[ex([1, 2, 3])] *= 0.5;
        assert!(unsupported(FieldCoefficients {
            ie: &dielectric,
            ..f
        }));
        let mut permeable = mesh.sh.clone();
        *permeable.last_mut().unwrap() *= 1.01;
        assert!(unsupported(FieldCoefficients {
            sh: &permeable,
            ..f
        }));
        let mut cpml = profile.clone();
        cpml[1] = 0.0001;
        assert!(unsupported(FieldCoefficients {
            profiles: &cpml,
            ..f
        }));
        assert!(
            Prepared::from_valid(&MultiTerminalConfig {
                resistances: &[75., 50.],
                ..c
            })
            .is_none()
        );
        let ey = [layout.electric_index(1, [1, 1, 1]).unwrap()];
        let non_ex = [
            Terminal {
                indices: &ey,
                g: &[1.],
            },
            terminals[1],
        ];
        assert!(
            Prepared::from_valid(&MultiTerminalConfig {
                terminals: &non_ex,
                ..c
            })
            .is_none()
        );
        let too_many = [support[0][0]; 33];
        let two_warps = [
            Terminal {
                indices: &too_many,
                g: &[1.; 33],
            },
            terminals[1],
        ];
        assert!(
            Prepared::from_valid(&MultiTerminalConfig {
                terminals: &two_warps,
                ..c
            })
            .is_none()
        );
    }
}
