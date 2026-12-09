//! Sparse broadband TFSF binding on the native Yee lattice.
use super::{
    aux_line::AuxLine,
    full_wave::{FullWaveMode, ModeFamily, WaveComplex as C},
    source,
};
use crate::physical::PhysicalMesh;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct BroadbandSource {
    pub h: Vec<(u64, f64)>,
    pub e: Vec<(u64, f64)>,
    pub aux: AuxLine,
    pub port: usize,
    pub mode: usize,
}

/// Remove the fixed quadrature phase used by the closed-form TE/TM solution.
pub fn real_mode(mode: &mut FullWaveMode) -> Result<()> {
    if mode.family == ModeFamily::Tem {
        return Ok(());
    }
    if mode.beta_per_m.im != 0. {
        return Err("Wave-port continuations must be lossless.".into());
    }
    let rotate = C::new(0., -1.);
    for z in mode
        .e_u
        .iter_mut()
        .chain(&mut mode.e_v)
        .chain(&mut mode.h_u)
        .chain(&mut mode.h_v)
        .chain(&mut mode.scalar_longitudinal)
    {
        *z *= rotate;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn compile(
    mesh: &PhysicalMesh,
    layers: [[usize; 2]; 3],
    axis: usize,
    plane: usize,
    direction: i8,
    mode: &FullWaveMode,
    aux: AuxLine,
    port: usize,
    mode_index: usize,
) -> Result<BroadbandSource> {
    if axis >= 3
        || !matches!(direction, -1 | 1)
        || !aux.eps.is_finite()
        || !aux.mu.is_finite()
        || aux.eps <= 0.
        || aux.mu <= 0.
    {
        return Err(
            "Broadband source requires a native axis and a positive finite modal medium.".into(),
        );
    }
    let source_node = plane.checked_add_signed(-(direction as isize)).ok_or(
        "Wave ports need at least four clear cells between the source plane and the absorber.",
    )?;
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let [nu, nv] = mode.shape;
    if nu + 1 != mesh.axes[u].len()
        || nv + 1 != mesh.axes[v].len()
        || mode.e_u.len() != nu * (nv + 1)
        || mode.h_v.len() != mode.e_u.len()
        || mode.e_v.len() != (nu + 1) * nv
        || mode.h_u.len() != mode.e_v.len()
    {
        return Err("Broadband source mode does not match the native transverse lattice.".into());
    }
    let z_field = (aux.mu / aux.eps).sqrt();
    let mut e = vec![C::default(); mesh.layout.count(true)];
    let mut h = vec![C::default(); mesh.layout.count(false)];
    let field_z = if mode.family == ModeFamily::Tem {
        z_field
    } else {
        mode.impedance_ohm.re
    };
    for (id, value) in e.iter_mut().enumerate() {
        let (component, q) = mesh.layout.decode(id, true);
        if component == axis || mesh.pec[id] != 0 {
            continue;
        }
        let i = q[u] + usize::from(component != u);
        let j = q[v] + usize::from(component != v);
        let shape = if component == u {
            mode.e_u[j * nu + i]
        } else {
            mode.e_v[j * (nu + 1) + i]
        };
        *value = shape * mesh.mass[id].sqrt();
    }
    for (id, value) in h.iter_mut().enumerate() {
        let (component, q) = mesh.layout.decode(id, false);
        if component == axis {
            continue;
        }
        let i = q[u];
        let j = q[v];
        let shape = if component == u {
            mode.h_u[j * (nu + 1) + i]
        } else {
            mode.h_v[j * nu + i]
        };
        let control = mesh.control(id, true);
        let volume = (0..3)
            .map(|a| control[2 * a + 1] - control[2 * a])
            .product::<f64>();
        *value = shape * (direction as f64 * field_z * volume / mesh.sh[id]);
    }
    let correction = source::compile_tfsf(
        mesh,
        aux.dt,
        mode.frequency_hz,
        axis,
        source_node,
        direction,
        &e,
        &h,
        layers,
    )?;
    let sparse = |records: Vec<(usize, C)>, electric: bool| -> Result<Vec<(u64, f64)>> {
        let expected = if electric {
            source_node - 1
        } else {
            source_node - usize::from(direction > 0)
        };
        records
            .into_iter()
            .map(|(id, z)| {
                let (component, q) = mesh.layout.decode(id, electric);
                if z.im != 0.
                    || q[axis] != expected
                    || component == axis
                    || (electric && mesh.pec[id] != 0)
                {
                    return Err(
                        "Broadband source correction is outside its real transverse plane.".into(),
                    );
                }
                Ok((id as u64, z.re))
            })
            .collect()
    };
    let e = sparse(correction.correction_e, true)?;
    let h = sparse(correction.correction_h, false)?;
    if e.is_empty() || h.is_empty() {
        return Err("Broadband source has no nonzero transverse corrections.".into());
    }
    Ok(BroadbandSource {
        e,
        h,
        aux,
        port,
        mode: mode_index,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelKind {
    Mode,
    Leak,
    Beta,
    Line,
}

#[derive(Clone, Copy, Debug)]
pub struct Channel {
    pub kind: ChannelKind,
    pub port: usize,
    pub mode: usize,
    pub plane: usize,
}

#[derive(Clone, Debug, Default)]
pub struct RecordPlan {
    pub channels: Vec<Channel>,
    pub e_offsets: Vec<u64>,
    pub e_indices: Vec<u64>,
    pub e_weights: Vec<f64>,
    pub h_offsets: Vec<u64>,
    pub h_indices: Vec<u64>,
    pub h_weights: Vec<f64>,
    /// Channel-major, then frequency. Each entry scales E and H separately.
    pub scales: Vec<[f64; 2]>,
}

impl RecordPlan {
    pub fn push(&mut self, channel: Channel, electric: &[(usize, f64)], magnetic: &[(usize, f64)]) {
        if self.channels.is_empty() {
            self.e_offsets.push(0);
            self.h_offsets.push(0);
        }
        self.channels.push(channel);
        for &(j, w) in electric {
            if w != 0. {
                self.e_indices.push(j as u64);
                self.e_weights.push(w);
            }
        }
        for &(j, w) in magnetic {
            if w != 0. {
                self.h_indices.push(j as u64);
                self.h_weights.push(w);
            }
        }
        self.e_offsets.push(self.e_indices.len() as u64);
        self.h_offsets.push(self.h_indices.len() as u64);
    }

    pub fn record_words(&self, steps: usize) -> Result<usize> {
        steps
            .checked_mul(2 * self.channels.len())
            .filter(|n| *n <= 512 * 1024 * 1024 / 8)
            .ok_or("Wave-port time record exceeds 512 MiB.".into())
    }

    pub fn validate(&self, ne: usize, nh: usize) -> Result<()> {
        let check = |offsets: &[u64], idx: &[u64], weights: &[f64], len: usize| {
            offsets.len() == self.channels.len() + 1
                && offsets.first() == Some(&0)
                && offsets.last() == Some(&(idx.len() as u64))
                && offsets.windows(2).all(|w| w[0] <= w[1])
                && idx.len() == weights.len()
                && idx.iter().all(|i| *i < len as u64)
                && weights.iter().all(|w| w.is_finite())
        };
        if self.channels.is_empty()
            || !check(&self.e_offsets, &self.e_indices, &self.e_weights, ne)
            || !check(&self.h_offsets, &self.h_indices, &self.h_weights, nh)
        {
            return Err("Wave-port record CSR is invalid.".into());
        }
        Ok(())
    }

    pub fn record(&self, e: &[f64], h: &[f64], row: &mut [f64]) {
        let sum = |c: usize, offsets: &[u64], idx: &[u64], weights: &[f64], field: &[f64]| {
            (offsets[c] as usize..offsets[c + 1] as usize)
                .map(|i| weights[i] * field[idx[i] as usize])
                .sum()
        };
        for (c, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            pair[0] = sum(c, &self.e_offsets, &self.e_indices, &self.e_weights, e);
            pair[1] = sum(c, &self.h_offsets, &self.h_indices, &self.h_weights, h);
        }
    }
}
