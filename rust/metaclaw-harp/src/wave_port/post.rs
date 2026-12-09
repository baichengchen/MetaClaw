//! Time-record compilation and discrete modal post-processing.
use super::{
    broadband::{Channel, ChannelKind, RecordPlan, Result},
    full_wave::{FullWaveMode, WaveComplex as C},
    native,
    observe::{ModalAmplitude, SparseDual, scattering},
};
use crate::{network::Matrix, physical::PhysicalMesh};

pub const SHAPE_REFUSAL: &str =
    "Frequency-dependent mode shapes are not admitted by the broadband wave port.";
pub const SETTLE_REFUSAL: &str = "Wave-port fields did not decay to the settle ratio within the allotted steps; increase time_steps.";

fn reference(dual: &SparseDual) -> Result<Vec<(usize, f64)>> {
    if dual.weights.iter().any(|z| z.im != 0. || !z.re.is_finite()) {
        return Err(SHAPE_REFUSAL.into());
    }
    Ok(dual
        .indices
        .iter()
        .copied()
        .zip(dual.weights.iter().map(|z| z.re))
        .collect())
}

fn proportional(reference: &SparseDual, next: &SparseDual) -> Result<f64> {
    if reference.indices != next.indices || reference.weights.len() != next.weights.len() {
        return Err(SHAPE_REFUSAL.into());
    }
    let pivot = reference
        .weights
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
        .map(|(i, _)| i)
        .ok_or(SHAPE_REFUSAL)?;
    let r = next.weights[pivot] / reference.weights[pivot];
    let scale = next.weights[pivot].norm();
    if !r.re.is_finite()
        || r.im != 0.
        || scale <= 0.
        || reference
            .weights
            .iter()
            .zip(&next.weights)
            .any(|(a, b)| (*a * r - *b).norm() > 1e-12 * scale)
    {
        return Err(SHAPE_REFUSAL.into());
    }
    Ok(r.re)
}

#[allow(clippy::too_many_arguments)]
pub fn append_modal_plane(
    plan: &mut RecordPlan,
    mesh: &PhysicalMesh,
    axis: usize,
    plane: usize,
    direction: i8,
    port: usize,
    kind: ChannelKind,
    modes_by_frequency: &[Vec<FullWaveMode>],
) -> Result<()> {
    let duals = modes_by_frequency
        .iter()
        .map(|m| native::modal_duals(mesh, axis, plane, direction, m))
        .collect::<Result<Vec<_>>>()?;
    let first = duals
        .first()
        .ok_or("Wave record needs modal frequencies.")?;
    for (mode, d) in first.iter().enumerate() {
        let e = reference(&d.electric)?;
        let h = if kind == ChannelKind::Beta {
            vec![]
        } else {
            reference(&d.magnetic)?
        };
        plan.push(
            Channel {
                kind,
                port,
                mode,
                plane,
            },
            &e,
            &h,
        );
        for row in &duals {
            plan.scales.push([
                proportional(&d.electric, &row[mode].electric)?,
                if h.is_empty() {
                    0.
                } else {
                    proportional(&d.magnetic, &row[mode].magnetic)?
                },
            ]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn append_tem_line(
    plan: &mut RecordPlan,
    mesh: &PhysicalMesh,
    port: usize,
    axis: usize,
    plane: usize,
    direction: i8,
    endpoints: [[usize; 3]; 2],
    rectangle: [usize; 4],
    nf: usize,
) -> Result<()> {
    let [u, v] = [(axis + 1) % 3, (axis + 2) % 3];
    let [a, b] = endpoints;
    let [u0, u1, v0, v1] = rectangle;
    if a[axis] != plane
        || b[axis] != plane
        || a[u] != b[u]
        || a[v] == b[v]
        || u0 >= u1
        || v0 >= v1
        || u1 >= mesh.axes[u].len()
        || v1 >= mesh.axes[v].len()
    {
        return Err(
            "TEM line observation requires a native transverse voltage line and current loop."
                .into(),
        );
    }
    let width = |c: usize, j: usize| mesh.axes[c][j + 1] - mesh.axes[c][j];
    let mut e = Vec::new();
    for j in a[v].min(b[v])..a[v].max(b[v]) {
        let mut q = a.map(|x| x as i32);
        q[v] = j as i32;
        let id = mesh
            .layout
            .electric_index(v, q)
            .ok_or("TEM voltage line is outside the native grid.")?;
        e.push((
            id,
            if a[v] < b[v] { -1. } else { 1. } * width(v, j) * mesh.ie[id],
        ));
    }
    let mut h = Vec::new();
    for k in [plane - 1, plane] {
        for (c, start, end, fixed, sign) in [
            (u, u0, u1, v0, 1.),
            (v, v0, v1, u1, 1.),
            (u, u0, u1, v1, -1.),
            (v, v0, v1, u0, -1.),
        ] {
            let other = 3 - axis - c;
            // Nodes denote dual-loop corners (H lies on node c and centered other).
            for j in start + 1..=end {
                let mut q = [0; 3];
                q[axis] = k as i32;
                q[c] = j as i32;
                q[other] = fixed as i32;
                let id = mesh
                    .layout
                    .magnetic_index(c, q)
                    .ok_or("TEM current loop is outside the native grid.")?;
                let control = mesh.control(id, true);
                let volume = (0..3)
                    .map(|a| control[2 * a + 1] - control[2 * a])
                    .product::<f64>();
                h.push((
                    id,
                    sign * direction as f64 * (control[2 * c + 1] - control[2 * c]) * mesh.sh[id]
                        / volume,
                ));
            }
        }
    }
    plan.push(
        Channel {
            kind: ChannelKind::Line,
            port,
            mode: 0,
            plane,
        },
        &e,
        &h,
    );
    plan.scales.extend(std::iter::repeat_n([1., 1.], nf));
    Ok(())
}

pub fn settle_ratio(record: &[f64], channels: usize) -> Result<f64> {
    if record.is_empty()
        || channels == 0
        || !record.len().is_multiple_of(2 * channels)
        || record.iter().any(|x| !x.is_finite())
    {
        return Err("Wave-port time record is empty or nonfinite.".into());
    }
    let row = 2 * channels;
    let steps = record.len() / row;
    let tail_start = (steps - steps.div_ceil(20)) * row;
    let peak = |slice: &[f64]| slice.iter().map(|x| x.abs()).fold(0., f64::max);
    let max = peak(record);
    let ratio = peak(&record[tail_start..]) / max;
    if !ratio.is_finite() {
        return Err(SETTLE_REFUSAL.into());
    }
    Ok(ratio)
}

/// Channel-major complex spectra on the exact two staggered clocks.
pub fn transform(
    plan: &RecordPlan,
    record: &[f64],
    frequencies: &[f64],
    dt: f64,
) -> Result<Vec<[C; 2]>> {
    let count = plan.channels.len();
    let nf = frequencies.len();
    let row_width = 2 * count;
    if count == 0
        || nf == 0
        || !record.len().is_multiple_of(row_width)
        || plan.scales.len() != count * nf
        || !dt.is_finite()
        || dt <= 0.
    {
        return Err("Wave-port Fourier record or clock is inconsistent.".into());
    }
    let mut result = vec![[C::default(); 2]; count * nf];
    for (f, &frequency) in frequencies.iter().enumerate() {
        let omega = std::f64::consts::TAU * frequency;
        for (s, row) in record.chunks_exact(row_width).enumerate() {
            let e = C::from_polar(dt, -omega * ((s as f64 + 1.) * dt));
            let h = C::from_polar(dt, -omega * ((s as f64 + 0.5) * dt));
            for (k, sample) in row.as_chunks::<2>().0.iter().enumerate() {
                let out = &mut result[k * nf + f];
                out[0] += e * sample[0];
                out[1] += h * sample[1];
            }
        }
    }
    for (a, b) in result.iter_mut().zip(&plan.scales) {
        a[0] *= b[0];
        a[1] *= b[1];
    }
    Ok(result)
}

pub fn split([e, h]: [C; 2]) -> ModalAmplitude {
    ModalAmplitude {
        forward: (e + h) * 0.5,
        backward: (e - h) * 0.5,
    }
}

pub fn probe_beta(probes: &[C], delta: f64) -> Result<f64> {
    if probes.len() < 3 || !delta.is_finite() || delta <= 0. {
        return Err("Wave beta probe needs at least three uniform samples.".into());
    }
    let (mut n, mut d) = (0., 0.);
    for w in probes.windows(3) {
        n += ((w[0] + w[2]) * w[1].conj()).re;
        d += 2. * w[1].norm_sqr();
    }
    let c = n / d;
    if !(-1. ..=1.).contains(&c) {
        return Err("Wave beta probe is outside the propagating discrete branch.".into());
    }
    Ok(c.acos() / delta)
}

pub fn solve_scattering(columns: &[Vec<ModalAmplitude>]) -> Result<Matrix> {
    let n = columns.len();
    if n == 0 || columns.iter().any(|x| x.len() != n) {
        return Err("Wave scattering needs a square excitation roster.".into());
    }
    let a = Matrix::from_fn(n, n, |r, c| columns[c][r].forward);
    let b = Matrix::from_fn(n, n, |r, c| columns[c][r].backward);
    scattering(&a, &b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tem_line_integrals_recover_static_impedance_in_both_directions() {
        use super::super::quasi_tem;
        let delta = 0.001;
        let axes = [9, 9, 12].map(|n| (0..=n).map(|j| j as f64 * delta).collect());
        let mut mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        for j in 0..12 {
            let id = mesh.layout.electric_index(2, [4, 4, j]).unwrap();
            mesh.pec[id] = 1;
        }
        let plane = 6;
        let dt = mesh.cfl_limit() * 0.95;
        let section =
            quasi_tem::from_native(&mesh, 2, plane, [[0, 9], [0, 9]], &[[0, 0], [4, 4]], true)
                .unwrap();
        let static_modes = quasi_tem::solve(&section).unwrap();
        let mode =
            quasi_tem::to_wave_mode(&mesh, &section, &static_modes.modes[0], 10e9, dt, delta)
                .unwrap();
        for direction in [-1, 1] {
            let fields = native::map_mode(&mesh, 2, plane, direction, &mode).unwrap();
            let mut record = RecordPlan::default();
            append_tem_line(
                &mut record,
                &mesh,
                0,
                2,
                plane,
                direction,
                [[4, 0, plane], [4, 4, plane]],
                [2, 6, 2, 6],
                1,
            )
            .unwrap();
            let project = |indices: &[u64], weights: &[f64], field: &[C]| {
                indices
                    .iter()
                    .zip(weights)
                    .map(|(&i, &w)| field[i as usize] * w)
                    .sum::<C>()
            };
            let voltage = project(&record.e_indices, &record.e_weights, &fields.electric);
            let current = project(&record.h_indices, &record.h_weights, &fields.magnetic);
            let impedance = 2. * (mode.beta_per_m.re * delta / 2.).cos() * voltage / current;
            let error = (impedance / static_modes.modes[0].impedance_ohm - 1.).norm();
            println!("TEM line-integral impedance relative error {direction}: {error:.17e}");
            assert!(error < 1e-9);
        }
    }

    #[test]
    fn record_capacity_and_frequency_dependent_trace_fail_closed() {
        let row = SparseDual {
            indices: vec![0, 1],
            weights: vec![C::new(1., 0.), C::new(0.5, 0.)],
        };
        let changed = SparseDual {
            indices: vec![0, 1],
            weights: vec![C::new(2., 0.), C::new(1.01, 0.)],
        };
        assert_eq!(proportional(&row, &changed).unwrap_err(), SHAPE_REFUSAL);
        let mut record = RecordPlan::default();
        for j in 0..64 {
            record.push(
                Channel {
                    kind: ChannelKind::Mode,
                    port: 0,
                    mode: j,
                    plane: 0,
                },
                &[(0, 1.)],
                &[(0, 1.)],
            );
        }
        assert_eq!(
            record.record_words(1_000_000).unwrap_err(),
            "Wave-port time record exceeds 512 MiB."
        );
        assert_eq!(settle_ratio(&[0.; 40], 1).unwrap_err(), SETTLE_REFUSAL);
    }
    #[test]
    fn recovers_reflection_and_discrete_phase_from_both_half_planes() {
        let a = C::new(1., 0.);
        let b = C::new(0.3, -0.2);
        let delta = 0.001;
        for beta in [93., 341.] {
            let y = 1. / 276.;
            let theta = beta * delta / 2.;
            let p = C::from_polar(1., theta);
            let h_plus = y * (a / p - b * p);
            let h_minus = y * (a * p - b / p);
            let actual = split([a + b, (h_plus + h_minus) / (2. * y * theta.cos())]);
            assert!((actual.forward - a).norm() < 1e-12 && (actual.backward - b).norm() < 1e-12);
            let gamma = C::new(0., beta);
            let back = actual
                .shifted(gamma, 7.3 * delta)
                .unwrap()
                .shifted(gamma, -7.3 * delta)
                .unwrap();
            assert!((back.forward - a).norm() < 1e-12 && (back.backward - b).norm() < 1e-12);
            let probe = (0..16)
                .map(|j| {
                    let p = C::from_polar(1., beta * delta * j as f64);
                    a / p + b * p
                })
                .collect::<Vec<_>>();
            assert!((probe_beta(&probe, delta).unwrap() / beta - 1.).abs() < 1e-12);
        }
    }
}
