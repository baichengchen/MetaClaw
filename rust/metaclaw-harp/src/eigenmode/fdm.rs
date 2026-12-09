//! Fourier-basis block filter diagonalisation on one tile.
use crate::filter_observers::C64;
use nalgebra::{
    DMatrix,
    linalg::{SVD, Schur},
};
use std::f64::consts::TAU;

pub(crate) const R15: &str = "Eigenmode inversion matrices are not finite.";
pub(crate) const R18: &str = "Eigenmode record is too short for the pole density of this band.";
type Matrix = DMatrix<C64>;
type Moments = (C64, C64, C64);

/// The Fourier basis nodes of all tiles share one frequency origin. For a
/// long record, fold each moment modulo M+1 and evaluate that same series on
/// the entire grid once. These transforms assemble the FDM matrices, not an
/// FFT peak estimate. The short-record arithmetic uses the explicit powers.
pub(crate) struct FourierMoments {
    values: Vec<Moments>,
    bins: usize,
    probes: usize,
    sources: usize,
}

impl FourierMoments {
    pub(crate) fn new(
        signals: &[Vec<Vec<f64>>],
        start: usize,
        m: usize,
        origin: f64,
        dt: f64,
        scale: f64,
        bins: usize,
    ) -> Self {
        let n = m + 1;
        let probes = signals[0].len();
        let sources = signals.len();
        let mut values = Vec::with_capacity(3 * probes * sources * bins);
        let osc = powers(-TAU * origin * dt, 2 * m + 2);
        let fft = rustfft::FftPlanner::<f64>::new().plan_fft_forward(n);
        let mut scratch = vec![C64::default(); fft.get_inplace_scratch_len()];
        let [mut f, mut g, mut d] = std::array::from_fn(|_| vec![C64::default(); n]);
        for p in 0..3 {
            for channels in signals {
                for signal in channels {
                    f.fill(C64::default());
                    g.fill(C64::default());
                    d.fill(C64::default());
                    for (s, &sample) in signal[start + p..=start + p + 2 * m].iter().enumerate() {
                        let sample = sample / scale;
                        let term = osc[s] * sample;
                        if s <= m {
                            f[s] = term;
                        } else {
                            g[s - m] = osc[s - m] * sample;
                        }
                        d[s % n] += term * (m + 1 - s.abs_diff(m)) as f64;
                    }
                    for buffer in [&mut f, &mut g, &mut d] {
                        fft.process_with_scratch(buffer, &mut scratch);
                    }
                    values.extend((0..bins).map(|i| (f[i % n], g[i % n], d[i % n])));
                }
            }
        }
        Self {
            values,
            bins,
            probes,
            sources,
        }
    }

    fn get(&self, p: usize, a: usize, b: usize, bin: usize) -> Moments {
        self.values[((p * self.sources + b) * self.probes + a) * self.bins + bin]
    }
}

#[derive(Debug)]
pub(crate) struct Pole {
    pub z: C64,
    pub frequency: f64,
    pub decay: f64,
    pub residual: f64,
    pub right: Matrix,
    pub left: Matrix,
}

pub(crate) struct Tile {
    pub rank: usize,
    op_left: Matrix,
    vh: Matrix,
    basis: Vec<f64>,
    x: Vec<C64>,
    m: usize,
    probes: usize,
    sources: usize,
}

fn powers(angle: f64, n: usize) -> Vec<C64> {
    let x = C64::from_polar(1., angle);
    let mut z = C64::new(1., 0.);
    (0..n)
        .map(|i| {
            if i % 1024 == 0 {
                z = C64::from_polar(1., angle * i as f64);
            }
            let saved = z;
            z *= x;
            saved
        })
        .collect()
}

fn matrices<const N: usize>(
    signals: &[Vec<Vec<f64>>],
    start: usize,
    m: usize,
    basis: &[f64],
    dt: f64,
    scale: f64,
    cache: Option<(&FourierMoments, usize)>,
) -> [Matrix; N] {
    let k = basis.len();
    let sources = signals.len();
    let probes = signals[0].len();
    let powers = cache.is_none().then(|| {
        basis
            .iter()
            .map(|&f| powers(-TAU * f * dt, 2 * m + 2))
            .collect::<Vec<_>>()
    });
    let roots = basis
        .iter()
        .map(|&f| C64::from_polar(1., -TAU * f * dt))
        .collect::<Vec<_>>();
    let endpoint = basis
        .iter()
        .map(|&f| C64::from_polar(1., -TAU * f * dt * (m + 1) as f64))
        .collect::<Vec<_>>();
    std::array::from_fn(|p| {
        let mut u = Matrix::zeros(k * probes, k * sources);
        for (b, channels) in signals.iter().enumerate() {
            for (a, signal) in channels.iter().enumerate() {
                let c = &signal[start + p..=start + p + 2 * m];
                let sums = (0..k)
                    .map(|j| {
                        if let Some((moments, first)) = cache {
                            let (f, g, d) = moments.get(p, a, b, first + j);
                            return (roots[j] * f, g, d);
                        }
                        let x = &powers.as_ref().unwrap()[j];
                        let mut f = C64::default();
                        let mut g = C64::default();
                        let mut d = C64::default();
                        for (s, &sample) in c.iter().enumerate() {
                            let sample = sample / scale;
                            let term = x[s] * sample;
                            if s <= m {
                                f += term;
                            } else {
                                g += x[s - m] * sample;
                            }
                            d += term * (m + 1 - s.abs_diff(m)) as f64;
                        }
                        (x[1] * f, g, d)
                    })
                    .collect::<Vec<_>>();
                for j in 0..k {
                    for l in 0..k {
                        u[(a * k + j, b * k + l)] = if j == l {
                            sums[j].2
                        } else {
                            (sums[j].0 - sums[l].0 + endpoint[j] * sums[l].1
                                - endpoint[l] * sums[j].1)
                                / (roots[j] - roots[l])
                        };
                    }
                }
            }
        }
        u
    })
}

fn svd(a: Matrix, u: bool, v: bool) -> Result<SVD<C64, nalgebra::Dyn, nalgebra::Dyn>, String> {
    SVD::try_new(a, u, v, f64::EPSILON, 100_000)
        .ok_or_else(|| "Eigenmode SVD did not converge.".into())
}

pub(crate) fn tile_s0(
    signals: &[Vec<Vec<f64>>],
    start: usize,
    samples: usize,
    basis: &[f64],
    dt: f64,
    scale: f64,
    cache: Option<(&FourierMoments, usize)>,
) -> Result<f64, String> {
    let [u0] = matrices(signals, start, (samples - 3) / 2, basis, dt, scale, cache);
    if u0.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(R15.into());
    }
    if u0.iter().all(|z| *z == C64::default()) {
        return Ok(0.);
    }
    Ok(svd(u0, false, false)?.singular_values[0])
}

/// The sampled signal window that one decomposition reads.
pub(crate) struct SignalWindow<'a> {
    pub(crate) signals: &'a [Vec<Vec<f64>>],
    pub(crate) start: usize,
    pub(crate) samples: usize,
    pub(crate) dt: f64,
    pub(crate) scale: f64,
}

/// Rank and residual acceptance settings for one decomposition.
pub(crate) struct DecomposeThresholds {
    pub(crate) tolerance: f64,
    pub(crate) residual_limit: f64,
    pub(crate) window_s0: Option<f64>,
    pub(crate) diagnostics: bool,
}

pub(crate) fn decompose(
    window: SignalWindow<'_>,
    basis: Vec<f64>,
    core: [f64; 2],
    cache: Option<(&FourierMoments, usize)>,
    thresholds: DecomposeThresholds,
) -> Result<Option<(Tile, Vec<Pole>)>, String> {
    let SignalWindow {
        signals,
        start,
        samples,
        dt,
        scale,
    } = window;
    let DecomposeThresholds {
        tolerance,
        residual_limit,
        window_s0,
        diagnostics,
    } = thresholds;
    let m = (samples - 3) / 2;
    let [u0, u1, u2] = matrices(signals, start, m, &basis, dt, scale, cache);
    if [&u0, &u1, &u2]
        .into_iter()
        .any(|u| u.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()))
    {
        return Err(R15.into());
    }
    let min_dim = u0.nrows().min(u0.ncols());
    let reduced = svd(u0.clone(), true, true)?;
    let s = reduced.singular_values;
    debug_assert!(s.as_slice().windows(2).all(|w| w[0] >= w[1]));
    let global = window_s0.unwrap_or(s[0]);
    let rank = s.iter().take_while(|&&v| v > tolerance * global).count();
    if diagnostics {
        let condition = if rank == 0 { f64::INFINITY } else { s[0] / s[rank - 1] };
        let full_condition = s[0] / s[min_dim - 1];
        eprintln!(
            "fdm start={start} samples={samples} core={core:?} s_0={} s_glob={global} rank={rank} retained_condition={condition} full_condition={full_condition}",
            s[0],
        );
    }
    if rank == 0 {
        return Ok(None);
    }
    if rank == min_dim {
        return Err(R18.into());
    }
    let w = reduced.u.unwrap().columns(0, rank).into_owned();
    let vh = reduced.v_t.unwrap().rows(0, rank).into_owned();
    let v = vh.adjoint();
    let mut a = w.adjoint() * u1 * &v;
    for i in 0..rank {
        for j in 0..rank {
            a[(i, j)] /= s[i];
        }
    }
    if a.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(R15.into());
    }
    let (_, triangular) = Schur::try_new(a.clone(), f64::EPSILON, 100_000)
        .ok_or("Eigenmode Schur decomposition did not converge.")?
        .unpack();
    let mut candidates = triangular
        .diagonal()
        .iter()
        .copied()
        .filter_map(|z| {
            let frequency = z.arg() / (TAU * dt);
            let decay = -z.norm().ln() / dt;
            (frequency >= core[0] && frequency < core[1] && decay.is_finite())
                .then_some((z, frequency, decay))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|x, y| x.1.total_cmp(&y.1));
    let mut poles = Vec::new();
    let mut i = 0;
    while i < candidates.len() {
        let mut stop = i + 1;
        let (_, f, g) = candidates[i];
        while stop < candidates.len()
            && (candidates[stop].1 - f).abs() <= 1e-8 * f
            && (candidates[stop].2 - g).abs() <= 1e-8 * TAU * f
        {
            stop += 1;
        }
        let count = stop - i;
        let mean = candidates[i..stop].iter().map(|p| p.0).sum::<C64>() / count as f64;
        let mut shifted = a.clone();
        for j in 0..rank {
            shifted[(j, j)] -= mean;
        }
        let null = svd(shifted, true, true)?;
        let right = null.v_t.unwrap().rows(rank - count, count).adjoint();
        let left = null.u.unwrap().columns(rank - count, count).into_owned();
        for (column, &(z, frequency, decay)) in candidates[i..stop].iter().enumerate() {
            let vy = &v * right.column(column);
            let first = &u0 * &vy;
            let residual = (&u2 * vy - &first * (z * z)).norm() / (z.norm_sqr() * first.norm());
            if residual.is_finite() && residual <= residual_limit {
                poles.push(Pole {
                    z,
                    frequency,
                    decay,
                    residual,
                    right: right.columns(column, 1).into_owned(),
                    left: left.columns(column, 1).into_owned(),
                });
            }
        }
        i = stop;
    }
    let op_left = Matrix::from_fn(w.nrows(), rank, |i, j| w[(i, j)] * s[j]);
    let x = basis
        .iter()
        .map(|&f| C64::from_polar(1., -TAU * f * dt))
        .collect();
    Ok(Some((
        Tile {
            rank,
            op_left,
            vh,
            basis,
            x,
            m,
            probes: signals[0].len(),
            sources: signals.len(),
        },
        poles,
    )))
}

impl Tile {
    pub(crate) fn residue(&self, poles: &[Pole]) -> Option<Matrix> {
        let count = poles.len();
        let freq = poles.iter().map(|p| p.frequency).sum::<f64>() / count as f64;
        let j = (0..self.basis.len()).min_by(|&a, &b| {
            (self.basis[a] - freq)
                .abs()
                .total_cmp(&(self.basis[b] - freq).abs())
        })?;
        let z = poles.iter().map(|p| p.z).sum::<C64>() / count as f64;
        let xz = self.x[j] * z;
        let one = C64::new(1., 0.);
        let g = if (xz - one).norm() <= 1e-15 {
            C64::new((self.m + 1) as f64, 0.)
        } else {
            (one - xz.powu((self.m + 1) as u32)) / (one - xz)
        };
        let y = Matrix::from_fn(self.rank, count, |i, j| poles[j].right[(i, 0)]);
        let l = Matrix::from_fn(count, self.rank, |i, j| poles[i].left[(j, 0)].conj());
        let middle = (&l * &y).try_inverse()?;
        let wy = &self.op_left * y;
        let lv = l * &self.vh;
        let k = self.basis.len();
        let left = Matrix::from_fn(self.probes, count, |a, b| wy[(a * k + j, b)]);
        let right = Matrix::from_fn(count, self.sources, |a, b| lv[(a, b * k + j)]);
        let residue = left * middle * right / (g * g);
        residue
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite())
            .then_some(residue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdm_closed_form_matches_double_sum() {
        let dt = 1e-11;
        let basis = [1e9, 1.3e9, 2.2e9];
        for m in [19, 600] {
            let mut seed = 42_u64;
            let input: Vec<Vec<Vec<f64>>> = (0..2)
                .map(|_| {
                    (0..2)
                        .map(|_| {
                            (0..2 * m + 3)
                                .map(|_| {
                                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                                    (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let u = matrices::<3>(&input, 0, m, &basis, dt, 1., None);
            let x = basis.map(|f| powers(-TAU * f * dt, m + 1));
            let mut max: f64 = 0.;
            let mut err: f64 = 0.;
            for a in 0..2 {
                for b in 0..2 {
                    for j in 0..3 {
                        for k in 0..3 {
                            let mut brute = C64::default();
                            let mut compensation = C64::default();
                            for n in 0..=m {
                                for l in 0..=m {
                                    let term =
                                        x[j][n] * x[k][l] * input[b][a][n + l + 1] - compensation;
                                    let next = brute + term;
                                    compensation = (next - brute) - term;
                                    brute = next;
                                }
                            }
                            max = max.max(brute.norm());
                            err = err.max((u[1][(3 * a + j, 3 * b + k)] - brute).norm());
                        }
                    }
                }
            }
            assert!(err / max < 1e-12, "M={m} relative={}", err / max);
        }
    }

    #[test]
    fn shared_moments_match_direct_fourier_sums() {
        let dt = 1e-11;
        let m = 600;
        let df = 1. / ((m + 1) as f64 * dt);
        let origin = -2.73e9;
        let basis = (0..15).map(|i| origin + i as f64 * df).collect::<Vec<_>>();
        let input = vec![vec![
            (0..2 * m + 5)
                .map(|s| (s as f64 * 0.37).sin() + (s as f64 * 0.29).cos())
                .collect(),
        ]];
        let cache = FourierMoments::new(&input, 2, m, origin, dt, 1., 15);
        let direct = matrices::<3>(&input, 2, m, &basis[3..10], dt, 1., None);
        let cached = matrices::<3>(&input, 2, m, &basis[3..10], dt, 1., Some((&cache, 3)));
        for (x, y) in direct.into_iter().zip(cached) {
            let relative = (&x - y).norm() / x.norm();
            assert!(relative < 1e-11, "{relative}");
        }
    }
}
