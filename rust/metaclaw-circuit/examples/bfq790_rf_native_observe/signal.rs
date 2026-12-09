use super::*;
use binary::{Mapping, Row};
use num_complex::Complex64 as Z;
use std::collections::VecDeque;
pub fn derivative(times: [f64; 3], values: [f64; 3], at: f64) -> Result<f64> {
    need(
        times[0] < times[1] && times[1] < times[2] && at.is_finite(),
        "three distinct increasing derivative times",
    )?;
    let mut result = 0.;
    for i in 0..3 {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        result += (values[i] - values[1]) * (2. * at - times[j] - times[k])
            / ((times[i] - times[j]) * (times[i] - times[k]));
    }
    need(result.is_finite(), "finite quadratic derivative")?;
    Ok(result)
}
pub fn dx(rows: [&Row; 3], map: &Mapping, at: f64) -> Result<Vec<f64>> {
    let times = rows.map(|r| r.values[0]);
    (0..35)
        .map(|i| derivative(times, rows.map(|r| r.values[map.state[i]]), at))
        .collect()
}
pub fn spectral_derivative(values: &[f64]) -> Result<(Vec<f64>, f64, f64)> {
    let n = values.len();
    need(
        n.is_power_of_two() && (1024..=4096).contains(&n),
        "fixed finite phase grid",
    )?;
    metaclaw_circuit::finite(values)?;
    let reference = values[0];
    let mut x = values
        .iter()
        .map(|v| Z::new(v - reference, 0.))
        .collect::<Vec<_>>();
    let mut fft = rustfft::FftPlanner::<f64>::new();
    fft.plan_fft_forward(n).process(&mut x);
    let nyquist_derivative_envelope =
        x[n / 2].norm() / n as f64 * std::f64::consts::TAU * F * (n / 2) as f64;
    for (i, v) in x.iter_mut().enumerate() {
        let k = if i < n / 2 {
            i as f64
        } else if i == n / 2 {
            0.
        } else {
            i as f64 - n as f64
        };
        *v *= Z::new(0., std::f64::consts::TAU * F * k / n as f64);
    }
    fft.plan_fft_inverse(n).process(&mut x);
    let imaginary = x.iter().map(|z| z.im.abs()).fold(0., f64::max);
    let real = x.into_iter().map(|z| z.re).collect::<Vec<_>>();
    metaclaw_circuit::finite(&real)?;
    Ok((real, imaginary, nyquist_derivative_envelope))
}
pub fn interpolate(
    rows: &VecDeque<Row>,
    map: &Mapping,
    t: f64,
    cubic: bool,
) -> Result<(Vec<f64>, [usize; 2])> {
    need(
        rows.len() >= 4 && t >= rows[0].values[0] && t <= rows.back().unwrap().values[0],
        "bounded native interpolation, no extrapolation",
    )?;
    let mut lo = 0;
    let mut hi = rows.len() - 1;
    while hi - lo > 1 {
        let m = (lo + hi) / 2;
        if rows[m].values[0] <= t {
            lo = m
        } else {
            hi = m
        }
    }
    let a = &rows[lo];
    let b = &rows[hi];
    let h = b.values[0] - a.values[0];
    let u = (t - a.values[0]) / h;
    let x = map.x(a);
    let y = map.x(b);
    let result: Vec<f64> = if !cubic {
        (0..35).map(|i| x[i] + u * (y[i] - x[i])).collect()
    } else {
        let l = lo.saturating_sub(1).min(rows.len() - 3);
        let r = hi.saturating_sub(1).min(rows.len() - 3);
        let da = dx([&rows[l], &rows[l + 1], &rows[l + 2]], map, a.values[0])?;
        let db = dx([&rows[r], &rows[r + 1], &rows[r + 2]], map, b.values[0])?;
        (0..35)
            .map(|i| {
                (2. * u * u * u - 3. * u * u + 1.) * x[i]
                    + (u * u * u - 2. * u * u + u) * h * da[i]
                    + (-2. * u * u * u + 3. * u * u) * y[i]
                    + (u * u * u - u * u) * h * db[i]
            })
            .collect()
    };
    metaclaw_circuit::finite(&result)?;
    Ok((result, [a.index, b.index]))
}
pub fn interpolate_raw(rows: &VecDeque<Row>, t: f64, cubic: bool) -> Result<Row> {
    need(
        rows.len() >= 4
            && t >= rows[0].values[0]
            && t <= rows.back().ok_or(Error::Dimension)?.values[0],
        "no rawextrapolation",
    )?;
    let (mut lo, mut hi) = (0, rows.len() - 1);
    while hi - lo > 1 {
        let m = (lo + hi) / 2;
        if rows[m].values[0] <= t {
            lo = m
        } else {
            hi = m
        }
    }
    let a = &rows[lo];
    let b = &rows[hi];
    let h = b.values[0] - a.values[0];
    let u = (t - a.values[0]) / h;
    let mut values = [0.; 52];
    values[0] = t;
    for (i, v) in values.iter_mut().enumerate().skip(1) {
        if cubic {
            let l = lo.saturating_sub(1).min(rows.len() - 3);
            let r = hi.saturating_sub(1).min(rows.len() - 3);
            let da = derivative(
                [
                    rows[l].values[0],
                    rows[l + 1].values[0],
                    rows[l + 2].values[0],
                ],
                [
                    rows[l].values[i],
                    rows[l + 1].values[i],
                    rows[l + 2].values[i],
                ],
                a.values[0],
            )?;
            let db = derivative(
                [
                    rows[r].values[0],
                    rows[r + 1].values[0],
                    rows[r + 2].values[0],
                ],
                [
                    rows[r].values[i],
                    rows[r + 1].values[i],
                    rows[r + 2].values[i],
                ],
                b.values[0],
            )?;
            *v = (2. * u * u * u - 3. * u * u + 1.) * a.values[i]
                + (u * u * u - 2. * u * u + u) * h * da
                + (-2. * u * u * u + 3. * u * u) * b.values[i]
                + (u * u * u - u * u) * h * db;
        } else {
            *v = a.values[i] + u * (b.values[i] - a.values[i]);
        }
    }
    metaclaw_circuit::finite(&values)?;
    Ok(Row {
        index: a.index,
        values,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn irregular_quadratic_derivative() {
        for t in [0., 0.13, 0.9] {
            let x = [0., 0.13, 0.9];
            let y = x.map(|a| 3. * a * a + 2. * a + 4.);
            assert!((derivative(x, y, t).unwrap() - (6. * t + 2.)).abs() < 1e-12);
        }
    }
    #[test]
    fn full_nonzero_sine_derivative() {
        let n = 1024;
        let x = (0..n)
            .map(|i| (std::f64::consts::TAU * i as f64 / n as f64).sin())
            .collect::<Vec<_>>();
        let (d, im, _) = spectral_derivative(&x).unwrap();
        let error = d
            .iter()
            .enumerate()
            .map(|(i, v)| {
                (v - std::f64::consts::TAU
                    * F
                    * (std::f64::consts::TAU * i as f64 / n as f64).cos())
                .abs()
            })
            .fold(0., f64::max);
        assert!(error < 2e-5 && im < 2e-6);
        assert!(d.iter().any(|v| v.abs() > 1e6));
    }
    #[test]
    fn nyquist_ambiguity_is_retained() {
        let v = (0..1024)
            .map(|i| if i % 2 == 0 { 1e-12 } else { -1e-12 })
            .collect::<Vec<_>>();
        let (d, _, ny) = spectral_derivative(&v).unwrap();
        assert!(ny > 0.006);
        assert!(d.iter().all(|x| x.abs() < 1e-12));
    }
}
