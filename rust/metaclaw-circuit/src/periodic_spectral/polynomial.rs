use super::*;
#[derive(Clone, Debug)]
pub(crate) struct Polynomial {
    pub coefficients: Vec<Vec<Z>>,
    pub period: f64,
    pub maximum: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FourierProjectionEvidence {
    pub endpoint_anti_hermitian_norm: Vec<f64>,
    pub stage_anti_hermitian_norm: Vec<f64>,
    pub paired_nyquist_norm: Vec<f64>,
    pub endpoint_reconstruction_norm: Vec<f64>,
    pub stage_reconstruction_norm: Vec<f64>,
    pub nyquist_policy: String,
}
fn norm(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(0., f64::hypot)
}
impl Polynomial {
    pub fn from_hb(lattice: &hb::Lattice, spectrum: &hb::Spectrum, period: f64) -> Result<Self> {
        let modes = lattice.modes_accelerated(&binding_limits())?;
        let freqs = lattice.frequencies_accelerated(&binding_limits())?;
        let ids = freqs
            .iter()
            .map(|f| (f * period).round() as i64)
            .collect::<Vec<_>>();
        let k = ids
            .iter()
            .map(|k| k.unsigned_abs() as usize)
            .max()
            .ok_or(Error::Dimension)?;
        if k > 32767
            || spectrum.dimension == 0
            || spectrum.coefficients.len()
                != spectrum
                    .dimension
                    .checked_mul(modes.len())
                    .ok_or(Error::Budget)?
        {
            return Err(Error::Budget);
        }
        let mut coefficients = vec![vec![Z::new(0., 0.); 2 * k + 1]; spectrum.dimension];
        for (row, values) in coefficients.iter_mut().enumerate() {
            for (j, h) in ids.iter().enumerate() {
                let value = Z::from(spectrum.coefficients[row * modes.len() + j]);
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(Error::NonFinite);
                }
                values[(*h + k as i64) as usize] = value;
            }
        }
        Ok(Self {
            coefficients,
            period,
            maximum: k,
        })
    }
    pub fn samples(&self, count: usize, shift: f64, derivative: bool) -> Result<Vec<Vec<f64>>> {
        if count < 2 * self.maximum || !shift.is_finite() {
            return Err(Error::Budget);
        }
        let mut result = Vec::with_capacity(self.coefficients.len());
        let plan = rustfft::FftPlanner::<f64>::new().plan_fft_inverse(count);
        for row in &self.coefficients {
            let mut bins = vec![Z::new(0., 0.); count];
            for (j, c) in row.iter().enumerate() {
                let k = j as i64 - self.maximum as i64;
                let phase =
                    Z::from_polar(1., std::f64::consts::TAU * k as f64 * shift / count as f64);
                let factor = if derivative {
                    Z::new(0., std::f64::consts::TAU * k as f64 / self.period)
                } else {
                    Z::new(1., 0.)
                };
                bins[k.rem_euclid(count as i64) as usize] += *c * phase * factor;
            }
            plan.process(&mut bins);
            let real = norm(bins.iter().map(|c| c.re.abs()));
            let imag = norm(bins.iter().map(|c| c.im.abs()));
            if !real.is_finite() || !imag.is_finite() || imag > 1e-12 * real + 1e-15 {
                return Err(Error::AnalysisFailure {
                    stage: "spectral audit nonreal Fourier reconstruction".into(),
                    receipt: serde_json::json!({"imaginary_norm":imag,"real_norm":real}),
                });
            }
            result.push(bins.into_iter().map(|c| c.re).collect());
        }
        Ok(result)
    }
}
pub(super) fn transform(values: &[Vec<f64>], n: usize) -> Result<Vec<Vec<Z>>> {
    if values.len() != n
        || n < 2
        || values[0].is_empty()
        || values.iter().any(|r| r.len() != values[0].len())
    {
        return Err(Error::Dimension);
    }
    let dim = values[0].len();
    let plan = rustfft::FftPlanner::<f64>::new().plan_fft_forward(n);
    let mut out = Vec::new();
    for row in 0..dim {
        let mut data = values
            .iter()
            .map(|x| Z::new(x[row], 0.))
            .collect::<Vec<_>>();
        crate::finite(&data.iter().map(|z| z.re).collect::<Vec<_>>())?;
        plan.process(&mut data);
        for c in &mut data {
            *c /= n as f64;
        }
        out.push(data);
    }
    Ok(out)
}
pub(crate) fn from_actual_trajectory(
    t: &crate::periodic::Trajectory,
    scales: &[f64],
) -> Result<(Polynomial, Polynomial, FourierProjectionEvidence)> {
    let n = t.states.len().checked_sub(1).ok_or(Error::Dimension)?;
    if n % 2 != 0 || t.stage_states.len() != n || scales.len() != t.states[0].len() {
        return Err(Error::Dimension);
    }
    let a = transform(&t.states[..n], n)?;
    let b = transform(&t.stage_states, n)?;
    let k = n / 2;
    let gamma = 2. - 2f64.sqrt();
    let mut ep = Polynomial {
        coefficients: vec![vec![Z::new(0., 0.); n + 1]; a.len()],
        period: t
            .periodic_reference
            .as_ref()
            .map_or_else(|| t.duration_s(), |a| a.context.period_s),
        maximum: k,
    };
    let mut sp = ep.clone();
    let mut ea = vec![0f64; a.len()];
    let mut sa = ea.clone();
    let mut ny = ea.clone();
    for row in 0..a.len() {
        ep.coefficients[row][k] = Z::new(a[row][0].re, 0.);
        sp.coefficients[row][k] = Z::new(b[row][0].re, 0.);
        ea[row] = a[row][0].im.abs();
        sa[row] = b[row][0].im.abs();
        for j in 1..k {
            let ac = (a[row][j] + a[row][n - j].conj()) * 0.5;
            let bc = (b[row][j] + b[row][n - j].conj()) * 0.5;
            ea[row] = ea[row]
                .hypot((a[row][j] - ac).norm())
                .hypot((a[row][n - j] - ac.conj()).norm());
            sa[row] = sa[row]
                .hypot((b[row][j] - bc).norm())
                .hypot((b[row][n - j] - bc.conj()).norm());
            let bc = bc * Z::from_polar(1., -std::f64::consts::TAU * j as f64 * gamma / n as f64);
            ep.coefficients[row][k + j] = ac;
            ep.coefficients[row][k - j] = ac.conj();
            sp.coefficients[row][k + j] = bc;
            sp.coefficients[row][k - j] = bc.conj();
        }
        // Two real staggered Nyquist observations constrain a representative complex
        // pair; aliases beyond Nyquist remain unobserved. Never zero-fill this pair.
        ea[row] = ea[row].hypot(a[row][k].im.abs());
        sa[row] = sa[row].hypot(b[row][k].im.abs());
        let theta = std::f64::consts::PI * gamma;
        let c = Z::new(
            a[row][k].re * 0.5,
            (a[row][k].re * theta.cos() - b[row][k].re) / (2. * theta.sin()),
        );
        ny[row] = 2f64.sqrt() * c.norm() / scales[row];
        ep.coefficients[row][0] = c.conj();
        ep.coefficients[row][n] = c;
        sp.coefficients[row][0] = c.conj();
        sp.coefficients[row][n] = c;
    }
    let eps = ep.samples(n, 0., false)?;
    let sps = sp.samples(n, gamma, false)?;
    let mut er = vec![0f64; a.len()];
    let mut sr = er.clone();
    for row in 0..a.len() {
        let mut total = 0f64;
        for j in 0..n {
            total = total.hypot(t.states[j][row] / scales[row]);
            er[row] = er[row].hypot((eps[row][j] - t.states[j][row]) / scales[row]);
            sr[row] = sr[row].hypot((sps[row][j] - t.stage_states[j][row]) / scales[row]);
        }
        let guard = 1e-12 * total + 1e-15;
        if er[row] > guard
            || sr[row] > guard
            || ea[row] / scales[row] > guard
            || sa[row] / scales[row] > guard
        {
            return Err(Error::AnalysisFailure {
                stage: "actual endpoint/stage Fourier representation guard".into(),
                receipt: serde_json::json!({"row":row,"endpoint_error":er[row],"stage_error":sr[row],"endpoint_anti_Hermitian":ea[row]/scales[row],"stage_anti_Hermitian":sa[row]/scales[row],"guard":guard}),
            });
        }
        let ac = norm(
            ep.coefficients[row]
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != k)
                .map(|(_, c)| c.norm() / scales[row]),
        );
        if ny[row] > 1.25e-7 * ac.max(1e-3) {
            return Err(Error::AnalysisFailure {
                stage: "ambiguous finest-grid Nyquist energy requires genuine grid refinement"
                    .into(),
                receipt: serde_json::json!({"row":row,"paired_nyquist_norm":ny[row],"allowed":1.25e-7*ac.max(1e-3),"zero_filled":false}),
            });
        }
    }
    Ok((ep,sp,FourierProjectionEvidence{endpoint_anti_hermitian_norm:ea,stage_anti_hermitian_norm:sa,paired_nyquist_norm:ny,endpoint_reconstruction_norm:er,stage_reconstruction_norm:sr,nyquist_policy:"explicit paired endpoint/stage representative; unobserved aliases not proved absent; pair retained and tiny-energy guard mandatory".into()}))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn trajectory(n: usize, nyquist: f64) -> crate::periodic::Trajectory {
        let gamma = 2. - 2f64.sqrt();
        let state = |u: f64| {
            vec![
                (std::f64::consts::TAU * u).cos()
                    + nyquist * (std::f64::consts::PI * n as f64 * u).cos(),
            ]
        };
        crate::periodic::Trajectory {
            periodic_reference: None,
            method: crate::periodic::IntegrationMethod::TrBdf2,
            start_time_s: 0.,
            step_s: 1. / n as f64,
            states: (0..=n).map(|j| state(j as f64 / n as f64)).collect(),
            stage_states: (0..n)
                .map(|j| state((j as f64 + gamma) / n as f64))
                .collect(),
            maximum_step_equation_residual: 0.,
            nonlinear_iterations: 0,
            initial_projection: None,
            roundoff: None,
        }
    }
    #[test]
    fn staggered_stage_projection_preserves_small_nyquist_and_refuses_ambiguity() {
        let t = trajectory(64, 1e-10);
        let (e, s, proof) = from_actual_trajectory(&t, &[1.]).unwrap();
        assert!(proof.paired_nyquist_norm[0] > 0.);
        assert!(proof.endpoint_reconstruction_norm[0] < 1e-12);
        assert!(proof.stage_reconstruction_norm[0] < 1e-12);
        assert!(e.coefficients[0][0].norm() > 0.);
        assert_eq!(e.coefficients[0][0], s.coefficients[0][0]);
        assert!(
            from_actual_trajectory(&trajectory(64, 1e-3), &[1.]).is_err(),
            "do not discard Nyquist energy to manufacture a pass"
        );
        let mut bad = t.clone();
        bad.stage_states[10][0] = f64::NAN;
        assert!(from_actual_trajectory(&bad, &[1.]).is_err());
    }
}
