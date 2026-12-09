//! Modal Lorentz-overlap observation on the native staggered E/H clocks.
//!
//! Setup builds independent left duals for electric and magnetic traces. The
//! inverse Gram matrices, rather than an assumption of orthogonal modes,
//! separate a superposition of the retained modes. E and H use their own DFT
//! phases; collocating the clocks would introduce a spurious reflected wave.
use crate::network::{Complex64 as C, Matrix, invert_matrix};

pub type Result<T> = std::result::Result<T, String>;

fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

#[derive(Clone, Debug)]
pub struct SparseDual {
    pub indices: Vec<usize>,
    pub weights: Vec<C>,
}
impl SparseDual {
    pub fn validate(&self, field_len: usize) -> Result<()> {
        if self.indices.is_empty()
            || self.indices.len() != self.weights.len()
            || self.indices.iter().any(|&i| i >= field_len)
            || self.weights.iter().any(|&z| !finite(z))
        {
            return Err("Modal overlap requires finite weights and in-range field indices".into());
        }
        Ok(())
    }
    pub fn project(&self, field: &[f64]) -> C {
        self.indices
            .iter()
            .zip(&self.weights)
            .fold(C::new(0., 0.), |s, (&i, &w)| s + w * field[i])
    }
}

/// Transverse fields at paired Yee locations. `u` and `v` follow a right-
/// handed (u,v,normal) frame, including the sign for a negative face normal.
#[derive(Clone, Debug)]
pub struct ModeTrace {
    pub e_u: Vec<C>,
    pub e_v: Vec<C>,
    pub h_u: Vec<C>,
    pub h_v: Vec<C>,
}

#[derive(Clone, Debug)]
pub struct ModalDual {
    pub frequency_hz: f64,
    pub electric: SparseDual,
    pub magnetic: SparseDual,
}

/// Build discrete bi-orthogonal duals. Quadrature is supplied by the SAME Yee
/// Hodge weights as the mode solve; E/H values include the normal half-cell
/// phase needed to refer both traces to the declared port plane.
#[allow(clippy::too_many_arguments)]
pub fn biorthogonal_duals(
    frequency_hz: f64,
    modes: &[ModeTrace],
    e_u_ids: &[usize],
    e_v_ids: &[usize],
    h_u_ids: &[usize],
    h_v_ids: &[usize],
    u_area: &[f64],
    v_area: &[f64],
) -> Result<Vec<ModalDual>> {
    let n = modes.len();
    if n == 0
        || n > 256
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.
        || e_u_ids.len() != u_area.len()
        || h_v_ids.len() != u_area.len()
        || e_v_ids.len() != v_area.len()
        || h_u_ids.len() != v_area.len()
        || u_area.is_empty()
        || v_area.is_empty()
        || u_area
            .iter()
            .chain(v_area)
            .any(|&x| !x.is_finite() || x <= 0.)
    {
        return Err("Modal overlap dimensions or quadrature are invalid".into());
    }
    for m in modes {
        if m.e_u.len() != u_area.len()
            || m.h_v.len() != u_area.len()
            || m.e_v.len() != v_area.len()
            || m.h_u.len() != v_area.len()
            || m.e_u
                .iter()
                .chain(&m.e_v)
                .chain(&m.h_u)
                .chain(&m.h_v)
                .any(|&z| !finite(z))
        {
            return Err("Modal trace fields do not match their Yee quadrature".into());
        }
    }
    let mut ge = Matrix::zeros(n, n);
    let mut gh = Matrix::zeros(n, n);
    for a in 0..n {
        for b in 0..n {
            for (j, &w) in u_area.iter().enumerate() {
                ge[(a, b)] += 0.5 * w * modes[b].e_u[j] * modes[a].h_v[j].conj();
                gh[(a, b)] += 0.5 * w * modes[a].e_u[j].conj() * modes[b].h_v[j];
            }
            for (j, &w) in v_area.iter().enumerate() {
                ge[(a, b)] -= 0.5 * w * modes[b].e_v[j] * modes[a].h_u[j].conj();
                gh[(a, b)] -= 0.5 * w * modes[a].e_v[j].conj() * modes[b].h_u[j];
            }
        }
    }
    let ie = invert_matrix(&ge, "Electric modal overlap").map_err(|e| e.to_string())?;
    let ih = invert_matrix(&gh, "Magnetic modal overlap").map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for m in 0..n {
        let mut ew = vec![C::new(0., 0.); u_area.len() + v_area.len()];
        let mut hw = vec![C::new(0., 0.); v_area.len() + u_area.len()];
        for a in 0..n {
            for (j, &w) in u_area.iter().enumerate() {
                ew[j] += ie[(m, a)] * (0.5 * w) * modes[a].h_v[j].conj();
                hw[v_area.len() + j] += ih[(m, a)] * (0.5 * w) * modes[a].e_u[j].conj();
            }
            for (j, &w) in v_area.iter().enumerate() {
                ew[u_area.len() + j] -= ie[(m, a)] * (0.5 * w) * modes[a].h_u[j].conj();
                hw[j] -= ih[(m, a)] * (0.5 * w) * modes[a].e_v[j].conj();
            }
        }
        out.push(ModalDual {
            frequency_hz,
            electric: SparseDual {
                indices: e_u_ids.iter().chain(e_v_ids).copied().collect(),
                weights: ew,
            },
            magnetic: SparseDual {
                indices: h_u_ids.iter().chain(h_v_ids).copied().collect(),
                weights: hw,
            },
        });
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ModalAmplitude {
    pub forward: C,
    pub backward: C,
}
impl ModalAmplitude {
    /// Translate the reference plane by +d along the inward port normal.
    /// exp(+i wt), exp(-gamma z), gamma = i beta. The caller must have admitted
    /// a uniform section for the entire distance, including the reference plane.
    pub fn shifted(self, gamma: C, distance_m: f64) -> Result<Self> {
        if !finite(gamma) || !distance_m.is_finite() {
            return Err("Modal reference shift requires finite propagation and distance".into());
        }
        let p = (gamma * distance_m).exp();
        let out = Self {
            forward: self.forward / p,
            backward: self.backward * p,
        };
        if !finite(out.forward) || !finite(out.backward) {
            return Err("Modal reference shift exceeds finite dynamic range".into());
        }
        Ok(out)
    }
}

/// CPU reference for the device running DFT. Setup allocates all vectors;
/// `push` only reads existing fields and updates existing accumulator words.
pub struct RunningDft {
    pub duals: Vec<ModalDual>,
    electric: Vec<C>,
    magnetic: Vec<C>,
    dt_s: f64,
    steps: usize,
    e_len: usize,
    h_len: usize,
}
impl RunningDft {
    pub fn new(duals: Vec<ModalDual>, dt_s: f64, e_len: usize, h_len: usize) -> Result<Self> {
        if duals.is_empty() || !dt_s.is_finite() || dt_s <= 0. {
            return Err("Modal DFT needs a positive timestep and at least one dual".into());
        }
        for d in &duals {
            d.electric.validate(e_len)?;
            d.magnetic.validate(h_len)?;
            if !d.frequency_hz.is_finite() || d.frequency_hz <= 0. || d.frequency_hz * dt_s >= 0.5 {
                return Err(
                    "Modal DFT frequency must be strictly below the temporal Nyquist limit".into(),
                );
            }
        }
        let n = duals.len();
        Ok(Self {
            duals,
            electric: vec![C::new(0., 0.); n],
            magnetic: vec![C::new(0., 0.); n],
            dt_s,
            steps: 0,
            e_len,
            h_len,
        })
    }
    pub fn push(&mut self, e: &[f64], h: &[f64]) -> Result<()> {
        if e.len() != self.e_len || h.len() != self.h_len {
            return Err("Modal DFT field extent changed".into());
        }
        for (j, d) in self.duals.iter().enumerate() {
            let ev = d.electric.project(e);
            let hv = d.magnetic.project(h);
            if !finite(ev) || !finite(hv) {
                return Err("Modal DFT encountered a nonfinite trace".into());
            }
            let w = std::f64::consts::TAU * d.frequency_hz * self.dt_s;
            self.electric[j] += ev * C::from_polar(self.dt_s, -w * (self.steps as f64 + 1.));
            self.magnetic[j] += hv * C::from_polar(self.dt_s, -w * (self.steps as f64 + 0.5));
        }
        self.steps += 1;
        Ok(())
    }
    pub fn steps(&self) -> usize {
        self.steps
    }
    pub fn reset(&mut self) {
        self.electric.fill(C::new(0., 0.));
        self.magnetic.fill(C::new(0., 0.));
        self.steps = 0;
    }
    /// Unnormalised Fourier integrals. A finite window is not assumed to be
    /// an integer number of periods; source normalization uses the same window.
    pub fn integrals(&self) -> Vec<ModalAmplitude> {
        self.electric
            .iter()
            .zip(&self.magnetic)
            .map(|(&e, &h)| ModalAmplitude {
                forward: (e + h) * 0.5,
                backward: (e - h) * 0.5,
            })
            .collect()
    }
}

/// Generalized modal S = B A^-1 for independently measured excitations. Rows
/// are retained (port,mode) pairs; columns are excitation runs at ONE frequency.
/// This uses the existing network module's finite/conditioned matrix gate.
pub fn scattering(incident: &Matrix, outgoing: &Matrix) -> Result<Matrix> {
    if incident.nrows() != incident.ncols()
        || outgoing.shape() != incident.shape()
        || outgoing.iter().any(|&z| !finite(z))
    {
        return Err("Modal scattering requires equal square finite excitation matrices".into());
    }
    let inverse = invert_matrix(incident, "Modal excitation matrix").map_err(|e| e.to_string())?;
    let s = outgoing * inverse;
    if s.iter().any(|&z| !finite(z)) {
        return Err("Modal scattering produced nonfinite amplitudes".into());
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nonorthogonal_duals_separate_modes() {
        let c = |x| C::new(x, 0.);
        let modes = vec![
            ModeTrace {
                e_u: vec![c(1.), c(0.)],
                e_v: vec![c(0.)],
                h_u: vec![c(0.)],
                h_v: vec![c(2.), c(0.)],
            },
            ModeTrace {
                e_u: vec![c(1.), c(1.)],
                e_v: vec![c(0.)],
                h_u: vec![c(0.)],
                h_v: vec![c(1.), c(1.)],
            },
        ];
        let d =
            biorthogonal_duals(1., &modes, &[0, 1], &[2], &[0], &[1, 2], &[1., 1.], &[1.]).unwrap();
        let e = [5., 3., 0.];
        let h = [0., 7., 3.];
        assert!((d[0].electric.project(&e) - c(2.)).norm() < 1e-13);
        assert!((d[1].electric.project(&e) - c(3.)).norm() < 1e-13);
        assert!((d[0].magnetic.project(&h) - c(2.)).norm() < 1e-13);
        assert!((d[1].magnetic.project(&h) - c(3.)).norm() < 1e-13);
        assert!(
            biorthogonal_duals(
                1.,
                &[modes[0].clone(), modes[0].clone()],
                &[0, 1],
                &[2],
                &[0],
                &[1, 2],
                &[1., 1.],
                &[1.]
            )
            .is_err()
        );
    }
    #[test]
    fn staggered_clock_rejects_false_backward_wave() {
        let d = ModalDual {
            frequency_hz: 1.,
            electric: SparseDual {
                indices: vec![0],
                weights: vec![C::new(1., 0.)],
            },
            magnetic: SparseDual {
                indices: vec![0],
                weights: vec![C::new(1., 0.)],
            },
        };
        let dt = 1. / 32.;
        let mut r = RunningDft::new(vec![d], dt, 1, 1).unwrap();
        for n in 0..320 {
            let e = (std::f64::consts::TAU * (n as f64 + 1.) * dt).cos();
            let h = (std::f64::consts::TAU * (n as f64 + 0.5) * dt).cos();
            r.push(&[e], &[h]).unwrap();
        }
        let a = r.integrals()[0];
        assert!((a.forward - C::new(5., 0.)).norm() < 1e-12);
        assert!(a.backward.norm() < 1e-12);
        let shifted = a
            .shifted(C::new(0., 3.), 0.25)
            .unwrap()
            .shifted(C::new(0., 3.), -0.25)
            .unwrap();
        assert!((shifted.forward - a.forward).norm() < 1e-12);
        r.reset();
        assert_eq!(r.steps(), 0);
        assert_eq!(r.integrals()[0].forward, C::new(0., 0.));
    }
    #[test]
    fn measured_excitation_basis_and_singular_refusal() {
        let a = Matrix::from_row_slice(
            2,
            2,
            &[
                C::new(1., 0.),
                C::new(0.1, 0.),
                C::new(0.2, 0.),
                C::new(1., 0.),
            ],
        );
        let s = Matrix::from_row_slice(
            2,
            2,
            &[
                C::new(0., 0.),
                C::new(0., -1.),
                C::new(0., -1.),
                C::new(0., 0.),
            ],
        );
        assert!((scattering(&a, &(&s * &a)).unwrap() - s).norm() < 1e-13);
        assert!(scattering(&Matrix::zeros(2, 2), &Matrix::zeros(2, 2)).is_err());
    }
}
