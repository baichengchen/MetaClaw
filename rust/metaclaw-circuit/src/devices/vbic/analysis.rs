//! Actual device-clamped operating points and terminal Schur-complement RF data.
//! All eleven internal electrical, delay and thermal states remain solved.
use super::{Evaluation, FULL_STATE_COUNT, INTERNAL_COUNT, VbicParameters};
use crate::{DaeModel, Error, JacobianEntries, Result, linear, numerics::NewtonOptions};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

pub struct ClampedDevice<'a> {
    pub parameters: &'a VbicParameters,
    pub terminal_voltages: [f64; 4],
    pub ambient_temperature_k: f64,
}
impl DaeModel for ClampedDevice<'_> {
    fn dimension(&self) -> usize {
        INTERNAL_COUNT
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != INTERNAL_COUNT {
            return Err(Error::Dimension);
        }
        out.copy_from_slice(
            &self
                .parameters
                .evaluate_slices(self.terminal_voltages, x, self.ambient_temperature_k)?
                .charge[4..],
        );
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != INTERNAL_COUNT {
            return Err(Error::Dimension);
        }
        out.copy_from_slice(
            &self
                .parameters
                .evaluate_slices(self.terminal_voltages, x, self.ambient_temperature_k)?
                .current[4..],
        );
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let e = self.parameters.evaluate_slices(
            self.terminal_voltages,
            x,
            self.ambient_temperature_k,
        )?;
        let mut out = JacobianEntries {
            dimension: INTERNAL_COUNT,
            charge: Vec::new(),
            current: Vec::new(),
        };
        // Retain structural zeros: one immutable graph remains valid across
        // bias and phase instead of silently dropping newly active terms.
        for r in 0..INTERNAL_COUNT {
            for c in 0..INTERNAL_COUNT {
                out.charge.push((r, c, e.charge_jacobian[r + 4][c + 4]));
                out.current.push((r, c, e.current_jacobian[r + 4][c + 4]));
            }
        }
        Ok(Some(out))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OperatingPoint {
    pub full_state: Vec<f64>,
    pub terminal_currents_a: [f64; 4],
    pub terminal_charges_c: [f64; 4],
    pub junction_temperature_k: f64,
    pub dissipated_power_w: f64,
    pub internal_residual_norm: f64,
    pub iterations: usize,
}
impl ClampedDevice<'_> {
    pub fn operating_point(
        &self,
        options: &NewtonOptions,
        initial: Option<&[f64]>,
    ) -> Result<OperatingPoint> {
        let seed = self.parameters.initial_internal(self.terminal_voltages);
        let mut controls = options.clone();
        // All internal equations have zero forcing. Match the source-scaled
        // acceptance budget from the first Newton iteration rather than
        // prematurely stopping against the nonzero initial residual.
        controls.relative_tolerance = 0.;
        let point = linear::operating_point(
            self,
            &[0.; INTERNAL_COUNT],
            initial.unwrap_or(&seed),
            &controls,
        )?;
        let e = self.parameters.evaluate_slices(
            self.terminal_voltages,
            &point.state,
            self.ambient_temperature_k,
        )?;
        let mut state = self.terminal_voltages.to_vec();
        state.extend(point.state);
        Ok(OperatingPoint {
            full_state: state,
            terminal_currents_a: std::array::from_fn(|i| e.current[i]),
            terminal_charges_c: std::array::from_fn(|i| e.charge[i]),
            junction_temperature_k: e.temperature_k,
            dissipated_power_w: e.dissipated_power_w,
            internal_residual_norm: point.residual_norm,
            iterations: point.iterations,
        })
    }
    fn checked_evaluation(&self, point: &OperatingPoint) -> Result<Evaluation> {
        if point.full_state.len() != FULL_STATE_COUNT
            || point.full_state[..4] != self.terminal_voltages
        {
            return Err(Error::InvalidInput(
                "clamped device operating-point identity".into(),
            ));
        }
        let e = self
            .parameters
            .evaluate(&point.full_state, self.ambient_temperature_k)?;
        let norm = e.current[4..].iter().fold(0_f64, |n, v| n.hypot(*v));
        if norm > 1e-11 {
            return Err(Error::NonConverged {
                stage: "fresh VBIC internal bias".into(),
                residual: norm,
            });
        }
        Ok(e)
    }
    pub fn terminal_admittance(
        &self,
        point: &OperatingPoint,
        frequency_hz: f64,
    ) -> Result<DMatrix<Complex64>> {
        if !frequency_hz.is_finite() || frequency_hz < 0. {
            return Err(Error::InvalidInput("VBIC AC frequency".into()));
        }
        let e = self.checked_evaluation(point)?;
        let a = operator(&e, frequency_hz);
        let ii = a
            .view((4, 4), (INTERNAL_COUNT, INTERNAL_COUNT))
            .into_owned();
        let ie = a.view((4, 0), (INTERNAL_COUNT, 4)).into_owned();
        let dx = ii
            .clone()
            .lu()
            .solve(&(-ie.clone()))
            .ok_or(Error::Singular)?;
        let residual = &ii * &dx + ie;
        let scale = a.norm().max(f64::MIN_POSITIVE);
        if residual.norm() > 1e-10 * scale {
            return Err(Error::NonConverged {
                stage: "VBIC AC internal residual".into(),
                residual: residual.norm(),
            });
        }
        let y = a.view((0, 0), (4, 4)).into_owned() + a.view((0, 4), (4, INTERNAL_COUNT)) * dx;
        if y.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(y)
    }
    /// One-sided short-circuit terminal-current cross spectrum, including
    /// correlations induced by the exposed internal network and electrothermal
    /// linearization. Primitive sources themselves are explicitly independent.
    pub fn terminal_noise(
        &self,
        point: &OperatingPoint,
        frequency_hz: f64,
    ) -> Result<DMatrix<Complex64>> {
        if !frequency_hz.is_finite() || frequency_hz <= 0. {
            return Err(Error::InvalidInput("positive VBIC noise frequency".into()));
        }
        let e = self.checked_evaluation(point)?;
        let a = operator(&e, frequency_hz);
        let ii = a
            .view((4, 4), (INTERNAL_COUNT, INTERNAL_COUNT))
            .into_owned()
            .lu();
        let ei = a.view((0, 4), (4, INTERNAL_COUNT));
        let mut covariance = DMatrix::zeros(4, 4);
        for noise in &e.noise {
            let mut source = [Complex64::default(); FULL_STATE_COUNT];
            source[noise.positive] = Complex64::new(1., 0.);
            source[noise.negative] -= Complex64::new(1., 0.);
            let dx = ii
                .solve(&DVector::from_column_slice(&source[4..]))
                .ok_or(Error::Singular)?;
            let external = DVector::from_column_slice(&source[..4]) - ei * dx;
            covariance += (&external * external.adjoint())
                * Complex64::new(noise.one_sided_psd(frequency_hz)?, 0.);
        }
        if covariance
            .iter()
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::NonFinite);
        }
        Ok(covariance)
    }
}
fn operator(e: &Evaluation, f: f64) -> DMatrix<Complex64> {
    DMatrix::from_fn(FULL_STATE_COUNT, FULL_STATE_COUNT, |r, c| {
        Complex64::new(
            e.current_jacobian[r][c],
            std::f64::consts::TAU * f * e.charge_jacobian[r][c],
        )
    })
}
