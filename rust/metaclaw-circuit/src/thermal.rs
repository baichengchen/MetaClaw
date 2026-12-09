//! Full-state electrothermal DAE composition; no invented foundry noise/model data.
use crate::{DaeModel, Error, Result, finite};

pub trait ThermalDevice {
    fn electrical_dimension(&self) -> usize;
    fn charge(&self, state: &[f64], temperature_k: f64, out: &mut [f64]) -> Result<()>;
    fn current(&self, state: &[f64], temperature_k: f64, out: &mut [f64]) -> Result<()>;
    fn dissipated_power_w(&self, state: &[f64], temperature_k: f64) -> Result<f64>;
}
pub struct Electrothermal<M> {
    pub device: M,
    pub ambient_k: f64,
    pub resistance_k_w: f64,
    pub capacitance_j_k: f64,
    pub admitted_temperature_k: [f64; 2],
}
impl<M: ThermalDevice> Electrothermal<M> {
    pub fn validate(&self) -> Result<()> {
        finite(&[
            self.ambient_k,
            self.resistance_k_w,
            self.capacitance_j_k,
            self.admitted_temperature_k[0],
            self.admitted_temperature_k[1],
        ])?;
        if self.device.electrical_dimension() == 0
            || self.device.electrical_dimension() > 255
            || self.resistance_k_w <= 0.
            || self.capacitance_j_k <= 0.
            || self.admitted_temperature_k[0] <= 0.
            || self.admitted_temperature_k[1] <= self.admitted_temperature_k[0]
            || !(self.admitted_temperature_k[0]..=self.admitted_temperature_k[1])
                .contains(&self.ambient_k)
        {
            return Err(Error::InvalidInput("electrothermal domain".into()));
        }
        Ok(())
    }
    fn check(&self, x: &[f64], out: &[f64]) -> Result<f64> {
        self.validate()?;
        if x.len() != self.dimension() || out.len() != x.len() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        let t = x[x.len() - 1];
        if !(self.admitted_temperature_k[0]..=self.admitted_temperature_k[1]).contains(&t) {
            return Err(Error::Unsupported(
                "device temperature outside admitted domain".into(),
            ));
        }
        Ok(t)
    }
}
impl<M: ThermalDevice> DaeModel for Electrothermal<M> {
    fn dimension(&self) -> usize {
        self.device.electrical_dimension() + 1
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        self.check(x, x)?;
        // ThermalDevice does not expose d(q,f,power)/dT. Returning an
        // electrical-only stamp would silently omit electrothermal feedback.
        Ok(None)
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let t = self.check(x, out)?;
        let n = x.len() - 1;
        self.device.charge(&x[..n], t, &mut out[..n])?;
        out[n] = self.capacitance_j_k * t;
        finite(out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let t = self.check(x, out)?;
        let n = x.len() - 1;
        self.device.current(&x[..n], t, &mut out[..n])?;
        let p = self.device.dissipated_power_w(&x[..n], t)?;
        if !p.is_finite() || p < 0. {
            return Err(Error::InvalidInput(
                "nonnegative physical device dissipation required".into(),
            ));
        }
        out[n] = (t - self.ambient_k) / self.resistance_k_w - p;
        finite(out)
    }
}
