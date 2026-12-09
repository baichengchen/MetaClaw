//! Independent source/load resistor noise in actual retained passive-branch rows.
use super::network_noise::classical;
use super::*;
use crate::{
    characterization::{Branch, Termination},
    devices::bjt::BjtThermalConvention,
};
pub struct TerminatedNoise<'a, N: NoiseModel> {
    inner: &'a N,
    inner_dimension: usize,
    source: &'a Termination,
    load: &'a Termination,
    temperatures_k: [f64; 2],
    convention: BjtThermalConvention,
}
impl<'a, N: NoiseModel> TerminatedNoise<'a, N> {
    pub fn new(
        inner: &'a N,
        inner_dimension: usize,
        source: &'a Termination,
        load: &'a Termination,
        source_temperature_k: f64,
        load_temperature_k: f64,
    ) -> Result<Self> {
        source.validate(inner_dimension)?;
        load.validate(inner_dimension)?;
        classical(source_temperature_k, 0., BjtThermalConvention::Si2019)?;
        classical(load_temperature_k, 0., BjtThermalConvention::Si2019)?;
        Ok(Self {
            inner,
            inner_dimension,
            source,
            load,
            temperatures_k: [source_temperature_k, load_temperature_k],
            convention: BjtThermalConvention::Si2019,
        })
    }
    pub fn with_thermal_convention(mut self, convention: BjtThermalConvention) -> Self {
        self.convention = convention;
        self
    }
    fn extra_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for (label, t) in ["source", "load"].iter().zip([self.source, self.load]) {
            for (i, branch) in t.branches.iter().enumerate() {
                if !matches!(branch, Branch::Capacitor { .. }) {
                    names.push(format!("termination/{label}/{i}/thermal"));
                }
            }
        }
        names
    }
}
impl<N: NoiseModel> NoiseModel for TerminatedNoise<'_, N> {
    fn channel_names(&self) -> Vec<String> {
        let mut names = self.inner.channel_names();
        names.extend(self.extra_names());
        names
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        for &temperature in &self.temperatures_k {
            classical(temperature, f, self.convention)?;
        }
        let core = self.inner.stationary_covariance(f)?;
        let n = self.inner.channel_names().len();
        if core.len() != n || core.iter().any(|r| r.len() != n) {
            return Err(Error::Dimension);
        }
        let count = n + self.extra_names().len();
        let mut result = vec![vec![Complex64::default(); count]; count];
        for i in 0..n {
            result[i][..n].copy_from_slice(&core[i]);
        }
        for (i, row) in result.iter_mut().enumerate().skip(n) {
            row[i] = Complex64::new(1., 0.);
        }
        Ok(result)
    }
    fn coupling(&self, t: f64, x: &[f64], f: f64) -> Result<Vec<Vec<Complex64>>> {
        let dimension = self.inner_dimension + self.source.states() + self.load.states();
        if x.len() != dimension {
            return Err(Error::Dimension);
        }
        let core = self.inner.coupling(t, &x[..self.inner_dimension], f)?;
        let channels = self.inner.channel_names().len();
        if core.len() != self.inner_dimension || core.iter().any(|r| r.len() != channels) {
            return Err(Error::Dimension);
        }
        let count = channels + self.extra_names().len();
        let mut result = vec![vec![Complex64::default(); count]; dimension];
        for (i, row) in core.iter().enumerate() {
            result[i][..channels].copy_from_slice(row);
        }
        let mut branch_state = self.inner_dimension;
        let mut channel = channels;
        for (termination, &temperature) in [self.source, self.load].iter().zip(&self.temperatures_k)
        {
            classical(temperature, f, self.convention)?;
            for branch in &termination.branches {
                match *branch {
                    Branch::Resistor { ohms } => {
                        let a = Complex64::new(
                            (2. * self.convention.constants()[0] * temperature / ohms).sqrt(),
                            0.,
                        );
                        result[termination.port.positive][channel] += a;
                        if let Some(n) = termination.port.negative {
                            result[n][channel] -= a;
                        }
                        channel += 1;
                    }
                    Branch::SeriesRl { ohms, .. } | Branch::SeriesRlc { ohms, .. } => {
                        result[branch_state][channel] = Complex64::new(
                            (2. * self.convention.constants()[0] * temperature * ohms).sqrt(),
                            0.,
                        );
                        channel += 1;
                    }
                    Branch::Capacitor { .. } => {}
                }
                branch_state += branch.states();
            }
        }
        Ok(result)
    }
}
