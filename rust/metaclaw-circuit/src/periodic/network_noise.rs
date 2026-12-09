//! Explicit device/resistor noise composition in the Network's actual MNA rows.
use super::*;
use crate::devices::bjt::BjtThermalConvention;
use crate::{
    devices::vbic::{NOISE_CHANNELS, VbicNoise, standard::STANDARD_NOISE_CHANNELS},
    network::{Element, Network},
};
pub struct NetworkNoise<'a> {
    network: &'a Network,
    temperature_k: f64,
    convention: BjtThermalConvention,
    identities: Vec<String>,
}
impl<'a> NetworkNoise<'a> {
    /// The external passive-element equilibrium temperature is explicit; the
    /// VBIC intrinsic evaluator uses its own ambient + retained thermal state.
    pub fn new(network: &'a Network, passive_temperature_k: f64) -> Result<Self> {
        Self::with_thermal_convention(network, passive_temperature_k, BjtThermalConvention::Si2019)
    }
    pub fn with_channel_limit(
        network: &'a Network,
        passive_temperature_k: f64,
        maximum_channels: usize,
    ) -> Result<Self> {
        Self::with_thermal_convention_and_channel_limit(
            network,
            passive_temperature_k,
            BjtThermalConvention::Si2019,
            maximum_channels,
        )
    }
    pub fn with_thermal_convention(
        network: &'a Network,
        passive_temperature_k: f64,
        convention: BjtThermalConvention,
    ) -> Result<Self> {
        Self::with_thermal_convention_and_channel_limit(
            network,
            passive_temperature_k,
            convention,
            64,
        )
    }
    pub fn with_thermal_convention_and_channel_limit(
        network: &'a Network,
        passive_temperature_k: f64,
        convention: BjtThermalConvention,
        maximum_channels: usize,
    ) -> Result<Self> {
        if !(1..=128).contains(&maximum_channels) {
            return Err(Error::Budget);
        }
        network.validate()?;
        if !passive_temperature_k.is_finite() || passive_temperature_k <= 0. {
            return Err(Error::InvalidInput("passive noise temperature".into()));
        }
        let mut identities = Vec::new();
        for (i, element) in network.elements.iter().enumerate() {
            match element {
                Element::StandardVbic { parameters, .. } => {
                    parameters.admit_noise()?;
                    identities.extend(
                        STANDARD_NOISE_CHANNELS
                            .iter()
                            .map(|name| format!("element{i}/standard_vbic/{name}")),
                    )
                }
                Element::Vbic { .. } => identities.extend(
                    NOISE_CHANNELS
                        .iter()
                        .map(|name| format!("element{i}/vbic/{name}")),
                ),
                Element::Resistor { .. } => identities.push(format!("element{i}/resistor-thermal")),
                Element::Inductor { series_ohms, .. } if *series_ohms > 0. => {
                    identities.push(format!("element{i}/winding-thermal"))
                }
                Element::Capacitor { .. }
                | Element::VoltageSource { .. }
                | Element::Inductor { .. } => {}
                _ => {
                    return Err(Error::Unsupported(
                        "this Network element has no admitted intrinsic noise equations".into(),
                    ));
                }
            }
        }
        if identities.is_empty() || identities.len() > maximum_channels {
            return Err(Error::Budget);
        }
        Ok(Self {
            network,
            temperature_k: passive_temperature_k,
            convention,
            identities,
        })
    }
}
impl NoiseModel for NetworkNoise<'_> {
    fn channel_names(&self) -> Vec<String> {
        self.identities.clone()
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        if !f.is_finite() {
            return Err(Error::NonFinite);
        }
        classical(self.temperature_k, f, self.convention)?;
        let n = self.identities.len();
        Ok((0..n)
            .map(|r| {
                (0..n)
                    .map(|c| Complex64::new(f64::from(r == c), 0.))
                    .collect()
            })
            .collect())
    }
    fn coupling(&self, time: f64, state: &[f64], frequency: f64) -> Result<Vec<Vec<Complex64>>> {
        if !time.is_finite() || !frequency.is_finite() {
            return Err(Error::NonFinite);
        }
        if state.len() != self.network.dimension() {
            return Err(Error::Dimension);
        }
        finite(state)?;
        let mut result = vec![vec![Complex64::default(); self.identities.len()]; state.len()];
        let mut channel = 0;
        for (i, element) in self.network.elements.iter().enumerate() {
            match element {
                Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let range = self.network.internal_state_range(i)?;
                    let full: Vec<_> = terminals
                        .iter()
                        .map(|n| n.map_or(0., |i| state[i]))
                        .chain(state[range.clone()].iter().copied())
                        .collect();
                    let local =
                        parameters.noise_injection(&full, *ambient_temperature_k, frequency)?;
                    for row in 0..14 {
                        let global = if row < 4 {
                            terminals[row]
                        } else {
                            Some(range.start + row - 4)
                        };
                        if let Some(global) = global {
                            for k in 0..STANDARD_NOISE_CHANNELS.len() {
                                result[global][channel + k] += local[row][k];
                            }
                        }
                    }
                    channel += STANDARD_NOISE_CHANNELS.len();
                }
                Element::Vbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let range = self.network.internal_state_range(i)?;
                    let mut full = vec![0.; 15];
                    for row in 0..4 {
                        full[row] = terminals[row].map_or(0., |node| state[node]);
                    }
                    full[4..].copy_from_slice(&state[range.clone()]);
                    let noise = VbicNoise {
                        parameters,
                        ambient_temperature_k: *ambient_temperature_k,
                    };
                    let local = noise.injection_with_passive_thermal_convention(
                        &full,
                        frequency,
                        self.convention,
                    )?;
                    for row in 0..15 {
                        let global = if row < 4 {
                            terminals[row]
                        } else {
                            Some(range.start + row - 4)
                        };
                        if let Some(global) = global {
                            for k in 0..NOISE_CHANNELS.len() {
                                result[global][channel + k] += local[row][k];
                            }
                        }
                    }
                    channel += NOISE_CHANNELS.len();
                }
                Element::Resistor {
                    positive,
                    negative,
                    ohms,
                } => {
                    let amplitude = Complex64::new(
                        (2. * self.convention.constants()[0] * self.temperature_k / ohms).sqrt(),
                        0.,
                    );
                    if let Some(row) = positive {
                        result[*row][channel] += amplitude;
                    }
                    if let Some(row) = negative {
                        result[*row][channel] -= amplitude;
                    }
                    channel += 1;
                }
                Element::Inductor { series_ohms, .. } if *series_ohms > 0. => {
                    let row = self.network.internal_state_range(i)?.start;
                    result[row][channel] = Complex64::new(
                        (2. * self.convention.constants()[0] * self.temperature_k * series_ohms)
                            .sqrt(),
                        0.,
                    );
                    channel += 1;
                }
                Element::Capacitor { .. }
                | Element::VoltageSource { .. }
                | Element::Inductor { .. } => {}
                _ => {
                    return Err(Error::Unsupported(
                        "unadmitted network intrinsic noise".into(),
                    ));
                }
            }
        }
        Ok(result)
    }
}
pub(super) fn classical(
    temperature: f64,
    frequency: f64,
    convention: BjtThermalConvention,
) -> Result<()> {
    if !temperature.is_finite() || temperature <= 0. || !frequency.is_finite() {
        return Err(Error::InvalidInput(
            "finite passive noise temperature/frequency".into(),
        ));
    }
    if 6.62607015e-34 * frequency.abs() / (convention.constants()[0] * temperature) > 0.05 {
        return Err(Error::Unsupported(
            "classical thermal-noise frequency domain".into(),
        ));
    }
    Ok(())
}
pub struct ScaledNoise<'a, N: NoiseModel> {
    pub noise: &'a N,
    pub state_scales: &'a [f64],
    pub equation_scales: &'a [f64],
}
impl<N: NoiseModel> NoiseModel for ScaledNoise<'_, N> {
    fn channel_names(&self) -> Vec<String> {
        self.noise.channel_names()
    }
    fn stationary_covariance(&self, f: f64) -> Result<Vec<Vec<Complex64>>> {
        self.noise.stationary_covariance(f)
    }
    fn coupling(&self, t: f64, x: &[f64], f: f64) -> Result<Vec<Vec<Complex64>>> {
        if x.len() != self.state_scales.len() || x.len() != self.equation_scales.len() {
            return Err(Error::Dimension);
        }
        if self
            .state_scales
            .iter()
            .chain(self.equation_scales)
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidInput("noise state/equation scales".into()));
        }
        let physical = x
            .iter()
            .zip(self.state_scales)
            .map(|(x, s)| x * s)
            .collect::<Vec<_>>();
        finite(&physical)?;
        let mut result = self.noise.coupling(t, &physical, f)?;
        if result.len() != x.len() {
            return Err(Error::Dimension);
        }
        for (row, scale) in result.iter_mut().zip(self.equation_scales) {
            for value in row {
                *value /= scale;
            }
        }
        Ok(result)
    }
}
