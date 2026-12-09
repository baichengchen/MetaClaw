//! Source-only conversion of a retained scaled approximation into physical data.
use super::*;
impl PhysicalFourierGuess {
    pub fn from_scaled_report(
        binding: FourierGuessTarget<'_>,
        lattice: &hb::Lattice,
        spectrum: &hb::Spectrum,
        provenance: FourierGuessProvenance,
        limits: &hb::AcceleratedLimits,
    ) -> Result<Self> {
        let n = binding.network.dimension();
        if spectrum.dimension != n || binding.state_scales.len() != n {
            return Err(Error::Dimension);
        }
        let mut physical = hb::Spectrum::zeros_accelerated(n, lattice, limits)?;
        let modes = lattice.modes_accelerated(limits)?.len();
        if spectrum.coefficients.len() != physical.coefficients.len() {
            return Err(Error::Dimension);
        }
        for (row, scale) in binding.state_scales.iter().enumerate() {
            for j in 0..modes {
                let c = spectrum.coefficients[row * modes + j];
                physical.coefficients[row * modes + j] = hb::Fourier {
                    re: c.re * scale,
                    im: c.im * scale,
                };
            }
        }
        let guess = Self {
            network: binding.network.clone(),
            state_scales: binding.state_scales.to_vec(),
            equation_scales: binding.equation_scales.to_vec(),
            dc_source: binding.dc_source.to_vec(),
            lattice: lattice.clone(),
            physical_spectrum: physical,
            provenance,
        };
        // Validation uses only topology, finite scalars, spectral data and admission.
        // Neither charge nor current is evaluated; this does not qualify the origin.
        guess.prepare(binding.network, binding, lattice, limits)?;
        Ok(guess)
    }
}
