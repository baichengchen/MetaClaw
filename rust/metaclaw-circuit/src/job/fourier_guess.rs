//! Physically bound Fourier data used only as an initial guess, never qualification.
use super::*;
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FourierGuessOrigin {
    ConvergedSpectrum,
    RefusedRefinementApproximation,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FourierGuessProvenance {
    pub input_reference: String,
    pub output_reference: String,
    pub report_index: usize,
    pub origin: FourierGuessOrigin,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalFourierGuess {
    pub network: Network,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub dc_source: Vec<f64>,
    pub lattice: hb::Lattice,
    pub physical_spectrum: hb::Spectrum,
    pub provenance: FourierGuessProvenance,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FourierGuessEvidence {
    pub provenance: FourierGuessProvenance,
    pub initial_guess_only: bool,
    pub qualification_claim: bool,
    pub discarded_physical_norm_by_coordinate: Vec<f64>,
    pub discarded_scaled_norm: f64,
}
/// Exact physical target binding; no evaluator is called while checking this data.
#[derive(Clone, Copy)]
pub struct FourierGuessTarget<'a> {
    pub network: &'a Network,
    pub state_scales: &'a [f64],
    pub equation_scales: &'a [f64],
    pub dc_source: &'a [f64],
}
impl PhysicalFourierGuess {
    pub fn prepare(
        &self,
        model: &impl DaeModel,
        binding: FourierGuessTarget<'_>,
        target: &hb::Lattice,
        limits: &hb::AcceleratedLimits,
    ) -> Result<(hb::Spectrum, FourierGuessEvidence)> {
        let n = model.dimension();
        let FourierGuessTarget {
            network,
            state_scales,
            equation_scales,
            dc_source,
        } = binding;
        network.validate()?;
        self.network.validate()?;
        if n == 0
            || network.dimension() != n
            || self.state_scales != state_scales
            || self.equation_scales != equation_scales
            || state_scales.len() != n
            || equation_scales.len() != n
            || dc_source.len() != n
            || self.dc_source.len() != n
            || serde_json::to_value(&self.network)
                .map_err(|e| Error::InvalidInput(e.to_string()))?
                != serde_json::to_value(network).map_err(|e| Error::InvalidInput(e.to_string()))?
            || self.lattice.fundamentals_hz != target.fundamentals_hz
        {
            return Err(Error::InvalidInput(
                "Fourier initial guess physical model/scales/carrier binding".into(),
            ));
        }
        for row in 0..n {
            if !state_scales[row].is_finite()
                || state_scales[row] <= 0.
                || !equation_scales[row].is_finite()
                || equation_scales[row] <= 0.
            {
                return Err(Error::InvalidInput(
                    "positive finite Fourier physical scales".into(),
                ));
            }
            if !dc_source[row].is_finite() || self.dc_source[row] != dc_source[row] {
                return Err(Error::InvalidInput(
                    "Fourier initial guess DC source binding".into(),
                ));
            }
        }
        let p = &self.provenance;
        if p.report_index >= 4
            || [&p.input_reference, &p.output_reference]
                .iter()
                .any(|s| s.is_empty() || s.len() > 4096 || s.contains('\0'))
        {
            return Err(Error::InvalidInput(
                "Fourier initial guess explicit provenance".into(),
            ));
        }
        let old = self.lattice.modes_accelerated(limits)?;
        let new = target.modes_accelerated(limits)?;
        if self.physical_spectrum.dimension != n
            || self.physical_spectrum.coefficients.len()
                != n.checked_mul(old.len()).ok_or(Error::Budget)?
        {
            return Err(Error::Dimension);
        }
        let map = old
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect::<std::collections::BTreeMap<_, _>>();
        let opposite = old
            .iter()
            .map(|m| {
                map.get(&m.iter().map(|x| -*x).collect::<Vec<_>>())
                    .copied()
                    .ok_or(Error::Dimension)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut discarded = vec![0f64; n];
        let mut scaled_norm = 0f64;
        for row in 0..n {
            for (j, mode) in old.iter().enumerate() {
                let c = self.physical_spectrum.coefficients[row * old.len() + j];
                let conjugate = self.physical_spectrum.coefficients[row * old.len() + opposite[j]];
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(Error::NonFinite);
                }
                if c.re != conjugate.re || c.im != -conjugate.im {
                    return Err(Error::InvalidInput(
                        "Fourier initial guess real conjugate symmetry".into(),
                    ));
                }
                if !new.contains(mode) {
                    let magnitude = c.re.hypot(c.im);
                    discarded[row] = discarded[row].hypot(magnitude);
                    scaled_norm = scaled_norm.hypot(magnitude / state_scales[row]);
                }
            }
        }
        if !scaled_norm.is_finite() || discarded.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        // Both full represented spectra must be admitted before any q/f call.
        model.admit_frequencies(&self.lattice.frequencies_accelerated(limits)?)?;
        model.admit_frequencies(&target.frequencies_accelerated(limits)?)?;
        let mut projected = crate::characterization::refinement::embed(
            &self.lattice,
            &self.physical_spectrum,
            target,
            limits,
        )?;
        for (row, scale) in state_scales.iter().enumerate() {
            for c in &mut projected.coefficients[row * new.len()..(row + 1) * new.len()] {
                c.re /= *scale;
                c.im /= *scale;
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok((
            projected,
            FourierGuessEvidence {
                provenance: p.clone(),
                initial_guess_only: true,
                qualification_claim: false,
                discarded_physical_norm_by_coordinate: discarded,
                discarded_scaled_norm: scaled_norm,
            },
        ))
    }
}
