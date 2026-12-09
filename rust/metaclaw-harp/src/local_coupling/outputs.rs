//! Independent RF, fields and power extraction for an admitted rank-one model.
//! This contains no trajectory admission and no closure-based loss assignment.
use super::{
    physical::PreparedRankOne,
    qualification::{OutputView, SourceFloors, spectra_outputs},
};
use crate::{
    Error,
    observe::Complex64,
    output::{self, CopperSpectrum, FluxTerm, Powers, Rf},
};

pub struct FrequencyOutput {
    pub frequency_hz: f64,
    pub rf: Rf,
    /// All scalar observation components at this frequency, common measured
    /// incident amplitude and phase, peak convention, normalized to1W.
    pub fields_incident_1w: Vec<Complex64>,
    /// The original mode-equivalence gate uses source-voltage normalization.
    /// Preserve it explicitly rather than confusing its reference with above.
    pub fields_source_1w: Vec<Complex64>,
    /// One independent flux/closure per supplied closed box, in declared order.
    pub powers: Vec<Powers>,
    pub copper: CopperSpectrum,
}
pub fn extract(
    prepared: &PreparedRankOne,
    raw: OutputView<'_>,
    copper_electric_endpoint: &[f64],
    floors: SourceFloors,
) -> Result<Vec<FrequencyOutput>, Error> {
    prepared.validate_power_roster()?;
    let config = prepared.direct_config();
    let source_normalized = spectra_outputs(config, raw, floors)?;
    let p = prepared.physical();
    let roster = &p.power;
    let nf = p.frequencies.len();
    let no = p.observer.magnetic.len();
    if roster.boxes.is_empty()
        || copper_electric_endpoint.len() != p.surface.indices.len()
        || copper_electric_endpoint.iter().any(|x| !x.is_finite())
    {
        return Err(Error::Shape);
    }
    let loss: Vec<_> = roster
        .loss_indices
        .iter()
        .map(|&i| p.mesh.dielectric_loss[i])
        .collect();
    let terms: Vec<Vec<_>> = roster
        .boxes
        .iter()
        .map(|b| {
            b.terms
                .iter()
                .map(|t| FluxTerm {
                    e: t[0] as usize,
                    h0: t[1] as usize,
                    h1: t[2] as usize,
                    w0: t[3],
                    w1: t[4],
                    area: t[5],
                })
                .collect()
        })
        .collect();
    let mut outputs = Vec::with_capacity(nf);
    for (f, &frequency) in p.frequencies.iter().enumerate() {
        let rf = output::rf(
            raw.port_dft[3 * f],
            raw.port_dft[3 * f + 1],
            raw.port_dft[3 * f + 2],
            config.resistance,
        )?;
        let fields: Vec<_> = (0..no).map(|m| raw.observer_dft[m * nf + f]).collect();
        let fields_incident_1w = output::normalize_fields(
            &fields,
            raw.observer_samples,
            raw.completed_steps,
            rf.incident_spectrum,
        )?;
        let fields_source_1w = (0..no)
            .map(|m| source_normalized.fields[m * nf + f])
            .collect();
        let monitors: Vec<_> = (0..roster.indices.len())
            .map(|m| raw.surface_dft[m * nf + f])
            .collect();
        let dielectric =
            output::volume_loss(&monitors[roster.loss_start..roster.skin_start], &loss)?;
        let copper = output::copper_spectrum(
            &monitors[roster.skin_start..roster.mode_start],
            copper_electric_endpoint,
            raw.copper,
            &p.copper.alpha,
            &p.copper.beta,
            &p.copper.coupling,
            prepared.poles(),
            frequency,
            p.dt,
            raw.completed_steps,
        )?;
        let powers = terms
            .iter()
            .map(|t| {
                output::normalized_powers(
                    &rf,
                    output::closed_flux(&monitors, t)?,
                    copper.completed_power,
                    dielectric,
                )
            })
            .collect::<Result<Vec<_>, Error>>()?;
        outputs.push(FrequencyOutput {
            frequency_hz: frequency,
            rf,
            fields_incident_1w,
            fields_source_1w,
            powers,
            copper,
        });
    }
    Ok(outputs)
}
