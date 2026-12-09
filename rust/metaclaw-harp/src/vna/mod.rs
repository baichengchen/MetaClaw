//! Virtual VNA post-processing on the shared HARP scattering network.
//! Conditioning is ordered from the measurement plane towards the device.
//! Port settings use the one-based numbering engraved on a VNA.
pub use crate::network::touchstone;
use crate::network::{Complex64, Network, Result, WaveConvention};

pub mod calibration;
pub mod sweep;
pub mod tdr;
pub mod traces;

use calibration::{PortExtension, SolTerms};
use sweep::{FixtureSide, Stimulus};
use tdr::{DisplayGate, TdrSettings, TdrWaveform};

/// Both fixtures use port 1 on the left and port 2 on the right in cascade order.
pub enum Fixtures {
    Cascade { left: Network, right: Network },
    Single { fixture: Network, side: FixtureSide },
}

#[derive(Default)]
pub struct Conditioning {
    pub solt: Option<Vec<SolTerms>>,
    pub deembed: Option<Fixtures>,
    pub stimulus: Option<Stimulus>,
    pub port_extensions: Vec<PortExtension>,
    /// New common real power-wave reference in ohms.
    pub z0: Option<f64>,
    pub tdr: Option<TdrSettings>,
    pub gate: Option<DisplayGate>,
}

/// SOL or fixture correction, matched port extensions, reporting reference,
/// then optional time gating. An explicit stimulus resamples the calibrated
/// data before matched port extension. Port order is preserved.
pub fn condition(
    mut measured: Network,
    settings: &Conditioning,
) -> Result<(Network, Option<TdrWaveform>)> {
    measured.validate()?;
    if !(1..=4).contains(&measured.ports) {
        return Err("The virtual VNA supports one to four ports".into());
    }
    if settings.tdr.is_some() && settings.gate.is_some() {
        return Err("Choose one time-domain processing setting (tdr or gate)".into());
    }
    if let Some(terms) = &settings.solt {
        measured = calibration::calibrate_one_port(&measured, terms)?;
    }
    if let Some(fixtures) = &settings.deembed {
        measured = match fixtures {
            Fixtures::Cascade { left, right } => {
                calibration::deembed_fixtures(&measured, left, right)?
            }
            Fixtures::Single { fixture, side } => sweep::remove_fixture(&measured, fixture, *side)?,
        };
    }
    if let Some(stimulus) = &settings.stimulus {
        measured = sweep::resample(&measured, stimulus)?;
    }
    if !settings.port_extensions.is_empty() {
        measured = calibration::extend_ports(&measured, &settings.port_extensions)?;
    }
    if let Some(z0) = settings.z0 {
        let refs = vec![Complex64::new(z0, 0.); measured.ports];
        measured = measured.renormalize(&refs, WaveConvention::Power)?;
    }
    let waveform = if let Some(options) = &settings.tdr {
        Some(tdr::apply(&mut measured, options)?)
    } else if let Some(gate) = &settings.gate {
        Some(tdr::apply_display_gate(&mut measured, gate)?)
    } else {
        None
    };
    Ok((measured, waveform))
}
