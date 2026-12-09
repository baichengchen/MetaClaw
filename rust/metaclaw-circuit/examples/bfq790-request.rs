//! Source-only typed request preparation. Never executes a numerical analysis.
use metaclaw_circuit::{
    Result, characterization, devices::vbic::standard::*, hb, job, linear::LinearBackend,
    numerics::NewtonOptions,
};
use serde::Deserialize;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    recipe: Bfq790AmplifierRecipe,
    analysis: Analysis,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Analysis {
    Dc {
        options: NewtonOptions,
        backend: LinearBackend,
    },
    Ac {
        frequencies_hz: Vec<f64>,
        physical_source_peak: hb::Fourier,
        options: NewtonOptions,
        backend: LinearBackend,
    },
    HbRefined {
        drive: Box<RefinedVoltageDrive>,
    },
    PowerCharacterization {
        lattice: hb::Lattice,
        tones: Vec<characterization::Tone>,
        input_per_tone_dbm: Vec<f64>,
        controls: Box<characterization::Controls>,
    },
}
fn prepare(input: Input) -> Result<(job::Request, serde_json::Value)> {
    let base = input.recipe.build()?;
    let (request, binding) = match input.analysis {
        Analysis::PowerCharacterization {
            lattice,
            tones,
            input_per_tone_dbm,
            controls,
        } => (
            base.power_job(lattice, tones, input_per_tone_dbm, *controls)?,
            serde_json::to_value(&base).expect("finite source circuit"),
        ),
        analysis => {
            let voltage = base.voltage_form()?;
            let request = match analysis {
                Analysis::Dc { options, backend } => voltage.dc_job(options, backend)?,
                Analysis::Ac {
                    frequencies_hz,
                    physical_source_peak,
                    options,
                    backend,
                } => voltage.ac_job(frequencies_hz, physical_source_peak, options, backend)?,
                Analysis::HbRefined { drive } => voltage.refined_hb_job(*drive)?,
                _ => unreachable!(),
            };
            (
                request,
                serde_json::to_value(voltage).expect("finite source circuit"),
            )
        }
    };
    Ok((request, binding))
}
fn preparation(profile: Bfq790CompatibilityProfile, thermal: ThermalProfile) -> serde_json::Value {
    let equation_profile = match profile {
        Bfq790CompatibilityProfile::LiteralCommittee12 => {
            "committee VBIC1.2 literal historicalBFQ790card; not XyceLevel12 identity"
        }
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1 => {
            "committee VBIC1.2 with explicitnamed ngspice44 effective RBP/CTH floors; no simulatorlimiter/noise equivalence claim"
        }
    };
    serde_json::json!({"schema":"metaclaw.bfq790-source-preparation/2","source_only":true,"numerical_analysis_executed":false,"native_executed":false,"physical_qualified":false,"equation_profile":equation_profile,"compatibility_profile":profile,"thermal_profile":thermal,"request":"input.json","binding":"CIRCUIT_BINDING.json"})
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err("usage: bfq790-request SPEC.json NEW_EXISTING_PARENT_OUTPUT_DIRECTORY".into());
    }
    let input: Input = serde_json::from_slice(&std::fs::read(&args[0])?)?;
    let metadata = preparation(
        input.recipe.compatibility_profile,
        input.recipe.thermal_profile,
    );
    let (request, binding) = prepare(input)?;
    let output = std::path::Path::new(&args[1]);
    std::fs::create_dir(output)?;
    std::fs::write(
        output.join("input.json"),
        serde_json::to_vec_pretty(&request)?,
    )?;
    std::fs::write(
        output.join("CIRCUIT_BINDING.json"),
        serde_json::to_vec_pretty(&binding)?,
    )?;
    std::fs::write(
        output.join("PREPARATION.json"),
        serde_json::to_vec_pretty(&metadata)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod metadata_tests {
    use super::*;
    #[test]
    fn all4profile_labels_are_explicit_and_truthful() {
        for c in [
            Bfq790CompatibilityProfile::LiteralCommittee12,
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
        ] {
            for t in [
                ThermalProfile::Isothermal,
                ThermalProfile::SelfHeatingCard2015,
            ] {
                let m = preparation(c, t);
                assert_eq!(m["compatibility_profile"], serde_json::to_value(c).unwrap());
                assert_eq!(m["thermal_profile"], serde_json::to_value(t).unwrap());
                assert_eq!(m["numerical_analysis_executed"], false);
                if c == Bfq790CompatibilityProfile::Ngspice44EffectiveV1 {
                    assert!(
                        m["equation_profile"]
                            .as_str()
                            .unwrap()
                            .contains("effective")
                    );
                    assert!(!m["equation_profile"].as_str().unwrap().contains("literal"));
                }
            }
        }
    }
}
