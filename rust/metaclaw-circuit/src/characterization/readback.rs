//! Reuse characterization gates: readonly spectra and executed periodic checks.
use super::{Controls, Result, SpectralRefinementEvidence, refinement, spectral_check};
/// The identical -60dBc/0.1dB/1% gate used by public power characterization.
/// Does not solve, extend a model domain, or accept caller qualification flags.
pub fn check_spectral_refinement(
    solved: &refinement::RefinedSolution,
    output: &super::Port,
    physical_state_scales: &[f64],
    controls: &Controls,
) -> Result<SpectralRefinementEvidence> {
    spectral_check(solved, output, physical_state_scales, controls)
}

/// Execute the identical three-grid periodic gate from a separately bound HB
/// solution. This does not execute or qualify HB; callers must validate its
/// source, coordinates, four reports and refinement evidence independently.
/// The returned trajectories are the actual endpoint/stage states used by the
/// existing domain, time-refinement, waveform, finite-spectrum and Floquet gates.
pub fn check_periodic_from_harmonic_solution(
    model: &impl crate::DaeModel,
    source: &crate::hb::Spectrum,
    solved: &refinement::RefinedSolution,
    load: &super::Termination,
    tones: &[super::Tone],
    physical_state_scales: &[f64],
    controls: &Controls,
) -> Result<(super::OrbitEvidence, Vec<crate::periodic::PeriodicOrbit>)> {
    super::orbit_check(
        model,
        source,
        solved,
        load,
        tones,
        physical_state_scales,
        controls,
    )
}

/// Borrowed arguments for opt-in diagnostics; never a serialized request.
pub struct HarmonicPeriodicInput<'a, M: crate::DaeModel> {
    pub model: &'a M,
    pub source: &'a crate::hb::Spectrum,
    pub solved: &'a refinement::RefinedSolution,
    pub load: &'a super::Termination,
    pub tones: &'a [super::Tone],
    pub physical_state_scales: &'a [f64],
    pub controls: &'a Controls,
}
pub fn check_periodic_from_harmonic_solution_observed<M: crate::DaeModel>(
    input: HarmonicPeriodicInput<'_, M>,
    session: &crate::numerics::diagnostics::DiagnosticSession,
) -> Result<(super::OrbitEvidence, Vec<crate::periodic::PeriodicOrbit>)> {
    super::orbit_check_diagnostics(
        input.model,
        input.source,
        input.solved,
        input.load,
        input.tones,
        input.physical_state_scales,
        input.controls,
        Some(session),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DaeModel, JacobianEntries, hb, periodic};
    struct Rc;
    impl DaeModel for Rc {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out[0] = 0.001 * x[0];
            Ok(())
        }
        fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            out[0] = x[0];
            Ok(())
        }
        fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
            Ok(Some(JacobianEntries {
                dimension: 1,
                charge: vec![(0, 0, 0.001)],
                current: vec![(0, 0, 1.)],
            }))
        }
    }
    fn fixture() -> (
        hb::Spectrum,
        refinement::RefinedSolution,
        super::super::Termination,
        Controls,
    ) {
        let lattice = hb::Lattice::new(vec![1.], vec![3], 2).unwrap();
        let mut source = hb::Spectrum::zeros(1, &lattice).unwrap();
        source
            .set(&lattice, 0, &[0], hb::Fourier { re: 0.25, im: 0. })
            .unwrap();
        source
            .set(&lattice, 0, &[1], hb::Fourier { re: 0.5, im: 0. })
            .unwrap();
        let mut spectrum = source.clone();
        let z = num_complex::Complex64::new(0.5, 0.)
            / num_complex::Complex64::new(1., std::f64::consts::TAU * 0.001);
        spectrum.set(&lattice, 0, &[1], z.into()).unwrap();
        let solved = refinement::RefinedSolution {
            continuation_history: vec![],
            base_lattice: None,
            lattice,
            spectrum,
            low_order_aft_indicator: 0.,
            high_order_aft_indicator: 0.,
            harmonic_indicator: 0.,
            reports: vec![],
        };
        let load = super::super::Termination {
            port: super::super::Port {
                positive: 0,
                negative: None,
            },
            branches: vec![super::super::Branch::Resistor { ohms: 50. }],
        };
        let mut controls = super::super::saturation_tests::controls();
        controls.saturation = None;
        controls.orbit.base_steps = 512;
        controls.orbit.time.method = periodic::IntegrationMethod::TrBdf2;
        (source, solved, load, controls)
    }
    #[test]
    fn forwarding_periodic_gate_returns_identical_actual_three_orbits() {
        let (source, solved, load, controls) = fixture();
        let tones = [super::super::Tone {
            mode: vec![1],
            phase_rad: 0.,
        }];
        let before =
            super::super::orbit_check(&Rc, &source, &solved, &load, &tones, &[1.], &controls)
                .unwrap();
        let after = check_periodic_from_harmonic_solution(
            &Rc,
            &source,
            &solved,
            &load,
            &tones,
            &[1.],
            &controls,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&before).unwrap(),
            serde_json::to_value(&after).unwrap()
        );
        assert_eq!(
            after
                .1
                .iter()
                .map(|o| o.trajectory.states.len() - 1)
                .collect::<Vec<_>>(),
            [512, 1024, 2048]
        );
        assert!(
            after
                .1
                .iter()
                .all(|o| o.trajectory.stage_states.len() + 1 == o.trajectory.states.len())
        );
    }
    #[test]
    fn forwarding_periodic_gate_preserves_early_refusals() {
        let (source, solved, load, mut controls) = fixture();
        let tones = [super::super::Tone {
            mode: vec![1],
            phase_rad: 0.,
        }];
        controls.orbit.base_steps = 1;
        let before =
            super::super::orbit_check(&Rc, &source, &solved, &load, &tones, &[1.], &controls)
                .unwrap_err();
        let after = check_periodic_from_harmonic_solution(
            &Rc,
            &source,
            &solved,
            &load,
            &tones,
            &[1.],
            &controls,
        )
        .unwrap_err();
        assert_eq!(format!("{before:?}"), format!("{after:?}"));
    }
    #[test]
    fn observed_forwarder_keeps_all_three_orbits_exact() {
        let (source, solved, load, controls) = fixture();
        let tones = [super::super::Tone {
            mode: vec![1],
            phase_rad: 0.,
        }];
        let expected = check_periodic_from_harmonic_solution(
            &Rc,
            &source,
            &solved,
            &load,
            &tones,
            &[1.],
            &controls,
        )
        .unwrap();
        let session =
            crate::numerics::diagnostics::DiagnosticSession::new(1, Default::default()).unwrap();
        let observed = check_periodic_from_harmonic_solution_observed(
            HarmonicPeriodicInput {
                model: &Rc,
                source: &source,
                solved: &solved,
                load: &load,
                tones: &tones,
                physical_state_scales: &[1.],
                controls: &controls,
            },
            &session,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(expected).unwrap(),
            serde_json::to_value(observed).unwrap()
        );
        assert!(session.complete());
    }
}
