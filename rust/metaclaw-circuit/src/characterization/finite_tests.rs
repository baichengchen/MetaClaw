//! Manufactured high harmonic; an oversampled audit cannot repair time error.
use super::*;
struct Filter;
impl DaeModel for Filter {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.2 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        Ok(Some(crate::JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 0.2)],
            current: vec![(0, 0, 1.)],
        }))
    }
    fn admit_periodic_reference(
        &self,
        c: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        c.validate()?;
        Ok(Some(crate::PeriodicReferenceAdmission::finite(
            c,
            vec![crate::PeriodicModelContract {
                model_identity: "manufactured RC filter".into(),
                thermal_profile: "isothermal source-unit".into(),
                numerical_region: serde_json::json!({"source_unit":true}),
                maximum_admitted_frequency_hz: 100.,
                parameter_binding: Some(serde_json::json!({"C":0.2,"G":1.})),
            }],
        )?))
    }
}
#[test]
fn actual_underresolved_coarse_filter_hits_original_time_refinement_refusal() {
    let limits = hb::AcceleratedLimits::default();
    let lattice = hb::Lattice::new_accelerated(vec![1.], vec![63], 2, &limits).unwrap();
    let mut source = hb::Spectrum::zeros_accelerated(1, &lattice, &limits).unwrap();
    let mut spectrum = source.clone();
    for h in [-40, 40] {
        let c = Complex64::new(0.5, 0.);
        source
            .set_accelerated(&lattice, &limits, 0, &[h], c.into())
            .unwrap();
        spectrum
            .set_accelerated(
                &lattice,
                &limits,
                0,
                &[h],
                (c / Complex64::new(1., std::f64::consts::TAU * h as f64 * 0.2)).into(),
            )
            .unwrap();
    }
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
    let mut c = super::saturation_tests::controls();
    c.orbit.base_steps = 64;
    c.orbit.time.method = periodic::IntegrationMethod::TrBdf2;
    c.orbit.period_s = 1.;
    c.orbit.finite_spectral_reference =
        Some(Box::new(crate::periodic_spectral::FiniteSpectralControls {
            reported_modes: vec![vec![1]],
            maximum_audit_samples: 65536,
            maximum_audit_workspace_bytes: 512 * 1024 * 1024,
        }));
    c.orbit.full_state_refinement_tolerance = 1e-3;
    c.orbit.output_waveform_tolerance = 1e-3;
    let load = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    let e = orbit_check(
        &Filter,
        &source,
        &solved,
        &load,
        &[Tone {
            mode: vec![1],
            phase_rad: 0.,
        }],
        &[1.],
        &c,
    )
    .unwrap_err();
    let Error::NonConverged { stage, residual } = e else {
        panic!("unexpected {e:?}")
    };
    assert_eq!(stage, "two successive PSS time-grid refinements");
    assert!(residual > 1e-3);
}
