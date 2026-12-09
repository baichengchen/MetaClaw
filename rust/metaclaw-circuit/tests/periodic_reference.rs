//! Sampled numerical-reference admission. No physical BFQ circuit is solved.
use metaclaw_circuit::{
    network::ScaledModel,
    periodic::{self, IntegrationMethod, ShootingOptions, TimeOptions},
    *,
};
use std::cell::{Cell, RefCell};
const TAU_S: f64 = 1e-7;
struct LimitedRc {
    calls: Cell<usize>,
    derivatives: Cell<usize>,
    contexts: RefCell<Vec<PeriodicReferenceContext>>,
    limit: f64,
}
impl LimitedRc {
    fn new(limit: f64) -> Self {
        Self {
            calls: Cell::new(0),
            derivatives: Cell::new(0),
            contexts: RefCell::new(Vec::new()),
            limit,
        }
    }
    fn reset(&self) {
        self.calls.set(0);
        self.derivatives.set(0);
    }
}
impl DaeModel for LimitedRc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        out[0] = TAU_S * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        out[0] = x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        self.derivatives.set(self.derivatives.get() + 1);
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, TAU_S)],
            current: vec![(0, 0, 1.)],
        }))
    }
    fn admit_time_domain(&self) -> Result<()> {
        Err(Error::Unsupported(
            "unrestricted transient is outside this finite reference fixture".into(),
        ))
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        finite(f)?;
        if f.iter().any(|f| f.abs() > self.limit) {
            return Err(Error::Unsupported("finite reference frequency".into()));
        }
        Ok(())
    }
    fn admit_periodic_reference(
        &self,
        c: &PeriodicReferenceContext,
    ) -> Result<Option<PeriodicReferenceAdmission>> {
        c.validate()?;
        if !matches!(
            c.method,
            IntegrationMethod::TrBdf2 | IntegrationMethod::ConstrainedTrBdf2
        ) {
            return Err(Error::Unsupported(
                "explicit TR-BDF2 method required by this fixture".into(),
            ));
        }
        self.admit_frequencies(&[
            -c.maximum_represented_frequency_hz()?,
            c.maximum_represented_frequency_hz()?,
        ])?;
        self.contexts.borrow_mut().push(c.clone());
        Ok(Some(PeriodicReferenceAdmission::finite(
            c,
            vec![PeriodicModelContract {
                model_identity: "frozen finite RC source-unit fixture".into(),
                thermal_profile: "isothermal fixture".into(),
                numerical_region: serde_json::json!({"tau_s":TAU_S,"provenance":"PERIODIC_REFERENCE_PLAN.json; manufactured source-unit only"}),
                maximum_admitted_frequency_hz: self.limit,
                parameter_binding: None,
            }],
        )?))
    }
}
fn options() -> ShootingOptions {
    let mut o = ShootingOptions::with_scales(vec![1.]);
    o.time = TimeOptions {
        method: IntegrationMethod::TrBdf2,
        newton: numerics::NewtonOptions {
            absolute_tolerance: 1e-11,
            relative_tolerance: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    o.newton = o.time.newton.clone();
    o.closure_tolerance = 1e-9;
    o.continuation_tolerance = 1e-9;
    o
}
fn context(period: f64, steps: usize) -> PeriodicReferenceContext {
    PeriodicReferenceContext {
        start_time_s: 0.,
        period_s: period,
        steps,
        method: IntegrationMethod::TrBdf2,
        purpose: PeriodicPurpose::DrivenShooting,
        physical_spectral: None,
    }
}
#[test]
fn driven_pss_variational_and_floquet_have_real_context_and_match_analytic_rc() {
    let m = LimitedRc::new(6e9);
    let period = 1e-6;
    let steps = 4096;
    let o = options();
    let source = |t: f64, out: &mut [f64]| {
        out[0] = (std::f64::consts::TAU * t / period).cos();
        Ok(())
    };
    let orbit = periodic::driven_pss(&m, &source, &[0.], period, steps, &o).unwrap();
    let admission = orbit.trajectory.periodic_reference.as_ref().unwrap();
    assert_eq!(admission.context, context(period, steps));
    assert_eq!(admission.maximum_represented_frequency_hz, 4.096e9);
    assert!(
        admission.sampled_numerical_reference_only
            && !admission.continuous_spectral_tail_proved
            && !admission.physical_qualified
    );
    let w_tau = std::f64::consts::TAU * TAU_S / period;
    let peak = 1. / (1. + w_tau * w_tau).sqrt();
    let mut error = 0f64;
    for (i, x) in orbit.trajectory.states.iter().enumerate() {
        let phase = std::f64::consts::TAU * i as f64 / steps as f64;
        let exact = (phase.cos() + w_tau * phase.sin()) / (1. + w_tau * w_tau);
        error = error.max((x[0] - exact).abs() / peak);
    }
    assert!(error < 1e-6, "analytic waveform relative error{error}");
    let floquet = periodic::floquet(&m, &orbit, &o.time).unwrap();
    let exact = (-period / TAU_S).exp();
    assert!((floquet.maximum_multiplier_magnitude - exact).abs() / exact < 1e-5);
    assert!(
        m.contexts
            .borrow()
            .iter()
            .any(|c| c.purpose == PeriodicPurpose::Variational)
    );
    assert!(
        m.contexts
            .borrow()
            .iter()
            .any(|c| c.purpose == PeriodicPurpose::Floquet)
    );
    assert!(
        m.contexts
            .borrow()
            .iter()
            .any(|c| c.purpose == PeriodicPurpose::DrivenContinuation && c.start_time_s == period)
    );
    let json = serde_json::to_value(&orbit).unwrap();
    let decoded: periodic::PeriodicOrbit = serde_json::from_value(json).unwrap();
    periodic::validate_periodic_orbit(&m, &decoded, &o.time).unwrap();
    for change in 0..5 {
        let mut bad = orbit.clone();
        let saved = bad.trajectory.periodic_reference.as_mut().unwrap();
        match change {
            0 => saved.context.steps += 1,
            1 => saved.context.period_s *= 2.,
            2 => saved.context.method = IntegrationMethod::BackwardEuler,
            3 => saved.model_contracts[0].maximum_admitted_frequency_hz = 5e9,
            _ => saved.context.purpose = PeriodicPurpose::Floquet,
        }
        m.reset();
        assert!(periodic::floquet(&m, &bad, &o.time).is_err());
        assert_eq!(m.calls.get(), 0);
        assert_eq!(m.derivatives.get(), 0);
    }
    m.reset();
    assert!(periodic::transient(&m, &source, &[0.], 0., period, steps, &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
}
#[test]
fn overband_finest_grid_invalid_stale_and_wrong_purpose_refuse_before_qf() {
    let m = LimitedRc::new(6e9);
    let o = options();
    let source = |_: f64, out: &mut [f64]| {
        out[0] = 0.;
        Ok(())
    };
    for steps in [512, 1024, 2048] {
        m.admit_periodic_reference(&context(0.5e-6, steps)).unwrap();
    }
    for c in [
        context(0.5e-6, 4096),
        context(f64::NAN, 4),
        context(0., 4),
        context(f64::MIN_POSITIVE, 4096),
        context(1e-6, usize::MAX),
    ] {
        m.reset();
        assert!(periodic::driven_pss(&m, &source, &[0.], c.period_s, c.steps, &o).is_err());
        assert_eq!(m.calls.get(), 0);
        assert_eq!(m.derivatives.get(), 0);
    }
    let c = context(1e-6, 64);
    assert!(c.validate_actual(0., 1e-6, 128, o.time.method).is_err());
    let mut wrong = o.clone();
    wrong.time.method = IntegrationMethod::BackwardEuler;
    assert!(periodic::driven_pss(&m, &source, &[0.], 1e-6, 64, &wrong).is_err());
    assert_eq!(m.calls.get(), 0);
    let nonperiodic = |t: f64, out: &mut [f64]| {
        out[0] = t;
        Ok(())
    };
    assert!(periodic::driven_pss(&m, &nonperiodic, &[0.], 1e-6, 64, &o).is_err());
    assert_eq!(m.calls.get(), 0);
}

#[test]
fn scaled_and_actual_passive_termination_forward_the_same_typed_contract() {
    use characterization::{Branch, Port, Termination, terminations::TerminatedModel};
    let scaled = ScaledModel {
        model: LimitedRc::new(6e9),
        state_scales: vec![0.25],
        equation_scales: vec![0.1],
    };
    let c = context(1e-6, 512);
    let expected = scaled.model.admit_periodic_reference(&c).unwrap();
    assert_eq!(scaled.admit_periodic_reference(&c).unwrap(), expected);
    let source = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    let load = Termination {
        port: source.port.clone(),
        branches: vec![Branch::Resistor { ohms: 68. }],
    };
    let terminated = TerminatedModel {
        circuit: &scaled,
        source: &source,
        load: &load,
    };
    assert_eq!(terminated.admit_periodic_reference(&c).unwrap(), expected);
    assert_eq!(scaled.model.calls.get(), 0);
}
#[test]
fn legacy_models_emit_no_new_json_and_standard_bfq_requires_a_real_region() {
    use devices::vbic::{IhpRecipe, standard::*};
    use network::{Element, Network};
    let p = IhpRecipe::default().resolve().unwrap();
    let n = Network {
        node_count: 4,
        elements: vec![Element::Vbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(p),
            ambient_temperature_k: 300.15,
        }],
    };
    let before = serde_json::to_value(&n).unwrap();
    assert!(
        n.admit_periodic_reference(&context(0.5e-6, 2048))
            .unwrap()
            .is_none()
    );
    assert_eq!(before, serde_json::to_value(&n).unwrap());
    let mut p = StandardVbicParameters::bfq790_2015(ThermalProfile::Isothermal);
    assert!(p.admit_periodic_reference(&context(0.5e-6, 2048)).is_err());
    p.numerical_region = Some(ProspectiveNumericalRegion {
        name: "source-unit only finite region".into(),
        provenance: "PERIODIC_REFERENCE_PLAN; not a transistor campaign".into(),
        external_vbe_v: [-1., 1.],
        external_vce_v: [-1., 2.],
        junction_temperature_k: [290., 310.],
        signed_total_collector_current_a: [-0.5, 0.5],
        maximum_frequency_hz: 6e9,
    });
    assert!(
        p.admit_periodic_reference(&context(0.5e-6, 2048))
            .unwrap()
            .is_some()
    );
    assert!(p.admit_periodic_reference(&context(0.5e-6, 4096)).is_err());
    let legacy = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 1.,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: TAU_S,
            },
        ],
    };
    let source = |_: f64, out: &mut [f64]| {
        out[0] = 0.;
        Ok(())
    };
    let trajectory =
        periodic::transient(&legacy, &source, &[0.], 0., 1e-6, 4, &options().time).unwrap();
    assert!(
        !serde_json::to_value(trajectory)
            .unwrap()
            .as_object()
            .unwrap()
            .contains_key("periodic_reference")
    );
}

#[test]
fn initial_constrained_stage_binds_actual_parent_grid_without_transient_admission() {
    let m = LimitedRc::new(6e9);
    let options = TimeOptions {
        method: IntegrationMethod::ConstrainedTrBdf2,
        charge_rank: Some(1),
        charge_row_basis: vec![vec![1.]],
        ..options().time
    };
    let source = |_: f64, out: &mut [f64]| {
        out[0] = 1.;
        Ok(())
    };
    let mut shooting = ShootingOptions::with_scales(vec![1.]);
    shooting.time = options.clone();
    shooting.newton = options.newton.clone();
    let trajectory = periodic::driven_pss(&m, &source, &[1.], 1e-6, 64, &shooting)
        .unwrap()
        .trajectory;
    assert_eq!(trajectory.stage_states.len(), 64);
    assert!(trajectory.states.iter().all(|x| (x[0] - 1.).abs() < 1e-11));
    assert!(m.contexts.borrow().iter().any(|c| c.purpose
        == PeriodicPurpose::InitialConstrainedTrBdf2Stage
        && c.steps == 64
        && c.period_s == 1e-6
        && c.method == IntegrationMethod::ConstrainedTrBdf2));
    assert_eq!(
        trajectory.periodic_reference.unwrap().actual_stage_fraction,
        options.method.stage_fraction()
    );
}
