use std::{cell::Cell, rc::Rc};

use metaclaw_circuit::{DaeModel, Error, Result, coupling::*};
use num_complex::Complex64 as C;

#[derive(Clone, Default)]
struct InnerGate {
    refused: Rc<Cell<bool>>,
    frequency_calls: Rc<Cell<usize>>,
    envelope_calls: Rc<Cell<usize>>,
}
impl DaeModel for InnerGate {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.);
        Ok(())
    }
    fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.);
        Ok(())
    }
    fn admit_frequencies(&self, _: &[f64]) -> Result<()> {
        self.frequency_calls.set(self.frequency_calls.get() + 1);
        self.admit()
    }
    fn admit_envelope_band(&self, _: &[f64], _: &[f64]) -> Result<()> {
        self.envelope_calls.set(self.envelope_calls.get() + 1);
        self.admit()
    }
}
impl InnerGate {
    fn admit(&self) -> Result<()> {
        if self.refused.get() {
            Err(Error::Unsupported("live inner frequency policy".into()))
        } else {
            Ok(())
        }
    }
}

fn block() -> PassiveStateSpace {
    // Actual series R=2ohm, L=1H branch, with z equal to branch current.
    PassiveStateSpace {
        ports: 1,
        states: 1,
        a: vec![-2.],
        b: vec![1.],
        c: vec![1.],
        d: vec![0.],
        e: vec![0.],
        storage: vec![1.],
        state_units: vec!["A".into()],
        minimum_hz: 1.,
        maximum_hz: 10.,
        dc_valid: true,
    }
}
fn terminals() -> Vec<TerminalPair> {
    vec![TerminalPair {
        positive: 0,
        negative: None,
    }]
}
fn binding() -> Binding {
    Binding {
        geometry_id: "series-RL".into(),
        extraction_id: "analytic-R2-L1".into(),
        circuit_id: "grounded-port".into(),
        port_names: vec!["P1".into()],
        reference_planes: vec!["branch-terminal".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    }
}
fn coupled(inner: InnerGate, block: PassiveStateSpace) -> Result<CoupledModel<InnerGate>> {
    CoupledModel::new(inner, block, terminals(), binding(), &[2.])
}

#[test]
fn owned_proof_cannot_be_changed_through_callers_retained_clones() {
    let mut source = block();
    let mut source_terminals = terminals();
    let mut limits = CouplingResourceLimits::default();
    let model = CoupledModel::new_with_limits(
        InnerGate::default(),
        source.clone(),
        source_terminals.clone(),
        binding(),
        &[2.],
        limits,
    )
    .unwrap();
    // The caller's public raw data remains mutable and must be revalidated.
    source.a[0] = 2.;
    source.b[0] = f64::NAN;
    source.minimum_hz = 9.;
    source.maximum_hz = 9.5;
    source.dc_valid = false;
    source_terminals[0].positive = usize::MAX;
    limits.maximum_passive_states = 0;
    assert!(source.admit_frequencies(&[2.]).is_err());
    assert!(limits.validate().is_err());
    assert_eq!(source_terminals[0].positive, usize::MAX);
    assert_eq!(model.resource_limits(), CouplingResourceLimits::default());
    model.admit_frequencies(&[0., 1., 2., 10.]).unwrap();
    // Independent branch equations retain R=2, L=1 and the original terminal.
    let mut q = [0.; 2];
    let mut f = [0.; 2];
    model.charge(&[3., 0.5], &mut q).unwrap();
    model.current(&[3., 0.5], &mut f).unwrap();
    assert_eq!(q, [0., 0.5]);
    assert_eq!(f, [0.5, -2.]);
}

#[test]
fn repeated_frequency_and_envelope_queries_preserve_live_inner_refusal() {
    let gate = InnerGate::default();
    let model = coupled(gate.clone(), block()).unwrap();
    model.admit_frequencies(&[2.]).unwrap();
    model.admit_frequencies(&[2.]).unwrap();
    assert_eq!(gate.frequency_calls.get(), 2);
    model.admit_envelope_band(&[2.], &[0., 1.]).unwrap();
    model.admit_envelope_band(&[2.], &[0., 1.]).unwrap();
    assert_eq!(gate.envelope_calls.get(), 2);

    gate.refused.set(true);
    assert!(model.admit_frequencies(&[2.]).is_err());
    assert_eq!(gate.frequency_calls.get(), 3);
    assert!(model.admit_envelope_band(&[2.], &[0., 1.]).is_err());
    assert_eq!(gate.envelope_calls.get(), 3);
    gate.refused.set(false);
    model.admit_frequencies(&[0., -1., 10.]).unwrap();
    assert_eq!(gate.frequency_calls.get(), 4);
}

#[test]
fn every_query_rejects_invalid_or_uncovered_frequencies_before_inner_admission() {
    let gate = InnerGate::default();
    let model = coupled(gate.clone(), block()).unwrap();
    for frequencies in [
        vec![],
        vec![0.5],
        vec![10.1],
        vec![-10.1],
        vec![f64::NAN],
        vec![f64::INFINITY],
        vec![f64::NEG_INFINITY],
        vec![2., f64::NAN],
    ] {
        assert!(model.admit_frequencies(&frequencies).is_err());
    }
    assert_eq!(gate.frequency_calls.get(), 0);
    for (carriers, offsets) in [
        (vec![], vec![0.]),
        (vec![2.], vec![]),
        (vec![1.], vec![0.5]),
        (vec![2.], vec![f64::NAN]),
        (vec![f64::MAX], vec![f64::MAX]),
    ] {
        assert!(model.admit_envelope_band(&carriers, &offsets).is_err());
    }
    assert_eq!(gate.envelope_calls.get(), 0);
    let mut no_dc = block();
    no_dc.dc_valid = false;
    let no_dc = coupled(gate.clone(), no_dc).unwrap();
    assert!(no_dc.admit_frequencies(&[0.]).is_err());
    assert!(no_dc.admit_envelope_band(&[2.], &[2.]).is_err());
    assert_eq!(gate.frequency_calls.get(), 0);
    assert_eq!(gate.envelope_calls.get(), 0);
}

#[test]
fn raw_admission_keeps_live_kyp_and_default_resource_limits() {
    let mut raw = block();
    {
        let prepared = raw.prepare_admittance().unwrap();
        for f in [0., 1., -2., 10.] {
            let expected = C::new(1., 0.) / C::new(2., std::f64::consts::TAU * f);
            assert!((prepared.admittance(f).unwrap()[0] - expected).norm() < 1e-15);
        }
        for f in [0.5, -10.1, f64::NAN, f64::INFINITY] {
            assert!(prepared.admittance(f).is_err());
        }
    } // The immutable borrow ends before the caller can mutate the raw model.
    raw.a[0] = 2.;
    assert!(raw.admit_frequencies(&[2.]).is_err());
    assert!(raw.prepare_admittance().is_err());
    assert!(coupled(InnerGate::default(), raw).is_err());
    let mut raw = block();
    raw.c[0] = 2.; // Stable A alone does not establish the cross-KYP inequality.
    assert!(coupled(InnerGate::default(), raw).is_err());

    let mut oversized = block();
    oversized.states = 129;
    // Budget refusal must occur before any shape/KYP work on this raw input.
    assert!(matches!(
        oversized.admit_frequencies(&[2.]),
        Err(Error::Budget)
    ));
    assert!(matches!(
        coupled(InnerGate::default(), oversized),
        Err(Error::Budget)
    ));
}
