use metaclaw_circuit::{
    DaeModel, Result,
    coupling::{Binding, CoupledModel, PassiveStateSpace, TerminalPair},
    envelope,
    hb::{self, Fourier, Lattice, Options, Spectrum},
    network::ScaledModel,
};
use num_complex::Complex64;
use std::{cell::Cell, rc::Rc};

struct Core(Rc<Cell<usize>>);
impl DaeModel for Core {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.0.set(self.0.get() + 1);
        q[0] = 0.2 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.0.set(self.0.get() + 1);
        f[0] = x[0];
        Ok(())
    }
}
fn model(maximum_hz: f64, dc_valid: bool) -> (CoupledModel<Core>, Rc<Cell<usize>>) {
    let calls = Rc::new(Cell::new(0));
    let passive = PassiveStateSpace {
        ports: 1,
        states: 0,
        a: vec![],
        b: vec![],
        c: vec![],
        d: vec![0.1],
        e: vec![0.],
        storage: vec![],
        state_units: vec![],
        minimum_hz: 0.1,
        maximum_hz,
        dc_valid,
    };
    let binding = Binding {
        geometry_id: "coupling-test".into(),
        extraction_id: "sampled-conductance".into(),
        circuit_id: "linear-control".into(),
        port_names: vec!["p".into()],
        reference_planes: vec!["terminal".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let coupled = CoupledModel::new(
        Core(calls.clone()),
        passive,
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        binding,
        &[1.],
    )
    .unwrap();
    (coupled, calls)
}

#[test]
fn higher_harmonics_refuse_despite_a_valid_low_frequency_constructor() {
    let (model, calls) = model(2., true);
    let lattice = Lattice::new(vec![1.], vec![3], 2).unwrap();
    let source = Spectrum::zeros(1, &lattice).unwrap();
    assert!(hb::solve(&model, &lattice, &source, &Options::default(), None).is_err());
    assert!(hb::residual(&model, &lattice, &source, &source).is_err());
    assert!(
        hb::solve_accelerated(
            &model,
            &lattice,
            &source,
            &hb::AcceleratedOptions::default(),
            None
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
}

#[test]
fn dc_and_scaled_wrappers_cannot_bypass_actual_lattice_admission() {
    let (model, calls) = model(2., false);
    let wrapped = ScaledModel {
        model,
        state_scales: vec![1.],
        equation_scales: vec![1.],
    };
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let source = Spectrum::zeros(1, &lattice).unwrap();
    assert!(hb::solve(&wrapped, &lattice, &source, &Options::default(), None).is_err());
    assert!(
        hb::solve_accelerated(
            &wrapped,
            &lattice,
            &source,
            &hb::AcceleratedOptions::default(),
            None
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
}

#[test]
fn finite_band_em_block_refuses_envelope_without_sideband_admission() {
    let (model, calls) = model(1000., true);
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let source = Spectrum::zeros(1, &lattice).unwrap();
    let sequence = [envelope::SourcePoint {
        time_s: 0.1,
        source: source.clone(),
    }];
    assert!(
        envelope::solve(
            &model,
            &lattice,
            &source,
            &sequence,
            &envelope::Options::default()
        )
        .is_err()
    );
    assert!(
        envelope::solve_accelerated(
            &model,
            &lattice,
            &source,
            &sequence,
            &envelope::AcceleratedOptions::default()
        )
        .is_err()
    );
    assert_eq!(calls.get(), 0);
}

#[test]
fn covered_dc_and_harmonics_retain_the_expected_linear_response() {
    let (model, calls) = model(2., true);
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let mut source = Spectrum::zeros(1, &lattice).unwrap();
    source
        .set(&lattice, 0, &[1], Fourier { re: 0.5, im: 0. })
        .unwrap();
    let result = hb::solve(&model, &lattice, &source, &Options::default(), None).unwrap();
    let coefficient = Complex64::from(result.spectrum.get(&lattice, 0, &[1]).unwrap());
    let expected = Complex64::new(0.5, 0.) / Complex64::new(1.1, core::f64::consts::TAU * 0.2);
    assert!((coefficient - expected).norm() < 1e-10);
    assert!(calls.get() > 0);
}
