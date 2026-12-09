//! Frozen cubic continuation fixture; every final refinement gate is unchanged.
use metaclaw_circuit::{characterization::refinement, hb, *};
use std::cell::Cell;
struct Cubic {
    calls: Cell<usize>,
    maximum: f64,
}
impl DaeModel for Cubic {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], q: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        q[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        f[0] = x[0] + 0.1 * x[0].powi(3);
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![],
            current: vec![(0, 0, 1. + 0.3 * x[0] * x[0])],
        }))
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        if f.iter().any(|f| !f.is_finite() || f.abs() > self.maximum) {
            return Err(Error::Unsupported("prospective finite fixture band".into()));
        }
        Ok(())
    }
}
fn input() -> (hb::Lattice, hb::Spectrum, hb::AcceleratedOptions) {
    let o = hb::AcceleratedOptions::default();
    let l = hb::Lattice::new_accelerated(vec![1.], vec![1], 4, &o.limits).unwrap();
    let mut s = hb::Spectrum::zeros_accelerated(1, &l, &o.limits).unwrap();
    for k in [-1, 1] {
        s.set_accelerated(&l, &o.limits, 0, &[k], hb::Fourier { re: 0.25, im: 0. })
            .unwrap();
    }
    (l, s, o)
}
#[test]
fn earlier_refused_pairs_are_only_initial_guesses_and_final_four_solutions_pass() {
    let m = Cubic {
        calls: Cell::new(0),
        maximum: 100.,
    };
    let (l, s, o) = input();
    let r = refinement::refine_ladder(
        &m,
        &l,
        &s,
        &o,
        None,
        &[vec![3], vec![7], vec![15]],
        [1e-6, 1e-6],
    )
    .unwrap();
    assert!(!r.continuation_history.is_empty());
    assert_eq!(r.reports.len(), 4);
    assert!(
        r.low_order_aft_indicator <= 1e-6
            && r.high_order_aft_indicator <= 1e-6
            && r.harmonic_indicator <= 1e-6
    );
    for h in r.continuation_history {
        assert_eq!(h["used_as_initial_guess_only"], true);
        assert_eq!(h["qualified"], false);
        assert_eq!(
            h["refinement_refusal"]["reports"].as_array().unwrap().len(),
            4
        );
    }
}
#[test]
fn whole_ladder_band_resources_and_order_are_checked_before_any_device_evaluation() {
    let m = Cubic {
        calls: Cell::new(0),
        maximum: 10.,
    };
    let (l, s, o) = input();
    for ladder in [
        vec![vec![3], vec![15]],
        vec![vec![3], vec![2]],
        vec![vec![3, 7]],
        vec![],
    ] {
        assert!(refinement::refine_ladder(&m, &l, &s, &o, None, &ladder, [1e-6, 1e-6]).is_err());
        assert_eq!(m.calls.get(), 0);
    }
}
#[test]
fn final_failed_gate_is_preserved_and_is_never_returned_as_an_accepted_solution() {
    let m = Cubic {
        calls: Cell::new(0),
        maximum: 100.,
    };
    let (l, s, o) = input();
    let e = refinement::refine_ladder(&m, &l, &s, &o, None, &[vec![3]], [1e-6, 1e-6]).unwrap_err();
    let Error::AnalysisFailure { stage, receipt } = e else {
        panic!()
    };
    assert_eq!(stage, "independent AFT/order refinement gate failed");
    assert!(receipt["harmonic_indicator"].as_f64().unwrap() > 1e-6);
    assert_eq!(receipt["reports"].as_array().unwrap().len(), 4);
}
