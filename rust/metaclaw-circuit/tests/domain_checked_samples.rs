//! A failed domain check reports the observed prefix, not the unvisited grid.
use metaclaw_circuit::{
    DaeModel, Error, OperatingLimit, Result,
    characterization::{check_operating_domain, refinement::RefinedSolution},
    hb::{AcceleratedLimits, Fourier, Lattice, Spectrum},
};
use std::cell::RefCell;

struct VoltageDomain {
    minimum_v: f64,
    maximum_v: f64,
    observed: RefCell<Vec<f64>>,
}
impl DaeModel for VoltageDomain {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, _: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.;
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        Ok(())
    }
    fn operating_limits(&self, x: &[f64], _: &[f64]) -> Result<Vec<OperatingLimit>> {
        self.observed.borrow_mut().push(x[0]);
        Ok(vec![OperatingLimit {
            device_id: "voltage-domain-reference".into(),
            within_model_domain: x[0] >= self.minimum_v && x[0] <= self.maximum_v,
            observations: serde_json::json!({"voltage_v":x[0]}),
        }])
    }
}

fn sinusoid() -> (RefinedSolution, AcceleratedLimits) {
    let limits = AcceleratedLimits::default();
    let lattice = Lattice::new_accelerated(vec![1.], vec![3], 2, &limits).unwrap();
    let mut spectrum = Spectrum::zeros_accelerated(1, &lattice, &limits).unwrap();
    spectrum
        .set_accelerated(&lattice, &limits, 0, &[0], Fourier { re: 0.1, im: 0. })
        .unwrap();
    spectrum
        .set_accelerated(&lattice, &limits, 0, &[1], Fourier { re: 0.025, im: 0. })
        .unwrap();
    // Analytic input x(theta)=.1+.05*cos(theta); this fixture claims no HB solve.
    (
        RefinedSolution {
            continuation_history: Vec::new(),
            base_lattice: None,
            lattice,
            spectrum,
            low_order_aft_indicator: 0.,
            high_order_aft_indicator: 0.,
            harmonic_indicator: 0.,
            reports: vec![],
        },
        limits,
    )
}

#[test]
fn rejected_waveform_counts_only_states_actually_evaluated() {
    let (waveform, limits) = sinusoid();
    // Fourteen phases: the maximum is at0 and the first value below.052 is at7.
    for (minimum, maximum, first_bad) in [(0., 0.149, 0usize), (0.052, 1., 7)] {
        let model = VoltageDomain {
            minimum_v: minimum,
            maximum_v: maximum,
            observed: RefCell::new(vec![]),
        };
        let Error::AnalysisFailure { receipt, .. } =
            check_operating_domain(&model, &waveform, &limits, true).unwrap_err()
        else {
            panic!("Expected the actual domain refusal");
        };
        assert_eq!(model.observed.borrow().len(), first_bad + 1);
        assert_eq!(receipt["aft_sample"], first_bad);
        assert_eq!(receipt["checked_samples"], first_bad + 1);
        assert_eq!(receipt["planned_samples"], 14);
        assert_eq!(receipt["sample_count_basis"], "evaluated_AFT_state_prefix");
    }
    let model = VoltageDomain {
        minimum_v: 0.04,
        maximum_v: 0.16,
        observed: RefCell::new(vec![]),
    };
    let accepted = check_operating_domain(&model, &waveform, &limits, true).unwrap();
    assert_eq!(model.observed.borrow().len(), 14);
    assert_eq!(accepted.samples, 14);
}
