use metaclaw_circuit::{DaeModel, Error, Result, adaptive_hb, hb};
struct Cubic;
impl DaeModel for Cubic {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q[0] = 0.1 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + x[0].powi(3);
        Ok(())
    }
}
fn options() -> adaptive_hb::Options {
    adaptive_hb::Options {
        solver: hb::Options::default(),
        initial_orders: vec![1],
        maximum_orders: vec![31],
        initial_oversample: 1,
        maximum_oversample: 8,
        aft_relative_tolerance: 1e-7,
        harmonic_relative_tolerance: 1e-5,
        consecutive_confirmations: 2,
        maximum_solves: 32,
    }
}
fn source() -> (hb::Lattice, hb::Spectrum) {
    let lattice = hb::Lattice::new(vec![1.], vec![1], 1).unwrap();
    let mut source = hb::Spectrum::zeros(1, &lattice).unwrap();
    source
        .set(&lattice, 0, &[1], hb::Fourier { re: 0.2, im: 0. })
        .unwrap();
    (lattice, source)
}
#[test]
fn aft_and_order_refinement_are_separate_and_new_harmonics_are_solved() {
    let (lattice, source) = source();
    let result = adaptive_hb::solve(&Cubic, &lattice, &source, &options()).unwrap();
    assert!(result.completed && result.indicators_converged);
    assert!(!result.global_or_physical_error_bound_established);
    assert!(result.trace.iter().any(|r| r.aft_indicator.is_some()));
    assert!(
        result
            .trace
            .iter()
            .filter(|r| r.harmonic_indicator.is_some())
            .all(|r| r.aft_qualified)
    );
    let accepted_lattice = result.accepted_lattice.as_ref().unwrap();
    let accepted = result.accepted_spectrum.as_ref().unwrap();
    assert!(
        accepted
            .get(accepted_lattice, 0, &[3])
            .unwrap()
            .re
            .hypot(accepted.get(accepted_lattice, 0, &[3]).unwrap().im)
            > 1e-6
    );
    let reference_lattice = hb::Lattice::new(vec![1.], vec![15], 8).unwrap();
    let drive = adaptive_hb::embed(&lattice, &source, &reference_lattice).unwrap();
    let reference = hb::solve(
        &Cubic,
        &reference_lattice,
        &drive,
        &hb::Options::default(),
        None,
    )
    .unwrap();
    let error = hb::refinement_error(
        accepted_lattice,
        accepted,
        &reference_lattice,
        &reference.spectrum,
    )
    .unwrap();
    assert!(error < 2e-5, "adaptive vs fixed harmonic reference {error}");
    eprintln!(
        "Adaptive HB solves={}; fixed-reference relative waveform error={error:.12e}",
        result.trace.len()
    );
}
#[test]
fn caps_return_partial_trace_without_refined_solution_and_frequency_admission_is_fresh() {
    let (lattice, source) = source();
    let mut controls = options();
    controls.maximum_orders = vec![15];
    let failure = adaptive_hb::solve(&Cubic, &lattice, &source, &controls).unwrap_err();
    assert!(matches!(failure.error, Error::NonConverged { .. }));
    assert_eq!(failure.partial.trace.last().unwrap().lattice.orders, [15]);
    assert!(failure.partial.accepted_spectrum.is_none());
    assert!(!failure.partial.indicators_converged);
    let mut controls = options();
    controls.maximum_solves = 1;
    let failure = adaptive_hb::solve(&Cubic, &lattice, &source, &controls).unwrap_err();
    assert!(matches!(failure.error, Error::Budget));
    assert_eq!(failure.partial.trace.len(), 1);
    assert!(failure.partial.accepted_spectrum.is_none());
    assert!(!failure.partial.indicators_converged);
    struct BandLimited;
    impl DaeModel for BandLimited {
        fn dimension(&self) -> usize {
            1
        }
        fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
            Cubic.charge(x, q)
        }
        fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
            Cubic.current(x, f)
        }
        fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
            if frequencies.iter().any(|f| f.abs() > 1.) {
                Err(Error::Unsupported("explicit harmonic band".into()))
            } else {
                Ok(())
            }
        }
    }
    let failure = adaptive_hb::solve(&BandLimited, &lattice, &source, &options()).unwrap_err();
    assert!(matches!(failure.error, Error::Unsupported(_)));
    assert!(!failure.partial.trace.is_empty());
    assert!(failure.partial.accepted_spectrum.is_none());
}
