//! Prospective opt-in numerical policy checks; no foundry/native qualification.
use metaclaw_circuit::{
    DaeModel, Error, JacobianEntries, Result, envelope,
    hb::{
        self, AcceleratedLimits, AcceleratedOptions, Fourier, Lattice, Spectrum, TransformBackend,
    },
};
use num_complex::Complex64 as C;
use std::cell::Cell;

fn limits(maximum: usize) -> AcceleratedLimits {
    AcceleratedLimits::default()
        .with_maximum_order_per_axis(maximum)
        .unwrap()
}
struct RcModel {
    calls: Cell<usize>,
    maximum_hz: f64,
}
impl RcModel {
    fn new() -> Self {
        Self {
            calls: Cell::new(0),
            maximum_hz: 1e6,
        }
    }
}
impl DaeModel for RcModel {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        q[0] = 0.01 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        f[0] = x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 0.01)],
            current: vec![(0, 0, 1.)],
        }))
    }
    fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
        if frequencies
            .iter()
            .any(|f| !f.is_finite() || f.abs() > self.maximum_hz)
        {
            return Err(Error::Unsupported("declared test bandwidth".into()));
        }
        Ok(())
    }
}
fn drive(l: &Lattice, limits: &AcceleratedLimits) -> Spectrum {
    let mut s = Spectrum::zeros_accelerated(1, l, limits).unwrap();
    s.set_accelerated(
        l,
        limits,
        0,
        &[1],
        Fourier {
            re: 0.025,
            im: -0.003,
        },
    )
    .unwrap();
    s
}

#[test]
fn legacy_json_shape_and_default_order_remain_127() {
    let value = serde_json::to_value(AcceleratedLimits::default()).unwrap();
    assert!(value.get("maximum_order_per_axis").is_none());
    assert_eq!(
        value,
        serde_json::json!({"maximum_states":128,"maximum_unknowns":32768,"maximum_modes":1023,"maximum_samples":16384,"maximum_workspace_bytes":268435456})
    );
    let legacy: AcceleratedLimits = serde_json::from_value(value).unwrap();
    assert_eq!(legacy.maximum_order_per_axis, 127);
    for order in [159, 255] {
        assert!(Lattice::new(vec![1.], vec![order], 1).is_err());
        assert!(Lattice::new_accelerated(vec![1.], vec![order], 1, &legacy).is_err());
    }
    assert_eq!(
        serde_json::to_value(limits(255)).unwrap()["maximum_order_per_axis"],
        255
    );
}

#[test]
fn explicit_order_policy_and_all_queries_revalidate_the_current_limit() {
    for invalid in [0, 1024, usize::MAX] {
        assert!(
            AcceleratedLimits::default()
                .with_maximum_order_per_axis(invalid)
                .is_err()
        );
        let invalid = AcceleratedLimits {
            maximum_order_per_axis: invalid,
            ..Default::default()
        };
        assert!(Lattice::new_accelerated(vec![1.], vec![1], 1, &invalid).is_err());
    }
    let admitted = limits(159);
    let l = Lattice::new_accelerated(vec![1.], vec![159], 2, &admitted).unwrap();
    assert!(Lattice::new_accelerated(vec![1.], vec![160], 1, &admitted).is_err());
    assert!(Lattice::new_accelerated(vec![1.], vec![255], 1, &admitted).is_err());
    let mut state = drive(&l, &admitted);
    let lowered = AcceleratedLimits::default();
    assert!(l.modes_accelerated(&lowered).is_err());
    assert!(l.frequencies_accelerated(&lowered).is_err());
    assert!(Spectrum::zeros_accelerated(1, &l, &lowered).is_err());
    assert!(state.get_accelerated(&l, &lowered, 0, &[1]).is_err());
    assert!(
        state
            .set_accelerated(&l, &lowered, 0, &[1], Fourier::default())
            .is_err()
    );
    let model = RcModel::new();
    let options = AcceleratedOptions {
        limits: lowered,
        ..Default::default()
    };
    assert!(hb::solve_accelerated(&model, &l, &state, &options, None).is_err());
    assert!(
        hb::project_accelerated(&model, &l, &state, TransformBackend::Fft, &options.limits)
            .is_err()
    );
    assert_eq!(model.calls.get(), 0);
}

#[test]
fn high_order_signed_modes_dc_and_multiaxis_conjugacy_roundtrip() {
    let policy = limits(255);
    for (frequencies, orders) in [
        (vec![1.], vec![159]),
        (vec![1.], vec![255]),
        (vec![1., 2f64.sqrt()], vec![159, 1]),
    ] {
        let l = Lattice::new_accelerated(frequencies, orders, 1, &policy).unwrap();
        let modes = l.modes_accelerated(&policy).unwrap();
        let f = l.frequencies_accelerated(&policy).unwrap();
        let mut s = Spectrum::zeros_accelerated(1, &l, &policy).unwrap();
        assert!(modes[modes.len() / 2].iter().all(|k| *k == 0));
        assert_eq!(f[f.len() / 2], 0.);
        for (index, k) in modes.iter().enumerate() {
            assert_eq!(
                modes[modes.len() - 1 - index],
                k.iter().map(|v| -v).collect::<Vec<_>>()
            );
            assert_eq!(f[index], -f[f.len() - 1 - index]);
            if k.iter().find(|v| **v != 0).is_some_and(|v| *v > 0) {
                let z = Fourier {
                    re: index as f64 / 10000.,
                    im: -0.001,
                };
                s.set_accelerated(&l, &policy, 0, k, z).unwrap();
                assert_eq!(s.get_accelerated(&l, &policy, 0, k).unwrap(), z);
                let negative = k.iter().map(|v| -v).collect::<Vec<_>>();
                assert_eq!(
                    s.get_accelerated(&l, &policy, 0, &negative).unwrap(),
                    Fourier {
                        re: z.re,
                        im: -z.im
                    }
                );
            }
        }
    }
}

#[test]
fn mode_sample_unknown_overflow_alias_and_angular_guards_are_unchanged() {
    let p = limits(255);
    for (f, k, aft) in [
        (vec![1.], vec![usize::MAX], 1),
        (vec![1.], vec![1], usize::MAX),
        (vec![1., 2f64.sqrt()], vec![159, 159], 1),
        (vec![1., 2f64.sqrt(), 3f64.sqrt()], vec![255, 255, 255], 16),
        (vec![1., 2.], vec![159, 1], 1),
        (vec![1., 1. + f64::EPSILON], vec![159, 1], 1),
        (vec![f64::MAX], vec![159], 1),
        (vec![f64::INFINITY], vec![1], 1),
    ] {
        assert!(Lattice::new_accelerated(f, k, aft, &p).is_err());
    }
    let l = Lattice::new_accelerated(vec![1., 2f64.sqrt()], vec![159, 1], 1, &p).unwrap();
    assert!(Spectrum::zeros_accelerated(usize::MAX, &l, &p).is_err());
    let too_few = AcceleratedLimits {
        maximum_unknowns: 1000,
        ..p.clone()
    };
    assert!(Spectrum::zeros_accelerated(22, &l, &too_few).is_err());
    let samples = AcceleratedLimits {
        maximum_samples: 100,
        ..p.clone()
    };
    assert!(l.modes_accelerated(&samples).is_err());
    assert!(Lattice::new_accelerated(vec![1.], vec![256], 1, &p).is_err());
}

#[test]
fn fft_rc_159_and_255_match_independent_complex_phasors() {
    let p = limits(255);
    for order in [159, 255] {
        let l = Lattice::new_accelerated(vec![1.], vec![order], 2, &p).unwrap();
        let source = drive(&l, &p);
        let report = hb::solve_accelerated(
            &RcModel::new(),
            &l,
            &source,
            &AcceleratedOptions {
                limits: p.clone(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let s = report.solution.expect("analytic RC must converge");
        assert!(report.failure.is_none());
        assert_eq!(s.nonlinear_samples, (2 * order + 1) * 2);
        let expected = C::new(0.025, -0.003) / C::new(1., std::f64::consts::TAU * 0.01);
        for k in -i32::try_from(order).unwrap()..=i32::try_from(order).unwrap() {
            let z = C::from(s.spectrum.get_accelerated(&l, &p, 0, &[k]).unwrap());
            if k.abs() == 1 {
                let e = if k == 1 { expected } else { expected.conj() };
                assert!((z - e).norm() <= 2e-12 + 1e-10 * e.norm());
            } else {
                assert!(z.norm() <= 1e-12, "undriven {k}: {z}");
            }
        }
    }
}

#[test]
fn accelerated_direct_dft_uses_validated_high_order_and_refuses_real_budgets() {
    let p = limits(255);
    let l = Lattice::new_accelerated(vec![1.], vec![159], 1, &p).unwrap();
    let source = drive(&l, &p);
    let solve = |backend| {
        hb::solve_accelerated(
            &RcModel::new(),
            &l,
            &source,
            &AcceleratedOptions {
                limits: p.clone(),
                transform: backend,
                ..Default::default()
            },
            None,
        )
        .unwrap()
        .solution
        .unwrap()
    };
    let direct = solve(TransformBackend::DirectDft);
    let fft = solve(TransformBackend::Fft);
    for (a, b) in direct
        .spectrum
        .coefficients
        .iter()
        .zip(fft.spectrum.coefficients)
    {
        assert!((C::from(*a) - C::from(b)).norm() < 2e-11);
    }
    let model = RcModel::new();
    let tight = AcceleratedLimits {
        maximum_workspace_bytes: 512 * 1024,
        ..p.clone()
    };
    assert!(matches!(
        hb::solve_accelerated(
            &model,
            &l,
            &source,
            &AcceleratedOptions {
                limits: tight,
                transform: TransformBackend::DirectDft,
                ..Default::default()
            },
            None
        ),
        Err(Error::Budget)
    ));
    let large = Lattice::new_accelerated(vec![1.], vec![159], 4, &p).unwrap();
    let s = drive(&large, &p);
    assert!(matches!(
        hb::solve_accelerated(
            &model,
            &large,
            &s,
            &AcceleratedOptions {
                limits: p,
                transform: TransformBackend::DirectDft,
                ..Default::default()
            },
            None
        ),
        Err(Error::Budget)
    ));
    assert_eq!(model.calls.get(), 0);
}

#[test]
fn high_order_frequency_admission_and_accelerated_envelope_share_the_policy() {
    let p = limits(255);
    let l = Lattice::new_accelerated(vec![1.], vec![159], 2, &p).unwrap();
    let s = drive(&l, &p);
    let mut model = RcModel::new();
    model.maximum_hz = 127.;
    let options = AcceleratedOptions {
        limits: p.clone(),
        ..Default::default()
    };
    assert!(hb::solve_accelerated(&model, &l, &s, &options, None).is_err());
    assert_eq!(model.calls.get(), 0);
    model.maximum_hz = 1e6;
    let envelope_options = envelope::AcceleratedOptions {
        harmonic_balance: options,
        ..Default::default()
    };
    let report = envelope::solve_accelerated(
        &model,
        &l,
        &s,
        &[envelope::SourcePoint {
            time_s: 0.1,
            source: s.clone(),
        }],
        &envelope_options,
    )
    .unwrap();
    assert!(report.completed);
    assert_eq!(report.points[0].spectrum.coefficients.len(), 319);
    let drive = envelope::BandlimitedDrive {
        dimension: 1,
        slow_fundamental_hz: 0.01,
        terms: vec![envelope::SlowTerm {
            equation: 0,
            carrier_mode: vec![159],
            slow_order: 1,
            value: Fourier { re: 0.01, im: 0. },
        }],
    };
    assert!(drive.spectrum_at(&l, 0., &p).is_ok());
    assert!(
        drive
            .spectrum_at(&l, 0., &AcceleratedLimits::default())
            .is_err()
    );
}
