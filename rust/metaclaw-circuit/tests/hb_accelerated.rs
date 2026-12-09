use metaclaw_circuit::{
    DaeModel, JacobianEntries, Result,
    hb::{
        self, AcceleratedLimits, AcceleratedOptions, Fourier, Lattice, Options, Spectrum,
        TransformBackend,
    },
    network::{Element, Network},
};
use num_complex::Complex64;
use std::time::Instant;

struct Chain {
    n: usize,
    nonlinear: f64,
    analytic: bool,
}
impl DaeModel for Chain {
    fn dimension(&self) -> usize {
        self.n
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        for i in 0..self.n {
            q[i] = 0.01 * x[i] + 0.002 * self.nonlinear * x[i].powi(3);
        }
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        for i in 0..self.n {
            f[i] = x[i] + self.nonlinear * x[i].powi(3);
            if i > 0 {
                f[i] += 0.2 * (x[i] - x[i - 1]);
            }
            if i + 1 < self.n {
                f[i] += 0.2 * (x[i] - x[i + 1]);
            }
        }
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        if !self.analytic {
            return Ok(None);
        }
        let mut q = Vec::new();
        let mut f = Vec::new();
        for (i, &xi) in x.iter().enumerate().take(self.n) {
            q.push((i, i, 0.01 + 0.006 * self.nonlinear * xi * xi));
            f.push((i, i, 1. + 3. * self.nonlinear * x[i] * x[i]));
            if i > 0 {
                f.push((i, i, 0.2));
                f.push((i, i - 1, -0.2));
            }
            if i + 1 < self.n {
                f.push((i, i, 0.2));
                f.push((i, i + 1, -0.2));
            }
        }
        Ok(Some(JacobianEntries {
            dimension: self.n,
            charge: q,
            current: f,
        }))
    }
}
fn source(n: usize, l: &Lattice, limits: &AcceleratedLimits) -> Spectrum {
    let mut s = Spectrum::zeros_accelerated(n, l, limits).unwrap();
    let dimensions = l.orders.len();
    let dc = vec![0; dimensions];
    let mut mode = dc.clone();
    mode[0] = 1;
    for i in 0..n {
        s.set_accelerated(l, limits, i, &dc, Fourier { re: 0.025, im: 0. })
            .unwrap();
        s.set_accelerated(
            l,
            limits,
            i,
            &mode,
            Fourier {
                re: 0.025 + 0.005 * (i % 3) as f64,
                im: -0.002,
            },
        )
        .unwrap();
        if dimensions > 1 {
            let mut other = dc.clone();
            other[1] = 1;
            s.set_accelerated(
                l,
                limits,
                i,
                &other,
                Fourier {
                    re: 0.018,
                    im: 0.003,
                },
            )
            .unwrap();
        }
    }
    s
}
fn maximum_difference(a: &Spectrum, b: &Spectrum) -> f64 {
    a.coefficients
        .iter()
        .zip(&b.coefficients)
        .map(|(a, b)| Complex64::new(a.re - b.re, a.im - b.im).norm())
        .fold(0., f64::max)
}

#[test]
fn multidimensional_fft_matches_direct_nonlinear_charge_and_current_projection() {
    let limits = AcceleratedLimits::default();
    let model = Chain {
        n: 2,
        nonlinear: 0.8,
        analytic: true,
    };
    for (frequencies, orders, oversample) in [
        (vec![1.], vec![15], 4),
        (vec![1., 2f64.sqrt()], vec![2, 3], 2),
        (vec![1., 2f64.sqrt(), 3f64.sqrt()], vec![1, 1, 1], 3),
    ] {
        let l = Lattice::new(frequencies, orders, oversample).unwrap();
        let mut state = source(2, &l, &limits);
        let modes = l.modes().unwrap();
        for mode in modes
            .iter()
            .filter(|k| k.iter().find(|v| **v != 0).is_some_and(|v| *v > 0))
        {
            for s in 0..2 {
                let k: i32 = mode.iter().map(|v| v.abs()).sum();
                state
                    .set(
                        &l,
                        s,
                        mode,
                        Fourier {
                            re: 0.01 / (1. + f64::from(k)),
                            im: 0.002 / (1. + f64::from(k)),
                        },
                    )
                    .unwrap();
            }
        }
        let (aq, af) =
            hb::project_accelerated(&model, &l, &state, TransformBackend::DirectDft, &limits)
                .unwrap();
        let (bq, bf) =
            hb::project_accelerated(&model, &l, &state, TransformBackend::Fft, &limits).unwrap();
        assert!(maximum_difference(&aq, &bq) < 1e-12);
        assert!(maximum_difference(&af, &bf) < 1e-12);
    }
}

#[test]
fn fft_krylov_matches_frozen_dense_newton_for_rc_cubic_charge_and_diode() {
    let limits = AcceleratedLimits::default();
    let l = Lattice::new(vec![3., 3. * 2f64.sqrt()], vec![2, 2], 2).unwrap();
    for nonlinear in [0., 0.8] {
        let model = Chain {
            n: 3,
            nonlinear,
            analytic: true,
        };
        let s = source(3, &l, &limits);
        let dense = hb::solve(&model, &l, &s, &Options::default(), None).unwrap();
        let fast =
            hb::solve_accelerated(&model, &l, &s, &AcceleratedOptions::default(), None).unwrap();
        let solved = fast
            .solution
            .as_ref()
            .unwrap_or_else(|| panic!("{:?}", fast.failure));
        assert!(maximum_difference(&dense.spectrum, &solved.spectrum) < 2e-8);
        assert!(solved.residual_norm < 1e-9);
        assert_eq!(
            fast.statistics.finite_difference_jacobian_vector_products,
            0
        );
        assert!(fast.statistics.analytic_linearizations > 0);
    }
    let diode = Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms: 1.,
            },
            Element::Diode {
                positive: Some(0),
                negative: None,
                saturation_a: 1e-6,
                ideality: 1.,
                temperature_k: 300.,
                junction_farads: 0.01,
                transit_s: 0.002,
                admitted_voltage_v: [-0.2, 0.3],
            },
        ],
    };
    let s = source(1, &l, &limits);
    let dense = hb::solve(&diode, &l, &s, &Options::default(), None).unwrap();
    let fast = hb::solve_accelerated(&diode, &l, &s, &AcceleratedOptions::default(), None).unwrap();
    let solved = fast
        .solution
        .as_ref()
        .unwrap_or_else(|| panic!("{:?}", fast.failure));
    assert!(maximum_difference(&dense.spectrum, &solved.spectrum) < 2e-8);
}

#[test]
fn fallback_jvp_is_directional_only_and_failures_keep_actual_work() {
    let l = Lattice::new(vec![3.], vec![3], 2).unwrap();
    let model = Chain {
        n: 2,
        nonlinear: 0.8,
        analytic: false,
    };
    let s = source(2, &l, &AcceleratedLimits::default());
    let report =
        hb::solve_accelerated(&model, &l, &s, &AcceleratedOptions::default(), None).unwrap();
    assert!(report.solution.is_some(), "{:?}", report.failure);
    assert!(report.statistics.finite_difference_jacobian_vector_products > 0);
    let options = AcceleratedOptions {
        newton: metaclaw_circuit::numerics::NewtonOptions {
            max_iterations: 1,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut larger = s.clone();
    for c in &mut larger.coefficients {
        c.re *= 20.;
        c.im *= 20.;
    }
    let failed = hb::solve_accelerated(&model, &l, &larger, &options, None).unwrap();
    assert!(failed.solution.is_none());
    assert!(failed.failure.is_some());
    assert!(failed.statistics.charge_evaluations > 0);
    assert!(failed.statistics.jacobian_vector_products > 0);
}

#[test]
fn explicit_larger_domain_does_not_relax_default_admission() {
    let limits = AcceleratedLimits::default();
    let l = Lattice::new(vec![3.], vec![3], 2).unwrap();
    assert!(Spectrum::zeros(64, &l).is_err());
    let s = source(64, &l, &limits);
    let model = Chain {
        n: 64,
        nonlinear: 0.1,
        analytic: true,
    };
    let result =
        hb::solve_accelerated(&model, &l, &s, &AcceleratedOptions::default(), None).unwrap();
    assert!(result.solution.is_some(), "{:?}", result.failure);
    assert!(result.statistics.admitted_workspace_bytes < limits.maximum_workspace_bytes);
    assert!(Lattice::new(vec![1., 2f64.sqrt()], vec![8, 8], 2).is_err());
    let big = Lattice::new_accelerated(vec![1., 2f64.sqrt()], vec![8, 8], 2, &limits).unwrap();
    let s = source(1, &big, &limits);
    let result = hb::solve_accelerated(
        &Chain {
            n: 1,
            nonlinear: 0.,
            analytic: true,
        },
        &big,
        &s,
        &AcceleratedOptions::default(),
        None,
    )
    .unwrap();
    assert!(result.solution.is_some(), "{:?}", result.failure);
    let low = AcceleratedOptions {
        limits: AcceleratedLimits {
            maximum_workspace_bytes: 128,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(hb::solve_accelerated(&model, &l, &source(64, &l, &limits), &low, None).is_err());
}

#[test]
fn fft_retains_true_aft_density_and_harmonic_order_controls() {
    let limits = AcceleratedLimits::default();
    let model = Chain {
        n: 1,
        nonlinear: 0.8,
        analytic: true,
    };
    let coarse = Lattice::new(vec![1.], vec![1], 1).unwrap();
    let fine = Lattice::new(vec![1.], vec![1], 3).unwrap();
    let mut state = Spectrum::zeros(1, &coarse).unwrap();
    state
        .set(&coarse, 0, &[1], Fourier { re: 0.5, im: 0. })
        .unwrap();
    let (_, a) =
        hb::project_accelerated(&model, &coarse, &state, TransformBackend::Fft, &limits).unwrap();
    let (_, b) =
        hb::project_accelerated(&model, &fine, &state, TransformBackend::Fft, &limits).unwrap();
    assert!(a.get(&coarse, 0, &[0]).unwrap().re.abs() > 0.1);
    assert!(b.get(&fine, 0, &[0]).unwrap().re.abs() < 1e-12);
    let l3 = Lattice::new(vec![1.], vec![3], 3).unwrap();
    let l5 = Lattice::new(vec![1.], vec![5], 3).unwrap();
    let a = hb::solve_accelerated(
        &model,
        &l3,
        &source(1, &l3, &limits),
        &AcceleratedOptions::default(),
        None,
    )
    .unwrap()
    .solution
    .unwrap();
    let b = hb::solve_accelerated(
        &model,
        &l5,
        &source(1, &l5, &limits),
        &AcceleratedOptions::default(),
        None,
    )
    .unwrap()
    .solution
    .unwrap();
    assert!(hb::refinement_error(&l3, &a.spectrum, &l5, &b.spectrum).unwrap() < 1e-5);
}

#[test]
fn spatial_harmonic_blocks_reduce_krylov_work_with_true_residual_unchanged() {
    let limits = AcceleratedLimits::default();
    let lattice = Lattice::new(vec![3.], vec![3], 2).unwrap();
    let model = Chain {
        n: 24,
        nonlinear: 0.8,
        analytic: true,
    };
    let drive = source(24, &lattice, &limits);
    let pc = hb::solve_accelerated(
        &model,
        &lattice,
        &drive,
        &AcceleratedOptions::default(),
        None,
    )
    .unwrap();
    let identity = hb::solve_accelerated(
        &model,
        &lattice,
        &drive,
        &AcceleratedOptions {
            use_block_preconditioner: false,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(pc.solution.is_some(), "{:?}", pc.failure);
    assert!(identity.solution.is_some(), "{:?}", identity.failure);
    assert!(pc.statistics.true_residual_norm.unwrap() < 1e-9);
    assert!(identity.statistics.true_residual_norm.unwrap() < 1e-9);
    assert!(
        maximum_difference(
            &pc.solution.as_ref().unwrap().spectrum,
            &identity.solution.as_ref().unwrap().spectrum
        ) < 2e-8
    );
    assert!(
        pc.statistics.completed_linear_iterations < identity.statistics.completed_linear_iterations
    );
    println!(
        "preconditioned_iterations={} identity_iterations={}",
        pc.statistics.completed_linear_iterations, identity.statistics.completed_linear_iterations
    );
}

#[test]
#[ignore = "explicit serial paired performance experiment; frozen plan required"]
fn paired_performance_benchmark() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/nonlinear-rf-opt-20261104/hb");
    assert!(root.join("PLAN.json").exists());
    let limits = AcceleratedLimits::default();
    let l = Lattice::new(vec![3.], vec![3], 2).unwrap();
    let model = Chain {
        n: 24,
        nonlinear: 0.8,
        analytic: true,
    };
    let s = source(24, &l, &limits);
    for _ in 0..2 {
        hb::solve(&model, &l, &s, &Options::default(), None).unwrap();
        hb::solve_accelerated(&model, &l, &s, &AcceleratedOptions::default(), None)
            .unwrap()
            .solution
            .unwrap();
    }
    let mut rows = Vec::new();
    for pair in 0..5 {
        let mut dense = None;
        let mut fast = None;
        for accelerated in if pair % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        } {
            let started = Instant::now();
            if accelerated {
                let result =
                    hb::solve_accelerated(&model, &l, &s, &AcceleratedOptions::default(), None)
                        .unwrap();
                let seconds = started.elapsed().as_secs_f64();
                assert!(result.solution.is_some(), "{:?}", result.failure);
                fast = Some((result, seconds));
            } else {
                let result = hb::solve(&model, &l, &s, &Options::default(), None).unwrap();
                dense = Some((result, started.elapsed().as_secs_f64()));
            }
        }
        let (dense, dt) = dense.unwrap();
        let (fast, ft) = fast.unwrap();
        let error = maximum_difference(&dense.spectrum, &fast.solution.as_ref().unwrap().spectrum);
        assert!(error < 2e-8);
        rows.push(serde_json::json!({"pair":pair,"dense_direct_dft_newton_s":dt,"fft_newton_krylov_s":ft,"complex_coefficient_absolute_error":error,"statistics":fast.statistics}));
    }
    let projection_lattice = Lattice::new(vec![1.], vec![31], 4).unwrap();
    let projection_state = source(2, &projection_lattice, &limits);
    let small = Chain {
        n: 2,
        nonlinear: 0.8,
        analytic: true,
    };
    for _ in 0..2 {
        for backend in [TransformBackend::DirectDft, TransformBackend::Fft] {
            hb::project_accelerated(
                &small,
                &projection_lattice,
                &projection_state,
                backend,
                &limits,
            )
            .unwrap();
        }
    }
    let mut projection = Vec::new();
    for pair in 0..5 {
        let mut elapsed = [0.; 2];
        let mut values = Vec::new();
        for i in if pair % 2 == 0 { [0, 1] } else { [1, 0] } {
            let now = Instant::now();
            let out = hb::project_accelerated(
                &small,
                &projection_lattice,
                &projection_state,
                if i == 0 {
                    TransformBackend::DirectDft
                } else {
                    TransformBackend::Fft
                },
                &limits,
            )
            .unwrap();
            elapsed[i] = now.elapsed().as_secs_f64();
            values.push((i, out));
        }
        assert!(maximum_difference(&values[0].1.0, &values[1].1.0) < 1e-12);
        projection
            .push(serde_json::json!({"pair":pair,"direct_dft_s":elapsed[0],"fft_s":elapsed[1]}));
    }
    let result = serde_json::json!({"scope":"same-process serial alternating paired source numerical experiment; planning and full solve included; compiler excluded","rows":rows,"projection_rows":projection,"native_external_runs":0,"gpu_runs":0,"physical_qualified":false});
    std::fs::write(
        root.join("PAIRED_RESULT.json"),
        serde_json::to_string_pretty(&result).unwrap(),
    )
    .unwrap();
    println!("{}", result);
}
