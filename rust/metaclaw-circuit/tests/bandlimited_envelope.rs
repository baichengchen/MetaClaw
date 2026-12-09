use metaclaw_circuit::{DaeModel, Error, JacobianEntries, Result, envelope::*, hb};
use std::{cell::Cell, f64::consts::TAU};
struct Memory;
impl DaeModel for Memory {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        q.copy_from_slice(&[0.01 * x[0], 2. * x[1]]);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0] + 0.2 * x[1] * x[0] + 0.05 * x[0].powi(3);
        f[1] = x[1] - 0.1 * x[0] * x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 2,
            charge: vec![(0, 0, 0.01), (1, 1, 2.)],
            current: vec![
                (0, 0, 1. + 0.2 * x[1] + 0.15 * x[0] * x[0]),
                (0, 1, 0.2 * x[0]),
                (1, 0, -0.2 * x[0]),
                (1, 1, 1.),
            ],
        }))
    }
}
struct FiniteBand {
    calls: Cell<usize>,
    missing: bool,
}
impl DaeModel for FiniteBand {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        Memory.charge(x, q)
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        Memory.current(x, f)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Memory.analytic_jacobian(x)
    }
    fn admit_envelope(&self) -> Result<()> {
        Err(Error::Unsupported(
            "implicit-held envelope source not admitted".into(),
        ))
    }
    fn admit_envelope_band(&self, carriers: &[f64], offsets: &[f64]) -> Result<()> {
        if self.missing
            || !carriers.contains(&0.)
            || !offsets.iter().any(|v| *v > 0.)
            || !offsets.iter().any(|v| *v < 0.)
        {
            return Err(Error::Unsupported(
                "retained carrier/baseband coverage absent".into(),
            ));
        }
        Ok(())
    }
}
fn drive() -> BandlimitedDrive {
    BandlimitedDrive {
        dimension: 2,
        slow_fundamental_hz: 0.02,
        terms: vec![
            SlowTerm {
                equation: 0,
                carrier_mode: vec![1],
                slow_order: 0,
                value: hb::Fourier { re: 0.05, im: 0. },
            },
            SlowTerm {
                equation: 0,
                carrier_mode: vec![1],
                slow_order: 1,
                value: hb::Fourier { re: 0.005, im: 0. },
            },
            SlowTerm {
                equation: 0,
                carrier_mode: vec![1],
                slow_order: -1,
                value: hb::Fourier { re: 0.005, im: 0. },
            },
        ],
    }
}
fn controls() -> BandlimitedOptions {
    let mut c = BandlimitedOptions::for_dimension(2);
    c.steps_per_period = 256;
    c.periods = 4;
    c.state_scales = vec![1., 0.001];
    c.absolute_tolerance = 1e-5;
    c.relative_tolerance = 0.005;
    c.tail_relative_tolerance = 0.005;
    c.envelope.maximum_steps = 4096;
    c
}
fn rhs(time: f64, x: [f64; 2], quadrature: f64) -> [f64; 2] {
    let source = (0.1 + 0.02 * (TAU * 0.02 * time).cos()) * (TAU * 2. * time).cos()
        - quadrature * (TAU * 0.02 * time).sin() * (TAU * 2. * time).sin();
    [
        (source - x[0] - 0.2 * x[1] * x[0] - 0.05 * x[0].powi(3)) / 0.01,
        (0.1 * x[0] * x[0] - x[1]) / 2.,
    ]
}
#[test]
fn actual_bandlimited_envelope_refines_and_matches_independent_memory_transient() {
    check_memory_transient(0.);
}
#[test]
fn amplitude_and_phase_modulation_match_independent_memory_transient() {
    check_memory_transient(0.01);
}
fn check_memory_transient(quadrature: f64) {
    let lattice = hb::Lattice::new(vec![2.], vec![3], 4).unwrap();
    let mut drive = drive();
    // A(t)+jQ(t), with A=.1+.02cos(Omega*t), Q=.01sin(Omega*t),
    // has both changing amplitude and changing instantaneous phase. This
    // explicit finite-band IQ source makes no truncated pure-PM assumption.
    drive.terms[1].value.re += quadrature / 4.;
    drive.terms[2].value.re -= quadrature / 4.;
    let controls = controls();
    let model = FiniteBand {
        calls: Cell::new(0),
        missing: false,
    };
    let result = solve_bandlimited(&model, &lattice, &drive, &controls).unwrap();
    assert!(result.completed, "{:?}", result.failure);
    assert!(
        result.coarse_closure_error_norm.unwrap() <= 1.
            && result.refined_closure_error_norm.unwrap() <= 1.
    );
    assert!(
        result.grid_refinement_error_norm.unwrap() <= 1.
            && result.aft_refinement_error_norm.unwrap() <= 1.
            && result.harmonic_refinement_error_norm.unwrap() <= 1.
    );
    assert!(result.refined_tail_relative_rms.unwrap() <= 0.005);
    assert!(!result.continuous_tail_error_bounded && !result.physical_qualified);
    let accepted = result.accepted_report().unwrap();
    let accepted_lattice = result.accepted_lattice.as_ref().unwrap();
    let steps = controls.steps_per_period * 2;
    let total = 4. * 50. * 2. * 128.;
    let h = 1. / (2. * 128.);
    let mut state = [0.; 2];
    let mut difference = [0_f64; 2];
    let mut reference = [0_f64; 2];
    let mut checked = 0;
    for i in 0..total as usize {
        let t = i as f64 * h;
        let a = rhs(t, state, quadrature);
        let b = rhs(
            t + h / 2.,
            [state[0] + h * a[0] / 2., state[1] + h * a[1] / 2.],
            quadrature,
        );
        let c = rhs(
            t + h / 2.,
            [state[0] + h * b[0] / 2., state[1] + h * b[1] / 2.],
            quadrature,
        );
        let d = rhs(
            t + h,
            [state[0] + h * c[0], state[1] + h * c[1]],
            quadrature,
        );
        for j in 0..2 {
            state[j] += h * (a[j] + 2. * b[j] + 2. * c[j] + d[j]) / 6.;
        }
        // Physical and slow clocks coincide exactly on this integer grid.
        if (i + 1) >= (total as usize * 3 / 4) && (i + 1).is_multiple_of(25) {
            let slow_index = (i + 1) / 25;
            let time = (i + 1) as f64 * h;
            let spectrum = &accepted.points[slow_index - 1].spectrum;
            let modes = accepted_lattice
                .modes_accelerated(&controls.envelope.harmonic_balance.limits)
                .unwrap();
            for j in 0..2 {
                let mut reconstructed = 0.;
                for (k, mode) in modes.iter().enumerate() {
                    let z = spectrum.coefficients[j * modes.len() + k];
                    let phase = TAU * mode[0] as f64 * 2. * time;
                    reconstructed += z.re * phase.cos() - z.im * phase.sin();
                }
                difference[j] = difference[j].hypot(reconstructed - state[j]);
                reference[j] = reference[j].hypot(state[j]);
            }
            checked += 1;
        }
    }
    assert_eq!(checked, steps + 1);
    for j in 0..2 {
        let error = difference[j] / reference[j];
        assert!(error < 0.005, "state{j} relative={error}");
    }
    println!(
        "BANDLIMITED_RESULT {}",
        serde_json::json!({"quadrature_modulation":quadrature,"slow_refinement_error_norm":result.grid_refinement_error_norm,"aft_refinement_error_norm":result.aft_refinement_error_norm,"harmonic_refinement_error_norm":result.harmonic_refinement_error_norm,"tail_relative_rms":result.refined_tail_relative_rms,"physical_transient_state_relative_errors":[difference[0]/reference[0],difference[1]/reference[1]],"actual_envelope_runs":4,"complete_wall_s":result.complete_wall_s,"physical_qualified":false,"continuous_tail_error_bounded":false})
    );
}
#[test]
fn invalid_source_and_uncovered_band_refuse_before_model_equations() {
    let lattice = hb::Lattice::new(vec![2.], vec![3], 4).unwrap();
    let controls = controls();
    let model = FiniteBand {
        calls: Cell::new(0),
        missing: true,
    };
    assert!(solve_bandlimited(&model, &lattice, &drive(), &controls).is_err());
    assert_eq!(model.calls.get(), 0);
    let mut bad_controls = controls.clone();
    bad_controls.initial_state = Some(vec![0.]);
    assert!(solve_bandlimited(&model, &lattice, &drive(), &bad_controls).is_err());
    bad_controls.initial_state = Some(vec![f64::NAN, 0.]);
    assert!(solve_bandlimited(&model, &lattice, &drive(), &bad_controls).is_err());
    assert_eq!(model.calls.get(), 0);
    let model = FiniteBand {
        calls: Cell::new(0),
        missing: false,
    };
    let mut bad = drive();
    bad.terms.push(bad.terms[0].clone());
    assert!(solve_bandlimited(&model, &lattice, &bad, &controls).is_err());
    let mut bad = drive();
    bad.terms[0].carrier_mode[0] = -1;
    assert!(solve_bandlimited(&model, &lattice, &bad, &controls).is_err());
    let mut bad = drive();
    bad.terms[0].slow_order = 4;
    assert!(solve_bandlimited(&model, &lattice, &bad, &controls).is_err());
    assert_eq!(model.calls.get(), 0);
    let mut out = [0.; 2];
    drive().physical_value(&lattice, 0.1, &mut out).unwrap();
    let exact = (0.1 + 0.02 * (TAU * 0.02 * 0.1).cos()) * (TAU * 2. * 0.1).cos();
    assert!((out[0] - exact).abs() < 1e-14);
}

#[test]
fn numerical_cap_retains_actual_work_without_accepted_waveform() {
    let lattice = hb::Lattice::new(vec![2.], vec![3], 4).unwrap();
    let mut controls = controls();
    controls.steps_per_period = 8;
    controls.periods = 2;
    controls.envelope.maximum_slow_step_s = 10.;
    controls.envelope.harmonic_balance.newton.max_iterations = 1;
    let result = solve_bandlimited(&Memory, &lattice, &drive(), &controls).unwrap();
    assert!(
        !result.completed
            && result.failure.is_some()
            && result.accepted_lattice.is_none()
            && result.accepted_report().is_none()
    );
    assert!(
        result
            .coarse
            .as_ref()
            .unwrap()
            .initial_hb
            .statistics
            .residual_evaluations
            > 0
    );
}
