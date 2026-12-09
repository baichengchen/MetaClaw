use super::*;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

static MAX_FP64_DELTA: AtomicU64 = AtomicU64::new(0);

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn fields(v: &Value) -> Vec<f32> {
    numbers(v).into_iter().map(|x| x as f32).collect()
}
fn close(actual: &[f64], expected: &Value) {
    let expected = numbers(expected);
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        MAX_FP64_DELTA.fetch_max(
            ((a - b).abs() / (1. + b.abs())).to_bits(),
            Ordering::Relaxed,
        );
        assert!(
            (a - b).abs() <= 5e-13 * (1. + b.abs()),
            "FP64 element {i}: {a:?} != {b:?}"
        );
    }
}

#[test]
fn original_preparation_and_48_ordered_cpu_steps_match() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/local-coupling-algebra-01.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let op = LocalOperator::prepare(
            case["n"].as_u64().unwrap() as usize,
            case["nh"].as_u64().unwrap() as usize,
            case["dt"].as_f64().unwrap(),
            &numbers(&case["curl"]),
            &numbers(&case["source"]),
            &numbers(&case["loss"]),
        )
        .unwrap();
        close(op.schur(), &case["schur"]);
        close(op.old_action(), &case["old_action"]);
        close(op.inverse(), &case["inverse"]);
        let maps = op
            .project(
                &numbers(&case["basis"]),
                case["rank"].as_u64().unwrap() as usize,
            )
            .unwrap();
        close(maps.old_map(), &case["old_map"]);
        close(maps.magnetic_map(), &case["h_map"]);
        close(maps.source_map(), &case["source_map"]);
        let mut e = fields(&case["initial_e"]);
        let mut h = fields(&case["initial_h"]);
        let mut z = numbers(&case["initial_z"]);
        for (index, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let explicit = fields(&step["explicit_h"]);
            let source = step["source"].as_f64().unwrap();
            let result = if case["reduced"] == true {
                op.step_reduced(&maps, &z, &e, &h, &explicit, source)
            } else {
                op.step(&e, &h, &explicit, source)
            }
            .unwrap();
            for (name, actual) in [("e_bits", &result.electric), ("h_bits", &result.magnetic)] {
                let expected = step[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect::<Vec<_>>();
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected,
                    "{name} step {index}"
                );
            }
            close(&result.unrounded_electric, &step["unrounded_e"]);
            close(&result.terminal, &step["terminal"]);
            close(&result.reduced_state, &step["z"]);
            e = result.electric;
            h = result.magnetic;
            z = result.reduced_state;
        }
    }
    println!(
        "48 steps: all FP32 E/H bit patterns exact; maximum FP64 abs(delta)/(1+abs(reference))={:.17e}",
        f64::from_bits(MAX_FP64_DELTA.load(Ordering::Relaxed))
    );
}

#[test]
fn refuse_nonfinite_negative_loss_and_invalid_dimensions() {
    assert!(LocalOperator::prepare(0, 1, 0.1, &[], &[], &[]).is_err());
    assert!(LocalOperator::prepare(513, 1, 0.1, &[], &[], &[]).is_err());
    assert!(LocalOperator::prepare(1, 5, 0.1, &[1.; 5], &[1.], &[0.]).is_err());
    for dt in [0., -1., f64::NAN] {
        assert!(LocalOperator::prepare(1, 1, dt, &[1.], &[1.], &[0.]).is_err());
    }
    assert!(LocalOperator::prepare(1, 1, 0.1, &[1.], &[1.], &[-1.]).is_err());
    assert!(LocalOperator::prepare(1, 1, 0.1, &[f64::NAN], &[1.], &[0.]).is_err());
    assert!(LocalOperator::prepare(1, 1, 0.1, &[1.], &[f64::MAX], &[0.]).is_err());
    let op = LocalOperator::prepare(1, 1, 0.1, &[1.], &[1.], &[0.]).unwrap();
    assert!(op.step(&[f32::NAN], &[0.], &[0.], 0.).is_err());
    assert!(op.step(&[], &[0.], &[0.], 0.).is_err());
    assert!(op.step(&[0.], &[0.], &[0.], f64::INFINITY).is_err());
}

#[test]
fn projected_maps_bind_operator_and_require_orthonormal_finite_basis() {
    let op = LocalOperator::prepare(2, 1, 0.1, &[1., -1.], &[0.2, 0.3], &[0., 0.]).unwrap();
    assert!(op.project(&[1., 1.], 1).is_err());
    assert!(op.project(&[f64::NAN, 0.], 1).is_err());
    assert!(op.project(&[], 0).is_err());
    let maps = op.project(&[1., 0.], 1).unwrap();
    let clone = op.clone();
    assert!(
        clone
            .step_reduced(&maps, &[0.], &[0., 0.], &[0.], &[0.], 0.)
            .is_err()
    );
    assert!(
        op.step_reduced(&maps, &[f64::NAN], &[0., 0.], &[0.], &[0.], 0.)
            .is_err()
    );
    assert!(
        op.step_reduced(&maps, &[], &[0., 0.], &[0.], &[0.], 0.)
            .is_err()
    );
}

#[test]
fn reduced_coordinates_are_authoritative_and_reset_is_explicit() {
    let op = LocalOperator::prepare(2, 1, 0.1, &[1., -1.], &[0.2, 0.3], &[0., 0.]).unwrap();
    let maps = op.project(&[1., 0.], 1).unwrap();
    let run = |z| {
        op.step_reduced(&maps, &[z], &[0.25, -0.3], &[0.7], &[0.6], 0.1)
            .unwrap()
    };
    let a = run(0.);
    let b = run(1.);
    let replay = run(0.);
    assert_ne!(a.electric, b.electric);
    assert_eq!(a.electric, replay.electric);
    assert_eq!(a.magnetic, replay.magnetic);
    assert_eq!(a.reduced_state, replay.reduced_state);
}

#[test]
fn cpu_terminal_keeps_float_product_and_h_correction_rounding() {
    let op = LocalOperator::prepare(1, 1, 0.075, &[1.2], &[0.13], &[0.2]).unwrap();
    let result = op.step(&[0.12345679], &[0.17], &[0.21], 0.37).unwrap();
    let product = f64::from(op.source[0] * result.electric[0]);
    assert_eq!(result.terminal[0], product);
    assert_ne!(
        product,
        f64::from(op.source[0]) * f64::from(result.electric[0])
    );
    let correction =
        (0.5 * op.dt * op.curl[0] * (f64::from(0.12345679_f32) - result.unrounded_electric[0]))
            as f32;
    assert_eq!(result.magnetic[0], 0.21_f32 + correction);
}

#[test]
fn reusable_steps_match_allocating_api_and_preserve_state_on_failure() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/local-coupling-algebra-01.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let op = LocalOperator::prepare(
            3,
            4,
            case["dt"].as_f64().unwrap(),
            &numbers(&case["curl"]),
            &numbers(&case["source"]),
            &numbers(&case["loss"]),
        )
        .unwrap();
        let maps = op.project(&numbers(&case["basis"]), 2).unwrap();
        let reduced = case["reduced"] == true;
        let mut evaluator = if reduced {
            LocalEvaluator::reduced(&maps)
        } else {
            LocalEvaluator::full(&op)
        };
        let mut e = fields(&case["initial_e"]);
        let mut h = fields(&case["initial_h"]);
        let mut z = if reduced {
            numbers(&case["initial_z"])
        } else {
            vec![]
        };
        evaluator.reset(&z).unwrap();
        for step in case["steps"].as_array().unwrap() {
            let explicit = fields(&step["explicit_h"]);
            let source = step["source"].as_f64().unwrap();
            let expected = if reduced {
                op.step_reduced(&maps, &z, &e, &h, &explicit, source)
            } else {
                op.step(&e, &h, &explicit, source)
            }
            .unwrap();
            let actual = evaluator.step(&e, &h, &explicit, source).unwrap();
            assert_eq!(actual.electric, expected.electric);
            assert_eq!(actual.magnetic, expected.magnetic);
            assert_eq!(actual.unrounded_electric, expected.unrounded_electric);
            assert_eq!(actual.reduced_state, expected.reduced_state);
            assert_eq!(actual.terminal, expected.terminal);
            e.copy_from_slice(actual.electric);
            h.copy_from_slice(actual.magnetic);
            z.copy_from_slice(actual.reduced_state);
        }
        let before = evaluator.output().terminal;
        assert!(evaluator.step(&e, &h, &h, f64::NAN).is_err());
        assert!(evaluator.step(&e, &h, &h, f64::MAX).is_err());
        assert!(evaluator.step(&[], &h, &h, 0.).is_err());
        assert_eq!(evaluator.output().terminal, before);
        assert_eq!(evaluator.output().reduced_state, z);
        evaluator.reset(&vec![0.; z.len()]).unwrap();
        assert!(evaluator.output().electric.iter().all(|v| *v == 0.));
        assert!(evaluator.output().reduced_state.iter().all(|v| *v == 0.));
    }
}

#[test]
fn substantive_512_state_full_and_rank32_original_oracle() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/local-coupling512-algebra-01.json"
    ))
    .unwrap();
    let n = 512;
    let mut c = vec![0.; n * n];
    for q in 0..n {
        c[q * n + q] = 1. + (q % 7) as f64 / 16.;
        c[q * n + (q + 1) % n] = -0.5;
        c[q * n + (q + 17) % n] = 0.25;
    }
    let g: Vec<_> = (0..n).map(|j| ((j % 13) as i32 - 6) as f64 / 32.).collect();
    let loss: Vec<_> = (0..n).map(|j| 0.01 + (j % 19) as f64 / 1000.).collect();
    let basis: Vec<_> = (0..n)
        .flat_map(|j| {
            (0..32).map(move |r| {
                (if (j & r).count_ones() % 2 == 0 {
                    1.
                } else {
                    -1.
                }) / 512_f64.sqrt()
            })
        })
        .collect();
    let op = LocalOperator::prepare(n, n, 0.0125, &c, &g, &loss).unwrap();
    let maps = op.project(&basis, 32).unwrap();
    let mut max_f64: f64 = 0.;
    for case in fixture["cases"].as_array().unwrap() {
        let reduced = case["reduced"] == true;
        let mut evaluator = if reduced {
            LocalEvaluator::reduced(&maps)
        } else {
            LocalEvaluator::full(&op)
        };
        let mut e: Vec<_> = (0..n)
            .map(|j| (((j % 23) as i32 - 11) as f64 * 0.00314159) as f32)
            .collect();
        let mut h: Vec<_> = (0..n)
            .map(|q| (((q % 17) as i32 - 8) as f64 * 0.00517) as f32)
            .collect();
        let z: Vec<_> = if reduced {
            (0..32).map(|r| ((r % 9) - 4) as f64 * 0.017).collect()
        } else {
            vec![]
        };
        evaluator.reset(&z).unwrap();
        for step in case["steps"].as_array().unwrap() {
            let explicit = fields(&step["explicit_h"]);
            let actual = evaluator
                .step(&e, &h, &explicit, step["source"].as_f64().unwrap())
                .unwrap();
            for (name, values) in [("e_bits", actual.electric), ("h_bits", actual.magnetic)] {
                let expected: Vec<_> = step[name]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(
                    values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected,
                    "{name}, reduced={reduced}"
                );
            }
            for (values, name) in [
                (actual.unrounded_electric, "unrounded_e"),
                (actual.reduced_state, "z"),
                (&actual.terminal, "terminal"),
            ] {
                for (value, reference) in values.iter().zip(numbers(&step[name])) {
                    let delta = (value - reference).abs() / (1. + reference.abs());
                    max_f64 = max_f64.max(delta);
                    assert!(delta <= 5e-13);
                }
            }
            e.copy_from_slice(actual.electric);
            h.copy_from_slice(actual.magnetic);
        }
        assert_eq!(
            evaluator.workspace_bytes(),
            32 * n + 8 * n + if reduced { 16 * 32 } else { 0 }
        );
    }
    println!(
        "512-state, 16 steps: all FP32 E/H bits exact, FP64 maximum normalized absolute delta={max_f64:.17e}"
    );
}
