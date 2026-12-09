//! Prospective manufactured progress checks, not physical RF qualification.
use metaclaw_circuit::{DaeModel, Error, JacobianEntries, Result, hb, job};
use serde_json::{Value, json};
use std::cell::Cell;
struct Model {
    calls: Cell<usize>,
    cubic: f64,
}
impl DaeModel for Model {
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
        f[0] = x[0] + self.cubic * x[0].powi(3);
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 0.01)],
            current: vec![(0, 0, 1. + 3. * self.cubic * x[0] * x[0])],
        }))
    }
}
fn controls() -> (hb::Lattice, hb::Spectrum, hb::AcceleratedOptions) {
    let o = hb::AcceleratedOptions {
        newton: metaclaw_circuit::numerics::NewtonOptions {
            absolute_tolerance: 1e-11,
            relative_tolerance: 0.,
            ..Default::default()
        },
        ..Default::default()
    };
    let l = hb::Lattice::new(vec![1.], vec![7], 4).unwrap();
    let mut s = hb::Spectrum::zeros_accelerated(1, &l, &o.limits).unwrap();
    for k in [-1, 1] {
        s.set_accelerated(&l, &o.limits, 0, &[k], hb::Fourier { re: 0.1, im: 0. })
            .unwrap();
    }
    (l, s, o)
}
fn without_time(mut value: Value) -> Value {
    fn visit(v: &mut Value) {
        match v {
            Value::Object(o) => {
                o.retain(|k, _| !k.ends_with("wall_s"));
                for x in o.values_mut() {
                    visit(x)
                }
            }
            Value::Array(a) => {
                for x in a {
                    visit(x)
                }
            }
            _ => {}
        }
    }
    visit(&mut value);
    value
}
#[test]
fn observed_rc_and_nonlinear_charge_current_have_bitexact_solutions_counts_and_no_extra_evaluation()
{
    for cubic in [0., 0.1] {
        let (l, s, o) = controls();
        let plain = Model {
            calls: Cell::new(0),
            cubic,
        };
        let watched = Model {
            calls: Cell::new(0),
            cubic,
        };
        let expected = hb::solve_accelerated(&plain, &l, &s, &o, None).unwrap();
        let mut records = Vec::new();
        let mut callback = |r: &hb::ProgressRecord<'_>| {
            records.push(serde_json::to_value(r).unwrap());
            Ok(())
        };
        let (actual, count) = {
            let mut session =
                hb::ProgressSession::new(&mut callback, hb::MAX_PROGRESS_RECORDS).unwrap();
            let actual =
                hb::solve_accelerated_with_progress(&watched, &l, &s, &o, None, &mut session)
                    .unwrap();
            let count = session.records_emitted();
            (actual, count)
        };
        assert_eq!(plain.calls.get(), watched.calls.get());
        assert_eq!(
            without_time(serde_json::to_value(expected).unwrap()),
            without_time(serde_json::to_value(&actual).unwrap())
        );
        assert!(actual.solution.is_some());
        assert_eq!(records.len(), count);
        assert_eq!(records[0]["event"], "stage_begin");
        assert_eq!(records.last().unwrap()["event"], "stage_end");
        assert_eq!(records.last().unwrap()["success"], true);
        assert_eq!(
            records
                .iter()
                .filter(|r| r["event"] == "newton_accepted")
                .count(),
            actual.statistics.newton_updates
        );
        for (i, r) in records.iter().enumerate() {
            assert_eq!(r["sequence"], i + 1);
            assert_eq!(r["solve_index"], 1);
            assert_eq!(r["qualification_claim"], false);
            assert!(r.get("spectrum").is_none());
        }
        for r in records.iter().filter(|r| r["event"] == "newton_accepted") {
            assert!(
                r["accepted_candidate_residual_norm"].as_f64().unwrap()
                    < r["current_true_residual_norm"].as_f64().unwrap()
            );
            assert_eq!(r["target_residual_norm"], 1e-11);
        }
    }
}
#[test]
fn callback_and_record_cap_refuse_without_turning_into_scientific_nonconvergence() {
    let (l, s, o) = controls();
    let m = Model {
        calls: Cell::new(0),
        cubic: 0.1,
    };
    let mut fail = |_: &hb::ProgressRecord<'_>| Err(Error::InvalidInput("sinkfailed".into()));
    let mut p = hb::ProgressSession::new(&mut fail, 2048).unwrap();
    assert!(
        matches!(hb::solve_accelerated_with_progress(&m,&l,&s,&o,None,&mut p),Err(Error::InvalidInput(x))if x=="sinkfailed")
    );
    assert_eq!(m.calls.get(), 0);
    let mut ok = |_: &hb::ProgressRecord<'_>| Ok(());
    let mut p = hb::ProgressSession::new(&mut ok, 1).unwrap();
    assert!(matches!(
        hb::solve_accelerated_with_progress(&m, &l, &s, &o, None, &mut p),
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(p.records_emitted(), 1);
}
#[test]
fn failed_linear_solve_still_has_stage_end_and_existing_failure_counters() {
    let (l, s, mut o) = controls();
    o.krylov.maximum_iterations = 1;
    o.krylov.restart = 1;
    let m = Model {
        calls: Cell::new(0),
        cubic: 20.,
    };
    let mut values = Vec::new();
    let mut callback = |r: &hb::ProgressRecord<'_>| {
        values.push(serde_json::to_value(r).unwrap());
        Ok(())
    };
    let r = {
        let mut p = hb::ProgressSession::new(&mut callback, 2048).unwrap();
        hb::solve_accelerated_with_progress(&m, &l, &s, &o, None, &mut p).unwrap()
    };
    assert!(r.failure.is_some());
    assert_eq!(values.last().unwrap()["event"], "stage_end");
    assert_eq!(values.last().unwrap()["success"], false);
    assert!(r.statistics.failed_linear_solves > 0);
}
fn request() -> Value {
    let (_, _, o) = controls();
    json!({"schema":"metaclaw.circuit-request/1","network":{"node_count":1,"elements":[{"kind":"resistor","positive":0,"negative":null,"ohms":1.},{"kind":"capacitor","positive":0,"negative":null,"farads":0.01}]},"state_scales":[1.],"equation_scales":[1.],"em":null,"analysis":{"kind":"hb_refined","lattice":{"fundamentals_hz":[1.],"orders":[3],"oversample":4},"source":[{"equation":0,"mode":[1],"re":0.1,"im":0.}],"initial_physical_state":[0.],"options":o,"aft_tolerance":1e-6,"harmonic_tolerance":1e-6,"higher_orders":[7],"require_model_limits":false,"observations":[]}})
}
#[test]
fn actual_job_four_solve_and_ladder_routes_forward_progress_and_preserve_default_payload() {
    for ladder in [false, true] {
        let mut input = request();
        if ladder {
            input["analysis"]
                .as_object_mut()
                .unwrap()
                .remove("higher_orders");
            input["analysis"]["refinement_ladder"] = json!([[7], [15]]);
        }
        let plain = job::execute(serde_json::from_value(input.clone()).unwrap()).unwrap();
        let mut values = Vec::new();
        let mut callback = |r: &hb::ProgressRecord<'_>| {
            values.push(serde_json::to_value(r).unwrap());
            Ok(())
        };
        let actual = {
            let mut p = hb::ProgressSession::new(&mut callback, 2048).unwrap();
            job::execute_with_hb_progress(serde_json::from_value(input).unwrap(), &mut p).unwrap()
        };
        assert_eq!(without_time(actual), without_time(plain));
        let starts: Vec<_> = values
            .iter()
            .filter(|r| r["event"] == "stage_begin")
            .collect();
        assert_eq!(starts.len(), 4);
        assert_eq!(
            starts
                .iter()
                .map(|r| r["solve_index"].as_u64().unwrap())
                .collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
    }
}
#[test]
fn invalid_session_and_non_hb_context_refuse_before_observer_or_evaluation() {
    let mut callback = |_: &hb::ProgressRecord<'_>| Ok(());
    for limit in [0, 2049, usize::MAX] {
        assert!(hb::ProgressSession::new(&mut callback, limit).is_err());
    }
    let input: job::Request = serde_json::from_str(include_str!("../examples/rc-ac.json")).unwrap();
    let called = Cell::new(0);
    let mut callback = |_: &hb::ProgressRecord<'_>| {
        called.set(called.get() + 1);
        Ok(())
    };
    let mut p = hb::ProgressSession::new(&mut callback, 2048).unwrap();
    assert!(job::execute_with_hb_progress(input, &mut p).is_err());
    assert_eq!(called.get(), 0);
}
