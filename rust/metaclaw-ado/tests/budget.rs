use metaclaw_ado::budget::*;
use serde_json::json;

fn budget() -> Budget {
    Budget {
        max_design_evaluations: 4,
        max_native_forwards: 484,
        max_model_calls: 3,
        max_active_seconds: 1000.0,
        verification_designs: 1,
        verification_native_forwards: 121,
        verification_reserve_seconds: 100.0,
        evaluation_timeout_seconds: 300.0,
        verification_timeout_seconds: 100.0,
        model_timeout_seconds: 120.0,
    }
}
fn charge(s: &mut State, id: &str) -> Event {
    let e=s.plan(&budget(),Kind::Evaluation,id.into(),json!({"scene":{"revision":4},"candidate":{"id":"initial"},"settings":{"full_frequencies":121}}),121).unwrap();
    assert!(s.commit(&budget(), &e, |_, _| Ok(())).unwrap().is_some());
    e
}
fn event(s: &State, change: Change) -> Event {
    Event {
        expected_revision: s.revision,
        change,
    }
}

#[test]
fn durable_charge_precedes_dispatch_and_failed_save_is_atomic() {
    let mut s = State::default();
    let before = s.clone();
    let e = s
        .plan(
            &budget(),
            Kind::Evaluation,
            "run-eval-1".into(),
            json!({"exact":"input"}),
            121,
        )
        .unwrap();
    assert!(
        s.commit(&budget(), &e, |_, next| {
            assert_eq!(next.native_forwards, 121);
            Err("disk full".into())
        })
        .is_err()
    );
    assert_eq!(s, before);
    let op = s
        .commit(&budget(), &e, |stored, next| {
            assert_eq!(stored, &e);
            assert!(next.pending.is_some());
            Ok(())
        })
        .unwrap()
        .unwrap();
    assert_eq!(op.payload, json!({"exact":"input"}));
    assert_eq!(s.design_evaluations, 1);
    assert_eq!(s.native_forwards, 121);
    assert!(
        s.commit(&budget(), &e, |_, _| panic!("stale save called"))
            .is_err()
    );
}
#[test]
fn unknown_retains_exact_owner_charges_timeout_once_and_never_retries() {
    let mut s = State::default();
    charge(&mut s, "run-1");
    let e = event(
        &s,
        Change::Unknown {
            request_id: "run-1".into(),
        },
    );
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    assert_eq!(s.status, Status::ManualReconciliation);
    assert_eq!(s.charged_seconds, 300.0);
    assert!(s.pending.is_some());
    for change in [
        Change::Unknown {
            request_id: "run-1".into(),
        },
        Change::NeverStarted {
            request_id: "run-1".into(),
        },
    ] {
        assert!(s.fold(&budget(), &event(&s, change)).is_err());
    }
    assert!(
        s.plan(&budget(), Kind::Evaluation, "new".into(), json!({}), 121)
            .is_err()
    );
}
#[test]
fn explicit_failed_settlement_preserves_every_charge_and_never_redispatches() {
    let mut s=State::default();charge(&mut s,"run-1");
    let e=event(&s,Change::Unknown{request_id:"run-1".into()});s.commit(&budget(),&e,|_,_|Ok(())).unwrap();
    let before=s.clone();let settle=event(&s,Change::SettleFailed{request_id:"run-1".into(),evidence_id:"NATIVE_FAILURE_eval-000001.json".into()});
    assert!(s.commit(&budget(),&settle,|_,_|Err("disk full".into())).is_err());assert_eq!(s,before);
    assert!(s.commit(&budget(),&settle,|_,_|Ok(())).unwrap().is_none());
    let mut expected=before.clone();expected.pending=None;expected.status=Status::Ready;expected.revision+=1;assert_eq!(s,expected);
    assert!(s.fold(&budget(),&event(&s,Change::SettleFailed{request_id:"run-1".into(),evidence_id:"NATIVE_FAILURE_eval-000001.json".into()})).is_err());
    for (request,evidence) in [("foreign","receipt.json"),("run-1",""),("run-1","../outside")] {
        assert!(before.fold(&budget(),&event(&before,Change::SettleFailed{request_id:request.into(),evidence_id:evidence.into()})).is_err());
    }
    let mut waiting=State::default();charge(&mut waiting,"run-1");
    assert!(waiting.fold(&budget(),&event(&waiting,settle.change)).is_err());
}
#[test]
fn running_is_not_a_retry_and_never_started_retry_keeps_exact_id_input() {
    let mut s = State::default();
    let original = charge(&mut s, "run-1");
    let e = event(
        &s,
        Change::Running {
            request_id: "run-1".into(),
        },
    );
    assert!(s.commit(&budget(), &e, |_, _| Ok(())).unwrap().is_none());
    let e = event(
        &s,
        Change::NeverStarted {
            request_id: "run-1".into(),
        },
    );
    let retry = s.commit(&budget(), &e, |_, _| Ok(())).unwrap().unwrap();
    let Change::Charge { operation } = original.change else {
        panic!()
    };
    assert_eq!(retry, operation);
    assert_eq!(s.native_forwards, 121);
    assert_eq!(s.design_evaluations, 1);
    assert!(
        s.fold(
            &budget(),
            &event(
                &s,
                Change::NeverStarted {
                    request_id: "run-1".into()
                }
            )
        )
        .is_err()
    );
}
#[test]
fn failed_attempt_not_refunded_and_native_overspend_counts() {
    let mut s = State::default();
    charge(&mut s, "run-1");
    let e = event(
        &s,
        Change::Complete {
            request_id: "other".into(),
            reported_seconds: 2.0,
            observed_seconds: 1.0,
            actual_native_forwards: 0,
        },
    );
    assert!(s.fold(&budget(), &e).is_err());
    let e = event(
        &s,
        Change::Complete {
            request_id: "run-1".into(),
            reported_seconds: 2.0,
            observed_seconds: 1.0,
            actual_native_forwards: 0,
        },
    );
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    assert_eq!(s.native_forwards, 121);
    assert_eq!(s.charged_seconds, 2.0);
    charge(&mut s, "run-2");
    let e = event(
        &s,
        Change::Complete {
            request_id: "run-2".into(),
            reported_seconds: 2.0,
            observed_seconds: 310.0,
            actual_native_forwards: 200,
        },
    );
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    assert_eq!(s.native_forwards, 321);
    assert_eq!(s.charged_seconds, 312.0);
    assert!(
        s.plan(&budget(), Kind::Evaluation, "run-3".into(), json!({}), 121)
            .is_err()
    );
    assert!(
        s.plan(
            &budget(),
            Kind::Verification,
            "verify".into(),
            json!({}),
            121
        )
        .is_ok()
    );
}
#[test]
fn replay_reproduces_cost_and_payload_without_dispatching() {
    let mut s = State::default();
    let mut events = vec![charge(&mut s, "run-1")];
    events.push(event(
        &s,
        Change::Complete {
            request_id: "run-1".into(),
            reported_seconds: 20.0,
            observed_seconds: 19.0,
            actual_native_forwards: 121,
        },
    ));
    s.commit(&budget(), events.last().unwrap(), |_, _| Ok(()))
        .unwrap();
    events.push(event(&s, Change::Overhead { seconds: 3.5 }));
    s.commit(&budget(), events.last().unwrap(), |_, _| Ok(()))
        .unwrap();
    let encoded = serde_json::to_string(&events).unwrap();
    let saved: Vec<Event> = serde_json::from_str(&encoded).unwrap();
    let mut replay = State::default();
    for e in saved {
        replay = replay.fold(&budget(), &e).unwrap().0;
    }
    assert_eq!(replay, s);
    assert_eq!(s.active_seconds(), 23.5);
    assert!(
        s.plan(&budget(), Kind::Evaluation, "run-1".into(), json!({}), 121)
            .is_err()
    );
}
#[test]
fn model_warm_is_charged_and_reserve_is_preserved() {
    let mut s = State::default();
    let e = s
        .plan(
            &budget(),
            Kind::ModelWarm,
            "warm".into(),
            json!({"model":"exact-configured"}),
            0,
        )
        .unwrap();
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    assert_eq!(s.model_calls, 1);
    assert!(
        s.fold(
            &budget(),
            &event(
                &s,
                Change::NeverStarted {
                    request_id: "warm".into()
                }
            )
        )
        .is_err()
    );
    let e = event(
        &s,
        Change::Complete {
            request_id: "warm".into(),
            reported_seconds: 895.0,
            observed_seconds: 895.0,
            actual_native_forwards: 0,
        },
    );
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    let e = s
        .plan(&budget(), Kind::Model, "model".into(), json!({}), 0)
        .unwrap();
    let Change::Charge { operation } = e.change else {
        panic!()
    };
    assert_eq!(operation.timeout_seconds, 5.0);
}

#[test]
fn unanswered_model_cost_is_retained_and_new_attempt_needs_new_identity() {
    let mut s = State::default();
    let e = s
        .plan(
            &budget(),
            Kind::Model,
            "model-1".into(),
            json!({"prompt":"exact"}),
            0,
        )
        .unwrap();
    s.commit(&budget(), &e, |_, _| Ok(())).unwrap();
    let e = event(
        &s,
        Change::Unknown {
            request_id: "model-1".into(),
        },
    );
    assert!(s.commit(&budget(), &e, |_, _| Ok(())).unwrap().is_none());
    assert_eq!(s.charged_seconds, 120.0);
    assert_eq!(s.model_calls, 1);
    assert!(s.pending.is_none());
    assert!(
        s.plan(&budget(), Kind::Model, "model-1".into(), json!({}), 0)
            .is_err()
    );
    assert!(
        s.plan(&budget(), Kind::Model, "model-2".into(), json!({}), 0)
            .is_ok()
    );
}
