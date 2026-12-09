use metaclaw_ado::lattice::{self, Dimension, Outcome, Rank, Space, State};
use serde_json::json;
fn space() -> Space {
    Space::new(vec![
        Dimension {
            name: "x".into(),
            minimum: 0,
            maximum: 2,
            step: 1,
        },
        Dimension {
            name: "y".into(),
            minimum: -10,
            maximum: 10,
            step: 10,
        },
    ])
    .unwrap()
}
fn state() -> State {
    State::initial(
        &space(),
        vec!["y".into(), "x".into()],
        serde_json::from_value(json!({"x":1,"y":1})).unwrap(),
        serde_json::from_value(json!([5, 1.])).unwrap(),
        1,
        Some("baseline".into()),
    )
    .unwrap()
}
#[test]
fn precise_rank_order_does_not_round_integers_or_apply_tolerance() {
    let r = |v| serde_json::from_value::<Rank>(v).unwrap();
    assert!(
        lattice::improves(
            &r(json!([9007199254740992_u64])),
            &r(json!([9007199254740993_u64]))
        )
        .unwrap()
    );
    assert!(
        lattice::improves(
            &r(json!([9007199254740992.])),
            &r(json!([9007199254740993_u64]))
        )
        .unwrap()
    );
    assert!(
        !lattice::improves(
            &r(json!([9007199254740993_u64])),
            &r(json!([9007199254740992.]))
        )
        .unwrap()
    );
    assert!(lattice::improves(&r(json!([-1])), &r(json!([-0.5]))).unwrap());
    assert!(lattice::improves(&r(json!([1.])), &r(json!([1.0000000000000002]))).unwrap());
    assert!(lattice::improves(&r(json!([1])), &r(json!([1, 2]))).is_err());
    assert!(!lattice::improves(&None, &r(json!([1]))).unwrap());
}
#[test]
fn exact_replay_rejects_tampering_and_unknown_outcome_cannot_advance() {
    let space = space();
    let initial = state();
    assert_eq!(initial.controls, vec!["x", "y"]);
    let event =
        json!({"kind":"observe","point":{"x":2,"y":1},"outcome":{"rank":[4.,1],"ref":"trial01"}});
    let next = initial.step(&space, &event).unwrap();
    assert_eq!(next.incumbent_key, "x=2;y=0");
    let mut records = vec![
        json!({"kind":"start","start_state":initial,"state_after":initial}),
        event.clone(),
    ];
    records[1]["state_after"] = json!(next);
    assert_eq!(
        lattice::replay(&space, &records).unwrap().incumbent_key,
        next.incumbent_key
    );
    records[1]["state_after"]["incumbent_rank"] = json!([3, 1]);
    assert!(lattice::replay(&space, &records).is_err());
    assert!(initial.step(&space,&json!({"kind":"observe","point":{"x":0,"y":1},"outcome":{"rank":[4,1],"ref":"wrong"}})).is_err());
    assert!(
        initial
            .step(&space, &json!({"kind":"launch","point":{"x":2,"y":1}}))
            .is_err()
    );
    assert!(initial.step(&space, &json!({"kind":"halve"})).is_err());
}
#[test]
fn cached_exhaustion_and_one_restart_terminate_without_a_launch() {
    let space = space();
    let initial = state();
    let mut cache = std::collections::BTreeMap::new();
    for x in 0..3 {
        for y in 0..3 {
            cache.insert(
                space
                    .key(&serde_json::from_value(json!({"x":x,"y":y})).unwrap())
                    .unwrap(),
                Outcome {
                    rank: None,
                    reference: None,
                },
            );
        }
    }
    let final_state = lattice::advance(&space, &initial, &cache, Some(8), false, 100_000).unwrap();
    assert!(final_state.state.converged);
    assert!(final_state.restart_used);
    assert_eq!(final_state.state.restarts, 1);
    assert!(final_state.action.is_none());
    assert!(final_state.events.iter().any(|e| e["kind"] == "skip_bound"));
    assert_eq!(
        lattice::dry_run(&space, &initial, &cache, Some(8)).unwrap(),
        None
    );
}
#[test]
fn invalid_bounds_and_state_prefix_refuse_without_clamping() {
    assert!(
        Space::new(vec![Dimension {
            name: "x".into(),
            minimum: i64::MIN,
            maximum: i64::MAX,
            step: 1
        }])
        .is_err()
    );
    let space = space();
    assert!(
        space
            .indices_from_units(&serde_json::from_value(json!({"x":1,"y":3})).unwrap())
            .is_err()
    );
    let mut s = state();
    s.cursor.pos = 1;
    assert!(s.validate(&space).is_err());
    let mut s = state();
    s.incumbent_key = "foreign".into();
    assert!(s.validate(&space).is_err());
}
