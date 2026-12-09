use metaclaw_ado::{
    lattice::{Cache, Dimension, Outcome, Point, Rank, Space},
    lattice_poll,
};
use serde_json::{Value, json};

fn space() -> Space {
    Space::new(vec![
        Dimension {
            name: "x".into(),
            minimum: 0,
            maximum: 4,
            step: 1,
        },
        Dimension {
            name: "y".into(),
            minimum: 100,
            maximum: 140,
            step: 10,
        },
        Dimension {
            name: "spine".into(),
            minimum: 0,
            maximum: 1,
            step: 1,
        },
    ])
    .unwrap()
}
fn point(x: i64, y: i64, spine: i64) -> Point {
    serde_json::from_value(json!({"x":x,"y":y,"spine":spine})).unwrap()
}
fn rank(v: Value) -> Rank {
    serde_json::from_value(v).unwrap()
}
fn poll(step: u32, cache: &Cache) -> lattice_poll::Poll {
    lattice_poll::complete_poll(
        &space(),
        vec!["x".into(), "y".into(), "spine".into()],
        &point(2, 2, 0),
        &rank(json!([5, 4])),
        step,
        cache,
    )
    .unwrap()
}
fn filled(step: u32) -> Cache {
    poll(step, &Cache::new())
        .neighbors
        .iter()
        .map(|n| {
            (
                n.key.clone(),
                Outcome {
                    rank: None,
                    reference: Some("known_failure".into()),
                },
            )
        })
        .collect()
}

#[test]
fn binary_spine_is_polled_at_every_scale_without_clamping_other_axes() {
    for step in [1, 2, 4, 32] {
        let result = poll(step, &Cache::new());
        let spine = result
            .neighbors
            .iter()
            .filter(|n| n.control == "spine")
            .collect::<Vec<_>>();
        assert_eq!(spine.len(), 1);
        assert_eq!(spine[0].axis_step_indices, 1);
        assert_eq!(spine[0].point["spine"], 1);
        assert_eq!(spine[0].direction, 1);
        assert!(
            result
                .skipped_bounds
                .iter()
                .any(|n| n.control == "spine" && n.direction == -1)
        );
        for n in result.neighbors.iter().filter(|n| n.control != "spine") {
            assert_eq!(n.axis_step_indices, i64::from(step).min(4));
            assert_eq!(
                n.point[&n.control],
                2 + i64::from(n.direction) * n.axis_step_indices
            );
        }
    }
    let result = lattice_poll::complete_poll(
        &space(),
        vec!["spine".into()],
        &point(2, 2, 1),
        &rank(json!([5, 4])),
        4,
        &Cache::new(),
    )
    .unwrap();
    assert_eq!(result.neighbors[0].point["spine"], 0);
    assert_eq!(result.neighbors[0].direction, -1);
}

#[test]
fn incomplete_poll_never_selects_even_an_observed_strict_improvement() {
    let mut cache = Cache::new();
    cache.insert(
        "x=4;y=120;spine=0".into(),
        Outcome {
            rank: rank(json!([1, 0])),
            reference: Some("early".into()),
        },
    );
    let result = poll(2, &cache);
    assert!(!result.complete);
    assert!(result.best_improvement.is_none());
    assert_eq!(result.neighbors.len(), 5);
    assert_eq!(result.missing.len(), 4);
    assert_eq!(result.neighbors[0].units, point(4, 120, 0));
}

#[test]
fn complete_poll_selects_best_strict_improvement_not_first_and_keeps_stable_ties() {
    let mut cache = filled(1);
    cache.insert(
        "x=3;y=120;spine=0".into(),
        Outcome {
            rank: rank(json!([4, 0])),
            reference: Some("first_improving".into()),
        },
    );
    cache.insert(
        "x=1;y=120;spine=0".into(),
        Outcome {
            rank: rank(json!([2, 0])),
            reference: Some("best_first_tie".into()),
        },
    );
    cache.insert(
        "x=2;y=110;spine=0".into(),
        Outcome {
            rank: rank(json!([2, 0.])),
            reference: Some("later_equal".into()),
        },
    );
    let result = poll(1, &cache);
    assert!(result.complete && result.missing.is_empty());
    let best = result.best_improvement.unwrap();
    assert_eq!(best.key, "x=1;y=120;spine=0");
    assert_eq!(best.outcome.reference.as_deref(), Some("best_first_tie"));
}

#[test]
fn known_null_failure_completes_a_poll_while_missing_is_uncomputed() {
    let cache = filled(2);
    let result = poll(2, &cache);
    assert!(result.complete && result.best_improvement.is_none());
    assert!(
        result
            .neighbors
            .iter()
            .all(|n| n.outcome.as_ref().unwrap().rank.is_none())
    );
    let mut absent = cache;
    absent.remove("x=4;y=120;spine=0");
    assert!(!poll(2, &absent).complete);
}

#[test]
fn exact_rank_and_center_consistency_gates_are_preserved() {
    let mut cache = filled(1);
    cache.insert(
        "x=3;y=120;spine=0".into(),
        Outcome {
            rank: rank(json!([5, 4])),
            reference: None,
        },
    );
    assert!(poll(1, &cache).best_improvement.is_none());
    cache.insert(
        "x=2;y=120;spine=0".into(),
        Outcome {
            rank: rank(json!([5, 3])),
            reference: None,
        },
    );
    assert!(
        lattice_poll::complete_poll(
            &space(),
            vec!["x".into()],
            &point(2, 2, 0),
            &rank(json!([5, 4])),
            1,
            &cache
        )
        .unwrap_err()
        .contains("Center rank differs")
    );
    cache.remove("x=2;y=120;spine=0");
    cache.get_mut("x=3;y=120;spine=0").unwrap().rank = rank(json!([4]));
    assert!(
        lattice_poll::complete_poll(
            &space(),
            vec!["x".into()],
            &point(2, 2, 0),
            &rank(json!([5, 4])),
            1,
            &cache
        )
        .is_err()
    );
}

#[test]
fn versioned_closed_cache_rejects_unknown_running_and_malformed_requests() {
    let base = json!({"schema":lattice_poll::REQUEST_SCHEMA,"dimensions":[
        {"name":"x","minimum":0,"maximum":4,"step":1}],"controls":["x"],
        "center":{"x":2},"center_rank":[5,4],"step":1,"cache":{}});
    let admitted: lattice_poll::Request = serde_json::from_value(base.clone()).unwrap();
    assert!(!lattice_poll::evaluate(&admitted).unwrap().complete);
    for bad in [
        json!({"rank":null,"ref":null,"status":"running"}),
        json!({"rank":null}),
    ] {
        let mut value = base.clone();
        value["cache"]["x=3"] = bad;
        assert!(serde_json::from_value::<lattice_poll::Request>(value).is_err());
    }
    let mut changed = admitted.clone();
    changed.schema = "unknown/1".into();
    assert!(lattice_poll::evaluate(&changed).is_err());
    let mut changed = admitted.clone();
    changed.step = 0;
    assert!(lattice_poll::evaluate(&changed).is_err());
    let mut value = base;
    value["silently_first_improve"] = json!(true);
    assert!(serde_json::from_value::<lattice_poll::Request>(value).is_err());
}
