use metaclaw_ado::{reply, scoring::*, selection::*};
use serde_json::json;

fn experiment() -> Experiment {
    serde_json::from_value(json!({"experiment_id":"e1","diversity_class":"run","summary":"Add legal run","mask_key":"m1:3:AA"})).unwrap()
}
#[test]
fn complete_catalogue_refuses_oversize_duplicates_and_undeclared_regions() {
    let e = experiment();
    assert!(validate(std::slice::from_ref(&e), 1, None).is_ok());
    assert!(validate(&[e.clone(), e.clone()], 1, None).is_err());
    assert!(validate(&[e.clone(), e.clone()], 4096, None).is_err());
    let mut bad = e;
    bad.region_ids = vec!["unlisted".into()];
    assert!(validate(&[bad], 4096, Some(&["actual".into()])).is_err());
}
#[test]
fn malformed_catalogue_never_becomes_legal() {
    let e = experiment();
    let mut rows = vec![];
    let mut v = e.clone();
    v.summary = " ".into();
    rows.push(v);
    let mut v = e.clone();
    v.influence = Some("predicted_success".into());
    rows.push(v);
    let mut v = e.clone();
    v.heuristic_rank = Some(1_000_001);
    rows.push(v);
    let mut v = e.clone();
    v.diversity_class = "/foreign".into();
    rows.push(v);
    for row in rows {
        assert!(validate(&[row], 4096, None).is_err());
    }
    let mut value = serde_json::to_value(e).unwrap();
    value["run_native"] = json!(true);
    assert!(serde_json::from_value::<Experiment>(value).is_err());
}
#[test]
fn score_is_sum_with_lower_frequency_tie_and_strict_acceptance() {
    let objective = Objective {
        targets: vec![
            Target {
                id: "a".into(),
                frequency_hz: 3,
                threshold_db: -10.0,
            },
            Target {
                id: "b".into(),
                frequency_hz: 8,
                threshold_db: -10.0,
            },
        ],
        sample_tolerance_hz: 1,
        min_improvement_db: 1.0,
    };
    let r = score(&[(2, -4.0), (4, -20.0), (8, -8.0)], &objective).unwrap();
    assert_eq!(r.objective, 8.0);
    assert_eq!(r.targets[0].sample_hz, 2);
    assert!(!accepted(8.0, 7.0, 1.0));
    assert!(accepted(8.0, 6.99, 1.0));
    assert_eq!(effect_label(-1.0, 1.0).unwrap(), "inconclusive");
    assert!(score(&[(2, -4.0), (2, -8.0)], &objective).is_err());
    assert!(score(&[(1, -4.0)], &objective).is_err());
    assert!(score(&[(2, f64::NAN)], &objective).is_err());
}
#[test]
fn sixteen_band_samples_require_every_target_and_keep_positive_excess_score() {
    let objective = Objective {
        targets: (0..16)
            .map(|n| Target {
                id: format!("wifi_{n}"),
                frequency_hz: 2_400_000_000 + n * 10_000_000,
                threshold_db: -10.0,
            })
            .collect(),
        sample_tolerance_hz: 0,
        min_improvement_db: 0.001,
    };
    let mut samples: Vec<_> = objective
        .targets
        .iter()
        .map(|t| (t.frequency_hz, -12.0))
        .collect();
    let all = score(&samples, &objective).unwrap();
    assert!(all.all_met);
    assert_eq!(all.targets.len(), 16);
    assert_eq!(all.objective, 0.0);
    samples[15].1 = -9.5;
    let miss = score(&samples, &objective).unwrap();
    assert!(!miss.all_met);
    assert_eq!(miss.objective, 0.5);
    assert!(miss.targets[..15].iter().all(|t| t.met));
    assert!(!miss.targets[15].met);
    assert!(score(&samples[..15], &objective).is_err());
}
#[test]
fn objective_bound_is_exactly_thirty_two_distinct_targets() {
    let mut objective = Objective {
        targets: (0..32)
            .map(|n| Target {
                id: format!("sample_{n}"),
                frequency_hz: 2_400_000_000 + n * 10_000_000,
                threshold_db: -10.0,
            })
            .collect(),
        sample_tolerance_hz: 0,
        min_improvement_db: 0.001,
    };
    assert!(objective.validate().is_ok());
    objective.targets.push(Target {
        id: "sample_32".into(),
        frequency_hz: 2_720_000_000,
        threshold_db: -10.0,
    });
    assert!(objective.validate().is_err());
}
#[test]
fn field_use_requires_actual_bound_current_parent_citation() {
    let mut ctx = reply::Context {
        experiment_ids: vec!["e1".into()],
        ref_ids: vec!["obs:c1".into(), "fe:c1:r1:123".into()],
        field_required: true,
        ..Default::default()
    };
    ctx.citeable
        .insert("e1".into(), vec!["fe:c1:r1:123".into()]);
    let raw = |r: &str| {
        json!({"experiment_id":"e1","evidence_refs":[r],"explanation":"Use observed current parent evidence"}).to_string()
    };
    assert_eq!(
        reply::validate(&raw("obs:c1"), "stop", &ctx)
            .unwrap_err()
            .code,
        "field_citation_missing"
    );
    assert_eq!(
        reply::validate(&raw("fe:c1:r1:123"), "stop", &ctx)
            .unwrap()
            .field_refs_cited
            .len(),
        1
    );
    assert_eq!(
        reply::validate(&raw("fe:c1:r1:123"), "length", &ctx)
            .unwrap_err()
            .code,
        "truncated_output"
    );
}
#[test]
fn beam_drops_failed_and_duplicate_masks_with_stable_order() {
    let rows = vec![
        CandidateScore {
            candidate_id: "a".into(),
            mask_key: "m0".into(),
            status: "evaluated".into(),
            objective: Some(2.0),
        },
        CandidateScore {
            candidate_id: "b".into(),
            mask_key: "m0".into(),
            status: "evaluated".into(),
            objective: Some(1.0),
        },
        CandidateScore {
            candidate_id: "c".into(),
            mask_key: "m1".into(),
            status: "evaluated".into(),
            objective: Some(1.0),
        },
    ];
    let b = beam(&rows, 2).unwrap();
    assert_eq!(b, vec!["b", "c"]);
    assert_eq!(active_parent(&b, &["b".into()], 15), Some("c"));
}
