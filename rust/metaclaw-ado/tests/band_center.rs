use metaclaw_ado::band_center::{self, CENTER_INDEX, Objective, SCHEMA};
use metaclaw_ado::band_mean::{self, Band, RankedCandidate, Sample};
use serde_json::{Value, json};

fn objective() -> Objective {
    Objective {
        schema: SCHEMA.into(),
        bands: [
            ("wifi24", 2_400_000_000, 5_000_000),
            ("wifi5", 5_150_000_000, 35_000_000),
            ("wifi6", 5_925_000_000, 60_000_000),
        ]
        .into_iter()
        .map(|(id, start, step)| Band {
            id: id.into(),
            start_hz: start,
            stop_hz: start + 20 * step,
            frequencies_hz: (0..21).map(|n| start + n * step).collect(),
        })
        .collect(),
        mean_threshold_db: -5.0,
        ideal_threshold_db: -10.0,
        passivity_magnitude_tolerance: 1e-6,
        center_target_db: -10.0,
        edge_contrast_db: 2.0,
        center_window_samples: 1,
        neighbor_prominence_db: 0.01,
    }
}
fn x(index: usize) -> f64 {
    (index as f64 - CENTER_INDEX as f64) / CENTER_INDEX as f64
}
fn samples(objective: &Objective, curves: &[Vec<f64>; 3]) -> Vec<Sample> {
    objective
        .bands
        .iter()
        .zip(curves)
        .flat_map(|(band, values)| {
            band.frequencies_hz
                .iter()
                .zip(values)
                .map(|(&frequency_hz, db)| Sample {
                    frequency_hz,
                    s11: [10_f64.powf(db / 20.0), 0.0],
                })
        })
        .collect()
}
fn curves(function: impl Fn(usize) -> f64) -> [Vec<f64>; 3] {
    let one = (0..21).map(function).collect::<Vec<_>>();
    [one.clone(), one.clone(), one]
}
fn bowl() -> [Vec<f64>; 3] {
    curves(|index| -12.0 + 3.0 * x(index).powi(2))
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

#[test]
fn centered_bowl_has_explicit_flags_and_old_flags_keep_their_meaning() {
    let objective = objective();
    let result = band_center::score(&samples(&objective, &bowl()), &objective).unwrap();
    assert!(result.acceptable && result.dip_locations_met && result.endpoint_contrasts_met);
    assert!(
        result.centered_mean_matching
            && result.exact_center_depth_met
            && result.full_center_targets_met
    );
    assert!(result.bowl_target_met);
    assert!(!result.ideal); // Endpoints are -9dB, so the old all-sample ideal is false.
    assert_eq!(result.rank[..3], [0.0, 0.0, 0.0]);
    close(result.rank[3], -12.0);
    for (band, center) in result
        .bands
        .iter()
        .zip([2_450_000_000, 5_500_000_000, 6_525_000_000])
    {
        assert_eq!(band.center_frequency_hz, center);
        assert_eq!(band.minimum_index, CENTER_INDEX);
        assert_eq!(band.minimum_offset_hz, 0);
        close(band.center_s11_db, -12.0);
        close(band.left_endpoint_contrast_db, 3.0);
        close(band.right_endpoint_contrast_db, 3.0);
        assert_eq!(band.shape_points.len(), 21);
    }
    let json = serde_json::to_value(result).unwrap();
    assert!(json["bands"][0].get("mean_s11_db").is_some());
    assert!(json["bands"][0].get("matching").is_none());
    assert_eq!(json["bands"][0]["points"].as_array().unwrap().len(), 21);
}

#[test]
fn flat_matched_trace_is_not_a_center_dip() {
    let objective = objective();
    let result = band_center::score(&samples(&objective, &curves(|_| -12.0)), &objective).unwrap();
    assert!(result.acceptable && result.ideal && result.exact_center_depth_met);
    assert!(
        !result.dip_locations_met && !result.full_center_targets_met && !result.bowl_target_met
    );
    for band in &result.bands {
        assert_eq!(band.minimum_index, 0); // Stable lower-frequency tie.
        assert!(!band.minimum_is_interior);
        assert_eq!(band.local_left_prominence_db, None);
        assert_eq!(band.local_right_prominence_db, None);
    }
    close(result.rank[1], 2.0);
}

#[test]
fn monotone_endpoint_curves_receive_continuous_guidance_before_argmin_moves() {
    let objective = objective();
    let mut a = bowl();
    let mut b = bowl();
    a[0] = (0..21).map(|index| -8.0 + 3.0 * x(index)).collect();
    b[0] = (0..21).map(|index| -8.0 + 2.8 * x(index)).collect();
    let old = band_center::score(&samples(&objective, &a), &objective).unwrap();
    let new = band_center::score(&samples(&objective, &b), &objective).unwrap();
    assert_eq!(old.bands[0].minimum_index, 0);
    assert_eq!(new.bands[0].minimum_index, 0);
    assert!(old.acceptable && new.acceptable);
    close(old.rank[1], 5.0);
    close(new.rank[1], 4.8);
    let selected = band_mean::select_best(&[
        RankedCandidate {
            id: "old".into(),
            rank: old.lattice_rank().unwrap(),
        },
        RankedCandidate {
            id: "new".into(),
            rank: new.lattice_rank().unwrap(),
        },
    ])
    .unwrap()
    .unwrap();
    assert_eq!(selected.id, "new");
}

#[test]
fn allowed_one_sample_shift_does_not_mislabel_exact_center_depth() {
    let objective = objective();
    let shifted = curves(|index| -6.0 - 8.0 * (-((x(index) - 0.1) / 0.3).powi(2)).exp());
    let result = band_center::score(&samples(&objective, &shifted), &objective).unwrap();
    assert!(result.full_center_targets_met && result.centered_mean_matching);
    assert!(!result.bowl_target_met); // Stronger guide still prefers the exact midpoint.
    for (band, step) in result.bands.iter().zip([5_000_000, 35_000_000, 60_000_000]) {
        assert_eq!(band.minimum_index, 11);
        assert_eq!(band.minimum_offset_samples, 1);
        assert_eq!(band.minimum_offset_hz, step);
        assert!(band.minimum_s11_db < band.center_s11_db);
        assert!(band.center_s11_db <= -10.0);
        assert!(band.local_minimum_met);
    }
    let outside = curves(|index| -6.0 - 8.0 * (-((x(index) - 0.2) / 0.3).powi(2)).exp());
    let outside = band_center::score(&samples(&objective, &outside), &objective).unwrap();
    assert!(outside.exact_center_depth_met);
    assert!(!outside.dip_locations_met && !outside.full_center_targets_met);

    let adjacent_deep = curves(|index| match index {
        10 => -9.5,
        11 => -11.0,
        12 => -9.0,
        _ => -8.0,
    });
    let adjacent_deep =
        band_center::score(&samples(&objective, &adjacent_deep), &objective).unwrap();
    assert!(adjacent_deep.centered_mean_matching);
    assert!(!adjacent_deep.exact_center_depth_met && !adjacent_deep.full_center_targets_met);
    close(adjacent_deep.bands[0].center_depth_deficit_db, 0.5);
}

#[test]
fn endpoint_contrast_is_relative_to_the_observed_dip_not_the_exact_center() {
    let objective = objective();
    let shifted = curves(|index| match index {
        9 => -9.9,
        10 => -10.1,
        11 => -11.0,
        12 => -10.0,
        _ => -8.5,
    });
    let result = band_center::score(&samples(&objective, &shifted), &objective).unwrap();
    assert!(result.full_center_targets_met);
    assert!(!result.bowl_target_met);
    for band in result.bands {
        assert_eq!(band.minimum_index, 11);
        close(band.left_endpoint_contrast_db, 2.5);
        close(band.right_endpoint_contrast_db, 2.5);
        let endpoint_minus_exact_center = band.matching.points[0].s11_db - band.center_s11_db;
        close(endpoint_minus_exact_center, 1.6);
        assert!(endpoint_minus_exact_center < objective.edge_contrast_db);
        assert!(band.endpoint_contrast_met && band.exact_center_depth_met);
    }
}

#[test]
fn prominence_is_checked_at_the_global_minimum_and_shallow_notches_refuse() {
    let objective = objective();
    let shallow = curves(|index| match index {
        10 => -12.0,
        9 | 11 => -11.999,
        _ => -8.0,
    });
    let score = band_center::score(&samples(&objective, &shallow), &objective).unwrap();
    assert!(score.acceptable && score.exact_center_depth_met && score.endpoint_contrasts_met);
    assert!(!score.dip_locations_met);
    assert!(score.bands[0].minimum_within_center_window);
    assert!(!score.bands[0].local_minimum_met);
}

#[test]
fn per_band_mean_feasibility_remains_primary_and_cannot_be_pooled() {
    let objective = objective();
    let mut bad = bowl();
    bad[1] = (0..21).map(|index| -4.0 + 2.0 * x(index).powi(2)).collect();
    let bad = band_center::score(&samples(&objective, &bad), &objective).unwrap();
    assert!(!bad.acceptable && !bad.full_center_targets_met);
    assert!(bad.rank[0] > 0.0);
    let good = band_center::score(&samples(&objective, &curves(|_| -12.0)), &objective).unwrap();
    let selected = band_mean::select_best(&[
        RankedCandidate {
            id: "bad".into(),
            rank: bad.lattice_rank().unwrap(),
        },
        RankedCandidate {
            id: "good".into(),
            rank: good.lattice_rank().unwrap(),
        },
    ])
    .unwrap()
    .unwrap();
    assert_eq!(selected.id, "good");
}

#[test]
fn mean_squared_rank_has_three_depth_and_sixty_three_bowl_terms() {
    let objective = objective();
    let result = band_center::score(&samples(&objective, &curves(|_| -8.0)), &objective).unwrap();
    let bowl_squares = (0..21)
        .map(|index| (2.0 * x(index).powi(2)).powi(2))
        .sum::<f64>();
    close(
        result.rank[2],
        (3.0 * 2.0_f64.powi(2) + 3.0 * bowl_squares) / 66.0,
    );
    close(result.rank[3], -8.0);
}

#[test]
fn phase_and_all_native_admission_refusals_are_reused() {
    let objective = objective();
    let original = samples(&objective, &bowl());
    let mut phased = original.clone();
    for point in &mut phased {
        point.s11 = [point.s11[0] * 0.6, point.s11[0] * 0.8];
    }
    let a = band_center::score(&original, &objective).unwrap();
    let b = band_center::score(&phased, &objective).unwrap();
    for (left, right) in a.rank.iter().zip(b.rank) {
        close(*left, right);
    }
    assert_eq!(b.bands[0].matching.points[0].s11, phased[0].s11);
    let mut invalid = vec![original[..62].to_vec()];
    for s11 in [
        [0.0, 0.0],
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [f64::MIN_POSITIVE / 2.0, 0.0],
        [1.000002, 0.0],
    ] {
        let mut values = original.clone();
        values[0].s11 = s11;
        invalid.push(values);
    }
    let mut wrong = original.clone();
    wrong.swap(2, 3);
    invalid.push(wrong);
    let mut wrong = original.clone();
    wrong[2].frequency_hz += 1;
    invalid.push(wrong);
    for values in invalid {
        assert!(band_center::score(&values, &objective).is_err());
    }
}

#[test]
fn closed_objective_refuses_missing_or_changed_center_contract() {
    let original = objective();
    let mut invalid = Vec::new();
    let mut v = original.clone();
    v.schema = band_mean::SCHEMA.into();
    invalid.push(v);
    let mut v = original.clone();
    v.bands[0].frequencies_hz[10] += 1;
    invalid.push(v);
    let mut v = original.clone();
    v.bands[0].stop_hz += 1;
    v.bands[0].frequencies_hz[20] += 1;
    invalid.push(v);
    for field in [0, 1] {
        for value in [0.0, -1.0, 1e-320, f64::INFINITY, f64::NAN, 100.01] {
            let mut v = original.clone();
            if field == 0 {
                v.edge_contrast_db = value;
            } else {
                v.neighbor_prominence_db = value;
            }
            invalid.push(v);
        }
    }
    let mut v = original.clone();
    v.center_window_samples = 10;
    invalid.push(v);
    for value in [-101.0, -4.0, f64::NAN, f64::INFINITY] {
        let mut v = original.clone();
        v.center_target_db = value;
        invalid.push(v);
    }
    for value in invalid {
        assert!(value.validate().is_err());
    }
    let mut json = serde_json::to_value(original).unwrap();
    json["unknown"] = json!(true);
    assert!(serde_json::from_value::<Objective>(json).is_err());
}

#[test]
fn equivalent_whole_hz_formats_remain_equivalent_and_frequency_drift_refuses() {
    let objective = objective();
    let mut json = serde_json::to_value(&objective).unwrap();
    for band in json["bands"].as_array_mut().unwrap() {
        for key in ["start_hz", "stop_hz"] {
            band[key] = json!(band[key].as_u64().unwrap() as f64);
        }
        for value in band["frequencies_hz"].as_array_mut().unwrap() {
            *value = json!(value.as_u64().unwrap() as f64);
        }
    }
    let encoded = serde_json::to_string(&json)
        .unwrap()
        .replace("2400000000.0", "2.4e9");
    let equivalent: Objective = serde_json::from_str(&encoded).unwrap();
    assert_eq!(objective, equivalent);
    for value in [json!(2_450_000_000.5), json!(1e-320), Value::Null] {
        let mut wrong = json.clone();
        wrong["bands"][0]["frequencies_hz"][10] = value;
        assert!(serde_json::from_value::<Objective>(wrong).is_err());
    }
}
