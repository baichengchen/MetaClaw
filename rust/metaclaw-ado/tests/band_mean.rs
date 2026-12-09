use metaclaw_ado::band_mean::{self, Band, Objective, RankedCandidate, SCHEMA, Sample};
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
            stop_hz: start + step * 20,
            frequencies_hz: (0..21).map(|n| start + step * n).collect(),
        })
        .collect(),
        mean_threshold_db: -5.0,
        ideal_threshold_db: -10.0,
        passivity_magnitude_tolerance: 1e-6,
    }
}
fn samples(objective: &Objective, dbs: [f64; 3]) -> Vec<Sample> {
    objective
        .bands
        .iter()
        .zip(dbs)
        .flat_map(|(band, db)| {
            band.frequencies_hz.iter().map(move |&frequency_hz| Sample {
                frequency_hz,
                s11: [10_f64.powf(db / 20.0), 0.0],
            })
        })
        .collect()
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

#[test]
fn arithmetic_db_means_are_not_log_mean_power_and_flags_are_distinct() {
    let objective = objective();
    let mut values = samples(&objective, [-8., -8., -8.]);
    // One -20 dB sample and twenty -4.5 dB samples average -5.238095 dB.
    // Mean reflected power converted to dB is only about -4.706 dB.
    for (n, sample) in values[..21].iter_mut().enumerate() {
        sample.s11 = [
            10_f64.powf(if n == 0 { -20. / 20. } else { -4.5 / 20. }),
            0.,
        ];
    }
    let result = band_mean::score(&values, &objective).unwrap();
    close(result.bands[0].mean_s11_db, (-20. - 4.5 * 20.) / 21.);
    let log_mean_power = 10. * ((0.01 + 20. * 10_f64.powf(-4.5 / 10.)) / 21.).log10();
    assert!(log_mean_power > -5.);
    assert!(result.acceptable);
    assert!(!result.ideal);
    close(result.bands[0].worst_s11_db, -4.5);
    assert_eq!(result.rank[0], 0.);
}

#[test]
fn pooled_average_cannot_hide_one_failed_band() {
    let objective = objective();
    let result = band_mean::score(&samples(&objective, [-15., -4., -15.]), &objective).unwrap();
    assert!(!result.acceptable);
    close(result.rank[0], 1.);
    assert!(result.rank[3] < -5.);
    let mut pooled = objective.clone();
    pooled.bands[0].stop_hz = objective.bands[2].stop_hz;
    pooled.bands[0].frequencies_hz = objective
        .bands
        .iter()
        .flat_map(|band| band.frequencies_hz.iter().copied())
        .collect();
    pooled.bands.truncate(1);
    assert!(pooled.validate().is_err());
}

#[test]
fn ideal_requires_every_sample_even_when_band_mean_is_excellent() {
    let objective = objective();
    let mut values = samples(&objective, [-20., -20., -20.]);
    values[44].s11 = [10_f64.powf(-3. / 20.), 0.];
    let result = band_mean::score(&values, &objective).unwrap();
    assert!(result.acceptable);
    assert!(!result.ideal);
    close(result.rank[1], 7.);
    close(result.rank[2], 49. / 63.);
    assert!(result.bands[2].mean_s11_db < -10.);
}

#[test]
fn threshold_boundaries_do_not_add_hidden_acceptance_margin() {
    let objective = objective();
    let at_mean = band_mean::score(&samples(&objective, [-5., -5., -5.]), &objective).unwrap();
    assert!(at_mean.acceptable);
    assert!(!at_mean.ideal);
    let above = band_mean::score(&samples(&objective, [-5., -4.999999, -5.]), &objective).unwrap();
    assert!(!above.acceptable);
    let ideal = band_mean::score(&samples(&objective, [-10., -10., -10.]), &objective).unwrap();
    assert!(ideal.ideal);
    assert_eq!(ideal.rank[..3], [0., 0., 0.]);
}

#[test]
fn complex_phase_is_preserved_and_does_not_change_matching() {
    let objective = objective();
    let mut values = samples(&objective, [-8., -12., -15.]);
    for sample in &mut values {
        let magnitude = sample.s11[0];
        sample.s11 = [magnitude * 0.6, magnitude * 0.8];
    }
    let result = band_mean::score(&values, &objective).unwrap();
    for (band, expected) in result.bands.iter().zip([-8., -12., -15.]) {
        close(band.mean_s11_db, expected);
    }
    assert_eq!(result.bands[0].points[0].s11, values[0].s11);
}

#[test]
fn exact_roster_refuses_missing_extra_duplicate_reordered_and_out_of_band_samples() {
    let objective = objective();
    let original = samples(&objective, [-8.; 3]);
    let mut cases = vec![original[..62].to_vec()];
    let mut changed = original.clone();
    changed.push(original[62].clone());
    cases.push(changed);
    let mut changed = original.clone();
    changed[3] = changed[2].clone();
    cases.push(changed);
    let mut changed = original.clone();
    changed.swap(1, 2);
    cases.push(changed);
    let mut changed = original.clone();
    changed[24].frequency_hz = 4_000_000_000;
    cases.push(changed);
    let mut changed = original.clone();
    changed[24].frequency_hz += 1;
    cases.push(changed);
    for case in cases {
        assert!(band_mean::score(&case, &objective).is_err());
    }
}

#[test]
fn malformed_objectives_and_unsupported_contracts_refuse() {
    let original = objective();
    let mut cases = vec![];
    let mut v = original.clone();
    v.schema = "metaclaw.band-mean-objective/0".into();
    cases.push(v);
    let mut v = original.clone();
    v.bands[2].id = v.bands[1].id.clone();
    cases.push(v);
    let mut v = original.clone();
    v.bands.swap(0, 1);
    cases.push(v);
    let mut v = original.clone();
    v.bands[1].start_hz = v.bands[0].stop_hz;
    cases.push(v);
    let mut v = original.clone();
    v.bands[0].frequencies_hz.pop();
    cases.push(v);
    let mut v = original.clone();
    v.bands[0].frequencies_hz[0] += 1;
    cases.push(v);
    let mut v = original.clone();
    v.bands[0].frequencies_hz[5] = v.bands[0].frequencies_hz[4];
    cases.push(v);
    let mut v = original.clone();
    v.mean_threshold_db = f64::NAN;
    cases.push(v);
    let mut v = original.clone();
    v.ideal_threshold_db = -4.;
    cases.push(v);
    let mut v = original.clone();
    v.passivity_magnitude_tolerance = -1.;
    cases.push(v);
    let mut v = original.clone();
    v.passivity_magnitude_tolerance = f64::INFINITY;
    cases.push(v);
    for case in cases {
        assert!(case.validate().is_err());
    }
    let mut encoded = serde_json::to_value(original).unwrap();
    encoded["pool_bands"] = json!(true);
    assert!(serde_json::from_value::<Objective>(encoded).is_err());
}

#[test]
fn nonfinite_zero_overflow_and_subnormal_magnitudes_refuse_without_floor() {
    let objective = objective();
    for invalid in [
        [f64::NAN, 0.],
        [0., f64::INFINITY],
        [0., 0.],
        [f64::MAX, f64::MAX],
        [f64::from_bits(1), 0.],
    ] {
        let mut values = samples(&objective, [-8.; 3]);
        values[0].s11 = invalid;
        assert!(band_mean::score(&values, &objective).is_err());
    }
}

#[test]
fn explicit_magnitude_passivity_tolerance_is_not_db_or_clipping() {
    let objective = objective();
    let limit = 1. + objective.passivity_magnitude_tolerance;
    let mut values = samples(&objective, [-8.; 3]);
    values[0].s11 = [limit, 0.];
    let result = band_mean::score(&values, &objective).unwrap();
    assert_eq!(result.bands[0].points[0].magnitude, limit);
    assert!(result.bands[0].points[0].s11_db > 0.);
    values[0].s11 = [f64::from_bits(limit.to_bits() + 1), 0.];
    assert!(band_mean::score(&values, &objective).is_err());
}

#[test]
fn equivalent_json_numeric_formats_preserve_hz_and_threshold_identity() {
    let encoded = serde_json::to_string(&objective()).unwrap();
    let alternative = encoded
        .replace("2400000000", "2.4e9")
        .replace("-5.0", "-5e0");
    assert_eq!(
        serde_json::from_str::<Objective>(&encoded).unwrap(),
        serde_json::from_str::<Objective>(&alternative).unwrap()
    );
    let integer =
        serde_json::from_str::<Sample>("{\"frequency_hz\":2400000000,\"s11\":[0.3,0.4]}").unwrap();
    for literal in ["2.4e9", "2400000000.0"] {
        let alternative = format!("{{\"frequency_hz\":{literal},\"s11\":[3e-1,4e-1]}}");
        assert_eq!(
            integer,
            serde_json::from_str::<Sample>(&alternative).unwrap()
        );
    }
    for literal in ["2400000000.5", "0", "-1", "\"2.4GHz\""] {
        assert!(
            serde_json::from_str::<Sample>(&format!(
                "{{\"frequency_hz\":{literal},\"s11\":[0.3,0.4]}}"
            ))
            .is_err()
        );
    }
}

#[test]
fn stable_selection_prioritizes_mean_feasibility_and_keeps_null_outcomes_ineligible() {
    let rows: Vec<RankedCandidate> = serde_json::from_value(json!([
        {"id":"failed","rank":null},{"id":"poor_mean","rank":[0.1,0,0,-12]},
        {"id":"first","rank":[0,6,12,-9]},{"id":"tie","rank":[0,6,12,-9]}
    ]))
    .unwrap();
    assert_eq!(band_mean::select_best(&rows).unwrap().unwrap().id, "first");
    let mut duplicate = rows.clone();
    duplicate.push(rows[2].clone());
    assert!(band_mean::select_best(&duplicate).is_err());
    let mut malformed = rows;
    malformed[0].rank = Some(vec![json!(1).as_number().unwrap().clone()]);
    assert!(band_mean::select_best(&malformed).is_err());
    assert!(band_mean::select_best(&[]).unwrap().is_none());
}

#[test]
fn retained_source_replay_when_explicitly_provided() {
    let Ok(path) = std::env::var("METACLAW_BAND_MEAN_RETAINED_SOURCE") else {
        eprintln!("External retained-source replay not requested; no source file was opened");
        return;
    };
    let source: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let objective = objective();
    let values: Vec<_> = source["rf"]["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .zip(source["rf"]["s11"].as_array().unwrap())
        .map(|(hz, s11)| {
            serde_json::from_value::<Sample>(json!({"frequency_hz":hz,"s11":s11})).unwrap()
        })
        .collect();
    let result = band_mean::score(&values, &objective).unwrap();
    for (band, expected) in
        result
            .bands
            .iter()
            .zip([-8.048737867125173, -4.917649894031443, -10.88298610396577])
    {
        close(band.mean_s11_db, expected);
    }
    assert_eq!(
        result
            .bands
            .iter()
            .map(|band| band.acceptable)
            .collect::<Vec<_>>(),
        [true, false, true]
    );
    close(result.rank[0], 0.082350105968557);
    assert!(!result.acceptable && !result.ideal);
    assert_eq!(result.lattice_rank().unwrap().unwrap().len(), 4);
}
