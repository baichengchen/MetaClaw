//! Closed-form checks of `metaclaw_lens::planar_metrics` against the
//! reference definitions (analytical.py `_intensity`, `_radar`,
//! `_field_metrics`, `_diagnostic_points`, `_diagnostic_metrics`,
//! `objective_status`). No field solver runs here; every input is explicit.
use metaclaw_lens::planar_metrics::{
    METRIC_BINDINGS, MINIMIZED_METRICS, VectorFields, diagnostic_metrics, diagnostic_points,
    field_metrics, intensity, metric_binding, objective_status, radar,
};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::collections::BTreeMap;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn re(x: f64) -> Complex64 {
    Complex64::new(x, 0.0)
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn number(value: &Value, key: &str) -> f64 {
    value[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} must be a number in {value}"))
}

fn fields(entries: &[(&str, &[[Complex64; 3]])]) -> BTreeMap<String, VectorFields> {
    entries
        .iter()
        .map(|(key, field)| (key.to_string(), field.to_vec()))
        .collect()
}

fn beam(direction: [f64; 3], radius: f64) -> Value {
    json!({"goal": {"kind": "finite_focus", "reference": "world", "direction": direction, "radius_m": radius}})
}

fn scene(objectives: Value) -> Value {
    json!({
        "tx": {"polarization": [[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]},
        "rx": {"polarization": "x"},
        "observation": {"plane": "xz", "origin_m": [0.0, 0.0, 0.03], "range_m": [0.02, 0.5],
                        "lateral_m": [-0.08, 0.08], "grid_shape": [41, 61]},
        "optimization": {"aggregation": "weighted", "objectives": objectives},
    })
}

#[test]
fn intensity_sums_components_and_radar_is_the_unconjugated_reciprocal_product() {
    let field = [[c(1.0, 2.0), c(0.0, -3.0), re(0.5)]];
    assert_eq!(intensity(&field).unwrap(), vec![14.25]);
    // Linear x on transmit, linear y on receive, quarter-wave lag on the other
    // component: the reciprocal (unconjugated) product adds, a Hermitian
    // product would cancel to zero.
    let tx = [[re(1.0), c(0.0, 1.0), re(0.0)]];
    let rx = [[c(0.0, 1.0), re(1.0), re(0.0)]];
    assert_eq!(radar(&tx, &rx).unwrap(), vec![4.0]);
    assert_eq!(radar(&rx, &tx).unwrap(), vec![4.0]);
    // Co-rotating circular polarization on both legs: unit intensity but zero
    // reciprocal two-way response (a conjugated combiner would report one).
    let s = 1.0 / 2f64.sqrt();
    let circular = [[re(s), c(0.0, s), re(0.0)]];
    assert!(close(intensity(&circular).unwrap()[0], 1.0, 1e-15));
    assert_eq!(radar(&circular, &circular).unwrap(), vec![0.0]);
    assert!(radar(&tx, &[]).is_err());
    assert!(intensity(&[[c(f64::NAN, 0.0), re(0.0), re(0.0)]]).is_err());
    assert!(radar(&[[c(0.0, f64::INFINITY), re(0.0), re(0.0)]], &tx).is_err());
}

#[test]
fn field_metrics_keep_declared_weights_and_take_the_first_sampled_peak() {
    let points = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]];
    // Tx intensities [1, 4, 4]: the tie resolves to the first maximum.
    let tx = [
        [re(1.0), re(0.0), re(0.0)],
        [c(0.0, 2.0), re(0.0), re(0.0)],
        [re(0.0), re(2.0), re(0.0)],
    ];
    let rx = [
        [re(3.0), re(0.0), re(0.0)],
        [re(0.5), re(0.0), re(0.0)],
        [re(0.5), re(0.0), re(0.0)],
    ];
    let observed = fields(&[("tx", &tx), ("rx", &rx)]);
    let goal_tx = [[re(2.0), re(0.0), re(0.0)], [re(0.0), c(0.0, 1.0), re(0.0)]];
    let goal_rx = [[re(1.0), re(0.0), re(0.0)], [re(0.0), re(1.0), re(0.0)]];
    let unit = [[re(1.0), re(0.0), re(0.0)], [re(0.0), re(1.0), re(0.0)]];
    let goals = fields(&[
        ("tx", &goal_tx),
        ("rx", &goal_rx),
        ("bare_tx", &unit),
        ("bare_rx", &unit),
    ]);
    let m = field_metrics(&points, &observed, &goals, &[2.0, 0.0]).unwrap();
    assert_eq!(number(&m, "target_intensity"), 8.0);
    assert_eq!(number(&m, "bare_target_intensity"), 2.0);
    assert!(close(
        number(&m, "target_enhancement_dB"),
        10.0 * 4f64.log10(),
        1e-12
    ));
    assert_eq!(number(&m, "two_way_sensitivity"), 8.0);
    assert_eq!(number(&m, "bare_two_way_sensitivity"), 2.0);
    assert!(close(
        number(&m, "two_way_enhancement_dB"),
        10.0 * 4f64.log10(),
        1e-12
    ));
    assert_eq!(number(&m, "receive_sensitivity"), 2.0);
    assert_eq!(m["target_point_intensity"], json!([4.0, 1.0]));
    assert_eq!(m["target_point_two_way"], json!([4.0, 1.0]));
    assert_eq!(m["sampled_peak_m"], json!([0.0, 0.0, 1.0]));
    assert_eq!(number(&m, "sampled_peak_intensity"), 4.0);
    assert_eq!(number(&m, "sampled_peak_rx_intensity"), 9.0);
    for key in ["received_power_W", "gain_dBi", "SNR_dB"] {
        assert!(m[key].is_null(), "{key} must stay null");
    }
    assert_eq!(
        m["normalization"],
        "same unit L2 aperture weights, relative E squared; no absolute source calibration"
    );
    // Doubling the declared weights doubles the sums: no normalization.
    let doubled = field_metrics(&points, &observed, &goals, &[4.0, 0.0]).unwrap();
    assert_eq!(number(&doubled, "target_intensity"), 16.0);
    assert_eq!(number(&doubled, "two_way_sensitivity"), 16.0);
    assert!(close(
        number(&doubled, "target_enhancement_dB"),
        number(&m, "target_enhancement_dB"),
        1e-12
    ));
    // Independent second goal point: its own target and a 0 dB bare ratio.
    let other = field_metrics(&points, &observed, &goals, &[0.0, 1.0]).unwrap();
    assert_eq!(number(&other, "target_intensity"), 1.0);
    assert_eq!(number(&other, "target_enhancement_dB"), 0.0);
    assert_eq!(number(&other, "two_way_enhancement_dB"), 0.0);
    assert!(field_metrics(&points, &observed, &goals, &[1.0]).is_err());
    assert!(field_metrics(&points, &observed, &goals, &[1.0, -1.0]).is_err());
    assert!(field_metrics(&points, &observed, &goals, &[1.0, f64::NAN]).is_err());
    assert!(field_metrics(&[], &observed, &goals, &[1.0, 1.0]).is_err());
    let mut missing = goals.clone();
    missing.remove("bare_rx");
    assert!(field_metrics(&points, &observed, &missing, &[1.0, 1.0]).is_err());
    let short = fields(&[("tx", &tx[..2]), ("rx", &rx)]);
    assert!(field_metrics(&points, &short, &goals, &[1.0, 1.0]).is_err());
}

#[test]
fn diagnostic_points_span_a_17x17_plane_normal_to_the_goal_direction() {
    let centre = [0.1, -0.2, 0.3];
    let (points, radii) =
        diagnostic_points(&json!({}), &beam([0.0, 0.0, 1.0], 0.01), &[centre]).unwrap();
    assert_eq!((points.len(), radii.len()), (289, 289));
    // Normal z, anchor x: axis_x = z x x = y, axis_y = z x y = -x. Sample 0 is
    // (x, y) = (-extent, -extent), hence offset (+extent, -extent, 0).
    assert!(points.iter().all(|p| p[2] == centre[2]));
    assert_eq!(points[0], [centre[0] + 0.03, centre[1] - 0.03, centre[2]]);
    assert_eq!(points[144], centre);
    assert_eq!(radii[144], 0.0);
    assert!(close(radii[0], 0.03 * 2f64.sqrt(), 1e-15));
    assert!((0..289).all(|i| close(radii[i], radii[288 - i], 1e-15)));
    let step = 0.06 / 16.0;
    assert!(close(points[145][1] - centre[1], step, 1e-15));
    assert!(close(points[161][0] - centre[0], -step, 1e-15));
    let (two, _) = diagnostic_points(
        &json!({}),
        &beam([0.0, 0.0, 1.0], 0.01),
        &[centre, [0.0; 3]],
    )
    .unwrap();
    assert_eq!(two.len(), 578);
    assert_eq!(two[289 + 144], [0.0; 3]);
    // Normal x: anchor y, axis_x = x x y = z, axis_y = x x z = -y; x is fixed.
    let (yz, _) = diagnostic_points(&json!({}), &beam([1.0, 0.0, 0.0], 0.002), &[centre]).unwrap();
    assert!(yz.iter().all(|p| p[0] == centre[0]));
    assert!(close(yz[0][2] - centre[2], -0.006, 1e-15));
    assert!(close(yz[0][1] - centre[1], 0.006, 1e-15));
    // A named reference lens rotates the normal with the lens pose (Ry 90: z -> x).
    let spec = json!({"lenses": [{"id": "L", "transform": {"rotation_deg": [0.0, 90.0, 0.0], "position_m": [0.0, 0.0, 0.0]}}]});
    let mut referenced = beam([0.0, 0.0, 1.0], 0.01);
    referenced["goal"]["reference"] = json!("L");
    let (rotated, _) = diagnostic_points(&spec, &referenced, &[centre]).unwrap();
    assert!(rotated.iter().all(|p| close(p[0], centre[0], 1e-15)));
    assert!(diagnostic_points(&json!({}), &beam([0.0, 0.0, 2.0], 0.01), &[centre]).is_err());
    assert!(diagnostic_points(&json!({}), &beam([0.0, 0.0, 1.0], 0.0), &[centre]).is_err());
    assert!(
        diagnostic_points(
            &json!({}),
            &json!({"goal": {"direction": [0.0, 0.0, 1.0]}}),
            &[centre]
        )
        .is_err()
    );
    assert!(diagnostic_points(&json!({}), &beam([0.0, 0.0, 1.0], 0.01), &[]).is_err());
    assert!(
        diagnostic_points(
            &json!({}),
            &beam([0.0, 0.0, 1.0], 0.01),
            &[[f64::NAN, 0.0, 0.0]]
        )
        .is_err()
    );
}

#[test]
fn uniform_disk_metrics_match_the_closed_form_sample_counts() {
    let (_, radii) =
        diagnostic_points(&json!({}), &beam([0.0, 0.0, 1.0], 0.01), &[[0.0; 3]]).unwrap();
    let step = 0.06 / 16.0;
    // Lattice offsets (i, j) step with i^2 + j^2 <= 7.11: 21 samples, sum i^2 + j^2 = 68.
    assert_eq!(radii.iter().filter(|r| **r <= 0.01).count(), 21);
    let uniform = vec![1.0; 289];
    let m = diagnostic_metrics(&uniform, &radii, 0.01, &[1.0]).unwrap();
    assert!(close(
        number(&m, "focal_region_fraction"),
        21.0 / 289.0,
        1e-15
    ));
    assert!(close(
        number(&m, "spot_size_m"),
        2.0 * step * (68.0 / 21.0f64).sqrt(),
        1e-15
    ));
    assert_eq!(number(&m, "sidelobe_ratio"), 1.0);
    assert_eq!(m["diagnostic_sampling"]["shape"], json!([17, 17]));
    assert_eq!(m["diagnostic_sampling"]["span_radius_multiple"], json!(3));
    assert!(m["diagnostic_sampling"]["spot_definition"].is_string());
    // Second goal: one centre sample, zero elsewhere. Weights are used as declared.
    let mut spike = vec![0.0; 289];
    spike[144] = 5.0;
    let mut stacked = uniform.clone();
    stacked.extend(&spike);
    let two = diagnostic_metrics(&stacked, &radii, 0.01, &[0.25, 0.75]).unwrap();
    assert!(close(
        number(&two, "focal_region_fraction"),
        0.25 * 21.0 / 289.0 + 0.75,
        1e-15
    ));
    assert!(close(
        number(&two, "spot_size_m"),
        0.25 * number(&m, "spot_size_m"),
        1e-15
    ));
    assert_eq!(number(&two, "sidelobe_ratio"), 0.25);
    let summed = diagnostic_metrics(&stacked, &radii, 0.01, &[1.0, 1.0]).unwrap();
    assert_eq!(number(&summed, "sidelobe_ratio"), 1.0);
    assert!(close(
        number(&summed, "focal_region_fraction"),
        21.0 / 289.0 + 1.0,
        1e-15
    ));
    // An exterior corner sample at twice the interior level gives ratio two.
    let mut lobed = vec![2.0; 289];
    lobed[0] = 4.0;
    let lobe = diagnostic_metrics(&lobed, &radii, 0.01, &[1.0]).unwrap();
    assert_eq!(number(&lobe, "sidelobe_ratio"), 2.0);
    assert!(diagnostic_metrics(&uniform, &radii, 0.01, &[1.0, 1.0]).is_err());
    assert!(diagnostic_metrics(&uniform, &radii, 1.0, &[1.0]).is_err());
    assert!(diagnostic_metrics(&uniform, &radii, -0.01, &[1.0]).is_err());
    assert!(diagnostic_metrics(&uniform, &radii, 0.01, &[]).is_err());
    let mut negative = uniform.clone();
    negative[3] = -1.0;
    assert!(diagnostic_metrics(&negative, &radii, 0.01, &[1.0]).is_err());
}

#[test]
fn objective_status_marks_unspecified_met_and_not_met_targets() {
    let metrics = json!({"target_intensity": 3.0, "spot_size_m": 0.005, "sidelobe_ratio": 0.5, "two_way_sensitivity": 0.5});
    let spec = scene(json!([
        {"metric": "target_intensity", "weight": 2},
        {"metric": "spot_size_m", "target": 0.01},
        {"metric": "sidelobe_ratio", "target": 0.1, "weight": 0.5},
        {"metric": "two_way_sensitivity", "target": 1, "sense": "minimize"},
    ]));
    let (rows, summary) = objective_status(&spec, &metrics).unwrap();
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 4);
    let statuses: Vec<&str> = rows
        .iter()
        .map(|r| r["target_status"].as_str().unwrap())
        .collect();
    assert_eq!(statuses, ["unspecified", "met", "not_met", "met"]);
    let senses: Vec<&str> = rows.iter().map(|r| r["sense"].as_str().unwrap()).collect();
    assert_eq!(senses, ["maximize", "minimize", "minimize", "minimize"]);
    assert_eq!(rows[0]["target"], Value::Null);
    assert_eq!(rows[0]["weight"], json!(2));
    assert_eq!(rows[1]["weight"], json!(1.0));
    assert_eq!(rows[3]["target"], json!(1.0));
    assert_eq!(rows[2]["value"], json!(0.5));
    assert_eq!(
        rows[0]["binding"],
        metric_binding("target_intensity").unwrap()
    );
    assert_eq!(rows[0]["aggregation"], "weighted");
    assert_eq!(rows[0]["observation"]["offset_m"], json!(0.0));
    assert_eq!(rows[0]["observation"]["explicit_points"], json!(0));
    assert_eq!(rows[0]["observation"]["plane"], "xz");
    assert_eq!(rows[0]["observation"]["grid_shape"], json!([41, 61]));
    assert_eq!(rows[0]["polarization"]["rx_local"], "x");
    assert_eq!(
        rows[0]["polarization"]["tx_local"],
        spec["tx"]["polarization"]
    );
    assert_eq!(
        rows[0]["reference"],
        "identical unit-L2 aperture excitation per beam; relative |E|^2 units; bare comparison uses the same excitation"
    );
    assert_eq!(summary["declared_targets"], json!(3));
    assert_eq!(summary["met"], json!(2));
    assert_eq!(summary["not_met"], json!(1));
    assert_eq!(summary["unspecified"], json!(1));
    assert_eq!(summary["overall"], "not_met");
    // Every declared target met (equality counts) -> met; no targets -> unspecified.
    let (_, all_met) = objective_status(
        &scene(json!([{"metric": "target_intensity", "target": 3.0}])),
        &metrics,
    )
    .unwrap();
    assert_eq!(all_met["overall"], "met");
    let (open_rows, open) = objective_status(
        &scene(json!([{"metric": "target_intensity", "target": null}])),
        &metrics,
    )
    .unwrap();
    assert_eq!(open_rows.as_array().unwrap().len(), 1);
    assert_eq!(open_rows[0]["target_status"], "unspecified");
    assert_eq!(open["overall"], "unspecified");
    assert_eq!(open["declared_targets"], json!(0));
    assert_eq!(open["unspecified"], json!(1));
    let (_, empty) = objective_status(&scene(json!([])), &metrics).unwrap();
    assert_eq!(empty["overall"], "unspecified");
    assert!(
        objective_status(
            &scene(json!([{"metric": "gain_dBi", "target": 1.0}])),
            &metrics
        )
        .is_err()
    );
    assert!(
        objective_status(
            &scene(json!([{"metric": "focus_position_error_m", "target": 1.0}])),
            &metrics
        )
        .is_err()
    );
    assert!(
        objective_status(
            &scene(json!([{"metric": "spot_size_m", "weight": -1.0}])),
            &metrics
        )
        .is_err()
    );
    let mut headless = scene(json!([]));
    headless.as_object_mut().unwrap().remove("observation");
    assert!(objective_status(&headless, &metrics).is_err());
    assert_eq!(METRIC_BINDINGS.len(), 11);
    assert!(
        METRIC_BINDINGS
            .iter()
            .all(|(key, _)| metric_binding(key).is_some())
    );
    assert_eq!(
        MINIMIZED_METRICS,
        ["focus_position_error_m", "spot_size_m", "sidelobe_ratio"]
    );
}
