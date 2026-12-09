//! Independent high-precision distributed-line loss, including its weak mode.
use metaclaw_circuit::coupling::{
    CouplingResourceLimits,
    coax::{PlanarCoaxControls, UniformCoax, reduce_planar_coax, reduce_planar_coax_with_limits},
};
use serde_json::Value;
#[test]
fn eight_positive_sections_resolve_weak_distributed_loss_without_dropping_skin_poles() {
    let fixture: Value = serde_json::from_str(include_str!(
        "fixtures/coax-planar-modal/golden-subset.json"
    ))
    .unwrap();
    let g: UniformCoax = serde_json::from_value(fixture["geometry"].clone()).unwrap();
    let mut controls = PlanarCoaxControls {
        spectral_terms: 16384,
        projection_shifts_hz: vec![1e8, 2.7e8, 7.3e8, 1.98e9, 5.27e9, 14.01e9],
        sections: 2,
        minimum_hz: 1e8,
        maximum_hz: 14.01e9,
        plan_identity: "source-derived-portable-modal-reference".into(),
    };
    let old = reduce_planar_coax(&g, &controls).unwrap();
    controls.sections = 8;
    assert!(reduce_planar_coax(&g, &controls).is_err());
    let limits = CouplingResourceLimits {
        maximum_passive_states: 256,
        maximum_noise_channels: 256,
    };
    let new = reduce_planar_coax_with_limits(&g, &controls, &limits).unwrap();
    assert_eq!(new.model.states, 207);
    assert_eq!(new.inner.terms.len(), 12);
    assert_eq!(new.outer.terms.len(), 12);
    assert!(new.model.validate().is_err());
    new.model.validate_with_limits(&limits).unwrap();
    let before = old.model.prepare_admittance().unwrap();
    let after = new.model.prepare_admittance_with_limits(&limits).unwrap();
    let mut old_max = 0_f64;
    for row in fixture["rows"].as_array().unwrap() {
        let frequency = row["frequency_hz"].as_f64().unwrap();
        let expected = row["exact_planar_distributed_eigen_admittances_S"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["re"].as_str().unwrap().parse::<f64>().unwrap())
            .collect::<Vec<_>>();
        let a = before.admittance(frequency).unwrap();
        let b = after.admittance(frequency).unwrap();
        let old_common = (a[0] + a[1] + a[2] + a[3]).re / 2.;
        old_max = old_max.max((old_common - expected[0]).abs() / expected[0]);
        let common = (b[0] + b[1] + b[2] + b[3]).re / 2.;
        let differential = (b[0] - b[1] - b[2] + b[3]).re / 2.;
        assert!(
            (common / expected[0] - 1.).abs() <= 0.03,
            "weak loss at{frequency}"
        );
        assert!(
            (differential / expected[1] - 1.).abs() <= 0.03,
            "strong loss at{frequency}"
        );
    }
    assert!(
        old_max > 0.24 && old_max < 0.26,
        "old two-section weak-loss failure must stay visible"
    );
    assert!(
        new.model
            .admit_frequencies_with_limits(&[1e6], &limits)
            .is_err()
    );
    let dc = (new.inner.dc_ohm_m + new.outer.dc_ohm_m) * g.length_m;
    assert!((dc / g.dc_series_resistance_ohm().unwrap() - 1.).abs() < 1e-12);
}
