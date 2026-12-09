use metaclaw_harp::local_coupling::{LocalOperator, invariance::INVARIANCE_LIMIT};
use serde_json::Value;

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn immutable_host_certificate_matches_actual_original_decisions() {
    let original: Value =
        serde_json::from_str(include_str!("fixtures/local-invariance-original-01.json")).unwrap();
    let n = original["n"].as_u64().unwrap() as usize;
    let nh = original["nh"].as_u64().unwrap() as usize;
    let rank = original["rank"].as_u64().unwrap() as usize;
    let dt = original["dt"].as_f64().unwrap();
    for case in original["cases"].as_array().unwrap() {
        let source = floats(&case["source"]);
        let operator = LocalOperator::prepare(
            n,
            nh,
            dt,
            &floats(&case["curl"]),
            &source,
            &floats(&original["loss"]),
        )
        .unwrap();
        let basis = floats(&case["basis"]);
        // All three deliberately satisfy the ordinary 1% basis gate. The
        // roundoff certificate must distinguish the two stricter refusals.
        assert!(operator.qualify_basis(&basis, rank).unwrap().accepted);
        let maps = operator.project(&basis, rank).unwrap();
        let actual = maps.certify_host_invariance();
        assert_eq!(
            actual.is_ok(),
            case["accepted"].as_bool().unwrap(),
            "{}",
            case["name"]
        );
        for (&g, native) in source.iter().zip(floats(&case["native_input"])) {
            assert_eq!(
                f64::from((dt as f32 * g as f32) / 50f32).to_bits(),
                native.to_bits()
            );
        }
        if let Ok(certificate) = actual {
            assert!(certificate.bound_to(&maps));
            assert_eq!(certificate.local_states(), n);
            assert_eq!(certificate.rank(), rank);
            let keys = [
                "orthogonality",
                "complete_input_span",
                "schur_invariant_subspace",
                "old_state_invariant_subspace",
                "installed_old_map",
                "installed_h_map",
                "installed_source_map",
            ];
            for (key, got) in keys.iter().zip(certificate.residuals().values()) {
                let expected = case["receipt"]["residuals"][key].as_f64().unwrap();
                assert!(got <= INVARIANCE_LIMIT);
                // Scalar Rust versus original BLAS preparation roundoff only;
                // the admission threshold itself stays exactly 1e-12.
                assert!(
                    (got - expected).abs() <= 8e-16,
                    "{key}: {got} vs {expected}"
                );
            }
            assert!(case["cached_replay"]["reused"].as_bool().unwrap());
            assert_eq!(
                certificate.residuals().values(),
                maps.certify_host_invariance().unwrap().residuals().values()
            );
        }
    }
}
