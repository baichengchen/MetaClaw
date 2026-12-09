use metaclaw_harp::local_coupling::float64::Operator as LocalOperator;
use serde_json::Value;
fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/local-mode-preparation-01.json")).unwrap()
}
#[test]
fn fp64_svd_selects_original_complete_interface_subspace_and_refuses_false_reduction() {
    let v = fixture();
    for case in v["bases"].as_array().unwrap() {
        let n = case["n"].as_u64().unwrap() as usize;
        let op = LocalOperator::prepare(
            n,
            case["nh"].as_u64().unwrap() as usize,
            case["dt"].as_f64().unwrap(),
            &floats(&case["curl"]),
            &floats(&case["source"]),
            &floats(&case["loss"]),
        )
        .unwrap();
        let result = op.select_basis(true).unwrap();
        assert_eq!(
            result.rank(),
            case["selected_rank"].as_u64().unwrap() as usize
        );
        assert_eq!(
            result.numerical_rank(),
            case["numerical_rank"].as_u64().unwrap() as usize
        );
        for (&a, b) in result
            .singular_values()
            .iter()
            .zip(floats(&case["singular_values"]))
        {
            assert!(
                (a - b).abs() <= 1e-12,
                "{} singular {a:.17e} != {b:.17e}; actual {:?}",
                case["name"],
                result.singular_values()
            );
        }
        let expected = floats(&case["selected_projector"]);
        for i in 0..n {
            for j in 0..n {
                let value: f64 = (0..result.rank())
                    .map(|q| {
                        result.basis()[i * result.rank() + q]
                            * result.basis()[j * result.rank() + q]
                    })
                    .sum();
                assert!(
                    (value - expected[i * n + j]).abs() < 1e-10,
                    "{} projector {i},{j}",
                    case["name"]
                );
            }
        }
        let trials = case["trials"].as_array().unwrap();
        assert_eq!(result.trials().len(), trials.len());
        for (actual, expected) in result.trials().iter().zip(trials) {
            assert_eq!(actual.rank, expected["rank"].as_u64().unwrap() as usize);
            assert_eq!(actual.accepted, expected["accepted"].as_bool().unwrap());
            assert!(actual.minimum_schur_eigenvalue > 0.);
        }
        assert_eq!(result.maps().unwrap().rank(), result.rank());
        let mut false_basis = vec![0.; n];
        false_basis[0] = 1.;
        assert!(!op.qualify_basis(&false_basis, 1).unwrap().accepted);
    }
}
