#![cfg(all(feature = "flexible-numerics", target_os = "windows"))]
use metaclaw_rfdesign::flexible_surface::{
    C,
    assembly::{Plan, Prepared},
    compressed::{Grouping, StoredBlock},
    factor, ilu, preconditioner,
};
use serde_json::json;
const BUDGET: usize = 512 * 1024 * 1024;
fn prepared(policy: &str) -> Prepared {
    let grouping = Grouping {
        order: vec![2, 0, 1, 5, 3, 4],
        groups: vec![vec![2, 0, 1], vec![5, 3, 4]],
        bounds: vec![([0.; 3], [1.; 3]), ([4.; 3], [5.; 3])],
    };
    let plan = if [preconditioner::POLICY, preconditioner::DIRECT_POLICY].contains(&policy) {
        Plan::Band(
            preconditioner::plan(&preconditioner::PlanInput {
                group_sizes: &[3, 3],
                bounds: &grouping.bounds,
                n: 6,
                budget: BUDGET,
                operator_upper: 4096,
                persistent: 1024,
                restart: 4,
                thickness: 0.,
                operation_workspace: 1024,
                direct_blocks: policy == preconditioner::DIRECT_POLICY,
            })
            .unwrap(),
        )
    } else {
        Plan::Ilu(
            ilu::plan(&ilu::PlanInput {
                group_sizes: &[3, 3],
                bounds: &grouping.bounds,
                n: 6,
                budget: BUDGET,
                operator_upper: 4096,
                persistent: 1024,
                restart: 4,
                minimum_separation_m: 0.,
                operation_workspace: 1024,
            })
            .unwrap(),
        )
    };
    let mut blocks = Vec::new();
    for (i, rows) in grouping.groups.iter().enumerate() {
        for (j, columns) in grouping.groups.iter().enumerate() {
            blocks.push(StoredBlock {
                rows: rows.clone(),
                columns: columns.clone(),
                left: rows
                    .iter()
                    .flat_map(|r| {
                        columns.iter().map(move |c| {
                            if r == c {
                                C(4. + *r as f64, 0.2)
                            } else {
                                C(0.1 + (*r + *c) as f64 * 0.01, 0.03)
                            }
                        })
                    })
                    .collect(),
                right: None,
                rank: 3,
                near: i == j,
                preconditioner: plan.mask()[2 * i + j],
                discarded_relative_frobenius: 0.,
            });
        }
    }
    Prepared {
        blocks,
        grouping,
        plan,
        stored_bytes: 4096,
        reserved_workspace_bytes: 1024,
        runtime_reserve: 1024,
        diagnostics: json!({}),
    }
}
fn rhs() -> Vec<C> {
    (0..6).map(|i| C(1. + i as f64, 0.3)).collect()
}
#[test]
fn both_band_routes_keep_original_probe_and_explicit_owner_contract() {
    let mut values = Vec::new();
    for policy in [preconditioner::POLICY, preconditioner::DIRECT_POLICY] {
        let p = prepared(policy);
        let mut f = factor::build(&p, policy, BUDGET, &rhs(), &|| false).unwrap();
        assert_eq!(f.diagnostics()["preconditioner_policy"], policy);
        let probes = f.diagnostics()["preconditioner_inverse_probes"]
            .as_array()
            .unwrap();
        assert_eq!(probes.len(), 4);
        for probe in probes {
            assert!(
                probe["near_matrix_inverse_relative_defect"]
                    .as_f64()
                    .unwrap()
                    < 1e-12
            );
        }
        values.push(f.solve(&rhs(), &|| false).unwrap());
        assert!(f.retained_bytes > 0);
        assert_eq!(f.close().unwrap()["closed"], true);
        assert_eq!(f.retained_bytes, 0);
        assert!(f.solve(&rhs(), &|| false).is_err());
        assert_eq!(f.close().unwrap()["already_closed"], true);
    }
    assert!(
        values[0]
            .iter()
            .zip(&values[1])
            .any(|(a, b)| (*a - *b).abs() > 1e-5),
        "near v5 and full-band v6 must not be aliases"
    );
}
#[test]
fn factor_rejects_plan_policy_mask_inventory_and_job_budget_mismatches() {
    let mut p = prepared(preconditioner::POLICY);
    assert!(factor::build(&p, preconditioner::DIRECT_POLICY, BUDGET, &rhs(), &|| false).is_err());
    assert!(factor::build(&p, preconditioner::POLICY, 4096, &rhs(), &|| false).is_err());
    p.blocks[0].preconditioner = false;
    assert!(factor::build(&p, preconditioner::POLICY, BUDGET, &rhs(), &|| false).is_err());
    p.blocks[0].preconditioner = true;
    if let Plan::Band(plan) = &mut p.plan {
        plan.nnz += 1;
    }
    assert!(factor::build(&p, preconditioner::POLICY, BUDGET, &rhs(), &|| false).is_err());
    assert_eq!(
        factor::build(&p, preconditioner::POLICY, BUDGET, &rhs(), &|| true)
            .err()
            .unwrap()
            .code,
        "cancelled"
    );
}
#[test]
fn sparse_policy_requires_its_actual_packaged_capability() {
    let p = prepared(ilu::BASE);
    #[cfg(feature = "flexible-superlu")]
    for policy in [
        ilu::BASE,
        ilu::EQUILIBRATED,
        ilu::SHIFTED[0].0,
        ilu::SHIFTED[1].0,
        ilu::SHIFTED[2].0,
    ] {
        let before = ilu::live_native_owners();
        let mut f = factor::build(&p, policy, BUDGET, &rhs(), &|| false).unwrap();
        assert_eq!(f.diagnostics()["preconditioner_policy"], policy);
        assert_eq!(
            f.diagnostics()["preconditioner_inverse_probes"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert!(
            f.solve(&rhs(), &|| false)
                .unwrap()
                .iter()
                .all(|v| v.finite())
        );
        let close = f.close().unwrap();
        assert_eq!(close["native"]["allocations"]["remaining_allocations"], 0);
        assert_eq!(ilu::live_native_owners(), before);
    }
    #[cfg(not(feature = "flexible-superlu"))]
    assert!(
        factor::build(&p, ilu::BASE, BUDGET, &rhs(), &|| false)
            .err()
            .unwrap()
            .message
            .contains("no band fallback")
    );
}
