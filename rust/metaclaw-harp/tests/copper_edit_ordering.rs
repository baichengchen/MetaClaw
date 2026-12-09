//! Symbolic ordering diagnostics for the actual copper-edit operators.
//! Estimates assume symmetric elimination without numerical row pivoting;
//! they do not replace the original-equation numerical parity tests.
use metaclaw_harp::copper_edit::factor::{amd_order, nested_dissection_order};
use metaclaw_harp::copper_edit::operator;
use metaclaw_harp::copper_edit::sparse::Csr;
use metaclaw_harp::copper_edit::{C64, toggle};
use serde_json::Value;
use std::time::Instant;

const NONE: usize = usize::MAX;

/// Counts the Cholesky pattern of P(A+A^T)P^T through the elimination tree.
/// Storage is O(n + nnz(A)); traversal work is O(nnz(L)). No fill edges or
/// numerical factors are materialized.
fn symbolic_counts(a: &Csr<C64>, order: &[usize]) -> Vec<usize> {
    let n = a.nrows;
    assert_eq!(order.len(), n);
    let mut inverse = vec![NONE; n];
    for (i, &v) in order.iter().enumerate() {
        assert!(v < n && inverse[v] == NONE, "ordering is a permutation");
        inverse[v] = i;
    }
    let mut lower = vec![Vec::new(); n];
    for i in 0..n {
        let row = inverse[i];
        for &j in a.row(i).0 {
            let column = inverse[j];
            if row < column {
                lower[column].push(row);
            } else if column < row {
                lower[row].push(column);
            }
        }
    }
    for row in &mut lower {
        row.sort_unstable();
        row.dedup();
    }

    let mut parent = vec![NONE; n];
    let mut ancestor = vec![NONE; n];
    for (k, neighbors) in lower.iter().enumerate() {
        for &start in neighbors {
            let mut i = start;
            while i != NONE && i < k {
                let next = ancestor[i];
                ancestor[i] = k;
                if next == NONE {
                    parent[i] = k;
                }
                i = next;
            }
        }
    }

    let mut counts = vec![1usize; n];
    let mut mark = vec![NONE; n];
    for (k, neighbors) in lower.iter().enumerate() {
        mark[k] = k;
        for &start in neighbors {
            let mut i = start;
            while mark[i] != k {
                mark[i] = k;
                counts[i] += 1;
                i = parent[i];
                assert_ne!(i, NONE, "structural edge reaches this row in etree");
            }
        }
    }
    counts
}

#[test]
fn symbolic_tree_counts_include_induced_fill() {
    let star = Csr::from_triplets(
        4,
        4,
        &[0, 0, 0, 1, 2, 3],
        &[1, 2, 3, 0, 0, 0],
        &[C64::new(1., 0.); 6],
    );
    assert_eq!(symbolic_counts(&star, &[0, 1, 2, 3]), [4, 3, 2, 1]);
    assert_eq!(symbolic_counts(&star, &[1, 2, 3, 0]), [2, 2, 2, 1]);
}

#[test]
fn metamaterial_symbolic_ordering_comparison() {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/copper_edit/scene_contexts.json");
    let fixture: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture_path).unwrap()).unwrap();
    let m = &fixture["metamaterial"];
    let fresh = &m["fresh"];
    let tiles: Vec<String> = fresh["tiles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().into())
        .collect();
    let began = Instant::now();
    let candidate = toggle::compile_metamaterial(0, &m["loss_model"], &tiles, None, None).unwrap();
    let context =
        toggle::operator_context(&candidate.case, m["frequency_hz"].as_f64().unwrap()).unwrap();
    let op = operator::assemble_operator(&context).unwrap();
    eprintln!(
        "[symbolic] unknowns={} operator_nnz={} assembly_s={:.6}",
        op.n(),
        op.matrix.nnz(),
        began.elapsed().as_secs_f64()
    );
    assert_eq!(op.n(), fresh["unknowns"].as_u64().unwrap() as usize);
    for (name, order_fn) in [
        ("AMD", amd_order as fn(&Csr<C64>) -> Vec<usize>),
        ("ND", nested_dissection_order as fn(&Csr<C64>) -> Vec<usize>),
    ] {
        let began = Instant::now();
        let order = order_fn(&op.matrix);
        let ordering_s = began.elapsed().as_secs_f64();
        let began = Instant::now();
        let counts = symbolic_counts(&op.matrix, &order);
        let l_nnz: usize = counts.iter().sum();
        let flop_proxy: u128 = counts.iter().map(|&count| (count as u128).pow(2)).sum();
        eprintln!(
            "[symbolic {name}] ordering_s={ordering_s:.6} symbolic_s={:.6} l_nnz={l_nnz} estimated_lu_nnz={} flop_proxy={flop_proxy} max_column={}",
            began.elapsed().as_secs_f64(),
            2 * l_nnz,
            counts.iter().max().unwrap()
        );
        assert!(l_nnz >= op.n());
    }
}
