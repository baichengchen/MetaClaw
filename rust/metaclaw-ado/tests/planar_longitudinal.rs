use metaclaw_ado::{
    planar_catalogue::{self, COLS, Cell, FixedCell, ROWS},
    planar_longitudinal::{self, Plan, Request, Transform},
};
use std::collections::BTreeSet;

fn geometry() -> planar_catalogue::Request {
    let mut mask = vec![vec![0; COLS]; ROWS];
    let mut fixed_cells = vec![];
    for (net, rows) in [(-1, 5..8), (1, 9..12)] {
        for row in rows {
            for (col, cell) in mask[row].iter_mut().enumerate().take(3) {
                *cell = net;
                fixed_cells.push(FixedCell { row, col, net });
            }
        }
    }
    mask[6][3..12].fill(-1);
    mask[10][3..12].fill(1);
    planar_catalogue::Request {
        schema: planar_catalogue::SCHEMA.into(),
        mask,
        fixed_cells,
        blocked_cells: (0..3).map(|col| Cell { row: 8, col }).collect(),
        steps: vec![1, 2],
        max_items: 4096,
        seen_mask_keys: vec![],
    }
}
fn transform(net: i8, start_col: usize, numerator: usize, denominator: usize) -> Transform {
    Transform {
        net,
        start_col,
        numerator,
        denominator,
    }
}
fn plan(id: &str, transforms: Vec<Transform>) -> Plan {
    Plan {
        id: id.into(),
        transforms,
    }
}
fn request(plans: Vec<Plan>) -> Request {
    Request {
        schema: planar_longitudinal::SCHEMA.into(),
        geometry: geometry(),
        plans,
        max_changed_cells: 256,
    }
}

#[test]
fn exact_conservative_intervals_preserve_pad_prefix_and_all_existing_guards() {
    let original = request(vec![plan("negative125", vec![transform(-1, 3, 5, 4)])]);
    let result = planar_longitudinal::catalogue(&original).unwrap();
    assert_eq!(result, planar_longitudinal::catalogue(&original).unwrap());
    assert!(result.complete && result.refused_plans.is_empty());
    assert_eq!(result.proposals.len(), 1);
    let proposed = &result.proposals[0];
    // Original [3,12) maps exactly to [3,14.25), covering authored cells3..14.
    assert_eq!(
        (3..COLS)
            .filter(|&c| proposed.mask[6][c] == -1)
            .collect::<Vec<_>>(),
        (3..15).collect::<Vec<_>>()
    );
    assert_eq!(proposed.edit_cell_count, 3);
    assert_eq!(proposed.changed_cells.len(), 3);
    for r in 0..ROWS {
        for c in 0..3 {
            assert_eq!(proposed.mask[r][c], original.geometry.mask[r][c]);
        }
    }
    let mut checked = original.geometry.clone();
    checked.mask = proposed.mask.clone();
    planar_catalogue::validate(&checked).unwrap();
    assert_eq!(
        proposed.mask_key,
        planar_catalogue::mask_key(&checked).unwrap()
    );
    assert!(
        proposed
            .changed_cells
            .iter()
            .all(|c| c.before == 0 && c.after == -1)
    );
}

#[test]
fn exact_equivalent_ratios_deduplicate_noops_and_seen_masks_never_repeat() {
    let mut original = request(vec![
        plan("ratio_a", vec![transform(-1, 3, 5, 4)]),
        plan("ratio_b", vec![transform(-1, 3, 10, 8)]),
        plan("identity", vec![transform(1, 3, 1, 1)]),
    ]);
    let first = planar_longitudinal::catalogue(&original).unwrap();
    assert_eq!(first.proposals.len(), 1);
    assert_eq!(first.duplicate_masks_excluded, 1);
    assert_eq!(first.noops_excluded, 1);
    original
        .geometry
        .seen_mask_keys
        .push(first.proposals[0].mask_key.clone());
    let next = planar_longitudinal::catalogue(&original).unwrap();
    assert!(next.proposals.is_empty());
    assert_eq!(next.cached_masks_excluded, 1);
    assert_eq!(next.duplicate_masks_excluded, 1);
}

#[test]
fn board_overflow_and_fixed_cell_loss_are_explicit_refusals_without_clipping() {
    let mut overflow = request(vec![plan("overflow", vec![transform(1, 3, 2, 1)])]);
    for col in 3..COLS {
        overflow.geometry.mask[10][col] = 1;
    }
    let before = overflow.geometry.mask.clone();
    let result = planar_longitudinal::catalogue(&overflow).unwrap();
    assert!(result.proposals.is_empty() && result.complete);
    assert!(result.refused_plans[0].reason.contains("no clipping"));
    assert_eq!(before, overflow.geometry.mask);
    let mut fixed = request(vec![plan("fixed_loss", vec![transform(1, 3, 1, 2)])]);
    fixed.geometry.fixed_cells.push(FixedCell {
        row: 10,
        col: 11,
        net: 1,
    });
    let result = planar_longitudinal::catalogue(&fixed).unwrap();
    assert!(result.proposals.is_empty());
    assert!(result.refused_plans[0].reason.contains("fixed terminal"));
}

#[test]
fn ordered_composition_is_recorded_and_not_commuted() {
    let a = transform(1, 3, 9, 10);
    let b = transform(1, 6, 6, 5);
    let original = request(vec![plan("first", vec![a, b]), plan("reverse", vec![b, a])]);
    let result = planar_longitudinal::catalogue(&original).unwrap();
    assert_eq!(result.proposals.len(), 2);
    assert_ne!(result.proposals[0].mask_key, result.proposals[1].mask_key);
    assert_eq!(result.proposals[0].transforms, vec![a, b]);
    assert_eq!(result.proposals[1].transforms, vec![b, a]);
}

#[test]
fn changed_cell_and_complete_catalogue_caps_never_silently_truncate() {
    let mut original = request(vec![
        plan("negative125", vec![transform(-1, 3, 5, 4)]),
        plan("positive150", vec![transform(1, 3, 3, 2)]),
    ]);
    original.max_changed_cells = 1;
    let rejected = planar_longitudinal::catalogue(&original).unwrap();
    assert!(rejected.proposals.is_empty());
    assert_eq!(rejected.refused_plans.len(), 2);
    assert!(
        rejected
            .refused_plans
            .iter()
            .all(|p| p.reason.contains("changed-cell cap"))
    );
    original.max_changed_cells = 256;
    original.geometry.max_items = 1;
    assert!(
        planar_longitudinal::catalogue(&original)
            .unwrap_err()
            .contains("no partial catalogue")
    );
}

#[test]
fn malformed_contracts_refuse_before_transforming() {
    let original = request(vec![plan("valid", vec![transform(-1, 3, 5, 4)])]);
    let mut cases = vec![];
    for t in [
        transform(0, 3, 5, 4),
        transform(-1, 2, 5, 4),
        transform(-1, 100, 5, 4),
        transform(-1, 3, 0, 1),
        transform(-1, 3, 1, 0),
        transform(-1, 3, usize::MAX, 1),
        transform(-1, 3, 3, 1),
        transform(-1, 3, 1, 3),
    ] {
        let mut v = original.clone();
        v.plans[0].transforms = vec![t];
        cases.push(v);
    }
    let mut v = original.clone();
    v.plans.push(v.plans[0].clone());
    cases.push(v);
    let mut v = original.clone();
    v.plans.clear();
    cases.push(v);
    let mut v = original.clone();
    v.plans[0].transforms.clear();
    cases.push(v);
    let mut v = original.clone();
    v.max_changed_cells = 0;
    cases.push(v);
    let mut v = original.clone();
    v.geometry.mask[8][0] = -1;
    cases.push(v);
    let mut v = original;
    v.schema = "metaclaw.planar-longitudinal-catalogue/0".into();
    cases.push(v);
    for case in cases {
        assert!(planar_longitudinal::catalogue(&case).is_err());
    }
}

#[test]
fn explicitly_requested_retained_parent_has_eleven_distinct_legal_multiscale_children() {
    let Some(path) = std::env::var_os("METACLAW_LONGITUDINAL_MASK") else {
        return;
    };
    let receipt_path = std::env::var_os("METACLAW_LONGITUDINAL_RECEIPT")
        .expect("explicit receipt accompanies retained mask");
    let mask: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let receipt: serde_json::Value =
        serde_json::from_slice(&std::fs::read(receipt_path).unwrap()).unwrap();
    let mut original = request(vec![]);
    original.geometry.mask = serde_json::from_value(mask["cells"].clone()).unwrap();
    original.geometry.fixed_cells = serde_json::from_value(receipt["fixed_cells"].clone()).unwrap();
    original.geometry.blocked_cells =
        serde_json::from_value(receipt["blocked_cells"].clone()).unwrap();
    original.plans = vec![
        plan("neg110", vec![transform(-1, 3, 11, 10)]),
        plan("neg125", vec![transform(-1, 3, 5, 4)]),
        plan("pos110", vec![transform(1, 3, 11, 10)]),
        plan("pos120", vec![transform(1, 3, 6, 5)]),
        plan("pos095", vec![transform(1, 3, 19, 20)]),
        plan("pos090", vec![transform(1, 3, 9, 10)]),
        plan(
            "neg110_pos095",
            vec![transform(-1, 3, 11, 10), transform(1, 3, 19, 20)],
        ),
        plan(
            "neg125_pos095",
            vec![transform(-1, 3, 5, 4), transform(1, 3, 19, 20)],
        ),
        plan("tail115", vec![transform(1, 32, 23, 20)]),
        plan("tail085", vec![transform(1, 32, 17, 20)]),
        plan(
            "pos095_tail120",
            vec![transform(1, 3, 19, 20), transform(1, 32, 6, 5)],
        ),
    ];
    let result = planar_longitudinal::catalogue(&original).unwrap();
    assert_eq!(result.proposals.len(), 11);
    assert!(result.refused_plans.is_empty());
    assert_eq!(
        result
            .proposals
            .iter()
            .map(|p| &p.mask_key)
            .collect::<BTreeSet<_>>()
            .len(),
        11
    );
    let counts = result
        .proposals
        .iter()
        .map(|p| {
            (
                p.changed_cells.iter().filter(|c| c.before == 0).count(),
                p.changed_cells.iter().filter(|c| c.after == 0).count(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        counts,
        vec![
            (12, 0),
            (15, 1),
            (46, 17),
            (59, 20),
            (23, 15),
            (29, 26),
            (35, 15),
            (38, 16),
            (25, 4),
            (10, 12),
            (32, 7)
        ]
    );
    for p in result.proposals {
        let mut g = original.geometry.clone();
        g.mask = p.mask;
        planar_catalogue::validate(&g).unwrap();
    }
}
