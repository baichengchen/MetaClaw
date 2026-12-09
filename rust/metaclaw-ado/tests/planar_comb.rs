use metaclaw_ado::{
    planar_catalogue::{self, COLS, Cell, FixedCell, ROWS},
    planar_comb::{self, Plan, Request, Spine},
};
use serde_json::{Value, json};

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
fn plan(id: &str, ends: [usize; 3], spine: Spine) -> Plan {
    Plan {
        id: id.into(),
        branch_end_cols: ends,
        spine,
    }
}
fn pilot() -> Vec<Plan> {
    let mut plans = vec![plan("baseline", [19, 29, 64], Spine::Full)];
    for arm in 0..3 {
        for delta in [-2_isize, 2] {
            let mut ends = [19, 29, 64];
            ends[arm] = (ends[arm] as isize + delta) as usize;
            plans.push(plan(&format!("arm{arm}_{delta}"), ends, Spine::Full));
        }
    }
    plans.push(plan("narrow", [19, 29, 64], Spine::Narrow));
    plans
}
fn request(plans: Vec<Plan>) -> Request {
    Request {
        schema: planar_comb::SCHEMA.into(),
        geometry: geometry(),
        plans,
        max_changed_cells: 256,
    }
}
fn assert_negative_and_fixed(original: &Request, mask: &[Vec<i8>]) {
    for (old, new) in original
        .geometry
        .mask
        .iter()
        .flatten()
        .zip(mask.iter().flatten())
    {
        assert_eq!(*old == -1, *new == -1);
    }
    for fixed in &original.geometry.fixed_cells {
        assert_eq!(mask[fixed.row][fixed.col], fixed.net);
    }
    for cell in &original.geometry.blocked_cells {
        assert_eq!(mask[cell.row][cell.col], 0);
    }
}

#[test]
fn pilot_is_complete_distinct_and_has_independent_geometric_arm_controls() {
    let request = request(pilot());
    let before = request.clone();
    let result = planar_comb::catalogue(&request).unwrap();
    assert_eq!(request, before);
    assert_eq!(result, planar_comb::catalogue(&request).unwrap());
    assert!(result.complete && result.refused_plans.is_empty());
    assert_eq!(result.proposals.len(), 8);
    let base = &result.proposals[0];
    assert_eq!(base.branch_end_x_um, [12000, 18000, 39000]);
    assert_eq!(base.branch_rows, [10, 12, 14]);
    assert_eq!(base.branch_start_col, 3);
    for (index, item) in result.proposals.iter().enumerate() {
        assert_negative_and_fixed(&request, &item.mask);
        assert!(item.negative_copper_unchanged);
        let mut checked = request.geometry.clone();
        checked.mask = item.mask.clone();
        planar_catalogue::validate(&checked).unwrap();
        assert_eq!(item.mask_key, planar_catalogue::mask_key(&checked).unwrap());
        let mut expected = vec![];
        for (r, (old, new)) in request.geometry.mask.iter().zip(&item.mask).enumerate() {
            for (c, (&a, &b)) in old.iter().zip(new).enumerate() {
                if a != b {
                    expected.push((r, c, a, b));
                }
            }
        }
        assert_eq!(item.edit_cell_count, expected.len());
        assert_eq!(
            item.changed_cells
                .iter()
                .map(|c| (c.row, c.col, c.before, c.after))
                .collect::<Vec<_>>(),
            expected
        );
        if (1..7).contains(&index) {
            let changed = item
                .mask
                .iter()
                .zip(&base.mask)
                .enumerate()
                .flat_map(|(r, (a, b))| {
                    a.iter()
                        .zip(b)
                        .enumerate()
                        .filter(|(_, (x, y))| x != y)
                        .map(move |(c, _)| (r, c))
                })
                .collect::<Vec<_>>();
            assert_eq!(changed.len(), 2);
            assert!(changed.iter().all(|c| c.0 == [10, 12, 14][(index - 1) / 2]));
        }
    }
    assert_eq!(
        result.proposals[7]
            .mask
            .iter()
            .flatten()
            .filter(|&&n| n == 1)
            .count()
            + 6,
        base.mask.iter().flatten().filter(|&&n| n == 1).count()
    );
}

#[test]
fn exact_integer_inventory_has_no_unit_rounding_or_hidden_copper() {
    let result =
        planar_comb::catalogue(&request(vec![plan("full", [19, 29, 64], Spine::Full)])).unwrap();
    let item = &result.proposals[0];
    let inv = &item.inventory;
    assert_eq!(inv.total_copper_cells, 142);
    assert_eq!(inv.fixed_pad_cells, 18);
    assert_eq!(inv.selected_design_cells, 124);
    assert_eq!(inv.total_copper_area_um2, 142 * 600 * 600);
    assert_eq!(inv.selected_copper_area_um2, 124 * 600 * 600);
    assert_eq!(item.edit_cell_count, 106);
    assert_eq!(inv.nets[0].total_cells, 18);
    assert_eq!(inv.nets[1].total_cells, 124);
    assert_eq!(
        inv.nets[1].total_bounds.as_ref().unwrap().xy_bounds_um,
        [0, 600, 39000, 4200]
    );
    assert_eq!(inv.board_xy_bounds_um, [0, -4800, 60000, 4800]);
    let json = serde_json::to_value(inv).unwrap();
    assert_eq!(json["authored_pitch_um"], 600);
}

#[test]
fn duplicates_cache_and_noops_are_explicit_and_caps_never_truncate() {
    let mut r = request(vec![
        plan("a", [19, 29, 64], Spine::Full),
        plan("same", [19, 29, 64], Spine::Full),
    ]);
    let first = planar_comb::catalogue(&r).unwrap();
    assert_eq!(first.proposals.len(), 1);
    assert_eq!(first.duplicate_masks_excluded, 1);
    r.geometry
        .seen_mask_keys
        .push(first.proposals[0].mask_key.clone());
    let cached = planar_comb::catalogue(&r).unwrap();
    assert!(cached.proposals.is_empty());
    assert_eq!(cached.cached_masks_excluded, 1);
    assert_eq!(cached.duplicate_masks_excluded, 1);
    r.geometry.seen_mask_keys.clear();
    r.geometry.mask = first.proposals[0].mask.clone();
    assert_eq!(planar_comb::catalogue(&r).unwrap().noops_excluded, 2);
    let mut capped = request(pilot());
    capped.geometry.max_items = 1;
    assert!(
        planar_comb::catalogue(&capped)
            .unwrap_err()
            .contains("no partial")
    );
    let mut capped = request(pilot());
    capped.max_changed_cells = 1;
    let refused = planar_comb::catalogue(&capped).unwrap();
    assert_eq!(refused.refused_plans.len(), 8);
    assert!(refused.complete && refused.proposals.is_empty());
}

#[test]
fn collisions_keepouts_corner_clearance_and_fixed_pad_islands_refuse_without_pruning() {
    for collision in [true, false] {
        let mut r = request(vec![plan("guard", [19, 29, 64], Spine::Full)]);
        r.geometry.mask[6][3..21].fill(-1);
        let stop = if collision { 14 } else { 9 };
        for row in r.geometry.mask.iter_mut().take(stop + 1).skip(7) {
            row[20] = -1;
        }
        planar_catalogue::validate(&r.geometry).unwrap();
        let before = r.clone();
        let result = planar_comb::catalogue(&r).unwrap();
        assert_eq!(r, before);
        assert_eq!(result.refused_plans.len(), 1);
        assert!(result.proposals.is_empty());
    }
    let mut blocked = request(pilot());
    blocked
        .geometry
        .blocked_cells
        .push(Cell { row: 12, col: 8 });
    let result = planar_comb::catalogue(&blocked).unwrap();
    assert_eq!(result.refused_plans.len(), 8);
    let mut island = request(vec![plan("short", [3, 3, 3], Spine::Narrow)]);
    island.geometry.fixed_cells.push(FixedCell {
        row: 10,
        col: 11,
        net: 1,
    });
    planar_catalogue::validate(&island.geometry).unwrap();
    assert_eq!(
        planar_comb::catalogue(&island).unwrap().refused_plans.len(),
        1
    );
    let mut disconnected_parent = request(pilot());
    disconnected_parent.geometry.mask[14][90] = 1;
    disconnected_parent.geometry.fixed_cells.push(FixedCell {
        row: 14,
        col: 90,
        net: 1,
    });
    // The old multi-root walk admits this supplied fixed marker; the new
    // family must refuse the disconnected terminal before generating plans.
    planar_catalogue::validate(&disconnected_parent.geometry).unwrap();
    assert!(
        planar_comb::catalogue(&disconnected_parent)
            .unwrap_err()
            .contains("one connected component")
    );
}

#[test]
fn closed_contract_refuses_foreign_fields_endpoints_bounds_and_plan_identity() {
    let mut invalid = vec![];
    let original = request(pilot());
    let mut r = original.clone();
    r.schema = "foreign/1".into();
    invalid.push(r);
    let mut r = original.clone();
    r.plans.clear();
    invalid.push(r);
    let mut r = original.clone();
    r.plans[1].id = r.plans[0].id.clone();
    invalid.push(r);
    for col in [0, 2, 100, usize::MAX] {
        let mut r = original.clone();
        r.plans[0].branch_end_cols[0] = col;
        invalid.push(r);
    }
    let mut r = original.clone();
    r.max_changed_cells = 0;
    invalid.push(r);
    let mut r = original.clone();
    r.max_changed_cells = 1601;
    invalid.push(r);
    for r in invalid {
        assert!(planar_comb::catalogue(&r).is_err());
    }
    let encoded = serde_json::to_value(original).unwrap();
    for value in [
        json!([1, 2]),
        json!([19, 29, -1]),
        json!([19, 29, 64.5]),
        Value::Null,
    ] {
        let mut bad = encoded.clone();
        bad["plans"][0]["branch_end_cols"] = value;
        assert!(serde_json::from_value::<Request>(bad).is_err());
    }
    let mut bad = encoded.clone();
    bad["plans"][0]["frequency_ghz"] = json!(2.45);
    assert!(serde_json::from_value::<Request>(bad).is_err());
    let mut bad = encoded;
    bad["plans"][0]["spine"] = json!("automatic");
    assert!(serde_json::from_value::<Request>(bad).is_err());
}

#[test]
fn retained_parent_pilot_is_checked_only_when_explicitly_supplied() {
    let Ok(path) = std::env::var("METACLAW_COMB_RETAINED_PARENT") else {
        eprintln!("Retained comb parent not requested; no native or source evidence opened");
        return;
    };
    let root = std::path::Path::new(&path);
    let mask: Value =
        serde_json::from_slice(&std::fs::read(root.join("MASK.json")).unwrap()).unwrap();
    let receipt: Value =
        serde_json::from_slice(&std::fs::read(root.join("GEOMETRY_RECEIPT.json")).unwrap())
            .unwrap();
    let mut r = request(pilot());
    r.geometry.mask = serde_json::from_value(mask["cells"].clone()).unwrap();
    r.geometry.fixed_cells = serde_json::from_value(receipt["fixed_cells"].clone()).unwrap();
    r.geometry.blocked_cells = serde_json::from_value(receipt["blocked_cells"].clone()).unwrap();
    let result = planar_comb::catalogue(&r).unwrap();
    assert!(result.complete);
    assert_eq!(result.proposals.len(), 8);
    assert!(result.refused_plans.is_empty());
    for item in result.proposals {
        assert_negative_and_fixed(&r, &item.mask);
        assert!(item.edit_cell_count <= 256);
    }
}
