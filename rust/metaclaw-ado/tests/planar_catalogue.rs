use metaclaw_ado::planar_catalogue::{self, COLS, Cell, FixedCell, ROWS, Request, SCHEMA};
use serde_json::Value;
use std::collections::BTreeSet;

fn request() -> Request {
    let mut mask = vec![vec![0; COLS]; ROWS];
    let mut fixed_cells = vec![];
    for (net, rows) in [(-1, 5..8), (1, 9..12)] {
        for row in rows {
            for col in 0..3 {
                mask[row][col] = net;
                fixed_cells.push(FixedCell { row, col, net });
            }
        }
    }
    // Two separated ordinary branches, with the exact retained terminal pads.
    for col in 3..12 {
        mask[6][col] = -1;
        mask[10][col] = 1;
    }
    Request {
        schema: SCHEMA.into(),
        mask,
        fixed_cells,
        blocked_cells: (0..3).map(|col| Cell { row: 8, col }).collect(),
        steps: vec![1, 2],
        max_items: 4096,
        seen_mask_keys: vec![],
    }
}

#[test]
fn catalogue_is_complete_deterministic_unique_and_preserves_every_geometry_guard() {
    let source = request();
    let catalogue = planar_catalogue::catalogue(&source).unwrap();
    assert_eq!(catalogue, planar_catalogue::catalogue(&source).unwrap());
    assert!(catalogue.complete && !catalogue.proposals.is_empty());
    let mut keys = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let mut families = BTreeSet::new();
    let mut nets = BTreeSet::new();
    let mut steps = BTreeSet::new();
    for proposal in &catalogue.proposals {
        assert!(keys.insert(&proposal.mask_key));
        assert!(ids.insert(&proposal.id));
        assert_ne!(proposal.mask_key, catalogue.parent_mask_key);
        families.insert(proposal.family.as_str());
        nets.insert(proposal.net);
        steps.insert(proposal.step_cells);
        let mut copy = source.clone();
        copy.mask = proposal.mask.clone();
        assert!(planar_catalogue::validate(&copy).is_ok());
        assert_eq!(
            proposal.mask_key,
            planar_catalogue::mask_key(&copy).unwrap()
        );
        let differences = proposal
            .mask
            .iter()
            .flatten()
            .zip(source.mask.iter().flatten())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(differences, proposal.changed_cells.len());
        assert_eq!(differences, proposal.step_cells);
        for cell in &proposal.changed_cells {
            assert_eq!(source.mask[cell.row][cell.col], cell.before);
            assert_eq!(proposal.mask[cell.row][cell.col], cell.after);
        }
    }
    assert_eq!(families, BTreeSet::from(["add_run", "remove_run"]));
    assert_eq!(nets, BTreeSet::from([-1, 1]));
    assert_eq!(steps, BTreeSet::from([1, 2]));
    assert!(catalogue.duplicate_masks_excluded > 0);
}

#[test]
fn removing_a_bridge_never_prunes_the_distal_arm() {
    let source = request();
    let catalogue = planar_catalogue::catalogue(&source).unwrap();
    assert!(
        catalogue
            .proposals
            .iter()
            .filter(|p| p.family == "remove_run")
            .all(|proposal| proposal
                .changed_cells
                .iter()
                .all(|cell| !(cell.row == 6 && (3..10).contains(&cell.col))))
    );
    assert!(catalogue.proposals.iter().any(|proposal| {
        proposal.family == "remove_run"
            && proposal
                .changed_cells
                .iter()
                .any(|cell| cell.row == 6 && cell.col == 11)
    }));
    assert_eq!(source.mask[6][4], -1);
}

#[test]
fn cache_exclusion_never_repeats_a_mask_and_cap_never_truncates() {
    let mut source = request();
    let complete = planar_catalogue::catalogue(&source).unwrap();
    let excluded = complete.proposals[0].mask_key.clone();
    source.seen_mask_keys.push(excluded.clone());
    let next = planar_catalogue::catalogue(&source).unwrap();
    assert!(
        next.proposals
            .iter()
            .all(|proposal| proposal.mask_key != excluded)
    );
    assert_eq!(next.proposals.len() + 1, complete.proposals.len());
    assert_eq!(next.cached_masks_excluded, 1);
    source.max_items = 1;
    assert!(
        planar_catalogue::catalogue(&source)
            .unwrap_err()
            .contains("no partial catalogue")
    );
}

#[test]
fn menu_balances_net_operation_and_step_after_complete_catalogue_admission() {
    let source = request();
    let complete = planar_catalogue::catalogue(&source).unwrap();
    let menu = planar_catalogue::menu(&source, 12, 0).unwrap();
    assert!(menu.complete_legal_catalogue_verified);
    assert_eq!(
        menu.complete_legal_catalogue_count,
        complete.proposals.len()
    );
    assert_eq!(menu.selected_count, 12);
    assert_eq!(
        menu.selected_count + menu.omitted_count,
        complete.proposals.len()
    );
    assert_eq!(menu.classes.len(), 8);
    assert!(menu.classes.iter().all(|class| class.selected_count >= 1));
    assert_eq!(
        menu.proposals
            .iter()
            .map(|proposal| &proposal.mask_key)
            .collect::<BTreeSet<_>>()
            .len(),
        12
    );
    let rotated = planar_catalogue::menu(&source, 12, 1).unwrap();
    assert_eq!(rotated.first_class_index, 1);
    // A class with one legal proposal must wrap its rotation to zero.
    assert!(rotated.classes.iter().any(|class| class.legal_count == 1));
    assert!(
        rotated
            .classes
            .iter()
            .all(|class| class.rotation_offset == 1 % class.legal_count)
    );
    assert_ne!(menu.proposals, rotated.proposals);
    assert_eq!(rotated, planar_catalogue::menu(&source, 12, 1).unwrap());
}

#[test]
fn later_menu_excludes_every_measured_mask_and_refuses_invalid_bounds() {
    let mut source = request();
    let initial = planar_catalogue::menu(&source, 12, 0).unwrap();
    source.seen_mask_keys = initial
        .proposals
        .iter()
        .map(|proposal| proposal.mask_key.clone())
        .collect();
    let next = planar_catalogue::menu(&source, 12, 1).unwrap();
    assert!(
        next.proposals
            .iter()
            .all(|proposal| !source.seen_mask_keys.contains(&proposal.mask_key))
    );
    assert_eq!(
        next.complete_legal_catalogue_count + 12,
        initial.complete_legal_catalogue_count
    );
    assert!(planar_catalogue::menu(&source, 0, 0).is_err());
    assert!(planar_catalogue::menu(&source, 65, 0).is_err());
    assert!(planar_catalogue::menu(&source, 12, 4097).is_err());
    source.max_items = 1;
    assert!(planar_catalogue::menu(&source, 12, 0).is_err());
}

#[test]
fn explicitly_exhausted_geometry_returns_an_empty_menu_without_looping() {
    let mut source = request();
    source.mask = vec![vec![0; COLS]; ROWS];
    for cell in &source.fixed_cells {
        source.mask[cell.row][cell.col] = cell.net;
    }
    source.blocked_cells = (0..ROWS)
        .flat_map(|row| (0..COLS).map(move |col| Cell { row, col }))
        .filter(|cell| source.mask[cell.row][cell.col] == 0)
        .collect();
    let menu = planar_catalogue::menu(&source, 12, 2).unwrap();
    assert!(menu.proposals.is_empty() && menu.classes.is_empty());
    assert_eq!(menu.complete_legal_catalogue_count, 0);
    assert_eq!(menu.omitted_count, 0);
}

#[test]
fn original_pad_connectivity_corner_clearance_gap_and_islands_are_enforced() {
    let original = request();
    let mut invalid = vec![];
    let mut v = original.clone();
    v.mask[5][0] = 0;
    invalid.push(v);
    let mut v = original.clone();
    v.mask[8][0] = -1;
    invalid.push(v);
    let mut v = original.clone();
    v.mask[15][99] = 1;
    invalid.push(v);
    let mut v = original.clone();
    v.mask[6][5] = 0;
    invalid.push(v);
    // Validly attached positive cell touches the negative pad diagonally.
    let mut v = original.clone();
    v.mask[8][3] = 1;
    invalid.push(v);
    let mut v = original.clone();
    v.mask[6][5] = 2;
    invalid.push(v);
    let mut v = original.clone();
    v.mask.pop();
    invalid.push(v);
    for request in invalid {
        assert!(planar_catalogue::validate(&request).is_err());
    }
}

#[test]
fn source_contract_rejects_repeated_or_foreign_pads_keepouts_keys_and_steps() {
    let original = request();
    let mut invalid = vec![];
    let mut v = original.clone();
    v.schema = "metaclaw.planar-two-net-catalogue/0".into();
    invalid.push(v);
    let mut v = original.clone();
    v.fixed_cells.push(v.fixed_cells[0]);
    invalid.push(v);
    let mut v = original.clone();
    v.fixed_cells.retain(|cell| cell.net == -1);
    invalid.push(v);
    let mut v = original.clone();
    v.fixed_cells[0].net = 0;
    invalid.push(v);
    let mut v = original.clone();
    v.fixed_cells[0].row = ROWS;
    invalid.push(v);
    let mut v = original.clone();
    v.blocked_cells.push(v.blocked_cells[0]);
    invalid.push(v);
    let mut v = original.clone();
    v.blocked_cells.push(Cell { row: 5, col: 0 });
    invalid.push(v);
    let mut v = original.clone();
    v.steps = vec![2, 1];
    invalid.push(v);
    let mut v = original.clone();
    v.steps = vec![0];
    invalid.push(v);
    let mut v = original.clone();
    v.steps = vec![3];
    invalid.push(v);
    let mut v = original.clone();
    v.seen_mask_keys.push("foreign-key".into());
    invalid.push(v);
    let mut v = original.clone();
    let key = planar_catalogue::mask_key(&v).unwrap();
    v.seen_mask_keys = vec![key.clone(), key];
    invalid.push(v);
    for request in invalid {
        assert!(planar_catalogue::validate(&request).is_err());
    }
}

#[test]
fn retained_source_controls_are_admitted_when_explicitly_provided() {
    let Ok(path) = std::env::var("METACLAW_PLANAR_RETAINED_CANDIDATES") else {
        eprintln!("External retained-layout controls not requested; no source files opened");
        return;
    };
    for id in ["c000062", "c000076", "c000109", "c000112"] {
        let geometry: Value = serde_json::from_slice(
            &std::fs::read(std::path::Path::new(&path).join(id).join("geometry.json")).unwrap(),
        )
        .unwrap();
        let cells = geometry["cells"].as_array().unwrap();
        let mut source = request();
        source.mask = cells
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|value| match value.as_u64().unwrap() {
                        0 => 0,
                        1 => -1,
                        2 => 1,
                        _ => panic!("Invalid original label"),
                    })
                    .collect()
            })
            .collect();
        planar_catalogue::validate(&source)
            .unwrap_or_else(|error| panic!("Retained {id}: {error}"));
        let catalogue = planar_catalogue::catalogue(&source).unwrap();
        assert!(
            !catalogue.proposals.is_empty(),
            "No admitted edits for {id}"
        );
    }
}
