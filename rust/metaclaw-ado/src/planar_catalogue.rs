//! Deterministic bounded two-net planar copper edits. Geometry only; no RF claim.
//!
//! Connectivity and corner-clearance semantics match the retained Studio layout
//! validator. Every proposal retains the supplied fixed pad/blocked-cell contract.
use crate::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const SCHEMA: &str = "metaclaw.planar-two-net-catalogue/1";
pub const POLICY: &str = "ordered_boundary_straight_runs/1";
pub const MENU_SCHEMA: &str = "metaclaw.planar-two-net-menu/1";
pub const MENU_POLICY: &str = "class_round_robin_rotating/1";
pub const ROWS: usize = 16;
pub const COLS: usize = 100;
pub type Mask = Vec<Vec<i8>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cell {
    pub row: usize,
    pub col: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixedCell {
    pub row: usize,
    pub col: usize,
    pub net: i8,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    /// -1 negative conductor, 0 empty, +1 positive conductor; board-row-major.
    pub mask: Mask,
    pub fixed_cells: Vec<FixedCell>,
    pub blocked_cells: Vec<Cell>,
    /// Ascending distinct straight-run lengths from {1,2} cells.
    pub steps: Vec<usize>,
    /// Full legal catalogue or explicit refusal, never truncation to this cap.
    pub max_items: usize,
    pub seen_mask_keys: Vec<String>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChangedCell {
    pub row: usize,
    pub col: usize,
    pub before: i8,
    pub after: i8,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub id: String,
    pub family: String,
    pub net: i8,
    pub anchor: Cell,
    /// [row increment,column increment], drawn from the recorded policy order.
    pub direction: [i8; 2],
    pub step_cells: usize,
    pub changed_cells: Vec<ChangedCell>,
    pub mask_key: String,
    pub mask: Mask,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalogue {
    pub schema: String,
    pub policy: String,
    pub parent_mask_key: String,
    pub fixed_cells: Vec<FixedCell>,
    pub blocked_cells: Vec<Cell>,
    pub steps: Vec<usize>,
    pub proposals: Vec<Proposal>,
    pub invalid_or_noop_attempts: usize,
    pub duplicate_masks_excluded: usize,
    pub cached_masks_excluded: usize,
    pub complete: bool,
    pub scope: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MenuClass {
    pub net: i8,
    pub family: String,
    pub step_cells: usize,
    pub legal_count: usize,
    pub rotation_offset: usize,
    pub selected_count: usize,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Menu {
    pub schema: String,
    pub policy: String,
    pub catalogue_policy: String,
    pub parent_mask_key: String,
    pub round_index: u64,
    pub requested_maximum: usize,
    pub complete_legal_catalogue_count: usize,
    pub complete_legal_catalogue_verified: bool,
    pub selected_count: usize,
    pub omitted_count: usize,
    pub first_class_index: usize,
    pub classes: Vec<MenuClass>,
    pub proposals: Vec<Proposal>,
    pub scope: String,
}
fn in_bounds(cell: Cell) -> bool {
    cell.row < ROWS && cell.col < COLS
}
fn neighbors(cell: Cell, diagonal: bool) -> Vec<Cell> {
    let mut out = Vec::with_capacity(if diagonal { 8 } else { 4 });
    for dr in -1_isize..=1 {
        for dc in -1_isize..=1 {
            if dr == 0 && dc == 0 || !diagonal && dr.abs() + dc.abs() != 1 {
                continue;
            }
            let row = cell.row as isize + dr;
            let col = cell.col as isize + dc;
            if (0..ROWS as isize).contains(&row) && (0..COLS as isize).contains(&col) {
                out.push(Cell {
                    row: row as usize,
                    col: col as usize,
                });
            }
        }
    }
    out
}
fn validate_contract(request: &Request) -> Result<()> {
    if request.schema != SCHEMA
        || !(1..=4096).contains(&request.max_items)
        || request.steps.is_empty()
        || request.steps.len() > 2
        || request.steps.iter().any(|&step| !(1..=2).contains(&step))
        || request.steps.windows(2).any(|pair| pair[1] <= pair[0])
        || request.fixed_cells.is_empty()
        || request.fixed_cells.len() > ROWS * COLS
        || request.blocked_cells.len() > ROWS * COLS
        || request.seen_mask_keys.len() > 4096
    {
        return Err("Current planar catalogue schema, bounded explicit pads/keepouts, ascending1/2cell steps and full-catalogue cap required".into());
    }
    let mut fixed = BTreeSet::new();
    let mut present = BTreeSet::new();
    for cell in &request.fixed_cells {
        let point = Cell {
            row: cell.row,
            col: cell.col,
        };
        if !in_bounds(point) || ![-1, 1].contains(&cell.net) || !fixed.insert(point) {
            return Err(
                "Fixed cells must be distinct in-bounds positive/negative pad labels".into(),
            );
        }
        present.insert(cell.net);
    }
    if present.len() != 2 {
        return Err("Both terminal nets need nonempty fixed pad footprints".into());
    }
    let mut blocked = BTreeSet::new();
    for &cell in &request.blocked_cells {
        if !in_bounds(cell) || !blocked.insert(cell) || fixed.contains(&cell) {
            return Err(
                "Blocked cells must be distinct in bounds and disjoint from fixed pads".into(),
            );
        }
    }
    let mut keys = BTreeSet::new();
    for key in &request.seen_mask_keys {
        let Some(body) = key.strip_prefix("planar16x100/1:") else {
            return Err("Cached mask key has an unsupported encoding".into());
        };
        if body.len() != ROWS * COLS
            || !body.bytes().all(|byte| b"n0p".contains(&byte))
            || !keys.insert(key)
        {
            return Err("Cached keys require distinct exact row-major three-label masks".into());
        }
    }
    Ok(())
}

fn validate_mask(mask: &Mask, fixed: &[FixedCell], blocked: &[Cell]) -> Result<()> {
    if mask.len() != ROWS
        || mask
            .iter()
            .any(|row| row.len() != COLS || row.iter().any(|net| ![-1, 0, 1].contains(net)))
    {
        return Err("Mask must be16×100 board-row-major labels-1/0/+1".into());
    }
    for cell in fixed {
        if mask[cell.row][cell.col] != cell.net {
            return Err("Mask changes a fixed terminal pad".into());
        }
    }
    if blocked.iter().any(|cell| mask[cell.row][cell.col] != 0) {
        return Err("Mask occupies a source gap or keepout".into());
    }
    for net in [-1, 1] {
        let roots = fixed
            .iter()
            .filter(|cell| cell.net == net)
            .map(|cell| Cell {
                row: cell.row,
                col: cell.col,
            })
            .collect::<BTreeSet<_>>();
        let mut seen = roots.clone();
        let mut pending = roots.into_iter().collect::<VecDeque<_>>();
        while let Some(cell) = pending.pop_front() {
            for neighbor in neighbors(cell, false) {
                if mask[neighbor.row][neighbor.col] == net && seen.insert(neighbor) {
                    pending.push_back(neighbor);
                }
            }
        }
        let count = mask.iter().flatten().filter(|&&value| value == net).count();
        if seen.len() != count {
            return Err("Conductor contains a disconnected island or pad-disconnected cut".into());
        }
        for (row, values) in mask.iter().enumerate() {
            for (col, &value) in values
                .iter()
                .enumerate()
                .filter(|(_, value)| **value == net)
            {
                if neighbors(Cell { row, col }, true)
                    .iter()
                    .any(|cell| mask[cell.row][cell.col] == -value)
                {
                    return Err("Terminal nets touch along an edge or diagonal corner".into());
                }
            }
        }
    }
    Ok(())
}
pub fn validate(request: &Request) -> Result<()> {
    validate_contract(request)?;
    validate_mask(&request.mask, &request.fixed_cells, &request.blocked_cells)
}
fn key(mask: &Mask) -> String {
    let mut out = String::with_capacity(ROWS * COLS + 14);
    out.push_str("planar16x100/1:");
    for &value in mask.iter().flatten() {
        out.push(match value {
            -1 => 'n',
            0 => '0',
            1 => 'p',
            _ => unreachable!("validated label"),
        });
    }
    out
}
pub fn mask_key(request: &Request) -> Result<String> {
    validate(request)?;
    Ok(key(&request.mask))
}

pub fn catalogue(request: &Request) -> Result<Catalogue> {
    validate(request)?;
    let parent_key = key(&request.mask);
    let mut seen = BTreeSet::new();
    let cached = request
        .seen_mask_keys
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    let fixed = request
        .fixed_cells
        .iter()
        .map(|cell| Cell {
            row: cell.row,
            col: cell.col,
        })
        .collect::<BTreeSet<_>>();
    let blocked = request
        .blocked_cells
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut proposals = vec![];
    let (mut invalid, mut duplicate, mut cached_count) = (0, 0, 0);
    // Policy order: negative/positive; add/remove; row-major occupied boundary;
    // longitudinal +X,-X, transverse +Y,-Y; ascending declared run lengths.
    for net in [-1, 1] {
        for add in [true, false] {
            for row in 0..ROWS {
                for col in 0..COLS {
                    let anchor = Cell { row, col };
                    if request.mask[row][col] != net
                        || !neighbors(anchor, false)
                            .iter()
                            .any(|cell| request.mask[cell.row][cell.col] != net)
                    {
                        continue;
                    }
                    for direction in [[0_i8, 1_i8], [0, -1], [1, 0], [-1, 0]] {
                        for &step in &request.steps {
                            let mut mask = request.mask.clone();
                            let mut changed = vec![];
                            let mut legal = true;
                            for offset in 0..step {
                                let distance = (if add { offset + 1 } else { offset }) as isize;
                                let r = row as isize + isize::from(direction[0]) * distance;
                                let c = col as isize + isize::from(direction[1]) * distance;
                                if !(0..ROWS as isize).contains(&r)
                                    || !(0..COLS as isize).contains(&c)
                                {
                                    legal = false;
                                    break;
                                }
                                let cell = Cell {
                                    row: r as usize,
                                    col: c as usize,
                                };
                                let before = mask[cell.row][cell.col];
                                if fixed.contains(&cell)
                                    || blocked.contains(&cell)
                                    || before != if add { 0 } else { net }
                                {
                                    legal = false;
                                    break;
                                }
                                let after = if add { net } else { 0 };
                                mask[cell.row][cell.col] = after;
                                changed.push(ChangedCell {
                                    row: cell.row,
                                    col: cell.col,
                                    before,
                                    after,
                                });
                            }
                            if !legal
                                || changed.len() != step
                                || validate_mask(
                                    &mask,
                                    &request.fixed_cells,
                                    &request.blocked_cells,
                                )
                                .is_err()
                            {
                                invalid += 1;
                                continue;
                            }
                            let mask_key = key(&mask);
                            if mask_key == parent_key {
                                invalid += 1;
                                continue;
                            }
                            if !seen.insert(mask_key.clone()) {
                                duplicate += 1;
                                continue;
                            }
                            if cached.contains(mask_key.as_str()) {
                                cached_count += 1;
                                continue;
                            }
                            if proposals.len() == request.max_items {
                                return Err("Full legal catalogue exceeds the declared item cap; no partial catalogue returned".into());
                            }
                            proposals.push(Proposal {
                                id: format!(
                                    "{}:{}:{row}:{col}:{}:{}:{step}",
                                    if add { "add" } else { "remove" },
                                    if net < 0 { "negative" } else { "positive" },
                                    direction[0],
                                    direction[1]
                                ),
                                family: if add {
                                    "add_run".into()
                                } else {
                                    "remove_run".into()
                                },
                                net,
                                anchor,
                                direction,
                                step_cells: step,
                                changed_cells: changed,
                                mask_key,
                                mask,
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(Catalogue{schema:SCHEMA.into(),policy:POLICY.into(),parent_mask_key:parent_key,fixed_cells:request.fixed_cells.clone(),blocked_cells:request.blocked_cells.clone(),steps:request.steps.clone(),proposals,invalid_or_noop_attempts:invalid,duplicate_masks_excluded:duplicate,cached_masks_excluded:cached_count,complete:true,scope:"Geometrically legal ordered edits only; no predicted RF improvement, numerical convergence or physical qualification".into()})
}

/// Bound evaluation allocation across geometry classes, after complete catalogue
/// validation. This deterministic subset contains no measured or predicted RF rank.
pub fn menu(request: &Request, maximum: usize, round_index: u64) -> Result<Menu> {
    if !(1..=64).contains(&maximum) || round_index > 4096 {
        return Err("Planar menu requires maximum1..64 and bounded round_index0..4096".into());
    }
    let complete = catalogue(request)?;
    let count = complete.proposals.len();
    let mut grouped: BTreeMap<(i8, String, usize), VecDeque<Proposal>> = BTreeMap::new();
    for proposal in complete.proposals {
        grouped
            .entry((proposal.net, proposal.family.clone(), proposal.step_cells))
            .or_default()
            .push_back(proposal);
    }
    let mut classes = vec![];
    let mut queues = vec![];
    for ((net, family, step_cells), mut proposals) in grouped {
        let offset = (round_index % proposals.len() as u64) as usize;
        proposals.rotate_left(offset);
        classes.push(MenuClass {
            net,
            family,
            step_cells,
            legal_count: proposals.len(),
            rotation_offset: offset,
            selected_count: 0,
        });
        queues.push(proposals);
    }
    let first_class = if classes.is_empty() {
        0
    } else {
        (round_index % classes.len() as u64) as usize
    };
    let mut proposals = Vec::with_capacity(count.min(maximum));
    while proposals.len() < count.min(maximum) {
        for offset in 0..queues.len() {
            if proposals.len() == maximum {
                break;
            }
            let index = (first_class + offset) % queues.len();
            if let Some(proposal) = queues[index].pop_front() {
                classes[index].selected_count += 1;
                proposals.push(proposal);
            }
        }
    }
    Ok(Menu {
        schema: MENU_SCHEMA.into(),
        policy: MENU_POLICY.into(),
        catalogue_policy: complete.policy,
        parent_mask_key: complete.parent_mask_key,
        round_index,
        requested_maximum: maximum,
        complete_legal_catalogue_count: count,
        complete_legal_catalogue_verified: complete.complete,
        selected_count: proposals.len(),
        omitted_count: count - proposals.len(),
        first_class_index: first_class,
        classes,
        proposals,
        scope: "A recorded class-balanced subset of the complete legal geometry catalogue; no RF prediction or global-search claim".into(),
    })
}
