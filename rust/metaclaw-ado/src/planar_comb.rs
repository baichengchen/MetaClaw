//! Explicit connected three-arm positive-net hypotheses. Geometry only.
//! Negative copper and all fixed pads remain exact; no modal assignment is made.
use crate::{Result, identifier, planar_catalogue};
use planar_catalogue::{ChangedCell, Mask};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

pub const SCHEMA: &str = "metaclaw.planar-three-arm-comb-catalogue/1";
pub const POLICY: &str = "fixed_negative_positive_three_arm_comb/1";
pub const BRANCH_ROWS: [usize; 3] = [10, 12, 14];
pub const BRANCH_START_COL: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Spine {
    Full,
    Narrow,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub id: String,
    /// Inclusive endpoints on rows10/12/14. Physical board-X end =600*(col+1)um.
    pub branch_end_cols: [usize; 3],
    pub spine: Spine,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub geometry: planar_catalogue::Request,
    pub plans: Vec<Plan>,
    pub max_changed_cells: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Bounds {
    pub inclusive_cell_indices: [usize; 4],
    pub xy_bounds_um: [i64; 4],
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NetInventory {
    pub net: i8,
    pub total_cells: usize,
    pub selected_cells: usize,
    pub total_bounds: Option<Bounds>,
    pub selected_bounds: Option<Bounds>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Inventory {
    pub schema: String,
    pub frame: String,
    pub authored_pitch_um: u64,
    pub board_xy_bounds_um: [i64; 4],
    pub total_copper_cells: usize,
    pub fixed_pad_cells: usize,
    pub selected_design_cells: usize,
    pub total_copper_area_um2: u64,
    pub selected_copper_area_um2: u64,
    pub total_copper_bounds: Option<Bounds>,
    pub selected_copper_bounds: Option<Bounds>,
    pub nets: Vec<NetInventory>,
    pub scope: String,
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Proposal {
    pub id: String,
    pub family: String,
    pub branch_rows: [usize; 3],
    pub branch_start_col: usize,
    pub branch_end_cols: [usize; 3],
    pub branch_end_x_um: [u64; 3],
    pub spine: Spine,
    pub negative_copper_unchanged: bool,
    pub changed_cells: Vec<ChangedCell>,
    pub edit_cell_count: usize,
    pub mask_key: String,
    pub mask: Mask,
    pub inventory: Inventory,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Refusal {
    pub id: String,
    pub reason: String,
}
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Catalogue {
    pub schema: String,
    pub policy: String,
    pub parent_mask_key: String,
    pub parent_inventory: Inventory,
    pub plans_requested: usize,
    pub max_changed_cells: usize,
    pub proposals: Vec<Proposal>,
    pub refused_plans: Vec<Refusal>,
    pub noops_excluded: usize,
    pub duplicate_masks_excluded: usize,
    pub cached_masks_excluded: usize,
    pub complete: bool,
    pub scope: String,
}

fn bounds(cells: &[(usize, usize, i8)]) -> Option<Bounds> {
    if cells.is_empty() {
        return None;
    }
    let low_r = cells.iter().map(|c| c.0).min()?;
    let high_r = cells.iter().map(|c| c.0).max()?;
    let low_c = cells.iter().map(|c| c.1).min()?;
    let high_c = cells.iter().map(|c| c.1).max()?;
    Some(Bounds {
        inclusive_cell_indices: [low_r, low_c, high_r, high_c],
        xy_bounds_um: [
            600 * low_c as i64,
            600 * low_r as i64 - 4800,
            600 * (high_c + 1) as i64,
            600 * (high_r + 1) as i64 - 4800,
        ],
    })
}
fn inventory(mask: &Mask, geometry: &planar_catalogue::Request) -> Inventory {
    let fixed = geometry
        .fixed_cells
        .iter()
        .map(|c| (c.row, c.col))
        .collect::<BTreeSet<_>>();
    let all = mask
        .iter()
        .enumerate()
        .flat_map(|(r, row)| {
            row.iter()
                .enumerate()
                .filter(|(_, n)| **n != 0)
                .map(move |(c, &n)| (r, c, n))
        })
        .collect::<Vec<_>>();
    let selected = all
        .iter()
        .copied()
        .filter(|c| !fixed.contains(&(c.0, c.1)))
        .collect::<Vec<_>>();
    Inventory {
        schema: "metaclaw.authored-planar-copper-inventory/1".into(),
        frame: "board XY; X length, Y width; integer micrometres".into(),
        authored_pitch_um: 600,
        board_xy_bounds_um: [0, -4800, 60000, 4800],
        total_copper_cells: all.len(),
        fixed_pad_cells: fixed.len(),
        selected_design_cells: selected.len(),
        total_copper_area_um2: all.len() as u64 * 600 * 600,
        selected_copper_area_um2: selected.len() as u64 * 600 * 600,
        total_copper_bounds: bounds(&all),
        selected_copper_bounds: bounds(&selected),
        nets: [-1, 1]
            .into_iter()
            .map(|net| {
                let a = all
                    .iter()
                    .copied()
                    .filter(|c| c.2 == net)
                    .collect::<Vec<_>>();
                let s = selected
                    .iter()
                    .copied()
                    .filter(|c| c.2 == net)
                    .collect::<Vec<_>>();
                NetInventory {
                    net,
                    total_cells: a.len(),
                    selected_cells: s.len(),
                    total_bounds: bounds(&a),
                    selected_bounds: bounds(&s),
                }
            })
            .collect(),
        scope: "Exact authored copper footprint; no RF or field inference".into(),
    }
}
fn validate_request(request: &Request) -> Result<()> {
    planar_catalogue::validate(&request.geometry)?;
    connected_nets(&request.geometry.mask)?;
    if request.schema != SCHEMA
        || !(1..=128).contains(&request.plans.len())
        || !(1..=planar_catalogue::ROWS * planar_catalogue::COLS)
            .contains(&request.max_changed_cells)
    {
        return Err(
            "Current comb schema,1..128 explicit plans and bounded positive change cap required"
                .into(),
        );
    }
    let mut ids = BTreeSet::new();
    for p in &request.plans {
        if !identifier(&p.id)
            || !ids.insert(&p.id)
            || p.branch_end_cols
                .iter()
                .any(|&c| !(BRANCH_START_COL..planar_catalogue::COLS).contains(&c))
        {
            return Err("Distinct bounded plan IDs and three inclusive branch endpoints in columns3..99 required".into());
        }
    }
    Ok(())
}
fn connected_nets(mask: &Mask) -> Result<()> {
    // One terminal net must form one component, even if a caller supplies
    // several fixed roots that the legacy multi-root walk would all seed.
    for net in [-1, 1] {
        let root = mask
            .iter()
            .enumerate()
            .find_map(|(r, row)| row.iter().position(|&n| n == net).map(|c| (r, c)))
            .ok_or_else(|| "Both connected terminal nets required".to_string())?;
        let mut seen = BTreeSet::from([root]);
        let mut pending = VecDeque::from([root]);
        while let Some((r, c)) = pending.pop_front() {
            for (dr, dc) in [(-1_isize, 0_isize), (1, 0), (0, -1), (0, 1)] {
                if let (Some(y), Some(x)) = (r.checked_add_signed(dr), c.checked_add_signed(dc))
                    && y < planar_catalogue::ROWS
                    && x < planar_catalogue::COLS
                    && mask[y][x] == net
                    && seen.insert((y, x))
                {
                    pending.push_back((y, x));
                }
            }
        }
        if seen.len() != mask.iter().flatten().filter(|&&n| n == net).count() {
            return Err("Each comb terminal net must remain one connected component, including all fixed pads".into());
        }
    }
    Ok(())
}
fn positive(mask: &mut Mask, row: usize, col: usize) -> Result<()> {
    if mask[row][col] == -1 {
        return Err("Comb copper collides with unchanged negative copper".into());
    }
    mask[row][col] = 1;
    Ok(())
}
fn materialize(request: &Request, plan: &Plan) -> Result<Mask> {
    let mut next = request.geometry.mask.clone();
    for row in &mut next {
        for value in row {
            if *value == 1 {
                *value = 0;
            }
        }
    }
    for cell in &request.geometry.fixed_cells {
        if cell.net == 1 {
            positive(&mut next, cell.row, cell.col)?;
        }
    }
    for row in 9..=14 {
        let first = if plan.spine == Spine::Full { 0 } else { 2 };
        for col in first..3 {
            positive(&mut next, row, col)?;
        }
    }
    for (row, end) in BRANCH_ROWS.into_iter().zip(plan.branch_end_cols) {
        for col in BRANCH_START_COL..=end {
            positive(&mut next, row, col)?;
        }
    }
    let mut checked = request.geometry.clone();
    checked.mask = next.clone();
    planar_catalogue::validate(&checked)?;
    connected_nets(&next)?;
    Ok(next)
}

pub fn catalogue(request: &Request) -> Result<Catalogue> {
    validate_request(request)?;
    let parent = planar_catalogue::mask_key(&request.geometry)?;
    let cached = request
        .geometry
        .seen_mask_keys
        .iter()
        .collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    let (mut proposals, mut refused) = (vec![], vec![]);
    let (mut noops, mut duplicates, mut cached_count) = (0, 0, 0);
    for plan in &request.plans {
        let built = (|| {
            let mask = materialize(request, plan)?;
            let mut checked = request.geometry.clone();
            checked.mask = mask.clone();
            let key = planar_catalogue::mask_key(&checked)?;
            let changes = request
                .geometry
                .mask
                .iter()
                .zip(&mask)
                .enumerate()
                .flat_map(|(row, (old, new))| {
                    old.iter()
                        .zip(new)
                        .enumerate()
                        .filter(|(_, (a, b))| a != b)
                        .map(move |(col, (&before, &after))| ChangedCell {
                            row,
                            col,
                            before,
                            after,
                        })
                })
                .collect::<Vec<_>>();
            if changes.len() > request.max_changed_cells {
                return Err("Whole comb mask exceeds the explicit changed-cell cap".into());
            }
            Ok((mask, key, changes))
        })();
        let (mask, key, changes) = match built {
            Ok(v) => v,
            Err(reason) => {
                refused.push(Refusal {
                    id: plan.id.clone(),
                    reason,
                });
                continue;
            }
        };
        if key == parent {
            noops += 1;
            continue;
        }
        if !seen.insert(key.clone()) {
            duplicates += 1;
            continue;
        }
        if cached.contains(&key) {
            cached_count += 1;
            continue;
        }
        if proposals.len() == request.geometry.max_items {
            return Err(
                "Full comb catalogue exceeds its item cap; no partial catalogue returned".into(),
            );
        }
        proposals.push(Proposal {
            id: plan.id.clone(),
            family: "three_arm_positive_comb".into(),
            branch_rows: BRANCH_ROWS,
            branch_start_col: BRANCH_START_COL,
            branch_end_cols: plan.branch_end_cols,
            branch_end_x_um: plan.branch_end_cols.map(|c| 600 * (c + 1) as u64),
            spine: plan.spine,
            negative_copper_unchanged: true,
            edit_cell_count: changes.len(),
            changed_cells: changes,
            mask_key: key,
            inventory: inventory(&mask, &request.geometry),
            mask,
        });
    }
    Ok(Catalogue {schema:SCHEMA.into(),policy:POLICY.into(),parent_mask_key:parent,
        parent_inventory:inventory(&request.geometry.mask,&request.geometry),plans_requested:request.plans.len(),
        max_changed_cells:request.max_changed_cells,proposals,refused_plans:refused,noops_excluded:noops,
        duplicate_masks_excluded:duplicates,cached_masks_excluded:cached_count,complete:true,
        scope:"Complete legal subset of declared three-arm masks. Fixed pads and negative copper retained. Arm lengths and spine are geometry hypotheses; no frequency assignment, mode independence, matching, convergence or RF prediction.".into()})
}
