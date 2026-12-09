//! Explicit bounded longitudinal geometry hypotheses, never an RF prediction.
//!
//! Conservative integer interval remaps retain the authored lattice. Whole-mask
//! admission reuses the existing two-net pad/connectivity/clearance contract.
use crate::{Result, identifier, planar_catalogue};
use planar_catalogue::{ChangedCell, Mask};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const SCHEMA: &str = "metaclaw.planar-longitudinal-catalogue/1";
pub const POLICY: &str = "pad_anchored_conservative_x_intervals/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transform {
    pub net: i8,
    /// Cells before this boundary remain fixed; column3 is x=1.8mm.
    pub start_col: usize,
    pub numerator: usize,
    pub denominator: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub id: String,
    /// Applied sequentially; order is part of the exact geometry receipt.
    pub transforms: Vec<Transform>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    /// Reuses exact fixed pads/keepouts/key and full-catalogue cap validation.
    /// Legacy run steps have no role in this transform policy.
    pub geometry: planar_catalogue::Request,
    pub plans: Vec<Plan>,
    pub max_changed_cells: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub id: String,
    pub family: String,
    pub transforms: Vec<Transform>,
    pub changed_cells: Vec<ChangedCell>,
    pub edit_cell_count: usize,
    pub mask_key: String,
    pub mask: Mask,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Refusal {
    pub id: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalogue {
    pub schema: String,
    pub policy: String,
    pub parent_mask_key: String,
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

fn validate_request(request: &Request) -> Result<()> {
    planar_catalogue::validate(&request.geometry)?;
    if request.schema != SCHEMA
        || request.plans.is_empty()
        || request.plans.len() > 128
        || !(1..=planar_catalogue::ROWS * planar_catalogue::COLS)
            .contains(&request.max_changed_cells)
    {
        return Err("Current longitudinal schema,1..128 explicit plans and a bounded positive change cap required".into());
    }
    let mut ids = BTreeSet::new();
    for plan in &request.plans {
        if !identifier(&plan.id)
            || !ids.insert(&plan.id)
            || !(1..=4).contains(&plan.transforms.len())
        {
            return Err("Distinct bounded plan IDs and1..4 ordered transforms required".into());
        }
        for t in &plan.transforms {
            if ![-1, 1].contains(&t.net)
                || !(3..planar_catalogue::COLS).contains(&t.start_col)
                || !(1..=64).contains(&t.numerator)
                || !(1..=64).contains(&t.denominator)
                || t.numerator * 2 < t.denominator
                || t.numerator > t.denominator * 2
            {
                return Err("Transforms require a terminal net, fixed prefix through column2 and rational scale1/2..2 with numerator/denominator1..64".into());
            }
        }
    }
    Ok(())
}

fn apply(mask: &Mask, transform: Transform) -> Result<Mask> {
    let mut next = mask.clone();
    for row in &mut next {
        for value in row {
            if *value == transform.net {
                *value = 0;
            }
        }
    }
    for (r, row) in mask.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            if value != transform.net {
                continue;
            }
            let (first, end) = if c < transform.start_col {
                (c, c + 1)
            } else {
                let left = transform.start_col * transform.denominator
                    + (c - transform.start_col) * transform.numerator;
                let right = transform.start_col * transform.denominator
                    + (c + 1 - transform.start_col) * transform.numerator;
                (
                    left / transform.denominator,
                    right.div_ceil(transform.denominator),
                )
            };
            if first >= end || end > planar_catalogue::COLS {
                return Err(
                    "Transformed copper leaves the authored board; no clipping performed".into(),
                );
            }
            for cell in &mut next[r][first..end] {
                if *cell != 0 && *cell != transform.net {
                    return Err("Transformed copper collides with the opposite terminal net".into());
                }
                *cell = transform.net;
            }
        }
    }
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
    let mut proposals = vec![];
    let mut refused = vec![];
    let (mut noops, mut duplicates, mut cached_count) = (0, 0, 0);
    for plan in &request.plans {
        let transformed = (|| {
            let mut mask = request.geometry.mask.clone();
            for &transform in &plan.transforms {
                mask = apply(&mask, transform)?;
            }
            let mut checked = request.geometry.clone();
            checked.mask = mask.clone();
            planar_catalogue::validate(&checked)?;
            let mask_key = planar_catalogue::mask_key(&checked)?;
            let changed_cells = request
                .geometry
                .mask
                .iter()
                .zip(&mask)
                .enumerate()
                .flat_map(|(row, (before, after))| {
                    before
                        .iter()
                        .zip(after)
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
            if changed_cells.len() > request.max_changed_cells {
                return Err("Whole transformed mask exceeds the explicit changed-cell cap".into());
            }
            Ok((mask, mask_key, changed_cells))
        })();
        let (mask, mask_key, changed_cells) = match transformed {
            Ok(value) => value,
            Err(reason) => {
                refused.push(Refusal {
                    id: plan.id.clone(),
                    reason,
                });
                continue;
            }
        };
        if mask_key == parent {
            noops += 1;
            continue;
        }
        if !seen.insert(mask_key.clone()) {
            duplicates += 1;
            continue;
        }
        if cached.contains(&mask_key) {
            cached_count += 1;
            continue;
        }
        if proposals.len() == request.geometry.max_items {
            return Err("Full declared-family catalogue exceeds its item cap; no partial catalogue returned".into());
        }
        proposals.push(Proposal {
            id: plan.id.clone(),
            family: "longitudinal_family".into(),
            transforms: plan.transforms.clone(),
            edit_cell_count: changed_cells.len(),
            changed_cells,
            mask_key,
            mask,
        });
    }
    Ok(Catalogue { schema: SCHEMA.into(), policy: POLICY.into(), parent_mask_key: parent,
        plans_requested: request.plans.len(), max_changed_cells: request.max_changed_cells,
        proposals, refused_plans: refused, noops_excluded: noops,
        duplicate_masks_excluded: duplicates, cached_masks_excluded: cached_count,
        complete: true,
        scope: "Complete legal subset of the explicitly declared ordered transform families, not every possible layout. Conservative remaps may fill holes and change copper area; no RF prediction, resonance assignment, convergence or physical qualification.".into() })
}
