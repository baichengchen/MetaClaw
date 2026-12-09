//! Versioned complete-coordinate polls. Pure decisions, no evaluation owner.
//! A missing cache entry is uncomputed; a present null rank is a known failure.
use crate::{
    Result,
    lattice::{self, Cache, Dimension, Outcome, Point, Rank, Space, State},
};
use serde::{Deserialize, Deserializer, Serialize, de::Error};
use serde_json::Value;

pub const REQUEST_SCHEMA: &str = "metaclaw.lattice-complete-poll-request/1";
pub const SCHEMA: &str = "metaclaw.lattice-complete-poll/1";
pub const POLICY: &str = "bounded_axis_steps_complete_best_improvement/1";

fn closed_cache<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Cache, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let map = value
        .as_object()
        .ok_or_else(|| D::Error::custom("Explicit known-outcome cache object required"))?;
    for outcome in map.values() {
        let fields = outcome
            .as_object()
            .ok_or_else(|| D::Error::custom("Known outcome requires rank and ref"))?;
        if fields.len() != 2 || !fields.contains_key("rank") || !fields.contains_key("ref") {
            return Err(D::Error::custom(
                "Closed known outcome requires exactly rank and ref; running/unknown entries must remain absent",
            ));
        }
    }
    serde_json::from_value(value).map_err(D::Error::custom)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema: String,
    pub dimensions: Vec<Dimension>,
    pub controls: Vec<String>,
    pub center: Point,
    pub center_rank: Rank,
    pub step: u32,
    #[serde(deserialize_with = "closed_cache")]
    pub cache: Cache,
}

#[derive(Clone, Debug, Serialize)]
pub struct Neighbor {
    pub control: String,
    pub direction: i8,
    pub axis_step_indices: i64,
    pub point: Point,
    pub key: String,
    pub units: Point,
    pub outcome: Option<Outcome>,
}
#[derive(Clone, Debug, Serialize)]
pub struct BoundMove {
    pub control: String,
    pub direction: i8,
    pub axis_step_indices: i64,
    pub point: Point,
}
#[derive(Clone, Debug, Serialize)]
pub struct Selection {
    pub point: Point,
    pub key: String,
    pub units: Point,
    pub outcome: Outcome,
}
#[derive(Clone, Debug, Serialize)]
pub struct Poll {
    pub schema: String,
    pub policy: String,
    pub controls: Vec<String>,
    pub center: Point,
    pub center_key: String,
    pub center_units: Point,
    pub center_rank: Rank,
    pub step: u32,
    pub neighbors: Vec<Neighbor>,
    pub skipped_bounds: Vec<BoundMove>,
    pub missing: Vec<Neighbor>,
    pub complete: bool,
    pub best_improvement: Option<Selection>,
    pub scope: String,
}

pub fn complete_poll(
    space: &Space,
    controls: Vec<String>,
    center: &Point,
    center_rank: &Rank,
    step: u32,
    cache: &Cache,
) -> Result<Poll> {
    let validated = State::initial(
        space,
        controls,
        center.clone(),
        center_rank.clone(),
        step,
        None,
    )?;
    let center_key = space.key(center)?;
    if let Some(outcome) = cache.get(&center_key)
        && (lattice::improves(&outcome.rank, center_rank)?
            || lattice::improves(center_rank, &outcome.rank)?)
    {
        return Err("Center rank differs from its known cache outcome".into());
    }
    let (mut neighbors, mut skipped, mut missing) = (vec![], vec![], vec![]);
    let mut best: Option<Selection> = None;
    for control in &validated.controls {
        // Bound each axis independently so a binary category is tested at
        // every global scale. Out-of-range moves are skipped, never clamped.
        let delta = i64::from(step).min(space.size(control)? - 1);
        for direction in [1_i8, -1] {
            let mut point = center.clone();
            point.insert(
                control.clone(),
                point[control]
                    .checked_add(i64::from(direction) * delta)
                    .ok_or("Poll index overflow")?,
            );
            if !space.contains(&point) {
                skipped.push(BoundMove {
                    control: control.clone(),
                    direction,
                    axis_step_indices: delta,
                    point,
                });
                continue;
            }
            let key = space.key(&point)?;
            let units = space.units(&point)?;
            let outcome = cache.get(&key).cloned();
            if let Some(known) = &outcome
                && lattice::improves(&known.rank, center_rank)?
                && match &best {
                    None => true,
                    Some(old) => lattice::improves(&known.rank, &old.outcome.rank)?,
                }
            {
                best = Some(Selection {
                    point: point.clone(),
                    key: key.clone(),
                    units: units.clone(),
                    outcome: known.clone(),
                });
            }
            let neighbor = Neighbor {
                control: control.clone(),
                direction,
                axis_step_indices: delta,
                point,
                key,
                units,
                outcome,
            };
            if neighbor.outcome.is_none() {
                missing.push(neighbor.clone());
            }
            neighbors.push(neighbor);
        }
    }
    let complete = missing.is_empty();
    Ok(Poll {schema:SCHEMA.into(),policy:POLICY.into(),controls:validated.controls,
        center:center.clone(),center_key,center_units:space.units(center)?,center_rank:center_rank.clone(),step,
        neighbors,skipped_bounds:skipped,missing,complete,best_improvement:if complete {best} else {None},
        scope:"Complete known-outcome coordinate poll only. A missing outcome blocks selection. Rank semantics and scientific/native admission remain with the caller.".into()})
}

pub fn evaluate(request: &Request) -> Result<Poll> {
    if request.schema != REQUEST_SCHEMA {
        return Err("Current complete-poll request schema required".into());
    }
    complete_poll(
        &Space::new(request.dimensions.clone())?,
        request.controls.clone(),
        &request.center,
        &request.center_rank,
        request.step,
        &request.cache,
    )
}
