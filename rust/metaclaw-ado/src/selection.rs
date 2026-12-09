//! Port of bounded_campaign/selection.py. A prompt shortlist never defines legality.
use crate::{Result, identifier};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const CONTROL_RULE: &str = "least_visited_class_at_parent, then best_known_effect_elsewhere, then lowest_experiment_id; not field-ranked";
pub const SHORTLIST_RULE: &str = "heuristic_rank ascending (unranked last), then diversity-class round robin, then lowest experiment_id";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    pub experiment_id: String,
    pub diversity_class: String,
    pub summary: String,
    pub mask_key: String,
    #[serde(default)]
    pub region_ids: Vec<String>,
    #[serde(default)]
    pub heuristic_rank: Option<u32>,
    #[serde(default)]
    pub influence: Option<String>,
}
pub fn validate(
    experiments: &[Experiment],
    maximum: usize,
    regions: Option<&[String]>,
) -> Result<()> {
    if !(1..=4096).contains(&maximum) || experiments.len() > maximum {
        return Err(format!(
            "Complete legal experiment list exceeds its {maximum} item bound; truncation is refused"
        ));
    }
    let (mut ids, mut masks) = (BTreeSet::new(), BTreeSet::new());
    for (i, e) in experiments.iter().enumerate() {
        if !identifier(&e.experiment_id)
            || e.diversity_class.is_empty()
            || e.diversity_class.len() > 32
            || !e.diversity_class.as_bytes()[0].is_ascii_alphanumeric()
            || !e
                .diversity_class
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
            || e.summary.trim().is_empty()
            || e.summary.chars().count() > 120
            || e.mask_key.trim().is_empty()
            || e.mask_key.chars().count() > 256
            || e.region_ids.len() > 64
            || e.region_ids.iter().collect::<BTreeSet<_>>().len() != e.region_ids.len()
            || e.region_ids
                .iter()
                .any(|r| !identifier(r) || regions.is_some_and(|rs| !rs.contains(r)))
            || e.heuristic_rank.is_some_and(|r| r > 1_000_000)
            || e.influence
                .as_deref()
                .is_some_and(|s| !["high", "medium", "low", "coarse", "unknown"].contains(&s))
        {
            return Err(format!(
                "legal_experiments[{i}]: invalid bounded catalogue entry"
            ));
        }
        if !ids.insert(&e.experiment_id) || !masks.insert(&e.mask_key) {
            return Err(format!(
                "legal_experiments[{i}]: duplicate experiment_id or mask_key"
            ));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Effect {
    pub diversity_class: String,
    pub delta_objective: f64,
}
pub type Effects = BTreeMap<String, BTreeMap<String, Effect>>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Excluded {
    #[serde(flatten)]
    pub experiment: Experiment,
    pub reason: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
}
pub fn exclude_duplicates(
    experiments: &[Experiment],
    parent_id: &str,
    parent_mask: &str,
    evaluated: &BTreeMap<String, String>,
    effects: &Effects,
) -> (Vec<Experiment>, Vec<Excluded>) {
    let (mut legal, mut excluded) = (vec![], vec![]);
    for e in experiments {
        let (reason, candidate) = if e.mask_key == parent_mask {
            ("no_op_mask", None)
        } else if let Some(id) = evaluated.get(&e.mask_key) {
            ("mask_already_evaluated", Some(id.clone()))
        } else if effects
            .get(parent_id)
            .is_some_and(|x| x.contains_key(&e.experiment_id))
        {
            ("experiment_already_tried_at_parent", None)
        } else {
            legal.push(e.clone());
            continue;
        };
        excluded.push(Excluded {
            experiment: e.clone(),
            reason: reason.into(),
            candidate_id: candidate,
        });
    }
    (legal, excluded)
}
pub fn shortlist(legal: &[Experiment], maximum: usize) -> (Vec<Experiment>, usize) {
    if legal.len() <= maximum {
        return (legal.to_vec(), 0);
    }
    let mut ranked: Vec<_> = legal.iter().collect();
    ranked.sort_by_key(|e| {
        (
            e.heuristic_rank.is_none(),
            e.heuristic_rank.unwrap_or(0),
            &e.experiment_id,
        )
    });
    let mut classes: BTreeMap<&str, VecDeque<usize>> = BTreeMap::new();
    for (i, e) in ranked.iter().enumerate() {
        classes.entry(&e.diversity_class).or_default().push_back(i);
    }
    let mut chosen = vec![];
    while chosen.len() < maximum {
        for rows in classes.values_mut() {
            if chosen.len() == maximum {
                break;
            }
            if let Some(i) = rows.pop_front() {
                chosen.push(i);
            }
        }
    }
    chosen.sort_unstable();
    (
        chosen.iter().map(|&i| ranked[i].clone()).collect(),
        legal.len() - chosen.len(),
    )
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub experiment_id: String,
    pub rule: String,
    pub detail: ChoiceDetail,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoiceDetail {
    pub class_visits_at_parent: usize,
    pub best_known_effect_elsewhere: Option<f64>,
    pub diversity_class: String,
}
pub fn deterministic_choice(
    parent_id: &str,
    legal: &[Experiment],
    effects: &Effects,
) -> Result<Choice> {
    let mut visits: BTreeMap<&str, usize> = BTreeMap::new();
    let mut known: BTreeMap<&str, f64> = BTreeMap::new();
    for (owner, rows) in effects {
        for (id, row) in rows {
            if !row.delta_objective.is_finite() {
                return Err("Recorded effect is nonfinite".into());
            }
            if owner == parent_id {
                *visits.entry(&row.diversity_class).or_default() += 1;
            } else {
                known
                    .entry(id)
                    .and_modify(|k| *k = k.min(row.delta_objective))
                    .or_insert(row.delta_objective);
            }
        }
    }
    let e = legal
        .iter()
        .min_by(|a, b| {
            visits
                .get(a.diversity_class.as_str())
                .copied()
                .unwrap_or(0)
                .cmp(&visits.get(b.diversity_class.as_str()).copied().unwrap_or(0))
                .then_with(|| {
                    known
                        .get(a.experiment_id.as_str())
                        .unwrap_or(&0.0)
                        .partial_cmp(known.get(b.experiment_id.as_str()).unwrap_or(&0.0))
                        .expect("finite effects validated")
                })
                .then_with(|| a.experiment_id.cmp(&b.experiment_id))
        })
        .ok_or("No legal experiment remains for this parent")?;
    Ok(Choice {
        experiment_id: e.experiment_id.clone(),
        rule: CONTROL_RULE.into(),
        detail: ChoiceDetail {
            class_visits_at_parent: visits.get(e.diversity_class.as_str()).copied().unwrap_or(0),
            best_known_effect_elsewhere: known.get(e.experiment_id.as_str()).copied(),
            diversity_class: e.diversity_class.clone(),
        },
    })
}
pub fn attempt_seed(master_seed: u32, round_index: u32, attempt: u32) -> u32 {
    ((u64::from(master_seed) * 1_000_003
        + u64::from(round_index) * 10_007
        + u64::from(attempt) * 101)
        % 2_147_483_647) as u32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CandidateScore {
    pub candidate_id: String,
    pub mask_key: String,
    pub status: String,
    pub objective: Option<f64>,
}
/// Preserve first evaluation order on ties, and one candidate per lowered mask.
pub fn beam(candidates: &[CandidateScore], width: usize) -> Result<Vec<String>> {
    if !(1..=4).contains(&width) {
        return Err("Beam width must be 1..4".into());
    }
    let mut ranked = vec![];
    let mut ids = BTreeSet::new();
    for (order, c) in candidates.iter().enumerate() {
        if !identifier(&c.candidate_id) || !ids.insert(&c.candidate_id) {
            return Err("Candidate IDs must be distinct bounded identifiers".into());
        }
        if c.status == "evaluated" {
            let score = c
                .objective
                .filter(|x| x.is_finite() && *x >= 0.0)
                .ok_or("Evaluated candidate needs a finite objective")?;
            ranked.push((order, c, score));
        }
    }
    ranked.sort_by(|a, b| {
        a.2.partial_cmp(&b.2)
            .expect("finite validated")
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut masks = BTreeSet::new();
    Ok(ranked
        .into_iter()
        .filter(|(_, c, _)| masks.insert(&c.mask_key))
        .take(width)
        .map(|(_, c, _)| c.candidate_id.clone())
        .collect())
}
pub fn active_parent<'a>(
    beam: &'a [String],
    exhausted: &[String],
    round_index: u32,
) -> Option<&'a str> {
    let eligible: Vec<_> = beam.iter().filter(|id| !exhausted.contains(id)).collect();
    if eligible.is_empty() {
        None
    } else {
        Some(eligible[round_index as usize % eligible.len()])
    }
}
