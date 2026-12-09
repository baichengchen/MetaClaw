//! Provisional sampled S11 objective. Qualification requires a separate evaluator verdict.
use crate::{Result, identifier};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub id: String,
    pub frequency_hz: u64,
    pub threshold_db: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    pub targets: Vec<Target>,
    pub sample_tolerance_hz: u64,
    pub min_improvement_db: f64,
}
impl Objective {
    pub fn validate(&self) -> Result<()> {
        if !(1..=32).contains(&self.targets.len())
            || !self.min_improvement_db.is_finite()
            || !(0.0..=100.0).contains(&self.min_improvement_db)
            || self.sample_tolerance_hz > 1_000_000_000_000
        {
            return Err("Objective requires 1..32 targets, bounded tolerance and a finite improvement resolution".into());
        }
        let (mut ids, mut frequencies) = (BTreeSet::new(), BTreeSet::new());
        for t in &self.targets {
            if !identifier(&t.id)
                || !(1..=1_000_000_000_000).contains(&t.frequency_hz)
                || !t.threshold_db.is_finite()
                || !(-100.0..=0.0).contains(&t.threshold_db)
                || !ids.insert(&t.id)
                || !frequencies.insert(t.frequency_hz)
            {
                return Err(
                    "Targets need distinct IDs/frequencies and finite thresholds in [-100,0] dB"
                        .into(),
                );
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetScore {
    pub id: String,
    pub frequency_hz: u64,
    pub sample_hz: u64,
    pub s11_db: f64,
    pub threshold_db: f64,
    pub met: bool,
    pub miss_db: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub objective: f64,
    pub targets: Vec<TargetScore>,
    pub all_met: bool,
    pub sample_count: usize,
}
pub fn score(samples: &[(u64, f64)], objective: &Objective) -> Result<Score> {
    objective.validate()?;
    if !(1..=4096).contains(&samples.len()) {
        return Err("1..4096 sampled S11 rows required".into());
    }
    let mut previous = 0;
    for &(frequency, s11) in samples {
        if frequency <= previous || !s11.is_finite() || !(-200.0..=50.0).contains(&s11) {
            return Err(
                "Samples require ascending positive integer Hz and finite S11 in [-200,50] dB"
                    .into(),
            );
        }
        previous = frequency;
    }
    let mut targets = vec![];
    let mut total = 0.0;
    for t in &objective.targets {
        let &(frequency, s11) = samples
            .iter()
            .min_by_key(|&&(f, _)| (f.abs_diff(t.frequency_hz), f))
            .expect("nonempty validated");
        if frequency.abs_diff(t.frequency_hz) > objective.sample_tolerance_hz {
            return Err(format!(
                "missing_sample: no sample within {} Hz of {}",
                objective.sample_tolerance_hz, t.id
            ));
        }
        let miss = (s11 - t.threshold_db).max(0.0);
        total += miss;
        targets.push(TargetScore {
            id: t.id.clone(),
            frequency_hz: t.frequency_hz,
            sample_hz: frequency,
            s11_db: s11,
            threshold_db: t.threshold_db,
            met: miss == 0.0,
            miss_db: miss,
        });
    }
    Ok(Score {
        objective: total,
        all_met: targets.iter().all(|t| t.met),
        targets,
        sample_count: samples.len(),
    })
}
pub fn accepted(parent: f64, candidate: f64, resolution: f64) -> bool {
    parent.is_finite()
        && candidate.is_finite()
        && resolution.is_finite()
        && resolution >= 0.0
        && parent - candidate > resolution
}
pub fn effect_label(change: f64, resolution: f64) -> Result<&'static str> {
    if !change.is_finite() || !resolution.is_finite() || resolution < 0.0 {
        return Err("Finite effect and nonnegative resolution required".into());
    }
    Ok(if change < -resolution {
        "improved"
    } else if change > resolution {
        "worsened"
    } else {
        "inconclusive"
    })
}
