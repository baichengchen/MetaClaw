//! Versioned three-band sampled matching metrics. No solver or campaign owner.
//!
//! Mean matching is the arithmetic mean of `20 log10(|S11|)` within each
//! declared band. It is not pooled across bands or computed from mean power.
//! Numerical convergence and physical qualification remain external gates.
use crate::{Result, identifier, lattice};
use serde::{Deserialize, Deserializer, Serialize, de::Error};
use serde_json::{Number, Value};
use std::collections::BTreeSet;

pub const SCHEMA: &str = "metaclaw.band-mean-objective/1";
pub const SCORE_SCHEMA: &str = "metaclaw.band-mean-score/1";
pub const BAND_COUNT: usize = 3;
pub const SAMPLES_PER_BAND: usize = 21;
const MAX_FREQUENCY_HZ: u64 = 10_000_000_000_000;

// Frequencies are exact whole-Hz identities. Equivalent finite JSON numeric
// notation (2400000000, 2400000000.0, 2.4e9) must not change that identity.
fn parse_hz(value: &Value) -> Result<u64> {
    let hz = value
        .as_u64()
        .or_else(|| {
            value.as_f64().and_then(|hz| {
                (hz.is_finite()
                    && (1.0..=MAX_FREQUENCY_HZ as f64).contains(&hz)
                    && hz.fract() == 0.0)
                    .then_some(hz as u64)
            })
        })
        .ok_or("Frequency must be a finite positive whole-Hz number")?;
    if !(1..=MAX_FREQUENCY_HZ).contains(&hz) {
        return Err("Frequency outside supported whole-Hz range".into());
    }
    Ok(hz)
}
fn deserialize_hz<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<u64, D::Error> {
    parse_hz(&Value::deserialize(deserializer)?).map_err(D::Error::custom)
}
fn deserialize_frequencies<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<u64>, D::Error> {
    Vec::<Value>::deserialize(deserializer)?
        .iter()
        .map(|value| parse_hz(value).map_err(D::Error::custom))
        .collect()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub id: String,
    #[serde(deserialize_with = "deserialize_hz")]
    pub start_hz: u64,
    #[serde(deserialize_with = "deserialize_hz")]
    pub stop_hz: u64,
    #[serde(deserialize_with = "deserialize_frequencies")]
    pub frequencies_hz: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    pub schema: String,
    pub bands: Vec<Band>,
    pub mean_threshold_db: f64,
    pub ideal_threshold_db: f64,
    /// Absolute allowance in dimensionless |S11|, not dB or power units.
    /// A sample above 1 + this allowance refuses; it is never clamped.
    pub passivity_magnitude_tolerance: f64,
}
impl Objective {
    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA
            || self.bands.len() != BAND_COUNT
            || !self.mean_threshold_db.is_finite()
            || !(-100.0..=0.0).contains(&self.mean_threshold_db)
            || !self.ideal_threshold_db.is_finite()
            || !(-100.0..=self.mean_threshold_db).contains(&self.ideal_threshold_db)
            || !self.passivity_magnitude_tolerance.is_finite()
            || !(0.0..=0.05).contains(&self.passivity_magnitude_tolerance)
        {
            return Err("Current three-band schema, finite ordered dB thresholds and explicit |S11| passivity tolerance in [0,.05] required".into());
        }
        let mut ids = BTreeSet::new();
        let mut previous_stop = 0;
        for band in &self.bands {
            if !identifier(&band.id)
                || !ids.insert(&band.id)
                || band.start_hz <= previous_stop
                || band.stop_hz <= band.start_hz
                || band.stop_hz > MAX_FREQUENCY_HZ
                || band.frequencies_hz.len() != SAMPLES_PER_BAND
                || band.frequencies_hz.first() != Some(&band.start_hz)
                || band.frequencies_hz.last() != Some(&band.stop_hz)
                || band
                    .frequencies_hz
                    .windows(2)
                    .any(|pair| pair[1] <= pair[0])
                || band
                    .frequencies_hz
                    .iter()
                    .any(|hz| !(band.start_hz..=band.stop_hz).contains(hz))
            {
                return Err("Three distinct ordered nonoverlapping bands each require exactly 21 ascending exact frequencies including both endpoints".into());
            }
            previous_stop = band.stop_hz;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    #[serde(deserialize_with = "deserialize_hz")]
    pub frequency_hz: u64,
    pub s11: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PointScore {
    pub frequency_hz: u64,
    pub s11: [f64; 2],
    pub magnitude: f64,
    pub s11_db: f64,
    pub ideal_met: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BandScore {
    pub id: String,
    pub start_hz: u64,
    pub stop_hz: u64,
    pub sample_count: usize,
    pub mean_s11_db: f64,
    pub worst_s11_db: f64,
    pub mean_excess_db: f64,
    pub acceptable: bool,
    pub ideal: bool,
    pub points: Vec<PointScore>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Score {
    pub schema: String,
    pub objective: Objective,
    pub sample_count: usize,
    pub bands: Vec<BandScore>,
    /// Every band's arithmetic mean meets its threshold.
    pub acceptable: bool,
    /// Every individual sample meets the ideal threshold.
    pub ideal: bool,
    /// Lexicographic minimization: maximum positive band-mean excess,
    /// maximum positive pointwise ideal excess, mean squared positive
    /// pointwise ideal excess, then the arithmetic mean of band means.
    pub rank: [f64; 4],
    pub scope: String,
}
impl Score {
    /// Directly usable by the existing replayable named-lattice controller.
    pub fn lattice_rank(&self) -> Result<lattice::Rank> {
        self.rank
            .iter()
            .map(|&value| Number::from_f64(value).ok_or_else(|| "Finite rank required".into()))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankedCandidate {
    pub id: String,
    /// None denotes an unavailable/unqualified outcome, never a numeric penalty.
    pub rank: lattice::Rank,
}

/// Stable first-wins selection using the existing exact lexicographic comparator.
/// The campaign owner remains responsible for admitting each supplied rank.
pub fn select_best(candidates: &[RankedCandidate]) -> Result<Option<RankedCandidate>> {
    if candidates.len() > 4096 {
        return Err("At most 4096 retained candidate ranks may be selected".into());
    }
    let mut ids = BTreeSet::new();
    let mut best: Option<RankedCandidate> = None;
    for candidate in candidates {
        if !identifier(&candidate.id)
            || !ids.insert(&candidate.id)
            || candidate.rank.as_ref().is_some_and(|rank| rank.len() != 4)
        {
            return Err("Distinct candidate IDs and a null or four-component rank required".into());
        }
        let empty_rank = None;
        let incumbent = best
            .as_ref()
            .map_or(&empty_rank, |candidate| &candidate.rank);
        if lattice::improves(&candidate.rank, incumbent)? {
            best = Some(candidate.clone());
        }
    }
    Ok(best)
}

fn mean(values: &[f64]) -> f64 {
    // Neumaier summation avoids avoidable cancellation and ordering drift.
    let (mut sum, mut correction) = (0.0_f64, 0.0_f64);
    for &value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    (sum + correction) / values.len() as f64
}

pub fn score(samples: &[Sample], objective: &Objective) -> Result<Score> {
    objective.validate()?;
    if samples.len() != BAND_COUNT * SAMPLES_PER_BAND {
        return Err("Exactly 63 samples are required by the declared three-band roster".into());
    }
    let roster = objective
        .bands
        .iter()
        .flat_map(|band| band.frequencies_hz.iter());
    let mut points = Vec::with_capacity(samples.len());
    for (sample, &expected_hz) in samples.iter().zip(roster) {
        if sample.frequency_hz != expected_hz {
            return Err("Samples must match the complete ascending declared frequency roster exactly; no missing, duplicate, interpolated, out-of-band or additional point".into());
        }
        if sample.s11.iter().any(|value| !value.is_finite()) {
            return Err("Finite real and imaginary S11 components required".into());
        }
        let magnitude = sample.s11[0].hypot(sample.s11[1]);
        if !magnitude.is_normal() {
            return Err("Zero, underflowed/subnormal or nonfinite S11 magnitude is unscoreable; no dB floor is invented".into());
        }
        if magnitude > 1.0 + objective.passivity_magnitude_tolerance {
            return Err("S11 exceeds the explicit dimensionless-magnitude passivity tolerance; no clipping performed".into());
        }
        let db = 20.0 * magnitude.log10();
        if !db.is_finite() {
            return Err("Finite S11 dB required".into());
        }
        points.push(PointScore {
            frequency_hz: expected_hz,
            s11: sample.s11,
            magnitude,
            s11_db: db,
            ideal_met: db <= objective.ideal_threshold_db,
        });
    }
    let bands: Vec<_> = objective
        .bands
        .iter()
        .zip(points.as_chunks::<SAMPLES_PER_BAND>().0)
        .map(|(band, points)| {
            let values = points.iter().map(|point| point.s11_db).collect::<Vec<_>>();
            let average = mean(&values);
            let worst = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            BandScore {
                id: band.id.clone(),
                start_hz: band.start_hz,
                stop_hz: band.stop_hz,
                sample_count: points.len(),
                mean_s11_db: average,
                worst_s11_db: worst,
                mean_excess_db: (average - objective.mean_threshold_db).max(0.0),
                acceptable: average <= objective.mean_threshold_db,
                ideal: points.iter().all(|point| point.ideal_met),
                points: points.to_vec(),
            }
        })
        .collect();
    let ideal_excesses = points
        .iter()
        .map(|point| (point.s11_db - objective.ideal_threshold_db).max(0.0))
        .collect::<Vec<_>>();
    let rank = [
        bands
            .iter()
            .map(|band| band.mean_excess_db)
            .fold(0.0, f64::max),
        ideal_excesses.iter().copied().fold(0.0, f64::max),
        mean(
            &ideal_excesses
                .iter()
                .map(|value| value * value)
                .collect::<Vec<_>>(),
        ),
        mean(
            &bands
                .iter()
                .map(|band| band.mean_s11_db)
                .collect::<Vec<_>>(),
        ),
    ];
    if rank.iter().any(|value| !value.is_finite()) {
        return Err("Nonfinite aggregate matching metric".into());
    }
    Ok(Score {
        schema: SCORE_SCHEMA.into(),
        objective: objective.clone(),
        sample_count: samples.len(),
        acceptable: bands.iter().all(|band| band.acceptable),
        ideal: bands.iter().all(|band| band.ideal),
        bands,
        rank,
        scope: "Sampled matching metrics only; numerical convergence and physical qualification require separate evaluator evidence".into(),
    })
}
