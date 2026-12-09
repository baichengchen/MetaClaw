//! Versioned sampled center-dip matching. No solver or campaign owner.
//!
//! The old band-mean gates and flags are reused without changing their meaning.
//! A quadratic relative bowl supplies a continuous guide even while the minimum
//! of a measured curve remains at the same endpoint sample.
use crate::{Result, band_mean, lattice};
use serde::{Deserialize, Serialize};
use serde_json::Number;

pub const SCHEMA: &str = "metaclaw.band-center-objective/1";
pub const SCORE_SCHEMA: &str = "metaclaw.band-center-score/1";
pub const CENTER_INDEX: usize = band_mean::SAMPLES_PER_BAND / 2;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Objective {
    pub schema: String,
    pub bands: Vec<band_mean::Band>,
    pub mean_threshold_db: f64,
    pub ideal_threshold_db: f64,
    pub passivity_magnitude_tolerance: f64,
    pub center_target_db: f64,
    pub edge_contrast_db: f64,
    pub center_window_samples: usize,
    pub neighbor_prominence_db: f64,
}
impl Objective {
    pub fn mean_objective(&self) -> band_mean::Objective {
        band_mean::Objective {
            schema: band_mean::SCHEMA.into(),
            bands: self.bands.clone(),
            mean_threshold_db: self.mean_threshold_db,
            ideal_threshold_db: self.ideal_threshold_db,
            passivity_magnitude_tolerance: self.passivity_magnitude_tolerance,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA {
            return Err("Current band-center objective schema required".into());
        }
        self.mean_objective().validate()?;
        if !self.center_target_db.is_finite()
            || !(-100.0..=self.mean_threshold_db).contains(&self.center_target_db)
            || !self.edge_contrast_db.is_finite()
            || !(1e-6..=100.0).contains(&self.edge_contrast_db)
            || !self.neighbor_prominence_db.is_finite()
            || !(1e-6..=100.0).contains(&self.neighbor_prominence_db)
            || self.center_window_samples >= CENTER_INDEX
        {
            return Err("Finite center depth in [-100,mean threshold], edge contrast and neighbor prominence in [1e-6,100] dB, and interior center window0..9 required".into());
        }
        for band in &self.bands {
            let intervals = band.stop_hz - band.start_hz;
            let count = (band_mean::SAMPLES_PER_BAND - 1) as u64;
            if intervals % count != 0 {
                return Err("Center profile requires21 equally spaced whole-Hz points".into());
            }
            let step = intervals / count;
            if band
                .frequencies_hz
                .iter()
                .enumerate()
                .any(|(index, &frequency)| frequency != band.start_hz + index as u64 * step)
                || band.start_hz + intervals / 2 != band.frequencies_hz[CENTER_INDEX]
            {
                return Err("Exact center must be sample10 at the arithmetic band midpoint; no interpolated center".into());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShapePoint {
    pub frequency_hz: u64,
    pub normalized_offset: f64,
    pub required_margin_db: f64,
    pub bowl_deficit_db: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BandScore {
    #[serde(flatten)]
    pub matching: band_mean::BandScore,
    pub center_index: usize,
    pub center_frequency_hz: u64,
    pub center_s11_db: f64,
    pub minimum_index: usize,
    pub minimum_frequency_hz: u64,
    pub minimum_s11_db: f64,
    pub minimum_offset_hz: i64,
    pub minimum_offset_samples: i64,
    pub minimum_is_interior: bool,
    pub minimum_within_center_window: bool,
    pub local_left_prominence_db: Option<f64>,
    pub local_right_prominence_db: Option<f64>,
    pub local_minimum_met: bool,
    pub dip_location_met: bool,
    pub left_endpoint_contrast_db: f64,
    pub right_endpoint_contrast_db: f64,
    pub endpoint_contrast_met: bool,
    pub centered_mean_matching: bool,
    pub exact_center_depth_met: bool,
    pub full_center_targets_met: bool,
    pub center_depth_deficit_db: f64,
    pub maximum_bowl_deficit_db: f64,
    pub bowl_target_met: bool,
    pub shape_points: Vec<ShapePoint>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Score {
    pub schema: String,
    pub objective: Objective,
    pub sample_count: usize,
    pub bands: Vec<BandScore>,
    /// Mean acceptance only, identical to band_mean::Score::acceptable.
    pub acceptable: bool,
    /// All63 pointwise ideal acceptance, identical to band_mean::Score::ideal.
    pub ideal: bool,
    pub dip_locations_met: bool,
    pub endpoint_contrasts_met: bool,
    pub centered_mean_matching: bool,
    pub exact_center_depth_met: bool,
    pub full_center_targets_met: bool,
    pub bowl_target_met: bool,
    /// Maximum mean excess; maximum of3center-depth+63bowl deficits; their
    /// mean squared deficit; arithmetic mean of the3exact-center dB values.
    pub rank: [f64; 4],
    pub scope: String,
}
impl Score {
    pub fn lattice_rank(&self) -> Result<lattice::Rank> {
        self.rank
            .iter()
            .map(|&value| Number::from_f64(value).ok_or_else(|| "Finite rank required".into()))
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }
}

fn mean(values: &[f64]) -> f64 {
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

pub fn score(samples: &[band_mean::Sample], objective: &Objective) -> Result<Score> {
    objective.validate()?;
    // Reuse roster, finite magnitude, underflow, phase and passivity admission.
    let matching = band_mean::score(samples, &objective.mean_objective())?;
    let mut bands = Vec::with_capacity(band_mean::BAND_COUNT);
    let mut deficits =
        Vec::with_capacity(band_mean::BAND_COUNT * (band_mean::SAMPLES_PER_BAND + 1));
    for base in &matching.bands {
        let center = &base.points[CENTER_INDEX];
        let mut minimum_index = 0;
        for (index, point) in base.points.iter().enumerate().skip(1) {
            // Strict comparison retains the lower frequency on complete ties.
            if point.s11_db < base.points[minimum_index].s11_db {
                minimum_index = index;
            }
        }
        let minimum = &base.points[minimum_index];
        let interior = minimum_index > 0 && minimum_index + 1 < base.points.len();
        let left_prominence =
            interior.then(|| base.points[minimum_index - 1].s11_db - minimum.s11_db);
        let right_prominence =
            interior.then(|| base.points[minimum_index + 1].s11_db - minimum.s11_db);
        let local_minimum_met = left_prominence
            .is_some_and(|value| value >= objective.neighbor_prominence_db)
            && right_prominence.is_some_and(|value| value >= objective.neighbor_prominence_db);
        let within = minimum_index.abs_diff(CENTER_INDEX) <= objective.center_window_samples;
        let dip_location_met = interior && within && local_minimum_met;
        let left_contrast = base.points[0].s11_db - minimum.s11_db;
        let right_contrast = base.points[base.points.len() - 1].s11_db - minimum.s11_db;
        let endpoint_contrast_met = left_contrast >= objective.edge_contrast_db
            && right_contrast >= objective.edge_contrast_db;
        let center_depth_deficit = (center.s11_db - objective.center_target_db).max(0.0);
        deficits.push(center_depth_deficit);
        let mut shape_points = Vec::with_capacity(base.points.len());
        for point in &base.points {
            let offset = point.frequency_hz as f64 - center.frequency_hz as f64;
            let half_width = if offset < 0.0 {
                center.frequency_hz - base.start_hz
            } else {
                base.stop_hz - center.frequency_hz
            } as f64;
            let normalized = offset / half_width;
            let margin = objective.edge_contrast_db * normalized * normalized;
            let deficit = (center.s11_db + margin - point.s11_db).max(0.0);
            deficits.push(deficit);
            shape_points.push(ShapePoint {
                frequency_hz: point.frequency_hz,
                normalized_offset: normalized,
                required_margin_db: margin,
                bowl_deficit_db: deficit,
            });
        }
        let maximum_bowl_deficit = shape_points
            .iter()
            .map(|p| p.bowl_deficit_db)
            .fold(0.0, f64::max);
        let centered_mean_matching = base.acceptable && dip_location_met && endpoint_contrast_met;
        let exact_center_depth_met = center.s11_db <= objective.center_target_db;
        bands.push(BandScore {
            matching: base.clone(),
            center_index: CENTER_INDEX,
            center_frequency_hz: center.frequency_hz,
            center_s11_db: center.s11_db,
            minimum_index,
            minimum_frequency_hz: minimum.frequency_hz,
            minimum_s11_db: minimum.s11_db,
            minimum_offset_hz: minimum.frequency_hz as i64 - center.frequency_hz as i64,
            minimum_offset_samples: minimum_index as i64 - CENTER_INDEX as i64,
            minimum_is_interior: interior,
            minimum_within_center_window: within,
            local_left_prominence_db: left_prominence,
            local_right_prominence_db: right_prominence,
            local_minimum_met,
            dip_location_met,
            left_endpoint_contrast_db: left_contrast,
            right_endpoint_contrast_db: right_contrast,
            endpoint_contrast_met,
            centered_mean_matching,
            exact_center_depth_met,
            full_center_targets_met: centered_mean_matching && exact_center_depth_met,
            center_depth_deficit_db: center_depth_deficit,
            maximum_bowl_deficit_db: maximum_bowl_deficit,
            bowl_target_met: maximum_bowl_deficit == 0.0,
            shape_points,
        });
    }
    let rank = [
        matching.rank[0],
        deficits.iter().copied().fold(0.0, f64::max),
        mean(
            &deficits
                .iter()
                .map(|value| value * value)
                .collect::<Vec<_>>(),
        ),
        mean(
            &bands
                .iter()
                .map(|band| band.center_s11_db)
                .collect::<Vec<_>>(),
        ),
    ];
    if rank.iter().any(|value| !value.is_finite()) {
        return Err("Nonfinite center aggregate metric".into());
    }
    Ok(Score {
        schema: SCORE_SCHEMA.into(),
        objective: objective.clone(),
        sample_count: matching.sample_count,
        acceptable: matching.acceptable,
        ideal: matching.ideal,
        dip_locations_met: bands.iter().all(|band| band.dip_location_met),
        endpoint_contrasts_met: bands.iter().all(|band| band.endpoint_contrast_met),
        centered_mean_matching: bands.iter().all(|band| band.centered_mean_matching),
        exact_center_depth_met: bands.iter().all(|band| band.exact_center_depth_met),
        full_center_targets_met: bands.iter().all(|band| band.full_center_targets_met),
        bowl_target_met: bands.iter().all(|band| band.bowl_target_met),
        bands,
        rank,
        scope: "Sampled center-dip and mean matching only. Exact center depth, sampled dip location and bowl guide are distinct. Numerical convergence and physical qualification require independent evaluator evidence.".into(),
    })
}
