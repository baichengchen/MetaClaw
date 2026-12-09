//! Opt-in repair of calibrated round-barrel band pins.
use super::{BOUNDS_TOLERANCE_MM, Result, Value, json};

pub(super) const METHOD: &str = "helper_lines_v1";
pub(super) const MIN_FEATURE_MM: f64 = 0.01;

pub(super) struct Band {
    pub(super) start: usize,
    pub(super) center: f64,
}

pub(super) fn merge_bands(
    points: &mut [f64],
    window_centers: &[usize],
    bands: &[Band],
    bounds: [f64; 2],
    axis: &str,
    report: &mut Vec<Value>,
) -> Result<()> {
    if bands.is_empty() {
        return Ok(());
    }
    let mut helper = vec![false; points.len()];
    for &center in window_centers {
        helper[center] = true;
    }
    for band in bands {
        helper[band.start..band.start + 2].fill(true);
    }
    let mut required: Vec<_> = points
        .iter()
        .zip(helper)
        .filter_map(|(&point, helper)| (!helper).then_some(point))
        .collect();
    required.sort_by(f64::total_cmp);

    let nearest = |point: f64| {
        let i = required.partition_point(|&line| line < point);
        [i.checked_sub(1), Some(i)]
            .into_iter()
            .flatten()
            .filter_map(|i| required.get(i).copied())
            .min_by(|a, b| (a - point).abs().total_cmp(&(b - point).abs()))
    };
    let mut changes = Vec::new();
    for band in bands {
        let pins = &mut points[band.start..band.start + 2];
        let anchors = [pins[0], pins[1]]
            .map(|pin| nearest(pin).filter(|line| (line - pin).abs() < MIN_FEATURE_MM));
        let collision = pins.iter().zip(anchors).position(|(pin, anchor)| {
            anchor.is_some_and(|line| (line - pin).abs() >= BOUNDS_TOLERANCE_MM)
        });
        let Some(i) = collision else { continue };
        let j = 1 - i;
        let anchor = anchors[i].unwrap();
        let mirror = 2. * band.center - anchor;
        let other = anchors[j].unwrap_or_else(|| {
            nearest(mirror)
                .filter(|line| (line - mirror).abs() < BOUNDS_TOLERANCE_MM)
                .unwrap_or(mirror)
        });
        let mut replacement = [anchor; 2];
        replacement[j] = other;
        if (other - mirror).abs() >= BOUNDS_TOLERANCE_MM
            || replacement[0] < bounds[0]
            || replacement[1] > bounds[1]
            || replacement[0] >= band.center
            || replacement[1] <= band.center
        {
            return Err("Round-barrel helper lines cannot merge into a centered band".into());
        }
        for (pin, line) in pins.iter_mut().zip(replacement) {
            if (*pin - line).abs() >= BOUNDS_TOLERANCE_MM {
                changes.push((*pin, line));
                *pin = line;
            }
        }
    }
    changes.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    changes.dedup_by(|a, b| {
        (a.0 - b.0).abs() < BOUNDS_TOLERANCE_MM && (a.1 - b.1).abs() < BOUNDS_TOLERANCE_MM
    });
    report.extend(
        changes
            .into_iter()
            .map(|(from, to)| json!({"axis": axis, "from_mm": from, "to_mm": to})),
    );
    Ok(())
}
