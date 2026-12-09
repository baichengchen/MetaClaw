use super::Trace;
use crate::network::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
pub struct Marker {
    pub frequency_hz: f64,
    pub magnitude: f64,
    pub magnitude_db: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Bandwidth {
    pub lower_hz: f64,
    pub upper_hz: f64,
    pub width_hz: f64,
}

#[derive(Debug, Serialize)]
pub struct Markers {
    pub min: Marker,
    pub max: Marker,
    /// Frequency of the sampled transmission peak or reflection minimum.
    /// An extremum at the sweep edge or a flat trace cannot establish resonance.
    pub f0_hz: Option<f64>,
    pub bandwidth_3db: Option<Bandwidth>,
    pub bandwidth_10db: Option<Bandwidth>,
    /// Peak frequency divided by the relative -3 dB transmission width.
    pub loaded_q: Option<f64>,
}

fn interpolate_x(x0: f64, x1: f64, y0: f64, y1: f64, target: f64) -> f64 {
    x0 + (x1 - x0) * ((target - y0) / (y1 - y0))
}

/// Search outward only as far as the first crossing so disjoint resonances
/// never get combined. Interpolate linearly in |S| on the physical Hz axis.
fn width(f: &[f64], m: &[f64], center: usize, drop_db: f64, reflection: bool) -> Option<Bandwidth> {
    let target = 10_f64.powf(-drop_db / 20.) * if reflection { 1. } else { m[center] };
    let outside = |v: f64| if reflection { v >= target } else { v <= target };
    if outside(m[center]) {
        return None;
    }
    let lo = (0..center).rev().find(|&i| outside(m[i]))?;
    let hi = (center + 1..f.len()).find(|&i| outside(m[i]))?;
    let lower_hz = interpolate_x(f[lo], f[lo + 1], m[lo], m[lo + 1], target);
    let upper_hz = interpolate_x(f[hi - 1], f[hi], m[hi - 1], m[hi], target);
    let width_hz = upper_hz - lower_hz;
    (width_hz > 0.).then_some(Bandwidth {
        lower_hz,
        upper_hz,
        width_hz,
    })
}

pub(super) fn find(f: &[f64], m: &[f64], reflection: bool) -> Markers {
    let (mut min, mut max) = (0, 0);
    for i in 1..m.len() {
        if m[i] < m[min] {
            min = i;
        }
        if m[i] > m[max] {
            max = i;
        }
    }
    let marker = |i: usize| Marker {
        frequency_hz: f[i],
        magnitude: m[i],
        magnitude_db: (m[i] > 0.).then(|| 20. * m[i].log10()),
    };
    let center = if reflection { min } else { max };
    let f0_hz = (center > 0 && center + 1 < m.len() && m[min] < m[max]).then_some(f[center]);
    let bandwidth_3db = f0_hz.and_then(|_| width(f, m, center, 3., reflection));
    let bandwidth_10db = f0_hz.and_then(|_| width(f, m, center, 10., reflection));
    let loaded_q = bandwidth_3db.as_ref().and_then(|bw| {
        let q = f[center] / bw.width_hz;
        (!reflection && q.is_finite()).then_some(q)
    });
    Markers {
        min: marker(min),
        max: marker(max),
        f0_hz,
        bandwidth_3db,
        bandwidth_10db,
        loaded_q,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskMetric {
    InsertionLossDb,
    ReturnLossDb,
    LogMagDb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Comparison {
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LimitMask {
    pub parameter: String,
    pub metric: MaskMetric,
    pub op: Comparison,
    pub limit_db: f64,
    pub f_min_hz: f64,
    pub f_max_hz: f64,
}

#[derive(Debug, Serialize)]
pub struct RuleVerdict {
    pub rule: LimitMask,
    pub passed: bool,
    pub evaluated_points: usize,
    pub violations: usize,
    pub worst_frequency_hz: f64,
    /// Exact zeros give +infinite loss / -infinite log magnitude. Both the
    /// value and margin then serialize to null; the verdict still uses infinity.
    pub worst_value_db: Option<f64>,
    pub worst_margin_db: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct MaskVerdict {
    /// Null when no masks were requested.
    pub passed: Option<bool>,
    pub rules: Vec<RuleVerdict>,
}

fn evaluate_one(f: &[f64], traces: &[Trace], rule: &LimitMask) -> Result<RuleVerdict> {
    if !rule.limit_db.is_finite()
        || !rule.f_min_hz.is_finite()
        || !rule.f_max_hz.is_finite()
        || rule.f_min_hz > rule.f_max_hz
        || rule.f_min_hz < f[0]
        || rule.f_max_hz > f[f.len() - 1]
    {
        return Err(
            "A VNA mask requires a finite limit and an ordered band within the supplied sweep"
                .into(),
        );
    }
    let trace = traces
        .iter()
        .find(|t| t.parameter == rule.parameter)
        .ok_or_else(|| format!("Mask parameter {} is absent", rule.parameter))?;
    let reflection = trace.input_port == trace.output_port;
    if (reflection && rule.metric == MaskMetric::InsertionLossDb)
        || (!reflection && rule.metric == MaskMetric::ReturnLossDb)
    {
        return Err(
            "Return loss requires a reflection trace and insertion loss a transmission trace"
                .into(),
        );
    }
    let m = &trace.linear_mag;
    // Missing band endpoints are evaluated with piecewise-linear |S|. Within
    // a segment neither |S| nor its dB value has an untested interior extremum.
    let at = |hz: f64| match f.binary_search_by(|value| value.partial_cmp(&hz).unwrap()) {
        Ok(i) => m[i],
        Err(i) => {
            let weight = (hz - f[i - 1]) / (f[i] - f[i - 1]);
            m[i - 1] + weight * (m[i] - m[i - 1])
        }
    };
    let mut evaluated_points = 0;
    let mut violations = 0;
    let mut worst_frequency_hz = rule.f_min_hz;
    let mut worst_value = 0.;
    let mut worst_margin = f64::INFINITY;
    let mut sample = |hz, mag: f64| {
        let db = 20. * mag.log10();
        let value = match rule.metric {
            MaskMetric::InsertionLossDb | MaskMetric::ReturnLossDb => -db,
            MaskMetric::LogMagDb => db,
        };
        let margin = match rule.op {
            Comparison::Lt | Comparison::Le => rule.limit_db - value,
            Comparison::Gt | Comparison::Ge => value - rule.limit_db,
        };
        if evaluated_points == 0 || margin < worst_margin {
            worst_margin = margin;
            worst_value = value;
            worst_frequency_hz = hz;
        }
        let passes = match rule.op {
            Comparison::Lt | Comparison::Gt => margin > 0.,
            Comparison::Le | Comparison::Ge => margin >= 0.,
        };
        evaluated_points += 1;
        violations += usize::from(!passes);
    };
    sample(rule.f_min_hz, at(rule.f_min_hz));
    let first = f.partition_point(|&hz| hz <= rule.f_min_hz);
    let end = f.partition_point(|&hz| hz < rule.f_max_hz);
    for i in first..end {
        sample(f[i], m[i]);
    }
    if rule.f_max_hz != rule.f_min_hz {
        sample(rule.f_max_hz, at(rule.f_max_hz));
    }
    Ok(RuleVerdict {
        rule: rule.clone(),
        passed: violations == 0,
        evaluated_points,
        violations,
        worst_frequency_hz,
        worst_value_db: worst_value.is_finite().then_some(worst_value),
        worst_margin_db: worst_margin.is_finite().then_some(worst_margin),
    })
}

pub(super) fn evaluate(f: &[f64], traces: &[Trace], masks: &[LimitMask]) -> Result<MaskVerdict> {
    let rules = masks
        .iter()
        .map(|r| evaluate_one(f, traces, r))
        .collect::<Result<Vec<_>>>()?;
    let passed = (!rules.is_empty()).then(|| rules.iter().all(|r| r.passed));
    Ok(MaskVerdict { passed, rules })
}
