//! Original retained circuit-study contract. No model or numerical execution.
use crate::model::Result;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
pub mod view;
pub const STUDY: &str = include_str!("assets/study.json");
pub const EVIDENCE: &[u8] = include_bytes!("assets/evidence.zip");
pub const FREQUENCIES: [f64; 3] = [58e9, 60e9, 62e9];
pub type Matrix = [[f64; 2]; 2];
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub cq_ff: f64,
    pub lq_ph: f64,
    pub vcc_v: f64,
    pub vbias_v: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub id: String,
    pub origin: String,
    pub proposal: Proposal,
    pub frequency_hz: [f64; 3],
    pub s_re: [Matrix; 3],
    pub s_im: [Matrix; 3],
    pub pdc_w: f64,
    pub model_limits_passed: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adapter {
    pub id: String,
    pub run_id: String,
    pub inference_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gate {
    pub executed: bool,
    pub status: String,
    pub reason: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Gates {
    pub pngf: Gate,
    pub hfss: Gate,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Study {
    pub schema: String,
    pub study_id: String,
    pub created_at: String,
    pub adapter: Adapter,
    pub raw_proposal: String,
    pub selected_candidate_id: String,
    pub candidates: Vec<Candidate>,
    pub physical_gates: Gates,
    pub assumptions: Vec<String>,
    pub evidence_url: String,
}
fn text(s: &str) -> bool {
    !s.trim().is_empty() && s.encode_utf16().count() < 1_000_000
}
// Retained study timestamps use RFC3339. This reader does not import the browser's
// implementation-dependent legacy Date.parse spellings as an interchange format.
fn timestamp(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 20
        || !s.is_ascii()
        || [4, 7].iter().any(|i| b[*i] != b'-')
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return false;
    }
    let n = |a, z| s.get(a..z)?.parse::<u32>().ok();
    let Some((y, m, d, h, min, sec)) = n(0, 4)
        .zip(n(5, 7))
        .zip(n(8, 10))
        .zip(n(11, 13))
        .zip(n(14, 16))
        .zip(n(17, 19))
        .map(|(((((a, b), c), d), e), f)| (a, b, c, d, e, f))
    else {
        return false;
    };
    let days = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if y % 4 == 0 && (y % 100 != 0 || y % 400 == 0) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    if d == 0 || d > days || h > 23 || min > 59 || sec > 59 {
        return false;
    }
    let mut end = 19;
    if b[end] == b'.' {
        end += 1;
        let start = end;
        while end < b.len() && b[end].is_ascii_digit() {
            end += 1;
        }
        if start == end {
            return false;
        }
    }
    if s.get(end..) == Some("Z") {
        return true;
    }
    b.len() == end + 6
        && b"+-".contains(&b[end])
        && b[end + 3] == b':'
        && n(end + 1, end + 3).is_some_and(|v| v <= 23)
        && n(end + 4, end + 6).is_some_and(|v| v <= 59)
}
pub fn admit(raw: &str) -> Result<Study> {
    let fail = "Retained 60 GHz circuit study is missing or invalid; no RF results admitted";
    if raw.len() > 4_000_000 {
        return Err("Retained study exceeds admission limit".into());
    }
    let s: Study = serde_json::from_str(raw).map_err(|_| fail)?;
    if s.schema != "metahz.rfic60-study/1"
        || !text(&s.study_id)
        || !timestamp(&s.created_at)
        || !text(&s.raw_proposal)
        || !text(&s.selected_candidate_id)
        || s.evidence_url != "/rfic60/evidence.zip"
        || [&s.adapter.id, &s.adapter.run_id, &s.adapter.inference_id]
            .iter()
            .any(|v| !text(v))
        || s.assumptions.is_empty()
        || s.assumptions.iter().any(|v| !text(v))
        || s.candidates.is_empty()
        || s.candidates.len() > 128
    {
        return Err(fail.into());
    }
    for g in [&s.physical_gates.pngf, &s.physical_gates.hfss] {
        if g.executed || g.status != "blocked" || !text(&g.reason) {
            return Err(fail.into());
        }
    }
    let mut ids = BTreeSet::new();
    for c in &s.candidates {
        if !text(&c.id)
            || !text(&c.origin)
            || !ids.insert(&c.id)
            || c.frequency_hz != FREQUENCIES
            || !c.pdc_w.is_finite()
            || c.pdc_w < 0.
            || c.s_re
                .iter()
                .chain(&c.s_im)
                .flatten()
                .flatten()
                .any(|v| !v.is_finite())
            || [
                (c.proposal.cq_ff, 25., 60.),
                (c.proposal.lq_ph, 50., 130.),
                (c.proposal.vcc_v, 1.2, 1.5),
                (c.proposal.vbias_v, 1.05, 1.15),
            ]
            .iter()
            .any(|(v, a, b)| !v.is_finite() || v < a || v > b)
        {
            return Err(fail.into());
        }
    }
    if !ids.contains(&s.selected_candidate_id) {
        return Err(fail.into());
    }
    Ok(s)
}
#[derive(Debug, Serialize)]
pub struct Stability {
    pub k: Option<f64>,
    pub abs_delta: Option<f64>,
    pub status: &'static str,
}
pub fn db(real: f64, imaginary: f64) -> String {
    let m = real.hypot(imaginary);
    if m == 0. {
        "−∞".into()
    } else {
        format!("{:.3}", 20. * m.log10())
    }
}
/// Rollet criterion at the supplied frequency; failed does not prove oscillation.
pub fn stability(real: Matrix, imaginary: Matrix) -> Stability {
    let s = |r: usize, c: usize| [real[r][c], imaginary[r][c]];
    let product = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let forward = product(s(0, 1), s(1, 0));
    let diagonal = product(s(0, 0), s(1, 1));
    let delta = (diagonal[0] - forward[0]).hypot(diagonal[1] - forward[1]);
    let den = 2. * forward[0].hypot(forward[1]);
    let k = if den > 1e-15 {
        (1. - real[0][0].hypot(imaginary[0][0]).powi(2) - real[1][1].hypot(imaginary[1][1]).powi(2)
            + delta.powi(2))
            / den
    } else {
        f64::NAN
    };
    Stability {
        k: k.is_finite().then_some(k),
        abs_delta: delta.is_finite().then_some(delta),
        status: if !k.is_finite() || !delta.is_finite() {
            "unknown"
        } else if k > 1. && delta < 1. {
            "passed"
        } else {
            "failed"
        },
    }
}
