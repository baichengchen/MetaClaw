//! Explicit refinement policy; default preserves the original request bytes.
use super::*;
/// Work/memory capacity only: all solver tolerances remain the frozen defaults.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KrylovBudget {
    pub restart: usize,
    pub maximum_iterations: usize,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RefinementPolicy {
    #[default]
    #[serde(rename = "legacy_79_159")]
    Legacy79To159,
    #[serde(rename = "higher_127_255")]
    Higher127To255,
    #[serde(rename = "higher_255_511")]
    Higher255To511,
    #[serde(rename = "higher_511_1023")]
    Higher511To1023,
    #[serde(rename = "adaptive_255_511_1023")]
    Adaptive255To1023,
}
impl RefinementPolicy {
    pub fn is_legacy(&self) -> bool {
        *self == Self::Legacy79To159
    }
    pub fn orders(self) -> [usize; 2] {
        match self {
            Self::Legacy79To159 => [79, 159],
            Self::Higher127To255 => [127, 255],
            Self::Higher255To511 | Self::Adaptive255To1023 => [255, 511],
            Self::Higher511To1023 => [511, 1023],
        }
    }
    pub fn ladder(self) -> Option<Vec<Vec<usize>>> {
        (self == Self::Adaptive255To1023).then(|| vec![vec![511], vec![1023]])
    }
    pub fn check(self, solved: &ch::refinement::RefinedSolution) -> Result<()> {
        let [mut low, mut high] = self.orders();
        if self == Self::Adaptive255To1023 && !solved.continuation_history.is_empty() {
            low = 511;
            high = 1023;
            if solved.continuation_history.len() != 1
                || solved.continuation_history[0]["base_lattice"]["orders"] != json!([255])
                || solved.continuation_history[0]["higher_orders"] != json!([511])
                || solved.continuation_history[0]["used_as_initial_guess_only"] != true
                || solved.continuation_history[0]["qualified"] != false
            {
                return Err(invalid(
                    "explicit unqualified earlier ladder approximation provenance",
                ));
            }
        } else if !solved.continuation_history.is_empty() {
            return Err(invalid("unexpected refinement ladder history"));
        }
        let base = solved
            .base_lattice
            .as_ref()
            .ok_or_else(|| invalid("explicit actual base lattice required"))?;
        if base.fundamentals_hz != [2e6]
            || base.orders != [low]
            || base.oversample != 4
            || solved.lattice.fundamentals_hz != [2e6]
            || solved.lattice.orders != [high]
            || solved.lattice.oversample != 8
            || [
                solved.low_order_aft_indicator,
                solved.high_order_aft_indicator,
                solved.harmonic_indicator,
            ]
            .iter()
            .any(|x| !x.is_finite())
        {
            return Err(invalid(
                "actual four-HB lattice differs from explicit refinement policy",
            ));
        }
        Ok(())
    }
}
