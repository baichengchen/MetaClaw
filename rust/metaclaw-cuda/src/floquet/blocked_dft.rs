//! Explicit, fail-closed admission of the unqualified eight-sample observer.
//! This changes storage scheduling only; native exact parity is still required.

pub const ENVIRONMENT: &str = "METACLAW_FLOQUET_CUDA_DFT_BLOCK8";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockedDftMode {
    Disabled,
    Eight,
}

impl BlockedDftMode {
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("0") => Ok(Self::Disabled),
            Some("1") => Ok(Self::Eight),
            _ => Err(format!("{ENVIRONMENT} must be unset, 0 or 1")),
        }
    }

    pub fn from_environment() -> Result<Self, String> {
        match std::env::var(ENVIRONMENT) {
            Ok(value) => Self::parse(Some(&value)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            Err(std::env::VarError::NotUnicode(_)) => {
                Err(format!("{ENVIRONMENT} must contain Unicode 0 or 1"))
            }
        }
    }

    pub fn require_policy(self, qualified04: [bool; 7]) -> Result<(), String> {
        if self == Self::Eight && qualified04 != [true; 7] {
            return Err("block8 observer requires the complete qualified04 binary64/batched/indexed/indexed-DFT/guarded-slab/correct-division/nonreciprocal policy".into());
        }
        if self == Self::Eight {
            use metaclaw_harp_device::floquet_blocked_dft::{
                BlockLossView, BlockPlaneView, COMMIT_KERNEL_ARGUMENT_BYTES, CommitView,
            };
            if std::mem::size_of::<BlockPlaneView>() != 104
                || std::mem::size_of::<BlockLossView>() != 72
                || std::mem::size_of::<CommitView>() != 24
                || COMMIT_KERNEL_ARGUMENT_BYTES != 8
            {
                return Err("block8 descriptor or resident-commit pointer ABI differs from the admitted64-bit layout".into());
            }
        }
        Ok(())
    }

    pub fn require_independent_control(self, uniform_control: Option<&str>) -> Result<(), String> {
        if self == Self::Eight && uniform_control == Some("1") {
            return Err("source07 block8 and source06 uniform-control candidates require separate qualification; simultaneous selection is unavailable before CUDA creation".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub plane_samples: usize,
    pub plane_history_bytes: usize,
    pub loss_history_bytes: usize,
    pub additional_device_bytes: usize,
}

impl Layout {
    pub fn checked(nxy: usize, loss_count: usize) -> Result<Self, String> {
        let plane_samples = nxy.checked_mul(12).ok_or("block8 plane count overflow")?;
        if plane_samples == 0 || plane_samples > u32::MAX as usize || loss_count > u32::MAX as usize
        {
            return Err(
                "block8 sample count exceeds admitted positive u32 plane/support bounds".into(),
            );
        }
        let plane_history_bytes = plane_samples
            .checked_mul(64)
            .ok_or("block8 plane history overflow")?;
        let loss_history_bytes = loss_count
            .checked_mul(64)
            .ok_or("block8 loss history overflow")?;
        let additional_device_bytes = plane_history_bytes
            .checked_add(loss_history_bytes)
            .and_then(|n| n.checked_add(36))
            .ok_or("block8 total memory overflow")?;
        Ok(Self {
            plane_samples,
            plane_history_bytes,
            loss_history_bytes,
            additional_device_bytes,
        })
    }
}

pub fn tail_flush_due(completed_steps: usize) -> bool {
    completed_steps != 0 && completed_steps.is_multiple_of(8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_selection_and_policy_refuse_before_gpu_creation() {
        for value in [None, Some("0")] {
            assert_eq!(
                BlockedDftMode::parse(value).unwrap(),
                BlockedDftMode::Disabled
            );
        }
        assert_eq!(
            BlockedDftMode::parse(Some("1")).unwrap(),
            BlockedDftMode::Eight
        );
        for value in ["", "8", "true", "01", " 1", "1 "] {
            assert!(BlockedDftMode::parse(Some(value)).is_err());
        }
        BlockedDftMode::Eight.require_policy([true; 7]).unwrap();
        for i in 0..7 {
            let mut policy = [true; 7];
            policy[i] = false;
            assert!(BlockedDftMode::Eight.require_policy(policy).is_err());
            BlockedDftMode::Disabled.require_policy(policy).unwrap();
        }
        assert!(
            BlockedDftMode::Eight
                .require_independent_control(Some("1"))
                .is_err()
        );
        for value in [None, Some("0")] {
            BlockedDftMode::Eight
                .require_independent_control(value)
                .unwrap();
        }
        BlockedDftMode::Disabled
            .require_independent_control(Some("1"))
            .unwrap();
    }

    #[test]
    fn exact_extra_memory_and_every_eight_tail_boundaries() {
        let p = Layout::checked(380 * 658, 12345).unwrap();
        assert_eq!(
            p.additional_device_bytes,
            64 * (12 * 380 * 658 + 12345) + 36
        );
        assert_eq!(
            Layout::checked(1, 0).unwrap().additional_device_bytes,
            64 * 12 + 36
        );
        assert!(Layout::checked(0, 1).is_err());
        assert!(Layout::checked(usize::MAX, 1).is_err());
        for end in [1, 7, 8, 9, 127, 128, 129] {
            let boundaries: Vec<_> = (1..=end).filter(|&s| tail_flush_due(s)).collect();
            assert_eq!(boundaries, (1..=end / 8).map(|s| 8 * s).collect::<Vec<_>>());
        }
        assert!(!tail_flush_due(0));
    }
}
