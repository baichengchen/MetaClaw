//! Explicit resource admission; model metadata never raises a consumer budget.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CouplingResourceLimits {
    pub maximum_passive_states: usize,
    pub maximum_noise_channels: usize,
}
impl Default for CouplingResourceLimits {
    fn default() -> Self {
        Self {
            maximum_passive_states: 128,
            maximum_noise_channels: 128,
        }
    }
}
impl CouplingResourceLimits {
    pub fn validate(&self) -> Result<()> {
        if !(1..=256).contains(&self.maximum_passive_states)
            || !(1..=256).contains(&self.maximum_noise_channels)
        {
            return Err(Error::InvalidInput(
                "explicit coupling limits require1..256 passive states and noise channels".into(),
            ));
        }
        Ok(())
    }
}
