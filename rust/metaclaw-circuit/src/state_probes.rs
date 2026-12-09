//! Model-declared linear state observations for stable spectral evaluation.
//! These are derived quantities, never extra physical states or forcing.
use crate::{Error, Result, finite};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StateProbeTerm {
    pub state: usize,
    /// Physical-coordinate conversion, positive and finite.
    pub factor: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearStateProbe {
    pub positive: Option<StateProbeTerm>,
    pub negative: Option<StateProbeTerm>,
}
impl LinearStateProbe {
    pub fn difference(positive: usize, negative: usize) -> Self {
        Self {
            positive: Some(StateProbeTerm {
                state: positive,
                factor: 1.,
            }),
            negative: Some(StateProbeTerm {
                state: negative,
                factor: 1.,
            }),
        }
    }
    pub fn validate(&self, dimension: usize) -> Result<()> {
        if self.positive.is_none() && self.negative.is_none() {
            return Err(Error::InvalidInput("empty linear state probe".into()));
        }
        for term in [self.positive, self.negative].into_iter().flatten() {
            if term.state >= dimension {
                return Err(Error::Dimension);
            }
            if !term.factor.is_finite() || term.factor <= 0. {
                return Err(Error::InvalidInput(
                    "positive finite state probe factor".into(),
                ));
            }
        }
        Ok(())
    }
    /// Only pointwise callers use this. Spectral callers subtract coefficients
    /// first and synthesize this observation directly.
    pub fn evaluate(&self, state: &[f64]) -> Result<f64> {
        self.validate(state.len())?;
        finite(state)?;
        let value = self.positive.map_or(0., |t| t.factor * state[t.state])
            - self.negative.map_or(0., |t| t.factor * state[t.state]);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::NonFinite)
        }
    }
}
pub fn validate_probes(probes: &[LinearStateProbe], dimension: usize) -> Result<()> {
    if probes.len() > 1024 {
        return Err(Error::Budget);
    }
    for probe in probes {
        probe.validate(dimension)?;
    }
    Ok(())
}
