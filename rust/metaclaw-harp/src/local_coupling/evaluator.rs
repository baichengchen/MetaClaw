//! Reusable CPU workspaces for the original local equations. No device dispatch.
use super::{Error, LocalOperator, RESISTANCE_OHM, ReducedMaps, finite};

/// Valid until the evaluator is mutably borrowed for its next step/reset.
#[derive(Clone, Copy, Debug)]
pub struct LocalStepRef<'a> {
    pub electric: &'a [f32],
    pub magnetic: &'a [f32],
    pub unrounded_electric: &'a [f64],
    /// Authoritative reduced coordinates, not reconstructed from rounded E.
    pub reduced_state: &'a [f64],
    pub terminal: [f64; 4],
}

/// One immutable operator/mode and preallocated candidate/committed buffers.
/// Inputs are local represented fields after the caller's exterior H update.
/// Failed validation leaves the last output and authoritative z unchanged.
/// This does not own global fields, observers, a timestep clock, or a scheduler.
pub struct LocalEvaluator<'a> {
    operator: &'a LocalOperator,
    maps: Option<&'a ReducedMaps<'a>>,
    rhs: Vec<f64>,
    next_e: Vec<f64>,
    next_z: Vec<f64>,
    candidate_e: Vec<f32>,
    candidate_h: Vec<f32>,
    electric: Vec<f32>,
    magnetic: Vec<f32>,
    unrounded_electric: Vec<f64>,
    z: Vec<f64>,
    terminal: [f64; 4],
}

impl<'a> LocalEvaluator<'a> {
    pub fn full(operator: &'a LocalOperator) -> Self {
        Self::new(operator, None)
    }

    pub fn reduced(maps: &'a ReducedMaps<'a>) -> Self {
        Self::new(maps.operator, Some(maps))
    }

    fn new(operator: &'a LocalOperator, maps: Option<&'a ReducedMaps<'a>>) -> Self {
        let rank = maps.map_or(0, |m| m.rank);
        Self {
            operator,
            maps,
            rhs: vec![0.; operator.n],
            next_e: vec![0.; operator.n],
            next_z: vec![0.; rank],
            candidate_e: vec![0.; operator.n],
            candidate_h: vec![0.; operator.nh],
            electric: vec![0.; operator.n],
            magnetic: vec![0.; operator.nh],
            unrounded_electric: vec![0.; operator.n],
            z: vec![0.; rank],
            terminal: [0.; 4],
        }
    }

    /// Exact buffer storage, excluding Vec headers and borrowed operator/maps.
    pub fn workspace_bytes(&self) -> usize {
        32 * self.operator.n + 8 * self.operator.nh + 16 * self.z.len()
    }

    pub fn output(&self) -> LocalStepRef<'_> {
        LocalStepRef {
            electric: &self.electric,
            magnetic: &self.magnetic,
            unrounded_electric: &self.unrounded_electric,
            reduced_state: &self.z,
            terminal: self.terminal,
        }
    }

    /// Explicit fresh state; full mode requires an empty z, reduced mode rank z.
    pub fn reset(&mut self, z: &[f64]) -> Result<(), Error> {
        if z.len() != self.z.len() {
            return Err(Error::Shape);
        }
        finite(z)?;
        self.rhs.fill(0.);
        self.next_e.fill(0.);
        self.next_z.fill(0.);
        self.candidate_e.fill(0.);
        self.candidate_h.fill(0.);
        self.electric.fill(0.);
        self.magnetic.fill(0.);
        self.unrounded_electric.fill(0.);
        self.z.copy_from_slice(z);
        self.terminal = [0.; 4];
        Ok(())
    }

    /// Original CPU scalar operation order, with no allocations on this path.
    pub fn step(
        &mut self,
        old_e: &[f32],
        old_h: &[f32],
        explicit_h: &[f32],
        source: f64,
    ) -> Result<LocalStepRef<'_>, Error> {
        let op = self.operator;
        op.validate_fields(old_e, old_h, explicit_h, source)?;
        if let Some(maps) = self.maps {
            for (r, value) in self.next_z.iter_mut().enumerate() {
                *value = 0.;
                for (q, state) in self.z.iter().enumerate() {
                    *value += maps.old[r * maps.rank + q] * state;
                }
                for q in 0..op.nh {
                    *value += maps.magnetic[r * op.nh + q]
                        * (f64::from(old_h[q]) + f64::from(explicit_h[q]));
                }
                *value += maps.source[r] * source;
            }
            finite(&self.next_z)?;
            for (j, value) in self.next_e.iter_mut().enumerate() {
                *value = 0.;
                for (r, z) in self.next_z.iter().enumerate() {
                    *value += maps.basis[j * maps.rank + r] * z;
                }
            }
        } else {
            for (j, rhs) in self.rhs.iter_mut().enumerate() {
                *rhs = 0.;
                for (q, old) in old_e.iter().enumerate() {
                    *rhs += op.old_action[j * op.n + q] * f64::from(*old);
                }
                let mut before = 0.;
                let mut after = 0.;
                for q in 0..op.nh {
                    before += op.curl[q * op.n + j] * f64::from(old_h[q]);
                    after += op.curl[q * op.n + j] * f64::from(explicit_h[q]);
                }
                *rhs += op.dt * 0.5 * (before + after)
                    + op.dt * f64::from(op.source[j]) * source / RESISTANCE_OHM;
            }
            for (j, value) in self.next_e.iter_mut().enumerate() {
                *value = 0.;
                for (q, rhs) in self.rhs.iter().enumerate() {
                    *value += op.inverse[j * op.n + q] * rhs;
                }
            }
        }
        finite(&self.next_e)?;
        for (q, value) in self.candidate_h.iter_mut().enumerate() {
            let mut correction = 0.;
            for (j, old) in old_e.iter().enumerate() {
                correction += op.curl[q * op.n + j] * (f64::from(*old) - self.next_e[j]);
            }
            *value = explicit_h[q] + (0.5 * op.dt * correction) as f32;
        }
        for (value, next) in self.candidate_e.iter_mut().zip(&self.next_e) {
            *value = *next as f32;
        }
        let mut voltage = 0.;
        let mut old_voltage = 0.;
        for (j, old) in old_e.iter().enumerate() {
            voltage += f64::from(op.source[j] * self.candidate_e[j]);
            old_voltage += f64::from(op.source[j]) * f64::from(*old);
        }
        let midpoint = 0.5 * (voltage + old_voltage);
        let terminal = [
            voltage,
            midpoint,
            (source - midpoint) / RESISTANCE_OHM,
            source,
        ];
        finite(&terminal)?;
        if self
            .candidate_e
            .iter()
            .chain(&self.candidate_h)
            .any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite);
        }
        std::mem::swap(&mut self.electric, &mut self.candidate_e);
        std::mem::swap(&mut self.magnetic, &mut self.candidate_h);
        std::mem::swap(&mut self.unrounded_electric, &mut self.next_e);
        if self.maps.is_some() {
            std::mem::swap(&mut self.z, &mut self.next_z);
        }
        self.terminal = terminal;
        Ok(self.output())
    }
}
