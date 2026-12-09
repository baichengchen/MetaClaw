//! Physical passive source/load branches. Their states participate in every solve.
use crate::{DaeModel, Error, JacobianEntries, Result, finite};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Port {
    pub positive: usize,
    pub negative: Option<usize>,
}
impl Port {
    pub fn validate(&self, n: usize) -> Result<()> {
        if self.positive >= n || self.negative.is_some_and(|i| i >= n || i == self.positive) {
            return Err(Error::InvalidInput("electrical voltage-state port".into()));
        }
        Ok(())
    }
    pub fn voltage(&self, state: &[f64]) -> Result<f64> {
        self.validate(state.len())?;
        let value = state[self.positive] - self.negative.map_or(0., |i| state[i]);
        finite(&[value])?;
        Ok(value)
    }
    pub fn phasor(&self, state: &[Complex64]) -> Result<Complex64> {
        self.validate(state.len())?;
        let value = state[self.positive] - self.negative.map_or(Complex64::default(), |i| state[i]);
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(value)
    }
    pub fn inject(&self, current: f64, out: &mut [f64]) -> Result<()> {
        self.validate(out.len())?;
        out[self.positive] += current;
        if let Some(i) = self.negative {
            out[i] -= current;
        }
        finite(out)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Branch {
    Resistor {
        ohms: f64,
    },
    Capacitor {
        farads: f64,
    },
    SeriesRl {
        ohms: f64,
        henries: f64,
    },
    SeriesRlc {
        ohms: f64,
        henries: f64,
        farads: f64,
    },
}
impl Branch {
    fn validate(&self) -> Result<()> {
        let values = match self {
            Self::Resistor { ohms } => vec![*ohms],
            Self::Capacitor { farads } => vec![*farads],
            Self::SeriesRl { ohms, henries } => vec![*ohms, *henries],
            Self::SeriesRlc {
                ohms,
                henries,
                farads,
            } => vec![*ohms, *henries, *farads],
        };
        if values.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(Error::InvalidInput(
                "positive finite passive branch SI values".into(),
            ));
        }
        Ok(())
    }
    pub fn states(&self) -> usize {
        match self {
            Self::SeriesRl { .. } => 1,
            Self::SeriesRlc { .. } => 2,
            _ => 0,
        }
    }
    pub fn admittance(&self, frequency_hz: f64) -> Result<Complex64> {
        self.validate()?;
        finite(&[frequency_hz])?;
        let w = std::f64::consts::TAU * frequency_hz;
        let value = match self {
            Self::Resistor { ohms } => Complex64::new(1. / ohms, 0.),
            Self::Capacitor { farads } => Complex64::new(0., w * farads),
            Self::SeriesRl { ohms, henries } => {
                Complex64::new(1., 0.) / Complex64::new(*ohms, w * henries)
            }
            Self::SeriesRlc {
                ohms,
                henries,
                farads,
            } => {
                if w == 0. {
                    Complex64::default()
                } else {
                    Complex64::new(1., 0.) / Complex64::new(*ohms, w * henries - 1. / (w * farads))
                }
            }
        };
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(value)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Termination {
    pub port: Port,
    /// Parallel branches, each retaining its own current/storage coordinates.
    pub branches: Vec<Branch>,
}
impl Termination {
    pub fn validate(&self, n: usize) -> Result<()> {
        self.port.validate(n)?;
        if self.branches.is_empty() || self.branches.len() > 16 {
            return Err(Error::Budget);
        }
        for branch in &self.branches {
            branch.validate()?;
        }
        Ok(())
    }
    pub fn admittance(&self, frequency_hz: f64) -> Result<Complex64> {
        let mut y = Complex64::default();
        for branch in &self.branches {
            y += branch.admittance(frequency_hz)?;
        }
        if !y.re.is_finite() || !y.im.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(y)
    }
    pub fn states(&self) -> usize {
        self.branches.iter().map(Branch::states).sum()
    }
}

pub struct TerminatedModel<'a, M> {
    pub circuit: &'a M,
    pub source: &'a Termination,
    pub load: &'a Termination,
}
impl<M: DaeModel> TerminatedModel<'_, M> {
    pub fn validate(&self) -> Result<()> {
        self.source.validate(self.circuit.dimension())?;
        self.load.validate(self.circuit.dimension())?;
        if self.dimension() > 256 {
            return Err(Error::Budget);
        }
        Ok(())
    }
    pub fn extend_scales(
        &self,
        state: &[f64],
        equation: &[f64],
        current_a: f64,
        voltage_v: f64,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        self.validate()?;
        if state.len() != self.circuit.dimension() || equation.len() != state.len() {
            return Err(Error::Dimension);
        }
        if [current_a, voltage_v]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidInput("declared termination scales".into()));
        }
        let mut state = state.to_vec();
        let mut equation = equation.to_vec();
        for termination in [self.source, self.load] {
            for branch in &termination.branches {
                if branch.states() > 0 {
                    state.push(current_a);
                    equation.push(voltage_v);
                }
                if branch.states() > 1 {
                    state.push(voltage_v);
                    equation.push(current_a);
                }
            }
        }
        Ok((state, equation))
    }
    fn extend_probe_jacobian(
        &self,
        mut entries: JacobianEntries,
    ) -> Result<Option<JacobianEntries>> {
        let n = self.circuit.dimension();
        if entries.dimension != n {
            return Err(Error::Dimension);
        }
        entries.dimension = self.dimension();
        let pair = |entries: &mut Vec<(usize, usize, f64)>, port: &Port, value: f64| {
            for (row, a) in [(Some(port.positive), 1.), (port.negative, -1.)] {
                for (col, b) in [(Some(port.positive), 1.), (port.negative, -1.)] {
                    if let (Some(r), Some(c)) = (row, col) {
                        entries.push((r, c, a * b * value));
                    }
                }
            }
        };
        let mut index = n;
        for termination in [self.source, self.load] {
            for branch in &termination.branches {
                match *branch {
                    Branch::Resistor { ohms } => {
                        pair(&mut entries.current, &termination.port, 1. / ohms)
                    }
                    Branch::Capacitor { farads } => {
                        pair(&mut entries.charge, &termination.port, farads)
                    }
                    Branch::SeriesRl { ohms, henries }
                    | Branch::SeriesRlc { ohms, henries, .. } => {
                        entries.charge.push((index, index, henries));
                        entries.current.push((index, index, ohms));
                        for (node, sign) in [
                            (Some(termination.port.positive), 1.),
                            (termination.port.negative, -1.),
                        ] {
                            if let Some(node) = node {
                                entries.current.push((node, index, sign));
                                entries.current.push((index, node, -sign));
                            }
                        }
                        if let Branch::SeriesRlc { farads, .. } = *branch {
                            entries.current.push((index, index + 1, 1.));
                            entries.current.push((index + 1, index, -1.));
                            entries.charge.push((index + 1, index + 1, farads));
                        }
                    }
                }
                index += branch.states();
            }
        }
        crate::derivatives::validate_entries(&entries)?;
        Ok(Some(entries))
    }
    fn evaluate(&self, x: &[f64], out: &mut [f64], charge: bool) -> Result<()> {
        self.evaluate_with_probes(x, out, charge, None)
    }
    fn evaluate_with_probes(
        &self,
        x: &[f64],
        out: &mut [f64],
        charge: bool,
        probes: Option<&[f64]>,
    ) -> Result<()> {
        self.validate()?;
        if x.len() != self.dimension() || out.len() != x.len() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        out.fill(0.);
        let n = self.circuit.dimension();
        if charge {
            self.circuit.charge(&x[..n], &mut out[..n])?;
        } else if let Some(probes) = probes {
            self.circuit
                .current_with_probes(&x[..n], probes, &mut out[..n])?;
        } else {
            self.circuit.current(&x[..n], &mut out[..n])?;
        }
        let mut index = n;
        for termination in [self.source, self.load] {
            let v = termination.port.voltage(&x[..n])?;
            for branch in &termination.branches {
                match *branch {
                    Branch::Resistor { ohms } => {
                        if !charge {
                            termination.port.inject(v / ohms, out)?;
                        }
                    }
                    Branch::Capacitor { farads } => {
                        if charge {
                            termination.port.inject(farads * v, out)?;
                        }
                    }
                    Branch::SeriesRl { ohms, henries } => {
                        if charge {
                            out[index] += henries * x[index];
                        } else {
                            termination.port.inject(x[index], out)?;
                            out[index] += ohms * x[index] - v;
                        }
                    }
                    Branch::SeriesRlc {
                        ohms,
                        henries,
                        farads,
                    } => {
                        if charge {
                            out[index] += henries * x[index];
                            out[index + 1] += farads * x[index + 1];
                        } else {
                            termination.port.inject(x[index], out)?;
                            out[index] += ohms * x[index] + x[index + 1] - v;
                            out[index + 1] -= x[index];
                        }
                    }
                }
                index += branch.states();
            }
        }
        finite(out)
    }
}
impl<M: DaeModel> DaeModel for TerminatedModel<'_, M> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.circuit.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.circuit.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.validate()?;
        let probes = self.circuit.linear_state_probes()?;
        crate::state_probes::validate_probes(&probes, self.circuit.dimension())?;
        Ok(probes)
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        if probes.is_empty() {
            return self.current(x, out);
        }
        self.evaluate_with_probes(x, out, false, Some(probes))
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<JacobianEntries>> {
        if probes.is_empty() {
            return self.analytic_jacobian(x);
        }
        self.validate()?;
        if x.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        let Some(entries) = self
            .circuit
            .analytic_jacobian_with_probes(&x[..self.circuit.dimension()], probes)?
        else {
            return Ok(None);
        };
        self.extend_probe_jacobian(entries)
    }
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        let n = self.circuit.dimension();
        if state.len() != self.dimension() || derivative.len() != state.len() {
            return Err(Error::Dimension);
        }
        self.circuit.operating_limits(&state[..n], &derivative[..n])
    }
    fn dimension(&self) -> usize {
        self.circuit.dimension() + self.source.states() + self.load.states()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.evaluate(x, out, true)
    }
    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        self.validate()?;
        let n = self.circuit.dimension();
        if reference.len() != self.dimension()
            || state.len() != reference.len()
            || out.len() != state.len()
        {
            return Err(Error::Dimension);
        }
        finite(reference)?;
        finite(state)?;
        out.fill(0.);
        self.circuit
            .nonlinear_charge_remainder(&reference[..n], &state[..n], &mut out[..n])
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        self.validate()?;
        let n = self.circuit.dimension();
        if from.len() != self.dimension() || to.len() != from.len() || out.len() != from.len() {
            return Err(Error::Dimension);
        }
        finite(from)?;
        finite(to)?;
        out.fill(0.);
        self.circuit
            .charge_increment(&from[..n], &to[..n], &mut out[..n])?;
        let mut index = n;
        for termination in [self.source, self.load] {
            let p = termination.port.positive;
            let negative = termination.port.negative;
            let dv = to[p] - from[p] - negative.map_or(0., |i| to[i] - from[i]);
            for branch in &termination.branches {
                match *branch {
                    Branch::Resistor { .. } => {}
                    Branch::Capacitor { farads } => termination.port.inject(farads * dv, out)?,
                    Branch::SeriesRl { henries, .. } => {
                        out[index] += henries * (to[index] - from[index])
                    }
                    Branch::SeriesRlc {
                        henries, farads, ..
                    } => {
                        out[index] += henries * (to[index] - from[index]);
                        out[index + 1] += farads * (to[index + 1] - from[index + 1]);
                    }
                }
                index += branch.states();
            }
        }
        finite(out)
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        self.validate()?;
        if from.len() != self.dimension() || to.len() != from.len() || out.len() != from.len() {
            return Err(Error::Dimension);
        }
        finite(from)?;
        finite(to)?;
        let n = self.circuit.dimension();
        let Some(inner) =
            self.circuit
                .charge_increment_with_witness(&from[..n], &to[..n], &mut out[..n])?
        else {
            return Ok(None);
        };
        if self.dimension() == n
            && [self.source, self.load].iter().all(|t| {
                t.branches
                    .iter()
                    .all(|b| matches!(b, Branch::Resistor { .. }))
            })
        {
            return Ok(Some(inner));
        }
        let mut builder = crate::charge_increment::Builder::seed(inner, self.dimension())?;
        let mut index = n;
        for termination in [self.source, self.load] {
            let p = termination.port.positive;
            let negative = termination.port.negative;
            let a = termination.port.voltage(from)?;
            let b = termination.port.voltage(to)?;
            for branch in &termination.branches {
                match *branch {
                    Branch::Resistor { .. } => {}
                    Branch::Capacitor { farads } => {
                        let delta = crate::charge_increment::capacitor_delta(
                            farads,
                            from[p],
                            negative.map_or(0., |i| from[i]),
                            to[p],
                            negative.map_or(0., |i| to[i]),
                        )?;
                        builder.stamp(p, farads * a, farads * b, delta)?;
                        if let Some(negative) = negative {
                            builder.stamp(negative, -farads * a, -farads * b, -delta)?;
                        }
                    }
                    Branch::SeriesRl { henries, .. } => {
                        builder.stamp(
                            index,
                            henries * from[index],
                            henries * to[index],
                            henries * (to[index] - from[index]),
                        )?;
                        index += 1;
                    }
                    Branch::SeriesRlc {
                        henries, farads, ..
                    } => {
                        builder.stamp(
                            index,
                            henries * from[index],
                            henries * to[index],
                            henries * (to[index] - from[index]),
                        )?;
                        builder.stamp(
                            index + 1,
                            farads * from[index + 1],
                            farads * to[index + 1],
                            farads * (to[index + 1] - from[index + 1]),
                        )?;
                        index += 2;
                    }
                }
            }
        }
        let witness = builder.finish()?;
        witness.write_delta(out)?;
        Ok(Some(witness))
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.evaluate(x, out, false)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.circuit.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.circuit.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.validate()?;
        let mut admitted = self.circuit.admit_periodic_reference(context)?;
        if context.physical_spectral.is_some()
            && let Some(a) = admitted.as_mut()
        {
            let maximum = a
                .model_contracts
                .iter()
                .map(|c| c.maximum_admitted_frequency_hz)
                .fold(f64::INFINITY, f64::min);
            a.model_contracts.push(crate::PeriodicModelContract {
                model_identity: "exact-source-load-passive-terminations".into(),
                thermal_profile: "deterministic".into(),
                numerical_region: serde_json::json!({"scope":"termination binding"}),
                maximum_admitted_frequency_hz: maximum,
                parameter_binding: Some(serde_json::json!({"source":self.source,"load":self.load})),
            });
        }
        Ok(admitted)
    }
    fn admit_envelope(&self) -> Result<()> {
        self.circuit.admit_envelope()
    }
    fn admit_envelope_band(&self, c: &[f64], o: &[f64]) -> Result<()> {
        self.circuit.admit_envelope_band(c, o)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        self.validate()?;
        if x.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        let n = self.circuit.dimension();
        let Some(entries) = self.circuit.analytic_jacobian(&x[..n])? else {
            return Ok(None);
        };
        self.extend_probe_jacobian(entries)
    }
}
