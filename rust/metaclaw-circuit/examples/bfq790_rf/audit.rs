//! Observation only. Every mathematical/admission hook delegates unchanged.
use super::*;
use metaclaw_circuit::{
    JacobianEntries, OperatingLimit, PeriodicPurpose, PeriodicReferenceAdmission,
    PeriodicReferenceContext, derivatives,
};
use std::cell::RefCell;
pub struct Audited {
    pub circuit: Bfq790Amplifier,
    voltage: Bfq790VoltageForm,
    peak: f64,
    pending: RefCell<Option<PeriodicReferenceContext>>,
    pub fresh: RefCell<Vec<Value>>,
    pub profile: RefCell<Option<profile::OperationProfile>>,
}
impl Audited {
    pub fn new(circuit: Bfq790Amplifier, peak: f64) -> Result<Self> {
        let voltage = circuit.voltage_form()?;
        Ok(Self {
            circuit,
            voltage,
            peak,
            pending: RefCell::new(None),
            fresh: RefCell::new(Vec::new()),
            profile: RefCell::new(None),
        })
    }
    fn observed<T>(
        &self,
        name: &str,
        state: Option<&[f64]>,
        call: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if self.profile.borrow().is_none() {
            return call();
        }
        let start = std::time::Instant::now();
        let result = call();
        if let Some(profile) = self.profile.borrow_mut().as_mut() {
            profile.record(name, state, start, result.is_err());
        }
        result
    }
    fn package_limit(&self, x: &[f64], dx: &[f64]) -> Result<OperatingLimit> {
        let n = self.dimension();
        if x.len() != n || dx.len() != n {
            return Err(Error::Dimension);
        }
        let base = &self.circuit;
        let mut f = vec![0.; n];
        base.network.current(x, &mut f)?;
        let tangent = derivatives::jacobian_vector(&base.network, x, dx, 1e-6)?;
        let source_current =
            f[base.source_port.positive] + tangent.charge[base.source_port.positive];
        let vin = base.source_port.voltage(x)?;
        let vth = vin + base.recipe.source_ohms * source_current;
        let (_, embedding) = base.network.with_added_nodes(1)?;
        let mut lift = embedding.extend(x, &[vth])?;
        lift.push(-source_current);
        // Algebraic auxiliary derivatives do not enter ANY charge or branch-storage
        // term. Their zero representative is not a physical RF-source derivative.
        let mut lift_dx = embedding.extend(dx, &[0.])?;
        lift_dx.push(0.);
        let currents = self.voltage.package_terminal_currents_a(&lift)?;
        let core_index = base.package.device_element;
        let metaclaw_circuit::network::Element::StandardVbic {
            terminals,
            parameters,
            ambient_temperature_k,
        } = &base.network.elements[core_index]
        else {
            return Err(invalid("bound BFQ core"));
        };
        let range = base.network.internal_state_range(core_index)?;
        let map = terminals
            .iter()
            .copied()
            .chain(range.clone().map(Some))
            .collect::<Vec<_>>();
        let core_x = map
            .iter()
            .map(|i| i.map_or(0., |i| x[i]))
            .collect::<Vec<_>>();
        let core_dx = map
            .iter()
            .map(|i| i.map_or(0., |i| dx[i]))
            .collect::<Vec<_>>();
        let e = parameters.evaluate_slices(
            terminals.map(|i| i.map_or(0., |i| x[i])),
            &x[range],
            *ambient_temperature_k,
        )?;
        let total = (0..4)
            .map(|row| {
                e.current[row]
                    + e.charge_jacobian[row]
                        .iter()
                        .zip(&core_dx)
                        .map(|(c, dx)| c * dx)
                        .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let powers = self.voltage.branch_power_readback(&lift, &lift_dx)?;
        let mut max_winding = 0_f64;
        for (i, element) in self.voltage.network.elements.iter().enumerate() {
            if let metaclaw_circuit::network::Element::Inductor {
                positive,
                negative,
                henries,
                series_ohms,
            } = element
            {
                let row = self.voltage.network.internal_state_range(i)?.start;
                let v = positive.map_or(0., |j| lift[j]) - negative.map_or(0., |j| lift[j]);
                max_winding =
                    max_winding.max((v - series_ohms * lift[row] - henries * lift_dx[row]).abs());
            }
        }
        let boundary = e.current[..4]
            .iter()
            .enumerate()
            .map(|(i, _)| core_x[i] * total[i])
            .sum::<f64>();
        let balance = powers.iter().map(|p| p.absorbed_power_w).sum::<f64>() + boundary;
        let vce = lift[0];
        let vbe = lift[1];
        let vcb = lift[0] - lift[1];
        let within = vce <= 6.1
            && vbe >= -2.
            && vcb <= 18.
            && currents[0].abs() <= 0.6
            && e.temperature_k <= 423.15;
        let mut observations = json!({"evidence_tier":"prospective sampled numerical package ratings; not vendorfit/silicon","case_temperature_K_assumed":298.15,"solder_temperature_K_assumed":298.15,"PCB_added_Rth_K_per_W_assumed":0.,"package_VCE_V":vce,"package_VBE_V":vbe,"package_VCB_V":vcb,"package_total_Ic_A":currents[0],"package_total_Ib_A":currents[1],"package_total_Ie_A":currents[2],"core_total_Ic_A":total[0],"core_dissipated_power_W":e.dissipated_power_w,"junction_temperature_K":e.temperature_k,"source_voltage_inferred_from_Norton_DAE_V":vth,"source_current_into_positive_A":-source_current,"maximum_family_source_peak_manifest_V":self.peak,"maximum_family_positive_source_voltage_coefficient_V":self.peak/2.,"estimated_derivative_winding_residual_V":max_winding,"estimated_derivative_fullpower_balance_W":balance,"aux_derivative_scope":"two charge-null algebraic liftcoordinates set0; actualdVrf/dt notclaimed; qdot/branchpower invariant","PSS_derivative_scope":"discrete/quadratic finite-grid estimates; exactHB windingchecks separate","within_numerical_package_ratings":within,"physical_qualified":false});
        for (i, value) in lift.iter().enumerate() {
            observations[format!("physical35_state_{i}")] = json!(value);
        }
        Ok(OperatingLimit {
            device_id: "BFQ790:SOT89:full35-observational-lift".into(),
            within_model_domain: within,
            observations,
        })
    }
}
impl DaeModel for Audited {
    fn linear_state_probes(&self) -> Result<Vec<metaclaw_circuit::LinearStateProbe>> {
        self.circuit.network.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        self.observed("current", Some(x), || {
            self.circuit.network.current_with_probes(x, probes, out)
        })
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<JacobianEntries>> {
        self.observed("analytic_jacobian", Some(x), || {
            self.circuit
                .network
                .analytic_jacobian_with_probes(x, probes)
        })
    }
    fn dimension(&self) -> usize {
        self.circuit.network.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.observed("charge", Some(x), || self.circuit.network.charge(x, out))
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.observed("current", Some(x), || self.circuit.network.current(x, out))
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
        self.observed("charge_increment", None, || {
            self.circuit.network.charge_increment(a, b, out)
        })
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<metaclaw_circuit::ChargeIncrementWitness>> {
        let started = std::time::Instant::now();
        let result = self
            .circuit
            .network
            .charge_increment_with_witness(from, to, out);
        if !matches!(result, Ok(None))
            && let Some(profile) = self.profile.borrow_mut().as_mut()
        {
            profile.record("charge_increment", None, started, result.is_err());
        }
        result
    }
    fn nonlinear_charge_remainder(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<bool> {
        self.observed("nonlinear_charge_remainder", None, || {
            self.circuit.network.nonlinear_charge_remainder(a, b, out)
        })
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let result = self.observed("analytic_jacobian", Some(x), || {
            self.circuit.network.analytic_jacobian(x)
        })?;
        if let Some(context) = self.pending.borrow_mut().take() {
            {
                self.fresh.borrow_mut().push(json!({"context":context,"physical_state":x,"actual_analytic_entries":result.as_ref().map(|j|json!({"dimension":j.dimension,"charge":j.charge,"current":j.current})),"physical_state_scales":self.circuit.state_scales,"physical_equation_scales":self.circuit.equation_scales,"declared_symbolic_charge_directions":self.circuit.symbolic_charge_directions()?,"scope":"actualfreshC/GobservedfromPSSanalyticJacobianhook; symboliccount is notmeasuredrank; actualconstrainedinitialization muststillpass"}));
            }
        }
        Ok(result)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        self.observed("operating_limits_including_package", None, || {
            let mut reports = self.circuit.network.operating_limits(x, dx)?;
            reports.push(self.package_limit(x, dx)?);
            Ok(reports)
        })
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        let result = self.circuit.network.admit_frequencies(f);
        if let Some(p) = self.profile.borrow_mut().as_mut() {
            p.context(json!({"admission":"retained_frequencies","frequencies_hz":f}));
        }
        result
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.circuit.network.admit_time_domain()
    }
    fn admit_envelope(&self) -> Result<()> {
        self.circuit.network.admit_envelope()
    }
    fn admit_envelope_band(&self, c: &[f64], o: &[f64]) -> Result<()> {
        self.circuit.network.admit_envelope_band(c, o)
    }
    fn admit_periodic_reference(
        &self,
        c: &PeriodicReferenceContext,
    ) -> Result<Option<PeriodicReferenceAdmission>> {
        let result = self.circuit.network.admit_periodic_reference(c)?;
        if let Some(p) = self.profile.borrow_mut().as_mut() {
            p.context(serde_json::to_value(c).map_err(|e| invalid(&e.to_string()))?);
        }

        if c.purpose == PeriodicPurpose::DrivenShooting {
            *self.pending.borrow_mut() = Some(c.clone());
        }
        Ok(result)
    }
}
