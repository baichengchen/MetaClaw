//! Opt-in finite operating-region evidence for generic circuit jobs.
use super::*;
use crate::{OperatingLimit, network::Element};
use std::collections::BTreeSet;

#[cfg(test)]
type ManufacturedGuard = fn(&[f64], &[f64]) -> bool;

#[derive(Clone)]
pub(super) struct Guard {
    contracts: Vec<Value>,
    ids: BTreeSet<String>,
    #[cfg(test)]
    pub(super) manufactured: Option<ManufacturedGuard>,
}
impl Guard {
    pub(super) fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
    pub(super) fn new(network: &Network) -> Result<Self> {
        let mut contracts = Vec::new();
        let mut ids = BTreeSet::new();
        for (index, element) in network.elements.iter().enumerate() {
            let (id, kind, parameters) = match element {
                Element::Mosfet { .. } => {
                    return Err(Error::Unsupported(
                        "generic MOS has no device stress qualification contract".into(),
                    ));
                }
                Element::Vbic { parameters, .. } => (
                    format!("element:{index}:{}", parameters.identity),
                    "existing IHP compact-model card stress",
                    serde_json::to_value(parameters).map_err(|_| Error::NonFinite)?,
                ),
                Element::StandardVbic { parameters, .. } => {
                    if parameters.numerical_region.is_none() {
                        return Err(Error::Unsupported(format!(
                            "element:{index} lacks an explicit standard-VBIC numerical-region contract"
                        )));
                    }
                    (
                        format!("element:{index}:{}", parameters.identity()?),
                        "existing named standard-VBIC numerical region; not manufacturer fit",
                        serde_json::to_value(parameters).map_err(|_| Error::NonFinite)?,
                    )
                }
                Element::Bjt { parameters, .. } => (
                    format!("element:{index}:elementary-bjt"),
                    "existing elementary junction/temperature/conduction-current domain",
                    serde_json::to_value(parameters).map_err(|_| Error::NonFinite)?,
                ),
                Element::Diode {
                    admitted_voltage_v,
                    temperature_k,
                    ..
                } => (
                    format!("element:{index}:elementary-diode"),
                    "existing elementary junction-voltage domain",
                    json!({"admitted_voltage_v":admitted_voltage_v,"temperature_k":temperature_k}),
                ),
                Element::Resistor { .. }
                | Element::Capacitor { .. }
                | Element::Inductor { .. }
                | Element::VoltageSource { .. }
                | Element::CurrentSource { .. }
                | Element::Vccs { .. }
                | Element::Vcvs { .. }
                | Element::Cccs { .. }
                | Element::Ccvs { .. }
                | Element::TransmissionLine { .. }
                | Element::LossyTransmissionLine { .. }
                | Element::MicrostripLine { .. }
                | Element::MicrostripDispersive { .. }
                | Element::MicrostripCorner { .. }
                | Element::MicrostripStep { .. }
                | Element::MicrostripTee { .. }
                | Element::CubicResistor { .. } => continue,
            };
            ids.insert(id.clone());
            contracts.push(json!({"device_id":id,"contract_kind":kind,"parameters":parameters}));
        }
        Ok(Self {
            contracts,
            ids,
            #[cfg(test)]
            manufactured: None,
        })
    }
    pub(super) fn reports(
        &self,
        model: &ScaledModel<Model>,
        _network: &Network,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<OperatingLimit>> {
        let reports = model.operating_limits(state, derivative)?;
        self.validate_reports(reports)
    }
    pub(super) fn complete_reports(
        &self,
        network: &Network,
        x: &[f64],
        _dx: &[f64],
        mut reports: Vec<OperatingLimit>,
    ) -> Result<Vec<OperatingLimit>> {
        for (index, element) in network.elements.iter().enumerate() {
            match element {
                Element::Bjt {
                    terminals,
                    parameters,
                    temperature_k,
                } => {
                    let pins = terminals.map(|i| i.map_or(0., |i| x[i]));
                    // This existing evaluator enforces the declared elementary
                    // junction/T/conduction-current domain; no new rating law.
                    let evaluated = parameters.evaluate(pins, *temperature_k)?;
                    reports.push(OperatingLimit {device_id:format!("element:{index}:elementary-bjt"),within_model_domain:true,
                        observations:json!({"terminal_voltages_v":pins,"temperature_k":temperature_k,"conduction_currents_a":evaluated.currents_a,
                            "scope":"existing elementary model limits; no displacement-current or foundry rating claim"})});
                }
                Element::Diode {
                    positive,
                    negative,
                    admitted_voltage_v,
                    temperature_k,
                    ..
                } => {
                    let v = positive.map_or(0., |i| x[i]) - negative.map_or(0., |i| x[i]);
                    crate::finite(&[v])?;
                    reports.push(OperatingLimit {device_id:format!("element:{index}:elementary-diode"),
                        within_model_domain:(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&v),
                        observations:json!({"junction_voltage_v":v,"temperature_k":temperature_k,"admitted_voltage_v":admitted_voltage_v})});
                }
                _ => {}
            }
        }
        #[cfg(test)]
        if let Some(predicate) = self.manufactured {
            for report in &mut reports {
                report.within_model_domain &= predicate(x, _dx);
                if let Some(observations) = report.observations.as_object_mut() {
                    observations.insert("manufactured_test_contract".into(),json!({"scope":"unit-only finite guard provider; no product rating","physical_state_0_range":[-2.,-1.]}));
                }
            }
        }
        self.validate_reports(reports)
    }
    fn validate_reports(&self, reports: Vec<OperatingLimit>) -> Result<Vec<OperatingLimit>> {
        let ids = reports
            .iter()
            .map(|r| r.device_id.clone())
            .collect::<BTreeSet<_>>();
        if ids != self.ids || reports.len() != self.ids.len() {
            return Err(Error::Unsupported(
                "actual operating-limit roster differs from the declared semiconductor contracts"
                    .into(),
            ));
        }
        Ok(reports)
    }
    pub(super) fn member(&self, scope: &str, checked: usize, evidence: Value) -> Value {
        json!({"schema":"metaclaw.circuit-operating-limit-member/1","required":true,"all_passed":true,
            "status":if self.ids.is_empty(){"not_applicable_ideal_elements"}else{"sampled_model_limits_passed"},
            "scope":scope,"checked_samples":checked,"declared_semiconductor_count":self.ids.len(),
            "model_contracts_reference":"result.operating_limits.model_contracts","source_reference":"enclosing_circuit_request.analysis",
            "continuous_time_bound":false,"physical_qualified":false,"member":{"scope":scope},"evidence":evidence})
    }
    pub(super) fn certificate(&self, scope: &str, checked: usize, evidence: Value) -> Value {
        json!({"schema":"metaclaw.circuit-operating-limits/1","required":true,
            "status":if self.ids.is_empty(){"not_applicable_ideal_elements"}else{"sampled_model_limits_passed"},
            "all_passed":true,"scope":scope,"declared_semiconductor_count":self.ids.len(),"checked_samples":checked,
            "continuous_time_bound":false,"physical_qualified":false,"source_reference":"enclosing_circuit_request.analysis","member":{"scope":scope},"model_contracts":self.contracts,"evidence":evidence})
    }
    pub(super) fn point(
        &self,
        model: &ScaledModel<Model>,
        network: &Network,
        state: &[f64],
        scope: &str,
    ) -> Result<Value> {
        if self.ids.is_empty() {
            return Ok(self.certificate(scope,0,json!({"reason":"ideal/passive/behavioral elements have no semiconductor operating-region rating; explicit element values and frequency coverage remain validated"})));
        }
        let reports = self.reports(model, network, state, &vec![0.; model.dimension()])?;
        if let Some(report) = reports.iter().find(|r| !r.within_model_domain) {
            return Err(Error::AnalysisFailure {
                stage: "actual operating point exceeds a declared model limit".into(),
                receipt: json!({"schema":"metaclaw.circuit-operating-limits-refusal/1","all_passed":false,"scope":scope,"source_reference":"enclosing_circuit_request.analysis","member":{"kind":scope,"source":"enclosing_request"},"checked_samples":1,"operating_limit":report}),
            });
        }
        Ok(self.certificate(scope,1,json!({"state_limits":reports,"scope_note":"DC bias only; AC/scattering phasors do not certify a finite-amplitude waveform"})))
    }
    pub(super) fn harmonic(
        &self,
        model: &ScaledModel<Model>,
        network: &Network,
        lattice: &hb::Lattice,
        solved: &hb::Solution,
        limits: &hb::AcceleratedLimits,
    ) -> Result<Value> {
        if self.ids.is_empty() {
            return Ok(self.certificate("hb_aft_grid",0,json!({"reason":"no semiconductor operating-region contract applies to these ideal/passive elements"})));
        }
        // Domain reader only consumes lattice and spectrum. This local view is
        // never serialized and asserts no AFT/order refinement or extra solve.
        let view = crate::characterization::refinement::RefinedSolution {
            continuation_history: vec![],
            base_lattice: None,
            lattice: lattice.clone(),
            spectrum: solved.spectrum.clone(),
            reports: vec![],
            low_order_aft_indicator: 0.,
            high_order_aft_indicator: 0.,
            harmonic_indicator: 0.,
        };
        let observer = DomainObserver {
            guard: self,
            model,
            network,
            dimension: model.dimension(),
        };
        let evidence =
            crate::characterization::check_operating_domain(&observer, &view, limits, true)?;
        Ok(self.certificate(
            "hb_aft_grid",
            evidence.samples,
            serde_json::to_value(evidence).map_err(|_| Error::NonFinite)?,
        ))
    }
}
/// Private readback-only adapter: no solver may call its charge/current methods.
pub(super) struct DomainObserver<'a> {
    pub(super) guard: &'a Guard,
    pub(super) model: &'a ScaledModel<Model>,
    pub(super) network: &'a Network,
    pub(super) dimension: usize,
}
impl DaeModel for DomainObserver<'_> {
    fn dimension(&self) -> usize {
        self.dimension
    }
    fn charge(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        Err(Error::Unsupported(
            "operating-limit observer is readback only".into(),
        ))
    }
    fn current(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        Err(Error::Unsupported(
            "operating-limit observer is readback only".into(),
        ))
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<OperatingLimit>> {
        if x.len() != self.dimension
            || dx.len() != self.dimension
            || self.dimension < self.model.dimension()
        {
            return Err(Error::Dimension);
        }
        crate::finite(x)?;
        crate::finite(dx)?;
        self.guard.reports(
            self.model,
            self.network,
            &x[..self.model.dimension()],
            &dx[..self.model.dimension()],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_aft_guard_refuses_rf_peak_when_dc_point_passes() {
        let network = Network {
            node_count: 1,
            elements: vec![Element::Diode {
                positive: Some(0),
                negative: None,
                saturation_a: 1e-12,
                ideality: 1.,
                temperature_k: 300.15,
                junction_farads: 0.,
                transit_s: 0.,
                admitted_voltage_v: [-0.2, 0.2],
            }],
        };
        let guard = Guard::new(&network).unwrap();
        let model = ScaledModel {
            model: Model {
                kind: ModelKind::Lumped(network.clone()),
                limit_context: Some((guard.clone(), network.clone())),
            },
            state_scales: vec![1.],
            equation_scales: vec![1.],
        };
        assert_eq!(
            guard
                .point(&model, &network, &[0.], "dc_operating_point")
                .unwrap()["checked_samples"],
            1
        );
        let lattice = hb::Lattice::new(vec![1.], vec![3], 4).unwrap();
        let limits = hb::AcceleratedLimits::default();
        let mut spectrum = hb::Spectrum::zeros_accelerated(1, &lattice, &limits).unwrap();
        spectrum
            .set_accelerated(&lattice, &limits, 0, &[1], hb::Fourier { re: 0.15, im: 0. })
            .unwrap();
        let solved = hb::Solution {
            spectrum,
            residual_norm: 0.,
            newton_iterations: 0,
            continuation_steps: 1,
            nonlinear_samples: 28,
            retained_modes: 7,
        };
        let Error::AnalysisFailure { receipt, .. } = guard
            .harmonic(&model, &network, &lattice, &solved, &limits)
            .unwrap_err()
        else {
            panic!("actual peak domain refusal")
        };
        assert_eq!(receipt["aft_sample"], 0);
        assert_eq!(receipt["checked_samples"], 1);
        assert_eq!(receipt["planned_samples"], 28);
    }
}
