//! Explicit SI lumped MNA entry model. These elementary models do not replace
//! licensed foundry transistor compact models in native circuit engines.
use crate::devices::bjt::BjtParameters;
use crate::devices::mosfet;
use crate::devices::vbic::standard::CORE_INTERNAL_COUNT;
use crate::devices::vbic::{INTERNAL_COUNT, StandardVbicParameters, VbicParameters};
use crate::{DaeModel, Error, Result, finite};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Element {
    /// Actual exposed-state four-terminal VBIC; ordered C,B,E,substrate.
    Vbic {
        terminals: [Option<usize>; 4],
        parameters: Box<VbicParameters>,
        ambient_temperature_k: f64,
    },
    /// Standard VBIC1.2 literal core, without IHP-specific wrapper branches.
    StandardVbic {
        terminals: [Option<usize>; 4],
        parameters: Box<StandardVbicParameters>,
        ambient_temperature_k: f64,
    },
    /// Independent elementary BJT. Terminal order is collector, base, emitter.
    Bjt {
        terminals: [Option<usize>; 3],
        parameters: Box<BjtParameters>,
        temperature_k: f64,
    },
    /// Generic enhancement MOS with physical drain, gate, source and bulk.
    Mosfet {
        terminals: [Option<usize>; 4],
        parameters: Box<mosfet::Parameters>,
    },
    Resistor {
        positive: Option<usize>,
        negative: Option<usize>,
        ohms: f64,
    },
    Capacitor {
        positive: Option<usize>,
        negative: Option<usize>,
        farads: f64,
    },
    Inductor {
        positive: Option<usize>,
        negative: Option<usize>,
        henries: f64,
        series_ohms: f64,
    },
    VoltageSource {
        positive: Option<usize>,
        negative: Option<usize>,
    },
    /// Ideal independent current-source topology marker. It owns no state and
    /// stamps no q/f term; its amplitude is the physical forcing vector, with
    /// -I at positive and +I at negative for current flowing positive to
    /// negative through the source.
    CurrentSource {
        positive: Option<usize>,
        negative: Option<usize>,
    },
    /// Ideal linear voltage-controlled current source. Current flowing from
    /// positive to negative through the element is siemens*(Vcp-Vcn). No q.
    Vccs {
        positive: Option<usize>,
        negative: Option<usize>,
        control_positive: Option<usize>,
        control_negative: Option<usize>,
        siemens: f64,
    },
    /// Ideal linear voltage-controlled voltage source with one branch current
    /// coordinate: Vp-Vn = gain*(Vcp-Vcn). Output KCL matches VoltageSource. No q.
    Vcvs {
        positive: Option<usize>,
        negative: Option<usize>,
        control_positive: Option<usize>,
        control_negative: Option<usize>,
        gain: f64,
    },
    /// Current controlled by an explicit one-state branch. The referenced
    /// element current is positive from its positive to negative terminal.
    Cccs {
        positive: Option<usize>,
        negative: Option<usize>,
        control_element: usize,
        gain: f64,
    },
    /// Ideal current-controlled voltage source, Vp-Vn=ohms*Icontrol.
    Ccvs {
        positive: Option<usize>,
        negative: Option<usize>,
        control_element: usize,
        ohms: f64,
    },
    /// Exact lossless differential two-port in DC and the frequency domain.
    /// Owns two currents entering the positive terminal of ends A and B.
    TransmissionLine {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        impedance_ohms: f64,
        delay_s: f64,
    },
    /// Exact distortionless (Heaviside, R/L = G/C) uniform differential line:
    /// constant real impedance and gamma*l = attenuation_np + j*2*pi*f*delay_s
    /// at every frequency, including DC (cosh/sinh resistive two-port). Same
    /// state layout and current polarity as TransmissionLine. No time domain.
    LossyTransmissionLine {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        impedance_ohms: f64,
        delay_s: f64,
        attenuation_np: f64,
    },
    /// Explicit zero-thickness PEC Hammerstad/Jensen quasistatic microstrip.
    /// No conductor/dielectric loss, finite-thickness or dispersion terms.
    MicrostripLine {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        model: String,
        width_m: f64,
        height_m: f64,
        length_m: f64,
        relative_permittivity: f64,
    },
    /// Finite-thickness, dispersive, lossy uniform open microstrip.
    MicrostripDispersive {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        parameters: Box<crate::microstrip::MicrostripParameters>,
    },
    /// Unmitered 90-degree open microstrip corner with two signal terminals
    /// and a common ground. Same port-current convention as the lines above.
    MicrostripCorner {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        model: String,
        width_m: f64,
        height_m: f64,
        relative_permittivity: f64,
    },
    /// Centered open microstrip width step with physical port order A/B and a
    /// common ground. The two current coordinates both enter the element.
    MicrostripStep {
        positive_a: Option<usize>,
        negative_a: Option<usize>,
        positive_b: Option<usize>,
        negative_b: Option<usize>,
        model: String,
        width_a_m: f64,
        width_b_m: f64,
        height_m: f64,
        relative_permittivity: f64,
    },
    /// Three signals (main A, main B, side) relative to circuit ground.
    /// Internal states are their inward currents and the junction voltage.
    MicrostripTee {
        positive: [usize; 3],
        model: String,
        widths_m: [f64; 3],
        height_m: f64,
        relative_permittivity: f64,
    },
    /// Shockley current plus linear junction capacitance and forward diffusion
    /// charge tau*I. No breakdown, package, flicker or high-frequency noise model.
    Diode {
        positive: Option<usize>,
        negative: Option<usize>,
        saturation_a: f64,
        ideality: f64,
        temperature_k: f64,
        junction_farads: f64,
        transit_s: f64,
        admitted_voltage_v: [f64; 2],
    },
    /// Explicit passive behavioral fixture, not a semiconductor amplifier.
    CubicResistor {
        positive: Option<usize>,
        negative: Option<usize>,
        linear_s: f64,
        cubic_a_v3: f64,
    },
}
/// Largest admitted total distortionless-line attenuation (about 174 dB);
/// cosh/sinh then stay far from overflow and the MNA rows stay well scaled.
pub const MAXIMUM_LINE_ATTENUATION_NP: f64 = 20.;
struct DistributedParameters {
    positive_b: Option<usize>,
    negative_b: Option<usize>,
    impedance_ohms: f64,
    delay_s: f64,
    attenuation_np: f64,
}
/// Real DC ABCD factors of a distortionless line: (cosh a, Z0 sinh a, sinh a / Z0).
#[derive(Clone, Copy)]
struct LineDcFactors {
    cosh: f64,
    series_ohms: f64,
    shunt_siemens: f64,
}
impl Element {
    fn line_dc_factors(&self) -> Option<LineDcFactors> {
        match self {
            Self::LossyTransmissionLine {
                impedance_ohms,
                attenuation_np,
                ..
            } => Some(LineDcFactors {
                cosh: attenuation_np.cosh(),
                series_ohms: impedance_ohms * attenuation_np.sinh(),
                shunt_siemens: attenuation_np.sinh() / impedance_ohms,
            }),
            _ => None,
        }
    }
    fn distributed_parameters(&self) -> Result<Option<DistributedParameters>> {
        match self {
            Self::TransmissionLine {
                positive_b,
                negative_b,
                impedance_ohms,
                delay_s,
                ..
            } => Ok(Some(DistributedParameters {
                positive_b: *positive_b,
                negative_b: *negative_b,
                impedance_ohms: *impedance_ohms,
                delay_s: *delay_s,
                attenuation_np: 0.,
            })),
            Self::LossyTransmissionLine {
                positive_b,
                negative_b,
                impedance_ohms,
                delay_s,
                attenuation_np,
                ..
            } => Ok(Some(DistributedParameters {
                positive_b: *positive_b,
                negative_b: *negative_b,
                impedance_ohms: *impedance_ohms,
                delay_s: *delay_s,
                attenuation_np: *attenuation_np,
            })),
            Self::MicrostripLine {
                positive_b,
                negative_b,
                model,
                width_m,
                height_m,
                length_m,
                relative_permittivity,
                ..
            } => {
                let p = crate::transmission_line::quasistatic_microstrip(
                    model,
                    *width_m,
                    *height_m,
                    *length_m,
                    *relative_permittivity,
                )?;
                Ok(Some(DistributedParameters {
                    positive_b: *positive_b,
                    negative_b: *negative_b,
                    impedance_ohms: p.impedance_ohms,
                    delay_s: p.delay_s,
                    attenuation_np: 0.,
                }))
            }
            _ => Ok(None),
        }
    }
    fn terminals(&self) -> (Option<usize>, Option<usize>) {
        match self {
            Self::Vbic { terminals, .. } | Self::StandardVbic { terminals, .. } => {
                (terminals[0], terminals[2])
            }
            Self::Bjt { terminals, .. } => (terminals[0], terminals[2]),
            Self::Mosfet { terminals, .. } => (terminals[0], terminals[2]),
            Self::Resistor {
                positive, negative, ..
            }
            | Self::Capacitor {
                positive, negative, ..
            }
            | Self::Inductor {
                positive, negative, ..
            }
            | Self::VoltageSource { positive, negative }
            | Self::CurrentSource { positive, negative }
            | Self::Vccs {
                positive, negative, ..
            }
            | Self::Vcvs {
                positive, negative, ..
            }
            | Self::Cccs {
                positive, negative, ..
            }
            | Self::Ccvs {
                positive, negative, ..
            }
            | Self::Diode {
                positive, negative, ..
            }
            | Self::CubicResistor {
                positive, negative, ..
            } => (*positive, *negative),
            Self::TransmissionLine {
                positive_a,
                negative_a,
                ..
            }
            | Self::LossyTransmissionLine {
                positive_a,
                negative_a,
                ..
            }
            | Self::MicrostripLine {
                positive_a,
                negative_a,
                ..
            }
            | Self::MicrostripDispersive {
                positive_a,
                negative_a,
                ..
            }
            | Self::MicrostripCorner {
                positive_a,
                negative_a,
                ..
            }
            | Self::MicrostripStep {
                positive_a,
                negative_a,
                ..
            } => (*positive_a, *negative_a),
            Self::MicrostripTee { positive, .. } => (Some(positive[0]), None),
        }
    }
    fn branch_state(&self) -> bool {
        matches!(
            self,
            Self::Inductor { .. }
                | Self::VoltageSource { .. }
                | Self::Vcvs { .. }
                | Self::Ccvs { .. }
        )
    }
    fn state_count(&self) -> usize {
        match self {
            Self::Vbic { .. } => INTERNAL_COUNT,
            Self::StandardVbic { .. } => CORE_INTERNAL_COUNT,
            Self::TransmissionLine { .. }
            | Self::LossyTransmissionLine { .. }
            | Self::MicrostripLine { .. }
            | Self::MicrostripDispersive { .. }
            | Self::MicrostripCorner { .. }
            | Self::MicrostripStep { .. } => 2,
            Self::MicrostripTee { .. } => 4,
            _ => usize::from(self.branch_state()),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Network {
    pub node_count: usize,
    pub elements: Vec<Element>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateEmbedding {
    pub original_nodes: usize,
    pub original_dimension: usize,
    pub added_nodes: usize,
}
impl StateEmbedding {
    pub fn map_state(&self, index: usize) -> Result<usize> {
        if index >= self.original_dimension {
            return Err(Error::Dimension);
        }
        Ok(if index < self.original_nodes {
            index
        } else {
            index + self.added_nodes
        })
    }
    /// Explicit inserted values may be voltages, forcing or scales; caller owns
    /// their declared physical units. Existing internal/branch values are exact.
    pub fn extend(&self, values: &[f64], inserted: &[f64]) -> Result<Vec<f64>> {
        if values.len() != self.original_dimension || inserted.len() != self.added_nodes {
            return Err(Error::Dimension);
        }
        finite(values)?;
        finite(inserted)?;
        let mut result = Vec::with_capacity(values.len() + inserted.len());
        result.extend_from_slice(&values[..self.original_nodes]);
        result.extend_from_slice(inserted);
        result.extend_from_slice(&values[self.original_nodes..]);
        Ok(result)
    }
}
impl Network {
    pub fn has_generic_mosfets(&self) -> bool {
        self.elements.iter().any(|element| matches!(element, Element::Mosfet { .. }))
    }

    /// True when any ideal linear source (independent current source, VCCS or
    /// VCVS) is present; callers use it to restrict admitted analysis families.
    pub fn has_linear_sources(&self) -> bool {
        self.elements.iter().any(|e| {
            matches!(
                e,
                Element::CurrentSource { .. } | Element::Vccs { .. } | Element::Vcvs { .. }
            )
        })
    }
    pub fn has_current_controlled_sources(&self) -> bool {
        self.elements
            .iter()
            .any(|e| matches!(e, Element::Cccs { .. } | Element::Ccvs { .. }))
    }
    /// Includes the bounded microstrip discontinuities with line-compatible states.
    pub fn has_transmission_lines(&self) -> bool {
        self.elements.iter().any(|e| {
            matches!(
                e,
                Element::TransmissionLine { .. }
                    | Element::LossyTransmissionLine { .. }
                    | Element::MicrostripLine { .. }
                    | Element::MicrostripDispersive { .. }
                    | Element::MicrostripCorner { .. }
                    | Element::MicrostripStep { .. }
                    | Element::MicrostripTee { .. }
            )
        })
    }
    pub fn distributed_model_metadata(&self) -> Result<Vec<serde_json::Value>> {
        let mut models = Vec::new();
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::LossyTransmissionLine {
                impedance_ohms,
                delay_s,
                attenuation_np,
                ..
            } = element
            {
                models.push(serde_json::json!({"element_index":index,"model":"distortionless_constant_attenuation_v1",
                    "impedance_ohms":impedance_ohms,"delay_s":delay_s,"attenuation_np":attenuation_np,
                    "attenuation_db":attenuation_np*20./std::f64::consts::LN_10,
                    "assumptions":{"heaviside_distortionless":true,"frequency_independent_attenuation":true,"real_constant_impedance":true,"dc_exact":true},
                    "physical_qualified":false}));
            }
            if let Element::MicrostripDispersive { parameters, .. } = element {
                parameters.validate()?;
                models.push(serde_json::json!({"element_index":index,"model":parameters.model,
                    "parameters":parameters,"dc_resistance_ohms":parameters.dc_resistance_ohms()?,
                    "conductor_model":parameters.conductor_model,
                    "assumptions":{"open_microstrip":true,"relative_permeability":1.,"cover":false,"radiation":false},
                    "causality_qualified":false,"physical_qualified":false,"ads_equivalent":false}));
            }
            if let Element::MicrostripLine {
                model,
                width_m,
                height_m,
                length_m,
                relative_permittivity,
                ..
            } = element
            {
                let derived = crate::transmission_line::quasistatic_microstrip(
                    model,
                    *width_m,
                    *height_m,
                    *length_m,
                    *relative_permittivity,
                )?;
                models.push(serde_json::json!({"element_index":index,"model":model,"derived":derived,
                    "assumptions":{"conductor":"PEC","thickness_m":0.,"dielectric_loss_tangent":0.,"relative_permeability":1.,"dispersion":false,"cover":false},
                    "physical_qualified":false}));
            }
            if let Element::MicrostripCorner {
                model,
                width_m,
                height_m,
                relative_permittivity,
                ..
            } = element
            {
                let derived = crate::microstrip_corner::Corner::new(
                    model,
                    *width_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                models.push(serde_json::json!({"element_index":index,"model":model,"derived":derived,
                    "reference_planes":"unmitered_corner_arm_edges","branch_currents":"into_each_positive_terminal",
                    "assumptions":{"bend_degrees":90,"mitered":false,"conductor":"PEC","thickness_m":0.,"dielectric_loss_tangent":0.,"relative_permeability":1.,"cover":false},
                    "physical_qualified":false,"ads_equivalent":false}));
            }
            if let Element::MicrostripStep {
                model,
                width_a_m,
                width_b_m,
                height_m,
                relative_permittivity,
                ..
            } = element
            {
                let derived = crate::microstrip_step::Step::new(
                    model,
                    *width_a_m,
                    *width_b_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                models.push(serde_json::json!({"element_index":index,"model":model,"derived":derived,
                    "reference_planes":"coincident_width_step_plane","branch_currents":"into_each_positive_terminal",
                    "assumptions":{"centered":true,"conductor":"PEC","thickness_m":0.,"dielectric_loss_tangent":0.,"relative_permeability":1.,"cover":false,"dispersion":false},
                    "physical_qualified":false,"ads_equivalent":false}));
            }
            if let Element::MicrostripTee {
                model,
                widths_m,
                height_m,
                relative_permittivity,
                ..
            } = element
            {
                let derived = crate::microstrip_tee::Tee::new(
                    model,
                    *widths_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                models.push(serde_json::json!({"element_index":index,"model":model,"derived":derived,
                    "port_order":["main_a","main_b","side"],"reference_planes":"tee_arm_edges",
                    "branch_currents":"into_each_positive_terminal","signed_reference_plane_shifts":true,
                    "assumptions":{"centered":true,"conductor":"PEC","thickness_m":0.,"dielectric_loss_tangent":0.,"relative_permeability":1.,"cover":false,"dispersion":false},
                    "time_domain_realization":false,"physical_qualified":false,"ads_equivalent":false}));
            }
        }
        Ok(models)
    }
    fn branch_index_unchecked(&self, index: usize) -> usize {
        self.node_count
            + self.elements[..index]
                .iter()
                .map(Element::state_count)
                .sum::<usize>()
    }
    /// Transactional node insertion. New electrical nodes precede every compact-
    /// model storage/branch coordinate; the returned map must rebind consumers.
    pub fn with_added_nodes(&self, count: usize) -> Result<(Self, StateEmbedding)> {
        self.validate()?;
        if count == 0 || count > 64 {
            return Err(Error::InvalidInput(
                "positive bounded added-node count".into(),
            ));
        }
        let mut next = self.clone();
        next.node_count = next.node_count.checked_add(count).ok_or(Error::Budget)?;
        next.validate()?;
        Ok((
            next,
            StateEmbedding {
                original_nodes: self.node_count,
                original_dimension: self.dimension(),
                added_nodes: count,
            },
        ))
    }
    pub fn validate(&self) -> Result<()> {
        if self.node_count == 0
            || self.node_count > 64
            || self.elements.is_empty()
            || self.elements.len() > 1024
            || self.dimension() > 256
        {
            return Err(Error::Budget);
        }
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::Vbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                parameters.validate()?;
                if terminals.iter().flatten().any(|i| *i >= self.node_count)
                    || terminals.iter().all(Option::is_none)
                    || !ambient_temperature_k.is_finite()
                    || *ambient_temperature_k <= 0.
                {
                    return Err(Error::InvalidInput(
                        "VBIC MNA terminals/ambient temperature".into(),
                    ));
                }
                continue;
            }
            if let Element::StandardVbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                parameters.validate()?;
                if terminals.iter().flatten().any(|i| *i >= self.node_count)
                    || terminals.iter().all(Option::is_none)
                    || !ambient_temperature_k.is_finite()
                    || *ambient_temperature_k <= 0.
                {
                    return Err(Error::InvalidInput(
                        "VBIC MNA terminals/ambient temperature".into(),
                    ));
                }
                continue;
            }
            if let Element::Bjt {
                terminals,
                parameters,
                temperature_k,
            } = element
            {
                parameters.validate()?;
                if terminals.iter().flatten().any(|i| *i >= self.node_count)
                    || terminals.iter().all(Option::is_none)
                    || !temperature_k.is_finite()
                    || !(parameters.admitted_temperature_k[0]
                        ..=parameters.admitted_temperature_k[1])
                        .contains(temperature_k)
                {
                    return Err(Error::InvalidInput("BJT MNA terminal/domain".into()));
                }
                continue;
            }
            if let Element::Mosfet { terminals, parameters } = element {
                parameters.validate()?;
                if terminals.iter().flatten().any(|i| *i >= self.node_count)
                    || terminals.iter().all(Option::is_none)
                {
                    return Err(Error::InvalidInput("MOS MNA terminal domain".into()));
                }
                continue;
            }
            let (p, n) = element.terminals();
            if (p == n
                && !matches!(
                    element,
                    Element::TransmissionLine { .. }
                        | Element::LossyTransmissionLine { .. }
                        | Element::MicrostripLine { .. }
                        | Element::MicrostripDispersive { .. }
                        | Element::MicrostripCorner { .. }
                        | Element::MicrostripStep { .. }
                ))
                || p.into_iter().chain(n).any(|i| i >= self.node_count)
            {
                return Err(Error::InvalidInput("network node pair".into()));
            }
            let ok = match element {
                Element::Vbic { .. } | Element::StandardVbic { .. } => {
                    unreachable!("VBIC validated above")
                }
                Element::Bjt { .. } => unreachable!("BJT validated above"),
                Element::Mosfet { .. } => unreachable!("MOS validated above"),
                Element::Resistor { ohms, .. } => ohms.is_finite() && *ohms > 0.,
                Element::Capacitor { farads, .. } => farads.is_finite() && *farads > 0.,
                Element::Inductor {
                    henries,
                    series_ohms,
                    ..
                } => {
                    henries.is_finite()
                        && *henries > 0.
                        && series_ohms.is_finite()
                        && *series_ohms >= 0.
                }
                Element::VoltageSource { .. } | Element::CurrentSource { .. } => true,
                Element::Vccs {
                    control_positive,
                    control_negative,
                    siemens: value,
                    ..
                }
                | Element::Vcvs {
                    control_positive,
                    control_negative,
                    gain: value,
                    ..
                } => {
                    // Equal/ground control pairs are valid zero control voltages.
                    value.is_finite()
                        && control_positive
                            .iter()
                            .chain(control_negative)
                            .all(|i| *i < self.node_count)
                }
                Element::Cccs {
                    control_element,
                    gain: value,
                    ..
                }
                | Element::Ccvs {
                    control_element,
                    ohms: value,
                    ..
                } => {
                    value.is_finite()
                        && *control_element != index
                        && self
                            .elements
                            .get(*control_element)
                            .is_some_and(Element::branch_state)
                }
                Element::TransmissionLine {
                    positive_b,
                    negative_b,
                    impedance_ohms,
                    delay_s,
                    ..
                } => {
                    !(p == n && positive_b == negative_b)
                        && positive_b
                            .iter()
                            .chain(negative_b)
                            .all(|i| *i < self.node_count)
                        && impedance_ohms.is_finite()
                        && (1e-9..=1e12).contains(impedance_ohms)
                        && delay_s.is_finite()
                        && *delay_s >= 0.
                }
                Element::LossyTransmissionLine {
                    positive_b,
                    negative_b,
                    impedance_ohms,
                    delay_s,
                    attenuation_np,
                    ..
                } => {
                    !(p == n && positive_b == negative_b)
                        && positive_b
                            .iter()
                            .chain(negative_b)
                            .all(|i| *i < self.node_count)
                        && impedance_ohms.is_finite()
                        && (1e-9..=1e12).contains(impedance_ohms)
                        && delay_s.is_finite()
                        && *delay_s >= 0.
                        && attenuation_np.is_finite()
                        && (0. ..=MAXIMUM_LINE_ATTENUATION_NP).contains(attenuation_np)
                }
                Element::MicrostripLine {
                    positive_b,
                    negative_b,
                    model,
                    width_m,
                    height_m,
                    length_m,
                    relative_permittivity,
                    ..
                } => {
                    crate::transmission_line::quasistatic_microstrip(
                        model,
                        *width_m,
                        *height_m,
                        *length_m,
                        *relative_permittivity,
                    )?;
                    !(p == n && positive_b == negative_b)
                        && positive_b
                            .iter()
                            .chain(negative_b)
                            .all(|i| *i < self.node_count)
                }
                Element::MicrostripDispersive {
                    positive_b,
                    negative_b,
                    parameters,
                    ..
                } => {
                    parameters.validate()?;
                    parameters.dc_resistance_ohms()?;
                    !(p == n && positive_b == negative_b)
                        && positive_b
                            .iter()
                            .chain(negative_b)
                            .all(|i| *i < self.node_count)
                }
                Element::MicrostripCorner {
                    positive_b,
                    negative_b,
                    model,
                    width_m,
                    height_m,
                    relative_permittivity,
                    ..
                } => {
                    crate::microstrip_corner::Corner::new(
                        model,
                        *width_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    if n.is_some() || negative_b.is_some() || p == *positive_b {
                        return Err(Error::InvalidInput(
                            "MCORN needs distinct signal nets and a common ground".into(),
                        ));
                    }
                    positive_b.is_none_or(|i| i < self.node_count)
                }
                Element::MicrostripStep {
                    positive_b,
                    negative_b,
                    model,
                    width_a_m,
                    width_b_m,
                    height_m,
                    relative_permittivity,
                    ..
                } => {
                    crate::microstrip_step::Step::new(
                        model,
                        *width_a_m,
                        *width_b_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    if n.is_some() || negative_b.is_some() || p == *positive_b {
                        return Err(Error::InvalidInput(
                            "MSTEP needs distinct signal nets and a common ground".into(),
                        ));
                    }
                    positive_b.is_none_or(|i| i < self.node_count)
                }
                Element::MicrostripTee {
                    positive: [a, b, side],
                    model,
                    widths_m,
                    height_m,
                    relative_permittivity,
                } => {
                    crate::microstrip_tee::Tee::new(
                        model,
                        *widths_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    if a == b || a == side || b == side {
                        return Err(Error::InvalidInput(
                            "MTEE needs three distinct signal nets and a common ground".into(),
                        ));
                    }
                    [a, b, side].into_iter().all(|&node| node < self.node_count)
                }
                Element::CubicResistor {
                    linear_s,
                    cubic_a_v3,
                    ..
                } => {
                    linear_s.is_finite()
                        && *linear_s >= 0.
                        && cubic_a_v3.is_finite()
                        && *cubic_a_v3 >= 0.
                        && *linear_s + *cubic_a_v3 > 0.
                }
                Element::Diode {
                    saturation_a,
                    ideality,
                    temperature_k,
                    junction_farads,
                    transit_s,
                    admitted_voltage_v,
                    ..
                } => {
                    saturation_a.is_finite()
                        && *saturation_a > 0.
                        && ideality.is_finite()
                        && *ideality > 0.
                        && temperature_k.is_finite()
                        && *temperature_k > 0.
                        && junction_farads.is_finite()
                        && *junction_farads >= 0.
                        && transit_s.is_finite()
                        && *transit_s >= 0.
                        && admitted_voltage_v.iter().all(|v| v.is_finite())
                        && admitted_voltage_v[0] < admitted_voltage_v[1]
                }
            };
            if !ok {
                return Err(Error::InvalidInput("element SI value/domain".into()));
            }
        }
        Ok(())
    }
    pub fn branch_equation(&self, element_index: usize) -> Result<usize> {
        self.validate()?;
        if element_index >= self.elements.len() || !self.elements[element_index].branch_state() {
            return Err(Error::InvalidInput("element has no branch equation".into()));
        }
        Ok(self.node_count
            + self.elements[..element_index]
                .iter()
                .map(Element::state_count)
                .sum::<usize>())
    }
    /// Exact full-state range owned by this element (branch or compact storage).
    pub fn internal_state_range(&self, element_index: usize) -> Result<std::ops::Range<usize>> {
        self.validate()?;
        let element = self.elements.get(element_index).ok_or(Error::Dimension)?;
        let first = self.node_count
            + self.elements[..element_index]
                .iter()
                .map(Element::state_count)
                .sum::<usize>();
        Ok(first..first + element.state_count())
    }
    /// Physical-coordinate Newton seed; freshly solve before using as a bias.
    pub fn initial_state(&self, node_voltages: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if node_voltages.len() != self.node_count {
            return Err(Error::Dimension);
        }
        finite(node_voltages)?;
        let mut state = vec![0.; self.dimension()];
        state[..self.node_count].copy_from_slice(node_voltages);
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::Vbic {
                terminals,
                parameters,
                ..
            } = element
            {
                let pins = terminals.map(|i| i.map_or(0., |i| node_voltages[i]));
                state[self.internal_state_range(index)?]
                    .copy_from_slice(&parameters.initial_internal(pins));
            }
            if let Element::StandardVbic {
                terminals,
                parameters,
                ..
            } = element
            {
                let pins = terminals.map(|i| i.map_or(0., |i| node_voltages[i]));
                state[self.internal_state_range(index)?]
                    .copy_from_slice(&parameters.initial_internal(pins));
            }
        }
        Ok(state)
    }
    fn jacobian_from_prepared(
        &self,
        x: &[f64],
        prepared: &[Option<crate::devices::vbic::Evaluation>],
    ) -> Result<Option<crate::JacobianEntries>> {
        let mut probe = vec![0.; x.len()];
        self.evaluate_cached(x, &mut probe, true, Some(prepared))?;
        self.evaluate_cached(x, &mut probe, false, Some(prepared))?;
        let mut result = crate::JacobianEntries {
            dimension: x.len(),
            charge: Vec::new(),
            current: Vec::new(),
        };
        let mut branch = self.node_count;
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::Vbic { terminals, .. } = element {
                let evaluation = prepared[index].as_ref().ok_or(Error::Dimension)?;
                let map: Vec<_> = terminals
                    .iter()
                    .copied()
                    .chain((branch..branch + INTERNAL_COUNT).map(Some))
                    .collect();
                for i in 0..map.len() {
                    for j in 0..map.len() {
                        if let (Some(row), Some(col)) = (map[i], map[j]) {
                            result
                                .charge
                                .push((row, col, evaluation.charge_jacobian[i][j]));
                            result
                                .current
                                .push((row, col, evaluation.current_jacobian[i][j]));
                        }
                    }
                }
                branch += INTERNAL_COUNT;
                continue;
            }
            if let Element::StandardVbic { terminals, .. } = element {
                let evaluation = prepared[index].as_ref().ok_or(Error::Dimension)?;
                let map: Vec<_> = terminals
                    .iter()
                    .copied()
                    .chain((branch..branch + CORE_INTERNAL_COUNT).map(Some))
                    .collect();
                for i in 0..map.len() {
                    for j in 0..map.len() {
                        if let (Some(row), Some(col)) = (map[i], map[j]) {
                            result
                                .charge
                                .push((row, col, evaluation.charge_jacobian[i][j]));
                            result
                                .current
                                .push((row, col, evaluation.current_jacobian[i][j]));
                        }
                    }
                }
                branch += CORE_INTERNAL_COUNT;
                continue;
            }
            if let Element::Bjt {
                terminals,
                parameters,
                temperature_k,
            } = element
            {
                let e = parameters
                    .evaluate(terminals.map(|i| i.map_or(0., |i| x[i])), *temperature_k)?;
                let gf = e.forward_transport_conductance_s;
                let gr = e.reverse_transport_conductance_s;
                let bf = parameters.forward_beta;
                let br = parameters.reverse_beta;
                let mut f = [[0.; 3]; 3];
                f[0] = [(1. + 1. / br) * gr, gf - (1. + 1. / br) * gr, -gf];
                f[1] = [-gr / br, gf / bf + gr / br, -gf / bf];
                f[2] = std::array::from_fn(|j| -(f[0][j] + f[1][j]));
                let [cbe, cbc] = e.junction_capacitances_f;
                let mut q = [[0.; 3]; 3];
                q[0] = [cbc, -cbc, 0.];
                q[1] = [-cbc, cbe + cbc, -cbe];
                q[2] = std::array::from_fn(|j| -(q[0][j] + q[1][j]));
                for i in 0..3 {
                    for j in 0..3 {
                        if let (Some(r), Some(c)) = (terminals[i], terminals[j]) {
                            result.current.push((r, c, f[i][j]));
                            result.charge.push((r, c, q[i][j]));
                        }
                    }
                }
                continue;
            }
            if let Element::Mosfet { terminals, parameters } = element {
                let current = parameters.evaluate(terminals.map(|i| i.map_or(0., |i| x[i])))?;
                let charge = parameters.charge_matrix()?;
                for (i, row) in terminals.iter().enumerate() {
                    for (j, col) in terminals.iter().enumerate() {
                        if let (Some(row), Some(col)) = (row, col) {
                            result.current.push((*row, *col, current.conductance_s[i][j]));
                            result.charge.push((*row, *col, charge[i][j]));
                        }
                    }
                }
                continue;
            }
            let (p, n) = element.terminals();
            let v = p.map_or(0., |i| x[i]) - n.map_or(0., |i| x[i]);
            match element {
                Element::Vbic { .. } | Element::StandardVbic { .. } => {
                    unreachable!("VBIC derivative stamped above")
                }
                Element::Resistor { ohms, .. } => pair_stamp(&mut result.current, p, n, 1. / ohms),
                Element::Capacitor { farads, .. } => pair_stamp(&mut result.charge, p, n, *farads),
                Element::Inductor {
                    henries,
                    series_ohms,
                    ..
                } => {
                    result.charge.push((branch, branch, *henries));
                    result.current.push((branch, branch, *series_ohms));
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch, sign));
                            result.current.push((branch, i, -sign));
                        }
                    }
                    branch += 1;
                }
                Element::VoltageSource { .. } => {
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch, sign));
                            result.current.push((branch, i, sign));
                        }
                    }
                    branch += 1;
                }
                Element::CurrentSource { .. } => {}
                Element::Vccs {
                    control_positive,
                    control_negative,
                    siemens,
                    ..
                } => {
                    for (row, a) in [(p, 1.), (n, -1.)] {
                        for (col, b) in [(*control_positive, 1.), (*control_negative, -1.)] {
                            if let (Some(r), Some(c)) = (row, col) {
                                result.current.push((r, c, a * b * siemens));
                            }
                        }
                    }
                }
                Element::Vcvs {
                    control_positive,
                    control_negative,
                    gain,
                    ..
                } => {
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch, sign));
                            result.current.push((branch, i, sign));
                        }
                    }
                    for (node, sign) in [(*control_positive, -1.), (*control_negative, 1.)] {
                        if let Some(i) = node {
                            result.current.push((branch, i, sign * gain));
                        }
                    }
                    branch += 1;
                }
                Element::Cccs {
                    control_element,
                    gain,
                    ..
                } => {
                    let control = self.branch_index_unchecked(*control_element);
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, control, sign * gain));
                        }
                    }
                }
                Element::Ccvs {
                    control_element,
                    ohms,
                    ..
                } => {
                    let control = self.branch_index_unchecked(*control_element);
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch, sign));
                            result.current.push((branch, i, sign));
                        }
                    }
                    result.current.push((branch, control, -ohms));
                    branch += 1;
                }
                Element::TransmissionLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::LossyTransmissionLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripDispersive {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripCorner {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripStep {
                    positive_b,
                    negative_b,
                    ..
                } => {
                    // Lossless rows are Va-Vb=0 and Ia+Ib=0. A distortionless
                    // line uses its exact real DC ABCD rows instead:
                    // Va-cosh*Vb+Z0*sinh*Ib=0 and Ia-sinh/Z0*Vb+cosh*Ib=0.
                    let loss = element.line_dc_factors();
                    let cosh = loss.map_or(1., |l| l.cosh);
                    for (node, sign) in [(p, 1.), (n, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch, sign));
                            result.current.push((branch, i, sign));
                        }
                    }
                    for (node, sign) in [(*positive_b, 1.), (*negative_b, -1.)] {
                        if let Some(i) = node {
                            result.current.push((i, branch + 1, sign));
                            result.current.push((branch, i, -sign * cosh));
                            if let Some(l) = loss {
                                result
                                    .current
                                    .push((branch + 1, i, -sign * l.shunt_siemens));
                            }
                        }
                    }
                    if let Element::MicrostripDispersive { parameters, .. } = element {
                        result
                            .current
                            .push((branch, branch + 1, parameters.dc_resistance_ohms()?));
                    }
                    if let Some(l) = loss {
                        result.current.push((branch, branch + 1, l.series_ohms));
                    }
                    result.current.push((branch + 1, branch, 1.));
                    result.current.push((branch + 1, branch + 1, cosh));
                    branch += 2;
                }
                Element::MicrostripTee { positive, .. } => {
                    let junction = branch + 3;
                    for (i, &node) in positive.iter().enumerate() {
                        let arm = branch + i;
                        result.current.push((node, arm, 1.));
                        result.current.push((arm, node, 1.));
                        result.current.push((arm, junction, -1.));
                        result.current.push((junction, arm, 1.));
                    }
                    branch += 4;
                }
                Element::CubicResistor {
                    linear_s,
                    cubic_a_v3,
                    ..
                } => pair_stamp(
                    &mut result.current,
                    p,
                    n,
                    linear_s + 3. * cubic_a_v3 * v * v,
                ),
                Element::Diode {
                    saturation_a,
                    ideality,
                    temperature_k,
                    junction_farads,
                    transit_s,
                    ..
                } => {
                    let vt = 1.380_649e-23 * temperature_k * ideality / 1.602_176_634e-19;
                    let g = saturation_a * (v / vt).exp() / vt;
                    pair_stamp(&mut result.current, p, n, g);
                    pair_stamp(&mut result.charge, p, n, junction_farads + transit_s * g);
                }
                Element::Bjt { .. } => unreachable!("BJT derivative stamped above"),
                Element::Mosfet { .. } => unreachable!("MOS derivative stamped above"),
            }
        }
        crate::derivatives::validate_entries(&result)?;
        Ok(Some(result))
    }
    fn probe_prepared(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Vec<Option<crate::devices::vbic::Evaluation>>> {
        self.validate()?;
        if x.len() != self.dimension() || probes.len() != self.linear_state_probes()?.len() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        finite(probes)?;
        let mut next = 0;
        self.elements
            .iter()
            .enumerate()
            .map(|(index, element)| match element {
                Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let value = parameters.evaluate_slices_with_rbp_probe(
                        terminals.map(|i| i.map_or(0., |i| x[i])),
                        &x[self.internal_state_range(index)?],
                        *ambient_temperature_k,
                        probes[next],
                    )?;
                    next += 1;
                    Ok(Some(value))
                }
                Element::Vbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => Ok(Some(parameters.evaluate_slices(
                    terminals.map(|i| i.map_or(0., |i| x[i])),
                    &x[self.internal_state_range(index)?],
                    *ambient_temperature_k,
                )?)),
                _ => Ok(None),
            })
            .collect()
    }
    fn evaluate(&self, x: &[f64], out: &mut [f64], charge: bool) -> Result<()> {
        self.evaluate_cached(x, out, charge, None)
    }
    fn evaluate_cached(
        &self,
        x: &[f64],
        out: &mut [f64],
        charge: bool,
        prepared: Option<&[Option<crate::devices::vbic::Evaluation>]>,
    ) -> Result<()> {
        self.validate()?;
        if x.len() != self.dimension() || out.len() != x.len() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        out.fill(0.);
        let mut branch = self.node_count;
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::Vbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                let pins = terminals.map(|i| i.map_or(0., |i| x[i]));
                let evaluated;
                let evaluation = if let Some(Some(value)) = prepared.and_then(|p| p.get(index)) {
                    value
                } else {
                    evaluated = parameters.evaluate_slices(
                        pins,
                        &x[branch..branch + INTERNAL_COUNT],
                        *ambient_temperature_k,
                    )?;
                    &evaluated
                };
                let values = if charge {
                    &evaluation.charge
                } else {
                    &evaluation.current
                };
                for (i, node) in terminals.iter().enumerate() {
                    if let Some(node) = node {
                        out[*node] += values[i];
                    }
                }
                for i in 0..INTERNAL_COUNT {
                    out[branch + i] += values[4 + i];
                }
                branch += INTERNAL_COUNT;
                continue;
            }
            if let Element::StandardVbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                let pins = terminals.map(|i| i.map_or(0., |i| x[i]));
                let evaluated;
                let evaluation = if let Some(Some(value)) = prepared.and_then(|p| p.get(index)) {
                    value
                } else {
                    evaluated = parameters.evaluate_slices(
                        pins,
                        &x[branch..branch + CORE_INTERNAL_COUNT],
                        *ambient_temperature_k,
                    )?;
                    &evaluated
                };
                let values = if charge {
                    &evaluation.charge
                } else {
                    &evaluation.current
                };
                for (i, node) in terminals.iter().enumerate() {
                    if let Some(node) = node {
                        out[*node] += values[i];
                    }
                }
                for i in 0..CORE_INTERNAL_COUNT {
                    out[branch + i] += values[4 + i];
                }
                branch += CORE_INTERNAL_COUNT;
                continue;
            }
            if let Element::Bjt {
                terminals,
                parameters,
                temperature_k,
            } = element
            {
                let voltages = terminals.map(|node| node.map_or(0., |i| x[i]));
                let evaluation = parameters.evaluate(voltages, *temperature_k)?;
                if charge {
                    evaluation.stamp_charges(*terminals, out)?;
                } else {
                    evaluation.stamp_currents(*terminals, out)?;
                }
                continue;
            }
            if let Element::Mosfet { terminals, parameters } = element {
                let volts = terminals.map(|node| node.map_or(0., |i| x[i]));
                let values = if charge {
                    parameters.charges(volts)?
                } else {
                    parameters.evaluate(volts)?.currents_a
                };
                for (node, value) in terminals.iter().zip(values) {
                    if let Some(node) = node {
                        out[*node] += value;
                    }
                }
                continue;
            }
            let (p, n) = element.terminals();
            let v = p.map_or(0., |i| x[i]) - n.map_or(0., |i| x[i]);
            let mut value = 0.;
            match element {
                Element::Vbic { .. } | Element::StandardVbic { .. } => {
                    unreachable!("VBIC stamped above")
                }
                Element::Bjt { .. } => unreachable!("BJT stamped above"),
                Element::Mosfet { .. } => unreachable!("MOS stamped above"),
                Element::Resistor { ohms, .. } => {
                    if !charge {
                        value = v / ohms;
                    }
                }
                Element::Capacitor { farads, .. } => {
                    if charge {
                        value = farads * v;
                    }
                }
                Element::Inductor {
                    henries,
                    series_ohms,
                    ..
                } => {
                    if charge {
                        out[branch] = henries * x[branch];
                    } else {
                        value = x[branch];
                        out[branch] = series_ohms * x[branch] - v;
                    }
                    branch += 1;
                }
                Element::VoltageSource { .. } => {
                    if !charge {
                        value = x[branch];
                        out[branch] = v;
                    }
                    branch += 1;
                }
                Element::CurrentSource { .. } => {}
                Element::Vccs {
                    control_positive,
                    control_negative,
                    siemens,
                    ..
                } => {
                    if !charge {
                        let vc = control_positive.map_or(0., |i| x[i])
                            - control_negative.map_or(0., |i| x[i]);
                        value = siemens * vc;
                    }
                }
                Element::Vcvs {
                    control_positive,
                    control_negative,
                    gain,
                    ..
                } => {
                    if !charge {
                        let vc = control_positive.map_or(0., |i| x[i])
                            - control_negative.map_or(0., |i| x[i]);
                        value = x[branch];
                        out[branch] = v - gain * vc;
                    }
                    branch += 1;
                }
                Element::Cccs {
                    control_element,
                    gain,
                    ..
                } => {
                    if !charge {
                        value = gain * x[self.branch_index_unchecked(*control_element)];
                    }
                }
                Element::Ccvs {
                    control_element,
                    ohms,
                    ..
                } => {
                    if !charge {
                        value = x[branch];
                        out[branch] = v - ohms * x[self.branch_index_unchecked(*control_element)];
                    }
                    branch += 1;
                }
                Element::TransmissionLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::LossyTransmissionLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripLine {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripDispersive {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripCorner {
                    positive_b,
                    negative_b,
                    ..
                }
                | Element::MicrostripStep {
                    positive_b,
                    negative_b,
                    ..
                } => {
                    if !charge {
                        let vb = positive_b.map_or(0., |i| x[i]) - negative_b.map_or(0., |i| x[i]);
                        value = x[branch];
                        if let Some(l) = element.line_dc_factors() {
                            out[branch] = v - l.cosh * vb + l.series_ohms * x[branch + 1];
                            out[branch + 1] =
                                x[branch] - l.shunt_siemens * vb + l.cosh * x[branch + 1];
                        } else {
                            out[branch] = v - vb;
                            out[branch + 1] = x[branch] + x[branch + 1];
                        }
                        if let Element::MicrostripDispersive { parameters, .. } = element {
                            out[branch] += parameters.dc_resistance_ohms()? * x[branch + 1];
                        }
                        if let Some(i) = positive_b {
                            out[*i] += x[branch + 1];
                        }
                        if let Some(i) = negative_b {
                            out[*i] -= x[branch + 1];
                        }
                    }
                    branch += 2;
                }
                Element::MicrostripTee { positive, .. } => {
                    if !charge {
                        let junction = branch + 3;
                        for (i, &node) in positive.iter().enumerate() {
                            let arm = branch + i;
                            out[node] += x[arm];
                            out[arm] = x[node] - x[junction];
                            out[junction] += x[arm];
                        }
                    }
                    branch += 4;
                }
                Element::CubicResistor {
                    linear_s,
                    cubic_a_v3,
                    ..
                } => {
                    if !charge {
                        value = linear_s * v + cubic_a_v3 * v.powi(3);
                    }
                }
                Element::Diode {
                    saturation_a,
                    ideality,
                    temperature_k,
                    junction_farads,
                    transit_s,
                    admitted_voltage_v,
                    ..
                } => {
                    if !(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&v) {
                        return Err(Error::Unsupported("diode voltage domain".into()));
                    }
                    let vt = 1.380_649e-23 * temperature_k * ideality / 1.602_176_634e-19;
                    let i = saturation_a * (v / vt).exp_m1();
                    value = if charge {
                        junction_farads * v + transit_s * i
                    } else {
                        i
                    };
                }
            }
            if let Some(i) = p {
                out[i] += value;
            }
            if let Some(i) = n {
                out[i] -= value;
            }
        }
        finite(out)
    }
}
impl DaeModel for Network {
    fn frequency_jacobian_correction(
        &self,
        frequency_hz: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        // Sampled-network composition explicitly admits an empty RLC core.
        if !self.has_transmission_lines() {
            return Ok(Vec::new());
        }
        self.validate()?;
        self.admit_frequencies(&[frequency_hz])?;
        let mut entries = Vec::new();
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::MicrostripCorner {
                positive_b,
                model,
                width_m,
                height_m,
                relative_permittivity,
                ..
            } = element
            {
                let corner = crate::microstrip_corner::Corner::new(
                    model,
                    *width_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                let delta = corner.chain_correction(frequency_hz)?;
                let branch = self.branch_index_unchecked(index);
                let diagonal = num_complex::Complex64::new(delta.identity_minus_diagonal, 0.);
                if let Some(node) = positive_b {
                    entries.push((branch, *node, diagonal));
                    entries.push((branch + 1, *node, -delta.shunt_siemens));
                }
                entries.push((branch, branch + 1, delta.series_ohms));
                entries.push((branch + 1, branch + 1, -diagonal));
            }
            if let Element::MicrostripStep {
                positive_b,
                model,
                width_a_m,
                width_b_m,
                height_m,
                relative_permittivity,
                ..
            } = element
            {
                let step = crate::microstrip_step::Step::new(
                    model,
                    *width_a_m,
                    *width_b_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                let delta = step.chain_correction(frequency_hz)?;
                let branch = self.branch_index_unchecked(index);
                if let Some(node) = positive_b {
                    entries.push((
                        branch,
                        *node,
                        num_complex::Complex64::new(delta.one_minus_a, 0.),
                    ));
                    entries.push((branch + 1, *node, -delta.shunt_siemens));
                }
                entries.push((branch, branch + 1, delta.series_ohms));
                entries.push((
                    branch + 1,
                    branch + 1,
                    num_complex::Complex64::new(-delta.one_minus_d, 0.),
                ));
            }
            if let Element::MicrostripDispersive {
                positive_b,
                negative_b,
                parameters,
                ..
            } = element
            {
                let q = parameters.at_frequency(frequency_hz)?;
                let branch = self.branch_index_unchecked(index);
                let one = num_complex::Complex64::new(1., 0.);
                for (node, sign) in [(*positive_b, 1.), (*negative_b, -1.)] {
                    if let Some(i) = node {
                        entries.push((branch, i, sign * (one - q.a)));
                        entries.push((branch + 1, i, -sign * q.c));
                    }
                }
                entries.push((branch, branch + 1, q.b - parameters.dc_resistance_ohms()?));
                entries.push((branch + 1, branch + 1, q.d - one));
            }
            if let Element::MicrostripTee {
                positive,
                model,
                widths_m,
                height_m,
                relative_permittivity,
            } = element
            {
                use num_complex::Complex64 as Z;
                let tee = crate::microstrip_tee::Tee::new(
                    model,
                    *widths_m,
                    *height_m,
                    *relative_permittivity,
                )?;
                let point = tee.at_frequency(frequency_hz)?;
                let branch = self.branch_index_unchecked(index);
                let junction = branch + 3;
                // Subtract the DC short rows already stamped in the real
                // Jacobian. Avoid cancellation in cos(theta) - 1 near DC.
                for (i, &node) in positive.iter().enumerate() {
                    let arm = branch + i;
                    let theta = point.phase_rad[i];
                    let sine = theta.sin();
                    let cos_delta = -2. * (0.5 * theta).sin().powi(2);
                    let z = tee.arms[i].impedance_ohms;
                    let ratio = point.turns_ratio[i];
                    let one_minus_inverse_ratio = (ratio - 1.) / ratio;
                    entries.extend([
                        (arm, node, Z::new(cos_delta, 0.)),
                        (arm, arm, Z::new(0., -z * sine)),
                        (arm, junction, Z::new(one_minus_inverse_ratio, 0.)),
                        (junction, node, Z::new(0., -sine / (z * ratio))),
                        (
                            junction,
                            arm,
                            Z::new(cos_delta / ratio - one_minus_inverse_ratio, 0.),
                        ),
                    ]);
                }
                entries.push((
                    junction,
                    junction,
                    Z::new(0., -point.junction_susceptance_s),
                ));
            }
            if let Some(DistributedParameters {
                positive_b,
                negative_b,
                impedance_ohms: z,
                delay_s,
                attenuation_np,
            }) = element.distributed_parameters()?
            {
                let branch = self.branch_index_unchecked(index);
                let theta = crate::transmission_line::phase(frequency_hz, delay_s)?;
                if let Some(dc) = element.line_dc_factors() {
                    // Full ABCD at gamma*l = alpha + j*theta minus the real DC
                    // rows already in the current Jacobian (A = D for a line).
                    let gamma = num_complex::Complex64::new(attenuation_np, theta);
                    let (a, sinh) = (gamma.cosh(), gamma.sinh());
                    let (b, c) = (sinh * z, sinh / z);
                    for (node, sign) in [(positive_b, 1.), (negative_b, -1.)] {
                        if let Some(i) = node {
                            entries.push((branch, i, (dc.cosh - a) * sign));
                            entries.push((branch + 1, i, (dc.shunt_siemens - c) * sign));
                        }
                    }
                    entries.push((branch, branch + 1, b - dc.series_ohms));
                    entries.push((branch + 1, branch + 1, a - dc.cosh));
                    continue;
                }
                let (sin, cos) = theta.sin_cos();
                for (node, sign) in [(positive_b, 1.), (negative_b, -1.)] {
                    if let Some(i) = node {
                        entries.push((
                            branch,
                            i,
                            num_complex::Complex64::new(sign * (1. - cos), 0.),
                        ));
                        entries.push((
                            branch + 1,
                            i,
                            num_complex::Complex64::new(0., -sign * sin / z),
                        ));
                    }
                }
                entries.push((branch, branch + 1, num_complex::Complex64::new(0., z * sin)));
                entries.push((
                    branch + 1,
                    branch + 1,
                    num_complex::Complex64::new(cos - 1., 0.),
                ));
            }
        }
        Ok(entries)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        if self.has_generic_mosfets() {
            return Err(Error::Unsupported("generic MOS models admit DC and small-signal AC only".into()));
        }
        if self.has_transmission_lines() {
            return Err(Error::Unsupported("distributed lines require frequency-domain analysis; no local-DAE harmonic realization".into()));
        }
        Ok(())
    }
    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.validate()?;
        let mut probes = Vec::new();
        for (index, element) in self.elements.iter().enumerate() {
            if matches!(element, Element::StandardVbic { .. }) {
                let range = self.internal_state_range(index)?;
                probes.push(crate::LinearStateProbe::difference(
                    range.start + 5,
                    range.start,
                ));
            }
        }
        crate::state_probes::validate_probes(&probes, self.dimension())?;
        Ok(probes)
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        if probes.is_empty() {
            return self.current(x, out);
        }
        let prepared = self.probe_prepared(x, probes)?;
        self.evaluate_cached(x, out, false, Some(&prepared))
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        if probes.is_empty() {
            return self.analytic_jacobian(x);
        }
        let prepared = self.probe_prepared(x, probes)?;
        self.jacobian_from_prepared(x, &prepared)
    }
    fn dimension(&self) -> usize {
        self.node_count
            + self
                .elements
                .iter()
                .map(Element::state_count)
                .sum::<usize>()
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
        if reference.len() != self.dimension()
            || state.len() != reference.len()
            || out.len() != state.len()
        {
            return Err(Error::Dimension);
        }
        finite(reference)?;
        finite(state)?;
        out.fill(0.);
        for (index, element) in self.elements.iter().enumerate() {
            match element {
                Element::Vbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let range = self.internal_state_range(index)?;
                    let map = terminals
                        .iter()
                        .copied()
                        .chain(range.map(Some))
                        .collect::<Vec<_>>();
                    let from = map
                        .iter()
                        .map(|i| i.map_or(0., |i| reference[i]))
                        .collect::<Vec<_>>();
                    let to = map
                        .iter()
                        .map(|i| i.map_or(0., |i| state[i]))
                        .collect::<Vec<_>>();
                    let a = parameters.evaluate(&from, *ambient_temperature_k)?;
                    let b = parameters.evaluate(&to, *ambient_temperature_k)?;
                    for (row, target) in map.iter().enumerate() {
                        if let Some(target) = target {
                            let value = if (11..=13).contains(&row) {
                                0.
                            } else {
                                b.charge[row]
                                    - a.charge[row]
                                    - a.charge_jacobian[row]
                                        .iter()
                                        .enumerate()
                                        .map(|(column, c)| c * (to[column] - from[column]))
                                        .sum::<f64>()
                            };
                            out[*target] += value;
                        }
                    }
                }
                Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let range = self.internal_state_range(index)?;
                    let map = terminals
                        .iter()
                        .copied()
                        .chain(range.map(Some))
                        .collect::<Vec<_>>();
                    let from = map
                        .iter()
                        .map(|i| i.map_or(0., |i| reference[i]))
                        .collect::<Vec<_>>();
                    let to = map
                        .iter()
                        .map(|i| i.map_or(0., |i| state[i]))
                        .collect::<Vec<_>>();
                    let a = parameters.evaluate(&from, *ambient_temperature_k)?;
                    let b = parameters.evaluate(&to, *ambient_temperature_k)?;
                    for (row, target) in map.iter().enumerate() {
                        if let Some(target) = target {
                            let value = if (11..=13).contains(&row) {
                                0.
                            } else {
                                b.charge[row]
                                    - a.charge[row]
                                    - a.charge_jacobian[row]
                                        .iter()
                                        .enumerate()
                                        .map(|(column, c)| c * (to[column] - from[column]))
                                        .sum::<f64>()
                            };
                            out[*target] += value;
                        }
                    }
                }
                Element::Bjt {
                    terminals,
                    parameters,
                    temperature_k,
                } => {
                    let from = terminals.map(|i| i.map_or(0., |i| reference[i]));
                    let to = terminals.map(|i| i.map_or(0., |i| state[i]));
                    let a = parameters.evaluate(from, *temperature_k)?;
                    let b = parameters.evaluate(to, *temperature_k)?;
                    let [cbe, cbc] = a.junction_capacitances_f;
                    let jac = [[cbc, -cbc, 0.], [-cbc, cbe + cbc, -cbe], [0., -cbe, cbe]];
                    for (row, target) in terminals.iter().enumerate() {
                        if let Some(target) = target {
                            out[*target] += b.charges_c[row]
                                - a.charges_c[row]
                                - jac[row]
                                    .iter()
                                    .enumerate()
                                    .map(|(column, c)| c * (to[column] - from[column]))
                                    .sum::<f64>();
                        }
                    }
                }
                Element::Diode {
                    saturation_a,
                    ideality,
                    temperature_k,
                    transit_s,
                    admitted_voltage_v,
                    ..
                } => {
                    let (p, n) = element.terminals();
                    let a = p.map_or(0., |i| reference[i]) - n.map_or(0., |i| reference[i]);
                    let b = p.map_or(0., |i| state[i]) - n.map_or(0., |i| state[i]);
                    if !(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&a)
                        || !(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&b)
                    {
                        return Err(Error::Unsupported("diode voltage domain".into()));
                    }
                    let vt = 1.380_649e-23 * temperature_k * ideality / 1.602_176_634e-19;
                    let d = (b - a) / vt;
                    let nonlinear = if d.abs() < 1e-3 {
                        let series = d
                            * d
                            * (0.5 + d * (1. / 6. + d * (1. / 24. + d * (1. / 120. + d / 720.))));
                        (a / vt).exp() * series
                    } else {
                        (b / vt).exp() - (a / vt).exp() * (1. + d)
                    };
                    let value = transit_s * saturation_a * nonlinear;
                    if let Some(p) = p {
                        out[p] += value;
                    }
                    if let Some(n) = n {
                        out[n] -= value;
                    }
                }
                Element::Resistor { .. }
                | Element::Capacitor { .. }
                | Element::Mosfet { .. }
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
                | Element::CubicResistor { .. } => {}
            }
        }
        finite(out)?;
        Ok(true)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        self.validate()?;
        if from.len() != self.dimension() || to.len() != from.len() || out.len() != from.len() {
            return Err(Error::Dimension);
        }
        finite(from)?;
        finite(to)?;
        out.fill(0.);
        // The legacy IHP facade retains its original increment arithmetic.
        let legacy_ihp = self
            .elements
            .iter()
            .any(|e| matches!(e, Element::Vbic { .. }));
        let mut branch = self.node_count;
        for element in &self.elements {
            match element {
                Element::Vbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let a = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| from[i]))
                        .chain(from[branch..branch + INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let b = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| to[i]))
                        .chain(to[branch..branch + INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let delta = parameters.charge_increment(&a, &b, *ambient_temperature_k)?;
                    for (local, node) in terminals.iter().enumerate() {
                        if let Some(node) = node {
                            out[*node] += delta[local];
                        }
                    }
                    for i in 0..INTERNAL_COUNT {
                        out[branch + i] += delta[4 + i];
                    }
                    branch += INTERNAL_COUNT;
                }
                Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let a = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| from[i]))
                        .chain(from[branch..branch + CORE_INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let b = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| to[i]))
                        .chain(to[branch..branch + CORE_INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let delta = parameters.charge_increment(&a, &b, *ambient_temperature_k)?;
                    for (local, node) in terminals.iter().enumerate() {
                        if let Some(node) = node {
                            out[*node] += delta[local];
                        }
                    }
                    for i in 0..CORE_INTERNAL_COUNT {
                        out[branch + i] += delta[4 + i];
                    }
                    branch += CORE_INTERNAL_COUNT;
                }
                Element::Bjt {
                    terminals,
                    parameters,
                    temperature_k,
                } => {
                    let a = parameters
                        .evaluate(terminals.map(|i| i.map_or(0., |i| from[i])), *temperature_k)?;
                    let b = parameters
                        .evaluate(terminals.map(|i| i.map_or(0., |i| to[i])), *temperature_k)?;
                    for (i, node) in terminals.iter().enumerate() {
                        if let Some(node) = node {
                            out[*node] += b.charges_c[i] - a.charges_c[i];
                        }
                    }
                }
                Element::Mosfet { terminals, parameters } => {
                    let delta = terminals.map(|node| node.map_or(0., |i| to[i] - from[i]));
                    for (node, charge) in terminals.iter().zip(parameters.charges(delta)?) {
                        if let Some(node) = node {
                            out[*node] += charge;
                        }
                    }
                }
                Element::Inductor { henries, .. } => {
                    out[branch] += henries * (to[branch] - from[branch]);
                    branch += 1;
                }
                Element::VoltageSource { .. } | Element::Vcvs { .. } | Element::Ccvs { .. } => {
                    branch += 1;
                }
                Element::CurrentSource { .. } | Element::Vccs { .. } | Element::Cccs { .. } => {}
                Element::TransmissionLine { .. }
                | Element::LossyTransmissionLine { .. }
                | Element::MicrostripLine { .. }
                | Element::MicrostripDispersive { .. }
                | Element::MicrostripCorner { .. }
                | Element::MicrostripStep { .. } => {
                    branch += 2;
                }
                Element::MicrostripTee { .. } => branch += 4,
                Element::Capacitor { farads, .. }
                | Element::Diode {
                    junction_farads: farads,
                    ..
                } => {
                    let (p, n) = element.terminals();
                    let difference =
                        p.map_or(0., |i| to[i] - from[i]) - n.map_or(0., |i| to[i] - from[i]);
                    let mut delta = farads * difference;
                    if matches!(element, Element::Capacitor { .. }) && !legacy_ihp {
                        delta = crate::charge_increment::capacitor_delta(
                            *farads,
                            p.map_or(0., |i| from[i]),
                            n.map_or(0., |i| from[i]),
                            p.map_or(0., |i| to[i]),
                            n.map_or(0., |i| to[i]),
                        )?;
                    }
                    if let Element::Diode {
                        saturation_a,
                        ideality,
                        temperature_k,
                        transit_s,
                        admitted_voltage_v,
                        ..
                    } = element
                    {
                        let va = p.map_or(0., |i| from[i]) - n.map_or(0., |i| from[i]);
                        let vb = p.map_or(0., |i| to[i]) - n.map_or(0., |i| to[i]);
                        if !(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&va)
                            || !(admitted_voltage_v[0]..=admitted_voltage_v[1]).contains(&vb)
                        {
                            return Err(Error::Unsupported("diode voltage domain".into()));
                        }
                        let vt = 1.380_649e-23 * temperature_k * ideality / 1.602_176_634e-19;
                        // exp(a)*(exp(b-a)-1) avoids two nearly equal exponentials.
                        let exponent_step = difference / vt;
                        let current_step = if exponent_step.abs() < 0.5 {
                            (va / vt).exp() * exponent_step.exp_m1()
                        } else {
                            (vb / vt).exp() - (va / vt).exp()
                        };
                        delta += transit_s * saturation_a * current_step;
                    }
                    if let Some(p) = p {
                        out[p] += delta;
                    }
                    if let Some(n) = n {
                        out[n] -= delta;
                    }
                }
                Element::Resistor { .. } | Element::CubicResistor { .. } => {}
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
        // Opt in only the audited StandardVbic/passive graph. Inspect the graph
        // before evaluation; legacy IHP and unsupported mixed graphs stay None.
        if !self
            .elements
            .iter()
            .any(|e| matches!(e, Element::StandardVbic { .. }))
            || self.elements.iter().any(|e| {
                matches!(
                    e,
                    Element::Vbic { .. }
                        | Element::Bjt { .. }
                        | Element::Mosfet { .. }
                        | Element::Diode { .. }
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
                )
            })
        {
            // Linear sources are outside the audited witness graph.
            return Ok(None);
        }
        self.validate()?;
        if from.len() != self.dimension() || to.len() != from.len() || out.len() != from.len() {
            return Err(Error::Dimension);
        }
        finite(from)?;
        finite(to)?;
        let mut builder = crate::charge_increment::Builder::new(self.dimension())?;
        let mut branch = self.node_count;
        for element in &self.elements {
            match element {
                Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } => {
                    let a = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| from[i]))
                        .chain(from[branch..branch + CORE_INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let b = terminals
                        .iter()
                        .map(|i| i.map_or(0., |i| to[i]))
                        .chain(to[branch..branch + CORE_INTERNAL_COUNT].iter().copied())
                        .collect::<Vec<_>>();
                    let values =
                        parameters.charge_increment_parts(&a, &b, *ambient_temperature_k)?;
                    for (local, node) in terminals.iter().enumerate() {
                        if let Some(row) = node {
                            builder.stamp(
                                *row,
                                values.from[local],
                                values.to[local],
                                values.delta[local],
                            )?;
                        }
                    }
                    for i in 0..CORE_INTERNAL_COUNT {
                        builder.stamp(
                            branch + i,
                            values.from[4 + i],
                            values.to[4 + i],
                            values.delta[4 + i],
                        )?;
                    }
                    branch += CORE_INTERNAL_COUNT;
                }
                Element::Capacitor {
                    positive: p,
                    negative: n,
                    farads: c,
                } => {
                    let ap = p.map_or(0., |i| from[i]);
                    let an = n.map_or(0., |i| from[i]);
                    let bp = p.map_or(0., |i| to[i]);
                    let bn = n.map_or(0., |i| to[i]);
                    let q0 = c * (ap - an);
                    let q1 = c * (bp - bn);
                    let delta = crate::charge_increment::capacitor_delta(*c, ap, an, bp, bn)?;
                    if let Some(p) = p {
                        builder.stamp(*p, q0, q1, delta)?;
                    }
                    if let Some(n) = n {
                        builder.stamp(*n, -q0, -q1, -delta)?;
                    }
                }
                Element::Inductor { henries, .. } => {
                    builder.stamp(
                        branch,
                        henries * from[branch],
                        henries * to[branch],
                        henries * (to[branch] - from[branch]),
                    )?;
                    branch += 1;
                }
                Element::VoltageSource { .. } => {
                    branch += 1;
                }
                Element::Resistor { .. } | Element::CubicResistor { .. } => {}
                Element::Vbic { .. }
                | Element::Bjt { .. }
                | Element::Mosfet { .. }
                | Element::Diode { .. }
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
                | Element::MicrostripTee { .. } => {
                    return Err(Error::Unsupported("mixed charge witness graph".into()));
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
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        self.validate()?;
        if state.len() != self.dimension() || derivative.len() != state.len() {
            return Err(Error::Dimension);
        }
        finite(state)?;
        finite(derivative)?;
        let mut reports = Vec::new();
        for (index, element) in self.elements.iter().enumerate() {
            if let Element::Vbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                let map: Vec<_> = terminals
                    .iter()
                    .copied()
                    .chain(self.internal_state_range(index)?.map(Some))
                    .collect();
                let x = map
                    .iter()
                    .map(|i| i.map_or(0., |i| state[i]))
                    .collect::<Vec<_>>();
                let dx = map
                    .iter()
                    .map(|i| i.map_or(0., |i| derivative[i]))
                    .collect::<Vec<_>>();
                let e = parameters.evaluate(&x, *ambient_temperature_k)?;
                let total = e.current[0]
                    + e.charge_jacobian[0]
                        .iter()
                        .zip(dx)
                        .map(|(q, dx)| q * dx)
                        .sum::<f64>();
                let limits = parameters.stress(&x, *ambient_temperature_k, Some(total))?;
                reports.push(crate::OperatingLimit {
                    device_id: format!("element:{index}:{}", parameters.identity),
                    within_model_domain: limits.within_model_card_stress,
                    observations: serde_json::to_value(limits).map_err(|_| Error::NonFinite)?,
                });
            }
            if let Element::StandardVbic {
                terminals,
                parameters,
                ambient_temperature_k,
            } = element
            {
                let map: Vec<_> = terminals
                    .iter()
                    .copied()
                    .chain(self.internal_state_range(index)?.map(Some))
                    .collect();
                let x = map
                    .iter()
                    .map(|i| i.map_or(0., |i| state[i]))
                    .collect::<Vec<_>>();
                let dx = map
                    .iter()
                    .map(|i| i.map_or(0., |i| derivative[i]))
                    .collect::<Vec<_>>();
                let e = parameters.evaluate(&x, *ambient_temperature_k)?;
                let total = e.current[0]
                    + e.charge_jacobian[0]
                        .iter()
                        .zip(dx)
                        .map(|(q, dx)| q * dx)
                        .sum::<f64>();
                let limits = parameters.stress(&x, *ambient_temperature_k, Some(total))?;
                reports.push(crate::OperatingLimit {
                    device_id: format!("element:{index}:{}", parameters.identity()?),
                    within_model_domain: limits.within_numerical_region,
                    observations: serde_json::to_value(limits).map_err(|_| Error::NonFinite)?,
                });
            }
        }
        Ok(reports)
    }
    fn admit_frequencies(&self, frequencies_hz: &[f64]) -> Result<()> {
        finite(frequencies_hz)?;
        for element in &self.elements {
            match element {
                Element::TransmissionLine { delay_s, .. }
                | Element::LossyTransmissionLine { delay_s, .. } => {
                    for frequency in frequencies_hz {
                        crate::transmission_line::phase(*frequency, *delay_s)?;
                    }
                }
                Element::MicrostripLine {
                    model,
                    width_m,
                    height_m,
                    length_m,
                    relative_permittivity,
                    ..
                } => {
                    let parameters = crate::transmission_line::quasistatic_microstrip(
                        model,
                        *width_m,
                        *height_m,
                        *length_m,
                        *relative_permittivity,
                    )?;
                    for frequency in frequencies_hz {
                        crate::transmission_line::admit_microstrip_frequency(
                            *frequency,
                            *height_m,
                            &parameters,
                        )?;
                    }
                }
                Element::MicrostripDispersive { parameters, .. } => {
                    for frequency in frequencies_hz {
                        parameters.at_frequency(*frequency)?;
                    }
                }
                Element::MicrostripCorner {
                    model,
                    width_m,
                    height_m,
                    relative_permittivity,
                    ..
                } => {
                    let corner = crate::microstrip_corner::Corner::new(
                        model,
                        *width_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    for frequency in frequencies_hz {
                        corner.admit_frequency(*frequency)?;
                    }
                }
                Element::MicrostripStep {
                    model,
                    width_a_m,
                    width_b_m,
                    height_m,
                    relative_permittivity,
                    ..
                } => {
                    let step = crate::microstrip_step::Step::new(
                        model,
                        *width_a_m,
                        *width_b_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    for frequency in frequencies_hz {
                        step.admit_frequency(*frequency)?;
                    }
                }
                Element::MicrostripTee {
                    model,
                    widths_m,
                    height_m,
                    relative_permittivity,
                    ..
                } => {
                    let tee = crate::microstrip_tee::Tee::new(
                        model,
                        *widths_m,
                        *height_m,
                        *relative_permittivity,
                    )?;
                    for &frequency in frequencies_hz {
                        tee.at_frequency(frequency)?;
                    }
                }
                _ => {}
            }
            if let Element::StandardVbic { parameters, .. } = element {
                parameters.admit_frequencies(frequencies_hz)?;
            }
        }
        Ok(())
    }
    fn admit_time_domain(&self) -> Result<()> {
        if self.has_transmission_lines() {
            return Err(Error::Unsupported(
                "distributed-line model has no local time-domain realization".into(),
            ));
        }
        if self
            .elements
            .iter()
            .any(|e| matches!(e, Element::StandardVbic { .. }))
        {
            return Err(Error::Unsupported("frequency-limited standard VBIC package requires explicit spectral admission, not unrestricted transient".into()));
        }
        Ok(())
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.admit_harmonic_balance()?;
        context.validate()?;
        self.validate()?;
        let mut contracts = Vec::new();
        for element in &self.elements {
            if let Element::StandardVbic { parameters, .. } = element
                && let Some(admitted) = parameters.admit_periodic_reference(context)?
            {
                contracts.extend(admitted.model_contracts);
            }
        }
        if contracts.is_empty() {
            self.admit_time_domain()?;
            if context.physical_spectral.is_some() {
                Ok(Some(crate::PeriodicReferenceAdmission::finite(
                    context,
                    vec![crate::PeriodicModelContract {
                        model_identity: "full-unrestricted-lumped-MNA-topology-and-parameters"
                            .into(),
                        thermal_profile: "per-element-bound".into(),
                        numerical_region: serde_json::json!({"scope":"mathematical lumped model binding; supplies no finite physical model-band certificate"}),
                        maximum_admitted_frequency_hz: f64::MAX,
                        parameter_binding: Some(
                            serde_json::to_value(self).map_err(|_| Error::NonFinite)?,
                        ),
                    }],
                )?))
            } else {
                Ok(None)
            }
        } else {
            if context.physical_spectral.is_some() {
                let maximum = contracts
                    .iter()
                    .map(|c| c.maximum_admitted_frequency_hz)
                    .fold(f64::INFINITY, f64::min);
                contracts.push(crate::PeriodicModelContract{model_identity:"full-lumped-MNA-topology-and-parameters".into(),thermal_profile:"per-element-bound".into(),numerical_region:serde_json::json!({"scope":"exact model binding; no broader physical band"}),maximum_admitted_frequency_hz:maximum,parameter_binding:Some(serde_json::to_value(self).map_err(|_|Error::NonFinite)?)});
            }
            Ok(Some(crate::PeriodicReferenceAdmission::finite(
                context, contracts,
            )?))
        }
    }
    fn admit_envelope(&self) -> Result<()> {
        self.admit_time_domain()
    }
    fn admit_envelope_band(&self, carriers_hz: &[f64], offsets_hz: &[f64]) -> Result<()> {
        self.admit_harmonic_balance()?;
        finite(carriers_hz)?;
        finite(offsets_hz)?;
        if carriers_hz.is_empty() || offsets_hz.is_empty() {
            return Err(Error::InvalidInput(
                "explicit carrier and envelope bands required".into(),
            ));
        }
        if carriers_hz
            .len()
            .checked_mul(offsets_hz.len())
            .and_then(|n| n.checked_mul(2))
            .is_none_or(|n| n > 65536)
        {
            return Err(Error::Budget);
        }
        for carrier in carriers_hz {
            for offset in offsets_hz {
                self.admit_frequencies(&[carrier + offset, carrier - offset])?;
            }
        }
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        self.validate()?;
        if x.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(x)?;
        // Admission follows the actual q/f model, including device stress and
        // nonfinite refusal; derivatives never extend its physical domain.
        // Reuse this exact point's complete device evaluation for both fresh
        // q/f probes and derivative scatter. No state/session cache is retained.
        let prepared = self
            .elements
            .iter()
            .enumerate()
            .map(|(index, element)| {
                if let Element::Vbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } = element
                {
                    let range = self.internal_state_range(index)?;
                    Ok(Some(parameters.evaluate_slices(
                        terminals.map(|i| i.map_or(0., |i| x[i])),
                        &x[range],
                        *ambient_temperature_k,
                    )?))
                } else if let Element::StandardVbic {
                    terminals,
                    parameters,
                    ambient_temperature_k,
                } = element
                {
                    let range = self.internal_state_range(index)?;
                    Ok(Some(parameters.evaluate_slices(
                        terminals.map(|i| i.map_or(0., |i| x[i])),
                        &x[range],
                        *ambient_temperature_k,
                    )?))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        self.jacobian_from_prepared(x, &prepared)
    }
}
fn pair_stamp(
    entries: &mut Vec<(usize, usize, f64)>,
    p: Option<usize>,
    n: Option<usize>,
    value: f64,
) {
    for (row, a) in [(p, 1.), (n, -1.)] {
        for (col, b) in [(p, 1.), (n, -1.)] {
            if let (Some(r), Some(c)) = (row, col) {
                entries.push((r, c, a * b * value));
            }
        }
    }
}

/// Nondimensionalizes mixed voltage/current states and equation residuals;
/// each caller records positive physical state and equation scales explicitly.
pub struct ScaledModel<M> {
    pub model: M,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
}
impl<M: DaeModel> ScaledModel<M> {
    pub fn validate(&self) -> Result<()> {
        let n = self.model.dimension();
        if self.state_scales.len() != n || self.equation_scales.len() != n {
            return Err(Error::Dimension);
        }
        if self
            .state_scales
            .iter()
            .chain(&self.equation_scales)
            .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err(Error::InvalidInput("positive physical scales".into()));
        }
        Ok(())
    }
    fn evaluate(&self, x: &[f64], out: &mut [f64], charge: bool) -> Result<()> {
        self.validate()?;
        if x.len() != self.dimension() || out.len() != x.len() {
            return Err(Error::Dimension);
        }
        let physical: Vec<_> = x
            .iter()
            .zip(&self.state_scales)
            .map(|(v, s)| v * s)
            .collect();
        finite(&physical)?;
        if charge {
            self.model.charge(&physical, out)?;
        } else {
            self.model.current(&physical, out)?;
        }
        for (v, s) in out.iter_mut().zip(&self.equation_scales) {
            *v /= s;
        }
        finite(out)
    }
    pub fn scale_source(&self, physical: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if physical.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(physical)?;
        let result: Vec<_> = physical
            .iter()
            .zip(&self.equation_scales)
            .map(|(v, s)| v / s)
            .collect();
        finite(&result)?;
        Ok(result)
    }
    pub fn physical_state(&self, scaled: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if scaled.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        finite(scaled)?;
        let result: Vec<_> = scaled
            .iter()
            .zip(&self.state_scales)
            .map(|(v, s)| v * s)
            .collect();
        finite(&result)?;
        Ok(result)
    }
}
impl<M: DaeModel> DaeModel for ScaledModel<M> {
    fn frequency_jacobian_correction(
        &self,
        frequency_hz: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.validate()?;
        let mut entries = self.model.frequency_jacobian_correction(frequency_hz)?;
        for (r, c, value) in &mut entries {
            if *r >= self.dimension() || *c >= self.dimension() {
                return Err(Error::Dimension);
            }
            *value *= self.state_scales[*c] / self.equation_scales[*r];
        }
        Ok(entries)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.model.admit_harmonic_balance()
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        self.validate()?;
        if out.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        let witness = self.model.charge_increment_with_witness(
            &self.physical_state(from)?,
            &self.physical_state(to)?,
            out,
        )?;
        match witness {
            None => Ok(None),
            Some(w) => {
                let w = w.scaled(&self.equation_scales)?;
                w.write_delta(out)?;
                Ok(Some(w))
            }
        }
    }
    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.validate()?;
        let mut probes = self.model.linear_state_probes()?;
        crate::state_probes::validate_probes(&probes, self.dimension())?;
        for probe in &mut probes {
            for term in [&mut probe.positive, &mut probe.negative]
                .into_iter()
                .flatten()
            {
                term.factor *= self.state_scales[term.state];
            }
        }
        crate::state_probes::validate_probes(&probes, self.dimension())?;
        Ok(probes)
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        if probes.is_empty() {
            return self.current(x, out);
        }
        if out.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        self.model
            .current_with_probes(&self.physical_state(x)?, probes, out)?;
        for (value, scale) in out.iter_mut().zip(&self.equation_scales) {
            *value /= scale;
        }
        finite(out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        if probes.is_empty() {
            return self.analytic_jacobian(x);
        }
        let physical = self.physical_state(x)?;
        let Some(mut entries) = self
            .model
            .analytic_jacobian_with_probes(&physical, probes)?
        else {
            return Ok(None);
        };
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != self.dimension() {
            return Err(Error::Dimension);
        }
        for (r, c, v) in entries.charge.iter_mut().chain(&mut entries.current) {
            *v = (*v * self.state_scales[*c]) / self.equation_scales[*r];
        }
        crate::derivatives::validate_entries(&entries)?;
        Ok(Some(entries))
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
        self.model.admit_frequencies(frequencies)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.model.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        let mut admitted = self.model.admit_periodic_reference(context)?;
        if context.physical_spectral.is_some()
            && let Some(a) = admitted.as_mut()
        {
            let maximum = a
                .model_contracts
                .iter()
                .map(|c| c.maximum_admitted_frequency_hz)
                .fold(f64::INFINITY, f64::min);
            a.model_contracts.push(crate::PeriodicModelContract{model_identity:"exact-normalized-DAE-coordinate-scales".into(),thermal_profile:"forwarded".into(),numerical_region:serde_json::json!({"scope":"coordinate binding"}),maximum_admitted_frequency_hz:maximum,parameter_binding:Some(serde_json::json!({"state_scales":self.state_scales,"equation_scales":self.equation_scales}))});
        }
        Ok(admitted)
    }
    fn admit_envelope(&self) -> Result<()> {
        self.model.admit_envelope()
    }
    fn admit_envelope_band(&self, carriers: &[f64], offsets: &[f64]) -> Result<()> {
        self.model.admit_envelope_band(carriers, offsets)
    }
    fn operating_limits(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<crate::OperatingLimit>> {
        self.model.operating_limits(
            &self.physical_state(state)?,
            &self.physical_state(derivative)?,
        )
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
        if out.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        let supported = self.model.nonlinear_charge_remainder(
            &self.physical_state(reference)?,
            &self.physical_state(state)?,
            out,
        )?;
        if supported {
            for (value, scale) in out.iter_mut().zip(&self.equation_scales) {
                *value /= scale;
            }
            finite(out)?;
        }
        Ok(supported)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != self.dimension() {
            return Err(Error::Dimension);
        }
        self.model
            .charge_increment(&self.physical_state(from)?, &self.physical_state(to)?, out)?;
        for (value, scale) in out.iter_mut().zip(&self.equation_scales) {
            *value /= scale;
        }
        finite(out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.evaluate(x, out, false)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        let physical = self.physical_state(x)?;
        let Some(mut entries) = self.model.analytic_jacobian(&physical)? else {
            return Ok(None);
        };
        crate::derivatives::validate_entries(&entries)?;
        if entries.dimension != self.dimension() {
            return Err(Error::Dimension);
        }
        for (r, c, v) in entries.charge.iter_mut().chain(&mut entries.current) {
            *v = (*v * self.state_scales[*c]) / self.equation_scales[*r];
        }
        crate::derivatives::validate_entries(&entries)?;
        Ok(Some(entries))
    }
}
