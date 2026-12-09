//! Explicit packaged common-emitter circuit, with no IHP numerical defaults.
//! The Norton characterization and voltage-source readback forms are distinct
//! typed circuits. Source/load resistances occur exactly once in either form.
use super::*;
use crate::{
    DaeModel,
    characterization::{self, Branch, Port, Supply, Termination},
    hb, job,
    linear::LinearBackend,
    network::{Element, Network, StateEmbedding},
    numerics::NewtonOptions,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum EmitterConnection {
    Grounded,
    Resistor { ohms: f64 },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BiasChoke {
    pub henries: f64,
    pub winding_ohms: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ThermalEquationScale {
    IsothermalConstraint { kelvin: f64 },
    SelfHeatingPower { watts: f64 },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmplifierScales {
    pub voltage_state_v: f64,
    pub branch_current_a: f64,
    pub excess_phase_current_equivalent_a: f64,
    pub temperature_rise_k: f64,
    pub electrical_equation_a: f64,
    pub voltage_equation_v: f64,
    pub thermal_equation: ThermalEquationScale,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bfq790AmplifierRecipe {
    #[serde(
        default,
        skip_serializing_if = "Bfq790CompatibilityProfile::is_literal"
    )]
    pub compatibility_profile: Bfq790CompatibilityProfile,
    pub thermal_profile: ThermalProfile,
    pub numerical_region: ProspectiveNumericalRegion,
    pub ambient_temperature_k: f64,
    pub vcc_v: f64,
    pub vbb_v: f64,
    pub emitter: EmitterConnection,
    pub base_bias_choke: BiasChoke,
    pub collector_bias_choke: BiasChoke,
    pub input_coupling_farads: f64,
    pub output_coupling_farads: f64,
    pub source_ohms: f64,
    pub load_ohms: f64,
    pub scales: AmplifierScales,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignedCurrentState {
    pub state: usize,
    pub factor: f64,
    pub unit: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackageBinding {
    pub formal_cbe_to_physical_pins: [u16; 3],
    pub package_nodes: std::collections::BTreeMap<u16, Option<usize>>,
    pub external_cbe_current_into_package: [SignedCurrentState; 3],
    pub device_element: usize,
    pub core_internal_range: [usize; 2],
    pub thermal_state: usize,
    pub branch_names: Vec<String>,
    pub current_scope: String,
}
impl PackageBinding {
    fn remap(&self, e: &StateEmbedding) -> Result<Self> {
        let mut b = self.clone();
        for current in &mut b.external_cbe_current_into_package {
            current.state = e.map_state(current.state)?;
        }
        b.core_internal_range = [
            e.map_state(b.core_internal_range[0])?,
            e.map_state(b.core_internal_range[1] - 1)? + 1,
        ];
        b.thermal_state = e.map_state(b.thermal_state)?;
        Ok(b)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bfq790Amplifier {
    pub recipe: Bfq790AmplifierRecipe,
    pub network: Network,
    pub dc_source: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub source_port: Port,
    pub load_port: Port,
    pub supplies: Vec<Supply>,
    pub package: PackageBinding,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bfq790VoltageForm {
    pub recipe: Bfq790AmplifierRecipe,
    pub network: Network,
    pub dc_source: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub package: PackageBinding,
    pub rf_source_equation: usize,
    pub rf_source_voltage_node: usize,
    pub input_port: Port,
    pub output_port: Port,
    pub source_ohms: f64,
    pub load_ohms: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefinedVoltageDrive {
    pub lattice: hb::Lattice,
    pub physical_source_peak_v: f64,
    pub phase_rad: f64,
    pub options: hb::AcceleratedOptions,
    pub aft_tolerance: f64,
    pub harmonic_tolerance: f64,
    pub higher_orders: Option<Vec<usize>>,
    pub observations: Vec<job::HarmonicObservation>,
}
fn positive(values: &[f64]) -> Result<()> {
    finite(values)?;
    if values.iter().any(|v| *v <= 0.) {
        return Err(Error::InvalidInput(
            "explicit positive physical component or scale".into(),
        ));
    }
    Ok(())
}
impl Bfq790AmplifierRecipe {
    pub fn build(&self) -> Result<Bfq790Amplifier> {
        self.numerical_region.validate()?;
        finite(&[self.ambient_temperature_k, self.vcc_v, self.vbb_v])?;
        if !(173.15..=573.15).contains(&self.ambient_temperature_k)
            || !(self.numerical_region.junction_temperature_k[0]
                ..=self.numerical_region.junction_temperature_k[1])
                .contains(&self.ambient_temperature_k)
        {
            return Err(Error::InvalidInput(
                "ambient outside mathematical or declared numerical region".into(),
            ));
        }
        positive(&[
            self.input_coupling_farads,
            self.output_coupling_farads,
            self.source_ohms,
            self.load_ohms,
            self.base_bias_choke.henries,
            self.collector_bias_choke.henries,
            self.scales.voltage_state_v,
            self.scales.branch_current_a,
            self.scales.excess_phase_current_equivalent_a,
            self.scales.temperature_rise_k,
            self.scales.electrical_equation_a,
            self.scales.voltage_equation_v,
        ])?;
        for choke in [&self.base_bias_choke, &self.collector_bias_choke] {
            if !choke.winding_ohms.is_finite() || choke.winding_ohms < 0. {
                return Err(Error::InvalidInput(
                    "explicit nonnegative bias winding resistance".into(),
                ));
            }
        }
        let thermal_scale = match (&self.scales.thermal_equation, self.thermal_profile) {
            (ThermalEquationScale::IsothermalConstraint { kelvin }, ThermalProfile::Isothermal) => {
                *kelvin
            }
            (
                ThermalEquationScale::SelfHeatingPower { watts },
                ThermalProfile::SelfHeatingCard2015,
            ) => *watts,
            _ => {
                return Err(Error::InvalidInput(
                    "thermal equation scale unit/profile mismatch".into(),
                ));
            }
        };
        positive(&[thermal_scale])?;
        let grounded = matches!(self.emitter, EmitterConnection::Grounded);
        if let EmitterConnection::Resistor { ohms } = self.emitter {
            positive(&[ohms])?;
        }
        let mut parameters = self.compatibility_profile.parameters(self.thermal_profile);
        parameters.numerical_region = Some(self.numerical_region.clone());
        parameters.validate()?;
        if self.thermal_profile == ThermalProfile::SelfHeatingCard2015
            && self.ambient_temperature_k != 298.15
        {
            return Err(Error::Unsupported(
                "registered SH reference currently requires25C ambient".into(),
            ));
        }
        let raw = Bfq790Package::historical_2015();
        let package_network = raw.network(parameters, self.ambient_temperature_k, grounded)?;
        let names: Vec<_> = raw
            .native_node_names
            .iter()
            .copied()
            .filter(|n| !grounded || *n != 3)
            .collect();
        let node = |n: u16| names.iter().position(|v| *v == n);
        let old_nodes = package_network.node_count;
        let (mut network, _) = package_network.with_added_nodes(4)?;
        let rf_in = old_nodes;
        let rf_out = old_nodes + 1;
        let vcc = old_nodes + 2;
        let vbb = old_nodes + 3;
        network.elements.extend([
            Element::Capacitor {
                positive: Some(rf_in),
                negative: node(2),
                farads: self.input_coupling_farads,
            },
            Element::Capacitor {
                positive: node(1),
                negative: Some(rf_out),
                farads: self.output_coupling_farads,
            },
            Element::Inductor {
                positive: Some(vbb),
                negative: node(2),
                henries: self.base_bias_choke.henries,
                series_ohms: self.base_bias_choke.winding_ohms,
            },
            Element::Inductor {
                positive: Some(vcc),
                negative: node(1),
                henries: self.collector_bias_choke.henries,
                series_ohms: self.collector_bias_choke.winding_ohms,
            },
            Element::VoltageSource {
                positive: Some(vcc),
                negative: None,
            },
            Element::VoltageSource {
                positive: Some(vbb),
                negative: None,
            },
        ]);
        if let EmitterConnection::Resistor { ohms } = self.emitter {
            network.elements.push(Element::Resistor {
                positive: node(3),
                negative: None,
                ohms,
            });
        }
        network.validate()?;
        let n = network.dimension();
        let internal = network.internal_state_range(13)?;
        let vcc_eq = network.branch_equation(18)?;
        let vbb_eq = network.branch_equation(19)?;
        let mut dc_source = vec![0.; n];
        dc_source[vcc_eq] = self.vcc_v;
        dc_source[vbb_eq] = self.vbb_v;
        let mut seed = vec![0.; network.node_count];
        for name in [1, 10, 11] {
            seed[node(name).unwrap()] = self.vcc_v;
        }
        for name in [2, 20, 22, 222] {
            seed[node(name).unwrap()] = self.vbb_v;
        }
        seed[vcc] = self.vcc_v;
        seed[vbb] = self.vbb_v;
        let initial_state = network.initial_state(&seed)?;
        let mut state_scales = vec![self.scales.voltage_state_v; n];
        let mut equation_scales = vec![self.scales.electrical_equation_a; n];
        for (i, element) in network.elements.iter().enumerate() {
            if matches!(
                element,
                Element::Inductor { .. } | Element::VoltageSource { .. }
            ) {
                let range = network.internal_state_range(i)?;
                for j in range {
                    state_scales[j] = self.scales.branch_current_a;
                    equation_scales[j] = self.scales.voltage_equation_v;
                }
            }
        }
        state_scales[internal.start + 7] = self.scales.excess_phase_current_equivalent_a;
        state_scales[internal.start + 8] = self.scales.excess_phase_current_equivalent_a;
        state_scales[internal.start + 9] = self.scales.temperature_rise_k;
        equation_scales[internal.start + 9] = thermal_scale;
        let lead = |i| SignedCurrentState {
            state: network
                .internal_state_range(i)
                .expect("fixed package inductor")
                .start,
            factor: -1.,
            unit: "A into external package terminal".into(),
        };
        let mut branch_names = raw
            .parts
            .iter()
            .map(|p| match p {
                PackagePart::Resistor { name, .. }
                | PackagePart::Capacitor { name, .. }
                | PackagePart::Inductor { name, .. } => name.clone(),
            })
            .collect::<Vec<_>>();
        branch_names
            .extend(["Q1", "Cin", "Cout", "LbiasB", "LbiasC", "VCC", "VBB"].map(str::to_string));
        if !grounded {
            branch_names.push("RExt".into());
        }
        let binding=PackageBinding{formal_cbe_to_physical_pins:[3,1,2],package_nodes:raw.native_node_names.iter().map(|v|(*v,node(*v))).collect(),external_cbe_current_into_package:[lead(3),lead(2),lead(1)],device_element:13,core_internal_range:[internal.start,internal.end],thermal_state:internal.start+9,branch_names,current_scope:"external SOT89 C/B/E package currents from actual lead-inductor states; distinct from core four-terminal current".into()};
        Ok(Bfq790Amplifier {
            recipe: self.clone(),
            network,
            dc_source,
            initial_state,
            state_scales,
            equation_scales,
            source_port: Port {
                positive: rf_in,
                negative: None,
            },
            load_port: Port {
                positive: rf_out,
                negative: None,
            },
            supplies: vec![
                Supply {
                    voltage: Port {
                        positive: vcc,
                        negative: None,
                    },
                    branch_current_state: vcc_eq,
                    current_into_positive_factor: 1.,
                },
                Supply {
                    voltage: Port {
                        positive: vbb,
                        negative: None,
                    },
                    branch_current_state: vbb_eq,
                    current_into_positive_factor: 1.,
                },
            ],
            package: binding,
        })
    }
}
impl Bfq790Amplifier {
    /// Structural output directions, not a claim of rank at every bias. The
    /// constrained integrator must still check the actual fresh charge matrix.
    pub fn symbolic_charge_directions(&self) -> Result<Vec<Vec<f64>>> {
        self.validate()?;
        charge_directions(&self.network, &self.package)
    }
    pub fn validate(&self) -> Result<()> {
        let expected = self.recipe.build()?;
        if serde_json::to_value(self).map_err(|_| Error::NonFinite)?
            != serde_json::to_value(expected).map_err(|_| Error::NonFinite)?
        {
            return Err(Error::InvalidInput(
                "mutated amplifier recipe/topology/binding".into(),
            ));
        }
        Ok(())
    }
    pub fn power_job(
        &self,
        lattice: hb::Lattice,
        tones: Vec<characterization::Tone>,
        input_per_tone_dbm: Vec<f64>,
        controls: characterization::Controls,
    ) -> Result<job::Request> {
        self.validate()?;
        if !controls.require_model_limits {
            return Err(Error::InvalidInput(
                "BFQ790 factory characterization requires named model limits".into(),
            ));
        }
        let request = characterization::Request {
            lattice,
            dc_source: self.dc_source.clone(),
            initial_state: self.initial_state.clone(),
            state_scales: self.state_scales.clone(),
            equation_scales: self.equation_scales.clone(),
            termination_current_scale_a: self.recipe.scales.branch_current_a,
            termination_voltage_scale_v: self.recipe.scales.voltage_state_v,
            supplies: self.supplies.clone(),
            tones,
            input_per_tone_dbm,
            terminations: vec![characterization::TerminationCase {
                id: "explicit source/load recipe".into(),
                source: Termination {
                    port: self.source_port.clone(),
                    branches: vec![Branch::Resistor {
                        ohms: self.recipe.source_ohms,
                    }],
                },
                load: Termination {
                    port: self.load_port.clone(),
                    branches: vec![Branch::Resistor {
                        ohms: self.recipe.load_ohms,
                    }],
                },
            }],
            controls,
        };
        Ok(job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network: self.network.clone(),
            state_scales: self.state_scales.clone(),
            equation_scales: self.equation_scales.clone(),
            em: None,
            analysis: job::Analysis::PowerCharacterization { request },
        })
    }
    /// Thevenin voltage-source form of the same finite physical topology.
    pub fn voltage_form(&self) -> Result<Bfq790VoltageForm> {
        self.validate()?;
        let (mut network, embedding) = self.network.with_added_nodes(1)?;
        let source_node = self.network.node_count;
        network.elements.extend([
            Element::Resistor {
                positive: Some(source_node),
                negative: Some(self.source_port.positive),
                ohms: self.recipe.source_ohms,
            },
            Element::Resistor {
                positive: Some(self.load_port.positive),
                negative: None,
                ohms: self.recipe.load_ohms,
            },
            Element::VoltageSource {
                positive: Some(source_node),
                negative: None,
            },
        ]);
        network.validate()?;
        let rf_eq = network.branch_equation(network.elements.len() - 1)?;
        let mut dc_source = embedding.extend(&self.dc_source, &[0.])?;
        dc_source.push(0.);
        let mut initial_state = embedding.extend(&self.initial_state, &[0.])?;
        initial_state.push(0.);
        let mut state_scales =
            embedding.extend(&self.state_scales, &[self.recipe.scales.voltage_state_v])?;
        state_scales.push(self.recipe.scales.branch_current_a);
        let mut equation_scales = embedding.extend(
            &self.equation_scales,
            &[self.recipe.scales.electrical_equation_a],
        )?;
        equation_scales.push(self.recipe.scales.voltage_equation_v);
        let mut package = self.package.remap(&embedding)?;
        package
            .branch_names
            .extend(["Rsource", "Rload", "Vrf"].map(str::to_string));
        Ok(Bfq790VoltageForm {
            recipe: self.recipe.clone(),
            network,
            dc_source,
            initial_state,
            state_scales,
            equation_scales,
            package,
            rf_source_equation: rf_eq,
            rf_source_voltage_node: source_node,
            input_port: self.source_port.clone(),
            output_port: self.load_port.clone(),
            source_ohms: self.recipe.source_ohms,
            load_ohms: self.recipe.load_ohms,
        })
    }
}
impl Bfq790VoltageForm {
    pub fn symbolic_charge_directions(&self) -> Result<Vec<Vec<f64>>> {
        self.validate()?;
        charge_directions(&self.network, &self.package)
    }
    pub fn validate(&self) -> Result<()> {
        let expected = self.recipe.build()?.voltage_form()?;
        if serde_json::to_value(self).map_err(|_| Error::NonFinite)?
            != serde_json::to_value(expected).map_err(|_| Error::NonFinite)?
        {
            return Err(Error::InvalidInput(
                "mutated voltage-form recipe/topology/binding".into(),
            ));
        }
        Ok(())
    }
    fn job(&self, analysis: job::Analysis) -> Result<job::Request> {
        self.validate()?;
        Ok(job::Request {
            schema: "metaclaw.circuit-request/1".into(),
            require_operating_limits: false,
            network: self.network.clone(),
            state_scales: self.state_scales.clone(),
            equation_scales: self.equation_scales.clone(),
            em: None,
            analysis,
        })
    }
    pub fn dc_job(&self, options: NewtonOptions, backend: LinearBackend) -> Result<job::Request> {
        self.job(job::Analysis::Dc {
            maximum_states: 128,
            source: self.dc_source.clone(),
            initial: self.initial_state.clone(),
            backend,
            options,
        })
    }
    pub fn ac_job(
        &self,
        frequencies_hz: Vec<f64>,
        physical_source_peak: hb::Fourier,
        options: NewtonOptions,
        backend: LinearBackend,
    ) -> Result<job::Request> {
        self.network.admit_frequencies(&frequencies_hz)?;
        finite(&[physical_source_peak.re, physical_source_peak.im])?;
        let mut excitation = vec![hb::Fourier::default(); self.network.dimension()];
        excitation[self.rf_source_equation] = physical_source_peak;
        self.job(job::Analysis::Ac {
            maximum_states: 128,
            dc_source: self.dc_source.clone(),
            initial: self.initial_state.clone(),
            frequencies_hz,
            excitation,
            backend,
            options,
        })
    }
    pub fn refined_hb_job(&self, drive: RefinedVoltageDrive) -> Result<job::Request> {
        finite(&[drive.physical_source_peak_v, drive.phase_rad])?;
        if drive.physical_source_peak_v < 0. || drive.lattice.orders.len() != 1 {
            return Err(Error::InvalidInput(
                "single-tone nonnegative physical source peak".into(),
            ));
        }
        self.network.admit_frequencies(
            &drive
                .lattice
                .frequencies_accelerated(&drive.options.limits)?,
        )?;
        let mut source = self
            .dc_source
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(equation, v)| job::Coefficient {
                equation,
                mode: vec![0],
                re: *v,
                im: 0.,
            })
            .collect::<Vec<_>>();
        source.push(job::Coefficient {
            equation: self.rf_source_equation,
            mode: vec![1],
            re: 0.5 * drive.physical_source_peak_v * drive.phase_rad.cos(),
            im: 0.5 * drive.physical_source_peak_v * drive.phase_rad.sin(),
        });
        self.job(job::Analysis::HbRefined {
            lattice: drive.lattice,
            source,
            initial_physical_state: self.initial_state.clone(),
            initial_fourier_guess: None,
            options: drive.options,
            aft_tolerance: drive.aft_tolerance,
            harmonic_tolerance: drive.harmonic_tolerance,
            refinement_ladder: None,
            higher_orders: drive.higher_orders,
            require_model_limits: true,
            observations: drive.observations,
        })
    }
    pub fn branch_power_readback(
        &self,
        state: &[f64],
        derivative: &[f64],
    ) -> Result<Vec<BranchPowerReadback>> {
        self.validate()?;
        branch_power(&self.network, &self.package.branch_names, state, derivative)
    }
    pub fn package_terminal_currents_a(&self, state: &[f64]) -> Result<[f64; 3]> {
        self.validate()?;
        if state.len() != self.network.dimension() {
            return Err(Error::Dimension);
        }
        finite(state)?;
        Ok(self
            .package
            .external_cbe_current_into_package
            .clone()
            .map(|c| c.factor * state[c.state]))
    }
    pub fn noise_model(
        &self,
        passive_temperature_k: f64,
        convention: crate::devices::bjt::BjtThermalConvention,
    ) -> Result<crate::periodic::NetworkNoise<'_>> {
        self.validate()?;
        crate::periodic::NetworkNoise::with_thermal_convention_and_channel_limit(
            &self.network,
            passive_temperature_k,
            convention,
            128,
        )
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BranchPowerReadback {
    pub name: String,
    pub voltage_v: f64,
    pub current_into_positive_a: f64,
    pub absorbed_power_w: f64,
    pub stored_energy_j: Option<f64>,
}
fn branch_power(
    network: &Network,
    names: &[String],
    state: &[f64],
    derivative: &[f64],
) -> Result<Vec<BranchPowerReadback>> {
    if names.len() != network.elements.len()
        || state.len() != network.dimension()
        || derivative.len() != state.len()
    {
        return Err(Error::Dimension);
    }
    finite(state)?;
    finite(derivative)?;
    let mut out = Vec::new();
    for (index, element) in network.elements.iter().enumerate() {
        let (p, n) = match element {
            Element::Resistor {
                positive, negative, ..
            }
            | Element::Capacitor {
                positive, negative, ..
            }
            | Element::Inductor {
                positive, negative, ..
            }
            | Element::VoltageSource { positive, negative } => (*positive, *negative),
            _ => continue,
        };
        let v = p.map_or(0., |i| state[i]) - n.map_or(0., |i| state[i]);
        let dv = p.map_or(0., |i| derivative[i]) - n.map_or(0., |i| derivative[i]);
        let (current, energy) = match element {
            Element::Resistor { ohms, .. } => (v / ohms, None),
            Element::Capacitor { farads, .. } => (farads * dv, Some(0.5 * farads * v * v)),
            Element::Inductor { henries, .. } => {
                let i = state[network.internal_state_range(index)?.start];
                (i, Some(0.5 * henries * i * i))
            }
            Element::VoltageSource { .. } => {
                (state[network.internal_state_range(index)?.start], None)
            }
            _ => unreachable!(),
        };
        finite(&[v, current, v * current])?;
        if let Some(energy) = energy {
            finite(&[energy])?;
        }
        out.push(BranchPowerReadback {
            name: names[index].clone(),
            voltage_v: v,
            current_into_positive_a: current,
            absorbed_power_w: v * current,
            stored_energy_j: energy,
        });
    }
    Ok(out)
}
fn charge_directions(network: &Network, binding: &PackageBinding) -> Result<Vec<Vec<f64>>> {
    let n = network.dimension();
    let mut parent = (0..=n).collect::<Vec<_>>();
    let mut out = Vec::new();
    fn root(parent: &[usize], mut i: usize) -> usize {
        while parent[i] != i {
            i = parent[i];
        }
        i
    }
    let mut add = |a: Option<usize>, b: Option<usize>| {
        let ra = root(&parent, a.unwrap_or(n));
        let rb = root(&parent, b.unwrap_or(n));
        if ra != rb {
            parent[ra] = rb;
            let mut v = vec![0.; n];
            if let Some(a) = a {
                v[a] = 1.;
            }
            if let Some(b) = b {
                v[b] -= 1.;
            }
            out.push(v);
        }
    };
    for element in &network.elements {
        if let Element::Capacitor {
            positive, negative, ..
        } = element
        {
            add(*positive, *negative);
        }
    }
    let Element::StandardVbic { terminals, .. } = &network.elements[binding.device_element] else {
        return Err(Error::Dimension);
    };
    let k = binding.core_internal_range[0];
    for (a, b) in [
        (Some(k + 3), Some(k + 4)),
        (Some(k + 3), Some(k + 1)),
        (Some(k + 3), Some(k)),
        (Some(k + 2), Some(k + 5)),
        (Some(k + 6), Some(k + 5)),
        (terminals[1], terminals[2]),
        (terminals[1], terminals[0]),
    ] {
        add(a, b);
    }
    for (i, element) in network.elements.iter().enumerate() {
        if matches!(element, Element::Inductor { .. }) {
            let mut v = vec![0.; n];
            v[network.internal_state_range(i)?.start] = 1.;
            out.push(v);
        }
    }
    for j in [k + 7, k + 8] {
        let mut v = vec![0.; n];
        v[j] = 1.;
        out.push(v);
    }
    let Element::StandardVbic { parameters, .. } = &network.elements[binding.device_element] else {
        return Err(Error::Dimension);
    };
    if parameters.thermal_profile == ThermalProfile::SelfHeatingCard2015
        && parameters
            .parameter_audit()?
            .iter()
            .any(|p| p.name == "CTH" && p.resolved > 0.)
    {
        let mut v = vec![0.; n];
        v[k + 9] = 1.;
        out.push(v);
    }
    Ok(out)
}
