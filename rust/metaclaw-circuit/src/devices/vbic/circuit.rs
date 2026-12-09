//! Reproducible physically biased target circuit, with explicit RF ports.
//! RF source/load terminations are attached by the characterization owner.
use super::{IhpRecipe, VbicParameters};
use crate::{
    DaeModel, Error, Result,
    characterization::{Port, Supply},
    finite,
    network::{Element, Network},
};
use serde::{Deserialize, Serialize};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AmplifierCircuit {
    pub network: Network,
    pub dc_source: Vec<f64>,
    pub initial_state: Vec<f64>,
    pub state_scales: Vec<f64>,
    pub equation_scales: Vec<f64>,
    pub source_port: Port,
    pub load_port: Port,
    pub supplies: Vec<Supply>,
    pub device_element: usize,
}
impl AmplifierCircuit {
    /// Nodes [base,collector,RFinput,VCC,VBB,RFoutput]. Two DC chokes include
    /// declared1mOhm winding resistance;1nF RF coupling capacitors block bias.
    /// Neither sourceR nor loadR is duplicated inside this network.
    pub fn ihp(recipe: &IhpRecipe, vbb_v: f64, vcc_v: f64) -> Result<Self> {
        Self::build(recipe, vbb_v, vcc_v, None)
    }
    /// The same RF ports and explicit bias chokes, with a physical emitter
    /// resistor and its seventh voltage coordinate. This is a distinct circuit;
    /// its resistor participates in DC, RF, periodic and noise equations.
    pub fn ihp_emitter_degenerated(
        recipe: &IhpRecipe,
        vbb_v: f64,
        vcc_v: f64,
        emitter_ohms: f64,
    ) -> Result<Self> {
        if !emitter_ohms.is_finite() || emitter_ohms <= 0. {
            return Err(Error::InvalidInput(
                "positive finite emitter resistance".into(),
            ));
        }
        Self::build(recipe, vbb_v, vcc_v, Some(emitter_ohms))
    }
    fn build(
        recipe: &IhpRecipe,
        vbb_v: f64,
        vcc_v: f64,
        emitter_ohms: Option<f64>,
    ) -> Result<Self> {
        finite(&[vbb_v, vcc_v])?;
        let parameters: VbicParameters = recipe.resolve()?;
        let emitter = emitter_ohms.map(|_| 6);
        let mut network = Network {
            node_count: 6 + usize::from(emitter.is_some()),
            elements: vec![
                Element::Vbic {
                    terminals: [Some(1), Some(0), emitter, None],
                    parameters: Box::new(parameters),
                    ambient_temperature_k: recipe.ambient_temperature_k,
                },
                Element::Capacitor {
                    positive: Some(2),
                    negative: Some(0),
                    farads: 1e-9,
                },
                Element::Capacitor {
                    positive: Some(1),
                    negative: Some(5),
                    farads: 1e-9,
                },
                Element::Inductor {
                    positive: Some(4),
                    negative: Some(0),
                    henries: 1e-7,
                    series_ohms: 0.001,
                },
                Element::Inductor {
                    positive: Some(3),
                    negative: Some(1),
                    henries: 1e-7,
                    series_ohms: 0.001,
                },
                Element::VoltageSource {
                    positive: Some(3),
                    negative: None,
                },
                Element::VoltageSource {
                    positive: Some(4),
                    negative: None,
                },
            ],
        };
        if let Some(ohms) = emitter_ohms {
            network.elements.push(Element::Resistor {
                positive: emitter,
                negative: None,
                ohms,
            });
        }
        network.validate()?;
        let n = network.dimension();
        let device_states = network.internal_state_range(0)?;
        let vcc_branch = network.branch_equation(5)?;
        let vbb_branch = network.branch_equation(6)?;
        let mut dc_source = vec![0.; n];
        dc_source[vcc_branch] = vcc_v;
        dc_source[vbb_branch] = vbb_v;
        let mut node_seed = vec![vbb_v, vcc_v, 0., vcc_v, vbb_v, 0.];
        if emitter.is_some() {
            node_seed.push((vbb_v - 0.85).max(0.));
        }
        let initial_state = network.initial_state(&node_seed)?;
        let mut state_scales = vec![1.; n];
        state_scales[device_states.start + 7] = 0.003;
        state_scales[device_states.start + 8] = 0.003;
        state_scales[device_states.start + 9] = 10.;
        for value in &mut state_scales[device_states.end..] {
            *value = 0.001;
        }
        let mut equation_scales = vec![0.001; n];
        for value in &mut equation_scales[device_states.end..] {
            *value = 1.;
        }
        Ok(Self {
            network,
            dc_source,
            initial_state,
            state_scales,
            equation_scales,
            source_port: Port {
                positive: 2,
                negative: None,
            },
            load_port: Port {
                positive: 5,
                negative: None,
            },
            supplies: vec![
                Supply {
                    voltage: Port {
                        positive: 3,
                        negative: None,
                    },
                    branch_current_state: vcc_branch,
                    current_into_positive_factor: 1.,
                },
                Supply {
                    voltage: Port {
                        positive: 4,
                        negative: None,
                    },
                    branch_current_state: vbb_branch,
                    current_into_positive_factor: 1.,
                },
            ],
            device_element: 0,
        })
    }
}
