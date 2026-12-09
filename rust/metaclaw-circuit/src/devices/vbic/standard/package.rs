//! Exact historical package graph. Inductor branch currents are real MNA states.
use super::*;
use crate::network::{Element, Network};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PackagePart {
    Resistor {
        name: String,
        nodes: [u16; 2],
        ohms: f64,
    },
    Capacitor {
        name: String,
        nodes: [u16; 2],
        farads: f64,
    },
    Inductor {
        name: String,
        nodes: [u16; 2],
        henries: f64,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bfq790Package {
    pub source_identity: String,
    pub native_node_names: Vec<u16>,
    pub core_terminal_names: [u16; 4],
    /// Formal C,B,E correspond to physical SOT89 pins3,1,2 respectively.
    pub formal_to_physical_pin: [u16; 3],
    pub parts: Vec<PackagePart>,
}
impl Bfq790Package {
    pub fn historical_2015() -> Self {
        Self {
            source_identity: "Infineon BFQ790 v1.0 June2015 original .SUBCKT".into(),
            native_node_names: vec![1, 2, 3, 10, 11, 20, 22, 30, 33, 44, 222],
            core_terminal_names: [11, 22, 33, 44],
            formal_to_physical_pin: [3, 1, 2],
            parts: vec![
                PackagePart::Capacitor {
                    name: "CCSPAR".into(),
                    nodes: [11, 44],
                    farads: 1.375e-12,
                },
                PackagePart::Inductor {
                    name: "LEx".into(),
                    nodes: [30, 3],
                    henries: 4.36882e-11,
                },
                PackagePart::Inductor {
                    name: "LBx".into(),
                    nodes: [20, 2],
                    henries: 2.77681e-11,
                },
                PackagePart::Inductor {
                    name: "LCx".into(),
                    nodes: [10, 1],
                    henries: 4.265e-11,
                },
                PackagePart::Capacitor {
                    name: "CBEPCK".into(),
                    nodes: [20, 30],
                    farads: 1.105e-13,
                },
                PackagePart::Capacitor {
                    name: "CBCPCK".into(),
                    nodes: [10, 20],
                    farads: 1e-14,
                },
                PackagePart::Capacitor {
                    name: "CCEPCK".into(),
                    nodes: [10, 30],
                    farads: 1e-15,
                },
                PackagePart::Inductor {
                    name: "LB".into(),
                    nodes: [222, 20],
                    henries: 1.02449e-9,
                },
                PackagePart::Inductor {
                    name: "LC".into(),
                    nodes: [10, 11],
                    henries: 1.89901e-9,
                },
                PackagePart::Resistor {
                    name: "RBL".into(),
                    nodes: [222, 22],
                    ohms: 45.,
                },
                PackagePart::Capacitor {
                    name: "CBL".into(),
                    nodes: [222, 22],
                    farads: 3e-11,
                },
                PackagePart::Resistor {
                    name: "Rsub1".into(),
                    nodes: [44, 30],
                    ohms: 0.000500184,
                },
                PackagePart::Resistor {
                    name: "Rps".into(),
                    nodes: [44, 33],
                    ohms: 0.102733,
                },
            ],
        }
    }
    /// Fresh isolated package, with optionally grounded external emitter3.
    /// No external bias, load, supply or artificial shunt is invented.
    pub fn network(
        &self,
        parameters: StandardVbicParameters,
        ambient: f64,
        ground_emitter: bool,
    ) -> Result<Network> {
        if parameters.compatibility_profile().is_none()
            || self.native_node_names != Self::historical_2015().native_node_names
            || self.parts != Self::historical_2015().parts
            || self.core_terminal_names != [11, 22, 33, 44]
            || self.formal_to_physical_pin != [3, 1, 2]
            || self.source_identity != Self::historical_2015().source_identity
        {
            return Err(Error::InvalidInput(
                "registered BFQ790 package/source binding".into(),
            ));
        }
        let names: Vec<_> = self
            .native_node_names
            .iter()
            .copied()
            .filter(|n| !ground_emitter || *n != 3)
            .collect();
        let node = |name: u16| names.iter().position(|n| *n == name);
        let mut elements = Vec::new();
        for part in &self.parts {
            elements.push(match part {
                PackagePart::Resistor { nodes, ohms, .. } => Element::Resistor {
                    positive: node(nodes[0]),
                    negative: node(nodes[1]),
                    ohms: *ohms,
                },
                PackagePart::Capacitor { nodes, farads, .. } => Element::Capacitor {
                    positive: node(nodes[0]),
                    negative: node(nodes[1]),
                    farads: *farads,
                },
                PackagePart::Inductor { nodes, henries, .. } => Element::Inductor {
                    positive: node(nodes[0]),
                    negative: node(nodes[1]),
                    henries: *henries,
                    series_ohms: 0.,
                },
            });
        }
        elements.push(Element::StandardVbic {
            terminals: self.core_terminal_names.map(node),
            parameters: Box::new(parameters),
            ambient_temperature_k: ambient,
        });
        let network = Network {
            node_count: names.len(),
            elements,
        };
        network.validate()?;
        Ok(network)
    }
}
