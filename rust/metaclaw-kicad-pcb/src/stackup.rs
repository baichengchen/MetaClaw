//! The physical stackup from `(setup (stackup ...))` with the z position of every layer.

use metaclaw_kicad::{Document, NodeId};

use crate::layers::Layers;
use crate::sx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackKind {
    Copper,
    Dielectric,
    Mask,
    Paste,
    Silk,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StackLayer {
    /// "F.Cu", "dielectric 1", "F.Mask" ...
    pub name: String,
    pub kind: StackKind,
    /// KiCad's type text ("copper", "core", "prepreg", "Top Solder Mask").
    pub type_name: String,
    /// Total thickness (mm), sub-layers of a dielectric summed.
    pub thickness: f64,
    pub material: Option<String>,
    pub epsilon_r: Option<f64>,
    pub loss_tangent: Option<f64>,
    pub color: Option<String>,
    /// Number of `(addsublayer)` entries plus one, for dielectrics.
    pub sublayers: usize,
    /// z of the lower and upper face (mm); z = 0 is the lower face of the lowest layer with a thickness,
    /// z grows towards the top (F) side.
    pub z_bottom: f64,
    pub z_top: f64,
    pub node: Option<NodeId>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stackup {
    /// From the top (F side) down.
    pub layers: Vec<StackLayer>,
    /// True when the file has no usable stackup and one was derived (see `Stackup::read`).
    pub assumed: bool,
    pub copper_finish: Option<String>,
    pub dielectric_constraints: Option<bool>,
    pub node: Option<NodeId>,
}

impl Stackup {
    /// Read the stackup. When the file has none, or its copper count disagrees with the layer table, a
    /// stack is assumed from `(general (thickness t))` (1.6 mm when absent): 35 um copper, equal FR4
    /// dielectrics between them, no masks; `assumed` is then true.
    pub(crate) fn read(doc: &Document, root: NodeId, layers: &Layers) -> Stackup {
        let mut st = Stackup::default();
        let node = sx::sub(doc, root, "setup").and_then(|s| sx::sub(doc, s, "stackup"));
        if let Some(su) = node {
            st.node = Some(su);
            st.copper_finish = sx::sub_str(doc, su, "copper_finish");
            st.dielectric_constraints = sx::sub_flag(doc, su, "dielectric_constraints");
            for l in doc.lists_with_head(su, "layer") {
                let name = sx::str_at(doc, l, 1).unwrap_or_default();
                let type_name = sx::sub_str(doc, l, "type").unwrap_or_default();
                let t = type_name.to_ascii_lowercase();
                let kind = if t == "copper" {
                    StackKind::Copper
                } else if t == "core" || t == "prepreg" {
                    StackKind::Dielectric
                } else if t.contains("mask") {
                    StackKind::Mask
                } else if t.contains("paste") {
                    StackKind::Paste
                } else if t.contains("silk") {
                    StackKind::Silk
                } else {
                    StackKind::Other
                };
                let mut thickness = 0.0;
                let mut sublayers = 0;
                let mut material = None;
                let mut epsilon_r = None;
                let mut loss_tangent = None;
                let mut color = None;
                for c in doc.child_lists(l) {
                    match doc.head(c) {
                        Some("thickness") => {
                            thickness += sx::num(doc, c, 1).unwrap_or(0.0);
                            sublayers += 1;
                        }
                        Some("material") if material.is_none() => material = sx::str_at(doc, c, 1),
                        Some("epsilon_r") if epsilon_r.is_none() => epsilon_r = sx::num(doc, c, 1),
                        Some("loss_tangent") if loss_tangent.is_none() => {
                            loss_tangent = sx::num(doc, c, 1)
                        }
                        Some("color") if color.is_none() => color = sx::str_at(doc, c, 1),
                        _ => {}
                    }
                }
                st.layers.push(StackLayer {
                    name,
                    kind,
                    type_name,
                    thickness,
                    material,
                    epsilon_r,
                    loss_tangent,
                    color,
                    sublayers: sublayers.max(1),
                    z_bottom: 0.0,
                    z_top: 0.0,
                    node: Some(l),
                });
            }
        }
        let copper_in_stack = st
            .layers
            .iter()
            .filter(|l| l.kind == StackKind::Copper)
            .count();
        if st.layers.is_empty() || copper_in_stack != layers.copper.len() {
            st.assume(doc, root, layers);
        }
        st.place();
        st
    }

    fn assume(&mut self, doc: &Document, root: NodeId, layers: &Layers) {
        self.assumed = true;
        let total = sx::sub(doc, root, "general")
            .and_then(|g| sx::sub_num(doc, g, "thickness"))
            .unwrap_or(1.6);
        let n = layers.copper.len().max(2);
        let die = ((total - n as f64 * 0.035) / (n - 1) as f64).max(0.05);
        self.layers.clear();
        let names: Vec<String> = if layers.copper.is_empty() {
            vec!["F.Cu".into(), "B.Cu".into()]
        } else {
            layers
                .copper
                .iter()
                .map(|&l| layers.name(l).to_string())
                .collect()
        };
        for (i, name) in names.iter().enumerate() {
            self.layers.push(StackLayer {
                name: name.clone(),
                kind: StackKind::Copper,
                type_name: "copper".into(),
                thickness: 0.035,
                material: None,
                epsilon_r: None,
                loss_tangent: None,
                color: None,
                sublayers: 1,
                z_bottom: 0.0,
                z_top: 0.0,
                node: None,
            });
            if i + 1 < names.len() {
                self.layers.push(StackLayer {
                    name: format!("dielectric {}", i + 1),
                    kind: StackKind::Dielectric,
                    type_name: "core".into(),
                    thickness: die,
                    material: Some("FR4".into()),
                    epsilon_r: Some(4.5),
                    loss_tangent: Some(0.02),
                    color: None,
                    sublayers: 1,
                    z_bottom: 0.0,
                    z_top: 0.0,
                    node: None,
                });
            }
        }
    }

    fn place(&mut self) {
        let mut z = 0.0;
        for l in self.layers.iter_mut().rev() {
            l.z_bottom = z;
            z += l.thickness;
            l.z_top = z;
        }
    }

    /// Sum of all thicknesses (masks included).
    pub fn total_thickness(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness).sum()
    }

    pub fn layer(&self, name: &str) -> Option<&StackLayer> {
        self.layers.iter().find(|l| l.name == name)
    }

    /// (z_bottom, z_top) of a copper layer.
    pub fn copper_z(&self, name: &str) -> Option<(f64, f64)> {
        self.layer(name)
            .filter(|l| l.kind == StackKind::Copper)
            .map(|l| (l.z_bottom, l.z_top))
    }

    /// z range of the laminate: from the lower face of the bottom copper to the upper face of the top copper.
    pub fn laminate_z(&self) -> (f64, f64) {
        let cu: Vec<&StackLayer> = self
            .layers
            .iter()
            .filter(|l| l.kind == StackKind::Copper)
            .collect();
        match (cu.first(), cu.last()) {
            (Some(top), Some(bottom)) => (bottom.z_bottom, top.z_top),
            _ => (0.0, self.total_thickness()),
        }
    }
}
