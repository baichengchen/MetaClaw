//! Electrical-rule checks an editor shows next to the drawing: duplicate references, unannotated parts, pins
//! left unconnected without a no-connect flag, labels that connect to nothing. They read the project and its
//! netlist; KiCad's `kicad-cli sch erc` remains the full check.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::connect::Conn;
use crate::model::LabelKind;
use crate::netlist::Netlist;
use crate::place::placed_pins;
use crate::project::Project;

/// A placed unit: where it is and what it shows.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Placement {
    pub instance: usize,
    pub file: String,
    pub symbol_uuid: String,
    pub reference: String,
    pub unit: u32,
    pub lib_id: String,
}

/// Several symbols with the same reference: two of them show the same unit, or they are different parts.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DuplicateReference {
    pub reference: String,
    pub places: Vec<Placement>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PinIssue {
    pub instance: usize,
    pub file: String,
    pub symbol_uuid: String,
    pub reference: String,
    pub pin: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LabelIssue {
    pub instance: usize,
    pub file: String,
    pub label_uuid: String,
    pub text: String,
}

fn placements(project: &Project) -> Vec<Placement> {
    let mut out = Vec::new();
    for (i, inst) in project.instances.iter().enumerate() {
        let sch = &project.files[&inst.file];
        for sym in &sch.symbols {
            let (r, unit) = sym.reference_for(&inst.path);
            out.push(Placement {
                instance: i,
                file: inst.file.clone(),
                symbol_uuid: sym.uuid.clone(),
                reference: r.to_string(),
                unit,
                lib_id: sym.lib_id.clone(),
            });
        }
    }
    out
}

/// Whether a reference is not annotated (`R?`, empty).
pub fn is_unannotated(reference: &str) -> bool {
    reference.is_empty() || reference.ends_with('?')
}

/// References used by more than one symbol where that is an error (same unit twice, or different parts).
pub fn duplicate_references(project: &Project) -> Vec<DuplicateReference> {
    let mut by_ref: BTreeMap<String, Vec<Placement>> = BTreeMap::new();
    for p in placements(project) {
        if !is_unannotated(&p.reference) {
            by_ref.entry(p.reference.clone()).or_default().push(p);
        }
    }
    by_ref
        .into_iter()
        .filter(|(_, v)| {
            v.len() > 1
                && v.iter().enumerate().any(|(i, a)| {
                    v[i + 1..]
                        .iter()
                        .any(|b| a.unit == b.unit || a.lib_id != b.lib_id)
                })
        })
        .map(|(reference, places)| DuplicateReference { reference, places })
        .collect()
}

/// Symbols that are not annotated, in every instance.
pub fn unannotated(project: &Project) -> Vec<Placement> {
    placements(project)
        .into_iter()
        .filter(|p| is_unannotated(&p.reference))
        .collect()
}

/// Pins alone on their net without a no-connect flag (KiCad names such a net `unconnected-(..)`). Pins whose
/// electrical type is `no_connect` and symbols the netlist leaves out (power symbols, parts not on the
/// board) are not checked.
pub fn unconnected_pins(project: &Project, netlist: &Netlist) -> Vec<PinIssue> {
    let mut out = Vec::new();
    for (i, inst) in project.instances.iter().enumerate() {
        let sch = &project.files[&inst.file];
        for (k, sym) in sch.symbols.iter().enumerate() {
            let Some(lib) = sch.lib_of(sym) else { continue };
            let (reference, unit) = sym.reference_for(&inst.path);
            for p in placed_pins(lib, sym, unit) {
                let pin = &lib.pins[p.lib_pin];
                if pin.electrical_type == "no_connect" {
                    continue;
                }
                let Some(n) = netlist.net_of_pin(i, k, p.lib_pin) else {
                    continue;
                };
                let Some(net) = netlist.nets.get(n) else {
                    continue;
                };
                if net.nodes.len() == 1
                    && !net.has_no_connect
                    && net.name.starts_with("unconnected-")
                {
                    out.push(PinIssue {
                        instance: i,
                        file: inst.file.clone(),
                        symbol_uuid: sym.uuid.clone(),
                        reference: reference.to_string(),
                        pin: pin.number.clone(),
                    });
                }
            }
        }
    }
    out
}

/// Net labels (local, global, hierarchical) whose net holds no pin of a netlisted symbol: they connect to
/// nothing. Labels on buses are not checked.
pub fn dangling_labels(project: &Project, netlist: &Netlist) -> Vec<LabelIssue> {
    let mut out = Vec::new();
    for (i, inst) in project.instances.iter().enumerate() {
        let sch = &project.files[&inst.file];
        let nets = &netlist.instances[i];
        let conn = &netlist.connectivity[nets.connectivity];
        for (k, l) in sch.labels.iter().enumerate() {
            if l.kind == LabelKind::Directive {
                continue;
            }
            let Some(g) = conn.group(&Conn::Label { index: k }) else {
                continue;
            };
            if nets.group_bus[g].is_some() || conn.group_is_bus[g] {
                continue;
            }
            let has_pins = nets.group_net[g]
                .and_then(|n| netlist.nets.get(n))
                .is_some_and(|n| !n.nodes.is_empty());
            if !has_pins {
                out.push(LabelIssue {
                    instance: i,
                    file: inst.file.clone(),
                    label_uuid: l.uuid.clone(),
                    text: l.text.clone(),
                });
            }
        }
    }
    out
}
