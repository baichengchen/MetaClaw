//! KiCad's own netlist (`kicad-cli sch export netlist --format kicadsexpr`) read back, and a comparison with
//! ours: component references, the partition of pins into nets, net names and node attributes.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use metaclaw_kicad::Document;
use serde::Serialize;

use crate::error::SchError;
use crate::netlist::Netlist;
use crate::read::R;

#[derive(Clone, Debug, Serialize)]
pub struct RefComponent {
    pub reference: String,
    pub value: String,
    pub footprint: String,
    /// `(fields (field (name ..) value) ..)`: Footprint, Datasheet, Description and user fields.
    pub fields: BTreeMap<String, String>,
    /// `(property (name "dnp"))`.
    pub dnp: bool,
    /// Without `(property (name "exclude_from_bom"))`.
    pub in_bom: bool,
    /// `(sheetpath (tstamps ..))`: the uuid path of the component's sheet (`/` for the root); empty when
    /// the netlist does not give it.
    pub sheet_tstamps: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RefNode {
    pub reference: String,
    pub pin: String,
    pub pin_function: Option<String>,
    pub pin_type: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RefNet {
    pub code: String,
    pub name: String,
    pub nodes: Vec<RefNode>,
}

/// A KiCad `.net` (s-expression format) as far as the comparison needs it.
#[derive(Clone, Debug, Serialize)]
pub struct ReferenceNetlist {
    pub components: Vec<RefComponent>,
    pub nets: Vec<RefNet>,
}

/// Read a KiCad s-expression netlist.
pub fn read_kicad_netlist(doc: &Document) -> Result<ReferenceNetlist, SchError> {
    let r = R::new(doc);
    let root = doc.root();
    if r.head(root) != "export" {
        return Err(SchError::new(
            "this is not a KiCad netlist: it does not start with (export",
        ));
    }
    let mut out = ReferenceNetlist {
        components: Vec::new(),
        nets: Vec::new(),
    };
    if let Some(comps) = r.find(root, "components") {
        for c in doc.lists_with_head(comps, "comp") {
            let mut fields = BTreeMap::new();
            if let Some(fl) = r.find(c, "fields") {
                for f in doc.lists_with_head(fl, "field") {
                    let name = r
                        .find(f, "name")
                        .and_then(|n| r.s(n, 1))
                        .unwrap_or_default();
                    fields.insert(name, r.s(f, 2).unwrap_or_default());
                }
            }
            let props: Vec<String> = doc
                .lists_with_head(c, "property")
                .filter_map(|p| r.find(p, "name").and_then(|n| r.s(n, 1)))
                .collect();
            out.components.push(RefComponent {
                reference: r.child_s(c, "ref").unwrap_or_default(),
                value: r.child_s(c, "value").unwrap_or_default(),
                footprint: r.child_s(c, "footprint").unwrap_or_default(),
                fields,
                dnp: props.iter().any(|p| p == "dnp"),
                in_bom: !props.iter().any(|p| p == "exclude_from_bom"),
                sheet_tstamps: r
                    .find(c, "sheetpath")
                    .and_then(|sp| r.child_s(sp, "tstamps"))
                    .unwrap_or_default(),
            });
        }
    }
    if let Some(nets) = r.find(root, "nets") {
        for n in doc.lists_with_head(nets, "net") {
            out.nets.push(RefNet {
                code: r.child_s(n, "code").unwrap_or_default(),
                name: r.child_s(n, "name").unwrap_or_default(),
                nodes: doc
                    .lists_with_head(n, "node")
                    .map(|nd| RefNode {
                        reference: r.child_s(nd, "ref").unwrap_or_default(),
                        pin: r.child_s(nd, "pin").unwrap_or_default(),
                        pin_function: r.child_s(nd, "pinfunction"),
                        pin_type: r.child_s(nd, "pintype").unwrap_or_default(),
                    })
                    .collect(),
            });
        }
    }
    Ok(out)
}

/// The result of comparing our netlist with KiCad's.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Comparison {
    pub components_ours: usize,
    pub components_kicad: usize,
    pub components_only_ours: Vec<String>,
    pub components_only_kicad: Vec<String>,
    /// (reference, ours, KiCad's)
    pub value_diffs: Vec<(String, String, String)>,
    pub footprint_diffs: Vec<(String, String, String)>,
    pub nets_ours: usize,
    pub nets_kicad: usize,
    pub pins_ours: usize,
    pub pins_kicad: usize,
    /// KiCad nets whose pin set equals one of ours.
    pub nets_matched: usize,
    /// Whether the pins are partitioned into exactly the same nets.
    pub partition_equal: bool,
    /// The first KiCad nets that have no equal net of ours, described.
    pub partition_diffs: Vec<String>,
    /// Matched nets whose names differ: (ours, KiCad's).
    pub name_diffs: Vec<(String, String)>,
    /// Nodes of matched nets whose pin function or pin type differ: (reference.pin, ours, KiCad's).
    pub node_diffs: Vec<(String, String, String)>,
    /// Components in both whose fields (other than Reference and Value), DNP or BOM flag differ:
    /// (reference, what, ours, KiCad's). Not part of `exact`.
    pub attribute_diffs: Vec<(String, String, String, String)>,
}

impl Comparison {
    /// Everything equal: components (each reference as often on both sides, see `compare`), partition,
    /// names and node attributes (no node listed twice).
    pub fn exact(&self) -> bool {
        self.components_only_ours.is_empty()
            && self.components_only_kicad.is_empty()
            && self.components_ours == self.components_kicad
            && self.value_diffs.is_empty()
            && self.footprint_diffs.is_empty()
            && self.partition_equal
            && self.name_diffs.is_empty()
            && self.node_diffs.is_empty()
    }

    /// Fields, DNP and BOM flags of every common component equal too.
    pub fn attributes_equal(&self) -> bool {
        self.attribute_diffs.is_empty()
    }
}

fn key(r: &str, p: &str) -> String {
    format!("{r}.{p}")
}

/// The components of both sides paired: (ours, KiCad's), either missing where the other side has no
/// partner. A reference listed once on each side pairs by itself. KiCad lists a reference of single-unit
/// parts once per sheet it is met on (`R?` on three sheets, or an annotated reference used twice), so a
/// reference listed several times pairs by the sheet path where KiCad's netlist gives one for each entry;
/// a reduced netlist without sheet paths pairs them in the order of value, footprint and flags.
fn pair_components<'a>(
    ours: &'a Netlist,
    kicad: &'a ReferenceNetlist,
) -> Vec<(
    Option<&'a crate::netlist::Component>,
    Option<&'a RefComponent>,
)> {
    let mut mine: BTreeMap<&str, Vec<&crate::netlist::Component>> = BTreeMap::new();
    for c in &ours.components {
        mine.entry(c.reference.as_str()).or_default().push(c);
    }
    let mut theirs: BTreeMap<&str, Vec<&RefComponent>> = BTreeMap::new();
    for c in &kicad.components {
        theirs.entry(c.reference.as_str()).or_default().push(c);
    }
    let references: BTreeSet<&str> = mine.keys().chain(theirs.keys()).copied().collect();
    let mut out = Vec::new();
    for r in references {
        let mut a = mine.remove(r).unwrap_or_default();
        let mut b = theirs.remove(r).unwrap_or_default();
        if a.len() == 1 && b.len() == 1 {
            out.push((a.pop(), b.pop()));
            continue;
        }
        if !b.is_empty() && b.iter().all(|k| !k.sheet_tstamps.is_empty()) {
            for k in b {
                let at = a.iter().position(|o| o.sheet_tstamps == k.sheet_tstamps);
                out.push((at.map(|i| a.remove(i)), Some(k)));
            }
            out.extend(a.into_iter().map(|o| (Some(o), None)));
            continue;
        }
        a.sort_by(|x, y| {
            (&x.value, &x.footprint, x.dnp, x.in_bom).cmp(&(
                &y.value,
                &y.footprint,
                y.dnp,
                y.in_bom,
            ))
        });
        b.sort_by(|x, y| {
            (&x.value, &x.footprint, x.dnp, x.in_bom).cmp(&(
                &y.value,
                &y.footprint,
                y.dnp,
                y.in_bom,
            ))
        });
        let n = a.len().max(b.len());
        for i in 0..n {
            out.push((a.get(i).copied(), b.get(i).copied()));
        }
    }
    out
}

/// Compare `ours` with KiCad's netlist. `limit` caps the listed examples per kind.
pub fn compare(ours: &Netlist, kicad: &ReferenceNetlist, limit: usize) -> Comparison {
    let mut c = Comparison {
        components_ours: ours.components.len(),
        components_kicad: kicad.components.len(),
        nets_ours: ours.nets.len(),
        nets_kicad: kicad.nets.len(),
        ..Default::default()
    };
    for (o, k) in pair_components(ours, kicad) {
        let (o, k) = match (o, k) {
            (Some(o), Some(k)) => (o, k),
            (Some(o), None) => {
                c.components_only_ours.push(o.reference.clone());
                continue;
            }
            (None, Some(k)) => {
                c.components_only_kicad.push(k.reference.clone());
                continue;
            }
            (None, None) => continue,
        };
        if o.value != k.value {
            c.value_diffs
                .push((k.reference.clone(), o.value.clone(), k.value.clone()));
        }
        if o.footprint != k.footprint {
            c.footprint_diffs.push((
                k.reference.clone(),
                o.footprint.clone(),
                k.footprint.clone(),
            ));
        }
        let mut diff = |what: &str, a: String, b: String| {
            if a != b && c.attribute_diffs.len() < limit.max(1) * 4 {
                c.attribute_diffs
                    .push((k.reference.clone(), what.to_string(), a, b));
            }
        };
        diff("dnp", o.dnp.to_string(), k.dnp.to_string());
        diff("in_bom", o.in_bom.to_string(), k.in_bom.to_string());
        // KiCad 10 lists Description as a field of every component (a mandatory field since KiCad 8).
        let mut fields = o.fields.clone();
        fields
            .entry("Description".to_string())
            .or_insert_with(|| o.description.clone());
        diff("fields", format!("{fields:?}"), format!("{:?}", k.fields));
    }

    let our_sets: Vec<BTreeSet<String>> = ours
        .nets
        .iter()
        .map(|n| n.nodes.iter().map(|x| key(&x.reference, &x.pin)).collect())
        .collect();
    let mut our_pin_net: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, s) in our_sets.iter().enumerate() {
        for p in s {
            our_pin_net.entry(p.clone()).or_default().push(i);
        }
    }
    let k_pins: BTreeSet<String> = kicad
        .nets
        .iter()
        .flat_map(|n| n.nodes.iter().map(|x| key(&x.reference, &x.pin)))
        .collect();
    c.pins_kicad = k_pins.len();
    c.pins_ours = our_pin_net.len();
    let mut used = vec![false; ours.nets.len()];
    for kn in &kicad.nets {
        let set: BTreeSet<String> = kn.nodes.iter().map(|x| key(&x.reference, &x.pin)).collect();
        let first = set.iter().next().cloned().unwrap_or_default();
        let found = our_pin_net
            .get(&first)
            .and_then(|v| v.iter().copied().find(|&i| !used[i] && our_sets[i] == set));
        match found {
            Some(i) => {
                c.nets_matched += 1;
                used[i] = true;
                let on = &ours.nets[i];
                if on.name != kn.name {
                    c.name_diffs.push((on.name.clone(), kn.name.clone()));
                }
                // The sets are equal; a node listed twice on one side is a difference too.
                if on.nodes.len() != kn.nodes.len() && c.node_diffs.len() < limit {
                    c.node_diffs.push((
                        format!("net {}", kn.name),
                        format!("{} nodes", on.nodes.len()),
                        format!("{} nodes", kn.nodes.len()),
                    ));
                }
                let ours_nodes: HashMap<String, (&Option<String>, &str)> = on
                    .nodes
                    .iter()
                    .map(|x| {
                        (
                            key(&x.reference, &x.pin),
                            (&x.pin_function, x.pin_type.as_str()),
                        )
                    })
                    .collect();
                for kx in &kn.nodes {
                    let k = key(&kx.reference, &kx.pin);
                    if let Some((pf, pt)) = ours_nodes.get(&k)
                        && (**pf != kx.pin_function || *pt != kx.pin_type)
                        && c.node_diffs.len() < limit
                    {
                        c.node_diffs.push((
                            k,
                            format!("{} {pt}", pf.as_deref().unwrap_or("-")),
                            format!(
                                "{} {}",
                                kx.pin_function.as_deref().unwrap_or("-"),
                                kx.pin_type
                            ),
                        ));
                    }
                }
            }
            None => {
                if c.partition_diffs.len() < limit {
                    let mine = our_pin_net.get(&first).and_then(|v| v.first().copied());
                    let ms = mine.map(|i| &our_sets[i]);
                    let missing: Vec<&String> = set
                        .iter()
                        .filter(|p| !ms.is_some_and(|m| m.contains(*p)))
                        .take(6)
                        .collect();
                    let extra: Vec<&String> = ms
                        .map(|m| m.iter().filter(|p| !set.contains(*p)).take(6).collect())
                        .unwrap_or_default();
                    c.partition_diffs.push(format!(
                        "KiCad net {} ({} pins) vs ours {} ({} pins): missing {:?}, extra {:?}",
                        kn.name,
                        set.len(),
                        mine.map_or("-", |i| ours.nets[i].name.as_str()),
                        ms.map_or(0, |m| m.len()),
                        missing,
                        extra
                    ));
                }
            }
        }
    }
    if c.partition_diffs.len() < limit {
        for (i, u) in used.iter().enumerate() {
            if !u && c.partition_diffs.len() < limit {
                c.partition_diffs.push(format!(
                    "our net {} ({} pins) matches no KiCad net",
                    ours.nets[i].name,
                    our_sets[i].len()
                ));
            }
        }
    }
    c.partition_equal = c.nets_matched == kicad.nets.len()
        && ours.nets.len() == kicad.nets.len()
        && c.pins_ours == c.pins_kicad;
    c
}
