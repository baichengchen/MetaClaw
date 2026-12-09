//! The netlist a [`KicadSchematic`] implies once the writer has turned it into Altium sheets: which pins Altium will
//! join, and under which names, following the connection forms the conversion writes and the rules measured in
//! Altium Designer 24 (FORMAT_NOTES 5): items join where their connection points coincide; net labels, junctions
//! and sheet-pin points also join a wire's interior; a pin joins a wire at its ends only (KiCad's rule; the RX32
//! sheets have no wires); with [`GlobalLabels::GlobalNetLabels`] every net label and power port is global by name
//! (local labels carry the instance path, hierarchical connections the child's instance path on both sides); with
//! [`GlobalLabels::PowerPorts`] global labels and power ports are global, local labels join on their sheet, and a
//! port joins the parent's sheet entry of its name. A hidden power-input pin joins the net of its pin name when
//! [`SchematicOptions::hidden_power_pins_join_name`] is set (the writer draws it with a power port).
//!
//! The acceptance test compares this with `metaclaw_kicad_sch::build_netlist` (KiCad's netlist).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::kicad_sch::*;

/// One net: its pins (`(reference, pin number)`) and every name a label or port gives it, sorted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpliedNet {
    pub names: Vec<String>,
    pub pins: BTreeSet<(String, String)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpliedNetlist {
    /// Reference -> pin numbers placed (all units of a multi-unit part together).
    pub components: BTreeMap<String, BTreeSet<String>>,
    /// Nets that hold at least one pin.
    pub nets: Vec<ImpliedNet>,
}

struct Dsu(Vec<usize>);

impl Dsu {
    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra] = rb;
        }
    }
    fn add(&mut self) -> usize {
        self.0.push(self.0.len());
        self.0.len() - 1
    }
}

/// 0.1 um grid key of a sheet point.
fn key(sheet: usize, p: Mm) -> (usize, i64, i64) {
    (
        sheet,
        (p[0] * 1.0e4).round() as i64,
        (p[1] * 1.0e4).round() as i64,
    )
}

fn on_segment(p: Mm, a: Mm, b: Mm) -> bool {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let cross = (p[0] - a[0]) * dy - (p[1] - a[1]) * dx;
    let len = (dx * dx + dy * dy).sqrt();
    if len == 0.0 || (cross / len).abs() > 1e-4 {
        return false;
    }
    let t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (len * len);
    (-1e-9..=1.0 + 1e-9).contains(&t)
}

/// Sheet point of a library point of a placed symbol (the writer's `pt_off`: offset in a y-up frame).
pub fn placed_point(sym: &KSymbol, lib: Mm) -> Mm {
    let off = place(lib, sym.rotation, &sym.mirror);
    [sym.at[0] + off[0], sym.at[1] - off[1]]
}

fn prefix(s: &KSheet) -> String {
    if s.path_names.is_empty() {
        "/".into()
    } else {
        s.path_names.clone()
    }
}

/// The implied netlist.
pub fn implied_netlist(k: &KicadSchematic, opt: &SchematicOptions) -> ImpliedNetlist {
    let global = opt.global_labels == GlobalLabels::GlobalNetLabels;
    let mut dsu = Dsu(Vec::new());
    let mut at: HashMap<(usize, i64, i64), usize> = HashMap::new();
    let mut point = |dsu: &mut Dsu, sheet: usize, p: Mm| -> usize {
        *at.entry(key(sheet, p)).or_insert_with(|| dsu.add())
    };
    let mut names: Vec<(usize, String)> = Vec::new();
    let mut pins: Vec<(usize, String, String)> = Vec::new();
    // names that join only within one sheet (PowerPorts mode local labels): "<sheet>\u{1}<text>"
    let mut components: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let by_path: HashMap<&str, usize> = k
        .sheets
        .iter()
        .enumerate()
        .map(|(i, s)| (s.path.as_str(), i))
        .collect();
    // (child sheet, port text) -> node, for the PowerPorts mode's port / entry joins
    let mut ports: HashMap<(usize, String), usize> = HashMap::new();
    let mut entries: Vec<(usize, String, usize)> = Vec::new();
    // connections on a net shared with another one keep their own port name (the writer's rule)
    let shared = if global {
        shared_net_connections(k)
    } else {
        Default::default()
    };
    for (si, s) in k.sheets.iter().enumerate() {
        let pre = prefix(s);
        // points that join a wire's interior (labels, junctions, sheet pins)
        let mut interior: Vec<(Mm, usize)> = Vec::new();
        for sym in &s.symbols {
            if sym.power {
                if let Some(p) = sym.pins.iter().find(|p| p.unit == 0 || p.unit == sym.unit) {
                    let n = point(&mut dsu, si, placed_point(sym, p.at));
                    names.push((n, sym.value.clone()));
                }
                continue;
            }
            let comp = components.entry(sym.reference.clone()).or_default();
            for p in &sym.pins {
                if p.unit.max(1) != sym.unit.max(1) {
                    continue;
                }
                let n = point(&mut dsu, si, placed_point(sym, p.at));
                comp.insert(p.number.clone());
                pins.push((n, sym.reference.clone(), p.number.clone()));
                if p.hidden && opt.hidden_power_pins_join_name && p.electrical == "power_in" {
                    names.push((n, p.name.clone()));
                }
            }
        }
        for l in &s.labels {
            let n = point(&mut dsu, si, l.at);
            interior.push((l.at, n));
            let given = |g: String| {
                if global && !l.net.is_empty() {
                    l.net.clone()
                } else {
                    g
                }
            };
            match l.kind.as_str() {
                "global" => names.push((n, given(l.text.clone()))),
                "local" if global => names.push((n, given(format!("{pre}{}", l.text)))),
                "local" => names.push((n, format!("{si}\u{1}{pre}{}", l.text))),
                "hierarchical" if global => {
                    names.push((n, given(format!("{pre}{}", l.text))));
                    if shared.contains(&(si, l.text.clone())) {
                        names.push((n, format!("{pre}{}", l.text)));
                    }
                }
                "hierarchical" => {
                    ports.insert((si, l.text.clone()), n);
                }
                _ => {}
            }
        }
        for ss in &s.sheet_symbols {
            let child = by_path.get(ss.child_path.as_str()).copied();
            for p in &ss.pins {
                let n = point(&mut dsu, si, p.at);
                interior.push((p.at, n));
                match child {
                    Some(c) if global => names.push((
                        n,
                        if p.net.is_empty() {
                            format!("{}{}", prefix(&k.sheets[c]), p.name)
                        } else {
                            p.net.clone()
                        },
                    )),
                    Some(c) => entries.push((c, p.name.clone(), n)),
                    None => {}
                }
            }
        }
        for j in &s.junctions {
            let n = point(&mut dsu, si, *j);
            interior.push((*j, n));
        }
        for w in s.wires.iter().chain(s.buses.iter()) {
            for seg in w.windows(2) {
                let a = point(&mut dsu, si, seg[0]);
                let b = point(&mut dsu, si, seg[1]);
                dsu.union(a, b);
                for (p, n) in &interior {
                    if on_segment(*p, seg[0], seg[1]) {
                        dsu.union(*n, a);
                    }
                }
            }
        }
    }
    for (c, name, n) in entries {
        if let Some(&pn) = ports.get(&(c, name)) {
            dsu.union(n, pn);
        }
    }
    // equal names join
    let mut first: HashMap<String, usize> = HashMap::new();
    for (n, name) in &names {
        match first.get(name) {
            Some(&m) => dsu.union(*n, m),
            None => {
                first.insert(name.clone(), *n);
            }
        }
    }
    let mut by_root: BTreeMap<usize, ImpliedNet> = BTreeMap::new();
    for (n, r, p) in &pins {
        let root = dsu.find(*n);
        by_root
            .entry(root)
            .or_default()
            .pins
            .insert((r.clone(), p.clone()));
    }
    for (n, name) in &names {
        let root = dsu.find(*n);
        if let Some(net) = by_root.get_mut(&root) {
            // sheet-local names (PowerPorts mode) are shown without their sheet tag
            let shown = match name.split_once('\u{1}') {
                Some((_, t)) => t.to_string(),
                None => name.clone(),
            };
            if !net.names.contains(&shown) {
                net.names.push(shown);
            }
        }
    }
    let mut nets: Vec<ImpliedNet> = by_root.into_values().collect();
    for n in nets.iter_mut() {
        n.names.sort();
    }
    nets.sort_by(|a, b| a.pins.iter().next().cmp(&b.pins.iter().next()));
    ImpliedNetlist { components, nets }
}
