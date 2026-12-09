//! The hierarchical netlist, following KiCad's `CONNECTION_GRAPH`: subgraphs per sheet instance, their
//! drivers and names, merges of equal names (local labels per instance, global labels and power by name),
//! hierarchical labels joined to their sheet pins, bus members joined across the hierarchy, and the netlist
//! exporter's component and node rules.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde::Serialize;

use crate::bus::{Aliases, Bus, BusKind, escape_net_name, parse_bus};
use crate::connect::{Conn, Dsu, SheetConnectivity, sheet_connectivity};
use crate::model::{LabelKind, LibPin, LibSymbol, PowerKind, Schematic, Symbol};
use crate::place::placed_pins;
use crate::project::Project;

/// KiCad's driver priorities (`CONNECTION_SUBGRAPH::PRIORITY`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    None,
    Pin,
    SheetPin,
    HierLabel,
    LocalLabel,
    LocalPower,
    GlobalPower,
    Global,
}

impl Priority {
    fn strong(self) -> bool {
        self >= Priority::HierLabel
    }
    /// Names of these drivers start with the sheet's path.
    fn has_path(self) -> bool {
        matches!(
            self,
            Priority::None
                | Priority::SheetPin
                | Priority::HierLabel
                | Priority::LocalLabel
                | Priority::LocalPower
        )
    }
    fn global(self) -> bool {
        self >= Priority::GlobalPower
    }
}

/// A component of the netlist as KiCad lists it: the units of a multi-unit part merged under their
/// reference; a single-unit part once per reference and sheet instance (see `build_components`).
#[derive(Clone, Debug, Serialize)]
pub struct Component {
    pub reference: String,
    pub value: String,
    pub footprint: String,
    pub datasheet: String,
    pub description: String,
    /// Fields other than Reference and Value, by name (lowest unit with a value wins, as in KiCad).
    pub fields: BTreeMap<String, String>,
    pub lib_id: String,
    /// Human-readable sheet path of the first unit (`/` or `/A/B/`).
    pub sheet_names: String,
    /// Sheet uuid path without the root (`/` or `/uuid/uuid/`), as KiCad's netlist writes it.
    pub sheet_tstamps: String,
    /// Uuids of every placed unit.
    pub uuids: Vec<String>,
    pub units: Vec<u32>,
    pub dnp: bool,
    pub in_bom: bool,
    pub on_board: bool,
    pub exclude_from_sim: bool,
    /// (instance, symbol index) of every unit.
    pub placements: Vec<(usize, usize)>,
}

/// A pin of a net.
#[derive(Clone, Debug, Serialize)]
pub struct NetNode {
    pub reference: String,
    pub pin: String,
    /// KiCad 10 writes `name_number`; `None` for a pin without a name.
    pub pin_function: Option<String>,
    pub pin_type: String,
    pub instance: usize,
    pub symbol: usize,
    pub lib_pin: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct Net {
    /// 1-based, in name order.
    pub code: usize,
    pub name: String,
    pub nodes: Vec<NetNode>,
    pub has_no_connect: bool,
}

/// A bus and its final name per instance subgraph (for display and cross-probing).
#[derive(Clone, Debug, Serialize)]
pub struct BusNet {
    pub name: String,
    pub members: Vec<String>,
}

/// Connectivity of one sheet instance and the net of each of its subgraphs.
#[derive(Clone, Debug)]
pub struct InstanceNets {
    /// Index into `Netlist::connectivity`.
    pub connectivity: usize,
    /// Net index (into `Netlist::nets`, or `Netlist::all_nets` for pinless nets) per subgraph.
    pub group_net: Vec<Option<usize>>,
    /// Bus index per subgraph (into `Netlist::buses`).
    pub group_bus: Vec<Option<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Netlist {
    /// Sorted by reference (KiCad's natural order). A reference of single-unit parts that is met on
    /// several sheets (`R?`, or a duplicated annotation) is listed once for each, in sheet order.
    pub components: Vec<Component>,
    /// Nets that hold at least one pin, sorted by name, as KiCad's netlist lists them.
    pub nets: Vec<Net>,
    /// Final names of every net, pinless ones included; `nets` indexes the first part of it.
    pub all_net_names: Vec<String>,
    pub buses: Vec<BusNet>,
    #[serde(skip)]
    pub connectivity: Vec<SheetConnectivity>,
    #[serde(skip)]
    pub instances: Vec<InstanceNets>,
}

impl Netlist {
    /// The net a pin of a symbol in an instance belongs to.
    pub fn net_of_pin(&self, instance: usize, symbol: usize, lib_pin: usize) -> Option<usize> {
        let inst = &self.instances[instance];
        let conn = &self.connectivity[inst.connectivity];
        let g = conn.group(&Conn::Pin { symbol, lib_pin })?;
        inst.group_net[g]
    }

    /// The net name of the subgraph an item belongs to (any item of an instance).
    pub fn net_name_of(&self, instance: usize, item: &Conn) -> Option<&str> {
        let inst = &self.instances[instance];
        let conn = &self.connectivity[inst.connectivity];
        let g = conn.group(item)?;
        if let Some(n) = inst.group_net[g] {
            return Some(&self.all_net_names[n]);
        }
        inst.group_bus[g].map(|b| self.buses[b].name.as_str())
    }
}

struct Sub {
    inst: usize,
    group: usize,
    is_bus: bool,
    prio: Priority,
    /// Driver name without the sheet path.
    raw: String,
    /// Full name (path rule applied, weak conflicts suffixed).
    name: String,
    /// Strong drivers: (priority, full name).
    strong: Vec<(Priority, String)>,
    /// The texts of the strong drivers without the sheet path, in the order of `strong` (KiCad matches a
    /// net to a bus member of its sheet by these).
    strong_raw: Vec<String>,
    has_nc: bool,
}

/// `A`, `B`, .. `Z`, `AA`, .. for unit 1, 2, ..
pub fn unit_letter(unit: u32) -> String {
    let mut v = unit.max(1);
    let mut out = Vec::new();
    while v > 0 {
        v -= 1;
        out.push((b'A' + (v % 26) as u8) as char);
        v /= 26;
    }
    out.iter().rev().collect()
}

/// KiCad's `StrNumCmp` (natural order, case-insensitive as the netlist exporter sorts).
pub fn str_num_cmp(a: &str, b: &str) -> Ordering {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let si = i;
            while i < a.len() && a[i].is_ascii_digit() {
                i += 1;
            }
            let sj = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let na = std::str::from_utf8(&a[si..i]).unwrap_or("0");
            let nb = std::str::from_utf8(&b[sj..j]).unwrap_or("0");
            let (ta, tb) = (na.trim_start_matches('0'), nb.trim_start_matches('0'));
            let c = ta.len().cmp(&tb.len()).then_with(|| ta.cmp(tb));
            if c != Ordering::Equal {
                return c;
            }
        } else {
            let (ca, cb) = (a[i].to_ascii_uppercase(), b[j].to_ascii_uppercase());
            if ca != cb {
                return ca.cmp(&cb);
            }
            i += 1;
            j += 1;
        }
    }
    (a.len() - i).cmp(&(b.len() - j))
}

fn pin_type<'a>(sym: &'a Symbol, pin: &'a LibPin) -> &'a str {
    if let Some(alt) = sym.alternate_of(&pin.number)
        && let Some(a) = pin.alternates.iter().find(|a| a.name == alt)
    {
        return &a.electrical_type;
    }
    &pin.electrical_type
}

fn pin_shown_name<'a>(sym: &'a Symbol, pin: &'a LibPin) -> &'a str {
    match sym.alternate_of(&pin.number) {
        Some(alt) if pin.alternates.iter().any(|a| a.name == alt) => alt,
        _ => pin.shown_name(),
    }
}

/// Priority and name of a pin as a driver; `None` for pins of symbols outside the netlist.
fn pin_driver(
    sym: &Symbol,
    lib: &LibSymbol,
    pin: &LibPin,
    path: &str,
) -> Option<(Priority, Option<String>)> {
    let ty = pin_type(sym, pin);
    if ty == "power_in" {
        match lib.power {
            Some(PowerKind::Local) => {
                return Some((
                    Priority::LocalPower,
                    Some(escape_net_name(&sym.shown_field("Value", path))),
                ));
            }
            Some(PowerKind::Global) => {
                return Some((
                    Priority::GlobalPower,
                    Some(escape_net_name(&sym.shown_field("Value", path))),
                ));
            }
            None if pin.hidden => {
                return Some((
                    Priority::GlobalPower,
                    Some(escape_net_name(pin.shown_name())),
                ));
            }
            None => {}
        }
    }
    // Only pins of symbols in the netlist name a net (`SCH_SYMBOL::IsInNetlist`): no power symbols (a
    // power flag's output pin), nothing left off the board.
    if !sym.on_board || lib.power.is_some() || sym.reference_for(path).0.starts_with('#') {
        return None;
    }
    Some((Priority::Pin, None))
}

/// `SCH_PIN::GetDefaultNetName`: `Net-(R1-Pad2)`, `Net-(U1A-OUT)`, `unconnected-(..)`.
fn default_pin_net_name(
    sym: &Symbol,
    lib: &LibSymbol,
    lib_pin: usize,
    reference: &str,
    unit: u32,
    force_nc: bool,
) -> String {
    let pin = &lib.pins[lib_pin];
    let unconnected = force_nc || pin_type(sym, pin) == "no_connect";
    let mut name = String::from(if unconnected {
        "unconnected-("
    } else {
        "Net-("
    });
    let my_name = pin_shown_name(sym, pin);
    let my_number = pin.shown_number();
    let has_multiple = lib.pins_of(unit, sym.body_style).any(|(_, o)| {
        pin_shown_name(sym, o) == my_name
            && o.shown_number() != my_number
            && unconnected == (pin_type(sym, o) == "no_connect")
    });
    let lib_name = pin.shown_name();
    if reference.ends_with('?') {
        // KiCad 10: `<ref>-%08x-Pad<n>` with the low 32 bits of `KIID::Hash` of the symbol's uuid
        // (tests/fixtures/probes/unannotated). A uuid KiCad cannot parse becomes a random one there.
        name.push_str(reference);
        name.push('-');
        name.push_str(
            &crate::uuid::kiid_short_hash(&sym.uuid).unwrap_or_else(|| "????????".to_string()),
        );
        name.push_str("-Pad");
        name.push_str(&pin.number);
        name.push(')');
    } else if !lib_name.is_empty() && lib_name != my_number {
        name.push_str(reference);
        if lib.unit_count > 1 {
            name.push_str(&unit_letter(unit));
        }
        name.push('-');
        name.push_str(&escape_net_name(lib_name));
        if unconnected || has_multiple {
            name.push_str("-Pad");
            name.push_str(&escape_net_name(my_number));
        }
        name.push(')');
    } else {
        name.push_str(reference);
        name.push_str("-Pad");
        name.push_str(&escape_net_name(my_number));
        name.push(')');
    }
    name
}

/// Bus aliases of every file of the project.
pub fn project_aliases(project: &Project) -> Aliases {
    let mut a = Aliases::new();
    for sch in project.files.values() {
        for al in &sch.bus_aliases {
            a.entry(al.name.clone())
                .or_insert_with(|| al.members.clone());
        }
    }
    a
}

struct Ctx<'a> {
    project: &'a Project,
    aliases: Aliases,
    conns: Vec<SheetConnectivity>,
    inst_conn: Vec<usize>,
}

impl<'a> Ctx<'a> {
    fn new(project: &'a Project) -> Ctx<'a> {
        let aliases = project_aliases(project);
        let mut cache: HashMap<(String, Vec<u32>), usize> = HashMap::new();
        let mut conns = Vec::new();
        let mut inst_conn = Vec::with_capacity(project.instances.len());
        for inst in &project.instances {
            let sch = &project.files[&inst.file];
            let units: Vec<u32> = sch
                .symbols
                .iter()
                .map(|s| s.reference_for(&inst.path).1)
                .collect();
            let key = (inst.file.clone(), units);
            let idx = match cache.get(&key) {
                Some(&i) => i,
                None => {
                    let u = &key.1;
                    let c = sheet_connectivity(sch, &|i| u[i], &aliases);
                    conns.push(c);
                    cache.insert(key, conns.len() - 1);
                    conns.len() - 1
                }
            };
            inst_conn.push(idx);
        }
        Ctx {
            project,
            aliases,
            conns,
            inst_conn,
        }
    }

    fn sch(&self, inst: usize) -> &'a Schematic {
        self.project.schematic(inst)
    }

    fn conn(&self, inst: usize) -> &SheetConnectivity {
        &self.conns[self.inst_conn[inst]]
    }
}

/// Resolve the driver of one subgraph (`CONNECTION_SUBGRAPH::ResolveDrivers`).
fn resolve_sub(ctx: &Ctx, inst: usize, group: usize) -> Sub {
    let sch = ctx.sch(inst);
    let conn = ctx.conn(inst);
    let path = &ctx.project.instances[inst].path;
    let human = &ctx.project.instances[inst].human_path;
    let items = &conn.groups[group];
    let is_bus = conn.group_is_bus[group];
    let has_nc = items
        .iter()
        .any(|&i| matches!(conn.items[i], Conn::NoConnect { .. }));
    // A pin with nothing else to connect to is named `unconnected-(..)` like one with a no-connect flag.
    let pin_count = items
        .iter()
        .filter(|&&i| matches!(conn.items[i], Conn::Pin { .. }))
        .count();
    let force_nc = has_nc || pin_count == 1;

    // (priority, name if known without building a pin name, item, power-symbol pin, sheet pin output)
    let mut drivers: Vec<(Priority, Option<String>, usize, bool, bool)> = Vec::new();
    for &i in items {
        let d = match conn.items[i] {
            Conn::Label { index } => {
                let l = &sch.labels[index];
                let p = match l.kind {
                    LabelKind::Global => Priority::Global,
                    LabelKind::Local => Priority::LocalLabel,
                    LabelKind::Hierarchical => Priority::HierLabel,
                    LabelKind::Directive => continue,
                };
                (p, Some(escape_net_name(&l.text)), false, false)
            }
            Conn::SheetPin { sheet, pin } => {
                let p = &sch.sheets[sheet].pins[pin];
                (
                    Priority::SheetPin,
                    Some(escape_net_name(&p.name)),
                    false,
                    p.shape == "output",
                )
            }
            Conn::Pin { symbol, lib_pin } => {
                let sym = &sch.symbols[symbol];
                let Some(lib) = sch.lib_of(sym) else { continue };
                match pin_driver(sym, lib, &lib.pins[lib_pin], path) {
                    Some((p, n)) => (p, n, lib.power.is_some(), false),
                    None => continue,
                }
            }
            _ => continue,
        };
        drivers.push((d.0, d.1, i, d.2, d.3));
    }
    let highest = drivers.iter().map(|d| d.0).max().unwrap_or(Priority::None);
    let pin_name = |i: usize| -> String {
        let Conn::Pin { symbol, lib_pin } = conn.items[i] else {
            return String::new();
        };
        let sym = &sch.symbols[symbol];
        let lib = sch.lib_of(sym).expect("pin of a known symbol");
        let (reference, unit) = sym.reference_for(path);
        default_pin_net_name(sym, lib, lib_pin, reference, unit, force_nc)
    };
    let mut cands: Vec<(String, usize, bool, bool)> = drivers
        .iter()
        .filter(|d| d.0 == highest && highest != Priority::None)
        .map(|d| {
            let name = d.1.clone().unwrap_or_else(|| pin_name(d.2));
            (name, d.2, d.3, d.4)
        })
        .collect();
    let mut chosen: Option<usize> = None;
    if cands.len() > 1 && highest == Priority::SheetPin {
        chosen = cands.iter().position(|c| c.3);
    }
    let raw = if cands.is_empty() {
        String::new()
    } else {
        let k = match chosen {
            Some(k) => k,
            None => {
                let buses: Vec<Option<Bus>> = if is_bus {
                    cands
                        .iter()
                        .map(|c| parse_bus(&c.0, &ctx.aliases))
                        .collect()
                } else {
                    Vec::new()
                };
                let mut order: Vec<usize> = (0..cands.len()).collect();
                order.sort_by(|&a, &b| {
                    let (ca, cb) = (&cands[a], &cands[b]);
                    if is_bus && let (Some(ba), Some(bb)) = (&buses[a], &buses[b]) {
                        let sa = subset(bb, ba);
                        let sb = subset(ba, bb);
                        if sa != sb {
                            return if sa {
                                Ordering::Less
                            } else {
                                Ordering::Greater
                            };
                        }
                    }
                    if ca.2 != cb.2 {
                        return if ca.2 {
                            Ordering::Less
                        } else {
                            Ordering::Greater
                        };
                    }
                    let la = ca.0.contains("-Pad");
                    let lb = cb.0.contains("-Pad");
                    if la != lb {
                        return if la {
                            Ordering::Greater
                        } else {
                            Ordering::Less
                        };
                    }
                    ca.0.cmp(&cb.0)
                });
                order[0]
            }
        };
        std::mem::take(&mut cands[k].0)
    };
    let full = |p: Priority, raw: &str| -> String {
        if p.has_path() {
            format!("{human}{raw}")
        } else {
            raw.to_string()
        }
    };
    let strong = drivers
        .iter()
        .filter(|d| d.0.strong())
        .map(|d| (d.0, full(d.0, d.1.as_deref().unwrap_or(""))))
        .collect();
    let strong_raw = drivers
        .iter()
        .filter(|d| d.0.strong())
        .map(|d| d.1.clone().unwrap_or_default())
        .collect();
    Sub {
        inst,
        group,
        is_bus,
        prio: highest,
        name: if highest == Priority::None {
            String::new()
        } else {
            full(highest, &raw)
        },
        raw,
        strong,
        strong_raw,
        has_nc,
    }
}

/// Whether every member of `a` is a member of `b`.
fn subset(a: &Bus, b: &Bus) -> bool {
    let bn: Vec<&str> = b.nets().iter().map(|m| m.name.as_str()).collect();
    a.nets().iter().all(|m| bn.contains(&m.name.as_str()))
}

/// KiCad's choice of the driver of a chain of subgraphs (`propagateToNeighbors`); `cands` in visit order.
fn chain_best(subs: &[Sub], cands: &[usize], depth: &dyn Fn(usize) -> usize) -> usize {
    chain_best_by(subs, cands, depth, &|s| subs[s].name.as_str())
}

/// `chain_best` with the name of each candidate given by `name`.
fn chain_best_by<'n>(
    subs: &[Sub],
    cands: &[usize],
    depth: &dyn Fn(usize) -> usize,
    name: &dyn Fn(usize) -> &'n str,
) -> usize {
    let mut best = cands[0];
    let mut highest = subs[best].prio;
    if highest.global() {
        return best;
    }
    let mut best_strong = highest.strong();
    for &c in &cands[1..] {
        let p = subs[c].prio;
        let strong = p.strong();
        let (dc, db) = (depth(c), depth(best));
        if p.global()
            || (!best_strong && strong)
            || (p > highest && strong)
            || (p == highest && strong && dc < db)
            || (best_strong == strong && dc <= db && p == highest && name(c) < name(best))
        {
            best = c;
            highest = p;
            best_strong = strong;
        }
    }
    best
}

/// The member of `bus` that `m` (a member of another bus of the same chain) corresponds to.
fn match_member<'b>(bus: &'b Bus, m: &crate::bus::Member) -> Option<&'b crate::bus::Member> {
    match bus.kind {
        BusKind::Vector => bus
            .members
            .iter()
            .find(|x| x.index == m.index && m.index.is_some()),
        BusKind::Group => {
            for c in &bus.members {
                if !c.nested.is_empty() {
                    if let Some(x) = c.nested.iter().find(|x| x.local == m.local) {
                        return Some(x);
                    }
                } else if c.local == m.local {
                    return Some(c);
                }
            }
            None
        }
    }
}

/// Build the netlist of a project.
// Subgraph indices address several parallel tables at once here.
#[allow(clippy::needless_range_loop)]
pub fn build_netlist(project: &Project) -> Netlist {
    let ctx = Ctx::new(project);
    let n_inst = project.instances.len();

    // Subgraphs in instance order.
    let mut subs: Vec<Sub> = Vec::new();
    let mut sub_of: Vec<Vec<usize>> = Vec::with_capacity(n_inst);
    for inst in 0..n_inst {
        let groups = ctx.conn(inst).groups.len();
        let mut v = Vec::with_capacity(groups);
        for g in 0..groups {
            v.push(subs.len());
            subs.push(resolve_sub(&ctx, inst, g));
        }
        sub_of.push(v);
    }
    let sub_depth: Vec<usize> = subs
        .iter()
        .map(|s| project.instances[s.inst].depth)
        .collect();

    // Weakly driven subgraphs whose name is not unique get a suffix.
    let mut by_name: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, s) in subs.iter().enumerate() {
        if s.prio != Priority::None {
            by_name.entry(s.name.clone()).or_default().push(i);
        }
    }
    for i in 0..subs.len() {
        let s = &subs[i];
        if s.prio == Priority::None || s.prio.strong() {
            continue;
        }
        let name = s.name.clone();
        let count = by_name.get(&name).map_or(0, |v| v.len());
        if count > 1 {
            let mut k = 1;
            let mut new_name = format!("{name}_{k}");
            while by_name.contains_key(&new_name) {
                k += 1;
                new_name = format!("{name}_{k}");
            }
            if let Some(v) = by_name.get_mut(&name) {
                v.retain(|&x| x != i);
            }
            by_name.entry(new_name.clone()).or_default().push(i);
            subs[i].name = new_name;
        }
    }

    // Merges by name: local and hierarchical labels per instance; a global name also joins local labels
    // of the same text on its own sheet (measured with kicad-cli). Across sheets a global label or power
    // name joins by the name its net ends with (the last step below), so a net that the hierarchy renames
    // leaves the other nets of its old name alone (tests/fixtures/probes/global_hier_*). Only where one
    // subgraph carries two global names does KiCad rename every net that carries the second one
    // ("promoted"); those names join here.
    let mut dsu = Dsu::new(subs.len());
    let mut keyed: HashMap<(bool, Option<usize>, String), Vec<usize>> = HashMap::new();
    for (i, s) in subs.iter().enumerate() {
        let human = &project.instances[s.inst].human_path;
        for (p, name) in &s.strong {
            if p.global() {
                keyed
                    .entry((s.is_bus, None, name.clone()))
                    .or_default()
                    .push(i);
                keyed
                    .entry((s.is_bus, Some(s.inst), format!("{human}{name}")))
                    .or_default()
                    .push(i);
            } else {
                keyed
                    .entry((s.is_bus, Some(s.inst), name.clone()))
                    .or_default()
                    .push(i);
            }
        }
    }
    // `local`: only the merges of one sheet instance (what KiCad absorbs into one subgraph).
    let mut local = Dsu::new(subs.len());
    for (key, list) in &keyed {
        if key.1.is_some() {
            for w in list.windows(2) {
                dsu.union(w[0], w[1]);
                local.union(w[0], w[1]);
            }
        }
    }
    let global_rep = promoted_names(&subs, &mut local);
    for (key, list) in &keyed {
        // Buses of one global name are one bus; nets join here only through promoted names.
        if key.1.is_none() && (key.0 || global_rep.contains_key(&key.2)) {
            for w in list.windows(2) {
                dsu.union(w[0], w[1]);
            }
        }
    }

    // Hierarchical labels join the sheet pins of their sheet symbol in the parent.
    let mut hier_edges: Vec<(usize, usize)> = Vec::new();
    for (ci, child) in project.instances.iter().enumerate() {
        let (Some(pi), Some(k)) = (child.parent, child.sheet_symbol) else {
            continue;
        };
        let psch = ctx.sch(pi);
        let csch = ctx.sch(ci);
        let pconn = ctx.conn(pi);
        let cconn = ctx.conn(ci);
        let mut labels: HashMap<&str, Vec<usize>> = HashMap::new();
        for (li, l) in csch.labels.iter().enumerate() {
            if l.kind == LabelKind::Hierarchical {
                labels.entry(l.text.as_str()).or_default().push(li);
            }
        }
        for (pin_i, pin) in psch.sheets[k].pins.iter().enumerate() {
            let Some(pg) = pconn.group(&Conn::SheetPin {
                sheet: k,
                pin: pin_i,
            }) else {
                continue;
            };
            let a = sub_of[pi][pg];
            for &li in labels.get(pin.name.as_str()).map_or(&[][..], |v| v) {
                let Some(cg) = cconn.group(&Conn::Label { index: li }) else {
                    continue;
                };
                let b = sub_of[ci][cg];
                if subs[a].is_bus == subs[b].is_bus {
                    dsu.union(a, b);
                    hier_edges.push((a, b));
                }
            }
        }
    }

    // Chains before buses: subgraphs joined by names and through the hierarchy.
    let n_subs = subs.len();
    let chain_of: Vec<usize> = (0..n_subs).map(|i| dsu.find(i)).collect();
    let local_of: Vec<usize> = (0..n_subs).map(|i| local.find(i)).collect();
    // Chains that KiCad leaves off their bus member (see `name_nets`); found by naming, then joined again.
    // `forced`: the name KiCad's propagation left such a chain with, where it was decided while the chain
    // still carried the member's name.
    let mut detached: HashSet<usize> = HashSet::new();
    let mut forced: HashMap<usize, String> = HashMap::new();
    let (mut net_dsu, buses, sub_bus, net_name_of_root) = loop {
        let mut joined = join_buses(&ctx, project, &subs, &chain_of, &sub_depth, &detached);
        let (names, newly) = name_nets(
            &subs,
            &mut joined,
            &chain_of,
            &local_of,
            &sub_depth,
            &forced,
            &global_rep,
        );
        let newly: Detached = newly
            .into_iter()
            .filter(|(c, _)| !detached.contains(c))
            .collect();
        if newly.is_empty() {
            break (joined.net_dsu, joined.buses, joined.sub_bus, names);
        }
        for (chain, name) in newly {
            detached.insert(chain);
            if let Some(n) = name {
                forced.insert(chain, n);
            }
        }
    };
    // Equal names are one net.
    let mut name_root: HashMap<String, usize> = HashMap::new();
    let pairs: Vec<(usize, String)> = net_name_of_root
        .iter()
        .map(|(r, n)| (*r, n.clone()))
        .collect();
    for (r, n) in &pairs {
        match name_root.get(n) {
            Some(&o) => net_dsu.union(o, *r),
            None => {
                name_root.insert(n.clone(), *r);
            }
        }
    }
    let mut final_name: HashMap<usize, String> = HashMap::new();
    for (r, n) in &pairs {
        final_name.insert(net_dsu.find(*r), n.clone());
    }

    // Nodes per net.
    let mut net_nodes: HashMap<String, Vec<NetNode>> = HashMap::new();
    let mut net_nc: HashMap<String, bool> = HashMap::new();
    let mut sub_net_name: Vec<Option<String>> = vec![None; n_subs];
    for i in 0..n_subs {
        if subs[i].is_bus {
            continue;
        }
        let r = net_dsu.find(i);
        let Some(name) = final_name.get(&r) else {
            continue;
        };
        sub_net_name[i] = Some(name.clone());
        let s = &subs[i];
        if s.has_nc {
            net_nc.insert(name.clone(), true);
        }
        let sch = ctx.sch(s.inst);
        let conn = ctx.conn(s.inst);
        let path = &project.instances[s.inst].path;
        for &it in &conn.groups[s.group] {
            let Conn::Pin { symbol, lib_pin } = conn.items[it] else {
                continue;
            };
            let sym = &sch.symbols[symbol];
            let (reference, _) = sym.reference_for(path);
            if !sym.on_board {
                continue;
            }
            let Some(lib) = sch.lib_of(sym) else { continue };
            let pin = &lib.pins[lib_pin];
            let shown = pin_shown_name(sym, pin);
            net_nodes.entry(name.clone()).or_default().push(NetNode {
                reference: reference.to_string(),
                pin: pin.shown_number().to_string(),
                pin_function: (!shown.is_empty())
                    .then(|| format!("{shown}_{}", pin.shown_number())),
                pin_type: pin_type(sym, pin).to_string(),
                instance: s.inst,
                symbol,
                lib_pin,
            });
        }
    }
    let mut all_names: Vec<String> = final_name.values().cloned().collect();
    all_names.sort_by(|a, b| str_num_cmp(a, b).then_with(|| a.cmp(b)));
    all_names.dedup();
    let mut with_pins: Vec<String> = Vec::new();
    let mut without: Vec<String> = Vec::new();
    for n in all_names {
        if net_nodes
            .get(&n)
            .is_some_and(|v| v.iter().any(|x| !x.reference.starts_with('#')))
        {
            with_pins.push(n);
        } else {
            without.push(n);
        }
    }
    let mut nets = Vec::with_capacity(with_pins.len());
    for (k, name) in with_pins.iter().enumerate() {
        let mut nodes = net_nodes.remove(name).unwrap_or_default();
        nodes.sort_by(|a, b| {
            str_num_cmp(&a.reference, &b.reference).then_with(|| str_num_cmp(&a.pin, &b.pin))
        });
        nodes.dedup_by(|a, b| a.reference == b.reference && a.pin == b.pin);
        let has_nc = net_nc.get(name).copied().unwrap_or(false);
        // KiCad counts power-symbol pins here, before it leaves `#` references out of the output.
        if has_nc {
            let first = &nodes[0];
            let stacked = nodes.len() == 1
                || nodes.iter().all(|n| {
                    n.instance == first.instance
                        && n.symbol == first.symbol
                        && pin_end(&ctx, n) == pin_end(&ctx, first)
                        && pin_name_of(&ctx, n) == pin_name_of(&ctx, first)
                });
            if stacked {
                for n in &mut nodes {
                    if n.pin_type != "no_connect" {
                        n.pin_type.push_str("+no_connect");
                    }
                }
            }
        }
        nodes.retain(|n| !n.reference.starts_with('#'));
        nets.push(Net {
            code: k + 1,
            name: name.clone(),
            nodes,
            has_no_connect: has_nc,
        });
    }
    let mut all_net_names = with_pins.clone();
    all_net_names.extend(without);
    let name_index: HashMap<&str, usize> = all_net_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();

    let mut instances = Vec::with_capacity(n_inst);
    for inst in 0..n_inst {
        let groups = ctx.conn(inst).groups.len();
        let mut group_net = vec![None; groups];
        let mut group_bus = vec![None; groups];
        for g in 0..groups {
            let s = sub_of[inst][g];
            group_net[g] = sub_net_name[s]
                .as_deref()
                .and_then(|n| name_index.get(n).copied());
            group_bus[g] = sub_bus.get(&s).copied();
        }
        instances.push(InstanceNets {
            connectivity: ctx.inst_conn[inst],
            group_net,
            group_bus,
        });
    }
    let _ = hier_edges;

    Netlist {
        components: build_components(project),
        nets,
        all_net_names,
        buses,
        connectivity: ctx.conns,
        instances,
    }
}

/// Nets joined through buses: the net union, the name nodes of bus members and the name of each root.
struct Joined {
    net_dsu: Dsu,
    /// Name node of every bus member name (own and target names).
    name_node: HashMap<String, usize>,
    /// A root's bus name: a member name nothing renames further, the highest in the hierarchy first.
    root_member: HashMap<usize, String>,
    /// The sheet instance of the best driver of the bus chain that gives a member name.
    target_inst: HashMap<String, usize>,
    buses: Vec<BusNet>,
    sub_bus: HashMap<usize, usize>,
    /// Per net subgraph, the bus members of its own sheet that one of its strong drivers is named like.
    hits: HashMap<usize, Vec<MemberHit>>,
}

/// A bus member that a net subgraph of the same sheet instance is named like.
#[derive(Clone, Debug)]
struct MemberHit {
    /// The member's name on the net's own sheet (path rule of the bus's own driver applied).
    own: String,
    /// The member's name at the best driver of the bus's chain.
    target: String,
    /// Whether the best driver of the bus's chain sits in the net's sheet instance.
    best_here: bool,
}

/// Bus chains: their best driver, then member nodes that join the nets named like their members. Subgraphs
/// of a `detached` chain do not join the name nodes of their names.
///
/// KiCad links a strongly driven net to a bus member of its sheet when any of the net's strong drivers
/// (labels, power pins; not sheet pins) has the member's text, whichever of them drives the net and whether
/// or not either name carries the sheet path (a global label `B1` beside a local bus `B[0..2]`, a local
/// label beside a global bus): tests/fixtures/probes/bus_member_*.
fn join_buses(
    ctx: &Ctx,
    project: &Project,
    subs: &[Sub],
    chain_of: &[usize],
    sub_depth: &[usize],
    detached: &HashSet<usize>,
) -> Joined {
    let depth = |s: usize| sub_depth[s];
    let mut bus_groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, s) in subs.iter().enumerate() {
        if s.is_bus && s.prio != Priority::None {
            bus_groups.entry(chain_of[i]).or_default().push(i);
        }
    }
    let mut net_subs_by_name: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in subs.iter().enumerate() {
        if !s.is_bus && s.prio != Priority::None && !detached.contains(&chain_of[i]) {
            net_subs_by_name.entry(s.name.as_str()).or_default().push(i);
        }
    }
    // Strongly driven nets by (sheet instance, text of a strong driver).
    let mut net_subs_by_text: HashMap<(usize, &str), Vec<usize>> = HashMap::new();
    for (i, s) in subs.iter().enumerate() {
        if !s.is_bus && s.prio.strong() && !detached.contains(&chain_of[i]) {
            for raw in &s.strong_raw {
                let list = net_subs_by_text.entry((s.inst, raw.as_str())).or_default();
                if list.last() != Some(&i) {
                    list.push(i);
                }
            }
        }
    }
    let mut hits: HashMap<usize, Vec<MemberHit>> = HashMap::new();
    let n_subs = subs.len();
    let mut net_dsu = Dsu::new(n_subs);
    for i in 0..n_subs {
        if !subs[i].is_bus {
            net_dsu.union(i, chain_of[i]);
        }
    }
    // Bus members are name nodes. A bus joins each of its own member names to the member of its chain's best
    // driver (matched by vector index or group name); nets join the name nodes of their names. KiCad renames
    // bus neighbours as names propagate, so a member shared by two buses on a sheet links both chains.
    let mut name_node: HashMap<String, usize> = HashMap::new();
    let mut renamed_from: HashMap<String, Vec<String>> = HashMap::new();
    let mut target_depth: HashMap<String, usize> = HashMap::new();
    let mut target_inst: HashMap<String, usize> = HashMap::new();
    let mut buses: Vec<BusNet> = Vec::new();
    let mut sub_bus: HashMap<usize, usize> = HashMap::new();
    let mut node_of = |name: &str, dsu: &mut Dsu| -> usize {
        *name_node
            .entry(name.to_string())
            .or_insert_with(|| dsu.push())
    };
    for list in bus_groups.values() {
        let mut order = list.clone();
        order.sort_by_key(|&s| (depth(s), s));
        let best = chain_best(subs, &order, &depth);
        let prefix = if subs[best].prio.has_path() {
            project.instances[subs[best].inst].human_path.clone()
        } else {
            String::new()
        };
        let Some(best_bus) = parse_bus(&subs[best].raw, &ctx.aliases) else {
            continue;
        };
        let bus_index = buses.len();
        buses.push(BusNet {
            name: subs[best].name.clone(),
            members: best_bus
                .nets()
                .iter()
                .map(|m| format!("{prefix}{}", m.name))
                .collect(),
        });
        for &b in list {
            sub_bus.insert(b, bus_index);
            let own_prefix = if subs[b].prio.has_path() {
                project.instances[subs[b].inst].human_path.clone()
            } else {
                String::new()
            };
            let Some(own) = parse_bus(&subs[b].raw, &ctx.aliases) else {
                continue;
            };
            for m in own.nets() {
                let own_full = format!("{own_prefix}{}", m.name);
                let Some(t) = match_member(&best_bus, m) else {
                    continue;
                };
                let target = format!("{prefix}{}", t.name);
                let a = node_of(&own_full, &mut net_dsu);
                let z = node_of(&target, &mut net_dsu);
                net_dsu.union(a, z);
                target_depth.entry(target.clone()).or_insert(depth(best));
                target_inst.entry(target.clone()).or_insert(subs[best].inst);
                if let Some(list) = net_subs_by_text.get(&(subs[b].inst, m.name.as_str())) {
                    for &n in list {
                        net_dsu.union(a, n);
                        hits.entry(n).or_default().push(MemberHit {
                            own: own_full.clone(),
                            target: target.clone(),
                            best_here: subs[best].inst == subs[n].inst,
                        });
                    }
                }
                if own_full != target {
                    renamed_from.entry(own_full).or_default().push(target);
                }
            }
        }
    }
    for (name, &v) in &name_node {
        if let Some(list) = net_subs_by_name.get(name.as_str()) {
            for &n in list {
                net_dsu.union(v, n);
            }
        }
    }
    let mut root_member: HashMap<usize, String> = HashMap::new();
    let mut terminals: Vec<(&String, usize)> = name_node
        .iter()
        .filter(|(n, _)| !renamed_from.contains_key(*n) && target_depth.contains_key(*n))
        .map(|(n, &v)| (n, v))
        .collect();
    terminals.sort_by(|a, b| {
        target_depth[a.0]
            .cmp(&target_depth[b.0])
            .then_with(|| a.0.cmp(b.0))
    });
    for (n, v) in terminals {
        root_member
            .entry(net_dsu.find(v))
            .or_insert_with(|| n.clone());
    }
    Joined {
        net_dsu,
        name_node,
        root_member,
        target_inst,
        buses,
        sub_bus,
        hits,
    }
}

/// Global names that KiCad renames to another: where one subgraph (the subgraphs of a sheet that share a
/// label are one) carries several global names, its driver is the highest in priority, then the lowest in
/// name, and every net that carries one of the others is renamed to it. Returns each name of such a group
/// with the name the group takes.
fn promoted_names(subs: &[Sub], local: &mut Dsu) -> HashMap<String, String> {
    // The global names of each KiCad subgraph, with their priorities.
    let mut of_class: BTreeMap<usize, Vec<(Priority, &str)>> = BTreeMap::new();
    for (i, s) in subs.iter().enumerate() {
        if s.is_bus {
            continue;
        }
        for (p, name) in &s.strong {
            if p.global() {
                of_class
                    .entry(local.find(i))
                    .or_default()
                    .push((*p, name.as_str()));
            }
        }
    }
    // Groups of names tied together by a subgraph that carries more than one.
    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut names: Vec<(&str, Priority)> = Vec::new();
    let mut groups = Dsu::new(0);
    for list in of_class.values() {
        if list.iter().all(|x| x.1 == list[0].1) {
            continue;
        }
        let mut first = None;
        for &(p, name) in list {
            let k = *index.entry(name).or_insert_with(|| {
                names.push((name, p));
                groups.push()
            });
            names[k].1 = names[k].1.max(p);
            match first {
                Some(f) => groups.union(f, k),
                None => first = Some(k),
            }
        }
    }
    let mut best: HashMap<usize, usize> = HashMap::new();
    for k in 0..names.len() {
        let g = groups.find(k);
        let b = best.entry(g).or_insert(k);
        let (bn, bp) = names[*b];
        let (kn, kp) = names[k];
        if kp > bp || (kp == bp && kn < bn) {
            *b = k;
        }
    }
    let mut out = HashMap::new();
    for k in 0..names.len() {
        let g = groups.find(k);
        out.insert(names[k].0.to_string(), names[best[&g]].0.to_string());
    }
    out
}

/// Chains left off their bus member, each with the name it keeps where the naming has decided it.
type Detached = Vec<(usize, Option<String>)>;

/// The name of every net root: the chain's best driver, or a bus member's name when a bus renames it. Also
/// returns the chains KiCad leaves off their bus member, each with the name it keeps where that is decided
/// here (`forced` holds those of earlier rounds).
///
/// KiCad (`propagateToNeighbors`, `propagate_bus_neighbors`) gives a net that neighbours a bus member the
/// member's name and then propagates that net through its own hierarchical chain with the net's own driver
/// priority and depth. When another driver of the chain wins (a label on a sheet nearer the root, or one of
/// higher priority) and that driver sits on the sheet of the bus chain's best driver, the member takes that
/// name and so do all its other neighbours; a winner on any other sheet (a label between the two, in a
/// sibling sheet, or above a bus that starts lower down) names the chain alone, a net apart from the member
/// (tests/fixtures/probes/bus_chain_*). Of several chains that would each rename one member KiCad lets the
/// one it processes last do it, and which that is changes from one export of the same files to the next
/// (measured on a sheet used twice: the member's net on the root went with either chain); here the best by
/// the chain rule renames the member and the others stay nets of their own, as in KiCad. A neighbour whose
/// own name already equals the member's is skipped there: its chain is named later on its own, and when that
/// gives another name the chain is a separate net (tests/fixtures/probes/bus_tie_*).
///
/// A net that is named like several members of the buses of its sheet (two labels on one wire) joins them
/// all, and every one of them takes the name KiCad leaves that net with. KiCad renames the net member by
/// member in the order of the members' names (plain string order, `B10` before `B9`): on the sheet of the
/// bus chain's best driver each rename replaces the one before, so the last name stays; on any other sheet
/// the first rename marks the net as named from another sheet and the rest are skipped, so the first stays
/// (tests/fixtures/probes/bus_member_*).
fn name_nets(
    subs: &[Sub],
    joined: &mut Joined,
    chain_of: &[usize],
    local_of: &[usize],
    sub_depth: &[usize],
    forced: &HashMap<usize, String>,
    global_rep: &HashMap<String, String>,
) -> (HashMap<usize, String>, Detached) {
    let depth = |s: usize| sub_depth[s];
    let mut roots: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, s) in subs.iter().enumerate() {
        if !s.is_bus {
            roots.entry(joined.net_dsu.find(i)).or_default().push(i);
        }
    }
    let mut net_name_of_root: HashMap<usize, String> = HashMap::new();
    let mut detach: Detached = Vec::new();
    for (root, list) in &roots {
        let named: Vec<usize> = list
            .iter()
            .copied()
            .filter(|&s| subs[s].prio != Priority::None)
            .collect();
        if named.is_empty() {
            continue;
        }
        if let Some(n) = named.iter().find_map(|&s| forced.get(&chain_of[s])) {
            net_name_of_root.insert(*root, n.clone());
            continue;
        }
        let mut order = named.clone();
        order.sort_by_key(|&s| (depth(s), s));
        // Globally driven groups: KiCad's propagation starts at the sheet nearest the root and a global
        // driver there keeps its name, whatever the names and kinds of the global drivers below it
        // (measured: tests/fixtures/probes/global_hier_*); on one level the highest driver, lowest name.
        // A name promoted to another (two global names on one subgraph) counts as that one.
        let top = order.iter().map(|&s| subs[s].prio).max().unwrap();
        let shown_global = |s: usize| -> &str {
            global_rep
                .get(&subs[s].name)
                .map_or(subs[s].name.as_str(), |n| n.as_str())
        };
        let best = if top.global() {
            let level = order
                .iter()
                .filter(|&&s| subs[s].prio.global())
                .map(|&s| depth(s))
                .min()
                .unwrap();
            *order
                .iter()
                .filter(|&&s| subs[s].prio.global() && depth(s) == level)
                .min_by(|&&a, &&b| {
                    subs[b]
                        .prio
                        .cmp(&subs[a].prio)
                        .then_with(|| shown_global(a).cmp(shown_global(b)))
                })
                .unwrap()
        } else {
            chain_best(subs, &order, &depth)
        };
        let mut name = if top.global() {
            shown_global(best).to_string()
        } else {
            subs[best].name.clone()
        };
        if !top.global()
            && let Some(m) = joined.root_member.get(root)
        {
            let several = several_members(joined, &order, local_of);
            let m = several.as_ref().unwrap_or(m);
            name = m.clone();
            // Neighbours of the member: subgraphs named like a member (by their own name or by any strong
            // driver), with the subgraphs of their sheet that share a label name (KiCad absorbs those into
            // one subgraph).
            let hit = |s: usize| {
                joined.name_node.contains_key(&subs[s].name) || joined.hits.contains_key(&s)
            };
            let neighbour_local: HashSet<usize> = named
                .iter()
                .filter(|&&s| hit(s))
                .map(|&s| local_of[s])
                .collect();
            let is_neighbour = |s: usize| neighbour_local.contains(&local_of[s]);
            let mut chains: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            for &s in &order {
                chains.entry(chain_of[s]).or_default().push(s);
            }
            let best_inst = joined.target_inst.get(m.as_str()).copied();
            // (winning subgraph, its chain)
            let mut winners: Vec<(usize, usize)> = Vec::new();
            for (chain, members) in &chains {
                if !members.iter().any(|&s| is_neighbour(s)) {
                    continue;
                }
                let shown = |s: usize| -> &str {
                    if is_neighbour(s) {
                        m.as_str()
                    } else {
                        subs[s].name.as_str()
                    }
                };
                let b = chain_best_by(subs, members, &depth, &shown);
                if shown(b) == m {
                    continue;
                }
                let renamed = members.iter().any(|&s| hit(s) && subs[s].name != *m);
                if renamed && best_inst == Some(subs[b].inst) {
                    winners.push((b, *chain));
                } else if renamed {
                    detach.push((*chain, Some(subs[b].name.clone())));
                } else {
                    detach.push((*chain, None));
                }
            }
            if !winners.is_empty() {
                winners.sort_by_key(|&(s, _)| (depth(s), s));
                let cands: Vec<usize> = winners.iter().map(|w| w.0).collect();
                let b = chain_best(subs, &cands, &depth);
                name = subs[b].name.clone();
                for &(s, chain) in &winners {
                    if s != b {
                        detach.push((chain, Some(subs[s].name.clone())));
                    }
                }
            }
        }
        net_name_of_root.insert(*root, name);
    }
    (net_name_of_root, detach)
}

/// The member name a net root takes when one of its subgraphs (with the subgraphs of its sheet that share a
/// label with it: one subgraph in KiCad) is named like several bus members; `None` when no subgraph is.
/// With several such subgraphs in one net KiCad's result follows its processing order; the one nearest the
/// root, then the first in file order, decides here.
fn several_members(joined: &Joined, order: &[usize], local_of: &[usize]) -> Option<String> {
    let mut classes: Vec<usize> = Vec::new();
    let mut of_class: HashMap<usize, Vec<&MemberHit>> = HashMap::new();
    for &s in order {
        let Some(list) = joined.hits.get(&s) else {
            continue;
        };
        let class = local_of[s];
        let entry = of_class.entry(class).or_insert_with(|| {
            classes.push(class);
            Vec::new()
        });
        entry.extend(list.iter());
    }
    for class in classes {
        let mut list = of_class.remove(&class).unwrap_or_default();
        list.sort_by(|a, b| a.own.cmp(&b.own).then_with(|| a.target.cmp(&b.target)));
        list.dedup_by(|a, b| a.target == b.target);
        if list.len() < 2 {
            continue;
        }
        let chosen = if list.iter().any(|h| h.best_here) {
            list.last()
        } else {
            list.first()
        };
        return chosen.map(|h| h.target.clone());
    }
    None
}

fn pin_name_of<'a>(ctx: &Ctx<'a>, n: &NetNode) -> Option<&'a str> {
    let sch = ctx.sch(n.instance);
    let sym = &sch.symbols[n.symbol];
    Some(sch.lib_of(sym)?.pins[n.lib_pin].name.as_str())
}

fn pin_end(ctx: &Ctx, n: &NetNode) -> Option<crate::geom::IPt> {
    let sch = ctx.sch(n.instance);
    let sym = &sch.symbols[n.symbol];
    let lib = sch.lib_of(sym)?;
    let unit = sym.reference_for(&ctx.project.instances[n.instance].path).1;
    placed_pins(lib, sym, unit)
        .into_iter()
        .find(|p| p.lib_pin == n.lib_pin)
        .map(|p| p.end_iu)
}

/// Components as KiCad's netlist exporter lists them (`NETLIST_EXPORTER_BASE::findNextSymbol`, measured with
/// kicad-cli, tests/fixtures/probes/component_list): `#` references and symbols not on the board are left
/// out; a part of a multi-unit library symbol is one component per reference, fields from the lowest unit
/// that has a value; a part of a single-unit symbol is one component per reference and sheet instance (a
/// reference met on two sheets, annotated or `R?`, is listed once for each), and of several such symbols on
/// one sheet the one with the lowest uuid gives the value and the fields.
pub fn build_components(project: &Project) -> Vec<Component> {
    // The symbols (instance, index) of each component, in instance order and file order; the key is the
    // reference and, for single-unit parts, the sheet instance.
    type Key = (String, Option<usize>);
    let mut groups: BTreeMap<Key, Vec<(usize, usize)>> = BTreeMap::new();
    for (ii, inst) in project.instances.iter().enumerate() {
        let sch = &project.files[&inst.file];
        for (si, sym) in sch.symbols.iter().enumerate() {
            let (reference, _) = sym.reference_for(&inst.path);
            if reference.starts_with('#') || !sym.on_board {
                continue;
            }
            let multi_unit = sch.lib_of(sym).is_some_and(|l| l.unit_count > 1);
            let sheet = (!multi_unit).then_some(ii);
            groups
                .entry((reference.to_string(), sheet))
                .or_default()
                .push((ii, si));
        }
    }
    let mut out: Vec<Component> = Vec::with_capacity(groups.len());
    for ((reference, sheet), mut list) in groups {
        let single_unit = sheet.is_some();
        if single_unit && list.len() > 1 {
            // KiCad keeps the symbol with the lowest uuid (`KIID` order: the 16 bytes).
            let key = |&(ii, si): &(usize, usize)| {
                let bytes = crate::uuid::kiid_bytes(&project.schematic(ii).symbols[si].uuid);
                (bytes.is_none(), bytes)
            };
            if let Some(k) = (0..list.len()).min_by_key(|&k| key(&list[k])) {
                list.swap(0, k);
            }
        }
        let (i0, s0) = list[0];
        let first_inst = &project.instances[i0];
        let first = &project.schematic(i0).symbols[s0];
        let mut c = Component {
            reference,
            value: String::new(),
            footprint: String::new(),
            datasheet: String::new(),
            description: String::new(),
            fields: BTreeMap::new(),
            lib_id: first.lib_id.clone(),
            sheet_names: first_inst.human_path.clone(),
            sheet_tstamps: tstamps(&first_inst.path),
            uuids: Vec::new(),
            units: Vec::new(),
            dnp: first.dnp,
            in_bom: first.in_bom,
            on_board: first.on_board,
            exclude_from_sim: first.exclude_from_sim,
            placements: Vec::new(),
        };
        let mut min_unit = u32::MAX;
        for (k, &(ii, si)) in list.iter().enumerate() {
            let inst = &project.instances[ii];
            let sym = &project.schematic(ii).symbols[si];
            let (_, unit) = sym.reference_for(&inst.path);
            c.uuids.push(sym.uuid.clone());
            c.units.push(unit);
            c.placements.push((ii, si));
            if single_unit && k > 0 {
                // Another symbol with this reference on the sheet: its pins are nodes, its fields unused.
                continue;
            }
            let fresh = k == 0;
            let lower = unit < min_unit;
            // A field holding "~" is KiCad's placeholder for an empty text: the netlist writes it empty
            // (Datasheet "~" of most library symbols, user fields such as Tolerance "~").
            let take = |slot: &mut String, v: &str| {
                let v = empty_tilde(v);
                if !v.is_empty() && (lower || slot.is_empty()) {
                    *slot = v.to_string();
                }
            };
            // KiCad keeps a Value of "~" as written (a logo's Value "~" stays "~" in its netlist).
            let value = sym.shown_field("Value", &inst.path);
            if !value.is_empty() && (lower || c.value.is_empty()) {
                c.value = value;
            }
            take(&mut c.footprint, &sym.shown_field("Footprint", &inst.path));
            take(&mut c.datasheet, &sym.shown_field("Datasheet", &inst.path));
            take(
                &mut c.description,
                sym.shown_field("Description", &inst.path).trim(),
            );
            // KiCad's exporter keys fields without regard to case (a user field "DESCRIPTION" fills the
            // mandatory "Description", under the name met first) and trims the description.
            for f in &sym.fields {
                if f.name == "Reference" || f.name == "Value" {
                    continue;
                }
                let mut value = empty_tilde(&f.value);
                let key = c
                    .fields
                    .keys()
                    .find(|k| k.eq_ignore_ascii_case(&f.name))
                    .cloned()
                    .unwrap_or_else(|| f.name.clone());
                if key.eq_ignore_ascii_case("Description") {
                    value = value.trim();
                }
                if !value.is_empty() && (lower || !c.fields.contains_key(&key)) {
                    c.fields.insert(key, value.to_string());
                } else if fresh {
                    c.fields.entry(key).or_default();
                }
            }
            if c.description.is_empty()
                && let Some(d) = c.fields.get("Description")
            {
                c.description = d.clone();
            }
            min_unit = min_unit.min(unit);
            c.dnp |= sym.dnp;
        }
        out.push(c);
    }
    out.sort_by(|a, b| {
        str_num_cmp(&a.reference, &b.reference)
            .then_with(|| a.reference.cmp(&b.reference))
            .then_with(|| a.placements.first().cmp(&b.placements.first()))
    });
    out
}

fn empty_tilde(v: &str) -> &str {
    if v == "~" { "" } else { v }
}

/// Instance path without the root uuid, with a trailing slash (`/` for the root).
fn tstamps(path: &str) -> String {
    let rest: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).skip(1).collect();
    if rest.is_empty() {
        "/".into()
    } else {
        format!("/{}/", rest.join("/"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_order_and_letters() {
        assert_eq!(str_num_cmp("R2", "R10"), Ordering::Less);
        assert_eq!(str_num_cmp("R10", "R10"), Ordering::Equal);
        assert_eq!(str_num_cmp("C1", "R1"), Ordering::Less);
        assert_eq!(unit_letter(1), "A");
        assert_eq!(unit_letter(26), "Z");
        assert_eq!(unit_letter(27), "AA");
        assert_eq!(tstamps("/abc"), "/");
        assert_eq!(tstamps("/abc/d/e"), "/d/e/");
    }
}
