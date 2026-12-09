//! Electrical connectivity of one sheet: which items touch, grouped into KiCad's subgraphs. Items connect when
//! their connection points are equal in KiCad's integer units (`CONNECTION_GRAPH::updateItemConnectivity`):
//! wire and bus ends, pin ends, label anchors, junctions, no-connect flags, bus-entry ends, sheet pins. Net
//! items never join bus items; a bus entry's end on a bus joins nothing (the bus member is chosen by name).

use std::collections::HashMap;

use serde::Serialize;

use crate::bus::{Aliases, parse_bus};
use crate::geom::{IPt, on_segment};
use crate::model::{LabelKind, Schematic};
use crate::place::placed_pins;

/// A connectable item of a sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Conn {
    /// Segment `segment` (points `segment`..`segment + 1`) of `lines[line]`, a wire.
    Wire {
        line: usize,
        segment: usize,
    },
    Bus {
        line: usize,
        segment: usize,
    },
    BusEntry {
        index: usize,
    },
    Junction {
        index: usize,
    },
    NoConnect {
        index: usize,
    },
    Label {
        index: usize,
    },
    /// Pin `lib_pin` of `symbols[symbol]` (index into its library symbol's pins).
    Pin {
        symbol: usize,
        lib_pin: usize,
    },
    SheetPin {
        sheet: usize,
        pin: usize,
    },
}

/// Connectivity of one sheet for one assignment of units (a sheet used several times with the same units
/// has the same connectivity in each instance).
#[derive(Clone, Debug, Default)]
pub struct SheetConnectivity {
    pub items: Vec<Conn>,
    /// Connection points of each item.
    pub points: Vec<Vec<IPt>>,
    /// Subgraph of each item.
    pub group_of: Vec<usize>,
    /// Items of each subgraph, in item order.
    pub groups: Vec<Vec<usize>>,
    /// Whether a subgraph is a bus.
    pub group_is_bus: Vec<bool>,
    /// Items by connection point.
    pub at_point: HashMap<IPt, Vec<usize>>,
    index: HashMap<Conn, usize>,
}

impl SheetConnectivity {
    pub fn item_index(&self, c: &Conn) -> Option<usize> {
        self.index.get(c).copied()
    }
    pub fn group(&self, c: &Conn) -> Option<usize> {
        self.item_index(c).map(|i| self.group_of[i])
    }
}

pub(crate) struct Dsu {
    parent: Vec<u32>,
}

impl Dsu {
    pub fn new(n: usize) -> Dsu {
        Dsu {
            parent: (0..n as u32).collect(),
        }
    }
    pub fn push(&mut self) -> usize {
        self.parent.push(self.parent.len() as u32);
        self.parent.len() - 1
    }
    pub fn find(&mut self, x: usize) -> usize {
        let mut r = x;
        while self.parent[r] as usize != r {
            r = self.parent[r] as usize;
        }
        let mut n = x;
        while self.parent[n] as usize != r {
            let next = self.parent[n] as usize;
            self.parent[n] = r as u32;
            n = next;
        }
        r
    }
    pub fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            // Keep the smaller index as root: roots follow item order.
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            self.parent[hi] = lo as u32;
        }
    }
}

/// Wire and bus segments bucketed on a coarse grid, for point-on-segment lookups.
struct SegmentGrid {
    cells: HashMap<(i64, i64), Vec<usize>>,
    /// Segments whose box covers more than `MAX_CELLS` cells (long diagonals, damaged coordinates):
    /// looked at by every query instead of being bucketed.
    wide: Vec<usize>,
}

const MAX_CELLS: i128 = 4096;

const CELL: i64 = 25_400; // 2.54 mm in KiCad units

impl SegmentGrid {
    fn new(items: &[Conn], points: &[Vec<IPt>]) -> SegmentGrid {
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut wide = Vec::new();
        for (i, c) in items.iter().enumerate() {
            if !matches!(c, Conn::Wire { .. } | Conn::Bus { .. }) {
                continue;
            }
            let (a, b) = (points[i][0], points[i][1]);
            let (x0, x1) = (a.x.min(b.x).div_euclid(CELL), a.x.max(b.x).div_euclid(CELL));
            let (y0, y1) = (a.y.min(b.y).div_euclid(CELL), a.y.max(b.y).div_euclid(CELL));
            if (x1 - x0 + 1) as i128 * (y1 - y0 + 1) as i128 > MAX_CELLS {
                wide.push(i);
                continue;
            }
            // Diagonal segments are rare; their whole box is bucketed.
            for x in x0..=x1 {
                for y in y0..=y1 {
                    cells.entry((x, y)).or_default().push(i);
                }
            }
        }
        SegmentGrid { cells, wide }
    }
    fn at(&self, p: IPt) -> impl Iterator<Item = usize> + '_ {
        self.cells
            .get(&(p.x.div_euclid(CELL), p.y.div_euclid(CELL)))
            .into_iter()
            .flatten()
            .chain(self.wide.iter())
            .copied()
    }
}

/// Build the connectivity of `sch`. `unit_of(symbol index)` gives the unit each symbol shows.
pub fn sheet_connectivity(
    sch: &Schematic,
    unit_of: &dyn Fn(usize) -> u32,
    aliases: &Aliases,
) -> SheetConnectivity {
    let mut items = Vec::new();
    let mut points: Vec<Vec<IPt>> = Vec::new();
    let mut is_bus: Vec<bool> = Vec::new();
    // Pins of electrical type no_connect connect to nothing, not even a pin end on them (KiCad 10,
    // tests/fixtures/probes/nc_pin).
    let mut isolated: Vec<bool> = Vec::new();
    let mut bus_segments: Vec<(IPt, IPt)> = Vec::new();

    for (li, line) in sch.lines.iter().enumerate() {
        for s in 0..line.points.len().saturating_sub(1) {
            let a = line.points[s].iu();
            let b = line.points[s + 1].iu();
            items.push(if line.bus {
                Conn::Bus {
                    line: li,
                    segment: s,
                }
            } else {
                Conn::Wire {
                    line: li,
                    segment: s,
                }
            });
            points.push(vec![a, b]);
            is_bus.push(line.bus);
            if line.bus {
                bus_segments.push((a, b));
            }
        }
    }
    for (i, e) in sch.bus_entries.iter().enumerate() {
        items.push(Conn::BusEntry { index: i });
        points.push(vec![e.at.iu(), e.end().iu()]);
        is_bus.push(false);
    }
    for (i, j) in sch.junctions.iter().enumerate() {
        items.push(Conn::Junction { index: i });
        points.push(vec![j.at.iu()]);
        is_bus.push(false); // decided below from its neighbours
    }
    for (i, n) in sch.no_connects.iter().enumerate() {
        items.push(Conn::NoConnect { index: i });
        points.push(vec![n.at.iu()]);
        is_bus.push(false);
    }
    for (i, l) in sch.labels.iter().enumerate() {
        items.push(Conn::Label { index: i });
        points.push(vec![l.at.iu()]);
        is_bus.push(l.kind != LabelKind::Directive && parse_bus(&l.text, aliases).is_some());
    }
    for (si, sym) in sch.symbols.iter().enumerate() {
        let Some(lib) = sch.lib_of(sym) else {
            continue;
        };
        for p in placed_pins(lib, sym, unit_of(si)) {
            items.push(Conn::Pin {
                symbol: si,
                lib_pin: p.lib_pin,
            });
            points.push(vec![p.end_iu]);
            is_bus.push(false);
            isolated.resize(items.len(), false);
            let pin = &lib.pins[p.lib_pin];
            let ty = match sym.alternate_of(&pin.number) {
                Some(alt) => pin
                    .alternates
                    .iter()
                    .find(|a| a.name == alt)
                    .map_or(pin.electrical_type.as_str(), |a| a.electrical_type.as_str()),
                None => pin.electrical_type.as_str(),
            };
            isolated[items.len() - 1] = ty == "no_connect";
        }
    }
    for (si, sheet) in sch.sheets.iter().enumerate() {
        for (pi, pin) in sheet.pins.iter().enumerate() {
            items.push(Conn::SheetPin { sheet: si, pin: pi });
            points.push(vec![pin.at.iu()]);
            is_bus.push(parse_bus(&pin.name, aliases).is_some());
        }
    }

    let mut at_point: HashMap<IPt, Vec<usize>> = HashMap::with_capacity(items.len() * 2);
    for (i, pts) in points.iter().enumerate() {
        for &p in pts {
            let v = at_point.entry(p).or_default();
            if v.last() != Some(&i) {
                v.push(i);
            }
        }
    }
    // A junction sits on the bus layer when a bus item meets it.
    for (i, c) in items.iter().enumerate() {
        if let Conn::Junction { .. } = c {
            let p = points[i][0];
            is_bus[i] = at_point[&p].iter().any(|&o| o != i && is_bus[o]);
        }
    }

    isolated.resize(items.len(), false);
    let mut dsu = Dsu::new(items.len());
    for (p, list) in &at_point {
        if list.len() < 2 {
            continue;
        }
        let has_entry = list
            .iter()
            .any(|&i| matches!(items[i], Conn::BusEntry { .. }));
        let bus_here = has_entry && bus_segments.iter().any(|&(a, b)| on_segment(*p, a, b));
        let mut first_net: Option<usize> = None;
        let mut first_bus: Option<usize> = None;
        for &i in list {
            if isolated[i] {
                continue;
            }
            if is_bus[i] {
                match first_bus {
                    None => first_bus = Some(i),
                    Some(f) => dsu.union(f, i),
                }
            } else {
                if bus_here && matches!(items[i], Conn::BusEntry { .. }) {
                    continue;
                }
                match first_net {
                    None => first_net = Some(i),
                    Some(f) => dsu.union(f, i),
                }
            }
        }
    }

    // Labels, junctions and sheet pins whose point lies inside a wire or bus segment (not at its ends) join
    // that segment. Pins, wire ends, no-connect flags and bus entries do not (each measured with kicad-cli).
    let grid = SegmentGrid::new(&items, &points);
    for (i, c) in items.iter().enumerate() {
        if !matches!(
            c,
            Conn::Label { .. } | Conn::Junction { .. } | Conn::SheetPin { .. }
        ) {
            continue;
        }
        for &p in &points[i] {
            // A label inside a single line does not join it when a pin or a no-connect flag shares its
            // point; with two or more lines through the point (ends included) it joins them all
            // (`updateItemConnectivity`'s overlapping-label rule; tests/fixtures/probes/label_interior).
            if let Conn::Label { .. } = c {
                let mut through: Vec<usize> = grid
                    .at(p)
                    .filter(|&seg| on_segment(p, points[seg][0], points[seg][1]))
                    .collect();
                through.sort_unstable();
                through.dedup();
                let blocked = at_point.get(&p).is_some_and(|v| {
                    v.iter()
                        .any(|&o| matches!(items[o], Conn::Pin { .. } | Conn::NoConnect { .. }))
                });
                if through.len() < 2 && blocked {
                    continue;
                }
            }
            for seg in grid.at(p) {
                if seg == i || is_bus[seg] != is_bus[i] {
                    continue;
                }
                let (a, b) = (points[seg][0], points[seg][1]);
                if p != a && p != b && on_segment(p, a, b) {
                    dsu.union(seg, i);
                }
            }
        }
    }

    let mut group_of = vec![usize::MAX; items.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_is_bus = Vec::new();
    let mut root_group: HashMap<usize, usize> = HashMap::new();
    for (i, slot) in group_of.iter_mut().enumerate() {
        let r = dsu.find(i);
        let g = *root_group.entry(r).or_insert_with(|| {
            groups.push(Vec::new());
            group_is_bus.push(is_bus[r]);
            groups.len() - 1
        });
        *slot = g;
        groups[g].push(i);
    }
    let index = items.iter().enumerate().map(|(i, c)| (*c, i)).collect();
    SheetConnectivity {
        items,
        points,
        group_of,
        groups,
        group_is_bus,
        at_point,
        index,
    }
}
