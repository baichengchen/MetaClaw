//! Choosing targets for edit commands in a real sheet: symbols whose pins carry labels or wires, free
//! places, unused names.

use metaclaw_kicad_sch::place::placed_pins;
use metaclaw_kicad_sch::{Pt, SchEditor, Schematic};

/// Units of the symbols of a file as its first instance shows them.
pub fn units(ed: &SchEditor, file: &str) -> Vec<u32> {
    let p = ed.project();
    match p.instances_of(file).next() {
        Some(i) => p.units(i),
        None => p.files[file].symbols.iter().map(|s| s.unit).collect(),
    }
}

/// Pin ends of symbol `i` in millimetres.
pub fn pin_ends(ed: &SchEditor, file: &str, i: usize) -> Vec<Pt> {
    let sch = &ed.project().files[file];
    let sym = &sch.symbols[i];
    let unit = units(ed, file)[i];
    sch.lib_of(sym)
        .map(|l| {
            placed_pins(l, sym, unit)
                .into_iter()
                .map(|p| p.end)
                .collect()
        })
        .unwrap_or_default()
}

fn has_label_at(sch: &Schematic, p: Pt) -> bool {
    sch.labels.iter().any(|l| l.at.iu() == p.iu())
}

fn has_wire_end_at(sch: &Schematic, p: Pt) -> bool {
    sch.lines.iter().any(|l| {
        l.points.first().is_some_and(|q| q.iu() == p.iu())
            || l.points.last().is_some_and(|q| q.iu() == p.iu())
    })
}

/// A part (not a power symbol) with at least `min_pins` pins, every pin end carrying a label (`labels`) or a
/// wire end (`!labels`); the one with the fewest pins first.
pub fn symbol_with_attachments(
    ed: &SchEditor,
    file: &str,
    labels: bool,
    min_pins: usize,
) -> Option<usize> {
    let sch = &ed.project().files[file];
    let mut best: Option<(usize, usize)> = None;
    for (i, s) in sch.symbols.iter().enumerate() {
        if s.field_value("Reference").starts_with('#')
            || sch.lib_of(s).is_none_or(|l| l.power.is_some())
        {
            continue;
        }
        let ends = pin_ends(ed, file, i);
        if ends.len() < min_pins {
            continue;
        }
        let ok = ends.iter().all(|&p| {
            if labels {
                has_label_at(sch, p)
            } else {
                has_wire_end_at(sch, p)
            }
        });
        if ok && best.is_none_or(|(n, _)| ends.len() < n) {
            best = Some((ends.len(), i));
        }
    }
    best.map(|(_, i)| i)
}

/// The largest x and y of anything placed on the sheet.
pub fn extent(sch: &Schematic) -> Pt {
    let mut m = Pt::new(0.0, 0.0);
    let mut put = |p: Pt| {
        m.x = m.x.max(p.x);
        m.y = m.y.max(p.y);
    };
    for s in &sch.symbols {
        put(s.at);
        for f in &s.fields {
            put(f.at);
        }
    }
    for l in &sch.lines {
        for &p in &l.points {
            put(p);
        }
    }
    for l in &sch.labels {
        put(l.at);
    }
    for j in &sch.junctions {
        put(j.at);
    }
    for x in &sch.no_connects {
        put(x.at);
    }
    for s in &sch.sheets {
        put(s.at + s.size);
    }
    for t in &sch.texts {
        put(t.at);
    }
    m
}

/// A grid point right of everything on the sheet (nothing connects there).
pub fn free_point(sch: &Schematic, dy: f64) -> Pt {
    let e = extent(sch);
    let g = 2.54;
    Pt::new(
        ((e.x + 50.8) / g).round() * g,
        ((25.4 + dy) / g).round() * g,
    )
}

/// A move vector that takes symbol `i` (and its pins) right of everything on the sheet, on the 1.27 grid.
pub fn clear_move(ed: &SchEditor, file: &str, i: usize) -> Pt {
    let sch = &ed.project().files[file];
    let e = extent(sch);
    let s = sch.symbols[i].at;
    let min_x = pin_ends(ed, file, i)
        .iter()
        .map(|p| p.x)
        .fold(s.x, f64::min);
    let dx = ((e.x - min_x + 76.2) / 1.27).round() * 1.27;
    Pt::new(dx, 0.0)
}
