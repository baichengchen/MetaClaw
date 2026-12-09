//! Text of new schematic items as KiCad 10 writes them (element order and default values taken from files
//! eeschema 10.0 saved: KiCad's demos `complex_hierarchy`, `video`, a `kicad-cli sch upgrade` of a generator-written
//! sheet). The text is one line; inserting it with `Layout::Kicad` gives KiCad's whitespace.

use metaclaw_kicad::{SCHEMATIC_DECIMALS, format_kicad_number, quote_kicad_string};

use crate::edit::command::NewLabelKind;
use crate::geom::Pt;

/// A length on the schematic grid (100 nm).
pub fn n(v: f64) -> String {
    format_kicad_number(v, Some(SCHEMATIC_DECIMALS)).unwrap_or_else(|| "0".into())
}

/// An angle, written unrounded.
pub fn a(v: f64) -> String {
    format_kicad_number(v, None).unwrap_or_else(|| "0".into())
}

pub fn q(s: &str) -> String {
    quote_kicad_string(s)
}

pub fn at2(p: Pt) -> String {
    format!("(at {} {})", n(p.x), n(p.y))
}

pub fn at3(p: Pt, angle: f64) -> String {
    format!("(at {} {} {})", n(p.x), n(p.y), a(angle))
}

const FONT: &str = "(font (size 1.27 1.27))";

pub fn wire(from: Pt, to: Pt, bus: bool, uuid: &str) -> String {
    format!(
        "({} (pts (xy {} {}) (xy {} {})) (stroke (width 0) (type default)) (uuid {}))",
        if bus { "bus" } else { "wire" },
        n(from.x),
        n(from.y),
        n(to.x),
        n(to.y),
        q(uuid)
    )
}

pub fn junction(at: Pt, uuid: &str) -> String {
    format!(
        "(junction {} (diameter 0) (color 0 0 0 0) (uuid {}))",
        at2(at),
        q(uuid)
    )
}

pub fn no_connect(at: Pt, uuid: &str) -> String {
    format!("(no_connect {} (uuid {}))", at2(at), q(uuid))
}

/// KiCad's horizontal justification of a label at `angle`: text runs right of the anchor at 0 and 90,
/// left of it at 180 and 270 (measured over every KiCad-written label of KiCad's demos).
pub fn label_h_justify(angle: f64) -> &'static str {
    let a = angle.rem_euclid(360.0).round() as i64;
    if a == 180 || a == 270 {
        "right"
    } else {
        "left"
    }
}

pub fn label(
    kind: NewLabelKind,
    text: &str,
    at: Pt,
    angle: f64,
    shape: &str,
    uuid: &str,
) -> String {
    let j = label_h_justify(angle);
    match kind {
        NewLabelKind::Local => format!(
            "(label {} {} (effects {FONT} (justify {j} bottom)) (uuid {}))",
            q(text),
            at3(at, angle),
            q(uuid)
        ),
        NewLabelKind::Global => format!(
            "(global_label {} (shape {shape}) {} (fields_autoplaced yes) (effects {FONT} (justify {j})) \
             (uuid {}) (property \"Intersheetrefs\" \"${{INTERSHEET_REFS}}\" {} (hide yes) (show_name no) \
             (do_not_autoplace no) (effects {FONT} (justify {j}))))",
            q(text),
            at3(at, angle),
            q(uuid),
            at3(at, 0.0)
        ),
        NewLabelKind::Hierarchical => format!(
            "(hierarchical_label {} (shape {shape}) {} (effects {FONT} (justify {j})) (uuid {}))",
            q(text),
            at3(at, angle),
            q(uuid)
        ),
    }
}

pub fn text(text: &str, at: Pt, angle: f64, uuid: &str) -> String {
    format!(
        "(text {} (exclude_from_sim no) {} (effects {FONT} (justify left bottom)) (uuid {}))",
        q(text),
        at3(at, angle),
        q(uuid)
    )
}

/// A field added to a placed symbol.
pub fn property(name: &str, value: &str, at: Pt, hidden: bool) -> String {
    format!(
        "(property {} {} {}{} (show_name no) (do_not_autoplace no) (effects {FONT}))",
        q(name),
        q(value),
        at3(at, 0.0),
        if hidden { " (hide yes)" } else { "" }
    )
}

/// A sheet pin; `angle` 180 on the left edge, 0 on the right edge.
pub fn sheet_pin(name: &str, shape: &str, at: Pt, angle: f64, uuid: &str) -> String {
    let j = if angle.rem_euclid(360.0).round() as i64 == 0 {
        "right"
    } else {
        "left"
    };
    format!(
        "(pin {} {shape} {} (uuid {}) (effects {FONT} (justify {j})))",
        q(name),
        at3(at, angle),
        q(uuid)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_text() {
        assert_eq!(n(60.96), "60.96");
        assert_eq!(n(1.000_04), "1");
        assert_eq!(n(-0.000_01), "0");
        assert_eq!(a(90.0), "90");
        assert_eq!(
            wire(Pt::new(1.0, 2.0), Pt::new(3.0, 2.0), false, "u"),
            "(wire (pts (xy 1 2) (xy 3 2)) (stroke (width 0) (type default)) (uuid \"u\"))"
        );
        assert_eq!(label_h_justify(270.0), "right");
        assert_eq!(label_h_justify(90.0), "left");
    }
}
