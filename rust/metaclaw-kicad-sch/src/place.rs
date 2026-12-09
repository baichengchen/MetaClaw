//! Library geometry placed on the sheet: the pins and body of a symbol instance with its rotation and mirror.

use serde::Serialize;

use crate::geom::{IPt, Pt};
use crate::model::{LibSymbol, Symbol};

/// A pin of a placed symbol, on the sheet.
#[derive(Clone, Debug, Serialize)]
pub struct PlacedPin {
    /// Index into `LibSymbol::pins`.
    pub lib_pin: usize,
    /// Electrical end: where wires, labels, power symbols and no-connect flags attach.
    pub end: Pt,
    pub end_iu: IPt,
    /// The other end of the pin line, at the body.
    pub inner: Pt,
    /// Sheet angle of the direction from the electrical end to the body (0 right, 90 up, ..).
    pub angle: f64,
}

/// A library point (y up) of a placed symbol, in sheet millimetres.
pub fn lib_to_sheet(sym: &Symbol, p: Pt) -> Pt {
    sym.at + sym.transform.apply(Pt::new(p.x, -p.y))
}

/// The same in KiCad units, rounded as KiCad holds the library point.
pub fn lib_to_sheet_iu(sym: &Symbol, p: Pt) -> IPt {
    sym.at.iu() + sym.transform.apply_iu(IPt::from_mm(Pt::new(p.x, -p.y)))
}

/// The pins the symbol shows for `unit` and its body style.
pub fn placed_pins(lib: &LibSymbol, sym: &Symbol, unit: u32) -> Vec<PlacedPin> {
    lib.pins_of(unit, sym.body_style)
        .map(|(i, pin)| {
            let end_iu = lib_to_sheet_iu(sym, pin.at);
            let end = end_iu.mm();
            let angle = sym.transform.apply_angle(pin.angle);
            let r = angle.to_radians();
            // Sheet y grows downwards.
            let inner = Pt::new(
                end.x + pin.length * r.cos().round(),
                end.y - pin.length * r.sin().round(),
            );
            PlacedPin {
                lib_pin: i,
                end,
                end_iu,
                inner,
                angle,
            }
        })
        .collect()
}
