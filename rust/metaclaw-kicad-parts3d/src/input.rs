//! The input of a parts scene (INTERFACE.md 2.1, 2.3): one record per footprint, its pads, and the typed
//! arrays that carry them between WebAssembly modules.

use std::ops::Range;

use crate::PARTS3D_VERSION;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadKind3 {
    Smd = 0,
    Tht = 1,
    Npth = 2,
    Connect = 3,
}

impl PadKind3 {
    pub fn from_u8(v: u8) -> Option<PadKind3> {
        Some(match v {
            0 => PadKind3::Smd,
            1 => PadKind3::Tht,
            2 => PadKind3::Npth,
            3 => PadKind3::Connect,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadShape3 {
    Circle = 0,
    Rect = 1,
    Oval = 2,
    Trapezoid = 3,
    RoundRect = 4,
    Custom = 5,
}

impl PadShape3 {
    pub fn from_u8(v: u8) -> Option<PadShape3> {
        Some(match v {
            0 => PadShape3::Circle,
            1 => PadShape3::Rect,
            2 => PadShape3::Oval,
            3 => PadShape3::Trapezoid,
            4 => PadShape3::RoundRect,
            5 => PadShape3::Custom,
            _ => return None,
        })
    }
}

/// `PAD_NUMBER` bits (INTERFACE.md 2.3).
pub mod pad_number {
    /// The number is `1`.
    pub const ONE: u8 = 1;
    /// The number is `A1`.
    pub const A1: u8 = 2;
    /// Mechanical: empty, `MP`, `SH`, `S`, `MH`, or not of the form digits / letters+digits.
    pub const MECHANICAL: u8 = 4;
    /// Purely numeric.
    pub const NUMERIC: u8 = 8;
}

/// `PART_ATTR` bits (INTERFACE.md 2.3). Bits 8 and 16 do not change what is drawn in v1.
pub mod part_attr {
    pub const SMD: u8 = 1;
    pub const THROUGH_HOLE: u8 = 2;
    pub const BOARD_ONLY: u8 = 4;
    /// Every model hidden (and at least one model).
    pub const MODELS_HIDDEN: u8 = 8;
    pub const DNP: u8 = 16;
}

/// The `PAD_NUMBER` bits of a pad number as written.
pub fn pad_number_bits(n: &str) -> u8 {
    let mut b = 0;
    if n == "1" {
        b |= pad_number::ONE;
    }
    if n.eq_ignore_ascii_case("A1") {
        b |= pad_number::A1;
    }
    let numeric = !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit());
    if numeric {
        b |= pad_number::NUMERIC;
    }
    let letters = n.bytes().take_while(|c| c.is_ascii_alphabetic()).count();
    let letters_digits =
        letters > 0 && letters < n.len() && n.bytes().skip(letters).all(|c| c.is_ascii_digit());
    let named = ["MP", "SH", "S", "MH"]
        .iter()
        .any(|m| n.eq_ignore_ascii_case(m));
    if n.is_empty() || named || !(numeric || letters_digits) {
        b |= pad_number::MECHANICAL;
    }
    b
}

#[derive(Clone, Debug, PartialEq)]
pub struct PadIn {
    /// Part frame: `Pad.local` (the hole centre for drilled pads); `Pad.offset` ignored in v1.
    pub at: [f64; 2],
    pub size: [f64; 2],
    /// Part frame: pad.angle - footprint rotation, in [0, 360).
    pub angle: f64,
    /// [0, 0] when none.
    pub drill: [f64; 2],
    /// Roundrect ratio, 0 when none.
    pub rratio: f64,
    pub kind: PadKind3,
    pub shape: PadShape3,
    /// Bit 0 front copper, bit 1 back copper, bit 2 an inner copper layer.
    pub layers: u8,
    /// `PAD_NUMBER` bits.
    pub number: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PartIn {
    pub item: u32,
    /// "Nick:Name" as written.
    pub lib_id: String,
    /// The first model path whose `hide` is false (else the first), as written; "" when none.
    pub model: String,
    pub value: String,
    /// "R12".
    pub reference: String,
    pub at: [f64; 2],
    pub rotation: f64,
    /// +1 front, -1 back.
    pub side: i8,
    pub z_base: f64,
    pub z_far: f64,
    /// x0 y0 x1 y1, part frame: box of the footprint's fab graphics on its side; None when empty or of zero
    /// area.
    pub fab: Option<[f64; 4]>,
    /// The same for its courtyard graphics, unshrunk.
    pub courtyard: Option<[f64; 4]>,
    /// Into `PartsInput::pads`.
    pub pads: Range<u32>,
    /// `PART_ATTR` bits.
    pub attr: u8,
}

impl PartIn {
    /// The pads of this part (empty when the range is outside `pads`).
    pub fn pads_in<'a>(&self, pads: &'a [PadIn]) -> &'a [PadIn] {
        let (a, b) = (self.pads.start as usize, self.pads.end as usize);
        if a <= b && b <= pads.len() {
            &pads[a..b]
        } else {
            &[]
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartsInput {
    pub parts: Vec<PartIn>,
    pub pads: Vec<PadIn>,
}

/// The input arrays of INTERFACE.md 2.3 and the `strings` of its meta.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputArrays {
    pub version: u32,
    /// `[libId, model, value, reference]` per part.
    pub strings: Vec<[String; 4]>,
    /// Stride 14: x, y, rotation, side, zBase, zFar, fab x0 y0 x1 y1, courtyard x0 y0 x1 y1 (NaN when absent).
    pub in_parts: Vec<f32>,
    /// Stride 4: item, padFirst, padCount, attr.
    pub in_part_u: Vec<u32>,
    /// Stride 8: x, y, w, h, angle, drillW, drillH, rratio.
    pub in_pads: Vec<f32>,
    /// Stride 4: kind, shape, layers, number.
    pub in_pad_u8: Vec<u8>,
}

pub const IN_PARTS_STRIDE: usize = 14;
pub const IN_PART_U_STRIDE: usize = 4;
pub const IN_PADS_STRIDE: usize = 8;
pub const IN_PAD_U8_STRIDE: usize = 4;

impl InputArrays {
    /// The meta JSON: `{ "version": 1, "strings": [[libId, model, value, reference], ...] }`.
    pub fn meta_json(&self) -> String {
        serde_json::json!({ "version": self.version, "strings": self.strings }).to_string()
    }

    /// Version and strings from a meta JSON (the arrays are set separately).
    pub fn with_meta(meta: &str) -> Result<InputArrays, String> {
        let v: serde_json::Value =
            serde_json::from_str(meta).map_err(|e| format!("input meta: {e}"))?;
        let version = v
            .get("version")
            .and_then(|x| x.as_u64())
            .ok_or("input meta: no version")?;
        let mut strings = Vec::new();
        if let Some(list) = v.get("strings").and_then(|x| x.as_array()) {
            for (i, q) in list.iter().enumerate() {
                let a = q
                    .as_array()
                    .filter(|a| a.len() == 4)
                    .ok_or_else(|| format!("input meta: strings[{i}] is not a quadruple"))?;
                let s = |k: usize| a[k].as_str().unwrap_or("").to_string();
                strings.push([s(0), s(1), s(2), s(3)]);
            }
        }
        Ok(InputArrays {
            version: u32::try_from(version).unwrap_or(u32::MAX),
            strings,
            ..InputArrays::default()
        })
    }
}

fn box_f32(b: &Option<[f64; 4]>) -> [f32; 4] {
    match b {
        Some(b) => [b[0] as f32, b[1] as f32, b[2] as f32, b[3] as f32],
        None => [f32::NAN; 4],
    }
}

impl PartsInput {
    pub fn to_arrays(&self) -> InputArrays {
        let mut a = InputArrays {
            version: PARTS3D_VERSION,
            ..InputArrays::default()
        };
        // Pads are written part by part so every part's range is contiguous in the arrays.
        for p in &self.parts {
            let pads = p.pads_in(&self.pads);
            let first = (a.in_pads.len() / IN_PADS_STRIDE) as u32;
            for q in pads {
                a.in_pads.extend_from_slice(&[
                    q.at[0] as f32,
                    q.at[1] as f32,
                    q.size[0] as f32,
                    q.size[1] as f32,
                    q.angle as f32,
                    q.drill[0] as f32,
                    q.drill[1] as f32,
                    q.rratio as f32,
                ]);
                a.in_pad_u8
                    .extend_from_slice(&[q.kind as u8, q.shape as u8, q.layers, q.number]);
            }
            a.in_parts.extend_from_slice(&[
                p.at[0] as f32,
                p.at[1] as f32,
                p.rotation as f32,
                p.side as f32,
                p.z_base as f32,
                p.z_far as f32,
            ]);
            a.in_parts.extend_from_slice(&box_f32(&p.fab));
            a.in_parts.extend_from_slice(&box_f32(&p.courtyard));
            a.in_part_u
                .extend_from_slice(&[p.item, first, pads.len() as u32, p.attr as u32]);
            a.strings.push([
                p.lib_id.clone(),
                p.model.clone(),
                p.value.clone(),
                p.reference.clone(),
            ]);
        }
        a
    }

    /// The input from its arrays. Refuses (never panics): another version, lengths that do not divide by the
    /// stride or disagree in count, a pad range outside the pads, unknown enum values, non-finite numbers in a
    /// used field. A box with a NaN is absent (the arrays' marker).
    pub fn from_arrays(a: &InputArrays) -> Result<PartsInput, String> {
        if a.version != PARTS3D_VERSION {
            return Err(format!(
                "input: version {} (this crate reads {PARTS3D_VERSION})",
                a.version
            ));
        }
        let div = |name: &str, len: usize, stride: usize| -> Result<usize, String> {
            if !len.is_multiple_of(stride) {
                Err(format!(
                    "input: {name} has {len} elements, not a multiple of {stride}"
                ))
            } else {
                Ok(len / stride)
            }
        };
        let n = div("inParts", a.in_parts.len(), IN_PARTS_STRIDE)?;
        let nu = div("inPartU", a.in_part_u.len(), IN_PART_U_STRIDE)?;
        let np = div("inPads", a.in_pads.len(), IN_PADS_STRIDE)?;
        let npu = div("inPadU8", a.in_pad_u8.len(), IN_PAD_U8_STRIDE)?;
        if n != nu || n != a.strings.len() {
            return Err(format!(
                "input: {n} inParts records, {nu} inPartU records, {} strings",
                a.strings.len()
            ));
        }
        if np != npu {
            return Err(format!("input: {np} inPads records, {npu} inPadU8 records"));
        }
        let mut pads = Vec::with_capacity(np);
        for i in 0..np {
            let f = &a.in_pads[i * IN_PADS_STRIDE..(i + 1) * IN_PADS_STRIDE];
            if let Some(k) = f.iter().position(|v| !v.is_finite()) {
                return Err(format!("input: inPads record {i} field {k} is not finite"));
            }
            let u = &a.in_pad_u8[i * IN_PAD_U8_STRIDE..(i + 1) * IN_PAD_U8_STRIDE];
            let kind = PadKind3::from_u8(u[0])
                .ok_or_else(|| format!("input: inPadU8 record {i}: pad kind {}", u[0]))?;
            let shape = PadShape3::from_u8(u[1])
                .ok_or_else(|| format!("input: inPadU8 record {i}: pad shape {}", u[1]))?;
            pads.push(PadIn {
                at: [f[0] as f64, f[1] as f64],
                size: [f[2] as f64, f[3] as f64],
                angle: f[4] as f64,
                drill: [f[5] as f64, f[6] as f64],
                rratio: f[7] as f64,
                kind,
                shape,
                layers: u[2],
                number: u[3],
            });
        }
        let mut parts = Vec::with_capacity(n);
        for i in 0..n {
            let f = &a.in_parts[i * IN_PARTS_STRIDE..(i + 1) * IN_PARTS_STRIDE];
            if let Some(k) = f[..6].iter().position(|v| !v.is_finite()) {
                return Err(format!("input: inParts record {i} field {k} is not finite"));
            }
            let side = if f[3] < 0.0 { -1 } else { 1 };
            let bx = |o: usize| -> Result<Option<[f64; 4]>, String> {
                let b = &f[o..o + 4];
                if b.iter().any(|v| v.is_nan()) {
                    return Ok(None);
                }
                if b.iter().any(|v| v.is_infinite()) {
                    return Err(format!("input: inParts record {i} box at {o} is infinite"));
                }
                Ok(Some([b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64]))
            };
            let u = &a.in_part_u[i * IN_PART_U_STRIDE..(i + 1) * IN_PART_U_STRIDE];
            let (first, count) = (u[1] as u64, u[2] as u64);
            if first + count > np as u64 {
                return Err(format!(
                    "input: inPartU record {i}: pads {first}..{} outside the {np} pads",
                    first + count
                ));
            }
            let s = &a.strings[i];
            parts.push(PartIn {
                item: u[0],
                lib_id: s[0].clone(),
                model: s[1].clone(),
                value: s[2].clone(),
                reference: s[3].clone(),
                at: [f[0] as f64, f[1] as f64],
                rotation: f[2] as f64,
                side,
                z_base: f[4] as f64,
                z_far: f[5] as f64,
                fab: bx(6)?,
                courtyard: bx(10)?,
                pads: first as u32..(first + count) as u32,
                attr: (u[3] & 0xff) as u8,
            });
        }
        Ok(PartsInput { parts, pads })
    }
}

#[cfg(feature = "pcb")]
mod from_board {
    use super::*;
    use metaclaw_kicad_pcb::{BBox, Board, ItemKind, ItemRef, PadKind, PadShape, Side};

    fn local_box(
        board: &Board,
        f: &metaclaw_kicad_pcb::Footprint,
        layer: &str,
    ) -> Option<[f64; 4]> {
        let layer = board.layers.get(layer)?;
        let mut bb = BBox::empty();
        let (a, b) = (f.graphics.start as usize, f.graphics.end as usize);
        for (gi, g) in board.graphics.get(a..b).unwrap_or(&[]).iter().enumerate() {
            let r = ItemRef {
                kind: ItemKind::Graphic,
                index: (a + gi) as u32,
            };
            if g.layer == layer && board.is_live(r) {
                bb.union(&g.local.bbox());
            }
        }
        if bb.is_empty() || bb.area() <= 0.0 || !bb.area().is_finite() {
            return None;
        }
        Some([bb.min.x, bb.min.y, bb.max.x, bb.max.y])
    }

    /// [0, 360), rounded to 1e-6 degrees so that a footprint turned by an edit keeps bit-identical part-frame
    /// pad angles (KiCad stores pad angles including the footprint's rotation).
    fn norm_angle(a: f64) -> f64 {
        if !a.is_finite() {
            return 0.0;
        }
        let r = ((a.rem_euclid(360.0)) * 1e6).round() / 1e6;
        if r >= 360.0 { 0.0 } else { r }
    }

    /// Every live footprint of the board, in footprint order. `item_of(footprint index)` gives the id to carry
    /// (`|i| board.item_id(ItemRef { kind: ItemKind::Footprint, index: i as u32 })` for the crate's own ids).
    pub fn input_from_board(board: &Board, item_of: &dyn Fn(usize) -> u32) -> PartsInput {
        let st = &board.stackup;
        let (lam_bottom, lam_top) = st.laminate_z();
        let total = st.total_thickness();
        let surface_top = total.max(lam_top);
        let surface_bottom = 0.0f64.min(lam_bottom);
        let front_cu = board.layers.get("F.Cu");
        let back_cu = board.layers.get("B.Cu");
        let copper = board.layers.copper_set();
        let mut input = PartsInput::default();
        for (fi, f) in board.footprints.iter().enumerate() {
            let fr = ItemRef {
                kind: ItemKind::Footprint,
                index: fi as u32,
            };
            if !board.is_live(fr) {
                continue;
            }
            let back = f.side == Side::Back;
            let model = f
                .models
                .iter()
                .find(|m| !m.hide)
                .or(f.models.first())
                .map(|m| m.path.clone())
                .unwrap_or_default();
            let mut attr = 0u8;
            match f.attributes.kind.as_deref() {
                Some("smd") => attr |= part_attr::SMD,
                Some("through_hole") => attr |= part_attr::THROUGH_HOLE,
                _ => {}
            }
            if f.attributes.board_only {
                attr |= part_attr::BOARD_ONLY;
            }
            if !f.models.is_empty() && f.models.iter().all(|m| m.hide) {
                attr |= part_attr::MODELS_HIDDEN;
            }
            if f.attributes.dnp {
                attr |= part_attr::DNP;
            }
            let first = input.pads.len() as u32;
            let (a, b) = (f.pads.start as usize, f.pads.end as usize);
            for (k, p) in board.pads.get(a..b).unwrap_or(&[]).iter().enumerate() {
                let pr = ItemRef {
                    kind: ItemKind::Pad,
                    index: (a + k) as u32,
                };
                if !board.is_live(pr) {
                    continue;
                }
                let mut layers = 0u8;
                for l in p.layers.iter() {
                    if Some(l) == front_cu {
                        layers |= 1;
                    } else if Some(l) == back_cu {
                        layers |= 2;
                    } else if copper.contains(l) {
                        layers |= 4;
                    }
                }
                input.pads.push(PadIn {
                    at: [p.local.x, p.local.y],
                    size: [p.size.0, p.size.1],
                    angle: norm_angle(p.angle - f.rotation),
                    drill: p.drill.map(|d| [d.width, d.height]).unwrap_or([0.0, 0.0]),
                    rratio: p.roundrect_rratio.unwrap_or(0.0),
                    kind: match p.kind {
                        PadKind::Smd => PadKind3::Smd,
                        PadKind::ThruHole => PadKind3::Tht,
                        PadKind::NpThruHole => PadKind3::Npth,
                        PadKind::Connect => PadKind3::Connect,
                    },
                    shape: match p.shape {
                        PadShape::Circle => PadShape3::Circle,
                        PadShape::Rect => PadShape3::Rect,
                        PadShape::Oval => PadShape3::Oval,
                        PadShape::Trapezoid => PadShape3::Trapezoid,
                        PadShape::RoundRect => PadShape3::RoundRect,
                        PadShape::Custom => PadShape3::Custom,
                    },
                    layers,
                    number: pad_number_bits(&p.number),
                });
            }
            let last = input.pads.len() as u32;
            let (fab, crt) = if back {
                ("B.Fab", "B.CrtYd")
            } else {
                ("F.Fab", "F.CrtYd")
            };
            input.parts.push(PartIn {
                item: item_of(fi),
                lib_id: f.lib_id.clone(),
                model,
                value: f.value.clone(),
                reference: f.reference.clone(),
                at: [f.at.x, f.at.y],
                rotation: f.rotation,
                side: if back { -1 } else { 1 },
                z_base: if back { surface_bottom } else { surface_top },
                z_far: if back { surface_top } else { surface_bottom },
                fab: local_box(board, f, fab),
                courtyard: local_box(board, f, crt),
                pads: first..last,
                attr,
            });
        }
        input
    }
}

#[cfg(feature = "pcb")]
pub use from_board::input_from_board;
