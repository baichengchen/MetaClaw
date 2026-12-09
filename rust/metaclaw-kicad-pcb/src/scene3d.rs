//! The 3D description of a board: outline with holes, z of every copper layer, drills with plating and
//! span, footprint bodies as boxes and each footprint's 3D model references.

use crate::geom::{BBox, Placement, Pt};
use crate::layers::LayerIdx;
use crate::model::{Board, Footprint, ItemKind, ItemRef, Model3d, PadKind, Shape, Side};
use crate::outline::OutlinePolygon;
use crate::stackup::StackKind;

#[derive(Clone, Debug, PartialEq)]
pub struct LayerZ {
    pub layer: Option<LayerIdx>,
    pub name: String,
    pub z_bottom: f64,
    pub z_top: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HoleOf {
    Via,
    Pad,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Drill3d {
    pub item: u32,
    pub of: HoleOf,
    pub at: Pt,
    pub width: f64,
    pub height: f64,
    /// Slot orientation (degrees, as the pad's).
    pub angle: f64,
    pub plated: bool,
    pub z_bottom: f64,
    pub z_top: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodySource {
    /// Box around the fabrication-layer drawing of the footprint's side.
    Fab,
    /// Box around the courtyard.
    Courtyard,
    /// Box around the pads.
    Pads,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub footprint: u32,
    /// Corners in board coordinates (a box in the footprint's frame, turned with it).
    pub corners: [Pt; 4],
    /// z of the board surface the part sits on (top of F.Mask or bottom of B.Mask).
    pub z_base: f64,
    /// Estimated height (mm); the body grows away from the board: +z on the front, -z on the back.
    pub height: f64,
    pub side: Side,
    pub source: BodySource,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FootprintModels {
    pub footprint: u32,
    pub at: Pt,
    pub rotation: f64,
    pub side: Side,
    pub z_base: f64,
    pub models: Vec<Model3d>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Scene3d {
    pub outline: Vec<OutlinePolygon>,
    /// Laminate from the lower face of the bottom copper to the upper face of the top copper.
    pub z_bottom: f64,
    pub z_top: f64,
    /// Including solder mask.
    pub total_thickness: f64,
    pub copper: Vec<LayerZ>,
    pub masks: Vec<LayerZ>,
    pub stack_assumed: bool,
    pub drills: Vec<Drill3d>,
    pub bodies: Vec<Body>,
    pub models: Vec<FootprintModels>,
}

/// Height estimate for a footprint body (no height exists in a board file): imperial chip packages named
/// in the footprint (`_0402_`, `C_0603`, ...) get their typical body height (01005 0.13, 0201 0.3, 0402
/// 0.5, 0603 0.8, 0805 1.0, 1206 1.1, 1210 1.6, 1812 1.6, 2010 0.6, 2512 0.6 mm); any other part gets
/// 0.4 x the shorter side of its box, clamped to 0.2 .. 2.5 mm.
pub fn body_height(lib_id: &str, w: f64, h: f64) -> f64 {
    const CHIPS: [(&str, f64); 10] = [
        ("01005", 0.13),
        ("0201", 0.3),
        ("0402", 0.5),
        ("0603", 0.8),
        ("0805", 1.0),
        ("1206", 1.1),
        ("1210", 1.6),
        ("1812", 1.6),
        ("2010", 0.6),
        ("2512", 0.6),
    ];
    let name = lib_id.rsplit(':').next().unwrap_or(lib_id);
    for (code, height) in CHIPS {
        if name
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok == code)
        {
            return height;
        }
    }
    (0.4 * w.min(h)).clamp(0.2, 2.5)
}

fn local_box(board: &Board, f: &Footprint, layer: Option<LayerIdx>) -> BBox {
    let mut bb = BBox::empty();
    let Some(layer) = layer else { return bb };
    for g in &board.graphics[f.graphics.start as usize..f.graphics.end as usize] {
        if g.layer == layer {
            let s: &Shape = &g.local;
            bb.union(&s.bbox());
        }
    }
    bb
}

impl Scene3d {
    pub fn build(board: &Board) -> Scene3d {
        let st = &board.stackup;
        let (z_bottom, z_top) = st.laminate_z();
        let total = st.total_thickness();
        let copper: Vec<LayerZ> = st
            .layers
            .iter()
            .filter(|l| l.kind == StackKind::Copper)
            .map(|l| LayerZ {
                layer: board.layers.get(&l.name),
                name: l.name.clone(),
                z_bottom: l.z_bottom,
                z_top: l.z_top,
            })
            .collect();
        let masks: Vec<LayerZ> = st
            .layers
            .iter()
            .filter(|l| l.kind == StackKind::Mask)
            .map(|l| LayerZ {
                layer: board.layers.get(&l.name),
                name: l.name.clone(),
                z_bottom: l.z_bottom,
                z_top: l.z_top,
            })
            .collect();
        let cz = |l: LayerIdx| {
            copper
                .iter()
                .find(|c| c.layer == Some(l))
                .map(|c| (c.z_bottom, c.z_top))
        };
        let mut drills = Vec::new();
        for (i, v) in board.vias.iter().enumerate() {
            if !board.live(ItemKind::Via, i) {
                continue;
            }
            let (a, b) = (cz(v.from), cz(v.to));
            let (zb, zt) = match (a, b) {
                (Some(a), Some(b)) => (a.0.min(b.0), a.1.max(b.1)),
                _ => (z_bottom, z_top),
            };
            drills.push(Drill3d {
                item: board.item_id(ItemRef {
                    kind: ItemKind::Via,
                    index: i as u32,
                }),
                of: HoleOf::Via,
                at: v.at,
                width: v.drill,
                height: v.drill,
                angle: 0.0,
                plated: true,
                z_bottom: zb,
                z_top: zt,
            });
        }
        for (i, p) in board.pads.iter().enumerate() {
            if !board.live(ItemKind::Pad, i) {
                continue;
            }
            if let Some(d) = p.drill.filter(|d| d.width > 0.0) {
                drills.push(Drill3d {
                    item: board.item_id(ItemRef {
                        kind: ItemKind::Pad,
                        index: i as u32,
                    }),
                    of: HoleOf::Pad,
                    at: p.pos,
                    width: d.width,
                    height: d.height,
                    angle: p.angle,
                    plated: p.kind != PadKind::NpThruHole,
                    z_bottom,
                    z_top,
                });
            }
        }
        let surface_top = total.max(z_top);
        let surface_bottom = 0.0f64.min(z_bottom);
        let mut bodies = Vec::new();
        let mut models = Vec::new();
        for (fi, f) in board.footprints.iter().enumerate() {
            if !board.live(ItemKind::Footprint, fi) {
                continue;
            }
            let back = f.side == Side::Back;
            let pick = |front: &str, rear: &str| board.layers.get(if back { rear } else { front });
            let mut source = BodySource::Fab;
            let mut bb = local_box(board, f, pick("F.Fab", "B.Fab"));
            if bb.is_empty() || bb.area() <= 0.0 {
                source = BodySource::Courtyard;
                bb = local_box(board, f, pick("F.CrtYd", "B.CrtYd"));
            }
            if bb.is_empty() || bb.area() <= 0.0 {
                source = BodySource::Pads;
                bb = BBox::empty();
                for p in &board.pads[f.pads.start as usize..f.pads.end as usize] {
                    let r = p.size.0.max(p.size.1) / 2.0;
                    bb.union(&BBox::around(p.local, r));
                }
            }
            let z_base = if back { surface_bottom } else { surface_top };
            if !bb.is_empty() && bb.area() > 0.0 {
                let pl = Placement::new(f.at, f.rotation);
                let corners = [
                    pl.apply(bb.min),
                    pl.apply(Pt::new(bb.max.x, bb.min.y)),
                    pl.apply(bb.max),
                    pl.apply(Pt::new(bb.min.x, bb.max.y)),
                ];
                bodies.push(Body {
                    footprint: fi as u32,
                    corners,
                    z_base,
                    height: body_height(&f.lib_id, bb.width(), bb.height()),
                    side: f.side,
                    source,
                });
            }
            if !f.models.is_empty() {
                models.push(FootprintModels {
                    footprint: fi as u32,
                    at: f.at,
                    rotation: f.rotation,
                    side: f.side,
                    z_base,
                    models: f.models.clone(),
                });
            }
        }
        Scene3d {
            outline: board.outline.polygons.clone(),
            z_bottom,
            z_top,
            total_thickness: total,
            copper,
            masks,
            stack_assumed: st.assumed,
            drills,
            bodies,
            models,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::body_height;

    #[test]
    fn height_rule() {
        assert_eq!(
            body_height("Capacitor_SMD:C_0402_1005Metric", 1.0, 0.5),
            0.5
        );
        assert_eq!(body_height("Resistor_SMD:R_0201_0603Metric", 0.6, 0.3), 0.3);
        assert_eq!(
            body_height("Package_QFP:LQFP-48_7x7mm_P0.5mm", 7.0, 7.0),
            2.5
        );
        assert!((body_height("Package_DFN:X", 1.0, 2.0) - 0.4).abs() < 1e-12);
    }
}
