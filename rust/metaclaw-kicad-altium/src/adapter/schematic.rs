//! `metaclaw_kicad_sch::Project` (hierarchy with per-instance paths) -> [`KicadSchematic`], FLATTENED: one sheet per
//! sheet instance, root first, in the hierarchy's order. Library bodies and pins keep KiCad's library convention
//! (mm, y up, pin position = electrical end, pin angle = direction from the end into the body); everything placed on
//! a sheet is in sheet millimetres (y down), absolute.
//!
//! The link key of a symbol, `<KSheet::path><symbol uuid>`, equals the `(path ..)` KiCad writes into the board's
//! footprint for it (`/<sheet uuid>/.../<symbol uuid>`, the root uuid left out), so Altium's component links match.

use std::collections::BTreeMap;

use metaclaw_kicad_sch::model::{Field, Graphic, LabelKind, LibSymbol, PowerKind, Shape};
use metaclaw_kicad_sch::{Conn, Mirror, Project, Transform, build_netlist};

use crate::kicad_sch::*;

/// Counts of what the flattening left out or changed, by kind (reported as notes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SchematicSkips {
    pub counts: BTreeMap<String, usize>,
}

impl SchematicSkips {
    fn add(&mut self, what: &str) {
        *self.counts.entry(what.to_string()).or_insert(0) += 1;
    }
}

/// The instance path in the footprint form: `/` for the root, `/<sheet uuid>/../` below it.
pub fn link_sheet_path(project: &Project, instance: usize) -> String {
    let path = &project.instances[instance].path;
    let root = format!("/{}", project.root_uuid);
    let rest = path.strip_prefix(&root).unwrap_or(path.as_str());
    let rest = rest.trim_end_matches('/');
    if rest.is_empty() {
        "/".to_string()
    } else {
        format!("{rest}/")
    }
}

fn xy(p: metaclaw_kicad_sch::Pt) -> Mm {
    [p.x, p.y]
}

fn sym_graphic(g: &Graphic) -> Option<KSymGraphic> {
    let filled = g.fill.kind != "none" && !g.fill.kind.is_empty();
    Some(match &g.shape {
        Shape::Polyline { points } => KSymGraphic::Polyline {
            points: points.iter().map(|p| xy(*p)).collect(),
            filled,
        },
        Shape::Bezier { points } => {
            // a cubic as a polyline of 16 pieces (Altium's ASCII bezier form was not measured)
            if points.len() == 4 {
                let pts: Vec<Mm> = (0..=16)
                    .map(|i| {
                        let t = i as f64 / 16.0;
                        let u = 1.0 - t;
                        let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                        [
                            a * points[0].x + b * points[1].x + c * points[2].x + d * points[3].x,
                            a * points[0].y + b * points[1].y + c * points[2].y + d * points[3].y,
                        ]
                    })
                    .collect();
                KSymGraphic::Polyline {
                    points: pts,
                    filled,
                }
            } else {
                KSymGraphic::Polyline {
                    points: points.iter().map(|p| xy(*p)).collect(),
                    filled,
                }
            }
        }
        Shape::Rectangle { start, end } => KSymGraphic::Rectangle {
            start: xy(*start),
            end: xy(*end),
            filled,
        },
        Shape::Circle { center, radius } => KSymGraphic::Circle {
            center: xy(*center),
            radius: *radius,
            filled,
        },
        Shape::Arc { start, mid, end } => KSymGraphic::Arc {
            start: xy(*start),
            mid: xy(*mid),
            end: xy(*end),
        },
        Shape::Text {
            text, at, angle, ..
        } => KSymGraphic::Text {
            at: xy(*at),
            text: text.clone(),
            rotation: *angle,
        },
    })
}

/// Library body and pins of a symbol for one body style, every unit (the writer gives each placed unit all parts).
fn library(lib: &LibSymbol, body_style: u32) -> (Vec<KSymBody>, Vec<KSymPin>) {
    let style_ok = |s: u32| s == 0 || s == body_style;
    let body = lib
        .graphics
        .iter()
        .filter(|g| style_ok(g.body_style))
        .filter_map(|g| {
            sym_graphic(g).map(|graphic| KSymBody {
                unit: g.unit,
                graphic,
            })
        })
        .collect();
    let pins = lib
        .pins
        .iter()
        .filter(|p| style_ok(p.body_style))
        .map(|p| KSymPin {
            number: p.shown_number().to_string(),
            name: p.shown_name().to_string(),
            unit: p.unit,
            at: xy(p.at),
            angle: p.angle,
            length: p.length,
            electrical: p.electrical_type.clone(),
            hidden: p.hidden,
            name_visible: !lib.pin_names_hidden
                && !p.name_style.hidden
                && !p.shown_name().is_empty(),
            number_visible: !lib.pin_numbers_hidden && !p.number_style.hidden,
            name_size: text_height(p.name_style.height),
            number_size: text_height(p.number_style.height),
        })
        .collect();
    (body, pins)
}

/// Whether a library symbol drives a net name as a power symbol (KiCad: a power symbol whose pin is a power
/// input). `PWR_FLAG` (power output pin) is a power symbol that names nothing.
fn is_power_port(lib: &LibSymbol) -> bool {
    lib.power.is_some() && lib.pins.iter().any(|p| p.electrical_type == "power_in")
}

/// How KiCad draws a symbol field: `(drawn angle 0 | 90, h_justify, v_justify)` in the drawn text's reading frame.
///
/// KiCad keeps a field's angle and justification in the symbol's own (untransformed) frame and its position as
/// drawn. It turns the text with a symbol rotated by 90 or 270 (`SCH_FIELD::GetDrawRotation`), and it draws the
/// text centred in the field's box after that box went through the symbol's rotation and mirror about the anchor
/// (`SCH_FIELD::GetBoundingBox`, the painter's "use no justification" rule): so a left-justified field of a
/// mirrored symbol extends to the left of its anchor, and the default (centred) field stays centred.
pub fn field_placement(f: &Field, t: &Transform) -> (f64, i8, i8) {
    // reading direction and glyph-up direction of a text angle, sheet coordinates (y down)
    let axes = |vertical: bool| -> ([i32; 2], [i32; 2]) {
        if vertical {
            ([0, -1], [-1, 0])
        } else {
            ([1, 0], [0, -1])
        }
    };
    let own_vertical = (f.angle.rem_euclid(180.0) - 90.0).abs() < 45.0;
    let (along, up) = axes(own_vertical);
    // from the anchor to the centre of the text box, in half text lengths / heights
    let hs = -(f.style.h_justify.signum() as i32);
    let vs = f.style.v_justify.signum() as i32;
    let c0 = [hs * along[0] + vs * up[0], hs * along[1] + vs * up[1]];
    let c = [t.x1 * c0[0] + t.y1 * c0[1], t.x2 * c0[0] + t.y2 * c0[1]];
    let drawn_vertical = own_vertical != (t.y1 != 0);
    let (along, up) = axes(drawn_vertical);
    let sa = c[0] * along[0] + c[1] * along[1];
    let su = c[0] * up[0] + c[1] * up[1];
    (
        if drawn_vertical { 90.0 } else { 0.0 },
        -(sa.signum() as i8),
        su.signum() as i8,
    )
}

/// A KiCad text height, mm (KiCad's default where the file gives none).
fn text_height(h: f64) -> f64 {
    if h > 0.0 { h } else { KICAD_TEXT_MM }
}

fn mirror_word(m: Option<Mirror>) -> String {
    match m {
        Some(Mirror::X) => "x".into(),
        Some(Mirror::Y) => "y".into(),
        None => String::new(),
    }
}

/// The flattened schematic of a project.
pub fn kicad_schematic_from_project(
    project: &Project,
    project_name: &str,
) -> (KicadSchematic, SchematicSkips) {
    let mut skips = SchematicSkips::default();
    let mut sheets = Vec::new();
    // KiCad's resolved net names, given to every label and sheet pin so the Altium nets carry KiCad's names
    let netlist = build_netlist(project);
    // child instance of each (parent instance, sheet symbol index)
    let mut child_of: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (i, inst) in project.instances.iter().enumerate() {
        if let (Some(p), Some(s)) = (inst.parent, inst.sheet_symbol) {
            child_of.insert((p, s), i);
        }
    }
    for (ii, inst) in project.instances.iter().enumerate() {
        let sch = project.schematic(ii);
        let path = link_sheet_path(project, ii);
        let mut ks = KSheet {
            path: path.clone(),
            path_names: inst.human_path.clone(),
            name: inst.name.clone(),
            file: inst.file.clone(),
            paper: [sch.paper.width, sch.paper.height],
            title_block: KTitleBlock {
                title: sch.title_block.title.clone(),
                date: sch.title_block.date.clone(),
                rev: sch.title_block.rev.clone(),
                company: sch.title_block.company.clone(),
                comments: sch.title_block.comments.clone(),
            },
            page: inst.page.clone(),
            symbols: vec![],
            wires: vec![],
            buses: vec![],
            bus_entries: vec![],
            junctions: vec![],
            no_connects: vec![],
            labels: vec![],
            sheet_symbols: vec![],
            texts: vec![],
            graphics: vec![],
        };
        for sym in &sch.symbols {
            let Some(lib) = sch.lib_of(sym) else {
                skips.add("symbols whose library symbol is missing from lib_symbols (not written)");
                continue;
            };
            let (reference, unit) = sym.reference_for(&inst.path);
            let power = lib.power.is_some();
            if power && !is_power_port(lib) {
                // PWR_FLAG and other power symbols without a power input: Altium has no power flag; a No-ERC mark
                // at its pin keeps the place marked (KiCad's flag only silences its electrical rule check)
                if let Some((_, p)) = lib.pins_of(unit, sym.body_style.max(1)).next() {
                    let end = metaclaw_kicad_sch::place::lib_to_sheet(sym, p.at);
                    ks.no_connects.push(xy(end));
                }
                skips.add("power flags (power symbols without a power input pin; written as No-ERC marks)");
                continue;
            }
            if power && lib.power == Some(PowerKind::Local) {
                // KiCad 10 local power: a net name on this sheet only -> a local label at its pin
                if let Some(p) = lib.pins_of(unit, sym.body_style.max(1)).next() {
                    let end = metaclaw_kicad_sch::place::lib_to_sheet(sym, p.1.at);
                    ks.labels.push(KLabel {
                        kind: "local".into(),
                        text: sym.shown_field("Value", &inst.path),
                        at: xy(end),
                        rotation: 0.0,
                        shape: String::new(),
                        net: String::new(),
                        size: KICAD_TEXT_MM,
                    });
                    skips.add("local power symbols (written as local labels)");
                }
                continue;
            }
            let (body, pins) = library(lib, sym.body_style.max(1));
            let fields = sym
                .fields
                .iter()
                .map(|f| (f, field_placement(f, &sym.transform)))
                .map(|(f, placed)| KField {
                    name: f.name.clone(),
                    value: if f.name == "Reference" {
                        reference.to_string()
                    } else {
                        sym.shown_field(&f.name, &inst.path)
                    },
                    at: xy(f.at),
                    rotation: placed.0,
                    visible: !f.style.hidden,
                    h_justify: placed.1,
                    v_justify: placed.2,
                    size: text_height(f.style.height),
                })
                .collect();
            ks.symbols.push(KSymbol {
                lib_id: sym.lib_id.clone(),
                uuid: sym.uuid.clone(),
                reference: reference.to_string(),
                value: sym.shown_field("Value", &inst.path),
                footprint: sym.field_value("Footprint").to_string(),
                unit,
                unit_count: lib.unit_count.max(1),
                at: xy(sym.at),
                rotation: sym.angle,
                mirror: mirror_word(sym.mirror),
                fields,
                power,
                description: sym.field_value("Description").to_string(),
                body,
                pins,
                dnp: sym.dnp,
                in_bom: sym.in_bom,
                on_board: sym.on_board,
            });
        }
        for l in &sch.lines {
            let pts: Vec<Mm> = l.points.iter().map(|p| xy(*p)).collect();
            if l.bus {
                ks.buses.push(pts);
            } else {
                ks.wires.push(pts);
            }
        }
        for e in &sch.bus_entries {
            ks.bus_entries.push(KBusEntry {
                at: xy(e.at),
                size: xy(e.size),
            });
        }
        ks.junctions = sch.junctions.iter().map(|j| xy(j.at)).collect();
        ks.no_connects
            .extend(sch.no_connects.iter().map(|n| xy(n.at)));
        for (li, l) in sch.labels.iter().enumerate() {
            let kind = match l.kind {
                LabelKind::Local => "local",
                LabelKind::Global => "global",
                LabelKind::Hierarchical => "hierarchical",
                LabelKind::Directive => {
                    skips.add("net class flags (directive labels; not written)");
                    continue;
                }
            };
            ks.labels.push(KLabel {
                kind: kind.into(),
                text: l.text.clone(),
                at: xy(l.at),
                rotation: l.angle,
                shape: l.shape.clone().unwrap_or_default(),
                net: netlist
                    .net_name_of(ii, &Conn::Label { index: li })
                    .unwrap_or_default()
                    .to_string(),
                size: text_height(l.style.height),
            });
        }
        for (si, s) in sch.sheets.iter().enumerate() {
            let Some(&child) = child_of.get(&(ii, si)) else {
                skips.add("sheet symbols whose file is not in the hierarchy (not written)");
                continue;
            };
            let pins = s
                .pins
                .iter()
                .enumerate()
                .map(|(pi, p)| {
                    let a = p.angle.rem_euclid(360.0).round() as i64;
                    let side = match a {
                        0 => "right",
                        90 => "top",
                        270 => "bottom",
                        _ => "left",
                    };
                    KSheetPin {
                        name: p.name.clone(),
                        at: xy(p.at),
                        side: side.into(),
                        shape: p.shape.clone(),
                        net: netlist
                            .net_name_of(ii, &Conn::SheetPin { sheet: si, pin: pi })
                            .unwrap_or_default()
                            .to_string(),
                    }
                })
                .collect();
            ks.sheet_symbols.push(KSheetSymbol {
                at: xy(s.at),
                size: xy(s.size),
                name: project.instances[child].name.clone(),
                child_path: link_sheet_path(project, child),
                pins,
            });
        }
        for t in &sch.texts {
            ks.texts.push(KSchText {
                text: t.text.clone(),
                at: xy(t.at),
                rotation: t.angle,
                box_size: None,
                size: text_height(t.style.height),
            });
        }
        for t in &sch.text_boxes {
            ks.texts.push(KSchText {
                text: t.text.clone(),
                at: xy(t.at),
                rotation: t.angle,
                box_size: Some(xy(t.size)),
                size: text_height(t.style.height),
            });
        }
        for g in &sch.graphics {
            if let Some(kg) = sym_graphic(g) {
                ks.graphics.push(kg);
            }
        }
        for _ in &sch.images {
            skips.add("images (not written)");
        }
        sheets.push(ks);
    }
    (
        KicadSchematic {
            schema: KICAD_SCH_SCHEMA.to_string(),
            project_name: project_name.to_string(),
            sheets,
        },
        skips,
    )
}
