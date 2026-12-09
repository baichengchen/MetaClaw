//! `metaclaw_kicad_pcb::Board` + the project rules -> [`KicadBoard`], the writer's board input, field for field as
//! `scripts/altium_verify/kicad_board_json.py` fills it from pcbnew (that route is the one measured 16 / 16 in
//! Altium Designer 24). Where pcbnew reports a value it derives itself (a text's drawn box, the union of a custom
//! pad's primitives, its `*.Cu` set of all 32 copper layers) this module gives the model's equivalent and the
//! acceptance test lists the difference with its reason (`tests/adapter.rs`).

use std::collections::{BTreeMap, HashMap};

use metaclaw_kicad::Document;
use metaclaw_kicad_pcb::{
    Board, ItemKind, LayerIdx, LayerSet, PadKind, PadOutline, PadShape, ProjectRules, Scene3d,
    Shape, StackKind, TextKind, ViaKind, pad_outline,
};
use metaclaw_kicad_project::ProjectSettings;

use crate::kicad_board::*;

/// Chord tolerance of the polygons this module computes (custom pad primitives, bezier curves), mm: KiCad's
/// default maximum error (`max_error`, 0.005 mm).
pub const POLY_TOLERANCE: f64 = 0.005;

/// What the board adapter needs besides the model.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoardInputs<'a> {
    /// Project rules (net classes, patterns, minimums) from the `.kicad_pro`; KiCad's defaults when None.
    pub rules: Option<&'a ProjectRules>,
    /// The `.kicad_pro` settings (rule severities); none when None.
    pub settings: Option<&'a ProjectSettings>,
    /// Board name (`rx32_board`); the file stem.
    pub name: &'a str,
}

/// KiCad 10's layer id order (`PCB_LAYER_ID`), the order pcbnew's `LSET::Seq()` lists layers in.
pub fn kicad_layer_order(name: &str) -> u32 {
    let fixed = [
        ("F.Cu", 0),
        ("F.Mask", 1),
        ("B.Cu", 2),
        ("B.Mask", 3),
        ("F.SilkS", 5),
        ("B.SilkS", 7),
        ("F.Adhes", 9),
        ("B.Adhes", 11),
        ("F.Paste", 13),
        ("B.Paste", 15),
        ("Dwgs.User", 17),
        ("Cmts.User", 19),
        ("Eco1.User", 21),
        ("Eco2.User", 23),
        ("Edge.Cuts", 25),
        ("Margin", 27),
        ("B.CrtYd", 29),
        ("F.CrtYd", 31),
        ("B.Fab", 33),
        ("F.Fab", 35),
        ("Rescue", 37),
    ];
    if let Some((_, v)) = fixed.iter().find(|(n, _)| *n == name) {
        return *v;
    }
    if let Some(k) = name
        .strip_prefix("In")
        .and_then(|r| r.strip_suffix(".Cu"))
        .and_then(|r| r.parse::<u32>().ok())
    {
        return 2 * k + 2;
    }
    if let Some(k) = name
        .strip_prefix("User.")
        .and_then(|r| r.parse::<u32>().ok())
    {
        return 37 + 2 * k;
    }
    1000
}

/// KiCad 10's display name of a canonical layer name (`F.SilkS` -> `F.Silkscreen`); the layer table writes it as
/// the user name, which pcbnew does not report as one.
fn standard_display_name(canonical: &str) -> Option<&'static str> {
    Some(match canonical {
        "F.SilkS" => "F.Silkscreen",
        "B.SilkS" => "B.Silkscreen",
        "F.CrtYd" => "F.Courtyard",
        "B.CrtYd" => "B.Courtyard",
        "F.Adhes" => "F.Adhesive",
        "B.Adhes" => "B.Adhesive",
        "Dwgs.User" => "User.Drawings",
        "Cmts.User" => "User.Comments",
        "Eco1.User" => "User.Eco1",
        "Eco2.User" => "User.Eco2",
        _ => return None,
    })
}

struct Ctx<'a> {
    b: &'a Board,
    doc: &'a Document,
    skipped: BTreeMap<String, usize>,
}

impl Ctx<'_> {
    fn lname(&self, l: LayerIdx) -> String {
        self.b.layers.name(l).to_string()
    }
    fn names(&self, s: LayerSet) -> Vec<String> {
        let mut v: Vec<String> = s.iter().map(|l| self.lname(l)).collect();
        v.sort_by_key(|n| (kicad_layer_order(n), n.clone()));
        v
    }
    fn net(&self, n: u32) -> String {
        self.b
            .nets
            .get(n as usize)
            .map(|x| x.name.clone())
            .unwrap_or_default()
    }
    fn skip(&mut self, what: &str) {
        *self.skipped.entry(what.to_string()).or_insert(0) += 1;
    }
}

fn xy(p: metaclaw_kicad_pcb::Pt) -> Mm {
    [p.x, p.y]
}

/// The outer contour of the largest outline polygon as KiCad draws it ([`KicadBoard::outline_edges`]): the
/// Edge.Cuts lines and arcs the model's outline was built from, chained end to start as KiCad's outline builder
/// chains them (ends within its 0.02 mm epsilon; a piece reversed when its end meets the chain). Empty when the
/// outer ring of the largest polygon is not one closed chain of lines and arcs whose every start is a vertex of
/// that ring (circles, rectangles, polygons, curves: the tessellated ring is written).
fn exact_outline_edges(b: &Board, outline: &[KPoly]) -> Vec<KEdge> {
    use metaclaw_kicad_pcb::outline::CHAIN_EPSILON;
    let area = |r: &[Mm]| {
        let n = r.len();
        (0..n)
            .map(|i| r[i][0] * r[(i + 1) % n][1] - r[(i + 1) % n][0] * r[i][1])
            .sum::<f64>()
            .abs()
    };
    let Some(main) = outline
        .iter()
        .max_by(|a, c| area(&a.outer).total_cmp(&area(&c.outer)))
    else {
        return vec![];
    };
    // (start, mid of an arc, end)
    let mut pieces: Vec<(Mm, Option<Mm>, Mm)> = Vec::new();
    for &g in &b.outline.graphics {
        match &b.graphics[g as usize].shape {
            Shape::Line { a, b: e } if a.dist(*e) > 0.0 => pieces.push((xy(*a), None, xy(*e))),
            Shape::Arc { start, mid, end } => pieces.push((xy(*start), Some(xy(*mid)), xy(*end))),
            _ => {}
        }
    }
    let d = |p: Mm, q: Mm| (p[0] - q[0]).hypot(p[1] - q[1]);
    let mut used = vec![false; pieces.len()];
    for i in 0..pieces.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut chain = vec![pieces[i]];
        loop {
            let end = chain[chain.len() - 1].2;
            if chain.len() > 1 && d(chain[0].0, end) <= CHAIN_EPSILON {
                break;
            }
            let mut best: Option<(usize, bool, f64)> = None;
            for (j, p) in pieces.iter().enumerate() {
                if used[j] {
                    continue;
                }
                let (ds, de) = (d(p.0, end), d(p.2, end));
                let (dist, rev) = if ds <= de { (ds, false) } else { (de, true) };
                if dist <= CHAIN_EPSILON && best.is_none_or(|b| dist < b.2) {
                    best = Some((j, rev, dist));
                }
            }
            let Some((j, rev, _)) = best else {
                chain.clear(); // an open chain
                break;
            };
            used[j] = true;
            let p = pieces[j];
            chain.push(if rev { (p.2, p.1, p.0) } else { p });
        }
        let on_ring = |q: Mm| main.outer.iter().any(|v| d(*v, q) <= CHAIN_EPSILON);
        if chain.len() >= 3 && chain.iter().all(|e| on_ring(e.0)) {
            return chain
                .into_iter()
                .map(|(start, mid, _)| KEdge { start, mid })
                .collect();
        }
    }
    vec![]
}

/// Degrees in (-180, 180] (pcbnew's footprint orientation).
fn normalize180(a: f64) -> f64 {
    let mut v = a.rem_euclid(360.0);
    if v > 180.0 {
        v -= 360.0;
    }
    if v == -0.0 { 0.0 } else { v }
}

/// Degrees in [0, 360) (pcbnew's pad orientation and text angles).
fn normalize360(a: f64) -> f64 {
    let v = a.rem_euclid(360.0);
    if (v - 360.0).abs() < 1e-12 || v == -0.0 {
        0.0
    } else {
        v
    }
}

fn poly(points: &[metaclaw_kicad_pcb::Pt]) -> KPoly {
    KPoly {
        outer: points.iter().map(|p| xy(*p)).collect(),
        holes: vec![],
    }
}

/// Graphic of the model -> `KGraphic` as pcbnew reports it (absolute mm).
fn graphic(cx: &Ctx, g: &metaclaw_kicad_pcb::Graphic) -> KGraphic {
    let mut k = KGraphic {
        layer: cx.lname(g.layer),
        kind: String::new(),
        start: [0.0, 0.0],
        end: [0.0, 0.0],
        mid: [0.0, 0.0],
        center: [0.0, 0.0],
        radius: 0.0,
        polys: vec![],
        corners: vec![],
        width: g.width,
        filled: g.fill,
        net: String::new(),
    };
    match &g.shape {
        Shape::Line { a, b } => {
            k.kind = "segment".into();
            k.start = xy(*a);
            k.end = xy(*b);
        }
        Shape::Rect { a, b } => {
            k.kind = "rect".into();
            k.start = xy(*a);
            k.end = xy(*b);
            k.corners = vec![xy(*a), [b.x, a.y], xy(*b), [a.x, b.y]];
        }
        Shape::Arc { start, mid, end } => {
            k.kind = "arc".into();
            k.start = xy(*start);
            k.mid = xy(*mid);
            k.end = xy(*end);
        }
        Shape::Circle { center, radius } => {
            k.kind = "circle".into();
            k.center = xy(*center);
            k.radius = *radius;
        }
        Shape::Poly { points } => {
            k.kind = "poly".into();
            k.polys = vec![poly(points)];
        }
        Shape::Bezier { points } => {
            k.kind = "bezier".into();
            k.polys = vec![poly(&metaclaw_kicad_pcb::geom::bezier_points(
                *points,
                POLY_TOLERANCE,
            ))];
        }
    }
    if cx.b.layers.is_copper(g.layer) && g.net > 0 {
        k.net = cx.net(g.net);
    }
    k
}

/// Advance of a character of KiCad's stroke font in character widths, by class (least-squares fit to pcbnew's
/// boxes of the 1,518 unrotated RX32 texts: upper case 0.94, lower case 0.83, `i l j` 0.35, digits 0.99, space
/// 0.85, `. , : ; ' | !` 0.49, other 0.97; mean error 0.08 mm per text).
fn advance(c: char) -> f64 {
    if c.is_uppercase() {
        0.94
    } else if "ilj".contains(c) {
        0.35
    } else if c.is_lowercase() {
        0.83
    } else if c.is_ascii_digit() {
        0.99
    } else if c == ' ' {
        0.85
    } else if ".,:;'|!".contains(c) {
        0.49
    } else {
        0.97
    }
}

/// Estimated drawn box of a text (stroke font advances of [`advance`] plus the stroke; height 1.5465 x the
/// character height plus the stroke, as pcbnew's boxes measure), turned with the text, absolute mm [x1, y1, x2, y2].
/// pcbnew measures the glyphs; the writer uses the box's centre for its text anchor estimate.
pub fn text_box(t: &metaclaw_kicad_pcb::Text, shown: &str) -> [f64; 4] {
    let (cw, ch) = t.size;
    let th = t.thickness.unwrap_or(0.0);
    let lines: Vec<&str> = shown.split('\n').collect();
    let widest = lines
        .iter()
        .map(|l| l.chars().map(advance).sum::<f64>())
        .fold(0.0, f64::max);
    let w = widest * cw + th;
    let h = 1.5465 * ch * lines.len() as f64 + th;
    // offset of the box centre from the anchor in the text's own frame (x along the text, y down)
    let has = |w: &str| t.justify.iter().any(|j| j == w);
    let mirrored = has("mirror");
    let mut dx = if has("left") {
        w / 2.0
    } else if has("right") {
        -w / 2.0
    } else {
        0.0
    };
    if mirrored {
        dx = -dx;
    }
    let dy = if has("top") {
        h / 2.0
    } else if has("bottom") {
        -h / 2.0
    } else {
        0.0
    };
    let (s, c) = t.angle.to_radians().sin_cos();
    // KiCad turns counter-clockwise as seen on a y-down screen
    let cxp = t.pos.x + dx * c + dy * s;
    let cyp = t.pos.y - dx * s + dy * c;
    let (hx, hy) = (w / 2.0, h / 2.0);
    let ex = (hx * c).abs() + (hy * s).abs();
    let ey = (hx * s).abs() + (hy * c).abs();
    [cxp - ex, cyp - ey, cxp + ex, cyp + ey]
}

fn text(cx: &Ctx, t: &metaclaw_kicad_pcb::Text, role: &str, vars: &[(&str, &str)]) -> KText {
    let mut shown = t.text.clone();
    for (k, v) in vars {
        shown = shown.replace(&format!("${{{k}}}"), v);
    }
    KText {
        layer: cx.lname(t.layer),
        text: shown.clone(),
        at: xy(t.pos),
        rotation: normalize360(t.angle),
        height: t.size.1,
        width: t.size.0,
        thickness: t.thickness.unwrap_or(0.0),
        mirrored: t.justify.iter().any(|j| j == "mirror"),
        role: role.to_string(),
        visible: !t.hidden,
        bbox: Some(text_box(t, &shown)),
    }
}

fn pad_shape_name(p: &metaclaw_kicad_pcb::Pad) -> &'static str {
    match p.shape {
        PadShape::Circle => "circle",
        PadShape::Rect if p.chamfer != 0 && p.chamfer_ratio.unwrap_or(0.0) > 0.0 => {
            "chamfered_rect"
        }
        PadShape::Rect => "rect",
        PadShape::Oval => "oval",
        PadShape::Trapezoid => "trapezoid",
        PadShape::RoundRect if p.chamfer != 0 && p.chamfer_ratio.unwrap_or(0.0) > 0.0 => {
            "chamfered_rect"
        }
        PadShape::RoundRect => "roundrect",
        PadShape::Custom => "custom",
    }
}

fn pad(
    cx: &Ctx,
    p: &metaclaw_kicad_pcb::Pad,
    f: &metaclaw_kicad_pcb::Footprint,
    board_mask: f64,
    board_paste: f64,
    board_paste_ratio: f64,
) -> KPad {
    let shape = pad_shape_name(p);
    let attribute = match p.kind {
        PadKind::Smd => "smd",
        PadKind::ThruHole => "thru_hole",
        PadKind::NpThruHole => "np_thru_hole",
        PadKind::Connect => "connect",
    };
    let layers = cx.names(p.layers);
    let on_copper = layers.iter().any(|l| l.ends_with(".Cu"));
    let mut k = KPad {
        number: p.number.clone(),
        net: cx.net(p.net),
        at: xy(p.pos),
        orientation: normalize360(p.angle),
        shape: shape.to_string(),
        size: [p.size.0, p.size.1],
        roundrect_rratio: 0.0,
        attribute: attribute.to_string(),
        layers,
        drill: None,
        offset: xy(p.offset),
        polygon: vec![],
        anchor_shape: String::new(),
        mask_margin_mm: None,
        paste_margin_mm: None,
        padstack_mode: p
            .padstack_mode
            .clone()
            .unwrap_or_else(|| "normal".to_string()),
        padstack: vec![],
    };
    if shape == "roundrect" {
        k.roundrect_rratio = p.roundrect_rratio.unwrap_or(0.25);
    }
    if let Some(d) = &p.drill
        && (d.width > 0.0 || matches!(p.kind, PadKind::ThruHole | PadKind::NpThruHole))
    {
        k.drill = Some(KDrill {
            shape: if d.oval { "oval" } else { "circle" }.to_string(),
            size: [d.width, d.height],
        });
    } else if matches!(p.kind, PadKind::ThruHole | PadKind::NpThruHole) {
        k.drill = Some(KDrill {
            shape: "circle".into(),
            size: [0.0, 0.0],
        });
    }
    let offset = p.offset.x != 0.0 || p.offset.y != 0.0;
    if matches!(shape, "custom" | "chamfered_rect" | "trapezoid") || offset {
        // the copper as KiCad's effective polygon; custom pads: the anchor and each primitive as its own polygon
        // (pcbnew merges them into one outline; the copper is the same)
        match pad_outline(p, POLY_TOLERANCE) {
            PadOutline::Circle { center, radius } => {
                k.polygon = vec![poly(&metaclaw_kicad_pcb::geom::circle_points(
                    center,
                    radius,
                    POLY_TOLERANCE,
                ))];
            }
            PadOutline::Areas(areas)
                if areas.len() > 1 && areas.iter().all(|a| a.holes.is_empty()) =>
            {
                // a custom pad's anchor and primitives merged into one outline per connected piece, as pcbnew's
                // effective polygon: one copper region and one mask / paste opening per piece in Altium (before
                // the polish of 2026-11-15 each primitive was its own region: 88 / 253 solder-mask regions on the
                // hub / arm against pcbnew's 10 / 15)
                let rings: Vec<Vec<(f64, f64)>> = areas
                    .iter()
                    .map(|a| a.outer.iter().map(|q| (q.x, q.y)).collect())
                    .collect();
                k.polygon = crate::geom::polygon_union(&rings, 1e-6)
                    .into_iter()
                    .map(|u| KPoly {
                        outer: u.outer.iter().map(|q| [q.0, q.1]).collect(),
                        holes: u
                            .holes
                            .iter()
                            .map(|h| h.iter().map(|q| [q.0, q.1]).collect())
                            .collect(),
                    })
                    .collect();
                if k.polygon.is_empty() {
                    // nothing came out of the union (every piece degenerate): the primitives as they are, so
                    // no copper is dropped here (the writer names polygons it cannot write)
                    k.polygon = areas
                        .iter()
                        .filter(|a| a.outer.len() >= 3)
                        .map(|a| KPoly {
                            outer: a.outer.iter().map(|q| xy(*q)).collect(),
                            holes: vec![],
                        })
                        .collect();
                }
            }
            PadOutline::Areas(areas) => {
                k.polygon = areas
                    .iter()
                    .filter(|a| a.outer.len() >= 3)
                    .map(|a| KPoly {
                        outer: a.outer.iter().map(|q| xy(*q)).collect(),
                        holes: a
                            .holes
                            .iter()
                            .map(|h| h.iter().map(|q| xy(*q)).collect())
                            .collect(),
                    })
                    .collect();
            }
        }
        if shape == "custom" {
            k.anchor_shape = if p.anchor.as_deref() == Some("circle") {
                "circle"
            } else {
                "rect"
            }
            .to_string();
        }
    }
    // effective margins, as PAD::GetSolderMaskExpansion / GetSolderPasteMargin compute them
    if on_copper {
        let mut mask = p
            .solder_mask_margin
            .or(f.solder_mask_margin)
            .unwrap_or(board_mask);
        let minsize = -(p.size.0.min(p.size.1)) / 2.0;
        if mask < minsize {
            mask = minsize;
        }
        k.mask_margin_mm = Some(mask);
        let margin = p
            .solder_paste_margin
            .or(f.solder_paste_margin)
            .unwrap_or(board_paste);
        let ratio = p
            .solder_paste_margin_ratio
            .or(f.solder_paste_margin_ratio)
            .unwrap_or(board_paste_ratio);
        let mut px = margin + p.size.0 * ratio;
        if px < -p.size.0 / 2.0 {
            px = -p.size.0 / 2.0;
        }
        k.paste_margin_mm = Some(px);
    } else {
        k.mask_margin_mm = Some(0.0);
        k.paste_margin_mm = Some(0.0);
    }
    k
}

/// The writer's board input from the board model. Footprint body heights come from the board crate's 3D
/// description (`Scene3d`, `body_height`), so the editor's 3D view and the Altium bodies agree.
pub fn kicad_board_from_model(b: &Board, doc: &Document, inp: &BoardInputs) -> KicadBoard {
    let defaults;
    let rules = match inp.rules {
        Some(r) => r,
        None => {
            defaults = ProjectRules::kicad_defaults();
            &defaults
        }
    };
    let mut cx = Ctx {
        b,
        doc,
        skipped: BTreeMap::new(),
    };
    let live = |k: ItemKind, i: usize| {
        b.is_live(metaclaw_kicad_pcb::ItemRef {
            kind: k,
            index: i as u32,
        })
    };

    // ---- stack
    let mut stack = KStack::default();
    let st = &b.stackup;
    if !st.assumed && st.layers.iter().any(|l| l.kind == StackKind::Copper) {
        for l in &st.layers {
            let t = l.type_name.as_str();
            match l.kind {
                StackKind::Copper => stack.copper.push(KCopper {
                    name: l.name.clone(),
                    thickness_mm: if l.thickness > 0.0 {
                        l.thickness
                    } else {
                        0.035
                    },
                }),
                _ if t == "core" || t == "prepreg" => stack.dielectrics.push(KDielectric {
                    kind: t.to_string(),
                    thickness_mm: l.thickness,
                    material: l.material.clone().unwrap_or_default(),
                    epsilon_r: l.epsilon_r.unwrap_or(0.0),
                }),
                _ if t.contains("Solder Mask") => {
                    let m = KDielectric {
                        kind: "mask".into(),
                        thickness_mm: l.thickness,
                        material: l.material.clone().unwrap_or_default(),
                        epsilon_r: l.epsilon_r.unwrap_or(0.0),
                    };
                    if t.starts_with("Top") {
                        stack.top_mask = Some(m);
                    } else {
                        stack.bottom_mask = Some(m);
                    }
                }
                _ => {}
            }
        }
    } else {
        let n = b.layers.copper.len();
        for &l in &b.layers.copper {
            stack.copper.push(KCopper {
                name: cx.lname(l),
                thickness_mm: 0.035,
            });
        }
        let total = b.thickness.unwrap_or(1.6);
        for _ in 1..n {
            stack.dielectrics.push(KDielectric {
                kind: "core".into(),
                thickness_mm: total / (n.max(2) - 1) as f64,
                material: String::new(),
                epsilon_r: 4.5,
            });
        }
    }

    // ---- layer user names
    let mut layer_user_names = BTreeMap::new();
    for li in &b.layers.list {
        if let Some(u) = &li.user_name
            && !u.is_empty()
            && *u != li.name
            && standard_display_name(&li.name) != Some(u.as_str())
        {
            layer_user_names.insert(li.name.clone(), u.clone());
        }
    }

    // ---- outline
    let outline: Vec<KPoly> = b
        .outline
        .polygons
        .iter()
        .map(|p| KPoly {
            outer: p.outer.iter().map(|q| xy(*q)).collect(),
            holes: p
                .holes
                .iter()
                .map(|h| h.iter().map(|q| xy(*q)).collect())
                .collect(),
        })
        .collect();

    let outline_edges = exact_outline_edges(b, &outline);

    // ---- nets and classes
    let nets: Vec<String> = b
        .nets
        .iter()
        .skip(1)
        .map(|n| n.name.clone())
        .filter(|n| !n.is_empty())
        .collect();
    let mut classes: Vec<KNetClass> = rules
        .classes
        .iter()
        .map(|c| KNetClass {
            name: c.name.clone(),
            clearance_mm: c.clearance.unwrap_or(0.0),
            track_width_mm: c.track_width.unwrap_or(0.0),
            via_diameter_mm: c.via_diameter.unwrap_or(0.0),
            via_drill_mm: c.via_drill.unwrap_or(0.0),
            members: vec![],
        })
        .collect();
    let class_index: HashMap<String, usize> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name.clone(), i))
        .collect();
    for n in &nets {
        let eff = match b.net_by_name(n).and_then(|i| b.net(i).class.clone()) {
            Some(e) => e.name,
            None => rules.effective(n).name,
        };
        let first = eff
            .split(',')
            .map(str::trim)
            .find(|c| class_index.contains_key(*c))
            .unwrap_or("Default");
        if let Some(&i) = class_index.get(first) {
            classes[i].members.push(n.clone());
        }
    }

    // ---- rules
    let m = &rules.minimums;
    let severities = inp
        .settings
        .map(|s| s.rule_severities.clone())
        .unwrap_or_default();
    let krules = KRules {
        min_clearance: m.min_clearance.unwrap_or(0.0),
        min_track_width: m.min_track_width.unwrap_or(0.0),
        min_via_diameter: m.min_via_diameter.unwrap_or(0.0),
        min_through_hole_diameter: m.min_through_hole_diameter.unwrap_or(0.0),
        min_hole_to_hole: m.min_hole_to_hole.unwrap_or(0.0),
        min_hole_clearance: m.min_hole_clearance.unwrap_or(0.0),
        min_copper_edge_clearance: m.min_copper_edge_clearance.unwrap_or(0.0),
        min_silk_clearance: m.min_silk_clearance.unwrap_or(0.0),
        solder_mask_min_width: b.setup.solder_mask_min_width.unwrap_or(0.0),
        pad_to_mask_clearance: b.setup.pad_to_mask_clearance.unwrap_or(0.0),
        pad_to_paste_clearance: b.setup.pad_to_paste_clearance.unwrap_or(0.0),
        severities,
    };
    let board_mask = krules.pad_to_mask_clearance;
    let board_paste = krules.pad_to_paste_clearance;
    let board_paste_ratio = b.setup.pad_to_paste_clearance_ratio.unwrap_or(0.0);

    // ---- body heights from the 3D description
    let scene = Scene3d::build(b);
    let heights: HashMap<u32, f64> = scene
        .bodies
        .iter()
        .map(|body| (body.footprint, body.height))
        .collect();

    // ---- zones: board zones first, then each footprint's (pcbnew's order)
    let mut zones = Vec::new();
    let zone = |cx: &mut Ctx, zi: usize, owner: Option<String>| -> KZone {
        let z = &b.zones[zi];
        if z.locked {
            cx.skip("locked flags of zones (not carried)");
        }
        let outline = if z.polygons.is_empty() {
            vec![]
        } else {
            vec![KPoly {
                outer: z.polygons[0].iter().map(|q| xy(*q)).collect(),
                holes: z.polygons[1..]
                    .iter()
                    .map(|h| h.iter().map(|q| xy(*q)).collect())
                    .collect(),
            }]
        };
        let mut fills: BTreeMap<String, Vec<KPoly>> = BTreeMap::new();
        if z.keepout.is_none() {
            for f in &z.fills {
                let pts = b.fill_points(cx.doc, f);
                fills.entry(cx.lname(f.layer)).or_default().push(poly(&pts));
            }
        }
        KZone {
            name: z.name.clone().unwrap_or_default(),
            net: if z.keepout.is_some() {
                String::new()
            } else {
                cx.net(z.net)
            },
            layers: cx.names(z.layers),
            priority: z.priority.max(0) as u32,
            outline,
            fills,
            keepout: z.keepout.map(|k| KKeepout {
                tracks: k.tracks,
                vias: k.vias,
                pads: k.pads,
                pour: k.copperpour,
                footprints: k.footprints,
            }),
            footprint: owner,
            min_thickness_mm: z.min_thickness.unwrap_or(0.25),
        }
    };
    for zi in 0..b.zones.len() {
        if live(ItemKind::Zone, zi) && b.zones[zi].owner.is_none() {
            zones.push(zone(&mut cx, zi, None));
        }
    }

    // ---- footprints
    let mut footprints = Vec::new();
    for (fi, f) in b.footprints.iter().enumerate() {
        if !live(ItemKind::Footprint, fi) {
            continue;
        }
        let reference = f.reference.clone();
        let value = f.value.clone();
        let vars = [("REFERENCE", reference.as_str()), ("VALUE", value.as_str())];
        let mut texts = Vec::new();
        let mut user_texts = Vec::new();
        // fields: Reference and Value always, other fields when shown (pcbnew's GetFields())
        let field_texts: HashMap<u32, &str> = f
            .properties
            .iter()
            .filter_map(|p| p.text.map(|t| (t, p.name.as_str())))
            .collect();
        for prop in &f.properties {
            let is_main = prop.name == "Reference" || prop.name == "Value";
            let shown = prop.text.map(|t| &b.texts[t as usize]);
            match shown {
                Some(t) if is_main || !t.hidden => {
                    let role = match prop.name.as_str() {
                        "Reference" => "reference",
                        "Value" => "value",
                        _ => "user",
                    };
                    texts.push(text(&cx, t, role, &vars));
                }
                _ if is_main => {}
                _ => cx.skip(
                    "hidden footprint fields other than Reference / Value (properties; not carried)",
                ),
            }
        }
        for ti in f.texts.start..f.texts.end {
            if !live(ItemKind::Text, ti as usize) || field_texts.contains_key(&ti) {
                continue;
            }
            let t = &b.texts[ti as usize];
            match &t.kind {
                TextKind::Footprint(kind) if kind == "reference" || kind == "value" => {
                    // KiCad 6-7 footprints: fp_text reference / value are the fields
                    texts.push(text(&cx, t, kind, &vars));
                }
                TextKind::TextBox => {
                    user_texts.push(text(&cx, t, "user", &vars));
                    cx.skip("text box borders in footprints (text kept)");
                }
                _ => user_texts.push(text(&cx, t, "user", &vars)),
            }
        }
        texts.extend(user_texts);
        let mut gfx = Vec::new();
        for gi in f.graphics.start..f.graphics.end {
            if live(ItemKind::Graphic, gi as usize) {
                gfx.push(graphic(&cx, &b.graphics[gi as usize]));
            }
        }
        for d in &f.dimensions {
            let kind = b.dimensions[*d as usize].kind.clone();
            cx.skip(&format!(
                "footprint items PCB_DIM_{}",
                kind.to_ascii_uppercase()
            ));
        }
        if f.locked {
            cx.skip("locked flags of footprints (not carried)");
        }
        if f.attributes.dnp {
            cx.skip("DNP marks of footprints (not carried; placed as fitted)");
        }
        if f.attributes.exclude_from_bom {
            cx.skip("exclude-from-BOM marks of footprints (not carried)");
        }
        let mut pads = Vec::new();
        for pi in f.pads.start..f.pads.end {
            if live(ItemKind::Pad, pi as usize) {
                pads.push(pad(
                    &cx,
                    &b.pads[pi as usize],
                    f,
                    board_mask,
                    board_paste,
                    board_paste_ratio,
                ));
            }
        }
        for &zi in &f.zones {
            if live(ItemKind::Zone, zi as usize) {
                let z = zone(&mut cx, zi as usize, Some(reference.clone()));
                zones.push(z);
            }
        }
        footprints.push(KFootprint {
            reference,
            value,
            lib_id: f.lib_id.clone(),
            at: xy(f.at),
            rotation: normalize180(f.rotation),
            side: match f.side {
                metaclaw_kicad_pcb::Side::Front => "top",
                metaclaw_kicad_pcb::Side::Back => "bottom",
            }
            .to_string(),
            path: f.path.clone().unwrap_or_default(),
            uuid: f.key.to_string(),
            sheet_name: f.sheetname.clone().unwrap_or_default(),
            sheet_file: f.sheetfile.clone().unwrap_or_default(),
            pads,
            graphics: gfx,
            texts,
            dnp: f.attributes.dnp,
            net_tie: !f.net_tie_pad_groups.is_empty(),
            body_height_mm: heights.get(&(fi as u32)).copied(),
        });
    }

    // ---- tracks, arcs, vias
    let mut tracks = Vec::new();
    let mut arcs = Vec::new();
    for (i, t) in b.tracks.iter().enumerate() {
        if !live(ItemKind::Track, i) {
            continue;
        }
        if t.locked {
            cx.skip("locked flags of tracks and vias (not carried)");
        }
        match t.mid {
            Some(mid) => arcs.push(KArc {
                layer: cx.lname(t.layer),
                net: cx.net(t.net),
                start: xy(t.start),
                mid: xy(mid),
                end: xy(t.end),
                width: t.width,
            }),
            None => tracks.push(KTrack {
                layer: cx.lname(t.layer),
                net: cx.net(t.net),
                start: xy(t.start),
                end: xy(t.end),
                width: t.width,
            }),
        }
    }
    let mut vias = Vec::new();
    for (i, v) in b.vias.iter().enumerate() {
        if !live(ItemKind::Via, i) {
            continue;
        }
        if v.locked {
            cx.skip("locked flags of tracks and vias (not carried)");
        }
        // pcbnew's TopLayer / BottomLayer: the span's ends in stack order
        let span: Vec<LayerIdx> = b
            .layers
            .copper
            .iter()
            .copied()
            .filter(|l| v.span.contains(*l))
            .collect();
        let (top, bottom) = match (span.first(), span.last()) {
            (Some(a), Some(z)) => (cx.lname(*a), cx.lname(*z)),
            _ => (cx.lname(v.from), cx.lname(v.to)),
        };
        vias.push(KVia {
            net: cx.net(v.net),
            at: xy(v.at),
            diameter: v.size,
            drill: v.drill,
            top_layer: top,
            bottom_layer: bottom,
            via_type: match v.kind {
                ViaKind::Through => "through",
                ViaKind::Blind => "blind_buried",
                ViaKind::Buried => "blind_buried",
                ViaKind::Micro => "micro",
            }
            .to_string(),
        });
    }

    // ---- board drawings
    let mut graphics = Vec::new();
    for (i, g) in b.graphics.iter().enumerate() {
        if live(ItemKind::Graphic, i) && g.owner.is_none() {
            graphics.push(graphic(&cx, g));
        }
    }
    let mut texts = Vec::new();
    for (i, t) in b.texts.iter().enumerate() {
        if !live(ItemKind::Text, i) || t.owner.is_some() {
            continue;
        }
        texts.push(text(&cx, t, "user", &[]));
        if matches!(t.kind, TextKind::TextBox) {
            cx.skip("text box borders (text kept)");
        }
    }
    for (i, d) in b.dimensions.iter().enumerate() {
        if live(ItemKind::Dimension, i) && d.owner.is_none() {
            cx.skip(&format!(
                "board items PCB_DIM_{}",
                d.kind.to_ascii_uppercase()
            ));
        }
    }
    // top-level items the model keeps unmodelled in the tree
    let root = doc.root();
    for node in doc.child_lists(root) {
        if let Some(h) = doc.head(node) {
            let what = match h {
                "table" => Some("board items PCB_TABLE"),
                "image" => Some("board items PCB_REFERENCE_IMAGE"),
                "target" => Some("board items PCB_TARGET"),
                "generated" => Some("board items PCB_GENERATOR"),
                "barcode" => Some("board items PCB_BARCODE"),
                "point" => Some("board items PCB_POINT"),
                _ => None,
            };
            if let Some(w) = what {
                cx.skip(w);
            }
        }
    }
    let n_groups = (0..b.groups.len())
        .filter(|&i| live(ItemKind::Group, i))
        .count();
    if n_groups > 0 {
        cx.skipped
            .insert("groups (membership not carried)".to_string(), n_groups);
    }
    let tenting = b.setup.tenting.unwrap_or((true, true));
    KicadBoard {
        schema: KICAD_BOARD_SCHEMA.to_string(),
        name: inp.name.to_string(),
        stack,
        layer_user_names,
        outline,
        outline_edges,
        nets,
        net_classes: classes,
        rules: krules,
        footprints,
        tracks,
        arcs,
        vias,
        zones,
        graphics,
        texts,
        tenting: [tenting.0, tenting.1],
        skipped: cx.skipped,
    }
}
