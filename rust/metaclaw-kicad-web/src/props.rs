//! Property sheets (WAVE2.md 2.6: owner W, until a model crate offers `properties(item)` itself): which rows an
//! item has, their values in the row's unit, which are editable, and the sentence beside a row that is not
//! (a locked item). Shapes are the site's `PropertySheet` / `PropertyGroup` / `PropertyRow` of
//! `types/common.ts`.
//!
//! Board rows (feature `pcb`). A row is `editable` when the board model allows the change (`key` is one of the
//! `pcb_set` keys `x y rotation side reference value locked width layer net diameter drill` and the item is not
//! locked) and the board crate has a command for it (`board_edit.rs`, `pcb_set`): via diameter and drill and a
//! drawing's layer and width have none, so those rows are shown, not editable. Rows without a `pcb_set` key
//! are facts of the item and never editable.
//! Several items: the rows every item has (same key and label), `mixed` where the values differ.

use metaclaw_kicad_pcb::{ItemKind, ItemRef, LayerIdx, PadKind, PadShape, ViaKind};
use serde::Serialize;

use crate::board::{BoardModel, CrossProbe, side_word};
use crate::error::ApiError;

/// `PropertyRow`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PropertyRow {
    pub key: &'static str,
    pub label: &'static str,
    pub value: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unit: Option<&'static str>,
    pub editable: bool,
    pub kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<Choice>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub probe: Option<CrossProbe>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Choice {
    pub value: String,
    pub label: String,
}

/// `PropertyGroup`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PropertyGroup {
    pub label: String,
    pub scope: &'static str,
    pub rows: Vec<PropertyRow>,
}

/// `PropertyTarget` (the board form; the schematic form joins with W3).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BoardTarget {
    pub board: Vec<u32>,
}

/// `PropertySheet`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PropertySheet {
    pub title: String,
    pub item: BoardTarget,
    pub groups: Vec<PropertyGroup>,
}

/// The `pcb_set` keys (WAVE2.md 2.3): only these rows can be editable.
pub const PCB_SET_KEYS: [&str; 12] = [
    "x",
    "y",
    "rotation",
    "side",
    "reference",
    "value",
    "locked",
    "width",
    "layer",
    "net",
    "diameter",
    "drill",
];

fn row(
    key: &'static str,
    label: &'static str,
    value: serde_json::Value,
    kind: &'static str,
) -> PropertyRow {
    PropertyRow {
        key,
        label,
        value,
        unit: None,
        editable: PCB_SET_KEYS.contains(&key),
        kind,
        choices: None,
        mixed: None,
        reason: None,
        probe: None,
    }
}

fn text(key: &'static str, label: &'static str, v: &str) -> PropertyRow {
    row(key, label, serde_json::Value::String(v.to_string()), "text")
}

/// A fact shown as text, never editable.
fn fact(key: &'static str, label: &'static str, v: &str) -> PropertyRow {
    PropertyRow {
        editable: false,
        ..text(key, label, v)
    }
}

/// Numbers are rounded to 1 nm / 1e-6 degree so that a value read from the file shows as written.
fn number_value(v: f64) -> serde_json::Value {
    let r = (v * 1e6).round() / 1e6;
    serde_json::Number::from_f64(if r == 0.0 { 0.0 } else { r })
        .map_or(serde_json::Value::Null, serde_json::Value::Number)
}

fn mm(key: &'static str, label: &'static str, v: f64) -> PropertyRow {
    PropertyRow {
        unit: Some("mm"),
        ..row(key, label, number_value(v), "number")
    }
}

fn deg(key: &'static str, label: &'static str, v: f64) -> PropertyRow {
    PropertyRow {
        unit: Some("deg"),
        ..row(key, label, number_value(v), "number")
    }
}

fn flag(key: &'static str, label: &'static str, v: bool) -> PropertyRow {
    row(key, label, serde_json::Value::Bool(v), "flag")
}

fn fixed(mut r: PropertyRow, reason: Option<&str>) -> PropertyRow {
    r.editable = false;
    r.reason = reason.map(str::to_string);
    r
}

fn choice(key: &'static str, label: &'static str, v: &str, choices: Vec<Choice>) -> PropertyRow {
    PropertyRow {
        choices: Some(choices),
        ..row(
            key,
            label,
            serde_json::Value::String(v.to_string()),
            "choice",
        )
    }
}

fn layer_choices(m: &BoardModel, copper_only: bool) -> Vec<Choice> {
    m.board()
        .layers
        .list
        .iter()
        .filter(|l| !copper_only || l.is_copper())
        .map(|l| Choice {
            value: l.name.clone(),
            label: l.display_name().to_string(),
        })
        .collect()
}

fn side_choices() -> Vec<Choice> {
    vec![
        Choice {
            value: "front".into(),
            label: "Front".into(),
        },
        Choice {
            value: "back".into(),
            label: "Back".into(),
        },
    ]
}

fn net_name(m: &BoardModel, n: u32) -> String {
    m.board()
        .nets
        .get(n as usize)
        .map(|n| n.name.clone())
        .unwrap_or_default()
}

fn layer_names(m: &BoardModel, set: metaclaw_kicad_pcb::LayerSet) -> String {
    m.board().layers.names(set).join(", ")
}

fn lname(m: &BoardModel, l: LayerIdx) -> &str {
    m.board().layers.name(l)
}

/// One item: its title, group label and rows, and whether it is locked (with the name the sentence uses).
struct ItemRows {
    title: String,
    group: String,
    rows: Vec<PropertyRow>,
    locked: Option<String>,
}

fn item_rows(m: &BoardModel, r: ItemRef) -> ItemRows {
    let b = m.board();
    let i = r.index as usize;
    match r.kind {
        ItemKind::Footprint => {
            let f = &b.footprints[i];
            let mut rows = vec![
                text("reference", "Reference", &f.reference),
                text("value", "Value", &f.value),
                mm("x", "X", f.at.x),
                mm("y", "Y", f.at.y),
                deg("rotation", "Rotation", f.rotation),
                choice("side", "Side", side_word(f.side), side_choices()),
                flag("locked", "Locked", f.locked),
                fact("library", "Footprint", &f.lib_id),
                PropertyRow {
                    editable: false,
                    ..row(
                        "pads",
                        "Pads",
                        serde_json::Value::from(f.pads.end - f.pads.start),
                        "number",
                    )
                },
            ];
            if let Some(s) = &f.sheetname {
                rows.push(fact("sheet", "Sheet", s));
            }
            if let Some(p) = &f.path {
                rows.push(PropertyRow {
                    editable: false,
                    probe: Some(CrossProbe::Component {
                        path: p.clone(),
                        reference: f.reference.clone(),
                    }),
                    ..row(
                        "schematic",
                        "Show in schematic",
                        serde_json::Value::String(f.reference.clone()),
                        "link",
                    )
                });
            }
            let title = if f.value.is_empty() {
                f.reference.clone()
            } else {
                format!("{} · {}", f.reference, f.value)
            };
            ItemRows {
                title,
                group: "Footprint".into(),
                rows,
                locked: f.locked.then(|| f.reference.clone()),
            }
        }
        ItemKind::Pad => {
            let p = &b.pads[i];
            let f = &b.footprints[p.footprint as usize];
            let moves = Some("Pads move with their footprint.");
            let mut rows = vec![
                fact("number", "Pad", &p.number),
                fact("footprint", "Footprint", &f.reference),
                text("net", "Net", &net_name(m, p.net)),
                fixed(mm("x", "X", p.pos.x), moves),
                fixed(mm("y", "Y", p.pos.y), moves),
                fact(
                    "type",
                    "Type",
                    match p.kind {
                        PadKind::Smd => "SMD",
                        PadKind::ThruHole => "Through hole",
                        PadKind::NpThruHole => "Hole, not plated",
                        PadKind::Connect => "Connector",
                    },
                ),
                fact(
                    "shape",
                    "Shape",
                    match p.shape {
                        PadShape::Circle => "Circle",
                        PadShape::Rect => "Rectangle",
                        PadShape::Oval => "Oval",
                        PadShape::Trapezoid => "Trapezoid",
                        PadShape::RoundRect => "Rounded rectangle",
                        PadShape::Custom => "Custom",
                    },
                ),
                fixed(mm("size_x", "Size X", p.size.0), None),
                fixed(mm("size_y", "Size Y", p.size.1), None),
                fixed(deg("angle", "Angle", p.angle), None),
            ];
            if let Some(d) = p.drill.filter(|d| d.width > 0.0) {
                rows.push(fixed(mm("drill", "Drill", d.width), moves));
            }
            rows.push(fact("layers", "Layers", &layer_names(m, p.layers)));
            if let Some(s) = &p.pinfunction {
                rows.push(fact("pin_function", "Pin function", s));
            }
            if let Some(s) = &p.pintype {
                rows.push(fact("pin_type", "Pin type", s));
            }
            if f.path.is_some() {
                rows.push(PropertyRow {
                    editable: false,
                    probe: Some(CrossProbe::Pin {
                        path: f.path.clone().unwrap_or_default(),
                        reference: f.reference.clone(),
                        pin: p.number.clone(),
                    }),
                    ..row(
                        "schematic",
                        "Show in schematic",
                        serde_json::Value::String(format!("{} pin {}", f.reference, p.number)),
                        "link",
                    )
                });
            }
            ItemRows {
                title: format!("{} pad {}", f.reference, p.number),
                group: "Pad".into(),
                rows,
                locked: (p.locked || f.locked).then(|| f.reference.clone()),
            }
        }
        ItemKind::Track => {
            let t = &b.tracks[i];
            let length = match t.mid {
                Some(mid) => metaclaw_kicad_pcb::geom::arc_points(t.start, mid, t.end, b.tolerance)
                    .windows(2)
                    .map(|w| w[0].dist(w[1]))
                    .sum(),
                None => t.start.dist(t.end),
            };
            let net = net_name(m, t.net);
            let rows = vec![
                mm("width", "Width", t.width),
                choice("layer", "Layer", lname(m, t.layer), layer_choices(m, true)),
                text("net", "Net", &net),
                fixed(mm("length", "Length", length), None),
                fixed(mm("start_x", "Start X", t.start.x), None),
                fixed(mm("start_y", "Start Y", t.start.y), None),
                fixed(mm("end_x", "End X", t.end.x), None),
                fixed(mm("end_y", "End Y", t.end.y), None),
                flag("locked", "Locked", t.locked),
            ];
            let what = if t.mid.is_some() { "Arc" } else { "Track" };
            ItemRows {
                title: format!(
                    "{what} · {}",
                    if net.is_empty() {
                        lname(m, t.layer)
                    } else {
                        &net
                    }
                ),
                group: what.into(),
                rows,
                locked: t.locked.then(|| format!("This {}", what.to_lowercase())),
            }
        }
        ItemKind::Via => {
            let v = &b.vias[i];
            let net = net_name(m, v.net);
            let rows = vec![
                mm("x", "X", v.at.x),
                mm("y", "Y", v.at.y),
                fixed(mm("diameter", "Diameter", v.size), None),
                fixed(mm("drill", "Drill", v.drill), None),
                text("net", "Net", &net),
                fact(
                    "layers",
                    "Layers",
                    &format!("{} - {}", lname(m, v.from), lname(m, v.to)),
                ),
                fact(
                    "type",
                    "Type",
                    match v.kind {
                        ViaKind::Through => "Through",
                        ViaKind::Blind => "Blind",
                        ViaKind::Buried => "Buried",
                        ViaKind::Micro => "Micro",
                    },
                ),
                flag("locked", "Locked", v.locked),
            ];
            ItemRows {
                title: if net.is_empty() {
                    "Via".into()
                } else {
                    format!("Via · {net}")
                },
                group: "Via".into(),
                rows,
                locked: v.locked.then(|| "This via".to_string()),
            }
        }
        ItemKind::Zone => {
            let z = &b.zones[i];
            let net = net_name(m, z.net);
            let mut rows = vec![];
            if z.keepout.is_none() {
                rows.push(text("net", "Net", &net));
            }
            rows.push(fact("layers", "Layers", &layer_names(m, z.layers)));
            if let Some(n) = &z.name {
                rows.push(fact("name", "Name", n));
            }
            rows.push(PropertyRow {
                editable: false,
                ..row(
                    "priority",
                    "Priority",
                    serde_json::Value::from(z.priority),
                    "number",
                )
            });
            rows.push(fixed(
                flag("keepout", "Rule area", z.keepout.is_some()),
                None,
            ));
            if let Some(owner) = z.owner {
                rows.push(fact(
                    "footprint",
                    "Footprint",
                    &b.footprints[owner as usize].reference,
                ));
            }
            rows.push(flag("locked", "Locked", z.locked));
            let what = if z.keepout.is_some() {
                "Rule area"
            } else {
                "Zone"
            };
            ItemRows {
                title: if net.is_empty() {
                    what.to_string()
                } else {
                    format!("{what} · {net}")
                },
                group: what.into(),
                rows,
                locked: z.locked.then(|| format!("This {}", what.to_lowercase())),
            }
        }
        ItemKind::Graphic => {
            let g = &b.graphics[i];
            let shape = match g.head.trim_start_matches("gr_").trim_start_matches("fp_") {
                "line" => "Line",
                "arc" => "Arc",
                "circle" => "Circle",
                "rect" => "Rectangle",
                "poly" => "Polygon",
                "curve" => "Curve",
                other => other,
            }
            .to_string();
            let mut rows = vec![
                fixed(
                    choice("layer", "Layer", lname(m, g.layer), layer_choices(m, false)),
                    None,
                ),
                fixed(mm("width", "Width", g.width), None),
                fact("shape", "Shape", &shape),
                fixed(flag("fill", "Filled", g.fill), None),
            ];
            let owner = g.owner.map(|o| &b.footprints[o as usize]);
            if let Some(f) = owner {
                rows.push(fact("footprint", "Footprint", &f.reference));
            } else {
                rows.push(flag("locked", "Locked", g.locked));
            }
            let locked = match owner {
                Some(f) => f.locked.then(|| f.reference.clone()),
                None => g.locked.then(|| "This drawing".to_string()),
            };
            ItemRows {
                title: format!("{shape} · {}", lname(m, g.layer)),
                group: shape,
                rows,
                locked,
            }
        }
        ItemKind::Text => {
            let t = &b.texts[i];
            let owner = t.owner.map(|o| &b.footprints[o as usize]);
            let mut shown = t.text.clone();
            if let Some(f) = owner {
                shown = shown
                    .replace("${REFERENCE}", &f.reference)
                    .replace("${VALUE}", &f.value);
            }
            let mut rows = vec![
                fact("text", "Text", &shown),
                fact("layer", "Layer", lname(m, t.layer)),
                fixed(mm("x", "X", t.pos.x), None),
                fixed(mm("y", "Y", t.pos.y), None),
                fixed(deg("rotation", "Rotation", t.angle), None),
                fixed(mm("height", "Height", t.size.1), None),
            ];
            if let Some(f) = owner {
                rows.push(fact("footprint", "Footprint", &f.reference));
            }
            ItemRows {
                title: format!("Text · {shown}"),
                group: "Text".into(),
                rows,
                locked: owner.and_then(|f| f.locked.then(|| f.reference.clone())),
            }
        }
        ItemKind::Dimension => {
            let d = &b.dimensions[i];
            let mut rows = vec![
                fact("type", "Type", &d.kind),
                fact("layer", "Layer", lname(m, d.layer)),
            ];
            if let Some(t) = &d.text {
                rows.push(fact("text", "Text", t));
            }
            ItemRows {
                title: "Dimension".into(),
                group: "Dimension".into(),
                rows,
                locked: None,
            }
        }
        ItemKind::Group => {
            let g = &b.groups[i];
            let rows = vec![
                fact("name", "Name", g.name.as_deref().unwrap_or("")),
                PropertyRow {
                    editable: false,
                    ..row(
                        "members",
                        "Members",
                        serde_json::Value::from(g.items.len()),
                        "number",
                    )
                },
            ];
            ItemRows {
                title: g.name.clone().unwrap_or_else(|| "Group".into()),
                group: "Group".into(),
                rows,
                locked: None,
            }
        }
    }
}

/// Lock the editable rows of a locked item (all but `locked` itself), with the sentence beside them.
fn apply_lock(rows: &mut [PropertyRow], locked: &Option<String>) {
    let Some(name) = locked else { return };
    for r in rows.iter_mut() {
        if r.editable && r.key != "locked" {
            r.editable = false;
            r.reason = Some(format!("{name} is locked."));
        }
    }
}

/// The property sheet of one board item, or the common rows of several.
pub fn board_sheet(m: &BoardModel, ids: &[u32]) -> Result<PropertySheet, ApiError> {
    if ids.is_empty() {
        return Err(ApiError::new(
            crate::error::ErrorKind::BadCommand,
            "a property sheet needs at least one item",
        ));
    }
    let mut items = Vec::with_capacity(ids.len());
    for &id in ids {
        let r = m.item(id)?;
        let mut it = item_rows(m, r);
        apply_lock(&mut it.rows, &it.locked);
        items.push((r, it));
    }
    if items.len() == 1 {
        let (_, it) = items.pop().expect("one item");
        return Ok(PropertySheet {
            title: it.title,
            item: BoardTarget {
                board: ids.to_vec(),
            },
            groups: vec![PropertyGroup {
                label: it.group,
                scope: "item",
                rows: it.rows,
            }],
        });
    }
    let same_kind = items.iter().all(|(r, _)| r.kind == items[0].0.kind);
    let (_, first) = &items[0];
    let mut rows: Vec<PropertyRow> = Vec::new();
    for r0 in &first.rows {
        if r0.kind == "link" {
            continue;
        }
        let mut out = r0.clone();
        let mut present = true;
        for (_, it) in &items[1..] {
            match it
                .rows
                .iter()
                .find(|r| r.key == r0.key && r.label == r0.label)
            {
                Some(r) => {
                    if r.value != out.value {
                        out.value = serde_json::Value::Null;
                        out.mixed = Some(true);
                    }
                    if !r.editable && out.editable {
                        out.editable = false;
                        out.reason = r.reason.clone();
                    }
                    if r.choices != out.choices {
                        out.choices = None;
                        if out.kind == "choice" {
                            out.editable = false;
                        }
                    }
                }
                None => {
                    present = false;
                    break;
                }
            }
        }
        if present {
            rows.push(out);
        }
    }
    let n = items.len();
    let title = if same_kind {
        let word = match items[0].0.kind {
            ItemKind::Footprint => "footprints",
            ItemKind::Pad => "pads",
            ItemKind::Track => "tracks",
            ItemKind::Via => "vias",
            ItemKind::Zone => "zones",
            ItemKind::Graphic => "drawings",
            ItemKind::Text => "texts",
            ItemKind::Dimension => "dimensions",
            ItemKind::Group => "groups",
        };
        format!("{n} {word}")
    } else {
        format!("{n} items")
    };
    Ok(PropertySheet {
        title,
        item: BoardTarget {
            board: ids.to_vec(),
        },
        groups: vec![PropertyGroup {
            label: "Common".into(),
            scope: "item",
            rows,
        }],
    })
}
