//! Step W4 (feature `sch`): schematic commands across the boundary. Pure Rust, tested natively; `project.rs`
//! runs the steps in the session and `wasm_project.rs` only converts.
//!
//! The page sends the signed `SchCommand` union of `lib/kicad-doc/types/sch.ts` (items named by `SchItem`, the
//! sheet by its instance path). Each page command is translated here, once, into one or more of the schematic
//! crate's own commands (`metaclaw_kicad_sch::SchCommand`: the sheet's file and item uuids):
//!
//! | Page command | Crate commands |
//! | --- | --- |
//! | `sch_move {sheet, items, dx, dy, attached, stretch, snap?}` | `move` of the items' uuids plus the power symbols on their pins (what `attached()` shows following); labels, no-connects and junctions on the moved pins follow and wire ends there stretch (the crate always does this: `attached: false` is refused) |
//! | `sch_rotate {sheet, items, quarterTurns}` | per symbol: one `rotate` (1: counter-clockwise; 2: two; 3: one clockwise) |
//! | `sch_mirror {sheet, items, axis}` | per symbol `mirror` (`x` -> `X`, `y` -> `Y`) |
//! | `sch_set_field {sheet, item, field, value}` | `Reference`: `set_reference` of this instance (`path` when the file is used more than once); any other field: `set_field` (the crate writes it on every unit of the part, in every file) |
//! | `sch_set_field_visible`, `sch_set_flag`, `sch_rename_label`, `sch_add_text` (additions of W4) | `set_field_visible`, `set_flag`, `rename_label`, `add_text` |
//! | `sch_delete {sheet, items}` | `delete` |
//! | `sch_add_wire`, `sch_add_junction`, `sch_add_no_connect`, `sch_add_label`, `sch_add_symbol`, `sch_duplicate` | `add_wire`, `add_junction`, `add_no_connect`, `add_label`, `add_symbol` (from the sheet's `lib_symbols`), `duplicate` |
//!
//! **How a crate command reaches the project's one history.** The crate's planner is reachable only through
//! `SchEditor`, which keeps its own `Session` over its own documents. The project session (one history over
//! schematics, board and `.kicad_pro`, WAVE2.md 1.3) holds the documents the page addresses (node ids are the
//! page's item addresses). So the web crate keeps a *planning copy*: a `SchEditor` opened on the current bytes
//! of the project's schematic files (`Planner`). A schematic step runs the crate commands on the copy, then
//! edits the project's own documents to print exactly what the copy prints (`patch_plan`: the smallest tree
//! edits that turn one into the other, atoms set in place so every top-level item keeps its node), as one
//! command of the project session; the command checks the result byte for byte before it is accepted
//! (otherwise it changes nothing and a coarser plan, whole top-level items replaced, is tried; then the step
//! is refused). Undo and redo run on the project session (exact bytes, as every step) and on the copy; when
//! the copy cannot follow (a tree command on a schematic, a rebuilt copy, undo past its first step) it is
//! dropped and opened again on the next schematic step. Request `metaclaw-kicad-sch-W-3.md` asks the crate for
//! a planner over a caller's documents, which would make the copy unnecessary.

use std::collections::{BTreeSet, HashMap};

use metaclaw_kicad::{Document, EditError, Layout, NodeId, Recording, TreeCommand};
use metaclaw_kicad_sch::edit::{NewLabelKind, SymbolFlag};
use metaclaw_kicad_sch::{Mirror, Pt, SchCommand as Crate, SchEditor, SeededUuids, UuidSource};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ErrorKind};
use crate::sch::{SchItem, SchModel};

// ---------------------------------------------------------------------------------------- page commands

fn yes() -> bool {
    true
}

/// The page's schematic command (`SchCommand` of `types/sch.ts`): tag `op`, unknown fields refused.
/// `snap` (move), `bus` (wire), `shape` (label), `mirror` (symbol) and the four ops `sch_set_field_visible`,
/// `sch_set_flag`, `sch_rename_label`, `sch_add_text` are the additions of W4 (`REL-W-6.md`).
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum PageSchCommand {
    #[serde(rename = "sch_move")]
    Move {
        sheet: String,
        items: Vec<SchItem>,
        dx: f64,
        dy: f64,
        #[serde(default = "yes")]
        attached: bool,
        #[serde(default = "yes")]
        stretch: bool,
        #[serde(default)]
        snap: Option<f64>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_rotate")]
    Rotate {
        sheet: String,
        items: Vec<SchItem>,
        #[serde(rename = "quarterTurns")]
        quarter_turns: u8,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_mirror")]
    Mirror {
        sheet: String,
        items: Vec<SchItem>,
        axis: String,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_set_field")]
    SetField {
        sheet: String,
        item: SchItem,
        field: String,
        value: String,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_set_field_visible")]
    SetFieldVisible {
        sheet: String,
        item: SchItem,
        field: String,
        visible: bool,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_set_flag")]
    SetFlag {
        sheet: String,
        item: SchItem,
        flag: SymbolFlag,
        value: bool,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_delete")]
    Delete {
        sheet: String,
        items: Vec<SchItem>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_wire")]
    AddWire {
        sheet: String,
        points: Vec<[f64; 2]>,
        #[serde(default)]
        bus: bool,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_junction")]
    AddJunction {
        sheet: String,
        at: [f64; 2],
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_no_connect")]
    AddNoConnect {
        sheet: String,
        at: [f64; 2],
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_label")]
    AddLabel {
        sheet: String,
        kind: String,
        text: String,
        at: [f64; 2],
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        shape: Option<String>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_text")]
    AddText {
        sheet: String,
        text: String,
        at: [f64; 2],
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_rename_label")]
    RenameLabel {
        sheet: String,
        item: SchItem,
        text: String,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_add_symbol")]
    AddSymbol {
        sheet: String,
        #[serde(rename = "libId")]
        lib_id: String,
        at: [f64; 2],
        #[serde(default)]
        angle: f64,
        #[serde(default = "one")]
        unit: u32,
        #[serde(default)]
        mirror: Option<String>,
        #[serde(default)]
        label: Option<String>,
    },
    #[serde(rename = "sch_duplicate")]
    Duplicate {
        sheet: String,
        items: Vec<SchItem>,
        dx: f64,
        dy: f64,
        #[serde(default)]
        label: Option<String>,
    },
}

fn one() -> u32 {
    1
}

impl PageSchCommand {
    pub fn sheet(&self) -> &str {
        match self {
            PageSchCommand::Move { sheet, .. }
            | PageSchCommand::Rotate { sheet, .. }
            | PageSchCommand::Mirror { sheet, .. }
            | PageSchCommand::SetField { sheet, .. }
            | PageSchCommand::SetFieldVisible { sheet, .. }
            | PageSchCommand::SetFlag { sheet, .. }
            | PageSchCommand::Delete { sheet, .. }
            | PageSchCommand::AddWire { sheet, .. }
            | PageSchCommand::AddJunction { sheet, .. }
            | PageSchCommand::AddNoConnect { sheet, .. }
            | PageSchCommand::AddLabel { sheet, .. }
            | PageSchCommand::AddText { sheet, .. }
            | PageSchCommand::RenameLabel { sheet, .. }
            | PageSchCommand::AddSymbol { sheet, .. }
            | PageSchCommand::Duplicate { sheet, .. } => sheet,
        }
    }

    pub fn page_label(&self) -> Option<&str> {
        match self {
            PageSchCommand::Move { label, .. }
            | PageSchCommand::Rotate { label, .. }
            | PageSchCommand::Mirror { label, .. }
            | PageSchCommand::SetField { label, .. }
            | PageSchCommand::SetFieldVisible { label, .. }
            | PageSchCommand::SetFlag { label, .. }
            | PageSchCommand::Delete { label, .. }
            | PageSchCommand::AddWire { label, .. }
            | PageSchCommand::AddJunction { label, .. }
            | PageSchCommand::AddNoConnect { label, .. }
            | PageSchCommand::AddLabel { label, .. }
            | PageSchCommand::AddText { label, .. }
            | PageSchCommand::RenameLabel { label, .. }
            | PageSchCommand::AddSymbol { label, .. }
            | PageSchCommand::Duplicate { label, .. } => label.as_deref(),
        }
    }

    /// Whether the step can change the netlist's connectivity (`SchStepPart.netlistChanged`). A field value,
    /// a field's visibility, a text, DNP, BOM and simulation flags leave every net as it was; everything else
    /// is assumed to change it.
    pub fn net_changing(&self) -> bool {
        match self {
            PageSchCommand::SetField { field, .. } => field == "Reference",
            PageSchCommand::SetFieldVisible { .. } | PageSchCommand::AddText { .. } => false,
            PageSchCommand::SetFlag { flag, .. } => *flag == SymbolFlag::ExcludeFromBoard,
            _ => true,
        }
    }
}

// ------------------------------------------------------------------------------------------ translation

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::BadCommand, message)
}

fn finite(name: &str, v: f64) -> Result<f64, ApiError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(bad(format!("{name} must be a finite number")))
    }
}

fn pt(name: &str, p: [f64; 2]) -> Result<Pt, ApiError> {
    Ok(Pt {
        x: finite(name, p[0])?,
        y: finite(name, p[1])?,
    })
}

/// A page command in the crate's terms.
pub struct Translated {
    /// The sheet's file (workspace path).
    pub file: String,
    pub commands: Vec<Crate>,
    /// The page items the step keeps addressing (moved, turned, edited); `None` for commands that make new
    /// items (the reply then selects what was added) or remove them.
    pub keep: Option<Vec<SchItem>>,
}

fn symbol_only(items: &[SchItem], what: &str) -> Result<(), ApiError> {
    if let Some(it) = items.iter().find(|i| i.kind != "symbol") {
        return Err(bad(format!(
            "{what} turns symbols only (the item {} is a {})",
            it.node, it.kind
        )));
    }
    Ok(())
}

fn top(it: &SchItem) -> SchItem {
    SchItem {
        pin: None,
        field: None,
        sheet_pin: None,
        ..it.clone()
    }
}

/// Translate one page command against the current model. Nothing changes.
pub fn translate(model: &SchModel, cmd: &PageSchCommand) -> Result<Translated, ApiError> {
    let inst = model.instance(cmd.sheet())?;
    let instance = &model.project.instances[inst];
    let file = instance.file.clone();
    let uuid = |it: &SchItem| model.uuid_of(inst, it);
    let uuids = |items: &[SchItem]| -> Result<Vec<String>, ApiError> {
        if items.is_empty() {
            return Err(bad("the command names no items"));
        }
        let mut out: Vec<String> = Vec::with_capacity(items.len());
        for it in items {
            // A pin or field of a symbol names its symbol here; a sheet pin is an item of its own.
            let target = if it.sheet_pin.is_some() {
                it.clone()
            } else {
                top(it)
            };
            let u = uuid(&target)?;
            if !out.contains(&u) {
                out.push(u);
            }
        }
        Ok(out)
    };
    let symbol_uuid = |it: &SchItem| -> Result<String, ApiError> {
        if it.kind != "symbol" {
            return Err(bad(format!(
                "the item {} is a {}, not a symbol",
                it.node, it.kind
            )));
        }
        uuid(&top(it))
    };
    let (commands, keep) = match cmd {
        PageSchCommand::Move {
            items,
            dx,
            dy,
            attached,
            snap,
            ..
        } => {
            if !attached {
                return Err(bad(
                    "sch_move carries what sits on the moved pins (attached: true); a move without it is not offered",
                ));
            }
            let mut list = uuids(items)?;
            // Power symbols on the moved pins follow, as `attached()` shows them (the crate itself would keep them
            // in place with a wire to the new pin end).
            let moving: Vec<SchItem> = items.iter().map(top).collect();
            for f in model.attached(cmd.sheet(), &moving, false)?.follow {
                if f.kind == "symbol" && model.is_power(inst, &f) {
                    let u = uuid(&f)?;
                    if !list.contains(&u) {
                        list.push(u);
                    }
                }
            }
            (
                vec![Crate::Move {
                    file: file.clone(),
                    items: list,
                    delta: Pt {
                        x: finite("dx", *dx)?,
                        y: finite("dy", *dy)?,
                    },
                    snap: *snap,
                }],
                Some(items.iter().map(top).collect()),
            )
        }
        PageSchCommand::Rotate {
            items,
            quarter_turns,
            ..
        } => {
            symbol_only(items, "sch_rotate")?;
            let turns: &[bool] = match quarter_turns {
                1 => &[true],
                2 => &[true, true],
                3 => &[false],
                _ => return Err(bad("quarterTurns is 1, 2 or 3")),
            };
            let mut out = Vec::new();
            for u in uuids(items)? {
                for &ccw in turns {
                    out.push(Crate::Rotate {
                        file: file.clone(),
                        symbol: u.clone(),
                        ccw,
                    });
                }
            }
            (out, Some(items.iter().map(top).collect()))
        }
        PageSchCommand::Mirror { items, axis, .. } => {
            symbol_only(items, "sch_mirror")?;
            let axis = match axis.as_str() {
                "x" => Mirror::X,
                "y" => Mirror::Y,
                _ => return Err(bad("axis is x or y")),
            };
            let out = uuids(items)?
                .into_iter()
                .map(|u| Crate::Mirror {
                    file: file.clone(),
                    symbol: u,
                    axis,
                })
                .collect();
            (out, Some(items.iter().map(top).collect()))
        }
        PageSchCommand::SetField {
            item, field, value, ..
        } => {
            let symbol = symbol_uuid(item)?;
            let c = match field.as_str() {
                "Reference" => Crate::SetReference {
                    file: file.clone(),
                    symbol,
                    path: (model.project.instances_of(&file).count() > 1)
                        .then(|| instance.path.clone()),
                    reference: value.clone(),
                },
                "Unit" => {
                    return Err(ApiError::new(
                        ErrorKind::Refused,
                        "The unit of a placed symbol cannot be changed here.",
                    ));
                }
                _ => Crate::SetField {
                    file: file.clone(),
                    symbol,
                    name: field.clone(),
                    value: value.clone(),
                },
            };
            (vec![c], Some(vec![top(item)]))
        }
        PageSchCommand::SetFieldVisible {
            item,
            field,
            visible,
            ..
        } => (
            vec![Crate::SetFieldVisible {
                file: file.clone(),
                symbol: symbol_uuid(item)?,
                name: field.clone(),
                visible: *visible,
            }],
            Some(vec![top(item)]),
        ),
        PageSchCommand::SetFlag {
            item, flag, value, ..
        } => (
            vec![Crate::SetFlag {
                file: file.clone(),
                symbol: symbol_uuid(item)?,
                flag: *flag,
                value: *value,
            }],
            Some(vec![top(item)]),
        ),
        PageSchCommand::Delete { items, .. } => (
            vec![Crate::Delete {
                file: file.clone(),
                items: uuids(items)?,
            }],
            None,
        ),
        PageSchCommand::AddWire { points, bus, .. } => {
            let mut pts = Vec::with_capacity(points.len());
            for p in points {
                pts.push(pt("a point", *p)?);
            }
            (
                vec![Crate::AddWire {
                    file: file.clone(),
                    points: pts,
                    bus: *bus,
                }],
                None,
            )
        }
        PageSchCommand::AddJunction { at, .. } => (
            vec![Crate::AddJunction {
                file: file.clone(),
                at: pt("at", *at)?,
            }],
            None,
        ),
        PageSchCommand::AddNoConnect { at, .. } => (
            vec![Crate::AddNoConnect {
                file: file.clone(),
                at: pt("at", *at)?,
            }],
            None,
        ),
        PageSchCommand::AddLabel {
            kind,
            text,
            at,
            angle,
            shape,
            ..
        } => {
            let kind = match kind.as_str() {
                "local" => NewLabelKind::Local,
                "global" => NewLabelKind::Global,
                "hierarchical" => NewLabelKind::Hierarchical,
                "directive" => {
                    return Err(bad("a directive label cannot be added here"));
                }
                _ => return Err(bad("kind is local, global or hierarchical")),
            };
            (
                vec![Crate::AddLabel {
                    file: file.clone(),
                    kind,
                    text: text.clone(),
                    at: pt("at", *at)?,
                    angle: finite("angle", *angle)?,
                    shape: shape.clone().unwrap_or_else(|| "input".to_string()),
                }],
                None,
            )
        }
        PageSchCommand::AddText {
            text, at, angle, ..
        } => (
            vec![Crate::AddText {
                file: file.clone(),
                text: text.clone(),
                at: pt("at", *at)?,
                angle: finite("angle", *angle)?,
            }],
            None,
        ),
        PageSchCommand::RenameLabel { item, text, .. } => {
            if item.kind != "label" {
                return Err(bad(format!(
                    "the item {} is a {}, not a label",
                    item.node, item.kind
                )));
            }
            (
                vec![Crate::RenameLabel {
                    file: file.clone(),
                    label: uuid(&top(item))?,
                    text: text.clone(),
                }],
                Some(vec![top(item)]),
            )
        }
        PageSchCommand::AddSymbol {
            lib_id,
            at,
            angle,
            unit,
            mirror,
            ..
        } => {
            let mirror = match mirror.as_deref() {
                None => None,
                Some("x") => Some(Mirror::X),
                Some("y") => Some(Mirror::Y),
                Some(_) => return Err(bad("mirror is x or y")),
            };
            (
                vec![Crate::AddSymbol {
                    file: file.clone(),
                    lib_id: lib_id.clone(),
                    library: None,
                    at: pt("at", *at)?,
                    angle: finite("angle", *angle)?,
                    mirror,
                    unit: *unit,
                    annotate: true,
                }],
                None,
            )
        }
        PageSchCommand::Duplicate { items, dx, dy, .. } => (
            vec![Crate::Duplicate {
                file: file.clone(),
                items: uuids(items)?,
                delta: Pt {
                    x: finite("dx", *dx)?,
                    y: finite("dy", *dy)?,
                },
            }],
            None,
        ),
    };
    for c in &commands {
        c.validate()
            .map_err(|m| bad(format!("{}: {m}", c.kind())))?;
    }
    Ok(Translated {
        file,
        commands,
        keep,
    })
}

// ------------------------------------------------------------------------------------------------ uuids

/// New uuids of a schematic step: the page's (the worker draws them from `crypto.getRandomValues`), then
/// uuids of a seeded sequence. Never one the project already holds or this step gave out.
pub struct StepUuids<'a> {
    pool: std::vec::IntoIter<String>,
    seeded: SeededUuids,
    taken: &'a BTreeSet<String>,
    given: BTreeSet<String>,
}

impl<'a> StepUuids<'a> {
    pub fn new(pool: Vec<String>, seed: u64, taken: &'a BTreeSet<String>) -> Self {
        StepUuids {
            pool: pool.into_iter(),
            seeded: SeededUuids::new(seed),
            taken,
            given: BTreeSet::new(),
        }
    }
}

impl UuidSource for StepUuids<'_> {
    fn next_uuid(&mut self) -> String {
        loop {
            let u = self.pool.next().unwrap_or_else(|| self.seeded.next_uuid());
            if !self.taken.contains(&u) && self.given.insert(u.clone()) {
                return u;
            }
        }
    }
}

/// Every uuid the project's schematic files hold (symbols and their pins, lines, labels, junctions, no-connects,
/// bus entries, sheets and their pins, texts, text boxes, images, the files themselves).
pub fn project_uuids(model: &SchModel) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for s in model.project.files.values() {
        out.insert(s.uuid.clone());
        for y in &s.symbols {
            out.insert(y.uuid.clone());
            out.extend(y.pins.iter().map(|p| p.uuid.clone()));
        }
        out.extend(s.lines.iter().map(|x| x.uuid.clone()));
        out.extend(s.bus_entries.iter().map(|x| x.uuid.clone()));
        out.extend(s.junctions.iter().map(|x| x.uuid.clone()));
        out.extend(s.no_connects.iter().map(|x| x.uuid.clone()));
        out.extend(s.labels.iter().map(|x| x.uuid.clone()));
        for sh in &s.sheets {
            out.insert(sh.uuid.clone());
            out.extend(sh.pins.iter().map(|p| p.uuid.clone()));
        }
        out.extend(s.texts.iter().map(|x| x.uuid.clone()));
        out.extend(s.text_boxes.iter().map(|x| x.uuid.clone()));
        out.extend(s.images.iter().map(|x| x.uuid.clone()));
    }
    out.remove("");
    out
}

// --------------------------------------------------------------------------------------- the planning copy

/// The crate's editor on a copy of the project's schematic files (see the module comment).
pub struct Planner {
    pub editor: SchEditor,
    /// Which copy this is: marks of steps made on an earlier copy cannot be undone on this one.
    pub generation: u64,
}

impl Planner {
    /// Open a copy from the current bytes of the project's schematic documents.
    pub fn open(
        root: &str,
        docs: Vec<(String, Vec<u8>)>,
        generation: u64,
    ) -> Result<Planner, ApiError> {
        let mut parsed = Vec::with_capacity(docs.len());
        for (path, bytes) in docs {
            let doc = metaclaw_kicad::parse_bytes(&bytes).map_err(|e| {
                ApiError::new(
                    ErrorKind::Schematic,
                    format!("the sheet does not read: {e}"),
                )
                .with_path(&path)
            })?;
            parsed.push((path, doc));
        }
        let editor = SchEditor::open(root, parsed).map_err(|e| {
            let mut err = ApiError::new(ErrorKind::Schematic, e.message.clone());
            if let Some(f) = &e.file {
                err = err.with_path(f);
            }
            err
        })?;
        Ok(Planner { editor, generation })
    }

    /// Whether the copy prints `file` as `bytes`.
    pub fn prints(&self, file: &str, bytes: &[u8]) -> bool {
        self.editor
            .serialize(file)
            .is_ok_and(|b| b.as_slice() == bytes)
    }
}

// ------------------------------------------------------------------------------------------ the patch

/// One planned edit of a project document, addressed by the node ids of that document.
#[derive(Clone, Debug)]
pub enum PatchEdit {
    /// The atom gets this raw text (its leading whitespace stays).
    Atom {
        atom: NodeId,
        raw: String,
    },
    /// A node read from `text` (its own leading whitespace included) goes before `before`, or at the end.
    Insert {
        parent: NodeId,
        before: Option<NodeId>,
        text: String,
    },
    Remove {
        node: NodeId,
    },
    /// The node is replaced by one read from `text` (leading whitespace included).
    Replace {
        node: NodeId,
        text: String,
    },
}

/// How finely a patch follows the copy: `Fine` descends into changed lists so every top-level item (and every
/// unchanged list inside one) keeps its node; `Coarse` replaces changed top-level items whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchMode {
    Fine,
    Coarse,
}

/// Deepest list level a fine patch descends to (KiCad schematics nest about eight levels).
const MAX_PATCH_DEPTH: usize = 48;

fn uuid_key(doc: &Document, node: NodeId) -> Option<String> {
    if !doc.is_list(node) {
        return None;
    }
    let u = doc.find_list(node, "uuid")?;
    doc.str_at(u, 1).map(|s| s.into_owned())
}

#[derive(Clone, Copy, Debug)]
enum Align {
    Same(usize),
    Change(usize, usize),
    Del(usize),
    Ins(usize),
}

/// The edits that make the children of `a` (in `ours`) print as the children of `b` (in `theirs`).
fn diff_list(
    ours: &Document,
    a: NodeId,
    theirs: &Document,
    b: NodeId,
    depth: usize,
    mode: PatchMode,
    out: &mut Vec<PatchEdit>,
) {
    let ca = ours.children(a);
    let cb = theirs.children(b);
    let ta: Vec<String> = ca.iter().map(|&n| ours.print_node(n)).collect();
    let tb: Vec<String> = cb.iter().map(|&n| theirs.print_node(n)).collect();
    let (na, nb) = (ca.len(), cb.len());
    let mut p = 0;
    while p < na && p < nb && ta[p] == tb[p] {
        p += 1;
    }
    let mut s = 0;
    while s < na - p && s < nb - p && ta[na - 1 - s] == tb[nb - 1 - s] {
        s += 1;
    }
    if p == na && p == nb {
        return;
    }
    let (ea, eb) = (na - s, nb - s);
    let key = |doc: &Document, n: NodeId, t: &str| match uuid_key(doc, n) {
        Some(u) => format!("u:{u}"),
        None => format!("t:{t}"),
    };
    let ka: Vec<String> = (p..ea).map(|i| key(ours, ca[i], &ta[i])).collect();
    let kb: Vec<String> = (p..eb).map(|j| key(theirs, cb[j], &tb[j])).collect();
    let mut in_a: HashMap<&str, usize> = HashMap::new();
    for k in &ka {
        *in_a.entry(k.as_str()).or_default() += 1;
    }
    let mut in_b: HashMap<&str, usize> = HashMap::new();
    for k in &kb {
        *in_b.entry(k.as_str()).or_default() += 1;
    }
    let mut ops: Vec<Align> = Vec::new();
    let (mut i, mut j) = (p, p);
    while i < ea || j < eb {
        let ki = (i < ea).then(|| ka[i - p].as_str());
        let kj = (j < eb).then(|| kb[j - p].as_str());
        match (ki, kj) {
            (Some(x), Some(y)) if x == y => {
                ops.push(if ta[i] == tb[j] {
                    Align::Same(i)
                } else {
                    Align::Change(i, j)
                });
                i += 1;
                j += 1;
            }
            // Two items without a uuid at the same place, both atoms or both lists with one head (a `(at ..)`, a
            // `(property ..)`, a point): the same item, changed. Items with a uuid pair by it alone.
            (Some(x), Some(y))
                if x.starts_with("t:")
                    && y.starts_with("t:")
                    && ours.is_list(ca[i]) == theirs.is_list(cb[j])
                    && (!ours.is_list(ca[i]) || ours.head(ca[i]) == theirs.head(cb[j])) =>
            {
                ops.push(Align::Change(i, j));
                i += 1;
                j += 1;
            }
            (Some(x), _) if !in_b.contains_key(x) => {
                ops.push(Align::Del(i));
                i += 1;
            }
            (_, Some(y)) if !in_a.contains_key(y) => {
                ops.push(Align::Ins(j));
                j += 1;
            }
            (Some(_), Some(_)) => {
                // Both keys appear elsewhere (a reordered or repeated item): change in place when the shapes
                // agree, else remove and insert.
                let same_shape = ours.is_list(ca[i]) == theirs.is_list(cb[j])
                    && (!ours.is_list(ca[i]) || ours.head(ca[i]) == theirs.head(cb[j]));
                if same_shape {
                    ops.push(Align::Change(i, j));
                } else {
                    ops.push(Align::Del(i));
                    ops.push(Align::Ins(j));
                }
                i += 1;
                j += 1;
            }
            (Some(_), None) => {
                ops.push(Align::Del(i));
                i += 1;
            }
            (None, Some(_)) => {
                ops.push(Align::Ins(j));
                j += 1;
            }
            (None, None) => break,
        }
    }
    // The node of ours each insertion goes before: the next kept or changed one, else the first of the common
    // suffix, else the end.
    let mut next_kept: Vec<Option<NodeId>> = vec![None; ops.len()];
    let mut anchor: Option<NodeId> = (s > 0).then(|| ca[ea]);
    for (k, op) in ops.iter().enumerate().rev() {
        next_kept[k] = anchor;
        if let Align::Same(i) | Align::Change(i, _) = *op {
            anchor = Some(ca[i]);
        }
    }
    for (k, op) in ops.iter().enumerate() {
        match *op {
            Align::Same(..) => {}
            Align::Del(i) => out.push(PatchEdit::Remove { node: ca[i] }),
            Align::Ins(j) => out.push(PatchEdit::Insert {
                parent: a,
                before: next_kept[k],
                text: tb[j].clone(),
            }),
            Align::Change(i, j) => {
                let (x, y) = (ca[i], cb[j]);
                let atoms = !ours.is_list(x) && !theirs.is_list(y);
                if atoms
                    && ours.ws(x) == theirs.ws(y)
                    && let Some(raw) = theirs.raw(y)
                {
                    out.push(PatchEdit::Atom {
                        atom: x,
                        raw: raw.to_string(),
                    });
                    continue;
                }
                let descend = mode == PatchMode::Fine
                    && depth < MAX_PATCH_DEPTH
                    && ours.is_list(x)
                    && theirs.is_list(y)
                    && ours.ws(x) == theirs.ws(y)
                    && ours.close_ws(x) == theirs.close_ws(y);
                if descend {
                    diff_list(ours, x, theirs, y, depth + 1, mode, out);
                } else {
                    out.push(PatchEdit::Replace {
                        node: x,
                        text: tb[j].clone(),
                    });
                }
            }
        }
    }
}

/// The edits that make document `ours` print as `theirs`.
pub fn patch_plan(ours: &Document, theirs: &Document, mode: PatchMode) -> Vec<PatchEdit> {
    let mut out = Vec::new();
    let (a, b) = (ours.root(), theirs.root());
    if ours.ws(a) != theirs.ws(b) || ours.close_ws(a) != theirs.close_ws(b) {
        // The root's own whitespace differs (no edit of the crate does this): the coarse fallback cannot help
        // either; the check in the command refuses the step.
        return out;
    }
    diff_list(ours, a, theirs, b, 0, mode, &mut out);
    out
}

fn apply_edit(rec: &mut Recording<'_>, key: &str, e: &PatchEdit) -> Result<(), EditError> {
    match e {
        PatchEdit::Atom { atom, raw } => rec.edit(key, |d| d.set_atom(*atom, raw)),
        PatchEdit::Insert {
            parent,
            before,
            text,
        } => {
            let node = rec.doc_mut(key)?.parse_node(text)?;
            rec.edit(key, |d| {
                let index = match before {
                    Some(b) => d.index_of(*b).ok_or(EditError::NotAttached)?,
                    None => d.len(*parent),
                };
                d.insert_child(*parent, index, node, Layout::Verbatim)
            })
        }
        PatchEdit::Remove { node } => rec.edit(key, |d| d.remove_node(*node)),
        PatchEdit::Replace { node, text } => {
            let new = rec.doc_mut(key)?.parse_node(text)?;
            rec.edit(key, |d| d.replace_node(*node, new, Layout::Verbatim))
        }
    }
}

/// The project-session command of a schematic step: the patches of every file, then a check that each file
/// prints exactly as the planning copy (`expected`); otherwise the command fails and changes nothing.
pub fn patch_command(label: &str, patches: Vec<(String, Vec<PatchEdit>, String)>) -> TreeCommand {
    let docs: Vec<String> = patches.iter().map(|(k, ..)| k.clone()).collect();
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    TreeCommand::new(label.to_string(), &refs, move |rec| {
        for (key, edits, _) in &patches {
            for e in edits {
                apply_edit(rec, key, e)?;
            }
        }
        for (key, _, expected) in &patches {
            if rec.doc(key)?.print() != *expected {
                return Err(EditError::ForeignEdit);
            }
        }
        Ok(())
    })
}

// ------------------------------------------------------------------------------------------- the reply

/// `SchStepPart` of a step reply.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SchStepPart {
    pub files: Vec<String>,
    pub instances: Vec<String>,
    pub netlist_changed: bool,
}

/// `StepReply.selectSch`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SchSelect {
    pub sheet: String,
    pub items: Vec<SchItem>,
}

/// The partition of the project's pins into nets (names left out): each net as its sorted (reference, pin)
/// pairs. Two projects with equal partitions connect the same pins.
pub fn partition(project: &metaclaw_kicad_sch::Project) -> BTreeSet<Vec<(String, String)>> {
    metaclaw_kicad_sch::build_netlist(project)
        .nets
        .iter()
        .map(|n| {
            let mut v: Vec<(String, String)> = n
                .nodes
                .iter()
                .map(|d| (d.reference.clone(), d.pin.clone()))
                .collect();
            v.sort();
            v
        })
        .collect()
}

/// Instance paths of every use of the files.
pub fn instances_of(model: &SchModel, files: &[String]) -> Vec<String> {
    model
        .project
        .instances
        .iter()
        .filter(|i| files.contains(&i.file))
        .map(|i| i.path.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patched(a: &str, b: &str, mode: PatchMode) -> (String, usize) {
        let mut session = metaclaw_kicad::Session::new();
        session
            .open("a", metaclaw_kicad::parse(a).unwrap())
            .unwrap();
        let theirs = metaclaw_kicad::parse(b).unwrap();
        let edits = patch_plan(session.document("a").unwrap(), &theirs, mode);
        let n = edits.len();
        session
            .execute(Box::new(patch_command(
                "t",
                vec![("a".to_string(), edits, theirs.print())],
            )))
            .unwrap();
        let out = String::from_utf8(session.serialize("a").unwrap()).unwrap();
        session.undo().unwrap();
        assert_eq!(session.serialize("a").unwrap(), a.as_bytes());
        (out, n)
    }

    #[test]
    fn patches_atoms_inserts_and_removals() {
        let a = "(kicad_sch\n\t(version 1)\n\t(wire\n\t\t(pts\n\t\t\t(xy 1 2) (xy 3 4)\n\t\t)\n\t\t(uuid \"a\")\n\t)\n\t(label \"x\"\n\t\t(at 1 2 0)\n\t\t(uuid \"b\")\n\t)\n)\n";
        let b = "(kicad_sch\n\t(version 1)\n\t(wire\n\t\t(pts\n\t\t\t(xy 1 2) (xy 5 4)\n\t\t)\n\t\t(uuid \"a\")\n\t)\n\t(junction\n\t\t(at 5 4)\n\t\t(uuid \"c\")\n\t)\n)\n";
        let (out, n) = patched(a, b, PatchMode::Fine);
        assert_eq!(out, b);
        assert_eq!(n, 3, "one atom, one removal, one insertion");
        let (out, _) = patched(a, b, PatchMode::Coarse);
        assert_eq!(out, b);
    }

    #[test]
    fn a_changed_item_keeps_its_node() {
        let a = "(kicad_sch\n\t(symbol\n\t\t(at 10 20 0)\n\t\t(uuid \"s\")\n\t)\n)\n";
        let b = "(kicad_sch\n\t(symbol\n\t\t(at 12.7 20 90)\n\t\t(uuid \"s\")\n\t)\n)\n";
        let mut session = metaclaw_kicad::Session::new();
        session
            .open("a", metaclaw_kicad::parse(a).unwrap())
            .unwrap();
        let before = session
            .document("a")
            .unwrap()
            .children(session.document("a").unwrap().root());
        let theirs = metaclaw_kicad::parse(b).unwrap();
        let edits = patch_plan(session.document("a").unwrap(), &theirs, PatchMode::Fine);
        assert!(edits.iter().all(|e| matches!(e, PatchEdit::Atom { .. })));
        session
            .execute(Box::new(patch_command(
                "t",
                vec![("a".to_string(), edits, theirs.print())],
            )))
            .unwrap();
        let doc = session.document("a").unwrap();
        assert_eq!(doc.children(doc.root()), before);
        assert_eq!(doc.print(), b);
    }

    #[test]
    fn a_wrong_expectation_changes_nothing() {
        let a = "(kicad_sch\n\t(version 1)\n)\n";
        let mut session = metaclaw_kicad::Session::new();
        session
            .open("a", metaclaw_kicad::parse(a).unwrap())
            .unwrap();
        let theirs = metaclaw_kicad::parse("(kicad_sch\n\t(version 2)\n)\n").unwrap();
        let edits = patch_plan(session.document("a").unwrap(), &theirs, PatchMode::Fine);
        let r = session.execute(Box::new(patch_command(
            "t",
            vec![("a".to_string(), edits, "something else".to_string())],
        )));
        assert!(r.is_err());
        assert_eq!(session.serialize("a").unwrap(), a.as_bytes());
        assert!(!session.history().can_undo());
    }
}
