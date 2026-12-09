//! The schematic edit commands as data (serde), so the browser can send a command and tests can replay a
//! sequence. Items are named by their uuid in the file (`file` is the project-relative sheet file); a sheet
//! pin is named by its own uuid. Coordinates are sheet millimetres (x right, y down).

use serde::{Deserialize, Serialize};

use crate::geom::{Mirror, Pt};

/// Symbol attributes that are a yes/no flag in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolFlag {
    /// `(dnp yes)`: do not populate.
    Dnp,
    /// `(in_bom no)`.
    ExcludeFromBom,
    /// `(on_board no)`.
    ExcludeFromBoard,
    /// `(exclude_from_sim yes)`.
    ExcludeFromSim,
}

/// The kinds of net label a command can add.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NewLabelKind {
    Local,
    Global,
    Hierarchical,
}

fn default_true() -> bool {
    true
}

fn default_unit() -> u32 {
    1
}

fn default_shape() -> String {
    "input".to_string()
}

/// One edit of a schematic project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SchCommand {
    /// Move items by `delta`. With `snap` (grid in mm, KiCad's default 1.27) the vector is adjusted so the
    /// first item's anchor lands on the grid. What is attached to a moved symbol's pins (or a moved sheet's
    /// pins) follows: labels, no-connect flags and junctions on a pin end move with it, wire ends there
    /// stretch, and a pin touching another symbol's pin directly gets a wire to keep the connection.
    Move {
        file: String,
        items: Vec<String>,
        delta: Pt,
        #[serde(default)]
        snap: Option<f64>,
    },
    /// Rotate a symbol by 90 degrees about its anchor (counter-clockwise on the screen when `ccw`, KiCad's
    /// R). Fields keep their places, as KiCad does; attached items follow the pins.
    Rotate {
        file: String,
        symbol: String,
        #[serde(default = "default_true")]
        ccw: bool,
    },
    /// Mirror a symbol about its anchor: `x` swaps top and bottom (`(mirror x)`), `y` left and right.
    Mirror {
        file: String,
        symbol: String,
        axis: Mirror,
    },
    /// Set the value of an existing field (Value, Footprint, Datasheet, a user field, ..). `Reference`
    /// sets the reference of the sheet's only instance (see `SetReference` for a repeated sheet).
    SetField {
        file: String,
        symbol: String,
        name: String,
        value: String,
    },
    /// Set the reference of a symbol in one sheet instance (`path` is the instance's uuid path, as in the
    /// symbol's `instances`); `None` when the sheet is used once.
    SetReference {
        file: String,
        symbol: String,
        #[serde(default)]
        path: Option<String>,
        reference: String,
    },
    AddField {
        file: String,
        symbol: String,
        name: String,
        value: String,
        #[serde(default)]
        visible: bool,
    },
    /// Remove a user field (the mandatory fields are refused).
    RemoveField {
        file: String,
        symbol: String,
        name: String,
    },
    SetFieldVisible {
        file: String,
        symbol: String,
        name: String,
        visible: bool,
    },
    SetFlag {
        file: String,
        symbol: String,
        flag: SymbolFlag,
        value: bool,
    },
    /// Delete items (symbols, wires, buses, labels, junctions, no-connects, texts, sheets, sheet pins, ..).
    /// A library symbol no longer used by the sheet leaves `lib_symbols`, as KiCad does.
    Delete {
        file: String,
        items: Vec<String>,
    },
    /// A wire (or bus) through the points: one KiCad line per segment. A junction is added where an end
    /// lands inside another wire or on two wire ends, as KiCad adds one.
    AddWire {
        file: String,
        points: Vec<Pt>,
        #[serde(default)]
        bus: bool,
    },
    AddJunction {
        file: String,
        at: Pt,
    },
    AddNoConnect {
        file: String,
        at: Pt,
    },
    AddLabel {
        file: String,
        kind: NewLabelKind,
        text: String,
        at: Pt,
        #[serde(default)]
        angle: f64,
        /// input, output, bidirectional, tri_state, passive (global and hierarchical labels).
        #[serde(default = "default_shape")]
        shape: String,
    },
    AddText {
        file: String,
        text: String,
        at: Pt,
        #[serde(default)]
        angle: f64,
    },
    /// Place a symbol. `lib_id` (`Nickname:Name`) is taken from the sheet's `lib_symbols` when present,
    /// otherwise from the library document opened under `library` (its symbol `Name`), copied into
    /// `lib_symbols` as KiCad does. Every instance of the sheet gets its next free reference (or
    /// `reference` + `?` style text when `annotate` is false).
    AddSymbol {
        file: String,
        lib_id: String,
        #[serde(default)]
        library: Option<String>,
        at: Pt,
        #[serde(default)]
        angle: f64,
        #[serde(default)]
        mirror: Option<Mirror>,
        #[serde(default = "default_unit")]
        unit: u32,
        #[serde(default = "default_true")]
        annotate: bool,
    },
    /// Copies of items moved by `delta`, with new uuids (symbols get the next free references).
    Duplicate {
        file: String,
        items: Vec<String>,
        delta: Pt,
    },
    /// A sheet pin on the sheet symbol `sheet` (in `file`) and the hierarchical label it connects to in the
    /// sheet's own file. `at` is moved onto the nearer vertical edge of the sheet.
    AddSheetPin {
        file: String,
        sheet: String,
        name: String,
        #[serde(default = "default_shape")]
        shape: String,
        at: Pt,
        label_at: Pt,
        #[serde(default)]
        label_angle: f64,
    },
    /// Change a label's text (a local, global or hierarchical label: renames its net).
    RenameLabel {
        file: String,
        label: String,
        text: String,
    },
}

/// Largest coordinate (and move vector) a command may carry, in millimetres. KiCad keeps schematic
/// coordinates as 32-bit counts of 100 nm (about 214 m); a sheet is at most a few metres.
pub const MAX_COORDINATE_MM: f64 = 100_000.0;

/// Shapes of global and hierarchical labels and of sheet pins (`LABEL_FLAG_SHAPE` names KiCad writes).
pub const LABEL_SHAPES: [&str; 5] = ["input", "output", "bidirectional", "tri_state", "passive"];

fn check_pt(what: &str, p: Pt) -> Result<(), String> {
    if p.x.is_finite()
        && p.y.is_finite()
        && p.x.abs() <= MAX_COORDINATE_MM
        && p.y.abs() <= MAX_COORDINATE_MM
    {
        Ok(())
    } else {
        Err(format!(
            "{what} ({}, {}) is not a finite point within {MAX_COORDINATE_MM} mm",
            p.x, p.y
        ))
    }
}

/// An angle KiCad can hold for a symbol, label, text or sheet pin, as 0, 90, 180 or 270.
pub fn right_angle(angle: f64) -> Option<f64> {
    if !angle.is_finite() {
        return None;
    }
    let a = angle.rem_euclid(360.0);
    let k = (a / 90.0).round();
    ((a - k * 90.0).abs() < 1e-9).then_some((k * 90.0).rem_euclid(360.0))
}

fn check_angle(what: &str, angle: f64) -> Result<(), String> {
    right_angle(angle)
        .map(|_| ())
        .ok_or_else(|| format!("{what} {angle} is not a multiple of 90 degrees"))
}

fn check_shape(shape: &str) -> Result<(), String> {
    if LABEL_SHAPES.contains(&shape) {
        Ok(())
    } else {
        Err(format!(
            "{shape:?} is not a label shape (one of {LABEL_SHAPES:?})"
        ))
    }
}

impl SchCommand {
    /// Refuse values no KiCad file can hold before anything is planned: non-finite or out-of-range
    /// numbers, angles that are not right angles, label shapes KiCad does not know (they are written into
    /// the file as a bare word), a grid that is not a positive finite number, empty texts and item lists.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            SchCommand::Move {
                items, delta, snap, ..
            } => {
                check_pt("the move vector", *delta)?;
                if let Some(g) = snap
                    && !(g.is_finite() && *g > 0.0 && *g <= MAX_COORDINATE_MM)
                {
                    return Err(format!("the grid {g} is not a positive finite number"));
                }
                if items.is_empty() {
                    return Err("no items given".into());
                }
            }
            SchCommand::Duplicate { items, delta, .. } => {
                check_pt("the move vector", *delta)?;
                if items.is_empty() {
                    return Err("no items given".into());
                }
            }
            SchCommand::Delete { items, .. } if items.is_empty() => {
                return Err("no items given".into());
            }
            SchCommand::AddWire { points, .. } => {
                for p in points {
                    check_pt("a wire point", *p)?;
                }
            }
            SchCommand::AddJunction { at, .. } | SchCommand::AddNoConnect { at, .. } => {
                check_pt("the position", *at)?;
            }
            SchCommand::AddLabel {
                kind,
                text,
                at,
                angle,
                shape,
                ..
            } => {
                check_pt("the label position", *at)?;
                check_angle("the label angle", *angle)?;
                if *kind != NewLabelKind::Local {
                    check_shape(shape)?;
                }
                if text.is_empty() {
                    return Err("a label needs a text".into());
                }
            }
            SchCommand::AddText {
                text, at, angle, ..
            } => {
                check_pt("the text position", *at)?;
                check_angle("the text angle", *angle)?;
                if text.is_empty() {
                    return Err("a text cannot be empty".into());
                }
            }
            SchCommand::AddSymbol {
                lib_id, at, angle, ..
            } => {
                check_pt("the symbol position", *at)?;
                check_angle("the symbol angle", *angle)?;
                if lib_id.is_empty() {
                    return Err("no lib_id given".into());
                }
            }
            SchCommand::AddSheetPin {
                name,
                shape,
                at,
                label_at,
                label_angle,
                ..
            } => {
                check_pt("the sheet pin position", *at)?;
                check_pt("the label position", *label_at)?;
                check_angle("the label angle", *label_angle)?;
                check_shape(shape)?;
                if name.is_empty() {
                    return Err("a sheet pin needs a name".into());
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// The command with its angles written as KiCad writes them (0, 90, 180 or 270; `-90` becomes 270).
    /// Call after `validate`; an angle that is not a right angle is left as it is.
    pub fn normalized(&self) -> SchCommand {
        let mut c = self.clone();
        match &mut c {
            SchCommand::AddLabel { angle, .. }
            | SchCommand::AddText { angle, .. }
            | SchCommand::AddSymbol { angle, .. }
            | SchCommand::AddSheetPin {
                label_angle: angle, ..
            } => {
                if let Some(a) = right_angle(*angle) {
                    *angle = a;
                }
            }
            _ => {}
        }
        c
    }

    /// The file the command edits first (`AddSheetPin` also edits the sheet's own file).
    pub fn file(&self) -> &str {
        match self {
            SchCommand::Move { file, .. }
            | SchCommand::Rotate { file, .. }
            | SchCommand::Mirror { file, .. }
            | SchCommand::SetField { file, .. }
            | SchCommand::SetReference { file, .. }
            | SchCommand::AddField { file, .. }
            | SchCommand::RemoveField { file, .. }
            | SchCommand::SetFieldVisible { file, .. }
            | SchCommand::SetFlag { file, .. }
            | SchCommand::Delete { file, .. }
            | SchCommand::AddWire { file, .. }
            | SchCommand::AddJunction { file, .. }
            | SchCommand::AddNoConnect { file, .. }
            | SchCommand::AddLabel { file, .. }
            | SchCommand::AddText { file, .. }
            | SchCommand::AddSymbol { file, .. }
            | SchCommand::Duplicate { file, .. }
            | SchCommand::AddSheetPin { file, .. }
            | SchCommand::RenameLabel { file, .. } => file,
        }
    }

    /// The command's name in its serialised form (`"move"`, `"add_symbol"`, ..).
    pub fn kind(&self) -> &'static str {
        match self {
            SchCommand::Move { .. } => "move",
            SchCommand::Rotate { .. } => "rotate",
            SchCommand::Mirror { .. } => "mirror",
            SchCommand::SetField { .. } => "set_field",
            SchCommand::SetReference { .. } => "set_reference",
            SchCommand::AddField { .. } => "add_field",
            SchCommand::RemoveField { .. } => "remove_field",
            SchCommand::SetFieldVisible { .. } => "set_field_visible",
            SchCommand::SetFlag { .. } => "set_flag",
            SchCommand::Delete { .. } => "delete",
            SchCommand::AddWire { .. } => "add_wire",
            SchCommand::AddJunction { .. } => "add_junction",
            SchCommand::AddNoConnect { .. } => "add_no_connect",
            SchCommand::AddLabel { .. } => "add_label",
            SchCommand::AddText { .. } => "add_text",
            SchCommand::AddSymbol { .. } => "add_symbol",
            SchCommand::Duplicate { .. } => "duplicate",
            SchCommand::AddSheetPin { .. } => "add_sheet_pin",
            SchCommand::RenameLabel { .. } => "rename_label",
        }
    }
}
