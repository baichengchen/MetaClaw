//! The adapter from the KiCad document crates to this crate's writer (feature `kicad-model`).
//!
//! - [`board::kicad_board_from_model`]: `metaclaw_kicad_pcb::Board` + project rules -> [`KicadBoard`];
//! - [`schematic::kicad_schematic_from_project`]: `metaclaw_kicad_sch::Project` -> [`KicadSchematic`] (flattened);
//! - [`netcheck::implied_netlist`]: the netlist the flattened schematic implies in Altium, for the acceptance test;
//! - [`export_altium_project`]: the one function for callers (the WebAssembly crate and the native exporter):
//!   a project's documents in, the files of an Altium project and the notes out.
//!
//! No file or process I/O; builds for `wasm32-unknown-unknown`.

pub mod board;
pub mod netcheck;
pub mod schematic;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use metaclaw_kicad::Document;
use metaclaw_kicad_pcb::{Board, ProjectRules};
use metaclaw_kicad_project::ProjectFile;
use metaclaw_kicad_sch::{Netlist, Project as SchProject};
use serde::{Deserialize, Serialize};

use crate::common::{IdSource, ListIds, SeededIds};
use crate::kicad_board::{
    BoardOptions, KicadBoard, convert_board, drop_unconnected_single_pad_nets,
};
use crate::kicad_sch::{
    GlobalLabels, KicadSchematic, SchematicOptions, convert_schematic, sheet_file_names,
};
use crate::project::{
    Project, ProjectSettings, Variant, align_component_kinds, assign_unique_ids,
    copy_component_parameters, write_project,
};

pub use board::{BoardInputs, kicad_board_from_model};
pub use netcheck::{ImpliedNet, ImpliedNetlist, implied_netlist};
pub use schematic::{
    SchematicSkips, field_placement, kicad_schematic_from_project, link_sheet_path,
};

/// A KiCad project's documents, as the caller holds them (already parsed; paths project-relative).
#[derive(Clone, Copy, Debug)]
pub struct ProjectDocuments<'a> {
    /// Project name: the stem of the `.kicad_pro` (`rx32_board`); names the Altium files.
    pub name: &'a str,
    /// Text of the `.kicad_pro` (net classes, rules, severities); KiCad's defaults when None.
    pub project_file: Option<&'a str>,
    /// Path of the root schematic among `sheets` (`rx32_board.kicad_sch`); `<name>.kicad_sch` when None.
    pub root_schematic: Option<&'a str>,
    /// Every schematic document of the hierarchy by project-relative path.
    pub sheets: &'a [(&'a str, &'a Document)],
    /// The board document.
    pub board: Option<&'a Document>,
}

/// Where Altium UNIQUEIDs come from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IdentifierSource {
    /// Deterministic: the same seed gives the same bytes.
    Seeded { seed: u64 },
    /// Ids from the caller (8 capital letters each), then seeded from `fallback_seed` when they run out.
    List {
        ids: Vec<String>,
        fallback_seed: u64,
    },
}

impl Default for IdentifierSource {
    fn default() -> Self {
        IdentifierSource::Seeded { seed: 20_261_115 }
    }
}

/// Options of the export. The defaults are the coordinator's decisions (COORDINATOR.md, "Altium global labels"):
/// same-named nets joined by name (`HierarchyMode` 3) with local nets named by KiCad's instance path.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportOptions {
    #[serde(default)]
    pub ids: IdentifierSource,
    #[serde(default = "default_global_labels")]
    pub global_labels: GlobalLabels,
    /// Point size that draws KiCad's 1.27 mm text (see `SchematicOptions::font_size`).
    #[serde(default = "crate::kicad_sch::default_font_size")]
    pub font_size: u32,
    /// Face of the sheet fonts (see `SchematicOptions::font_name`).
    #[serde(default = "crate::kicad_sch::default_font_name")]
    pub font_name: String,
    /// Board placement and rule options of the writer (origin, DRC limit, fallback body rule).
    #[serde(default)]
    pub board: BoardOptions,
}

fn default_global_labels() -> GlobalLabels {
    GlobalLabels::GlobalNetLabels
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions {
            ids: IdentifierSource::default(),
            global_labels: default_global_labels(),
            font_size: crate::kicad_sch::default_font_size(),
            font_name: crate::kicad_sch::default_font_name(),
            board: BoardOptions::default(),
        }
    }
}

/// One note of the export, as data: `code` (`board.approximated`, `board.skipped`, `schematic.skipped`,
/// `schematic.approximated`, `link.unmatched`, `write.approximated`, `project.no_schematic`, `project.no_board`),
/// the item it is about and a sentence.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Note {
    pub code: String,
    pub item: String,
    pub text: String,
}

/// Counts of the export, for the caller's message and the tests.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportCounts {
    pub sheets: usize,
    pub schematic_components: usize,
    pub board_components: usize,
    pub nets: usize,
    /// Board footprints with a schematic path that found their symbol through the link key.
    pub linked: usize,
    /// Board footprints with a schematic path that found no symbol.
    pub unlinked: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportOutput {
    /// `(relative path, bytes)`: `<name>.PrjPcb`, one `.SchDoc` per sheet instance, `<name>.PcbDoc`.
    pub files: Vec<(String, Vec<u8>)>,
    pub notes: Vec<Note>,
    pub counts: ExportCounts,
}

/// Why an export failed: the stage and the object named by the writer or the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportError {
    pub stage: String,
    pub message: String,
}

impl std::fmt::Display for ExportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.stage, self.message)
    }
}

impl std::error::Error for ExportError {}

fn err(stage: &str, m: impl std::fmt::Display) -> ExportError {
    ExportError {
        stage: stage.to_string(),
        message: m.to_string(),
    }
}

/// Everything the export builds before writing, for callers and tests that want the intermediate data.
#[derive(Clone, Debug)]
pub struct Prepared {
    pub schematic: Option<KicadSchematic>,
    pub sch_project: Option<SchProject>,
    pub board: Option<KicadBoard>,
    pub notes: Vec<Note>,
}

/// Parse the project's model inputs (schematic hierarchy, board model with rules) and fill the writer's inputs.
pub fn prepare(docs: &ProjectDocuments) -> Result<Prepared, ExportError> {
    let mut notes = Vec::new();
    let pro = match docs.project_file {
        Some(t) => Some(
            ProjectFile::parse(&format!("{}.kicad_pro", docs.name), t.as_bytes())
                .map_err(|e| err("project file", e))?,
        ),
        None => None,
    };
    let settings = pro.as_ref().map(ProjectFile::settings);
    // KiCad's ERC severities (`erc.rule_severities` of the .kicad_pro) are not carried: the .PrjPcb gets no
    // [Electrical Rules Check] section and Altium keeps its default error reporting. Measured (polish review,
    // 2026-11-15): Altium Designer 24 opens a project with that section only when [Modification Levels],
    // [Difference Levels], [Electrical Rules Check] and [ERC Connection Matrix] are all there in full (Altium's own
    // example sections: opened, compiled, levels honoured); the section alone, or with a single entry beside the
    // other sections, fails on open ("Index was outside the bounds of the array"). The map from KiCad's checks to
    // Altium's Type<n> entries and Altium's default tables are not measured, so severities a project sets are
    // named in a note instead of being translated.
    if let Some(set) = docs.project_file.and_then(erc_severities_set)
        && !set.is_empty()
    {
        let shown: Vec<String> = set
            .iter()
            .take(12)
            .map(|(k, v)| format!("{k} = {v}"))
            .collect();
        notes.push(Note {
            code: "project.skipped".into(),
            item: format!("{}.kicad_pro", docs.name),
            text: format!(
                "{} ERC severities set in the KiCad project are not carried (Altium keeps its default error reporting): {}{}",
                set.len(),
                shown.join(", "),
                if set.len() > shown.len() { ", ..." } else { "" }
            ),
        });
    }
    let rules = match docs.project_file {
        Some(t) => ProjectRules::parse(t).map_err(|e| err("project rules", e.0))?,
        None => ProjectRules::kicad_defaults(),
    };
    let (schematic, sch_project) = if docs.sheets.is_empty() {
        (None, None)
    } else {
        let root = docs
            .root_schematic
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}.kicad_sch", docs.name));
        let p = SchProject::build(&root, docs.sheets.iter().map(|(p, d)| (*p, *d)))
            .map_err(|e| err("schematic", e))?;
        let (k, skips) = kicad_schematic_from_project(&p, docs.name);
        for (what, n) in &skips.counts {
            notes.push(Note {
                code: "schematic.skipped".into(),
                item: "schematic".into(),
                text: format!("{n} {what}"),
            });
        }
        (Some(k), Some(p))
    };
    let board = match docs.board {
        Some(doc) => {
            let mut b = Board::build(doc).map_err(|e| err("board", e))?;
            b.apply_rules(&rules);
            let kb = kicad_board_from_model(
                &b,
                doc,
                &BoardInputs {
                    rules: Some(&rules),
                    settings: settings.as_ref(),
                    name: docs.name,
                },
            );
            Some(kb)
        }
        None => None,
    };
    Ok(Prepared {
        schematic,
        sch_project,
        board,
        notes,
    })
}

/// The ERC severities a `.kicad_pro` sets itself (`erc.rule_severities`), sorted by check; None when the text is
/// not JSON of that shape. An empty or missing table means KiCad's defaults.
pub fn erc_severities_set(project_file: &str) -> Option<Vec<(String, String)>> {
    let v: serde_json::Value = serde_json::from_str(project_file).ok()?;
    let table = v.get("erc")?.get("rule_severities")?.as_object()?;
    let mut out: Vec<(String, String)> = table
        .iter()
        .map(|(k, s)| {
            (
                k.clone(),
                s.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| s.to_string()),
            )
        })
        .collect();
    out.sort();
    Some(out)
}

/// From a project's documents to the files of an Altium project plus the notes. Deterministic for a given
/// identifier source.
pub fn export_altium_project(
    docs: &ProjectDocuments,
    opt: &ExportOptions,
) -> Result<ExportOutput, ExportError> {
    let prepared = prepare(docs)?;
    export_prepared(docs.name, &prepared, opt)
}

/// The writing half of [`export_altium_project`] on inputs made by [`prepare`] (or by hand).
pub fn export_prepared(
    name: &str,
    prepared: &Prepared,
    opt: &ExportOptions,
) -> Result<ExportOutput, ExportError> {
    let mut notes = prepared.notes.clone();
    match (&prepared.schematic, &prepared.board) {
        (None, None) => {
            return Err(err(
                "input",
                "the project has neither a schematic nor a board: nothing to export",
            ));
        }
        (None, Some(_)) => notes.push(Note {
            code: "project.no_schematic".into(),
            item: name.to_string(),
            text: "no schematic among the documents: the Altium project holds the board only (no sheets, no component links)".into(),
        }),
        (Some(_), None) => notes.push(Note {
            code: "project.no_board".into(),
            item: name.to_string(),
            text: "no board among the documents: the Altium project holds the sheets only (no PcbDoc)".into(),
        }),
        (Some(_), Some(_)) => {}
    }
    let mut ids: Box<dyn IdSource> = match &opt.ids {
        IdentifierSource::Seeded { seed } => Box::new(SeededIds::new(*seed)),
        IdentifierSource::List { ids, fallback_seed } => {
            Box::new(ListIds::new(ids.clone(), *fallback_seed))
        }
    };
    let mut counts = ExportCounts::default();
    let mut sheets = Vec::new();
    let mut settings = ProjectSettings {
        hierarchy_mode: opt.global_labels.hierarchy_mode(),
        ..Default::default()
    };
    let mut links = HashMap::new();
    let mut variants: Vec<Variant> = Vec::new();
    if let Some(k) = &prepared.schematic {
        let conv = convert_schematic(
            k,
            &SchematicOptions {
                global_labels: opt.global_labels,
                font_size: opt.font_size,
                font_name: opt.font_name.clone(),
                ..Default::default()
            },
            ids.as_mut(),
        )
        .map_err(|e| err("schematic conversion", e))?;
        for w in &conv.warnings {
            notes.push(Note {
                code: "schematic.approximated".into(),
                item: w.object.clone(),
                text: w.message.clone(),
            });
        }
        if !conv.not_fitted.is_empty() {
            // KiCad's "do not populate" parts as Altium's own form: a project variant that leaves them unfitted
            // (each part is also drawn crossed out on its sheet, as KiCad draws it)
            variants.push(Variant {
                unique_id: ids.next_id(),
                description: "KiCad DNP".into(),
                not_fitted: conv.not_fitted.clone(),
            });
            notes.push(Note {
                code: "schematic.approximated".into(),
                item: "variant KiCad DNP".into(),
                text: format!(
                    "{} parts KiCad marks \"do not populate\" are crossed out on their sheets and not fitted in the project variant \"KiCad DNP\"",
                    conv.not_fitted.len()
                ),
            });
        }
        counts.sheets = conv.sheets.len();
        counts.schematic_components = conv.sheets.iter().map(|s| s.components.len()).sum();
        settings = conv.settings;
        links = conv.links;
        sheets = conv.sheets;
    }
    let mut board = None;
    if let Some(kb) = &prepared.board {
        for f in &kb.footprints {
            if f.path.is_empty() || prepared.schematic.is_none() {
                continue;
            }
            if links.contains_key(&f.path) {
                counts.linked += 1;
            } else {
                counts.unlinked += 1;
                notes.push(Note {
                    code: "link.unmatched".into(),
                    item: format!("footprint {}", f.reference),
                    text: format!(
                        "schematic path {} names no symbol of the schematic; Altium lists it as unmatched",
                        f.path
                    ),
                });
            }
        }
        let mut bo = opt.board.clone();
        bo.links = links.clone();
        // With a schematic and NetlistSinglePinNets=0, KiCad's "unconnected-(...)" one-pad nets are in no Altium
        // schematic net: kept on the board, Altium's Import Changes would propose removing each one.
        let mut owned;
        let mut kb = kb;
        if prepared.schematic.is_some() && !settings.netlist_single_pin_nets {
            owned = kb.clone();
            let n = drop_unconnected_single_pad_nets(&mut owned);
            if n > 0 {
                notes.push(Note {
                    code: "board.approximated".into(),
                    item: "KiCad board nets".into(),
                    text: format!(
                        "{n} one-pad nets KiCad names \"unconnected-(...)\" written as pads without a net (Altium's schematic netlist has no single-pin nets, so its Import Changes would remove them)"
                    ),
                });
                kb = &owned;
            }
        }
        let conv = convert_board(kb, &bo).map_err(|e| err("board conversion", e))?;
        for w in &conv.warnings {
            let code = if w.message.contains("not carried") || w.message.contains("not written") {
                "board.skipped"
            } else {
                "board.approximated"
            };
            notes.push(Note {
                code: code.into(),
                item: w.object.clone(),
                text: w.message.clone(),
            });
        }
        counts.board_components = conv.board.components.len();
        counts.nets = conv.board.nets.len();
        board = Some(conv.board);
    }
    if let Some(b) = board.as_mut()
        && !sheets.is_empty()
    {
        let np = copy_component_parameters(&sheets, b);
        if np > 0 {
            notes.push(Note {
                code: "board.approximated".into(),
                item: "component parameters".into(),
                text: format!(
                    "{np} board components carry their schematic part's parameters other than Comment (KiCad's symbol fields), as Altium's Import Changes would add them"
                ),
            });
        }
        let (ns, nb) = align_component_kinds(&mut sheets, b);
        if ns + nb > 0 {
            notes.push(Note {
                code: "schematic.approximated".into(),
                item: "component kinds".into(),
                text: format!(
                    "{ns} schematic parts whose footprint is a net tie made Altium net-tie parts, {nb} board components out of the BOM made \"Standard (No BOM)\" / \"Net Tie (No BOM)\" (Altium's Import Changes compares the kinds)"
                ),
            });
        }
    }
    let mut project = Project {
        name: name.to_string(),
        settings,
        sheets,
        board,
        board_unique_id: String::new(),
        extra: vec![],
        variants,
    };
    assign_unique_ids(&mut project, ids.as_mut());
    let out = write_project(&project).map_err(|e| err("write", e))?;
    for w in &out.warnings {
        notes.push(Note {
            code: "write.approximated".into(),
            item: w.object.clone(),
            text: w.message.clone(),
        });
    }
    Ok(ExportOutput {
        files: out.files,
        notes,
        counts,
    })
}

/// Sheet document names the export gives the flattened sheets (root first).
pub fn sheet_documents(k: &KicadSchematic) -> Vec<String> {
    sheet_file_names(k)
}

/// The implied netlist compared with KiCad's (`metaclaw_kicad_sch::build_netlist`): components and the partition
/// of pins into nets, with names.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct NetlistComparison {
    pub kicad_components: usize,
    pub implied_components: usize,
    /// References only one side has.
    pub components_only_kicad: Vec<String>,
    pub components_only_implied: Vec<String>,
    /// Components whose pin numbers differ: (reference, pins only in KiCad, pins only implied).
    pub pin_set_diffs: Vec<(String, Vec<String>, Vec<String>)>,
    pub kicad_nets: usize,
    pub implied_nets: usize,
    /// Implied nets that are not exactly one KiCad net (as pin sets).
    pub partition_diffs: Vec<String>,
    /// Nets with two or more pins whose KiCad name is not among the implied names.
    pub name_diffs: Vec<String>,
    /// Nets with two or more pins that carry more than one name (kept for the measurement of Altium's choice).
    pub several_names: usize,
    /// Nets with two or more pins and no name (Altium names them itself).
    pub unnamed_multi_pin: usize,
}

impl NetlistComparison {
    pub fn exact(&self) -> bool {
        self.components_only_kicad.is_empty()
            && self.components_only_implied.is_empty()
            && self.pin_set_diffs.is_empty()
            && self.partition_diffs.is_empty()
            && self.name_diffs.is_empty()
    }
}

/// Compare an implied netlist with KiCad's.
pub fn compare_netlists(implied: &ImpliedNetlist, kicad: &Netlist) -> NetlistComparison {
    let mut c = NetlistComparison {
        kicad_components: kicad.components.len(),
        implied_components: implied.components.len(),
        kicad_nets: kicad.nets.len(),
        implied_nets: implied.nets.len(),
        ..Default::default()
    };
    let mut kpins: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut pin_net: HashMap<(String, String), usize> = HashMap::new();
    for (ni, n) in kicad.nets.iter().enumerate() {
        for node in &n.nodes {
            kpins
                .entry(node.reference.clone())
                .or_default()
                .insert(node.pin.clone());
            pin_net.insert((node.reference.clone(), node.pin.clone()), ni);
        }
    }
    for comp in &kicad.components {
        kpins.entry(comp.reference.clone()).or_default();
    }
    for r in kpins.keys() {
        if !implied.components.contains_key(r) {
            c.components_only_kicad.push(r.clone());
        }
    }
    for (r, pins) in &implied.components {
        match kpins.get(r) {
            None => c.components_only_implied.push(r.clone()),
            Some(kp) => {
                if kp != pins {
                    c.pin_set_diffs.push((
                        r.clone(),
                        kp.difference(pins).cloned().collect(),
                        pins.difference(kp).cloned().collect(),
                    ));
                }
            }
        }
    }
    let mut seen_kicad: BTreeSet<usize> = BTreeSet::new();
    for n in &implied.nets {
        let ks: BTreeSet<Option<usize>> = n.pins.iter().map(|p| pin_net.get(p).copied()).collect();
        let label = n
            .names
            .first()
            .cloned()
            .unwrap_or_else(|| format!("<unnamed {:?}>", n.pins.iter().next()));
        if ks.len() != 1 || ks.contains(&None) {
            c.partition_diffs
                .push(format!("{label}: pins in KiCad nets {ks:?}"));
            continue;
        }
        let ki = ks.into_iter().next().flatten().unwrap_or(0);
        let kn = &kicad.nets[ki];
        if kn.nodes.len() != n.pins.len() {
            c.partition_diffs.push(format!(
                "{label}: {} pins, KiCad net {} has {}",
                n.pins.len(),
                kn.name,
                kn.nodes.len()
            ));
        }
        seen_kicad.insert(ki);
        if n.pins.len() >= 2 {
            if n.names.len() > 1 {
                c.several_names += 1;
            }
            if n.names.is_empty() {
                c.unnamed_multi_pin += 1;
            } else if !n.names.contains(&kn.name) {
                c.name_diffs
                    .push(format!("KiCad {:?}, implied {:?}", kn.name, n.names));
            }
        }
    }
    for (ki, kn) in kicad.nets.iter().enumerate() {
        if !seen_kicad.contains(&ki)
            && kn
                .nodes
                .iter()
                .any(|x| implied.components.contains_key(&x.reference))
        {
            c.partition_diffs
                .push(format!("KiCad net {} has no implied net", kn.name));
        }
    }
    c
}
