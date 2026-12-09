//! Group 2 (feature `project`): the file set of a workspace (`FileSet`, the wasm class `KicadFiles`) and one
//! session per open KiCad project (`ProjectSession`, the wasm class `KicadProject`). Pure Rust, tested natively;
//! `wasm.rs` only converts. JSON shapes are the site's `lib/kicad-doc/types/project.ts` and `types/common.ts`
//! (`HistoryState`), field for field.
//!
//! Ownership: a `FileSet` and the sessions opened from it share one `Files` (`Rc<RefCell<..>>`; the module is
//! single threaded). The file set keeps weak references to its sessions, so `current_bytes` sees edits; a
//! session keeps the file set alive. A panic inside any of them poisons all of them (natively; in WebAssembly a
//! panic is a trap and the worker discards the instance).

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::{Rc, Weak};

use metaclaw_kicad::{Composite, EditCommand, Session, Step};
use metaclaw_kicad_project::{
    FileKind, Limits, Manifest, ManifestFile, ManifestProject, OpenOptions, ProjectFile,
    ProjectInfo, ProjectSettings, Resolution, Workspace, WorkspaceInfo, ZipOptions, ZipTime,
    classify, path as wpath,
};
use serde::{Deserialize, Serialize};

use crate::command::{CommandSpec, Prepared, prepare};
use crate::error::{ApiError, ErrorKind};
use crate::panic::{payload_text, take_last_panic};

/// The limits every file set is created with (site: `KICAD_FILES_LIMITS`, WAVE2.md 2.2).
pub fn file_set_limits() -> Limits {
    Limits {
        max_files: 4_000,
        max_file_bytes: 32 << 20,
        max_total_bytes: 128 << 20,
        max_archive_bytes: 64 << 20,
        max_path_bytes: 512,
    }
}

/// Undo depth of a project session (site: `KICAD_UNDO_LIMIT`).
pub const UNDO_LIMIT: usize = 200;

// ------------------------------------------------------------------------------------------- wire shapes

/// `FileRow`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FileRow {
    pub path: String,
    pub kind: &'static str,
    pub bytes: u64,
}

fn row(path: &str, bytes: u64) -> FileRow {
    FileRow {
        path: path.to_string(),
        kind: classify(path).name(),
        bytes,
    }
}

/// `ManifestPlanFile`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PlanFile {
    pub path: String,
    pub bytes: Option<u64>,
}

/// `ManifestPlanProject`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PlanProject {
    pub id: String,
    pub label: String,
    pub name: String,
    pub folder: String,
    pub project_file: Option<String>,
    pub schematic_root: Option<String>,
    pub board: Option<String>,
    pub files: Vec<PlanFile>,
}

/// `ManifestPlan`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ManifestPlan {
    pub schema: u8,
    pub id: String,
    pub title: String,
    pub description: String,
    pub projects: Vec<PlanProject>,
}

/// `MissingReference`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MissingRef {
    pub kind: &'static str,
    pub from: String,
    pub target: String,
    pub reason: &'static str,
    #[serde(rename = "caseVariant", skip_serializing_if = "Option::is_none")]
    pub case_variant: Option<String>,
}

/// A row of `ProjectSummary::sheets`: the root schematic or a sheet file of the hierarchy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SheetUse {
    pub path: String,
    /// The number of sheet symbols that name the file (`SheetFile::instances` of the project crate, each
    /// schematic file read once; the root schematic: 1). Not the number of instances in the hierarchy: a file
    /// placed eight times in a sheet that is used four times counts 8 here and has 32 instances. Those are the
    /// rows of `sch_tree()`.
    pub instances: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Formats {
    pub board: Option<u64>,
    pub schematic: Option<u64>,
}

/// `ProjectSummary`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectSummary {
    pub name: String,
    pub folder: String,
    pub project_file: Option<String>,
    pub root_schematic: Option<String>,
    pub board: Option<String>,
    /// The root schematic first (1 instance), then every sheet file of the hierarchy.
    pub sheets: Vec<SheetUse>,
    pub missing: Vec<MissingRef>,
    pub formats: Formats,
    /// The lean file set (WAVE2.md 4).
    pub files: Vec<FileRow>,
}

/// `HistoryState` of the site's `types/common.ts`: the core's history plus the documents of the next undo and
/// redo steps and whether a group is open.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ProjectHistory {
    pub can_undo: bool,
    pub can_redo: bool,
    pub undo_label: Option<String>,
    pub redo_label: Option<String>,
    pub undo_len: usize,
    pub redo_len: usize,
    pub dirty: Vec<String>,
    #[serde(rename = "undoDocuments")]
    pub undo_documents: Vec<String>,
    #[serde(rename = "redoDocuments")]
    pub redo_documents: Vec<String>,
    #[serde(rename = "groupOpen")]
    pub group_open: bool,
}

/// `ProjectOpenInfo` (camelCase: a shape first defined by the web crate).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectOpenInfo {
    pub name: String,
    pub revision: u32,
    /// `SheetNode[]` (feature `sch`); empty without the schematic crate or when the schematic cannot be
    /// built (the schematic calls then answer `schematic` with the reason).
    pub sheets: Vec<serde_json::Value>,
    /// Null: the module has no board crate yet (group 3).
    pub board: Option<serde_json::Value>,
    pub board_file: Option<String>,
    pub rules: Option<SettingsWire>,
    pub history: ProjectHistory,
    pub documents: Vec<String>,
}

/// `StepReply`. The board part (feature `pcb`, step W2) carries typed arrays: it is not part of the JSON (the
/// wasm class hands it over as a `KicadArrays` carrier, `take_step_part`). No schematic part before W4.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StepReply {
    pub label: String,
    pub documents: Vec<String>,
    pub history: ProjectHistory,
    pub revision: u32,
    pub select: Vec<u32>,
    /// Schematic items to select after the step (step W4; absent without a schematic part).
    #[cfg(feature = "sch")]
    #[serde(rename = "selectSch", skip_serializing_if = "Option::is_none")]
    pub select_sch: Option<crate::sch_edit::SchSelect>,
    /// The schematic part (step W4): present when the step changed a schematic file.
    #[cfg(feature = "sch")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sch: Option<crate::sch_edit::SchStepPart>,
    #[cfg(feature = "pcb")]
    #[serde(skip)]
    pub board: Option<crate::board_edit::BoardStepPart>,
}

/// `ProjectNetClass`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct NetClassWire {
    pub name: String,
    pub clearance: Option<f64>,
    pub track_width: Option<f64>,
    pub via_diameter: Option<f64>,
    pub via_drill: Option<f64>,
    pub microvia_diameter: Option<f64>,
    pub microvia_drill: Option<f64>,
    pub diff_pair_width: Option<f64>,
    pub diff_pair_gap: Option<f64>,
    pub diff_pair_via_gap: Option<f64>,
    pub bus_width: Option<f64>,
    pub wire_width: Option<f64>,
    pub line_style: Option<f64>,
    pub priority: Option<i64>,
    pub pcb_color: Option<String>,
    pub schematic_color: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PatternWire {
    pub pattern: String,
    pub netclass: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AssignmentWire {
    pub net: String,
    pub classes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RulesWire {
    pub numbers: BTreeMap<String, f64>,
    pub flags: BTreeMap<String, bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ViaWire {
    pub diameter: f64,
    pub drill: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DiffPairWire {
    pub width: f64,
    pub gap: f64,
    pub via_gap: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SheetWire {
    pub uuid: String,
    pub name: String,
}

/// `ProjectSettings` of the site (the crate's `ProjectSettings`, tuples written as objects).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SettingsWire {
    pub net_classes: Vec<NetClassWire>,
    pub netclass_patterns: Vec<PatternWire>,
    pub netclass_assignments: Vec<AssignmentWire>,
    pub rules: RulesWire,
    pub rule_severities: BTreeMap<String, String>,
    pub track_widths: Vec<f64>,
    pub via_dimensions: Vec<ViaWire>,
    pub diff_pair_dimensions: Vec<DiffPairWire>,
    pub text_variables: BTreeMap<String, String>,
    pub sheets: Vec<SheetWire>,
}

impl From<&ProjectSettings> for SettingsWire {
    fn from(s: &ProjectSettings) -> Self {
        SettingsWire {
            net_classes: s
                .net_classes
                .iter()
                .map(|c| NetClassWire {
                    name: c.name.clone(),
                    clearance: c.clearance,
                    track_width: c.track_width,
                    via_diameter: c.via_diameter,
                    via_drill: c.via_drill,
                    microvia_diameter: c.microvia_diameter,
                    microvia_drill: c.microvia_drill,
                    diff_pair_width: c.diff_pair_width,
                    diff_pair_gap: c.diff_pair_gap,
                    diff_pair_via_gap: c.diff_pair_via_gap,
                    bus_width: c.bus_width,
                    wire_width: c.wire_width,
                    line_style: c.line_style,
                    priority: c.priority,
                    pcb_color: c.pcb_color.clone(),
                    schematic_color: c.schematic_color.clone(),
                })
                .collect(),
            netclass_patterns: s
                .netclass_patterns
                .iter()
                .map(|p| PatternWire {
                    pattern: p.pattern.clone(),
                    netclass: p.netclass.clone(),
                })
                .collect(),
            netclass_assignments: s
                .netclass_assignments
                .iter()
                .map(|(net, classes)| AssignmentWire {
                    net: net.clone(),
                    classes: classes.clone(),
                })
                .collect(),
            rules: RulesWire {
                numbers: s.rules.numbers.clone(),
                flags: s.rules.flags.clone(),
            },
            rule_severities: s.rule_severities.clone(),
            track_widths: s.track_widths.clone(),
            via_dimensions: s
                .via_dimensions
                .iter()
                .map(|v| ViaWire {
                    diameter: v.diameter,
                    drill: v.drill,
                })
                .collect(),
            diff_pair_dimensions: s
                .diff_pair_dimensions
                .iter()
                .map(|d| DiffPairWire {
                    width: d.width,
                    gap: d.gap,
                    via_gap: d.via_gap,
                })
                .collect(),
            text_variables: s.text_variables.clone(),
            sheets: s
                .sheets
                .iter()
                .map(|(uuid, name)| SheetWire {
                    uuid: uuid.clone(),
                    name: name.clone(),
                })
                .collect(),
        }
    }
}

/// `ZipTime` as the page sends it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZipTimeWire {
    pub year: u16,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl From<ZipTimeWire> for ZipTime {
    fn from(t: ZipTimeWire) -> Self {
        ZipTime {
            year: t.year,
            month: t.month,
            day: t.day,
            hour: t.hour,
            minute: t.minute,
            second: t.second,
        }
    }
}

// --------------------------------------------------------------------------------------------- the state

struct Files {
    ws: Workspace,
    limits: Limits,
    /// Sessions opened from this file set (dropped sessions are pruned).
    open: Vec<Weak<RefCell<SessionState>>>,
    /// Discovery is the costly read (RX32: about 0.25 s native); kept until the files change.
    discovered: Option<Vec<ProjectInfo>>,
    poisoned: Option<String>,
}

impl Files {
    fn changed(&mut self) {
        self.discovered = None;
    }

    fn projects(&mut self) -> &[ProjectInfo] {
        if self.discovered.is_none() {
            self.discovered = Some(self.ws.projects());
        }
        self.discovered.as_deref().unwrap_or(&[])
    }

    fn project(&mut self, name: &str) -> Result<ProjectInfo, ApiError> {
        self.projects()
            .iter()
            .find(|p| p.name == name)
            .cloned()
            .ok_or_else(|| {
                ApiError::new(
                    ErrorKind::Project,
                    format!("the file set holds no project {name:?}"),
                )
            })
    }

    fn sessions(&self) -> impl Iterator<Item = Rc<RefCell<SessionState>>> + '_ {
        self.open.iter().filter_map(Weak::upgrade)
    }

    /// The bytes of `path` now: an open document's (edits included), else the stored file's.
    fn current(&self, path: &str) -> Result<Vec<u8>, ApiError> {
        for s in self.sessions() {
            let s = s.borrow();
            if !s.closed && s.session.document(path).is_some() {
                return s.session.serialize(path).map_err(|e| ApiError::edit(&e));
            }
        }
        self.ws.get(path).map(<[u8]>::to_vec).ok_or_else(|| {
            ApiError::new(ErrorKind::UnknownDocument, "no file has this path").with_path(path)
        })
    }
}

/// Run `f` with panics turned into `ErrorKind::Panic`; a panic poisons the file set and its sessions.
fn guarded<T>(
    files: &Rc<RefCell<Files>>,
    f: impl FnOnce() -> Result<T, ApiError>,
) -> Result<T, ApiError> {
    if let Some(why) = files.try_borrow().ok().and_then(|f| f.poisoned.clone()) {
        return Err(ApiError::new(
            ErrorKind::Poisoned,
            format!("the file set stopped after a panic ({why}); open a new one"),
        ));
    }
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let message = take_last_panic()
                .or_else(|| payload_text(payload.as_ref()))
                .unwrap_or_else(|| "panic without a message".to_string());
            if let Ok(mut f) = files.try_borrow_mut() {
                f.poisoned = Some(message.clone());
            }
            Err(ApiError::new(ErrorKind::Panic, message))
        }
    }
}

/// The documents of the next undo or redo step (W keeps them: the core's `History` does not expose them).
#[derive(Default)]
struct GroupState {
    label: String,
    documents: Vec<String>,
    /// Steps of the schematic planning copy made inside the group (step W4).
    mark: Mark,
}

/// What an undo entry did on the schematic planning copy (step W4, `sch_edit.rs`): `steps` steps of the copy
/// of generation `generation`. A copy can undo or redo an entry only when it made it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mark {
    generation: u64,
    steps: usize,
}

/// A mark no copy can follow (steps of two copies in one group).
const BROKEN_MARK: Mark = Mark {
    generation: u64::MAX,
    steps: usize::MAX,
};

struct SessionState {
    name: String,
    info: ProjectInfo,
    settings: Option<ProjectSettings>,
    session: Session,
    documents: Vec<String>,
    revision: u32,
    undo_docs: VecDeque<Vec<String>>,
    redo_docs: Vec<Vec<String>>,
    /// Beside `undo_docs` / `redo_docs`, entry for entry: what each step did on the schematic planning copy.
    undo_marks: VecDeque<Mark>,
    redo_marks: Vec<Mark>,
    group: Option<GroupState>,
    /// The revision at which each document last changed.
    last_change: BTreeMap<String, u32>,
    /// The revision and paths of the last `changed_files` answer (what the page stores).
    snapshot: Option<(u32, Vec<String>)>,
    closed: bool,
    /// The board model (group 3), built on the first board call (or at open with `board: true`).
    #[cfg(feature = "pcb")]
    board: Option<crate::board::BoardModel>,
    /// The board document changed since the model was built: the next board call rebuilds it (keeping ids).
    #[cfg(feature = "pcb")]
    board_stale: bool,
    /// The `.kicad_pro` text, for the board's net classes.
    #[cfg(feature = "pcb")]
    kicad_pro: Option<String>,
    /// The schematic model (group 4), built on the first schematic call (or by `info()`).
    #[cfg(feature = "sch")]
    sch: Option<crate::sch::SchModel>,
    /// A schematic document changed since the model was built: the next schematic call rebuilds it.
    #[cfg(feature = "sch")]
    sch_stale: bool,
    /// The schematic planning copy (step W4, `sch_edit::Planner`), opened on the first schematic command.
    #[cfg(feature = "sch")]
    planner: Option<crate::sch_edit::Planner>,
    /// Generation of the last copy opened (0: none yet).
    #[cfg(feature = "sch")]
    planner_generation: u64,
    /// Uuids for the next schematic step (the worker supplies them from `crypto.getRandomValues`), and the seed
    /// of the sequence that follows them.
    #[cfg(feature = "sch")]
    uuid_pool: Vec<String>,
    #[cfg(feature = "sch")]
    uuid_seed: u64,
}

/// The seed of a schematic step's uuid sequence when the page supplied none (the command line, tests): the
/// clock natively, the revision in the module (the worker always supplies one there). The sequence never gives a
/// uuid the project holds (`sch_edit::StepUuids`).
#[cfg(feature = "sch")]
fn fallback_seed(revision: u32) -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        nanos ^ (u64::from(std::process::id()) << 32) ^ u64::from(revision)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0x9e37_79b9_7f4a_7c15 ^ u64::from(revision)
    }
}

fn merge(into: &mut Vec<String>, more: &[String]) {
    for d in more {
        if !into.contains(d) {
            into.push(d.clone());
        }
    }
}

impl SessionState {
    fn history(&self) -> ProjectHistory {
        let h = self.session.history();
        let grouping = self.group.is_some();
        let undo_len = self.undo_docs.len();
        ProjectHistory {
            can_undo: !grouping && undo_len > 0 && h.can_undo(),
            can_redo: !grouping && h.can_redo(),
            undo_label: if undo_len > 0 {
                h.undo_label().map(str::to_string)
            } else {
                None
            },
            redo_label: h.redo_label().map(str::to_string),
            undo_len,
            redo_len: h.redo_len(),
            dirty: self
                .documents
                .iter()
                .filter(|d| self.session.is_dirty(d))
                .cloned()
                .collect(),
            undo_documents: self.undo_docs.back().cloned().unwrap_or_default(),
            redo_documents: self.redo_docs.last().cloned().unwrap_or_default(),
            group_open: grouping,
        }
    }

    fn reply(&self, label: String, documents: Vec<String>) -> StepReply {
        StepReply {
            label,
            documents,
            history: self.history(),
            revision: self.revision,
            select: Vec::new(),
            #[cfg(feature = "sch")]
            select_sch: None,
            #[cfg(feature = "sch")]
            sch: None,
            #[cfg(feature = "pcb")]
            board: None,
        }
    }

    /// Whether `documents` name a schematic file of the project.
    fn names_schematic(&self, documents: &[String]) -> bool {
        documents
            .iter()
            .any(|d| self.info.schematics().contains(&d.as_str()))
    }

    /// Push an undo entry (and its mark), dropping the oldest past the limit.
    fn push_undo(&mut self, docs: Vec<String>, mark: Mark) {
        self.undo_docs.push_back(docs);
        self.undo_marks.push_back(mark);
        while self.undo_docs.len() > UNDO_LIMIT {
            self.undo_docs.pop_front();
            self.undo_marks.pop_front();
        }
    }

    /// A step that changed schematic files without the planning copy (a tree command, an entry the copy did not
    /// make): the copy no longer prints what the session holds; it is opened again on the next schematic step.
    #[cfg_attr(not(feature = "sch"), allow(clippy::unused_self))]
    fn drop_planner(&mut self) {
        #[cfg(feature = "sch")]
        {
            self.planner = None;
        }
    }

    /// After an undo (`forward` false) or redo of an entry with `mark` that changed `documents`: take the
    /// planning copy along when it made that entry, else drop it.
    #[cfg_attr(not(feature = "sch"), allow(unused_variables))]
    fn follow_planner(&mut self, mark: Mark, documents: &[String], forward: bool) {
        #[cfg(feature = "sch")]
        {
            if !self.names_schematic(documents) {
                return;
            }
            let ok = match &mut self.planner {
                Some(p)
                    if mark.steps > 0 && mark != BROKEN_MARK && mark.generation == p.generation =>
                {
                    let mut ok = true;
                    for _ in 0..mark.steps {
                        let r = if forward {
                            p.editor.redo()
                        } else {
                            p.editor.undo()
                        };
                        if r.is_err() {
                            ok = false;
                            break;
                        }
                    }
                    ok && documents
                        .iter()
                        .filter(|d| self.info.schematics().contains(&d.as_str()))
                        .all(|d| self.session.serialize(d).is_ok_and(|b| p.prints(d, &b)))
                }
                _ => false,
            };
            if !ok {
                self.drop_planner();
            }
        }
    }

    fn bump(&mut self, documents: &[String]) {
        self.revision = self.revision.wrapping_add(1);
        for d in documents {
            self.last_change.insert(d.clone(), self.revision);
        }
        // A read-only board model is rebuilt on the next board call; an editable one is kept current by
        // `sync_board` right after the step (it clears the mark).
        #[cfg(feature = "pcb")]
        if self
            .info
            .board
            .as_ref()
            .is_some_and(|b| documents.contains(b))
        {
            self.board_stale = true;
        }
        #[cfg(feature = "sch")]
        if documents
            .iter()
            .any(|d| self.info.schematics().contains(&d.as_str()))
        {
            self.sch_stale = true;
        }
    }

    fn executed(&mut self, step: &Step) {
        self.executed_with(step, Mark::default());
    }

    /// A step that ran; `mark` says what it did on the schematic planning copy.
    fn executed_with(&mut self, step: &Step, mark: Mark) {
        self.bump(&step.documents);
        self.redo_docs.clear();
        self.redo_marks.clear();
        if mark.steps == 0 && self.names_schematic(&step.documents) {
            self.drop_planner();
        }
        match &mut self.group {
            Some(g) => {
                merge(&mut g.documents, &step.documents);
                if mark.steps > 0 {
                    g.mark = if g.mark.steps == 0 || g.mark.generation == mark.generation {
                        Mark {
                            generation: mark.generation,
                            steps: g.mark.steps.saturating_add(mark.steps),
                        }
                    } else {
                        BROKEN_MARK
                    };
                }
            }
            None => self.push_undo(step.documents.clone(), mark),
        }
    }
}

/// A step request as the page sends it (`StepRequest`). A field no variant has is refused: left unread, a
/// misspelt `expectRevision` would run the step without its guard, and `{"undo": true, "expectRevision": n}`
/// would undo whatever the revision is.
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum StepWire {
    Execute {
        execute: serde_json::Value,
        #[serde(rename = "expectRevision", default)]
        expect_revision: Option<u32>,
    },
    Undo {
        undo: bool,
    },
    Redo {
        redo: bool,
    },
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorKind::BadCommand, message)
}

/// One command of an `execute`: a tree command or a board command (feature `pcb`, step W2).
enum Cmd {
    Tree(CommandSpec),
    #[cfg(feature = "pcb")]
    Board(crate::board_edit::PageCommand),
    #[cfg(feature = "sch")]
    Sch(crate::sch_edit::PageSchCommand),
}

/// One command of an `execute`: a tree command, a board command, or a word of a later group (`unavailable`
/// until it lands).
fn command_of(value: serde_json::Value) -> Result<Cmd, ApiError> {
    let op = value
        .get("op")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    if op.starts_with("pcb_") {
        #[cfg(feature = "pcb")]
        return serde_json::from_value(value)
            .map(Cmd::Board)
            .map_err(|e| bad(format!("{op}: {e}")));
        #[cfg(not(feature = "pcb"))]
        return Err(ApiError::new(
            ErrorKind::Unavailable,
            format!(
                "{op}: board commands need the board crate, which this module was built without"
            ),
        ));
    }
    if op.starts_with("sch_") {
        #[cfg(feature = "sch")]
        return serde_json::from_value(value)
            .map(Cmd::Sch)
            .map_err(|e| bad(format!("{op}: {e}")));
        #[cfg(not(feature = "sch"))]
        return Err(ApiError::new(
            ErrorKind::Unavailable,
            format!(
                "{op}: schematic commands need the schematic crate, which this module was built without"
            ),
        ));
    }
    serde_json::from_value(value)
        .map(Cmd::Tree)
        .map_err(|e| bad(e.to_string()))
}

// ------------------------------------------------------------------------------------------- the file set

/// The file set of one workspace (wasm class `KicadFiles`).
pub struct FileSet {
    files: Rc<RefCell<Files>>,
}

impl Default for FileSet {
    fn default() -> Self {
        Self::new()
    }
}

impl FileSet {
    pub fn new() -> Self {
        Self::with_limits(file_set_limits())
    }

    pub fn with_limits(limits: Limits) -> Self {
        FileSet {
            files: Rc::new(RefCell::new(Files {
                ws: Workspace::new(),
                limits,
                open: Vec::new(),
                discovered: None,
                poisoned: None,
            })),
        }
    }

    pub fn is_poisoned(&self) -> bool {
        self.files.borrow().poisoned.is_some()
    }

    /// Read an example manifest (schema /1 or /2): what to fetch.
    pub fn manifest_plan(&self, bytes: &[u8]) -> Result<ManifestPlan, ApiError> {
        guarded(&self.files, || {
            let limits = self.files.borrow().limits.clone();
            let m = Manifest::parse(bytes, &limits)
                .map_err(|e| ApiError::project(&e, ErrorKind::Manifest))?;
            Ok(plan_of(&m))
        })
    }

    /// Store or replace one file. Replacing a file a session has open does not change the open document.
    pub fn put(&self, path: &str, bytes: Vec<u8>) -> Result<FileRow, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let p = wpath::normalize(path)
                .map_err(|e| ApiError::new(ErrorKind::BadPath, e.to_string()).with_path(path))?;
            let n = bytes.len() as u64;
            if f.ws.contains(&p) {
                let old = f.ws.get(&p).map_or(0, |b| b.len() as u64);
                if n > f.limits.max_file_bytes {
                    return Err(ApiError::new(
                        ErrorKind::Limit,
                        format!(
                            "{p:?} has {n} bytes; the limit for one file is {}",
                            f.limits.max_file_bytes
                        ),
                    )
                    .with_path(&p));
                }
                let total = f.ws.total_bytes() - old + n;
                if total > f.limits.max_total_bytes {
                    return Err(ApiError::new(
                        ErrorKind::Limit,
                        format!(
                            "the files would hold {total} bytes together; the limit is {}",
                            f.limits.max_total_bytes
                        ),
                    ));
                }
                f.ws.replace(&p, bytes)
                    .map_err(|e| ApiError::project(&e, ErrorKind::Project))?;
            } else {
                let limits = f.limits.clone();
                f.ws.insert(&p, bytes, &limits)
                    .map_err(|e| ApiError::project(&e, ErrorKind::Project))?;
            }
            f.changed();
            Ok(row(&p, n))
        })
    }

    /// Inflate a zip into the file set. Every entry is stored or none is. Returns the rows and their bytes.
    pub fn import_zip(&self, zip: &[u8]) -> Result<Vec<(FileRow, Vec<u8>)>, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let limits = f.limits.clone();
            let incoming = Workspace::from_zip(zip, &limits)
                .map_err(|e| ApiError::project(&e, ErrorKind::Archive))?;
            let mut added: Vec<String> = Vec::with_capacity(incoming.len());
            for (p, b) in incoming.files() {
                match f.ws.insert(p, b.to_vec(), &limits) {
                    Ok(k) => added.push(k),
                    Err(e) => {
                        for k in &added {
                            f.ws.remove(k);
                        }
                        return Err(ApiError::project(&e, ErrorKind::Archive));
                    }
                }
            }
            f.changed();
            Ok(incoming
                .to_entries()
                .into_iter()
                .map(|(p, b)| (row(&p, b.len() as u64), b))
                .collect())
        })
    }

    /// Every file, in path order.
    pub fn rows(&self) -> Result<Vec<FileRow>, ApiError> {
        guarded(&self.files, || {
            let f = self.files.borrow();
            Ok(f.ws.files().map(|(p, b)| row(p, b.len() as u64)).collect())
        })
    }

    /// Current bytes of one file: the open document's (edits included), else the stored file's.
    pub fn current_bytes(&self, path: &str) -> Result<Vec<u8>, ApiError> {
        guarded(&self.files, || {
            let p = wpath::normalize(path)
                .map_err(|e| ApiError::new(ErrorKind::BadPath, e.to_string()).with_path(path))?;
            self.files.borrow().current(&p)
        })
    }

    /// Discovery: one summary per project.
    pub fn projects(&self) -> Result<Vec<ProjectSummary>, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let infos = f.projects().to_vec();
            Ok(infos.iter().map(|p| summary_of(&f.ws, p)).collect())
        })
    }

    /// The lean file set of a project (WAVE2.md 4), in path order.
    pub fn lean_files(&self, name: &str) -> Result<Vec<String>, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let info = f.project(name)?;
            Ok(lean_files(&f.ws, &info))
        })
    }

    /// Open a project as a session: its schematics, board and library tables (11 documents for the RX32 hub)
    /// in one `metaclaw_kicad::Session`. The board document is always opened; its model (feature `pcb`) is
    /// built on the first board call, or here when `board` (then a board that does not build refuses the open
    /// with `board`). Refused (`project`) when the project is open in another session of this file set.
    pub fn open_project(&self, name: &str, board: bool) -> Result<ProjectSession, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            f.open
                .retain(|w| w.upgrade().is_some_and(|s| !s.borrow().closed));
            if f.sessions().any(|s| s.borrow().name == name) {
                return Err(ApiError::new(
                    ErrorKind::Project,
                    format!("the project {name:?} is already open; close it first"),
                ));
            }
            let info = f.project(name)?;
            let settings = match f.ws.project_file(&info) {
                Ok(pf) => pf.map(|p: ProjectFile| p.settings()),
                Err(e) => return Err(ApiError::project(&e, ErrorKind::Project)),
            };
            let mut session = Session::new();
            let documents = metaclaw_kicad_project::open_project(
                &f.ws,
                &info,
                &OpenOptions::default(),
                &mut session,
            )
            .map_err(|e| ApiError::project(&e, ErrorKind::Project))?;
            #[cfg(feature = "pcb")]
            let kicad_pro = info
                .project_file
                .as_deref()
                .and_then(|p| f.ws.get(p))
                .map(|b| String::from_utf8_lossy(b).into_owned());
            let state = Rc::new(RefCell::new(SessionState {
                name: name.to_string(),
                info,
                settings,
                session,
                documents,
                revision: 0,
                undo_docs: VecDeque::new(),
                redo_docs: Vec::new(),
                undo_marks: VecDeque::new(),
                redo_marks: Vec::new(),
                group: None,
                last_change: BTreeMap::new(),
                snapshot: None,
                closed: false,
                #[cfg(feature = "pcb")]
                board: None,
                #[cfg(feature = "pcb")]
                board_stale: false,
                #[cfg(feature = "pcb")]
                kicad_pro,
                #[cfg(feature = "sch")]
                sch: None,
                #[cfg(feature = "sch")]
                sch_stale: false,
                #[cfg(feature = "sch")]
                planner: None,
                #[cfg(feature = "sch")]
                planner_generation: 0,
                #[cfg(feature = "sch")]
                uuid_pool: Vec::new(),
                #[cfg(feature = "sch")]
                uuid_seed: 0,
            }));
            #[cfg(feature = "pcb")]
            if board {
                state.borrow_mut().ensure_board()?;
            }
            #[cfg(not(feature = "pcb"))]
            let _ = board;
            f.open.push(Rc::downgrade(&state));
            Ok(ProjectSession {
                files: Rc::clone(&self.files),
                state,
            })
        })
    }

    /// A zip of one project: the lean set (`lean`) or every file of the project, with the current bytes of
    /// open documents. Deterministic for the same input and `time`.
    pub fn export_zip(&self, name: &str, lean: bool, time: ZipTime) -> Result<Vec<u8>, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let info = f.project(name)?;
            let paths: Vec<String> = if lean {
                lean_files(&f.ws, &info)
            } else {
                info.files(&f.ws).into_iter().map(str::to_string).collect()
            };
            let mut entries = Vec::with_capacity(paths.len());
            for p in &paths {
                entries.push((p.as_str(), f.current(p)?));
            }
            metaclaw_kicad_project::write_zip(
                entries.iter().map(|(p, b)| (*p, b.as_slice())),
                &ZipOptions::new(time),
            )
            .map_err(|e| ApiError::project(&e, ErrorKind::Export))
        })
    }

    /// The files of the Altium project of one project (feature `altium`): what
    /// `metaclaw_kicad_altium::adapter::export_altium_project` answers for the current bytes of its documents and
    /// `seed`, with its notes and counts. The CLI twin `export-altium` writes them to a folder.
    #[cfg(feature = "altium")]
    pub fn altium_files(
        &self,
        name: &str,
        seed: u64,
    ) -> Result<metaclaw_kicad_altium::adapter::ExportOutput, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let info = f.project(name)?;
            crate::altium::export_files(&info, |p| f.current(p), seed)
        })
    }

    /// `exportAltium` (feature `altium`): the Altium project of `options.project` as one zip at `options.time`,
    /// with the files it holds, the notes and the counts. Changes nothing in the file set or its sessions.
    #[cfg(feature = "altium")]
    pub fn export_altium(
        &self,
        options: &crate::altium::AltiumOptionsWire,
    ) -> Result<crate::altium::AltiumExport, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let info = f.project(&options.project)?;
            let out = crate::altium::export_files(&info, |p| f.current(p), options.id_seed)?;
            crate::altium::zip_export(&out, options.time.into())
        })
    }

    /// A schema-2 manifest (`metahz.kicad-example/2`) of projects of this file set, each `(id, label, name)`
    /// with its lean file list and sizes (the published example; the sync script of lane P calls the CLI twin).
    pub fn manifest_json(
        &self,
        info: &WorkspaceInfo,
        projects: &[(String, String, String)],
    ) -> Result<String, ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let mut out = Manifest {
                schema: 2,
                id: info.id.clone(),
                title: info.title.clone(),
                description: info.description.clone(),
                projects: Vec::new(),
            };
            for (id, label, name) in projects {
                let p = f.project(name)?;
                let files = lean_files(&f.ws, &p)
                    .into_iter()
                    .map(|path| {
                        let bytes = f.ws.get(&path).map(|b| b.len() as u64);
                        ManifestFile { path, bytes }
                    })
                    .collect();
                out.projects.push(ManifestProject {
                    id: id.clone(),
                    label: label.clone(),
                    folder: p.folder.clone(),
                    project_file: p.project_file.clone(),
                    schematic_root: p.root_schematic.clone(),
                    board: p.board.clone(),
                    files,
                    assets: Vec::new(),
                });
            }
            out.to_json()
                .map_err(|e| ApiError::project(&e, ErrorKind::Manifest))
        })
    }

    /// Panic on purpose inside the guard (tests of the panic route).
    pub fn probe_panic(&self, message: &str) -> Result<(), ApiError> {
        let message = message.to_string();
        guarded(&self.files, move || -> Result<(), ApiError> {
            panic!("{message}")
        })
    }
}

fn plan_of(m: &Manifest) -> ManifestPlan {
    ManifestPlan {
        schema: m.schema,
        id: m.id.clone(),
        title: m.title.clone(),
        description: m.description.clone(),
        projects: m
            .projects
            .iter()
            .map(|p| {
                let name = p
                    .project_file
                    .as_deref()
                    .or(p.board.as_deref())
                    .or(p.schematic_root.as_deref())
                    .map(|f| wpath::stem(f).to_string())
                    .unwrap_or_else(|| p.id.clone());
                PlanProject {
                    id: p.id.clone(),
                    label: p.label.clone(),
                    name,
                    folder: p.folder.clone(),
                    project_file: p.project_file.clone(),
                    schematic_root: p.schematic_root.clone(),
                    board: p.board.clone(),
                    files: p
                        .files
                        .iter()
                        .map(|f| PlanFile {
                            path: f.path.clone(),
                            bytes: f.bytes,
                        })
                        .chain(p.assets.iter().map(|a| PlanFile {
                            path: a.path.clone(),
                            bytes: a.bytes,
                        }))
                        .collect(),
                }
            })
            .collect(),
    }
}

/// The `(version N)` of a KiCad s-expression file, read from its first kilobytes without parsing it.
fn format_version(bytes: &[u8]) -> Option<u64> {
    let head = &bytes[..bytes.len().min(4096)];
    let at = head.windows(9).position(|w| w == b"(version ")?;
    let digits: String = head[at + 9..]
        .iter()
        .take_while(|b| b.is_ascii_digit())
        .map(|&b| b as char)
        .collect();
    digits.parse().ok()
}

/// The lean set of a project: what discovery names for it and nothing else of its folder (WAVE2.md 4): its
/// `.kicad_pro`, root schematic and sheet files, its board, both library tables, the library files and 3D
/// models its tables and references resolve to inside the workspace, and design-rule (`.kicad_dru`) and
/// drawing-sheet (`.kicad_wks`) files directly in its folder. Reports, renders, PDFs, `.kicad_prl`, `.net`,
/// `build/` and scripts are left out.
pub fn lean_files(ws: &Workspace, p: &ProjectInfo) -> Vec<String> {
    let mut out: BTreeSet<String> = BTreeSet::new();
    let add_path = |path: &str, out: &mut BTreeSet<String>| {
        if let Some(k) = ws.key(path) {
            out.insert(k.to_string());
        } else {
            // A `.pretty` folder: every file inside it.
            out.extend(ws.files_in(path).map(|(k, _)| k.to_string()));
        }
    };
    for f in p
        .project_file
        .iter()
        .chain(&p.board)
        .chain(&p.symbol_table)
        .chain(&p.footprint_table)
    {
        add_path(f, &mut out);
    }
    for s in p.schematics() {
        add_path(s, &mut out);
    }
    for lib in p.symbol_libraries.iter().chain(&p.footprint_libraries) {
        if let Resolution::Found(path) = &lib.resolution {
            add_path(path, &mut out);
        }
    }
    for r in &p.references {
        if let Resolution::Found(path) | Resolution::ItemMissing { path } = &r.resolution {
            add_path(path, &mut out);
        }
    }
    for (path, _) in ws.files_in(&p.folder) {
        if wpath::parent(path) == p.folder
            && matches!(
                classify(path),
                FileKind::DesignRules | FileKind::DrawingSheet
            )
        {
            out.insert(path.to_string());
        }
    }
    out.into_iter().collect()
}

fn summary_of(ws: &Workspace, p: &ProjectInfo) -> ProjectSummary {
    let version = |f: &Option<String>| {
        f.as_deref()
            .and_then(|f| ws.get(f))
            .and_then(format_version)
    };
    let mut sheets: Vec<SheetUse> = p
        .root_schematic
        .iter()
        .map(|r| SheetUse {
            path: r.clone(),
            instances: 1,
        })
        .collect();
    sheets.extend(p.sheets.iter().map(|s| SheetUse {
        path: s.path.clone(),
        instances: s.instances,
    }));
    ProjectSummary {
        name: p.name.clone(),
        folder: p.folder.clone(),
        project_file: p.project_file.clone(),
        root_schematic: p.root_schematic.clone(),
        board: p.board.clone(),
        sheets,
        missing: p
            .missing()
            .into_iter()
            .map(|r| {
                let (reason, case_variant) = match &r.resolution {
                    Resolution::Missing { case_variant, .. } => ("missing", case_variant.clone()),
                    Resolution::ItemMissing { .. } => ("item-missing", None),
                    _ => ("invalid", None),
                };
                MissingRef {
                    kind: r.kind.name(),
                    from: r.from.clone(),
                    target: r.target.clone(),
                    reason,
                    case_variant,
                }
            })
            .collect(),
        formats: Formats {
            board: version(&p.board),
            schematic: version(&p.root_schematic),
        },
        files: lean_files(ws, p)
            .iter()
            .map(|f| row(f, ws.get(f).map_or(0, |b| b.len() as u64)))
            .collect(),
    }
}

// --------------------------------------------------------------------------------------------- a session

/// One open KiCad project (wasm class `KicadProject`): one `metaclaw_kicad::Session` and one history over its
/// schematics, board and library tables, with a `revision` counter.
pub struct ProjectSession {
    files: Rc<RefCell<Files>>,
    state: Rc<RefCell<SessionState>>,
}

impl ProjectSession {
    fn run<T>(
        &self,
        f: impl FnOnce(&mut SessionState) -> Result<T, ApiError>,
    ) -> Result<T, ApiError> {
        guarded(&self.files, || {
            let mut s = self.state.borrow_mut();
            if s.closed {
                return Err(ApiError::new(ErrorKind::Project, "this project was closed"));
            }
            f(&mut s)
        })
    }

    pub fn revision(&self) -> u32 {
        self.state.borrow().revision
    }

    pub fn info(&self) -> Result<ProjectOpenInfo, ApiError> {
        self.run(|s| {
            Ok(ProjectOpenInfo {
                sheets: s.sheet_rows(),
                name: s.name.clone(),
                revision: s.revision,
                board: s.board_summary_value(),
                board_file: s.info.board.clone(),
                rules: s.settings.as_ref().map(SettingsWire::from),
                history: s.history(),
                documents: s.documents.clone(),
            })
        })
    }

    pub fn history(&self) -> Result<ProjectHistory, ApiError> {
        self.run(|s| Ok(s.history()))
    }

    /// `step(request)` with the request as JSON (`StepRequest`).
    pub fn step_json(&self, json: &str) -> Result<StepReply, ApiError> {
        let wire: StepWire = serde_json::from_str(json).map_err(|e| {
            bad(format!(
                "a step is {{\"execute\": command | command[], \"expectRevision\"?}}, {{\"undo\": true}} or {{\"redo\": true}} ({e})"
            ))
        })?;
        match wire {
            StepWire::Execute {
                execute,
                expect_revision,
            } => {
                let values = match execute {
                    serde_json::Value::Array(list) => list,
                    one => vec![one],
                };
                let cmds = values
                    .into_iter()
                    .map(command_of)
                    .collect::<Result<Vec<_>, _>>()?;
                self.execute_cmds(cmds, expect_revision)
            }
            StepWire::Undo { undo: true } => self.undo(),
            StepWire::Redo { redo: true } => self.redo(),
            StepWire::Undo { .. } | StepWire::Redo { .. } => {
                Err(bad("\"undo\" and \"redo\" take the value true"))
            }
        }
    }

    /// Run tree commands as one undoable step. A refusal changes nothing.
    pub fn execute(
        &self,
        specs: Vec<CommandSpec>,
        expect_revision: Option<u32>,
    ) -> Result<StepReply, ApiError> {
        self.execute_cmds(specs.into_iter().map(Cmd::Tree).collect(), expect_revision)
    }

    /// Run tree and board commands as one undoable step. A refusal changes nothing.
    fn execute_cmds(
        &self,
        cmds: Vec<Cmd>,
        expect_revision: Option<u32>,
    ) -> Result<StepReply, ApiError> {
        self.run(|s| {
            if let Some(r) = expect_revision
                && r != s.revision
            {
                return Err(ApiError::new(
                    ErrorKind::StaleRevision,
                    format!(
                        "the project is at revision {}, the step expected {r}",
                        s.revision
                    ),
                ));
            }
            if cmds.is_empty() {
                return Err(bad("nothing to execute"));
            }
            #[cfg(feature = "sch")]
            if cmds.iter().any(|c| matches!(c, Cmd::Sch(_))) {
                let mut sch = Vec::with_capacity(cmds.len());
                for c in cmds {
                    match c {
                        Cmd::Sch(c) => sch.push(c),
                        _ => {
                            return Err(bad(
                                "an execute list holds schematic commands only, or none (send the board or tree commands as a step of their own)",
                            ));
                        }
                    }
                }
                return s.execute_sch(sch);
            }
            #[cfg(feature = "pcb")]
            if cmds.iter().any(|c| matches!(c, Cmd::Board(_))) {
                return s.execute_mixed(cmds);
            }
            // Without the board and schematic crates `Cmd` has one variant (the lint would ask for `map`).
            #[cfg_attr(
                not(any(feature = "pcb", feature = "sch")),
                allow(clippy::unnecessary_filter_map)
            )]
            let specs: Vec<CommandSpec> = cmds
                .into_iter()
                .filter_map(|c| match c {
                    Cmd::Tree(t) => Some(t),
                    #[cfg(feature = "pcb")]
                    Cmd::Board(_) => None,
                    #[cfg(feature = "sch")]
                    Cmd::Sch(_) => None,
                })
                .collect();
            let mut prepared: Vec<Prepared> = Vec::with_capacity(specs.len());
            for spec in specs {
                prepared.push(prepare(&s.session, spec)?);
            }
            let step = if prepared.len() == 1 {
                let Some(Prepared {
                    document,
                    node_path,
                    command,
                    ..
                }) = prepared.pop()
                else {
                    return Err(bad("nothing to execute"));
                };
                s.session.execute(Box::new(command)).map_err(|e| {
                    ApiError::edit(&e)
                        .with_path(&document)
                        .with_node_path(&node_path)
                })?
            } else {
                let label = prepared[0].label.clone();
                let parts: Vec<Box<dyn EditCommand>> = prepared
                    .into_iter()
                    .map(|p| Box::new(p.command) as Box<dyn EditCommand>)
                    .collect();
                s.session
                    .execute(Box::new(Composite::new(label, parts)))
                    .map_err(|e| ApiError::edit(&e))?
            };
            s.executed(&step);
            s.synced_reply(step.label, step.documents)
        })
    }

    pub fn undo(&self) -> Result<StepReply, ApiError> {
        self.run(|s| {
            if s.group.is_none() && s.undo_docs.is_empty() {
                return Err(ApiError::new(ErrorKind::History, "nothing to undo"));
            }
            let step = s.session.undo().map_err(|e| ApiError::edit(&e))?;
            let docs = s.undo_docs.pop_back().unwrap_or_default();
            let mark = s.undo_marks.pop_back().unwrap_or_default();
            s.redo_docs.push(docs);
            s.redo_marks.push(mark);
            s.bump(&step.documents);
            s.follow_planner(mark, &step.documents, false);
            s.synced_reply(step.label, step.documents)
        })
    }

    pub fn redo(&self) -> Result<StepReply, ApiError> {
        self.run(|s| {
            let step = s.session.redo().map_err(|e| ApiError::edit(&e))?;
            let docs = s.redo_docs.pop().unwrap_or_default();
            let mark = s.redo_marks.pop().unwrap_or_default();
            s.push_undo(docs, mark);
            s.bump(&step.documents);
            s.follow_planner(mark, &step.documents, true);
            s.synced_reply(step.label, step.documents)
        })
    }

    /// Open a group; later steps merge into one undo step when it ends.
    pub fn begin_group(&self, label: &str) -> Result<ProjectHistory, ApiError> {
        self.run(|s| {
            s.session
                .begin_group(label)
                .map_err(|e| ApiError::edit(&e))?;
            s.group = Some(GroupState {
                label: label.to_string(),
                documents: Vec::new(),
                mark: Mark::default(),
            });
            Ok(s.history())
        })
    }

    /// Close the group into one undo step (none when it holds no step).
    pub fn end_group(&self) -> Result<StepReply, ApiError> {
        self.run(|s| {
            let step = s.session.end_group().map_err(|e| ApiError::edit(&e))?;
            let group = s.group.take().unwrap_or_default();
            match step {
                Some(step) => {
                    s.push_undo(step.documents.clone(), group.mark);
                    s.revision = s.revision.wrapping_add(1);
                    #[cfg_attr(not(feature = "sch"), allow(unused_mut))]
                    let mut reply = s.reply(step.label, step.documents);
                    #[cfg(feature = "sch")]
                    {
                        reply.sch = s.sch_part(&reply.documents, true);
                    }
                    Ok(reply)
                }
                None => Ok(s.reply(group.label, Vec::new())),
            }
        })
    }

    /// Undo the group's steps and drop it (no redo entry).
    pub fn cancel_group(&self) -> Result<StepReply, ApiError> {
        self.run(|s| {
            let touched = s.session.cancel_group().map_err(|e| ApiError::edit(&e))?;
            let group = s.group.take().unwrap_or_default();
            if !touched.is_empty() {
                s.bump(&touched);
                s.follow_planner(group.mark, &touched, false);
            }
            s.synced_reply(group.label, touched)
        })
    }

    /// Uuids for the schematic commands of the next step (the worker draws them from `crypto.getRandomValues`)
    /// and the seed of the sequence used after them. Each must be a uuid (`8-4-4-4-12` lower-case hex); the pool
    /// replaces any earlier one and is used by the next step only.
    pub fn supply_uuids(&self, uuids: Vec<String>, seed: u64) -> Result<(), ApiError> {
        if uuids.len() > 4096 {
            return Err(bad("at most 4,096 uuids at a time"));
        }
        #[cfg(feature = "sch")]
        {
            if let Some(u) = uuids.iter().find(|u| !metaclaw_kicad_sch::uuid::is_uuid(u)) {
                return Err(bad(format!("{u:?} is not a uuid")));
            }
            self.run(|s| {
                s.uuid_pool = uuids;
                s.uuid_seed = seed;
                Ok(())
            })
        }
        #[cfg(not(feature = "sch"))]
        {
            let _ = (uuids, seed);
            Ok(())
        }
    }

    /// Documents whose bytes differ from the file set, with their current bytes. The answer's revision and
    /// paths are kept for `mark_saved`.
    pub fn changed_files(&self) -> Result<Vec<(String, Vec<u8>)>, ApiError> {
        guarded(&self.files, || {
            let f = self.files.borrow();
            let mut s = self.state.borrow_mut();
            if s.closed {
                return Err(ApiError::new(ErrorKind::Project, "this project was closed"));
            }
            let changed = metaclaw_kicad_project::changed_files(&f.ws, &s.session)
                .map_err(|e| ApiError::project(&e, ErrorKind::Project))?;
            s.snapshot = Some((s.revision, changed.iter().map(|c| c.path.clone()).collect()));
            Ok(changed.into_iter().map(|c| (c.path, c.bytes)).collect())
        })
    }

    /// The page stored `paths` of the `changed_files` answer it got at `revision`: write them into the file
    /// set and mark them saved. A path that changed again after `revision` stays dirty (its newer bytes are
    /// saved by the next round). Refused, changing nothing: `stale_revision` when the last `changed_files`
    /// answer was given at another revision (or none was), `unknown_document` for a path it did not name.
    pub fn mark_saved(&self, paths: &[String], revision: u32) -> Result<(), ApiError> {
        guarded(&self.files, || {
            let mut f = self.files.borrow_mut();
            let mut s = self.state.borrow_mut();
            if s.closed {
                return Err(ApiError::new(ErrorKind::Project, "this project was closed"));
            }
            let Some((at, named)) = s.snapshot.clone() else {
                return Err(ApiError::new(
                    ErrorKind::StaleRevision,
                    "no changed-files answer to mark saved",
                ));
            };
            if at != revision {
                return Err(ApiError::new(
                    ErrorKind::StaleRevision,
                    format!(
                        "the last changed-files answer was given at revision {at}, not {revision}"
                    ),
                ));
            }
            if let Some(p) = paths.iter().find(|p| !named.contains(p)) {
                return Err(ApiError::new(
                    ErrorKind::UnknownDocument,
                    "the last changed-files answer does not name this path",
                )
                .with_path(p));
            }
            for p in paths {
                if s.last_change.get(p).copied().unwrap_or(0) > at {
                    continue;
                }
                let bytes = s.session.serialize(p).map_err(|e| ApiError::edit(&e))?;
                f.ws.replace(p, bytes)
                    .map_err(|e| ApiError::project(&e, ErrorKind::Project))?;
                s.session.mark_saved(p).map_err(|e| ApiError::edit(&e))?;
            }
            f.changed();
            Ok(())
        })
    }

    /// The `.kicad_pro` settings; `project` refusal without a project file.
    pub fn rules(&self) -> Result<SettingsWire, ApiError> {
        self.run(|s| {
            s.settings
                .as_ref()
                .map(SettingsWire::from)
                .ok_or_else(|| ApiError::new(ErrorKind::Project, "this project has no .kicad_pro"))
        })
    }

    /// The bytes of one open document now (the `apply` CLI and tests).
    pub fn serialize(&self, path: &str) -> Result<Vec<u8>, ApiError> {
        self.run(|s| s.session.serialize(path).map_err(|e| ApiError::edit(&e)))
    }

    /// Close the session; later calls refuse with `project`.
    pub fn close(&self) {
        if let Ok(mut s) = self.state.try_borrow_mut() {
            s.closed = true;
            s.session = Session::new();
            s.drop_planner();
        }
    }
}

impl Drop for ProjectSession {
    fn drop(&mut self) {
        self.close();
    }
}

// ------------------------------------------------------------------------------------- the board (group 3)

impl SessionState {
    /// The board summary as JSON for `info()`, when the model is built and current.
    #[cfg(feature = "pcb")]
    fn board_summary_value(&mut self) -> Option<serde_json::Value> {
        match (&mut self.board, self.board_stale) {
            (Some(m), false) => serde_json::to_value(m.summary()).ok(),
            _ => None,
        }
    }

    #[cfg(not(feature = "pcb"))]
    fn board_summary_value(&mut self) -> Option<serde_json::Value> {
        None
    }

    /// The sheet tree as JSON values for `info()` (empty when the schematic does not build).
    #[cfg(feature = "sch")]
    fn sheet_rows(&mut self) -> Vec<serde_json::Value> {
        match self.ensure_sch() {
            Ok(()) => self
                .sch
                .as_ref()
                .map(|m| {
                    m.tree()
                        .iter()
                        .filter_map(|r| serde_json::to_value(r).ok())
                        .collect()
                })
                .unwrap_or_default(),
            Err(_) => Vec::new(),
        }
    }

    #[cfg(not(feature = "sch"))]
    fn sheet_rows(&mut self) -> Vec<serde_json::Value> {
        Vec::new()
    }

    /// Build the schematic model when it is absent or stale, from the session's open schematic documents.
    #[cfg(feature = "sch")]
    fn ensure_sch(&mut self) -> Result<(), ApiError> {
        if self.sch.is_some() && !self.sch_stale {
            return Ok(());
        }
        // A model that exists follows the documents' journals (step W4); one that cannot is rebuilt whole.
        if let Some(model) = self.sch.as_mut() {
            let files = self.info.schematics();
            let docs = files
                .iter()
                .filter_map(|f| self.session.document(f).map(|d| (*f, d)));
            if model.refresh(docs).is_ok() {
                self.sch_stale = false;
                return Ok(());
            }
            self.sch = None;
        }
        let Some(root) = self.info.root_schematic.clone() else {
            return Err(ApiError::new(
                ErrorKind::Schematic,
                format!("the project {:?} has no schematic", self.name),
            ));
        };
        let files = self.info.schematics();
        let mut docs = Vec::with_capacity(files.len());
        for f in files {
            let Some(doc) = self.session.document(f) else {
                return Err(
                    ApiError::new(ErrorKind::Schematic, "a sheet file is not open").with_path(f),
                );
            };
            docs.push((f, doc));
        }
        let model = crate::sch::SchModel::open(&root, docs)?;
        self.sch = Some(model);
        self.sch_stale = false;
        Ok(())
    }

    /// The reply of a step that changed `documents`, with the board part when the board is among them.
    fn synced_reply(
        &mut self,
        label: String,
        documents: Vec<String>,
    ) -> Result<StepReply, ApiError> {
        #[cfg(feature = "pcb")]
        let part = self.sync_board(&documents);
        #[cfg(feature = "sch")]
        let sch = self.sch_part(&documents, true);
        #[cfg_attr(not(any(feature = "pcb", feature = "sch")), allow(unused_mut))]
        let mut reply = self.reply(label, documents);
        #[cfg(feature = "pcb")]
        {
            reply.board = part;
        }
        #[cfg(feature = "sch")]
        {
            reply.sch = sch;
        }
        Ok(reply)
    }

    /// The schematic part of a reply whose step changed `documents`: the schematic files among them and every
    /// instance of those files (the model is brought up to date first). `None` when no schematic file changed.
    #[cfg(feature = "sch")]
    fn sch_part(
        &mut self,
        documents: &[String],
        netlist_changed: bool,
    ) -> Option<crate::sch_edit::SchStepPart> {
        let files: Vec<String> = documents
            .iter()
            .filter(|d| self.info.schematics().contains(&d.as_str()))
            .cloned()
            .collect();
        if files.is_empty() {
            return None;
        }
        let instances = match self.ensure_sch() {
            Ok(()) => self
                .sch
                .as_ref()
                .map(|m| crate::sch_edit::instances_of(m, &files))
                .unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        Some(crate::sch_edit::SchStepPart {
            files,
            instances,
            netlist_changed,
        })
    }

    /// Open the schematic planning copy when there is none, from the current bytes of the schematic files.
    #[cfg(feature = "sch")]
    fn ensure_planner(&mut self) -> Result<(), ApiError> {
        if self.planner.is_some() {
            return Ok(());
        }
        let Some(root) = self.info.root_schematic.clone() else {
            return Err(ApiError::new(
                ErrorKind::Schematic,
                format!("the project {:?} has no schematic", self.name),
            ));
        };
        let mut docs = Vec::new();
        for f in self.info.schematics() {
            let bytes = self.session.serialize(f).map_err(|e| ApiError::edit(&e))?;
            docs.push((f.to_string(), bytes));
        }
        self.planner_generation += 1;
        self.planner = Some(crate::sch_edit::Planner::open(
            &root,
            docs,
            self.planner_generation,
        )?);
        Ok(())
    }

    /// `execute` with schematic commands (step W4): one undo step of the project session. Every page command is
    /// translated against the current model and checked before anything runs; the crate's commands run on the
    /// planning copy; the project's documents are then patched to print what the copy prints, in one command
    /// that checks itself (`sch_edit.rs`). A refusal changes nothing (the copy's steps are undone).
    #[cfg(feature = "sch")]
    fn execute_sch(
        &mut self,
        cmds: Vec<crate::sch_edit::PageSchCommand>,
    ) -> Result<StepReply, ApiError> {
        use crate::sch_edit::{
            PatchMode, SchSelect, patch_command, patch_plan, project_uuids, translate,
        };
        self.ensure_sch()?;
        let (translated, taken) = {
            let model = self.sch.as_ref().ok_or_else(|| {
                ApiError::new(ErrorKind::Schematic, "the schematic model is missing")
            })?;
            let mut out = Vec::with_capacity(cmds.len());
            for c in &cmds {
                out.push(translate(model, c)?);
            }
            (out, project_uuids(model))
        };
        let netlist_changed = cmds.iter().any(|c| c.net_changing());
        let sheet = cmds[0].sheet().to_string();
        self.ensure_planner()?;
        let pool = std::mem::take(&mut self.uuid_pool);
        let seed = if self.uuid_seed != 0 {
            std::mem::take(&mut self.uuid_seed)
        } else {
            fallback_seed(self.revision)
        };
        let mut uuids = crate::sch_edit::StepUuids::new(pool, seed, &taken);
        let planner = self
            .planner
            .as_mut()
            .ok_or_else(|| ApiError::new(ErrorKind::Schematic, "the planning copy is missing"))?;
        // A turn keeps what sits on the pins connected (the crate joins a power symbol that stays to the new pin
        // end with a straight wire); such a wire can cross other pins' labels and join their nets. Turns are
        // checked: the nets before and after must hold the same pins (request metaclaw-kicad-sch-W-4.md).
        let turning = cmds.iter().any(|c| {
            matches!(
                c,
                crate::sch_edit::PageSchCommand::Rotate { .. }
                    | crate::sch_edit::PageSchCommand::Mirror { .. }
            )
        });
        let before_nets = turning.then(|| crate::sch_edit::partition(planner.editor.project()));
        let mut done = 0usize;
        let mut files: Vec<String> = Vec::new();
        let mut crate_label: Option<String> = None;
        let mut failure: Option<ApiError> = None;
        'run: for t in &translated {
            for c in &t.commands {
                match planner.editor.execute(c, &mut uuids) {
                    Ok(step) => {
                        done += 1;
                        merge(&mut files, &step.documents);
                        crate_label.get_or_insert(step.label);
                    }
                    Err(e) => {
                        let mut err = ApiError::new(ErrorKind::Refused, e.message.clone());
                        if let Some(f) = &e.file {
                            err = err.with_path(f);
                        }
                        failure = Some(err);
                        break 'run;
                    }
                }
            }
        }
        let undo_copy = |p: &mut crate::sch_edit::Planner, n: usize| -> bool {
            (0..n).all(|_| p.editor.undo().is_ok())
        };
        let failure = failure.or_else(|| {
            let before = before_nets.as_ref()?;
            if crate::sch_edit::partition(planner.editor.project()) == *before {
                return None;
            }
            let who = translated
                .first()
                .and_then(|t| t.keep.as_ref())
                .and_then(|k| k.first())
                .and_then(|it| {
                    let m = self.sch.as_ref()?;
                    let inst = m.instance(&sheet).ok()?;
                    m.reference_of(inst, it)
                })
                .unwrap_or_else(|| "the symbol".to_string());
            Some(ApiError::new(
                ErrorKind::Refused,
                format!("Turning {who} here would change its connections."),
            ))
        });
        if let Some(e) = failure {
            if !undo_copy(planner, done) {
                self.planner = None;
            }
            return Err(e);
        }
        let label = cmds[0]
            .page_label()
            .map(str::to_string)
            .or(crate_label)
            .unwrap_or_else(|| "Edit schematic".to_string());
        let before: BTreeMap<String, BTreeSet<u32>> = files
            .iter()
            .filter_map(|f| {
                let d = self.session.document(f)?;
                Some((
                    f.clone(),
                    d.children(d.root()).iter().map(|n| n.as_u32()).collect(),
                ))
            })
            .collect();
        let mut step = None;
        for mode in [PatchMode::Fine, PatchMode::Coarse] {
            let mut patches = Vec::with_capacity(files.len());
            for f in &files {
                let (Some(ours), Some(theirs)) =
                    (self.session.document(f), planner.editor.document(f))
                else {
                    continue;
                };
                patches.push((f.clone(), patch_plan(ours, theirs, mode), theirs.print()));
            }
            if let Ok(s) = self
                .session
                .execute(Box::new(patch_command(&label, patches)))
            {
                step = Some(s);
                break;
            }
        }
        let Some(mut step) = step else {
            if !undo_copy(planner, done) {
                self.planner = None;
            }
            return Err(ApiError::new(
                ErrorKind::Schematic,
                "the schematic step could not be carried into the project's documents",
            ));
        };
        step.label.clone_from(&label);
        let generation = planner.generation;
        self.executed_with(
            &step,
            Mark {
                generation,
                steps: done,
            },
        );
        let mut reply = self.reply(step.label, step.documents);
        reply.sch = self.sch_part(&reply.documents, netlist_changed);
        // What to select: the items the commands kept addressing, else what the step added on the sheet.
        let keep = translated.iter().all(|t| t.keep.is_some());
        let items = if keep {
            let mut items: Vec<crate::sch::SchItem> = Vec::new();
            for t in &translated {
                for it in t.keep.iter().flatten() {
                    if !items.contains(it) {
                        items.push(it.clone());
                    }
                }
            }
            items
        } else {
            let file = translated[0].file.clone();
            let added: Vec<u32> = match (self.session.document(&file), before.get(&file)) {
                (Some(d), Some(old)) => d
                    .children(d.root())
                    .iter()
                    .map(|n| n.as_u32())
                    .filter(|n| !old.contains(n))
                    .collect(),
                _ => Vec::new(),
            };
            match &self.sch {
                Some(m) => added
                    .into_iter()
                    .filter_map(|n| m.item_at(&file, n))
                    .collect(),
                None => Vec::new(),
            }
        };
        reply.select_sch = Some(SchSelect { sheet, items });
        Ok(reply)
    }

    /// After a step made elsewhere (tree commands, undo, redo, a cancelled group): bring an editable board
    /// model up to date from the journal and say what changed. A read-only model stays marked stale (rebuilt
    /// whole on the next board call, as before W2: making it editable for a tree edit would cost a second whole
    /// build), and so does a model that cannot follow; then the reply has no board part.
    #[cfg(feature = "pcb")]
    fn sync_board(&mut self, documents: &[String]) -> Option<crate::board_edit::BoardStepPart> {
        let path = self.info.board.clone()?;
        if !documents.contains(&path) {
            return None;
        }
        let SessionState {
            board,
            session,
            board_stale,
            ..
        } = self;
        let model = board.as_mut()?;
        if !model.is_editing() {
            return None;
        }
        let doc = session.document(&path)?;
        let mut p = crate::board_edit::Pending::default();
        match model.refresh_after(doc, &mut p) {
            Ok(()) => {
                *board_stale = false;
                Some(model.finish_part(doc, p))
            }
            Err(_) => {
                *board_stale = true;
                None
            }
        }
    }

    /// `execute` with board commands (and maybe tree commands): one undo step. The board becomes editable
    /// first; every board command is translated and planned before it runs; the whole list runs in a history
    /// group of its own (unless the page opened one), cancelled when a later command fails, so a refusal
    /// changes nothing.
    #[cfg(feature = "pcb")]
    fn execute_mixed(&mut self, cmds: Vec<Cmd>) -> Result<StepReply, ApiError> {
        use crate::board_edit::Pending;
        self.ensure_board()?;
        let Some(path) = self.info.board.clone() else {
            return Err(ApiError::new(ErrorKind::Board, "this project has no board"));
        };
        // The label of the step is the first command's (translation changes nothing).
        let label = {
            let SessionState { board, session, .. } = &mut *self;
            let model = board
                .as_mut()
                .ok_or_else(|| ApiError::new(ErrorKind::Board, "the board model is missing"))?;
            let doc = session.document(&path).ok_or_else(|| {
                ApiError::new(ErrorKind::Board, "the board document is not open").with_path(&path)
            })?;
            model.ensure_editor(doc)?;
            match &cmds[0] {
                Cmd::Board(c) => model.translate(c)?.label,
                Cmd::Tree(t) => t.label(),
                #[cfg(feature = "sch")]
                Cmd::Sch(_) => return Err(bad("schematic commands run as a step of their own")),
            }
        };
        let own = !self.session.history().is_grouping();
        if own {
            self.session
                .begin_group(&label)
                .map_err(|e| ApiError::edit(&e))?;
        }
        let mut pending = Pending::default();
        let mut documents: Vec<String> = Vec::new();
        let mut select: Vec<u32> = Vec::new();
        let mut select_added = false;
        let run = self.run_mixed(
            cmds,
            &path,
            &mut pending,
            &mut documents,
            &mut select,
            &mut select_added,
        );
        if let Err(e) = run {
            if own {
                let _ = self.session.cancel_group();
                let SessionState {
                    board,
                    session,
                    board_stale,
                    ..
                } = &mut *self;
                if let (Some(model), Some(doc)) = (board.as_mut(), session.document(&path)) {
                    let mut scratch = Pending::default();
                    if model.refresh_after(doc, &mut scratch).is_err() {
                        *board_stale = true;
                    }
                }
            } else if !documents.is_empty() {
                // Inside the page's group a command that failed after an earlier one ran leaves that one in
                // the group (the session cannot drop a part of a group; the page cancels it).
                self.executed(&Step {
                    label: label.clone(),
                    documents: documents.clone(),
                });
                self.board_stale = false;
            }
            return Err(e);
        }
        let step = if own {
            self.session
                .end_group()
                .map_err(|e| ApiError::edit(&e))?
                .unwrap_or(Step {
                    label: label.clone(),
                    documents: documents.clone(),
                })
        } else {
            Step {
                label: label.clone(),
                documents: documents.clone(),
            }
        };
        self.executed(&step);
        self.board_stale = false;
        let part = {
            let SessionState { board, session, .. } = &mut *self;
            match (board.as_mut(), session.document(&path)) {
                (Some(model), Some(doc)) => Some(model.finish_part(doc, pending)),
                _ => None,
            }
        };
        let mut reply = self.reply(step.label, step.documents);
        if let Some(part) = &part {
            if select_added {
                select.extend(part.added.iter().copied());
            }
            let live = |id: &u32| {
                self.board
                    .as_ref()
                    .is_some_and(|m| m.ids.item(*id).is_some())
            };
            select.retain(live);
            let mut seen = BTreeSet::new();
            select.retain(|id| seen.insert(*id));
        }
        reply.select = select;
        reply.board = part;
        Ok(reply)
    }

    #[cfg(feature = "pcb")]
    fn run_mixed(
        &mut self,
        cmds: Vec<Cmd>,
        path: &str,
        pending: &mut crate::board_edit::Pending,
        documents: &mut Vec<String>,
        select: &mut Vec<u32>,
        select_added: &mut bool,
    ) -> Result<(), ApiError> {
        for c in cmds {
            match c {
                Cmd::Tree(spec) => {
                    let p = prepare(&self.session, spec)?;
                    let (document, node_path) = (p.document.clone(), p.node_path.clone());
                    let step = self.session.execute(Box::new(p.command)).map_err(|e| {
                        ApiError::edit(&e)
                            .with_path(&document)
                            .with_node_path(&node_path)
                    })?;
                    merge(documents, &step.documents);
                    if step.documents.iter().any(|d| d == path) {
                        let SessionState { board, session, .. } = &mut *self;
                        if let (Some(model), Some(doc)) = (board.as_mut(), session.document(path)) {
                            model.refresh_after(doc, pending)?;
                        }
                    }
                }
                #[cfg(feature = "sch")]
                Cmd::Sch(_) => return Err(bad("schematic commands run as a step of their own")),
                Cmd::Board(pc) => {
                    let SessionState { board, session, .. } = &mut *self;
                    let model = board.as_mut().ok_or_else(|| {
                        ApiError::new(ErrorKind::Board, "the board model is missing")
                    })?;
                    let t = model.translate(&pc)?;
                    {
                        let doc = session.document(path).ok_or_else(|| {
                            ApiError::new(ErrorKind::Board, "the board document is not open")
                                .with_path(path)
                        })?;
                        model.preplan(doc, &t.steps)?;
                    }
                    model.run_steps(session, &t.steps, pending)?;
                    merge(documents, &[path.to_string()]);
                    match t.select {
                        Some(ids) => select.extend(ids),
                        None => *select_added = true,
                    }
                }
            }
        }
        Ok(())
    }

    /// Build the board model when it is absent or stale (a rebuild keeps the ids of the model it replaces).
    #[cfg(feature = "pcb")]
    fn ensure_board(&mut self) -> Result<(), ApiError> {
        if self.board.is_some() && !self.board_stale {
            return Ok(());
        }
        let Some(path) = self.info.board.clone() else {
            return Err(ApiError::new(
                ErrorKind::Board,
                format!("the project {:?} has no board", self.name),
            ));
        };
        let Some(doc) = self.session.document(&path) else {
            return Err(
                ApiError::new(ErrorKind::Board, "the board document is not open").with_path(&path),
            );
        };
        let ids = self.board.take().map(crate::board::BoardModel::into_ids);
        let model = crate::board::BoardModel::open(&path, doc, self.kicad_pro.as_deref(), ids)?;
        self.board = Some(model);
        self.board_stale = false;
        Ok(())
    }
}

#[cfg(feature = "pcb")]
mod board_api {
    use metaclaw_kicad::Document;

    use super::{ApiError, ErrorKind, ProjectSession};
    use crate::board::{
        AnchorWire, BoardModel, BoardSummary, CrossProbe, FindRow, NetRow, PartRow, Scene3dBuffers,
        Slot,
    };
    use crate::props::{PropertySheet, board_sheet};

    impl ProjectSession {
        /// Run `f` on the board model (built or rebuilt first) and the board document.
        fn with_board<T>(
            &self,
            f: impl FnOnce(&mut BoardModel, &Document) -> Result<T, ApiError>,
        ) -> Result<T, ApiError> {
            self.run(|s| {
                s.ensure_board()?;
                let super::SessionState { board, session, .. } = s;
                let Some(model) = board.as_mut() else {
                    return Err(ApiError::new(
                        ErrorKind::Board,
                        "the board model is missing",
                    ));
                };
                let Some(doc) = session.document(&model.path) else {
                    return Err(
                        ApiError::new(ErrorKind::Board, "the board document is not open")
                            .with_path(&model.path),
                    );
                };
                f(model, doc)
            })
        }

        pub fn board_summary(&self) -> Result<BoardSummary, ApiError> {
            self.with_board(|m, _| Ok(m.summary()))
        }

        /// Slots of `layers` (priority order) for the classes of `class_mask` (`layers()`).
        pub fn board_layers(&self, layers: &[u8], class_mask: u32) -> Result<Vec<Slot>, ApiError> {
            self.with_board(|m, doc| m.layers(doc, layers, class_mask))
        }

        pub fn board_drills(&self) -> Result<Slot, ApiError> {
            self.with_board(|m, _| Ok(m.drills()))
        }

        pub fn board_outline(&self) -> Result<Slot, ApiError> {
            self.with_board(|m, _| Ok(m.outline()))
        }

        pub fn board_set_view(&self, visible: &[u8], active: u32) -> Result<(), ApiError> {
            self.with_board(|m, _| m.set_view(visible, active))
        }

        pub fn board_hover(&self, x: f64, y: f64, tol: f64) -> Result<u32, ApiError> {
            self.with_board(|m, _| Ok(m.hover(x, y, tol)))
        }

        /// `pick()`: the ids under the point and the property sheet of the first.
        pub fn board_pick(
            &self,
            x: f64,
            y: f64,
            tol: f64,
        ) -> Result<(Vec<u32>, Option<PropertySheet>), ApiError> {
            self.with_board(|m, _| {
                let ids = m.hits(x, y, tol);
                let top = match ids.first() {
                    Some(&id) => Some(board_sheet(m, &[id])?),
                    None => None,
                };
                Ok((ids, top))
            })
        }

        pub fn board_rect(
            &self,
            x0: f64,
            y0: f64,
            x1: f64,
            y1: f64,
            touching: bool,
        ) -> Result<Vec<u32>, ApiError> {
            self.with_board(|m, _| Ok(m.rect(x0, y0, x1, y1, touching)))
        }

        pub fn board_anchor(
            &self,
            x: f64,
            y: f64,
            radius: f64,
        ) -> Result<Option<AnchorWire>, ApiError> {
            self.with_board(|m, _| Ok(m.anchor(x, y, radius)))
        }

        pub fn board_properties(&self, ids: &[u32]) -> Result<PropertySheet, ApiError> {
            self.with_board(|m, _| board_sheet(m, ids))
        }

        pub fn board_members(&self, id: u32) -> Result<Vec<u32>, ApiError> {
            self.with_board(|m, _| m.members(id))
        }

        pub fn board_owners(&self, ids: &[u32]) -> Result<Vec<u32>, ApiError> {
            self.with_board(|m, _| m.owners(ids))
        }

        pub fn board_nets(&self) -> Result<Vec<NetRow>, ApiError> {
            self.with_board(|m, _| Ok(m.nets()))
        }

        /// `net` is a JSON number (a `NetRow.code`) or string (a net name).
        pub fn board_net_items(&self, net: &serde_json::Value) -> Result<Vec<u32>, ApiError> {
            self.with_board(|m, _| m.net_items(net))
        }

        pub fn board_find(&self, query: &str) -> Result<Vec<FindRow>, ApiError> {
            self.with_board(|m, _| Ok(m.find(query)))
        }

        pub fn board_parts(&self) -> Result<Vec<PartRow>, ApiError> {
            self.with_board(|m, _| Ok(m.parts()))
        }

        pub fn board_scene3d(&self) -> Result<Scene3dBuffers, ApiError> {
            self.with_board(|m, _| Ok(m.scene3d()))
        }

        /// The board's 3D part models (feature `parts3d`): a fresh scene, kept for `board_parts3d_update`.
        #[cfg(feature = "parts3d")]
        pub fn board_parts3d(&self) -> Result<metaclaw_kicad_parts3d::PartsArrays, ApiError> {
            self.with_board(|m, _| Ok(m.parts3d()))
        }

        /// The delta of the kept part scene to the board as it is now (feature `parts3d`).
        #[cfg(feature = "parts3d")]
        pub fn board_parts3d_update(&self) -> Result<metaclaw_kicad_parts3d::PartsDelta, ApiError> {
            self.with_board(|m, _| m.parts3d_update())
        }

        pub fn board_locate(&self, probe: &CrossProbe) -> Result<u32, ApiError> {
            self.with_board(|m, _| Ok(m.locate(probe)))
        }

        pub fn board_probe_of(&self, id: u32) -> Result<Option<CrossProbe>, ApiError> {
            self.with_board(|m, _| m.probe_of(id))
        }

        /// One unit of the background zone build (the worker calls it between requests): triangulate fills of
        /// the next queued zone layer (`board::ZONE_STEP_POINTS` points at most). Returns whether work remains. Does nothing (false) before the first
        /// `layers()` answer, while the model is stale, or after the session closed.
        pub fn board_zone_step(&self) -> Result<bool, ApiError> {
            self.run(|s| {
                if s.board_stale {
                    return Ok(false);
                }
                let super::SessionState { board, session, .. } = s;
                let Some(model) = board.as_mut() else {
                    return Ok(false);
                };
                let Some(doc) = session.document(&model.path) else {
                    return Ok(false);
                };
                if model.zones_pending() > 0 {
                    model.zone_step(doc);
                    return Ok(model.zones_pending() > 0);
                }
                // The editor is not built here (W-V-1, 2026-11-15): its `open` is one long call that a view
                // request would wait for. The read core answers the ratsnest; the first edit builds the editor.
                Ok(false)
            })
        }

        /// `ratsnest()` (the read core's connectivity until the board is editable; no editor is built for it).
        pub fn board_ratsnest(&self) -> Result<crate::board_edit::RatsnestOut, ApiError> {
            self.with_board(|m, doc| m.ratsnest(doc))
        }

        /// `ratsnestOf(ids, { transform })`: x1 y1 x2 y2 per line (see `BoardModel::ratsnest_of`).
        pub fn board_ratsnest_of(
            &self,
            ids: &[u32],
            transform: crate::board_edit::DragTransform,
        ) -> Result<Vec<f32>, ApiError> {
            self.with_board(|m, doc| m.ratsnest_of(doc, ids, transform))
        }

        /// The key (KiCad's uuid, else the crate's derived key) of a board id, for the command line and tests.
        pub fn board_key(&self, id: u32) -> Result<String, ApiError> {
            self.with_board(|m, _| {
                let r = m.item(id)?;
                Ok(m.board().key_of(r).to_string())
            })
        }

        /// Every live board id with its key, by id.
        pub fn board_id_keys(&self) -> Result<Vec<(u32, String)>, ApiError> {
            self.with_board(|m, _| {
                Ok(m.ids
                    .live_ids()
                    .into_iter()
                    .filter_map(|id| {
                        m.ids
                            .item(id)
                            .map(|r| (id, m.board().key_of(r).to_string()))
                    })
                    .collect())
            })
        }

        /// Whether the board is editable now (the crate's editor is built).
        pub fn board_editing(&self) -> bool {
            self.state
                .try_borrow()
                .is_ok_and(|s| s.board.as_ref().is_some_and(BoardModel::is_editing))
        }

        /// Zone layers still queued for the background build (0 without a model).
        pub fn board_zones_pending(&self) -> usize {
            self.state
                .try_borrow()
                .ok()
                .and_then(|s| s.board.as_ref().map(BoardModel::zones_pending))
                .unwrap_or(0)
        }

        /// Whether the board model is built and current.
        pub fn board_ready(&self) -> bool {
            self.state
                .try_borrow()
                .is_ok_and(|s| s.board.is_some() && !s.board_stale)
        }
    }
}

#[cfg(feature = "sch")]
mod sch_api {
    use super::{ApiError, ErrorKind, ProjectSession};
    use crate::sch::{
        DrawingReply, Place, SchAttached, SchFindRow, SchHit, SchItem, SchModel, SchPropertySheet,
        SchSymbolRow, SheetNode,
    };
    use crate::wire::{CrossProbe, NetRow};

    impl ProjectSession {
        /// Run `f` on the schematic model (built or rebuilt first) and the project revision.
        fn with_sch<T>(
            &self,
            f: impl FnOnce(&mut SchModel, u32) -> Result<T, ApiError>,
        ) -> Result<T, ApiError> {
            self.run(|s| {
                s.ensure_sch()?;
                let revision = s.revision;
                let Some(model) = s.sch.as_mut() else {
                    return Err(ApiError::new(
                        ErrorKind::Schematic,
                        "the schematic model is missing",
                    ));
                };
                f(model, revision)
            })
        }

        pub fn sch_tree(&self) -> Result<Vec<SheetNode>, ApiError> {
            self.with_sch(|m, _| Ok(m.tree()))
        }

        pub fn sch_drawing(&self, sheet: &str) -> Result<DrawingReply, ApiError> {
            self.with_sch(|m, r| m.drawing(sheet, r))
        }

        pub fn sch_hit(
            &self,
            sheet: &str,
            x: f64,
            y: f64,
            tol: f64,
        ) -> Result<Vec<SchHit>, ApiError> {
            self.with_sch(|m, _| m.hit(sheet, x, y, tol))
        }

        pub fn sch_rect(
            &self,
            sheet: &str,
            x0: f64,
            y0: f64,
            x1: f64,
            y1: f64,
            touching: bool,
        ) -> Result<Vec<SchItem>, ApiError> {
            self.with_sch(|m, _| m.rect(sheet, x0, y0, x1, y1, touching))
        }

        pub fn sch_attached(
            &self,
            sheet: &str,
            items: &[SchItem],
            stretch: bool,
        ) -> Result<SchAttached, ApiError> {
            self.with_sch(|m, _| m.attached(sheet, items, stretch))
        }

        pub fn sch_properties(
            &self,
            sheet: &str,
            item: &SchItem,
        ) -> Result<SchPropertySheet, ApiError> {
            self.with_sch(|m, _| m.properties(sheet, item))
        }

        pub fn sch_nets(&self) -> Result<Vec<NetRow>, ApiError> {
            self.with_sch(|m, _| Ok(m.nets()))
        }

        pub fn sch_net(&self, name: &str) -> Result<Vec<Place>, ApiError> {
            self.with_sch(|m, _| m.net(name))
        }

        pub fn sch_find(&self, query: &str) -> Result<Vec<SchFindRow>, ApiError> {
            self.with_sch(|m, _| Ok(m.find(query)))
        }

        pub fn sch_symbols(&self) -> Result<Vec<SchSymbolRow>, ApiError> {
            self.with_sch(|m, _| Ok(m.symbols()))
        }

        /// The KiCad netlist text. `source` is the design source written in its header (default: the root
        /// schematic's workspace path); `date` is written when given.
        pub fn sch_netlist(
            &self,
            source: Option<&str>,
            date: Option<&str>,
        ) -> Result<String, ApiError> {
            let root = self
                .state
                .try_borrow()
                .ok()
                .and_then(|s| s.info.root_schematic.clone())
                .unwrap_or_default();
            let source = source.map_or(root, str::to_string);
            self.with_sch(|m, _| Ok(m.netlist_text(&source, date)))
        }

        pub fn sch_locate(&self, probe: &CrossProbe) -> Result<Option<Place>, ApiError> {
            self.with_sch(|m, _| Ok(m.locate(probe)))
        }

        pub fn sch_probe_of(
            &self,
            sheet: &str,
            item: &SchItem,
        ) -> Result<Option<CrossProbe>, ApiError> {
            self.with_sch(|m, _| m.probe_of(sheet, item))
        }
    }
}
