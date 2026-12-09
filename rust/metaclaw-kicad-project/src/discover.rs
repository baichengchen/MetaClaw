//! Projects of a workspace and what each one references: sheets, board, library tables, libraries, symbols,
//! footprints and 3D models, each resolved to a workspace file, to something outside the workspace, or reported
//! missing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use metaclaw_kicad::{Document, parse_bytes};

use crate::kind::{FileKind, classify};
use crate::libtable::{Expanded, LibraryRow, expand, read_rows};
use crate::path::{self, child, parent, stem};
use crate::project_file::ProjectFile;
use crate::workspace::Workspace;

/// What a reference points at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RefKind {
    /// A sheet file named by a `Sheetfile` property.
    Sheet,
    /// A row of `sym-lib-table`.
    SymbolLibrary,
    /// A row of `fp-lib-table` (a `.pretty` folder).
    FootprintLibrary,
    /// A schematic symbol's `lib_id` in its library.
    Symbol,
    /// A board footprint's library id in its library.
    Footprint,
    /// A schematic symbol's `Footprint` property in a footprint library.
    SchematicFootprint,
    /// A footprint's `(model ...)` path, on the board or in a library footprint.
    Model3d,
}

impl RefKind {
    pub fn name(self) -> &'static str {
        match self {
            RefKind::Sheet => "sheet",
            RefKind::SymbolLibrary => "symbol-library",
            RefKind::FootprintLibrary => "footprint-library",
            RefKind::Symbol => "symbol",
            RefKind::Footprint => "footprint",
            RefKind::SchematicFootprint => "schematic-footprint",
            RefKind::Model3d => "model-3d",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Resolution {
    /// The workspace file (or `.pretty` folder) it names.
    Found(String),
    /// A workspace path with no file. `case_variant` is a file whose path differs only in case.
    Missing {
        path: String,
        case_variant: Option<String>,
    },
    /// A file that exists but lacks the named item (a symbol not in its `.kicad_sym`).
    ItemMissing { path: String },
    /// Outside the workspace: KiCad's own libraries (`${KICAD10_SYMBOL_DIR}`, ...), absolute paths, other
    /// environment variables. Not checked.
    External(String),
    /// A library nickname the project's tables do not list (KiCad's global tables may). Not checked.
    Unlisted,
    /// Not resolvable: a path that leaves the workspace, a malformed id.
    Invalid(String),
}

impl Resolution {
    /// Missing, item missing or invalid.
    pub fn is_missing(&self) -> bool {
        matches!(
            self,
            Resolution::Missing { .. } | Resolution::ItemMissing { .. } | Resolution::Invalid(_)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Reference {
    pub kind: RefKind,
    /// The workspace file that holds the reference.
    pub from: String,
    /// The text as written (a path or a `library:item` id).
    pub target: String,
    pub resolution: Resolution,
}

/// A sheet file of the hierarchy (the root is [`ProjectInfo::root_schematic`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SheetFile {
    pub path: String,
    /// How many sheet symbols name this file, counted over the project's schematic files with each file read
    /// once. This is not the number of instances in the hierarchy: a file placed once in a sheet that is itself
    /// used four times counts 1 (the hierarchy has 4 instances of it), and a file placed eight times in that
    /// sheet counts 8 (the hierarchy has 32). The hierarchy's instances are read by the schematic crate
    /// (`metaclaw-kicad-sch`'s project; the module's `sch_tree()`), not here.
    pub instances: usize,
    /// The schematics whose sheet symbols name it, in discovery order.
    pub referenced_by: Vec<String>,
}

/// A library a project's table names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Library {
    pub row: LibraryRow,
    /// The table file.
    pub table: String,
    pub resolution: Resolution,
}

/// A file that should be a KiCad document but does not read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unreadable {
    pub path: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectInfo {
    /// The project's name: the stem of its `.kicad_pro` (or of its root schematic / board without one).
    pub name: String,
    /// The folder of the project (`""` at the workspace root).
    pub folder: String,
    pub project_file: Option<String>,
    pub root_schematic: Option<String>,
    /// Every sheet file below the root, in breadth-first order of the hierarchy.
    pub sheets: Vec<SheetFile>,
    pub board: Option<String>,
    pub symbol_table: Option<String>,
    pub footprint_table: Option<String>,
    pub symbol_libraries: Vec<Library>,
    pub footprint_libraries: Vec<Library>,
    /// Every reference found, sorted by kind, file and target; each (kind, file, target) once.
    pub references: Vec<Reference>,
    pub unreadable: Vec<Unreadable>,
}

impl ProjectInfo {
    /// The references that are missing, item-missing or invalid.
    pub fn missing(&self) -> Vec<&Reference> {
        self.references
            .iter()
            .filter(|r| r.resolution.is_missing())
            .collect()
    }

    /// The root schematic and every sheet file.
    pub fn schematics(&self) -> Vec<&str> {
        self.root_schematic
            .iter()
            .map(String::as_str)
            .chain(self.sheets.iter().map(|s| s.path.as_str()))
            .collect()
    }

    /// Every workspace file the project needs: its folder's files and the files it references elsewhere
    /// (shared libraries, models, sheets), in path order.
    pub fn files<'a>(&self, ws: &'a Workspace) -> Vec<&'a str> {
        let mut out: BTreeSet<&'a str> = ws.files_in(&self.folder).map(|(p, _)| p).collect();
        let mut add = |r: &Resolution| {
            if let Resolution::Found(p) | Resolution::ItemMissing { path: p } = r {
                if let Some(k) = ws.key(p) {
                    out.insert(k);
                } else {
                    // A `.pretty` folder: every file inside it.
                    out.extend(ws.files_in(p).map(|(k, _)| k));
                }
            }
        };
        for lib in self
            .symbol_libraries
            .iter()
            .chain(&self.footprint_libraries)
        {
            add(&lib.resolution);
        }
        for r in &self.references {
            add(&r.resolution);
        }
        out.into_iter().collect()
    }
}

/// Every project of the workspace, in path order of their `.kicad_pro`. A workspace without any `.kicad_pro`
/// gets one project per board and per root schematic (a `.kicad_sch` no other schematic in its folder uses as a
/// sheet), named by the stem.
pub fn discover(ws: &Workspace) -> Vec<ProjectInfo> {
    let pros = ws.paths_of(FileKind::Project);
    let mut stems: Vec<(String, String, Option<String>)> = pros
        .iter()
        .map(|p| {
            (
                parent(p).to_string(),
                stem(p).to_string(),
                Some(p.to_string()),
            )
        })
        .collect();
    if stems.is_empty() {
        let mut seen = BTreeSet::new();
        let mut sheets_used = BTreeSet::new();
        for p in ws.paths_of(FileKind::Schematic) {
            let Some(bytes) = ws.get(p) else { continue };
            if let Ok(doc) = parse_bytes(bytes) {
                for (file, _) in sheet_files(&doc) {
                    if let Expanded::Workspace(t) =
                        expand(&file, parent(p), parent(p), &BTreeMap::new())
                    {
                        sheets_used.insert(t);
                    }
                }
            }
        }
        for p in ws
            .paths()
            .filter(|p| matches!(classify(p), FileKind::Board | FileKind::Schematic))
        {
            if classify(p) == FileKind::Schematic && sheets_used.contains(p) {
                continue;
            }
            let key = (parent(p).to_string(), stem(p).to_string());
            if seen.insert(key.clone()) {
                stems.push((key.0, key.1, None));
            }
        }
    }
    stems
        .into_iter()
        .map(|(folder, name, pro)| project_info(ws, folder, name, pro))
        .collect()
}

/// `(file, sheet name)` of every sheet symbol of a schematic, in file order.
pub fn sheet_files(doc: &Document) -> Vec<(String, String)> {
    let root = doc.root();
    let mut out = Vec::new();
    for sheet in doc.lists_with_head(root, "sheet") {
        let mut file = None;
        let mut name = String::new();
        for prop in doc.find_lists(sheet, "property") {
            match doc.str_at(prop, 1).as_deref() {
                // KiCad 6 wrote "Sheet file" / "Sheet name"; 7 and later "Sheetfile" / "Sheetname".
                Some("Sheetfile" | "Sheet file") => {
                    file = doc.str_at(prop, 2).map(|v| v.into_owned())
                }
                Some("Sheetname" | "Sheet name") => {
                    name = doc
                        .str_at(prop, 2)
                        .map(|v| v.into_owned())
                        .unwrap_or_default()
                }
                _ => {}
            }
        }
        if let Some(f) = file {
            out.push((f, name));
        }
    }
    out
}

struct Ctx<'a> {
    ws: &'a Workspace,
    folder: String,
    vars: BTreeMap<String, String>,
    refs: BTreeSet<Reference>,
    unreadable: Vec<Unreadable>,
    symbol_names: BTreeMap<String, Option<BTreeSet<String>>>,
}

impl Ctx<'_> {
    fn parse(&mut self, p: &str) -> Option<Document> {
        let bytes = self.ws.get(p)?;
        match parse_bytes(bytes) {
            Ok(doc) => Some(doc),
            Err(e) => {
                self.unreadable.push(Unreadable {
                    path: p.to_string(),
                    message: format!("line {}: {}", e.line, e.message),
                });
                None
            }
        }
    }

    /// A workspace file: found or missing (with a case hint).
    fn file(&self, p: String) -> Resolution {
        if self.ws.contains(&p) {
            Resolution::Found(p)
        } else {
            let case_variant = self.ws.case_variant(&p).map(str::to_string);
            Resolution::Missing {
                path: p,
                case_variant,
            }
        }
    }

    /// A folder (a `.pretty` library): found when it holds a file.
    fn folder_res(&self, p: String) -> Resolution {
        if self.ws.files_in(&p).next().is_some() {
            return Resolution::Found(p);
        }
        // The folder spelled as the workspace spells it: an ancestor of some file whose folded form matches.
        // (Case folding may change byte lengths, so the spelling is never cut from a file path by length.)
        let folded = path::fold(&p);
        let case_variant = self.ws.paths().find_map(|k| {
            let mut folder = parent(k);
            while !folder.is_empty() {
                if path::fold(folder) == folded {
                    return Some(folder.to_string());
                }
                folder = parent(folder);
            }
            None
        });
        Resolution::Missing {
            path: p,
            case_variant,
        }
    }

    fn resolve(&self, text: &str, base: &str, folder: bool) -> Resolution {
        match expand(text, base, &self.folder, &self.vars) {
            Expanded::Workspace(p) if folder => self.folder_res(p),
            Expanded::Workspace(p) => self.file(p),
            Expanded::External(s) => Resolution::External(s),
            Expanded::Invalid(r) => Resolution::Invalid(r),
        }
    }

    fn add(&mut self, kind: RefKind, from: &str, target: &str, resolution: Resolution) {
        self.refs.insert(Reference {
            kind,
            from: from.to_string(),
            target: target.to_string(),
            resolution,
        });
    }

    fn symbol_names(&mut self, lib: &str) -> Option<BTreeSet<String>> {
        if let Some(cached) = self.symbol_names.get(lib) {
            return cached.clone();
        }
        let names = self.parse(lib).map(|doc| {
            let root = doc.root();
            doc.lists_with_head(root, "symbol")
                .filter_map(|s| doc.str_at(s, 1).map(|v| v.into_owned()))
                .collect()
        });
        self.symbol_names.insert(lib.to_string(), names.clone());
        names
    }
}

/// Resolve `library:item` through a table's libraries.
fn resolve_item(ctx: &mut Ctx<'_>, libs: &[Library], id: &str, footprint: bool) -> Resolution {
    let Some((nick, item)) = id.split_once(':') else {
        return Resolution::Invalid(format!("{id:?} has no library nickname"));
    };
    if item.is_empty() {
        return Resolution::Invalid(format!("{id:?} has no item name"));
    }
    let Some(lib) = libs
        .iter()
        .find(|l| l.row.nickname == nick && !l.row.disabled)
    else {
        return Resolution::Unlisted;
    };
    match &lib.resolution {
        Resolution::Found(p) if footprint => ctx.file(child(p, &format!("{item}.kicad_mod"))),
        Resolution::Found(p) => match ctx.symbol_names(p) {
            Some(names) if names.contains(item) => Resolution::Found(p.clone()),
            Some(_) => Resolution::ItemMissing { path: p.clone() },
            None => Resolution::Invalid(format!("{p:?} does not read")),
        },
        Resolution::External(s) => Resolution::External(s.clone()),
        other => other.clone(),
    }
}

fn read_table(ctx: &mut Ctx<'_>, table: &Option<String>, footprint: bool) -> Vec<Library> {
    let Some(t) = table else {
        return Vec::new();
    };
    let Some(doc) = ctx.parse(t) else {
        return Vec::new();
    };
    let folder = ctx.folder.clone();
    read_rows(&doc)
        .into_iter()
        .map(|row| {
            let resolution = ctx.resolve(&row.uri, &folder, footprint);
            Library {
                row,
                table: t.clone(),
                resolution,
            }
        })
        .collect()
}

fn project_info(
    ws: &Workspace,
    folder: String,
    name: String,
    project_file: Option<String>,
) -> ProjectInfo {
    let vars = project_file
        .as_deref()
        .and_then(|p| ProjectFile::parse(p, ws.get(p)?).ok())
        .map(|pf| pf.settings().text_variables)
        .unwrap_or_default();
    let mut ctx = Ctx {
        ws,
        folder: folder.clone(),
        vars,
        refs: BTreeSet::new(),
        unreadable: Vec::new(),
        symbol_names: BTreeMap::new(),
    };
    if let Some(p) = &project_file
        && let Some(bytes) = ws.get(p)
        && let Err(e) = ProjectFile::parse(p, bytes)
    {
        ctx.unreadable.push(Unreadable {
            path: p.clone(),
            message: e.to_string(),
        });
    }
    let existing = |file: String| ws.contains(&file).then_some(file);
    let root_schematic = existing(child(&folder, &format!("{name}.kicad_sch")));
    let board = existing(child(&folder, &format!("{name}.kicad_pcb")));
    let symbol_table = existing(child(&folder, "sym-lib-table"));
    let footprint_table = existing(child(&folder, "fp-lib-table"));
    let symbol_libraries = read_table(&mut ctx, &symbol_table, false);
    let footprint_libraries = read_table(&mut ctx, &footprint_table, true);

    // The hierarchy, breadth first. A file is read once however many sheet symbols use it.
    let mut sheets: Vec<SheetFile> = Vec::new();
    let mut queue: VecDeque<String> = root_schematic.iter().cloned().collect();
    let mut read: BTreeSet<String> = queue.iter().cloned().collect();
    while let Some(sch) = queue.pop_front() {
        let Some(doc) = ctx.parse(&sch) else { continue };
        for (file, _) in sheet_files(&doc) {
            let res = ctx.resolve(&file, parent(&sch), false);
            if let Resolution::Found(p) = &res {
                match sheets.iter_mut().find(|s| s.path == *p) {
                    Some(s) => {
                        s.instances += 1;
                        if !s.referenced_by.contains(&sch) {
                            s.referenced_by.push(sch.clone());
                        }
                    }
                    None if Some(p) == root_schematic.as_ref() => {}
                    None => sheets.push(SheetFile {
                        path: p.clone(),
                        instances: 1,
                        referenced_by: vec![sch.clone()],
                    }),
                }
                if read.insert(p.clone()) {
                    queue.push_back(p.clone());
                }
            }
            ctx.add(RefKind::Sheet, &sch, &file, res);
        }
        let root = doc.root();
        for sym in doc.lists_with_head(root, "symbol") {
            if let Some(id) = doc.find_list(sym, "lib_id").and_then(|l| doc.str_at(l, 1)) {
                let res = resolve_item(&mut ctx, &symbol_libraries, &id, false);
                ctx.add(RefKind::Symbol, &sch, &id, res);
            }
            for prop in doc.find_lists(sym, "property") {
                if doc.str_at(prop, 1).as_deref() == Some("Footprint")
                    && let Some(fp) = doc.str_at(prop, 2).filter(|v| !v.is_empty())
                {
                    let res = resolve_item(&mut ctx, &footprint_libraries, &fp, true);
                    ctx.add(RefKind::SchematicFootprint, &sch, &fp, res);
                }
            }
        }
    }

    if let Some(b) = &board
        && let Some(doc) = ctx.parse(b)
    {
        let root = doc.root();
        for fp in doc.lists_with_head(root, "footprint") {
            if let Some(id) = doc.str_at(fp, 1) {
                let res = resolve_item(&mut ctx, &footprint_libraries, &id, true);
                ctx.add(RefKind::Footprint, b, &id, res);
            }
            for model in doc.find_lists(fp, "model") {
                if let Some(m) = doc.str_at(model, 1) {
                    let res = ctx.resolve(&m, &folder, false);
                    ctx.add(RefKind::Model3d, b, &m, res);
                }
            }
        }
    }

    // Models named by the footprints of the project's workspace libraries.
    let lib_footprints: Vec<String> = footprint_libraries
        .iter()
        .filter_map(|l| match &l.resolution {
            Resolution::Found(p) => Some(p.clone()),
            _ => None,
        })
        .flat_map(|p| {
            ws.files_in(&p)
                .map(|(k, _)| k)
                .filter(|k| classify(k) == FileKind::Footprint)
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect();
    for f in lib_footprints {
        let Some(doc) = ctx.parse(&f) else { continue };
        let root = doc.root();
        for model in doc.find_lists(root, "model") {
            if let Some(m) = doc.str_at(model, 1) {
                let res = ctx.resolve(&m, &folder, false);
                ctx.add(RefKind::Model3d, &f, &m, res);
            }
        }
    }

    for lib in symbol_libraries.iter().chain(&footprint_libraries) {
        let kind = if lib.table.ends_with("fp-lib-table") {
            RefKind::FootprintLibrary
        } else {
            RefKind::SymbolLibrary
        };
        let (table, uri, res) = (
            lib.table.clone(),
            lib.row.uri.clone(),
            lib.resolution.clone(),
        );
        ctx.add(kind, &table, &uri, res);
    }

    ProjectInfo {
        name,
        folder,
        project_file,
        root_schematic,
        sheets,
        board,
        symbol_table,
        footprint_table,
        symbol_libraries,
        footprint_libraries,
        references: ctx.refs.into_iter().collect(),
        unreadable: ctx.unreadable,
    }
}
