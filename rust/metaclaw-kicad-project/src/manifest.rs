//! Example manifests: `metahz.kicad-example/2` (a workspace of KiCad projects with complete file lists) and the
//! earlier `metahz.kicad-example/1` (boards with schematic files and a board file, no project file or libraries),
//! which is still read.
//!
//! Schema 2:
//!
//! ```json
//! {
//!   "schema": "metahz.kicad-example/2",
//!   "id": "rx32",
//!   "title": "MetaCapsule RX32 receiver array",
//!   "description": "...",
//!   "projects": [
//!     {
//!       "id": "array",
//!       "label": "Receiver array",
//!       "folder": "rx32_board",
//!       "project_file": "rx32_board/rx32_board.kicad_pro",
//!       "schematic_root": "rx32_board/rx32_board.kicad_sch",
//!       "board": "rx32_board/rx32_board.kicad_pcb",
//!       "files": [{ "path": "lib/stage1.kicad_sym", "bytes": 12345 }, "..."],
//!       "assets": [{ "path": "rx32_board/models/x.step", "kind": "model-3d", "label": "...", "bytes": 1 }]
//!     }
//!   ]
//! }
//! ```
//!
//! Paths are relative to the manifest's folder (the workspace root) and may not leave it. `files` lists every
//! file the project needs, its `.kicad_pro`, library tables and the shared libraries included; files shared by
//! several projects appear in each list. `assets` are further files shown with a board (a 3D component model,
//! an image); they are fetched like the files. `schematic_root`, `board`, `bytes`, `label` and `assets` are
//! optional. `files` entries may be bare path strings. Unknown members are ignored.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::ProjectError;
use crate::json::{self, JsonNode, JsonValue};
use crate::kind::{FileKind, classify};
use crate::path::{self, normalize};
use crate::workspace::{Limits, Workspace, WorkspaceInfo};

pub const SCHEMA_V1: &str = "metahz.kicad-example/1";
pub const SCHEMA_V2: &str = "metahz.kicad-example/2";

/// A manifest's own JSON may not be larger than this.
pub const MAX_MANIFEST_BYTES: usize = 4 << 20;
/// Projects per manifest.
pub const MAX_PROJECTS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestFile {
    pub path: String,
    /// The declared size, when the manifest gives one.
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asset {
    pub path: String,
    /// `model-3d`, `image`, ... (lower case letters, digits and `-`).
    pub kind: String,
    pub label: Option<String>,
    pub bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestProject {
    pub id: String,
    pub label: String,
    pub folder: String,
    /// Required in schema 2; schema 1 had none.
    pub project_file: Option<String>,
    pub schematic_root: Option<String>,
    pub board: Option<String>,
    pub files: Vec<ManifestFile>,
    pub assets: Vec<Asset>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// 1 or 2: the schema the manifest was read from. [`Manifest::to_json`] always writes schema 2.
    pub schema: u8,
    pub id: String,
    pub title: String,
    pub description: String,
    pub projects: Vec<ManifestProject>,
}

/// Example and project ids: 1-24 of `a-z`, `0-9`, `-` (the site's `k:<example>:<board>` key grammar).
pub fn is_id(s: &str) -> bool {
    (1..=24).contains(&s.len())
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn err(m: impl Into<String>) -> ProjectError {
    ProjectError::manifest(m)
}

fn text<'a>(node: &'a JsonNode, key: &str, what: &str) -> Result<&'a str, ProjectError> {
    node.get(key)
        .and_then(JsonNode::as_str)
        .ok_or_else(|| err(format!("{what}: \"{key}\" must be a string")))
}

fn opt_text<'a>(
    node: &'a JsonNode,
    key: &str,
    what: &str,
) -> Result<Option<&'a str>, ProjectError> {
    match node.get(key) {
        None => Ok(None),
        Some(n) if n.is_null() => Ok(None),
        Some(n) => n
            .as_str()
            .map(Some)
            .ok_or_else(|| err(format!("{what}: \"{key}\" must be a string"))),
    }
}

fn opt_bytes(node: &JsonNode, what: &str) -> Result<Option<u64>, ProjectError> {
    match node.get("bytes") {
        None => Ok(None),
        Some(n) => match n.as_i64() {
            Some(v) if v >= 0 => Ok(Some(v as u64)),
            _ => Err(err(format!(
                "{what}: \"bytes\" must be a whole number of bytes"
            ))),
        },
    }
}

fn norm(p: &str, what: &str) -> Result<String, ProjectError> {
    normalize(p).map_err(|e| err(format!("{what}: {e}")))
}

fn strings<'a>(node: &'a JsonNode, key: &str, what: &str) -> Result<Vec<&'a str>, ProjectError> {
    let arr = node
        .get(key)
        .and_then(JsonNode::as_array)
        .ok_or_else(|| err(format!("{what}: \"{key}\" must be a list")))?;
    arr.iter()
        .map(|n| {
            n.as_str()
                .ok_or_else(|| err(format!("{what}: \"{key}\" must hold strings")))
        })
        .collect()
}

impl Manifest {
    /// Read a manifest of schema 1 or 2 and check it (ids, paths, duplicates, limits).
    pub fn parse(bytes: &[u8], limits: &Limits) -> Result<Manifest, ProjectError> {
        let limit = (MAX_MANIFEST_BYTES as u64).min(limits.max_archive_bytes);
        if bytes.len() as u64 > limit {
            return Err(err(format!("{} bytes; the limit is {limit}", bytes.len())));
        }
        let text_ = std::str::from_utf8(bytes).map_err(|_| err("not UTF-8"))?;
        let root = json::parse(text_.strip_prefix('\u{feff}').unwrap_or(text_)).map_err(|e| {
            ProjectError::Json {
                path: "manifest.json".to_string(),
                message: e.message,
                offset: e.offset,
            }
        })?;
        if root.as_object().is_none() {
            return Err(err("the manifest is not a JSON object"));
        }
        let schema = text(&root, "schema", "manifest")?;
        let m = match schema {
            SCHEMA_V1 => Self::read_v1(&root)?,
            SCHEMA_V2 => Self::read_v2(&root)?,
            other => return Err(err(format!("unknown schema {other:?}"))),
        };
        m.check(limits)?;
        Ok(m)
    }

    fn header(root: &JsonNode, schema: u8) -> Result<Manifest, ProjectError> {
        let id = text(root, "id", "manifest")?;
        if !is_id(id) {
            return Err(err(format!("id {id:?}: use 1-24 of a-z, 0-9 and -")));
        }
        Ok(Manifest {
            schema,
            id: id.to_string(),
            title: text(root, "title", "manifest")?.to_string(),
            description: opt_text(root, "description", "manifest")?
                .unwrap_or_default()
                .to_string(),
            projects: Vec::new(),
        })
    }

    fn read_v1(root: &JsonNode) -> Result<Manifest, ProjectError> {
        let mut m = Self::header(root, 1)?;
        let boards = root
            .get("boards")
            .and_then(JsonNode::as_array)
            .ok_or_else(|| err("\"boards\" must be a list"))?;
        for (i, b) in boards.iter().enumerate() {
            let what = format!("board {i}");
            if b.as_object().is_none() {
                return Err(err(format!("{what} is not an object")));
            }
            let sch = norm(text(b, "schematic_root", &what)?, &what)?;
            let pcb = norm(text(b, "pcb", &what)?, &what)?;
            let mut files: Vec<String> = Vec::new();
            for f in strings(b, "schematic_files", &what)? {
                files.push(norm(f, &what)?);
            }
            for p in [&sch, &pcb] {
                if !files.contains(p) {
                    files.push(p.clone());
                }
            }
            m.projects.push(ManifestProject {
                id: text(b, "id", &what)?.to_string(),
                label: opt_text(b, "label", &what)?.unwrap_or_default().to_string(),
                folder: path::parent(&sch).to_string(),
                project_file: None,
                schematic_root: Some(sch),
                board: Some(pcb),
                files: files
                    .into_iter()
                    .map(|path| ManifestFile { path, bytes: None })
                    .collect(),
                assets: Vec::new(),
            });
        }
        Ok(m)
    }

    fn read_v2(root: &JsonNode) -> Result<Manifest, ProjectError> {
        let mut m = Self::header(root, 2)?;
        let projects = root
            .get("projects")
            .and_then(JsonNode::as_array)
            .ok_or_else(|| err("\"projects\" must be a list"))?;
        for (i, p) in projects.iter().enumerate() {
            let what = format!("project {i}");
            if p.as_object().is_none() {
                return Err(err(format!("{what} is not an object")));
            }
            let folder = match text(p, "folder", &what)? {
                "" | "." => String::new(),
                f => norm(f, &what)?,
            };
            let opt_path = |key: &str| -> Result<Option<String>, ProjectError> {
                opt_text(p, key, &what)?.map(|s| norm(s, &what)).transpose()
            };
            let files_node = p
                .get("files")
                .and_then(JsonNode::as_array)
                .ok_or_else(|| err(format!("{what}: \"files\" must be a list")))?;
            let mut files = Vec::with_capacity(files_node.len());
            for f in files_node {
                let (path_, bytes) = match (f.as_str(), f.as_object()) {
                    (Some(s), _) => (s, None),
                    (_, Some(_)) => (text(f, "path", &what)?, opt_bytes(f, &what)?),
                    _ => {
                        return Err(err(format!(
                            "{what}: a file is a path or {{\"path\", \"bytes\"}}"
                        )));
                    }
                };
                files.push(ManifestFile {
                    path: norm(path_, &what)?,
                    bytes,
                });
            }
            let mut assets = Vec::new();
            if let Some(list) = p.get("assets") {
                let list = list
                    .as_array()
                    .ok_or_else(|| err(format!("{what}: \"assets\" must be a list")))?;
                for a in list {
                    if a.as_object().is_none() {
                        return Err(err(format!("{what}: an asset is an object")));
                    }
                    let kind = text(a, "kind", &what)?;
                    if !(1..=32).contains(&kind.len())
                        || !kind
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                    {
                        return Err(err(format!(
                            "{what}: asset kind {kind:?}: use a-z, 0-9 and -"
                        )));
                    }
                    assets.push(Asset {
                        path: norm(text(a, "path", &what)?, &what)?,
                        kind: kind.to_string(),
                        label: opt_text(a, "label", &what)?.map(str::to_string),
                        bytes: opt_bytes(a, &what)?,
                    });
                }
            }
            m.projects.push(ManifestProject {
                id: text(p, "id", &what)?.to_string(),
                label: opt_text(p, "label", &what)?.unwrap_or_default().to_string(),
                folder,
                project_file: Some(norm(text(p, "project_file", &what)?, &what)?),
                schematic_root: opt_path("schematic_root")?,
                board: opt_path("board")?,
                files,
                assets,
            });
        }
        Ok(m)
    }

    /// The rules both schemas share.
    fn check(&self, limits: &Limits) -> Result<(), ProjectError> {
        if self.projects.is_empty() {
            return Err(err("no projects"));
        }
        if self.projects.len() > MAX_PROJECTS {
            return Err(err(format!("more than {MAX_PROJECTS} projects")));
        }
        let mut ids = BTreeSet::new();
        let mut sizes: BTreeMap<&str, Option<u64>> = BTreeMap::new();
        for p in &self.projects {
            if !is_id(&p.id) {
                return Err(err(format!(
                    "project id {:?}: use 1-24 of a-z, 0-9 and -",
                    p.id
                )));
            }
            if !ids.insert(p.id.as_str()) {
                return Err(err(format!("project id {:?} occurs twice", p.id)));
            }
            let mut own = BTreeSet::new();
            for f in &p.files {
                if !own.insert(path::fold(&f.path)) {
                    return Err(err(format!("{}: {:?} is listed twice", p.id, f.path)));
                }
            }
            let listed = |x: &str| p.files.iter().any(|f| f.path == x);
            if let Some(pf) = &p.project_file {
                if classify(pf) != FileKind::Project {
                    return Err(err(format!(
                        "{}: project_file {pf:?} is not a .kicad_pro",
                        p.id
                    )));
                }
                if path::parent(pf) != p.folder {
                    return Err(err(format!(
                        "{}: project_file {pf:?} is not in folder {:?}",
                        p.id, p.folder
                    )));
                }
            }
            for (what, x) in [
                ("project_file", &p.project_file),
                ("schematic_root", &p.schematic_root),
                ("board", &p.board),
            ] {
                if let Some(x) = x
                    && !listed(x)
                {
                    return Err(err(format!(
                        "{}: {what} {x:?} is not in its file list",
                        p.id
                    )));
                }
            }
            for a in &p.assets {
                if own.contains(&path::fold(&a.path)) {
                    return Err(err(format!("{}: asset {:?} is also a file", p.id, a.path)));
                }
            }
            let all = p
                .files
                .iter()
                .map(|f| (f.path.as_str(), f.bytes))
                .chain(p.assets.iter().map(|a| (a.path.as_str(), a.bytes)));
            for (path_, bytes) in all {
                match sizes.get(path_) {
                    Some(Some(b)) if bytes.is_some_and(|x| x != *b) => {
                        return Err(err(format!("{path_:?} is listed with two sizes")));
                    }
                    Some(Some(_)) => {}
                    _ => {
                        sizes.insert(path_, bytes);
                    }
                }
            }
        }
        // Paths differing only in case across projects would collide in one folder.
        let mut folded: BTreeMap<String, &str> = BTreeMap::new();
        for p in sizes.keys() {
            if let Some(other) = folded.insert(path::fold(p), p) {
                return Err(err(format!("{p:?} and {other:?} differ only in case")));
            }
        }
        if sizes.len() > limits.max_files {
            return Err(ProjectError::TooManyFiles {
                limit: limits.max_files,
            });
        }
        let mut total = 0u64;
        for (p, b) in &sizes {
            let b = b.unwrap_or(0);
            if b > limits.max_file_bytes {
                return Err(ProjectError::FileTooLarge {
                    path: p.to_string(),
                    bytes: b,
                    limit: limits.max_file_bytes,
                });
            }
            total = total
                .checked_add(b)
                .ok_or_else(|| err("the declared sizes add up beyond 2^64 bytes"))?;
        }
        if total > limits.max_total_bytes {
            return Err(ProjectError::TotalTooLarge {
                bytes: total,
                limit: limits.max_total_bytes,
            });
        }
        Ok(())
    }

    /// Every file to fetch (project files and assets of all projects), once each, in path order.
    pub fn files(&self) -> Vec<&str> {
        let set: BTreeSet<&str> = self
            .projects
            .iter()
            .flat_map(|p| {
                p.files
                    .iter()
                    .map(|f| f.path.as_str())
                    .chain(p.assets.iter().map(|a| a.path.as_str()))
            })
            .collect();
        set.into_iter().collect()
    }

    /// The declared size of a file, when the manifest gives one.
    pub fn declared_bytes(&self, path: &str) -> Option<u64> {
        self.projects.iter().find_map(|p| {
            p.files
                .iter()
                .find(|f| f.path == path)
                .and_then(|f| f.bytes)
                .or_else(|| {
                    p.assets
                        .iter()
                        .find(|a| a.path == path)
                        .and_then(|a| a.bytes)
                })
        })
    }

    pub fn project(&self, id: &str) -> Option<&ManifestProject> {
        self.projects.iter().find(|p| p.id == id)
    }

    /// A schema-2 manifest for projects of a workspace: each `(id, label, project name)` gets the files
    /// [`crate::ProjectInfo::files`] finds, with their sizes.
    pub fn for_workspace(
        ws: &Workspace,
        info: &WorkspaceInfo,
        projects: &[(&str, &str, &str)],
    ) -> Result<Manifest, ProjectError> {
        let found = crate::discover::discover(ws);
        let mut out = Manifest {
            schema: 2,
            id: info.id.clone(),
            title: info.title.clone(),
            description: info.description.clone(),
            projects: Vec::new(),
        };
        for (id, label, name) in projects {
            let p = found.iter().find(|p| p.name == *name).ok_or_else(|| {
                ProjectError::UnknownProject {
                    name: name.to_string(),
                }
            })?;
            if p.project_file.is_none() {
                return Err(err(format!(
                    "project {name:?} has no .kicad_pro; schema 2 requires one"
                )));
            }
            out.projects.push(ManifestProject {
                id: id.to_string(),
                label: label.to_string(),
                folder: p.folder.clone(),
                project_file: p.project_file.clone(),
                schematic_root: p.root_schematic.clone(),
                board: p.board.clone(),
                files: p
                    .files(ws)
                    .into_iter()
                    .map(|f| ManifestFile {
                        path: f.to_string(),
                        bytes: ws.get(f).map(|b| b.len() as u64),
                    })
                    .collect(),
                assets: Vec::new(),
            });
        }
        if !is_id(&out.id) {
            return Err(err(format!("id {:?}: use 1-24 of a-z, 0-9 and -", out.id)));
        }
        // What this writes must read back.
        out.check(&Limits {
            max_files: usize::MAX,
            max_file_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            max_archive_bytes: u64::MAX,
            max_path_bytes: usize::MAX,
        })?;
        Ok(out)
    }

    /// The manifest as schema-2 JSON (two-space indentation, a final newline). Refused when the result would not
    /// read back as schema 2: a project without a `.kicad_pro` (every schema-1 manifest), an invalid id or path.
    /// Members this crate does not know were not kept by [`Manifest::parse`] and are not written.
    pub fn to_json(&self) -> Result<String, ProjectError> {
        if let Some(p) = self.projects.iter().find(|p| p.project_file.is_none()) {
            return Err(err(format!(
                "project {:?} has no project_file; schema 2 requires one",
                p.id
            )));
        }
        if !is_id(&self.id) {
            return Err(err(format!("id {:?}: use 1-24 of a-z, 0-9 and -", self.id)));
        }
        for p in &self.projects {
            for f in p
                .files
                .iter()
                .map(|f| &f.path)
                .chain(p.assets.iter().map(|a| &a.path))
                .chain(p.project_file.iter())
                .chain(p.schematic_root.iter())
                .chain(p.board.iter())
            {
                if normalize(f).ok().as_deref() != Some(f.as_str()) {
                    return Err(err(format!("{}: {f:?} is not a normalized path", p.id)));
                }
            }
        }
        self.check(&Limits {
            max_files: usize::MAX,
            max_file_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
            max_archive_bytes: u64::MAX,
            max_path_bytes: usize::MAX,
        })?;
        let s = |v: &str| JsonValue::str(v);
        let projects = self
            .projects
            .iter()
            .map(|p| {
                let mut m = vec![
                    ("id".to_string(), s(&p.id)),
                    ("label".to_string(), s(&p.label)),
                    ("folder".to_string(), s(&p.folder)),
                ];
                for (k, v) in [
                    ("project_file", &p.project_file),
                    ("schematic_root", &p.schematic_root),
                    ("board", &p.board),
                ] {
                    if let Some(v) = v {
                        m.push((k.to_string(), s(v)));
                    }
                }
                let file = |path_: &str, bytes: Option<u64>| match bytes {
                    Some(b) => JsonValue::Object(vec![
                        ("path".to_string(), s(path_)),
                        ("bytes".to_string(), JsonValue::Raw(b.to_string())),
                    ]),
                    None => s(path_),
                };
                m.push((
                    "files".to_string(),
                    JsonValue::Array(p.files.iter().map(|f| file(&f.path, f.bytes)).collect()),
                ));
                if !p.assets.is_empty() {
                    let assets = p
                        .assets
                        .iter()
                        .map(|a| {
                            let mut o = vec![
                                ("path".to_string(), s(&a.path)),
                                ("kind".to_string(), s(&a.kind)),
                            ];
                            if let Some(l) = &a.label {
                                o.push(("label".to_string(), s(l)));
                            }
                            if let Some(b) = a.bytes {
                                o.push(("bytes".to_string(), JsonValue::Raw(b.to_string())));
                            }
                            JsonValue::Object(o)
                        })
                        .collect();
                    m.push(("assets".to_string(), JsonValue::Array(assets)));
                }
                JsonValue::Object(m)
            })
            .collect();
        let doc = JsonValue::Object(vec![
            ("schema".to_string(), s(SCHEMA_V2)),
            ("id".to_string(), s(&self.id)),
            ("title".to_string(), s(&self.title)),
            ("description".to_string(), s(&self.description)),
            ("projects".to_string(), JsonValue::Array(projects)),
        ]);
        let mut out = doc.to_text().map_err(|e| err(e.message))?;
        out.push('\n');
        Ok(out)
    }
}

impl Workspace {
    /// The workspace of a manifest from the fetched files. Every listed file must be supplied, nothing else may
    /// be, and a file with a declared size must have it.
    pub fn from_manifest<P, B>(
        manifest: &Manifest,
        entries: impl IntoIterator<Item = (P, B)>,
        limits: &Limits,
    ) -> Result<Workspace, ProjectError>
    where
        P: AsRef<str>,
        B: Into<Vec<u8>>,
    {
        let wanted: BTreeSet<&str> = manifest.files().into_iter().collect();
        let mut ws = Workspace::new();
        for (p, b) in entries {
            let p = p.as_ref();
            let n = normalize(p).map_err(|e| ProjectError::path(p, e))?;
            if !wanted.contains(n.as_str()) {
                return Err(ProjectError::ManifestFileUnlisted { path: n });
            }
            let bytes: Vec<u8> = b.into();
            if let Some(d) = manifest.declared_bytes(&n)
                && d != bytes.len() as u64
            {
                return Err(err(format!(
                    "{n:?} has {} bytes; the manifest says {d}",
                    bytes.len()
                )));
            }
            ws.insert(&n, bytes, limits)?;
        }
        if let Some(missing) = wanted.iter().find(|p| !ws.contains(p)) {
            return Err(ProjectError::ManifestFileMissing {
                path: missing.to_string(),
            });
        }
        ws.info = Some(WorkspaceInfo {
            id: manifest.id.clone(),
            title: manifest.title.clone(),
            description: manifest.description.clone(),
        });
        Ok(ws)
    }
}
