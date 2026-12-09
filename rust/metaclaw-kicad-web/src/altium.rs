//! Group 6 (feature `altium`, step W5): the Altium Designer project of one project of a file set.
//!
//! This module converts nothing. It hands the project's documents (current bytes, parsed) to the Altium crate's
//! one function `metaclaw_kicad_altium::adapter::export_altium_project` and zips the files it answers with the
//! project crate's zip writer at the caller's time. The adapter's notes and counts are passed on as data.
//!
//! The site runs it in a second, short-lived worker (WAVE2.md 1.2): lane P feeds that worker's file set with the
//! session worker's current Blobs, calls `exportAltium` there and closes it, so the export's transient memory and
//! a trap in the newest code never touch the editing session. The CLI twin `export-altium` runs the same code.
//!
//! Byte rule (tested natively in `tests/altium.rs` and in the site's `tests/kicad-doc-altium.test.ts`): for the
//! same documents and seed every file equals what the Altium crate's native exporter
//! (`examples/kicad_project_to_altium.rs`, no flags) writes; this module uses the same options
//! (`ExportOptions::default()` with `IdentifierSource::Seeded { seed }`) and the same project-relative paths.

use metaclaw_kicad::Document;
use metaclaw_kicad_altium::adapter::{
    self, ExportCounts, ExportOptions, ExportOutput, IdentifierSource, Note, ProjectDocuments,
};
use metaclaw_kicad_project::{ProjectInfo, ZipOptions, ZipTime};
use serde::{Deserialize, Serialize};

use crate::error::{ApiError, ErrorKind};
use crate::project::ZipTimeWire;

/// `ExportAltiumOptions` of the page (`lib/kicad-doc/types/export.ts`).
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AltiumOptionsWire {
    /// `ProjectSummary.name`.
    pub project: String,
    pub time: ZipTimeWire,
    /// Seed of the writer's identifiers (Altium UNIQUEIDs): the same seed and input give the same bytes. The page
    /// sends a whole number up to 2^53 - 1.
    pub id_seed: u64,
}

/// One file of the archive: its path inside the zip and its size.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AltiumFileRow {
    pub path: String,
    pub bytes: u64,
}

/// `ExportCounts` of the adapter, as the page reads them (`AltiumExportCounts` of `types/export.ts`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AltiumCounts {
    pub sheets: usize,
    pub schematic_components: usize,
    pub board_components: usize,
    pub nets: usize,
    pub linked: usize,
    pub unlinked: usize,
}

impl From<&ExportCounts> for AltiumCounts {
    fn from(c: &ExportCounts) -> Self {
        AltiumCounts {
            sheets: c.sheets,
            schematic_components: c.schematic_components,
            board_components: c.board_components,
            nets: c.nets,
            linked: c.linked,
            unlinked: c.unlinked,
        }
    }
}

/// What crosses the boundary beside the archive (JSON): the files it holds, the notes (`code`, `item`, `text`,
/// the adapter's words unchanged) and the counts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct AltiumSummary {
    pub files: Vec<AltiumFileRow>,
    pub notes: Vec<Note>,
    pub counts: AltiumCounts,
}

/// The archive and its summary.
#[derive(Clone, Debug)]
pub struct AltiumExport {
    pub zip: Vec<u8>,
    pub summary: AltiumSummary,
}

/// The adapter's options for a seed: its defaults (the coordinator's global-label rule, KiCad's font size, the
/// writer's board options), as the native exporter uses them without flags.
pub fn export_options(seed: u64) -> ExportOptions {
    ExportOptions {
        ids: IdentifierSource::Seeded { seed },
        ..Default::default()
    }
}

fn export_error(e: impl std::fmt::Display) -> ApiError {
    ApiError::new(ErrorKind::Export, e.to_string())
}

/// The Altium files of `info`'s project from the documents' current bytes (`current(path)` gives them by
/// workspace path). Paths handed to the adapter are relative to the project's folder, as the native exporter
/// gives them.
pub fn export_files(
    info: &ProjectInfo,
    current: impl Fn(&str) -> Result<Vec<u8>, ApiError>,
    seed: u64,
) -> Result<ExportOutput, ApiError> {
    let prefix = format!("{}/", info.folder);
    let relative = |p: &str| -> String {
        if info.folder.is_empty() {
            p.to_string()
        } else {
            p.strip_prefix(&prefix).unwrap_or(p).to_string()
        }
    };
    let parse = |p: &str| -> Result<Document, ApiError> {
        let bytes = current(p)?;
        metaclaw_kicad::parse_bytes(&bytes).map_err(|e| ApiError::parse(p, &e))
    };
    let mut sheet_docs: Vec<(String, Document)> = Vec::new();
    for p in info.schematics() {
        sheet_docs.push((relative(p), parse(p)?));
    }
    let board = match info.board.as_deref() {
        Some(p) => Some(parse(p)?),
        None => None,
    };
    let project_text = match info.project_file.as_deref() {
        Some(p) => Some(String::from_utf8(current(p)?).map_err(|_| {
            ApiError::new(ErrorKind::Export, format!("{p} is not UTF-8 text")).with_path(p)
        })?),
        None => None,
    };
    let sheets: Vec<(&str, &Document)> = sheet_docs.iter().map(|(p, d)| (p.as_str(), d)).collect();
    let root = info.root_schematic.as_deref().map(relative);
    let docs = ProjectDocuments {
        name: &info.name,
        project_file: project_text.as_deref(),
        root_schematic: root.as_deref(),
        sheets: &sheets,
        board: board.as_ref(),
    };
    adapter::export_altium_project(&docs, &export_options(seed)).map_err(export_error)
}

/// The files of `out` as one zip (the project crate's writer, every entry at `time`) with its summary.
pub fn zip_export(out: &ExportOutput, time: ZipTime) -> Result<AltiumExport, ApiError> {
    let zip = metaclaw_kicad_project::write_zip(
        out.files.iter().map(|(p, b)| (p.as_str(), b.as_slice())),
        &ZipOptions::new(time),
    )
    .map_err(|e| ApiError::project(&e, ErrorKind::Export))?;
    Ok(AltiumExport {
        zip,
        summary: AltiumSummary {
            files: out
                .files
                .iter()
                .map(|(path, b)| AltiumFileRow {
                    path: path.clone(),
                    bytes: b.len() as u64,
                })
                .collect(),
            notes: out.notes.clone(),
            counts: AltiumCounts::from(&out.counts),
        },
    })
}
