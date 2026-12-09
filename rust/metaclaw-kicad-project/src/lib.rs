//! A KiCad project as a set of files: discovery of schematics, board, libraries and rules, zip import and export,
//! workspaces of several boards.
//!
//! Library code takes and returns bytes; the `std-fs` feature adds folder helpers for the command-line tool and
//! tests. See README.md for the public API.

pub mod archive;
pub mod discover;
pub mod error;
#[cfg(feature = "std-fs")]
pub mod fs;
pub mod json;
pub mod kind;
pub mod libtable;
pub mod manifest;
pub mod path;
pub mod project_file;
pub mod session;
pub mod workspace;

pub use archive::{ArchiveEntry, Compression, ZipOptions, ZipTime, list_zip, read_zip, write_zip};
pub use discover::{
    Library, ProjectInfo, RefKind, Reference, Resolution, SheetFile, Unreadable, discover,
};
pub use error::ProjectError;
pub use kind::{FileKind, classify};
pub use libtable::LibraryRow;
pub use manifest::{Asset, Manifest, ManifestFile, ManifestProject, SCHEMA_V1, SCHEMA_V2};
pub use project_file::{
    DesignRules, DiffPairDimension, NetClass, NetClassPattern, ProjectFile, ProjectSettings,
    ViaDimension,
};
pub use session::{
    ChangedFile, OpenOptions, changed_files, document_paths, open_project, save_session,
};
pub use workspace::{Limits, Workspace, WorkspaceInfo};

impl Workspace {
    /// The projects of the workspace (see [`discover::discover`]).
    pub fn projects(&self) -> Vec<ProjectInfo> {
        discover::discover(self)
    }

    /// The project with this name (the stem of its `.kicad_pro`).
    pub fn project(&self, name: &str) -> Result<ProjectInfo, ProjectError> {
        self.projects()
            .into_iter()
            .find(|p| p.name == name)
            .ok_or_else(|| ProjectError::UnknownProject {
                name: name.to_string(),
            })
    }

    /// The files of one project ([`ProjectInfo::files`]) as a zip archive.
    pub fn project_zip(
        &self,
        project: &ProjectInfo,
        options: &ZipOptions,
    ) -> Result<Vec<u8>, ProjectError> {
        self.zip_files(project.files(self), options)
    }

    /// The files of one project as `(path, bytes)` in path order.
    pub fn project_entries(&self, project: &ProjectInfo) -> Vec<(String, Vec<u8>)> {
        project
            .files(self)
            .into_iter()
            .map(|p| {
                (
                    p.to_string(),
                    self.get(p).expect("listed from the workspace").to_vec(),
                )
            })
            .collect()
    }

    /// The parsed `.kicad_pro` of a project.
    pub fn project_file(&self, project: &ProjectInfo) -> Result<Option<ProjectFile>, ProjectError> {
        match &project.project_file {
            Some(p) => {
                let bytes = self
                    .get(p)
                    .ok_or_else(|| ProjectError::UnknownFile { path: p.clone() })?;
                ProjectFile::parse(p, bytes).map(Some)
            }
            None => Ok(None),
        }
    }
}
