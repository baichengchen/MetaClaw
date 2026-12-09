//! Group 2 (feature `project`) wasm-bindgen classes: the file set and the project session. Bytes cross as
//! `Uint8Array` here; the worker turns them into and out of `Blob` handles (`lib/kicad-doc/host.ts`), so the
//! page never holds them. Conventions as `wasm.rs`.

use wasm_bindgen::prelude::*;

use crate::error::{ApiError, ErrorKind};
use crate::project::{FileSet, ProjectSession, StepReply, ZipTimeWire};
use crate::wasm::{json, thrown};

/// Several files out of one call (`import_zip`, `changed_files`): `rows()`, then `take(i)` moves the bytes of
/// row `i` out (a second take gives an empty array). The worker frees it right after.
#[wasm_bindgen]
pub struct KicadFileBatch {
    rows: String,
    bytes: Vec<Vec<u8>>,
}

#[wasm_bindgen]
impl KicadFileBatch {
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> u32 {
        self.bytes.len() as u32
    }

    /// JSON: `FileRow[]` for `import_zip`, `{ path }[]` for `changed_files`, in the order of `take`.
    pub fn rows(&self) -> String {
        self.rows.clone()
    }

    pub fn take(&mut self, index: u32) -> Vec<u8> {
        self.bytes
            .get_mut(index as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }
}

/// The file set of one workspace (`metaclaw_kicad_project::Workspace` with the site's limits).
#[wasm_bindgen]
pub struct KicadFiles {
    pub(crate) inner: FileSet,
}

impl Default for KicadFiles {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl KicadFiles {
    #[wasm_bindgen(constructor)]
    pub fn new() -> KicadFiles {
        KicadFiles {
            inner: FileSet::new(),
        }
    }

    /// `ManifestPlan` JSON.
    pub fn manifest_plan(&self, bytes: &[u8]) -> Result<String, String> {
        json(&thrown(self.inner.manifest_plan(bytes))?)
    }

    /// `FileRow` JSON.
    pub fn put(&self, path: &str, bytes: Vec<u8>) -> Result<String, String> {
        json(&thrown(self.inner.put(path, bytes))?)
    }

    pub fn import_zip(&self, zip: &[u8]) -> Result<KicadFileBatch, String> {
        let entries = thrown(self.inner.import_zip(zip))?;
        let rows: Vec<_> = entries.iter().map(|(r, _)| r.clone()).collect();
        Ok(KicadFileBatch {
            rows: json(&rows)?,
            bytes: entries.into_iter().map(|(_, b)| b).collect(),
        })
    }

    /// `FileRow[]` JSON.
    pub fn rows(&self) -> Result<String, String> {
        json(&thrown(self.inner.rows())?)
    }

    /// Current bytes of one file (the open document's when a project has it open).
    pub fn current(&self, path: &str) -> Result<Vec<u8>, String> {
        thrown(self.inner.current_bytes(path))
    }

    /// `ProjectSummary[]` JSON.
    pub fn projects(&self) -> Result<String, String> {
        json(&thrown(self.inner.projects())?)
    }

    pub fn open_project(&self, name: &str, board: bool) -> Result<KicadProject, String> {
        let inner = thrown(self.inner.open_project(name, board))?;
        Ok(KicadProject {
            inner,
            #[cfg(feature = "pcb")]
            last_part: Default::default(),
        })
    }

    /// `time_json` is a `ZipTime` object.
    pub fn export_zip(
        &self,
        project: &str,
        lean: bool,
        time_json: &str,
    ) -> Result<Vec<u8>, String> {
        let time: ZipTimeWire = serde_json::from_str(time_json)
            .map_err(|e| ApiError::new(ErrorKind::BadCommand, format!("time: {e}")).to_json())?;
        thrown(self.inner.export_zip(project, lean, time.into()))
    }

    /// Panic on purpose inside the guard (tests of the panic route).
    pub fn probe_panic(&self, message: &str) -> Result<(), String> {
        thrown(self.inner.probe_panic(message))
    }
}

/// One open KiCad project: one session and one history.
#[wasm_bindgen]
pub struct KicadProject {
    pub(crate) inner: ProjectSession,
    /// The board part of the last step reply (feature `pcb`), until `take_step_part` (`wasm_board.rs`).
    #[cfg(feature = "pcb")]
    pub(crate) last_part: std::cell::RefCell<Option<crate::board_edit::BoardStepPart>>,
}

impl KicadProject {
    /// The reply as JSON; its board part waits for `take_step_part`.
    #[cfg_attr(not(feature = "pcb"), allow(unused_mut))]
    fn answer(&self, reply: Result<StepReply, ApiError>) -> Result<String, String> {
        #[cfg(feature = "pcb")]
        self.last_part.borrow_mut().take();
        let mut reply = thrown(reply)?;
        #[cfg(feature = "pcb")]
        {
            *self.last_part.borrow_mut() = reply.board.take();
        }
        json(&reply)
    }
}

#[wasm_bindgen]
impl KicadProject {
    #[wasm_bindgen(getter)]
    pub fn revision(&self) -> u32 {
        self.inner.revision()
    }

    /// `ProjectOpenInfo` JSON.
    pub fn info(&self) -> Result<String, String> {
        json(&thrown(self.inner.info())?)
    }

    /// `StepRequest` JSON in, `StepReply` JSON out.
    pub fn step(&self, request_json: &str) -> Result<String, String> {
        self.answer(self.inner.step_json(request_json))
    }

    /// Uuids for the schematic commands of the next step (step W4; a JSON string array drawn by the worker from
    /// `crypto.getRandomValues`) and the two halves of the seed of the sequence used after them.
    pub fn supply_uuids(&self, uuids_json: &str, seed_lo: u32, seed_hi: u32) -> Result<(), String> {
        let uuids: Vec<String> = serde_json::from_str(uuids_json)
            .map_err(|e| ApiError::new(ErrorKind::BadCommand, format!("uuids: {e}")).to_json())?;
        thrown(
            self.inner
                .supply_uuids(uuids, (u64::from(seed_hi) << 32) | u64::from(seed_lo)),
        )
    }

    /// `HistoryState` JSON (`groupOpen: true`).
    pub fn begin_group(&self, label: &str) -> Result<String, String> {
        json(&thrown(self.inner.begin_group(label))?)
    }

    /// `StepReply` JSON.
    pub fn end_group(&self) -> Result<String, String> {
        self.answer(self.inner.end_group())
    }

    /// `StepReply` JSON.
    pub fn cancel_group(&self) -> Result<String, String> {
        self.answer(self.inner.cancel_group())
    }

    /// `HistoryState` JSON.
    pub fn history(&self) -> Result<String, String> {
        json(&thrown(self.inner.history())?)
    }

    pub fn changed_files(&self) -> Result<KicadFileBatch, String> {
        let changed = thrown(self.inner.changed_files())?;
        let rows: Vec<_> = changed
            .iter()
            .map(|(p, _)| serde_json::json!({ "path": p }))
            .collect();
        Ok(KicadFileBatch {
            rows: json(&rows)?,
            bytes: changed.into_iter().map(|(_, b)| b).collect(),
        })
    }

    /// `paths_json` is a string array.
    pub fn mark_saved(&self, paths_json: &str, revision: u32) -> Result<(), String> {
        let paths: Vec<String> = serde_json::from_str(paths_json)
            .map_err(|e| ApiError::new(ErrorKind::BadCommand, format!("paths: {e}")).to_json())?;
        thrown(self.inner.mark_saved(&paths, revision))
    }

    /// `ProjectSettings` JSON.
    pub fn rules(&self) -> Result<String, String> {
        json(&thrown(self.inner.rules())?)
    }
}
