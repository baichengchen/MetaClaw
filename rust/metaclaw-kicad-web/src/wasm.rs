//! wasm-bindgen classes. Conventions (README.md, "Boundary conventions"):
//! - a fallible method returns `Result<T, String>`; the `String` is `ApiError` as JSON and is thrown as a
//!   JavaScript string, so the worker tells a refusal (a string) from a trap (a `WebAssembly.RuntimeError`);
//! - small structured results are JSON strings; bytes are `Uint8Array`; numbers are `Float64Array` /
//!   `Uint32Array` (one copy out of linear memory, never JSON);
//! - every class instance is a handle that the worker frees with `.free()`.

use metaclaw_kicad::PointList;
use serde::Serialize;
use wasm_bindgen::prelude::*;

use crate::error::{ApiError, ErrorKind};
use crate::workspace::Workspace;

pub(crate) fn json<T: Serialize>(value: &T) -> Result<String, String> {
    serde_json::to_string(value)
        .map_err(|e| ApiError::new(ErrorKind::Panic, format!("serialising: {e}")).to_json())
}

pub(crate) fn thrown<T>(r: Result<T, ApiError>) -> Result<T, String> {
    r.map_err(|e| e.to_json())
}

#[wasm_bindgen(start)]
fn start() {
    crate::panic::install_panic_hook();
}

/// `{"name","version","api_version","crates"}` as JSON.
#[wasm_bindgen]
pub fn module_info() -> String {
    serde_json::to_string(&crate::module_info()).unwrap_or_default()
}

/// The message of the last panic (and clears it). After a `WebAssembly.RuntimeError` the worker reads this
/// to report what panicked.
#[wasm_bindgen]
pub fn take_last_panic() -> Option<String> {
    crate::panic::take_last_panic()
}

/// The decoded points of one `(pts ...)` list. Each `take_*` moves its buffer out once (a second call gives
/// an empty array).
#[wasm_bindgen]
pub struct KicadPoints {
    inner: PointList,
}

#[wasm_bindgen]
impl KicadPoints {
    /// Number of entries (xy and arc).
    #[wasm_bindgen(getter)]
    pub fn count(&self) -> u32 {
        self.inner.count() as u32
    }

    /// Number of arc entries; 0 means `coords` is x0 y0 x1 y1 ...
    #[wasm_bindgen(getter)]
    pub fn arcs(&self) -> u32 {
        self.inner.arcs as u32
    }

    /// x y pairs in millimetres: 2 numbers per xy entry, 6 per arc (start, mid, end).
    pub fn take_coords(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.inner.coords)
    }

    /// Entry kinds: 0 = xy, 1 = arc.
    pub fn take_kinds(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.inner.kinds)
    }

    /// Where each entry starts in `coords`.
    pub fn take_offsets(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.inner.offsets)
    }
}

/// Open documents and their history. One instance per open project; free it with `.free()`.
#[wasm_bindgen]
pub struct KicadWorkspace {
    inner: Workspace,
}

impl Default for KicadWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl KicadWorkspace {
    #[wasm_bindgen(constructor)]
    pub fn new() -> KicadWorkspace {
        KicadWorkspace {
            inner: Workspace::new(),
        }
    }

    /// Parse and open; returns `DocumentInfo` JSON.
    pub fn add_document(&mut self, path: &str, bytes: &[u8]) -> Result<String, String> {
        let info = thrown(self.inner.guard(|w| w.add_document(path, bytes)))?;
        json(&info)
    }

    pub fn remove_document(&mut self, path: &str) -> Result<(), String> {
        thrown(self.inner.guard(|w| w.remove_document(path)))
    }

    /// `DocumentInfo[]` JSON in the order added.
    pub fn documents(&mut self) -> Result<String, String> {
        let list = thrown(self.inner.guard(|w| Ok(w.documents())))?;
        json(&list)
    }

    pub fn serialize(&mut self, path: &str) -> Result<Vec<u8>, String> {
        thrown(self.inner.guard(|w| w.serialize(path)))
    }

    pub fn mark_saved(&mut self, path: &str) -> Result<(), String> {
        thrown(self.inner.guard(|w| w.mark_saved(path)))
    }

    /// `Stats` JSON.
    pub fn stats(&mut self, path: &str) -> Result<String, String> {
        let s = thrown(self.inner.guard(|w| w.stats(path)))?;
        json(&s)
    }

    /// `NodeInfo` JSON for the node at `node_path`.
    pub fn node(&mut self, path: &str, node_path: &[u32]) -> Result<String, String> {
        let n = thrown(self.inner.guard(|w| w.node(path, node_path)))?;
        json(&n)
    }

    pub fn node_text(&mut self, path: &str, node_path: &[u32]) -> Result<String, String> {
        thrown(self.inner.guard(|w| w.node_text(path, node_path)))
    }

    pub fn child_indices(
        &mut self,
        path: &str,
        node_path: &[u32],
        head: &str,
    ) -> Result<Vec<u32>, String> {
        thrown(self.inner.guard(|w| w.child_indices(path, node_path, head)))
    }

    pub fn read_points(&mut self, path: &str, node_path: &[u32]) -> Result<KicadPoints, String> {
        let inner = thrown(self.inner.guard(|w| w.read_points(path, node_path)))?;
        Ok(KicadPoints { inner })
    }

    /// Run a `CommandSpec` given as JSON; returns `StepInfo` JSON.
    pub fn execute(&mut self, command_json: &str) -> Result<String, String> {
        let s = thrown(self.inner.guard(|w| w.execute_json(command_json)))?;
        json(&s)
    }

    pub fn undo(&mut self) -> Result<String, String> {
        let s = thrown(self.inner.guard(|w| w.undo()))?;
        json(&s)
    }

    pub fn redo(&mut self) -> Result<String, String> {
        let s = thrown(self.inner.guard(|w| w.redo()))?;
        json(&s)
    }

    /// `HistoryState` JSON.
    pub fn history(&mut self) -> Result<String, String> {
        let h = thrown(self.inner.guard(|w| Ok(w.history())))?;
        json(&h)
    }

    /// Panic on purpose inside the guard (tests of the panic route).
    pub fn probe_panic(&mut self, message: &str) -> Result<(), String> {
        thrown(self.inner.probe_panic(message))
    }
}
