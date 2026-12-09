//! Group 4 (feature `sch`) wasm-bindgen methods: the schematic of a `KicadProject`. Every answer is JSON (a
//! drawing is the one stated JSON exception of WAVE2.md 1.2: bounded by one sheet); the netlist leaves as bytes
//! that the worker turns into a `Blob`. Items are `SchItem` JSON objects. Conventions as `wasm.rs`.

use wasm_bindgen::prelude::*;

use crate::error::{ApiError, ErrorKind};
use crate::sch::SchItem;
use crate::wasm::{json, thrown};
use crate::wasm_project::KicadProject;
use crate::wire::CrossProbe;

fn bad(message: String) -> String {
    ApiError::new(ErrorKind::BadCommand, message).to_json()
}

fn item(item_json: &str) -> Result<SchItem, String> {
    serde_json::from_str(item_json).map_err(|e| bad(format!("item: {e}")))
}

#[wasm_bindgen]
impl KicadProject {
    /// `SheetNode[]` JSON.
    pub fn sch_tree(&self) -> Result<String, String> {
        json(&thrown(self.inner.sch_tree())?)
    }

    /// `SheetDrawing & { revision, file }` JSON of one instance.
    pub fn sch_drawing(&self, sheet: &str) -> Result<String, String> {
        json(&thrown(self.inner.sch_drawing(sheet))?)
    }

    /// `SchHit[]` JSON.
    pub fn sch_hit(&self, sheet: &str, x: f64, y: f64, tol: f64) -> Result<String, String> {
        json(&thrown(self.inner.sch_hit(sheet, x, y, tol))?)
    }

    /// `SchItem[]` JSON.
    pub fn sch_rect(
        &self,
        sheet: &str,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        touching: bool,
    ) -> Result<String, String> {
        json(&thrown(
            self.inner.sch_rect(sheet, x0, y0, x1, y1, touching),
        )?)
    }

    /// `items_json` is a `SchItem[]`; `SchAttached` JSON.
    pub fn sch_attached(
        &self,
        sheet: &str,
        items_json: &str,
        stretch: bool,
    ) -> Result<String, String> {
        let items: Vec<SchItem> =
            serde_json::from_str(items_json).map_err(|e| bad(format!("items: {e}")))?;
        json(&thrown(self.inner.sch_attached(sheet, &items, stretch))?)
    }

    /// `PropertySheet` JSON.
    pub fn sch_properties(&self, sheet: &str, item_json: &str) -> Result<String, String> {
        let it = item(item_json)?;
        json(&thrown(self.inner.sch_properties(sheet, &it))?)
    }

    /// `NetRow[]` JSON.
    pub fn sch_nets(&self) -> Result<String, String> {
        json(&thrown(self.inner.sch_nets())?)
    }

    /// `{ sheet, item }[]` JSON.
    pub fn sch_net(&self, name: &str) -> Result<String, String> {
        json(&thrown(self.inner.sch_net(name))?)
    }

    /// `FindRow[]` JSON.
    pub fn sch_find(&self, query: &str) -> Result<String, String> {
        json(&thrown(self.inner.sch_find(query))?)
    }

    /// `SchSymbolRow[]` JSON.
    pub fn sch_symbols(&self) -> Result<String, String> {
        json(&thrown(self.inner.sch_symbols())?)
    }

    /// The KiCad netlist text as UTF-8 bytes (the worker makes the `Blob`).
    pub fn sch_netlist(&self) -> Result<Vec<u8>, String> {
        Ok(thrown(self.inner.sch_netlist(None, None))?.into_bytes())
    }

    /// `probe_json` is a `CrossProbe`; `{ sheet, item }` JSON or `null`.
    pub fn sch_locate(&self, probe_json: &str) -> Result<String, String> {
        let probe: CrossProbe =
            serde_json::from_str(probe_json).map_err(|e| bad(format!("probe: {e}")))?;
        json(&thrown(self.inner.sch_locate(&probe))?)
    }

    /// `CrossProbe` JSON or `null`.
    pub fn sch_probe_of(&self, sheet: &str, item_json: &str) -> Result<String, String> {
        let it = item(item_json)?;
        json(&thrown(self.inner.sch_probe_of(sheet, &it))?)
    }
}
