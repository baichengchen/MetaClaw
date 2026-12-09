//! Group 6 (feature `altium`, step W5) wasm-bindgen method: `KicadFiles.export_altium`. The archive leaves as
//! bytes through a carrier that the worker turns into a `Blob` and frees at once; the summary is JSON.
//! Conventions as `wasm.rs`.

use wasm_bindgen::prelude::*;

use crate::altium::AltiumOptionsWire;
use crate::error::{ApiError, ErrorKind};
use crate::wasm::{json, thrown};
use crate::wasm_project::KicadFiles;

/// The result of one Altium export: `meta()` is `{ files, notes, counts }` JSON, `take_zip()` moves the archive
/// out once (a second take gives an empty array).
#[wasm_bindgen]
pub struct KicadAltiumExport {
    meta: String,
    zip: Vec<u8>,
}

#[wasm_bindgen]
impl KicadAltiumExport {
    pub fn meta(&self) -> String {
        self.meta.clone()
    }

    pub fn take_zip(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.zip)
    }
}

#[wasm_bindgen]
impl KicadFiles {
    /// `options_json` is `ExportAltiumOptions` (`{ project, time, idSeed }`).
    pub fn export_altium(&self, options_json: &str) -> Result<KicadAltiumExport, String> {
        let options: AltiumOptionsWire = serde_json::from_str(options_json).map_err(|e| {
            ApiError::new(ErrorKind::BadCommand, format!("Altium export options: {e}")).to_json()
        })?;
        let made = thrown(self.inner.export_altium(&options))?;
        Ok(KicadAltiumExport {
            meta: json(&made.summary)?,
            zip: made.zip,
        })
    }
}
