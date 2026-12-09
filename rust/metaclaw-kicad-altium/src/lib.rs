//! Altium Designer project writer of RFIC Studio: `.PrjPcb`, ASCII `.SchDoc` (CRLF) and PCB ASCII `.PcbDoc` (LF),
//! from a plain-data model in Altium's own terms, plus the conversion from plain KiCad board / schematic data.
//!
//! The library does no file or process I/O (bytes and strings in and out) and builds for
//! `wasm32-unknown-unknown`. Ground truth for every record form: `scripts/altium_verify/FORMAT_NOTES.md`.
//!
//! Layers:
//! - Altium side: [`pcb`] / [`sch`] / [`project`] models, writers [`write_pcb_ascii`], [`write_sch_ascii`],
//!   [`write_prjpcb`], [`write_project`].
//! - KiCad side: [`kicad_board`] ([`KicadBoard`] -> [`pcb::Board`]) and [`kicad_sch`] ([`KicadSchematic`] -> sheets).
//! - Feature `kicad-model`: `adapter` fills those inputs from the KiCad document crates and offers the one export
//!   function callers use (`adapter::export_altium_project`).
#![forbid(unsafe_code)]

#[cfg(feature = "kicad-model")]
pub mod adapter;
pub mod common;
pub mod geom;
pub mod kicad_board;
pub mod kicad_sch;
pub mod pcb;
pub mod pcb_write;
pub mod project;
pub mod records;
pub mod sch;
pub mod sch_write;
pub mod units;

pub use common::{IdSource, ListIds, Output, SeededIds, Warning, WriteError};
pub use kicad_board::{
    BoardConversion, BoardOptions, KicadBoard, convert_board, drop_unconnected_single_pad_nets,
    unconnected_single_pad_nets,
};
pub use kicad_sch::{KicadSchematic, SchematicConversion, SchematicOptions, convert_schematic};
pub use pcb_write::write_pcb_ascii;
pub use project::{
    Project, ProjectOutput, ProjectSettings, align_component_kinds, assign_unique_ids,
    copy_component_parameters, write_prjpcb, write_project,
};
pub use sch_write::write_sch_ascii;

/// KiCad board JSON (schema `metaclaw.kicad_board/1`) -> Altium board model.
pub fn kicad_board_from_json(json: &str) -> Result<KicadBoard, WriteError> {
    serde_json::from_str(json).map_err(|e| WriteError::new("KiCad board JSON", e.to_string()))
}
