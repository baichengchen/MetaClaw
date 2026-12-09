//! Lossless KiCad document core: the s-expression tree, undoable edit commands and the edit session shared by
//! the schematic, board and export crates.
//!
//! `parse` reads any KiCad s-expression file (`.kicad_sch`, `.kicad_pcb`, `.kicad_sym`, `.kicad_mod`,
//! `fp-lib-table`, `sym-lib-table`) and `Document::print` writes it back byte for byte. Edits keep every
//! untouched byte, lay new nodes out exactly as KiCad writes them, and return a `Change` whose revert restores
//! the exact original text. See README.md for the full contract.
#![forbid(unsafe_code)]

mod command;
mod doc;
mod edit;
mod error;
mod escape;
mod journal;
mod layout;
mod number;
mod plan;
mod points;
mod scan;

pub use command::{
    Composite, Documents, EditCommand, History, Recording, Session, Step, TreeCommand,
};
pub use doc::{Children, Document, NodeId, NodeKind, Sx, parse, parse_bytes};
pub use edit::{Change, Layout};
pub use error::{EditError, ParseError};
pub use escape::{decode_kicad_string, is_bare_symbol, quote_kicad_string};
pub use journal::{JournalEntry, JournalTrimmed, NetChanges, TopLevelEvent};
pub use layout::{LayoutState, layout_text, prettify, prettify_from};
pub use number::{BOARD_DECIMALS, SCHEMATIC_DECIMALS, format_kicad_number};
pub use points::{POINT_ARC, POINT_XY, PointList};
pub use scan::is_atom_token;
