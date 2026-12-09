//! Schematic edit commands: each `SchCommand` becomes one undoable `EditCommand` of `metaclaw-kicad`, and
//! `SchEditor` keeps the project's models equal to the documents through apply, undo and redo by reading the
//! documents' change journals.

pub mod command;
mod editor;
mod plan;
pub mod text;

pub use command::{NewLabelKind, SchCommand, SymbolFlag};
pub use editor::{RefreshStats, SchEditor};
