//! KiCad schematic model on the lossless tree: the typed document, the sheet hierarchy, a netlist equal to
//! KiCad's, geometry queries for an editor, drawing data for a view, and undoable edit commands. See
//! README.md for the contract.
#![forbid(unsafe_code)]

pub mod bus;
pub mod checks;
pub mod compare;
pub mod connect;
pub mod draw;
pub mod edit;
mod error;
pub mod geom;
pub mod model;
pub mod netlist;
pub mod place;
pub mod project;
pub mod query;
mod read;
pub mod uuid;

pub use compare::{Comparison, ReferenceNetlist, compare, read_kicad_netlist};
pub use connect::{Conn, SheetConnectivity, sheet_connectivity};
pub use draw::{SheetDrawing, draw_instance, draw_sheet};
pub use edit::{NewLabelKind, RefreshStats, SchCommand, SchEditor, SymbolFlag};
pub use error::SchError;
pub use geom::{IPt, Mirror, Pt, Rect, Transform};
pub use model::{ItemKind, ItemRef, Schematic};
pub use netlist::{Component, Net, NetNode, Netlist, Priority, build_netlist};
pub use project::{Project, SheetInstance};
pub use query::SheetQuery;
pub use uuid::{SeededUuids, UuidList, UuidSource};
