//! Browser (WebAssembly) and command-line front of the KiCad document crates.
//!
//! `Workspace` (native Rust, tested natively) holds the open documents and the history; on `wasm32` the
//! `KicadWorkspace` class in `wasm.rs` wraps it for the site's Web Worker. With the `project` feature,
//! `project::FileSet` and `project::ProjectSession` (wasm classes `KicadFiles`, `KicadProject` in
//! `wasm_project.rs`) hold a workspace's files and one session per KiCad project. With `pcb`, `board::BoardModel`
//! (methods `KicadProject.board_*` in `wasm_board.rs`) is the board of a session, and `props.rs` its property
//! sheets. With `sch`, `sch::SchModel` (methods `KicadProject.sch_*` in `wasm_sch.rs`) is its schematic. With
//! `altium`, `altium.rs` (method `KicadFiles.export_altium` in `wasm_altium.rs`) hands a project's documents to
//! the Altium crate's one export function and zips its files. The boundary conventions every
//! later API must follow are in README.md ("Boundary conventions").
#![forbid(unsafe_code)]

#[cfg(feature = "altium")]
pub mod altium;
#[cfg(feature = "pcb")]
pub mod board;
#[cfg(feature = "pcb")]
pub mod board_edit;
pub mod command;
pub mod error;
pub mod panic;
#[cfg(feature = "project")]
pub mod project;
#[cfg(feature = "pcb")]
pub mod props;
#[cfg(feature = "sch")]
pub mod sch;
#[cfg(feature = "sch")]
pub mod sch_edit;
#[cfg(feature = "project")]
pub mod wire;
pub mod workspace;

#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(all(target_arch = "wasm32", feature = "altium"))]
mod wasm_altium;
#[cfg(all(target_arch = "wasm32", feature = "pcb"))]
mod wasm_board;
#[cfg(all(target_arch = "wasm32", feature = "project"))]
mod wasm_project;
#[cfg(all(target_arch = "wasm32", feature = "sch"))]
mod wasm_sch;

pub use command::CommandSpec;
pub use error::{ApiError, ErrorKind};
pub use panic::{install_panic_hook, take_last_panic};
pub use workspace::{
    DocumentInfo, HistoryState, NodeInfo, RoundtripReport, Stats, StepInfo, Workspace, roundtrip,
    stats_of,
};

/// Version of the boundary. The site's wrapper refuses a module whose `api_version` it does not know.
/// 6 = group 6, the Altium export (step W5: `KicadFiles.export_altium`, feature `altium`); groups 5 (commands:
/// board commands in `step`, the board part of step replies through `take_step_part`, `board_ratsnest`,
/// `board_ratsnest_of`, schematic commands), 4 (schematic read), 3 (board read), 2 (files and project session)
/// and the tree-level API of version 1 are unchanged inside it. A module built without a feature reports 6 as
/// well and lacks that feature's classes or methods (the wrapper then answers `unavailable`).
pub const API_VERSION: u32 = 6;

/// What `module_info` reports: crate version, boundary version and the crates compiled in.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ModuleInfo {
    pub name: &'static str,
    pub version: &'static str,
    pub api_version: u32,
    pub crates: Vec<&'static str>,
}

pub fn module_info() -> ModuleInfo {
    ModuleInfo {
        name: env!("CARGO_PKG_NAME"),
        version: env!("CARGO_PKG_VERSION"),
        api_version: API_VERSION,
        crates: compiled_crates(),
    }
}

/// The path crates compiled in, sorted by name as `BUILD.json` lists them: the core, this crate and one model
/// crate per enabled feature (a test holds it equal to the features; the site's test holds it equal to
/// `BUILD.json`).
pub fn compiled_crates() -> Vec<&'static str> {
    let mut crates = vec!["metaclaw-kicad", "metaclaw-kicad-web"];
    if cfg!(feature = "project") {
        crates.push("metaclaw-kicad-project");
    }
    if cfg!(feature = "pcb") {
        crates.push("metaclaw-kicad-pcb");
    }
    if cfg!(feature = "sch") {
        crates.push("metaclaw-kicad-sch");
    }
    if cfg!(feature = "altium") {
        crates.push("metaclaw-kicad-altium");
    }
    if cfg!(feature = "parts3d") {
        crates.push("metaclaw-kicad-parts3d");
    }
    crates.sort_unstable();
    crates
}
