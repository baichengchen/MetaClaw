//! What a file of a KiCad workspace is, from its path alone.

use crate::path::{extension, file_name, parent};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FileKind {
    /// `.kicad_pro` (JSON).
    Project,
    /// `.kicad_prl` (JSON, per-user view state).
    ProjectLocal,
    /// `.kicad_sch`.
    Schematic,
    /// `.kicad_pcb`.
    Board,
    /// `.kicad_sym`.
    SymbolLibrary,
    /// `.kicad_mod` inside a `.pretty` folder.
    Footprint,
    /// `.kicad_mod` outside a `.pretty` folder (KiCad will not find it through a library table).
    LooseFootprint,
    /// `sym-lib-table`.
    SymbolLibraryTable,
    /// `fp-lib-table`.
    FootprintLibraryTable,
    /// `.kicad_dru` custom design rules.
    DesignRules,
    /// `.kicad_wks` drawing sheet.
    DrawingSheet,
    /// A 3D component model (`.step`, `.stp`, `.wrl`, `.vrml`, `.glb`, `.gltf`, `.stl`, `.igs`, `.iges`).
    Model3d,
    /// Anything else (reports, images, netlists, scripts).
    Other,
}

impl FileKind {
    /// Every kind that is an s-expression document readable by `metaclaw_kicad`.
    pub fn is_sexpr(self) -> bool {
        matches!(
            self,
            FileKind::Schematic
                | FileKind::Board
                | FileKind::SymbolLibrary
                | FileKind::Footprint
                | FileKind::LooseFootprint
                | FileKind::SymbolLibraryTable
                | FileKind::FootprintLibraryTable
                | FileKind::DrawingSheet
        )
    }

    /// Text files (KiCad documents, JSON, rules); models and other files are kept as bytes.
    pub fn is_text(self) -> bool {
        !matches!(self, FileKind::Model3d | FileKind::Other)
    }

    pub fn name(self) -> &'static str {
        match self {
            FileKind::Project => "project",
            FileKind::ProjectLocal => "project-local",
            FileKind::Schematic => "schematic",
            FileKind::Board => "board",
            FileKind::SymbolLibrary => "symbol-library",
            FileKind::Footprint => "footprint",
            FileKind::LooseFootprint => "loose-footprint",
            FileKind::SymbolLibraryTable => "symbol-library-table",
            FileKind::FootprintLibraryTable => "footprint-library-table",
            FileKind::DesignRules => "design-rules",
            FileKind::DrawingSheet => "drawing-sheet",
            FileKind::Model3d => "model-3d",
            FileKind::Other => "other",
        }
    }
}

/// Classify a normalized path. Extensions compare without case (`X.KICAD_PCB` is a board); the table names are
/// exact, as KiCad looks them up.
pub fn classify(path: &str) -> FileKind {
    let name = file_name(path);
    if name == "sym-lib-table" {
        return FileKind::SymbolLibraryTable;
    }
    if name == "fp-lib-table" {
        return FileKind::FootprintLibraryTable;
    }
    let Some(ext) = extension(path) else {
        return FileKind::Other;
    };
    match ext.to_ascii_lowercase().as_str() {
        "kicad_pro" => FileKind::Project,
        "kicad_prl" => FileKind::ProjectLocal,
        "kicad_sch" => FileKind::Schematic,
        "kicad_pcb" => FileKind::Board,
        "kicad_sym" => FileKind::SymbolLibrary,
        "kicad_mod" => {
            if extension(parent(path)).is_some_and(|e| e.eq_ignore_ascii_case("pretty")) {
                FileKind::Footprint
            } else {
                FileKind::LooseFootprint
            }
        }
        "kicad_dru" => FileKind::DesignRules,
        "kicad_wks" => FileKind::DrawingSheet,
        "step" | "stp" | "wrl" | "vrml" | "glb" | "gltf" | "stl" | "igs" | "iges" => {
            FileKind::Model3d
        }
        _ => FileKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds() {
        assert_eq!(classify("a/x.kicad_pro"), FileKind::Project);
        assert_eq!(classify("a/X.KICAD_PCB"), FileKind::Board);
        assert_eq!(classify("lib/s.pretty/f.kicad_mod"), FileKind::Footprint);
        assert_eq!(classify("lib/f.kicad_mod"), FileKind::LooseFootprint);
        assert_eq!(classify("a/sym-lib-table"), FileKind::SymbolLibraryTable);
        assert_eq!(classify("a/fp-lib-table"), FileKind::FootprintLibraryTable);
        assert_eq!(classify("m/r.STEP"), FileKind::Model3d);
        assert_eq!(classify("a/readme"), FileKind::Other);
        assert_eq!(classify("a/x.pdf"), FileKind::Other);
    }
}
