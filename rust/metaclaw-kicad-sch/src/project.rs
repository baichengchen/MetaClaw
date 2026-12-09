//! The sheet hierarchy of a schematic project: every place a sheet file is used, with its uuid path, page and
//! the references its symbols take there. Built from (path, document) pairs; no file I/O.

use std::collections::{BTreeMap, HashMap};

use metaclaw_kicad::Document;
use serde::Serialize;

use crate::error::SchError;
use crate::model::{Schematic, Symbol};

/// More sheet instances than this refuses the project (a hierarchy that big is a loop in disguise).
pub const MAX_INSTANCES: usize = 20_000;

/// One place a sheet file is used in the hierarchy.
#[derive(Clone, Debug, Serialize)]
pub struct SheetInstance {
    /// `/rootUuid` for the root, `/rootUuid/sheetUuid/..` below it: the key of symbol `instances`.
    pub path: String,
    /// Project-relative file, forward slashes.
    pub file: String,
    /// The sheet symbol's name; the root takes its file stem.
    pub name: String,
    /// KiCad's human-readable path: `/` for the root, `/A/B/` below it (net names start with it).
    pub human_path: String,
    pub page: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// Index of the sheet symbol in the parent's file.
    pub sheet_symbol: Option<usize>,
    /// Number of sheets on the path (the root is 1), as KiCad counts it.
    pub depth: usize,
}

/// A loaded hierarchical schematic.
#[derive(Clone, Debug)]
pub struct Project {
    pub root_file: String,
    pub root_uuid: String,
    /// Each file read once, however many instances use it.
    pub files: BTreeMap<String, Schematic>,
    /// Every instance, parents before children, depth first in file order.
    pub instances: Vec<SheetInstance>,
    path_index: HashMap<String, usize>,
}

/// Normalise a project-relative path: forward slashes, no `.` segments; `None` when it leaves the project.
pub fn normalize_path(path: &str) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split(['/', '\\']) {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

/// The file a sheet symbol names, resolved against the file that holds it (KiCad resolves sheet files
/// relative to the directory of the sheet that uses them).
pub fn resolve_sheet_file(parent_file: &str, sheet_file: &str) -> Option<String> {
    let s = sheet_file.replace('\\', "/");
    if s.starts_with('/') || s.get(1..2) == Some(":") {
        return None;
    }
    let dir = match parent_file.rfind('/') {
        Some(i) => &parent_file[..i],
        None => "",
    };
    normalize_path(&format!("{dir}/{s}"))
}

impl Project {
    /// Read every document and build the hierarchy from `root_file`. Paths are project-relative (any slash
    /// style); documents not reached from the root are still read and kept in `files`.
    pub fn build<'a, I>(root_file: &str, documents: I) -> Result<Project, SchError>
    where
        I: IntoIterator<Item = (&'a str, &'a Document)>,
    {
        let mut files = BTreeMap::new();
        for (path, doc) in documents {
            let key = normalize_path(path)
                .ok_or_else(|| SchError::in_file("the path is not usable", path))?;
            let sch = Schematic::read(doc).map_err(|e| SchError::in_file(e.message, &key))?;
            files.insert(key, sch);
        }
        Project::from_schematics(root_file, files)
    }

    /// Build the hierarchy over schematics that are already read.
    pub fn from_schematics(
        root_file: &str,
        files: BTreeMap<String, Schematic>,
    ) -> Result<Project, SchError> {
        let h = hierarchy(root_file, &files)?;
        Ok(Project {
            root_file: h.root_file,
            root_uuid: h.root_uuid,
            files,
            instances: h.instances,
            path_index: h.path_index,
        })
    }

    /// Build the hierarchy again from `files` as they are now (after an edit changed sheet symbols, pages or
    /// the root uuid). On error the project is left as it was.
    pub fn rebuild_hierarchy(&mut self) -> Result<(), SchError> {
        let h = hierarchy(&self.root_file, &self.files)?;
        self.root_uuid = h.root_uuid;
        self.instances = h.instances;
        self.path_index = h.path_index;
        Ok(())
    }

    /// The schematic an instance shows.
    pub fn schematic(&self, instance: usize) -> &Schematic {
        &self.files[&self.instances[instance].file]
    }

    pub fn instance_by_path(&self, path: &str) -> Option<usize> {
        self.path_index.get(path).copied()
    }

    /// Instances that show a file.
    pub fn instances_of<'a>(&'a self, file: &'a str) -> impl Iterator<Item = usize> + 'a {
        self.instances
            .iter()
            .enumerate()
            .filter(move |(_, s)| s.file == file)
            .map(|(i, _)| i)
    }

    /// Reference and unit of a symbol in one instance.
    pub fn reference<'a>(&self, instance: usize, symbol: &'a Symbol) -> (&'a str, u32) {
        symbol.reference_for(&self.instances[instance].path)
    }

    /// The unit each symbol of an instance's sheet shows there.
    pub fn units(&self, instance: usize) -> Vec<u32> {
        let path = &self.instances[instance].path;
        self.schematic(instance)
            .symbols
            .iter()
            .map(|s| s.reference_for(path).1)
            .collect()
    }

    /// Every placed symbol in every instance: (instance, symbol index, reference, unit).
    pub fn placed_symbols(&self) -> Vec<(usize, usize, String, u32)> {
        let mut out = Vec::new();
        for (i, inst) in self.instances.iter().enumerate() {
            let sch = &self.files[&inst.file];
            for (k, sym) in sch.symbols.iter().enumerate() {
                let (r, u) = sym.reference_for(&inst.path);
                out.push((i, k, r.to_string(), u));
            }
        }
        out
    }

    /// Page numbers of every instance, in hierarchy order: (path, page).
    pub fn pages(&self) -> Vec<(String, String)> {
        self.instances
            .iter()
            .map(|s| (s.path.clone(), s.page.clone()))
            .collect()
    }
}

struct Hierarchy {
    root_file: String,
    root_uuid: String,
    instances: Vec<SheetInstance>,
    path_index: HashMap<String, usize>,
}

fn hierarchy(root_file: &str, files: &BTreeMap<String, Schematic>) -> Result<Hierarchy, SchError> {
    let root = normalize_path(root_file)
        .ok_or_else(|| SchError::in_file("the root path is not usable", root_file))?;
    let root_sch = files
        .get(&root)
        .ok_or_else(|| SchError::in_file("the root schematic is not among the documents", &root))?;
    if root_sch.uuid.is_empty() {
        return Err(SchError::in_file(
            "the root schematic has no uuid, so instance paths cannot be built",
            &root,
        ));
    }
    let root_uuid = root_sch.uuid.clone();
    let stem = root.rsplit('/').next().unwrap_or(&root);
    let stem = stem.strip_suffix(".kicad_sch").unwrap_or(stem).to_string();
    let page = root_sch
        .sheet_instances
        .iter()
        .find(|(p, _)| p == "/")
        .map_or_else(|| "1".to_string(), |(_, pg)| pg.clone());
    let mut instances = vec![SheetInstance {
        path: format!("/{root_uuid}"),
        file: root.clone(),
        name: stem,
        human_path: "/".into(),
        page,
        parent: None,
        children: Vec::new(),
        sheet_symbol: None,
        depth: 1,
    }];
    // Depth-first in file order, with the chain of files above each instance to refuse loops.
    let mut stack: Vec<(usize, Vec<String>)> = vec![(0, vec![root.clone()])];
    let mut order: Vec<usize> = Vec::new();
    while let Some((idx, chain)) = stack.pop() {
        order.push(idx);
        let file = instances[idx].file.clone();
        let sch = &files[&file];
        let mut kids = Vec::new();
        for (k, sheet) in sch.sheets.iter().enumerate() {
            let child_file = resolve_sheet_file(&file, &sheet.file).ok_or_else(|| {
                SchError::in_file(
                    format!(
                        "sheet file \"{}\" is not a usable relative path",
                        sheet.file
                    ),
                    &file,
                )
            })?;
            if !files.contains_key(&child_file) {
                return Err(SchError::in_file(
                    format!(
                        "sheet {} uses {child_file}, which is not among the documents",
                        sheet.name
                    ),
                    &file,
                ));
            }
            if chain.contains(&child_file) {
                return Err(SchError::in_file(
                    format!("sheet file {child_file} contains itself through this sheet"),
                    &file,
                ));
            }
            if instances.len() >= MAX_INSTANCES {
                return Err(SchError::in_file(
                    format!("the hierarchy has more than {MAX_INSTANCES} sheet instances"),
                    &root,
                ));
            }
            let parent = &instances[idx];
            let page = sheet
                .instances
                .iter()
                .find(|e| e.path == parent.path)
                .map(|e| e.page.clone())
                .unwrap_or_default();
            let child = SheetInstance {
                path: format!("{}/{}", parent.path, sheet.uuid),
                file: child_file.clone(),
                name: sheet.name.clone(),
                human_path: format!("{}{}/", parent.human_path, sheet.name),
                page,
                parent: Some(idx),
                children: Vec::new(),
                sheet_symbol: Some(k),
                depth: parent.depth + 1,
            };
            instances.push(child);
            let ci = instances.len() - 1;
            instances[idx].children.push(ci);
            let mut c = chain.clone();
            c.push(child_file);
            kids.push((ci, c));
        }
        for k in kids.into_iter().rev() {
            stack.push(k);
        }
    }
    // Renumber so instances are in depth-first order.
    let mut new_index = vec![0usize; instances.len()];
    for (n, &old) in order.iter().enumerate() {
        new_index[old] = n;
    }
    let mut sorted: Vec<Option<SheetInstance>> = instances.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(sorted.len());
    for &old in &order {
        let mut inst = sorted[old].take().expect("each instance once");
        inst.parent = inst.parent.map(|p| new_index[p]);
        inst.children = inst.children.iter().map(|&c| new_index[c]).collect();
        out.push(inst);
    }
    let path_index = out
        .iter()
        .enumerate()
        .map(|(i, s)| (s.path.clone(), i))
        .collect();
    Ok(Hierarchy {
        root_file: root,
        root_uuid,
        instances: out,
        path_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheet_files_resolve_against_their_parent() {
        assert_eq!(
            resolve_sheet_file("a/b.kicad_sch", "c.kicad_sch").as_deref(),
            Some("a/c.kicad_sch")
        );
        assert_eq!(
            resolve_sheet_file("a/b.kicad_sch", "..\\c.kicad_sch").as_deref(),
            Some("c.kicad_sch")
        );
        assert_eq!(resolve_sheet_file("b.kicad_sch", "../c.kicad_sch"), None);
        assert_eq!(resolve_sheet_file("b.kicad_sch", "C:/x.kicad_sch"), None);
        assert_eq!(
            normalize_path("./x//y.kicad_sch").as_deref(),
            Some("x/y.kicad_sch")
        );
    }
}
