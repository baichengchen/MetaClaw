//! The project view of the reference project: sheet hierarchy, per-instance uuid paths, references and units
//! per instance (each repeated sheet file), pages.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{load, reference_projects, skip};

#[test]
fn reference_hierarchies() {
    let projects = reference_projects();
    if projects.is_empty() {
        return skip("reference_hierarchies", "the reference project is absent");
    }
    for c in &projects {
        let (_docs, p) = load(c);
        let p = p.unwrap();
        let mut uses: BTreeMap<&str, usize> = BTreeMap::new();
        for inst in &p.instances {
            *uses.entry(inst.file.as_str()).or_insert(0) += 1;
        }
        println!(
            "{}: {} instances of {} files {uses:?}",
            c.name,
            p.instances.len(),
            p.files.len()
        );
        for inst in &p.instances {
            println!(
                "  {:<40} page {:>3}  {}",
                inst.human_path, inst.page, inst.path
            );
        }
        // References are unique across the hierarchy, and every placed symbol has one for its instance.
        let mut seen: BTreeMap<(String, u32), String> = BTreeMap::new();
        for (i, k, reference, unit) in p.placed_symbols() {
            let sym = &p.schematic(i).symbols[k];
            assert!(
                sym.instances.iter().any(|e| e.path == p.instances[i].path),
                "{} has no reference for {}",
                sym.uuid,
                p.instances[i].path
            );
            if reference.starts_with('#') {
                continue;
            }
            let prev = seen.insert(
                (reference.clone(), unit),
                format!("{} {}", p.instances[i].path, sym.uuid),
            );
            assert!(prev.is_none(), "{reference} unit {unit} used twice");
        }
        let pages: BTreeSet<&str> = p.instances.iter().map(|s| s.page.as_str()).collect();
        assert_eq!(pages.len(), p.instances.len(), "pages are distinct");
        // The same symbol of each repeated sheet file has a different reference in each of its instances.
        for (file, n) in uses.iter().filter(|(_, n)| **n >= 2) {
            let element: Vec<usize> = p.instances_of(file).collect();
            let sch = p.schematic(element[0]);
            // A sheet of sheet symbols only (no placed part of its own) has nothing to compare.
            let Some(sym) = sch
                .symbols
                .iter()
                .find(|s| !s.field_value("Reference").starts_with('#'))
            else {
                continue;
            };
            let refs: BTreeSet<String> = element
                .iter()
                .map(|&i| p.reference(i, sym).0.to_string())
                .collect();
            println!(
                "  one {file} symbol in its {n} instances: {} references",
                refs.len()
            );
            assert_eq!(refs.len(), *n, "{file}");
        }
    }
}
