//! Group 4 (feature `sch`): the schematic read side, natively (the same code the browser's `KicadProject.sch_*`
//! runs). Real-file tests read the reference project (`tests/common/mod.rs`, `METACLAW_REFERENCE_PROJECT`) and skip with a printed reason when it is
//! absent; the netlist referee runs KiCad 10's `kicad-cli` (`KICAD_CLI`, default under `<KICAD_ROOT>/bin`,
//! `KICAD_ROOT` default `%LOCALAPPDATA%/Programs/KiCad/10.0`) on a copy of each project's schematic files in the
//! OS temp folder and skips when it is absent.
#![cfg(feature = "sch")]

mod common;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use common::skip;
use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_project::fs as wfs;
use metaclaw_kicad_sch::{Project, ReferenceNetlist, SchCommand, SchEditor, read_kicad_netlist};
use metaclaw_kicad_web::project::{FileSet, ProjectSession, file_set_limits};
use metaclaw_kicad_web::sch::{SchFindTarget, SchItem};
use metaclaw_kicad_web::wire::CrossProbe;
use metaclaw_kicad_web::{CommandSpec, ErrorKind};

fn open(set: &FileSet, name: &str) -> ProjectSession {
    set.open_project(name, false).unwrap()
}

fn kicad_cli() -> Option<PathBuf> {
    let p = std::env::var_os("KICAD_CLI")
        .map(PathBuf::from)
        .unwrap_or_else(common::kicad_cli);
    p.exists().then_some(p)
}

/// The schematic documents of a project folder, parsed, keyed by workspace path (`<folder>/<file>`).
fn sch_docs(folder: &str) -> Vec<(String, metaclaw_kicad::Document)> {
    let dir = common::reference_dir().join(folder);
    let mut out = Vec::new();
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "kicad_sch") {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            out.push((
                format!("{folder}/{name}"),
                parse_bytes(&std::fs::read(&p).unwrap()).unwrap(),
            ));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

// ------------------------------------------------------------------------------------- tree and drawings

/// The W row of WAVE2.md 5 on the reference project: the tree has the schematic crate's instances and files;
/// drawings of every instance, each with that instance's references and units; the repeated sheet (the file the
/// most sheet symbols name) in each of its instances with its own references.
#[test]
fn tree_and_drawings_of_all_22_instances() {
    let Some(set) = common::reference_set("tree_and_drawings_of_all_22_instances") else {
        return;
    };
    for name in common::reference_projects() {
        let name = name.as_str();
        // What the tree must hold, from the schematic crate's own project model.
        let (instances, files) = {
            let docs = sch_docs(name);
            let project = Project::build(
                &format!("{name}/{name}.kicad_sch"),
                docs.iter().map(|(p, d)| (p.as_str(), d)),
            )
            .unwrap();
            let files: BTreeSet<String> =
                project.instances.iter().map(|i| i.file.clone()).collect();
            (project.instances.len(), files.len())
        };
        let s = open(&set, name);
        let t = Instant::now();
        let tree = s.sch_tree().unwrap();
        let model_ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(tree.len(), instances, "{name}: instances");
        let distinct: BTreeSet<&str> = tree.iter().map(|n| n.file.as_str()).collect();
        assert_eq!(distinct.len(), files, "{name}: files");
        assert!(tree[0].parent.is_none() && tree[0].human_path == "/");
        assert!(tree[0].path.starts_with('/') && !tree[0].path[1..].contains('/'));
        for (i, n) in tree.iter().enumerate().skip(1) {
            let p = n.parent.expect("every row below the root has a parent");
            assert!(p < i, "parents before children");
            assert!(n.path.starts_with(&format!("{}/", tree[p].path)));
            assert!(!n.path.ends_with('/'));
            assert_eq!(
                n.instances_of_file,
                tree.iter().filter(|m| m.file == n.file).count()
            );
        }
        // info() carries the same rows.
        let info = s.info().unwrap();
        assert_eq!(info.sheets.len(), instances);
        assert_eq!(info.sheets[0]["humanPath"], "/");
        assert_eq!(info.sheets[0]["instancesOfFile"], 1);

        // The crate's own model, to check references per instance.
        let docs = sch_docs(name);
        let project = Project::build(
            &format!("{name}/{name}.kicad_sch"),
            docs.iter().map(|(p, d)| (p.as_str(), d)),
        )
        .unwrap();
        println!("{name}: tree (model + hierarchy) {model_ms:.1} ms native");
        for n in &tree {
            let t = Instant::now();
            let d = s.sch_drawing(&n.path).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let text = serde_json::to_string(&d).unwrap();
            assert_eq!(d.file, n.file);
            assert_eq!(d.revision, s.revision());
            let inst = project.instance_by_path(&n.path).unwrap();
            let sch = project.schematic(inst);
            assert_eq!(d.drawing.symbols.len(), sch.symbols.len());
            for (k, sym) in d.drawing.symbols.iter().enumerate() {
                let (r, u) = project.reference(inst, &sch.symbols[k]);
                assert_eq!(sym.reference, r);
                assert_eq!(sym.unit, u);
            }
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            for key in ["paper", "symbols", "lines", "labels", "revision", "file"] {
                assert!(v.get(key).is_some(), "{key} in the drawing JSON");
            }
            println!(
                "  {:<16} {:<30} {:>4} symbols {:>9} bytes {:>7.2} ms",
                n.human_path,
                n.file,
                d.drawing.symbols.len(),
                text.len(),
                ms
            );
            if n.file.ends_with("power.kicad_sch") {
                // WAVE2.md 2.5: power.kicad_sch <= 3 MB of JSON, <= 30 ms to produce (in the module).
                assert!(text.len() <= 3 << 20, "power drawing {} bytes", text.len());
            }
        }
        let repeated = common::repeated_sheet(name);
        if let Some(file) = repeated.rsplit_once('/').map(|(_, f)| f.to_string()) {
            let elements: Vec<_> = tree.iter().filter(|n| n.file.ends_with(&file)).collect();
            assert!(elements.len() >= 2);
            let mut seen: HashSet<String> = HashSet::new();
            for e in &elements {
                assert_eq!(e.instances_of_file, elements.len());
                let d = s.sch_drawing(&e.path).unwrap();
                for sym in &d.drawing.symbols {
                    if !sym.reference.starts_with('#') {
                        assert!(
                            seen.insert(sym.reference.clone()),
                            "{} appears in two element instances",
                            sym.reference
                        );
                    }
                }
            }
            println!(
                "  repeated sheet {file}: {} instances, {} distinct references",
                elements.len(),
                seen.len()
            );
        }
    }
}

// --------------------------------------------------------------------------------------------- netlist

fn compare_netlists(ours: &ReferenceNetlist, kicad: &ReferenceNetlist) -> Vec<String> {
    let mut diffs = Vec::new();
    fn by(n: &ReferenceNetlist) -> BTreeMap<String, &metaclaw_kicad_sch::compare::RefComponent> {
        n.components
            .iter()
            .map(|c| (c.reference.clone(), c))
            .collect()
    }
    let (a, b) = (by(ours), by(kicad));
    if a.len() != ours.components.len() || b.len() != kicad.components.len() {
        diffs.push("a reference listed twice".into());
    }
    let ka: BTreeSet<&String> = a.keys().collect();
    let kb: BTreeSet<&String> = b.keys().collect();
    if ka != kb {
        diffs.push(format!(
            "components: only ours {:?}, only KiCad's {:?}",
            ka.difference(&kb).take(5).collect::<Vec<_>>(),
            kb.difference(&ka).take(5).collect::<Vec<_>>()
        ));
    }
    for (r, x) in &a {
        let Some(y) = b.get(r) else { continue };
        if x.value != y.value || x.footprint != y.footprint {
            diffs.push(format!(
                "{r}: value/footprint {:?} vs {:?}",
                (&x.value, &x.footprint),
                (&y.value, &y.footprint)
            ));
        }
        if x.fields != y.fields {
            diffs.push(format!("{r}: fields {:?} vs {:?}", x.fields, y.fields));
        }
        if x.dnp != y.dnp || x.in_bom != y.in_bom {
            diffs.push(format!("{r}: dnp/in_bom"));
        }
    }
    if ours.nets.len() != kicad.nets.len() {
        diffs.push(format!("nets {} vs {}", ours.nets.len(), kicad.nets.len()));
    }
    for (x, y) in ours.nets.iter().zip(&kicad.nets) {
        if x.code != y.code || x.name != y.name {
            diffs.push(format!(
                "net {:?} {:?} vs {:?} {:?}",
                x.code, x.name, y.code, y.name
            ));
            continue;
        }
        let nodes = |n: &metaclaw_kicad_sch::compare::RefNet| {
            n.nodes
                .iter()
                .map(|d| {
                    (
                        d.reference.clone(),
                        d.pin.clone(),
                        d.pin_function.clone(),
                        d.pin_type.clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        if nodes(x) != nodes(y) {
            diffs.push(format!("net {}: nodes differ", x.name));
        }
    }
    diffs.truncate(20);
    diffs
}

/// The W row's referee: the CLI's `netlist` (the code of `sch.netlist()`) equals `kicad-cli sch export netlist`
/// for each reference project: every component (reference, value, footprint, fields, DNP, BOM), every net in KiCad's order
/// with its code and name, every node with pin, pin function and pin type.
#[test]
fn netlist_equals_kicad_cli() {
    let Some(set) = common::reference_set("netlist_equals_kicad_cli") else {
        return;
    };
    let Some(cli) = kicad_cli() else {
        skip("netlist_equals_kicad_cli", "kicad-cli is absent");
        return;
    };
    for name in common::reference_projects().iter().map(String::as_str) {
        let s = open(&set, name);
        let t = Instant::now();
        let ours = s.sch_netlist(None, None).unwrap();
        let ours_ms = t.elapsed().as_secs_f64() * 1e3;
        let tmp =
            std::env::temp_dir().join(format!("metaclaw-web-sch-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        for e in std::fs::read_dir(common::reference_dir().join(name)).unwrap() {
            let p = e.unwrap().path();
            if p.extension()
                .is_some_and(|x| x == "kicad_sch" || x == "kicad_pro")
            {
                std::fs::copy(&p, tmp.join(p.file_name().unwrap())).unwrap();
            }
        }
        let out = tmp.join("kicad.net");
        let t = Instant::now();
        let st = Command::new(&cli)
            .args(["sch", "export", "netlist", "--format", "kicadsexpr", "-o"])
            .arg(&out)
            .arg(tmp.join(format!("{name}.kicad_sch")))
            .output()
            .unwrap();
        let cli_ms = t.elapsed().as_secs_f64() * 1e3;
        assert!(
            st.status.success(),
            "kicad-cli: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let theirs =
            read_kicad_netlist(&parse_bytes(&std::fs::read(&out).unwrap()).unwrap()).unwrap();
        let mine = read_kicad_netlist(&parse_bytes(ours.as_bytes()).unwrap()).unwrap();
        let diffs = compare_netlists(&mine, &theirs);
        assert!(diffs.is_empty(), "{name}: {diffs:#?}");
        let pins: usize = theirs.nets.iter().map(|n| n.nodes.len()).sum();
        println!(
            "{name}: netlist equal to kicad-cli: {} components, {} nets, {pins} nodes; ours {} bytes in {ours_ms:.1} ms native (model, netlist, text), kicad-cli {cli_ms:.0} ms",
            theirs.components.len(),
            theirs.nets.len(),
            ours.len()
        );
        // The netlist rows of the Nets list agree with the text.
        let rows = s.sch_nets().unwrap();
        assert_eq!(rows.len(), theirs.nets.len());
        for (r, n) in rows.iter().zip(&theirs.nets) {
            assert_eq!(r.code.to_string(), n.code);
            assert_eq!(r.name, n.name);
            assert_eq!(r.nodes as usize, n.nodes.len());
            assert!(r.net_class.is_none());
        }
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}

// ------------------------------------------------------------------------------------- the open points

/// GATE0.md 4.4: a pin number names one pin on the reference project (no placed unit shows two pins with one number), so
/// `SchItem.pin` by number is unambiguous there.
#[test]
fn reference_pin_numbers_are_unique_per_placed_unit() {
    if common::reference_projects().is_empty() {
        skip(
            "reference_pin_numbers_are_unique_per_placed_unit",
            "the reference project is absent",
        );
        return;
    }
    let mut placed = 0usize;
    let mut pins = 0usize;
    for name in common::reference_projects().iter().map(String::as_str) {
        let docs = sch_docs(name);
        let project = Project::build(
            &format!("{name}/{name}.kicad_sch"),
            docs.iter().map(|(p, d)| (p.as_str(), d)),
        )
        .unwrap();
        for (i, _) in project.instances.iter().enumerate() {
            let sch = project.schematic(i);
            for sym in &sch.symbols {
                let unit = project.reference(i, sym).1;
                let Some(lib) = sch.lib_of(sym) else { continue };
                let mut seen = HashSet::new();
                for (_, p) in lib.pins_of(unit, sym.body_style) {
                    pins += 1;
                    assert!(
                        seen.insert(p.shown_number().to_string()),
                        "{name}: {} unit {unit} shows pin {} twice",
                        sym.lib_id,
                        p.shown_number()
                    );
                }
                placed += 1;
            }
        }
    }
    println!(
        "{placed} placed symbols (per instance), {pins} pins: every pin number once per placed unit"
    );
}

/// GATE0.md 4.5: an item removed and restored by undo keeps its node (so `SchItem.node` is stable while the
/// document is open), through the schematic crate's own editor (delete and undo of a symbol and a label on the
/// reference project's repeated sheet), and through the session's tree steps (a Value set and undone: same node, the drawing
/// follows each step).
#[test]
fn nodes_survive_delete_and_undo() {
    let Some(set) = common::reference_set("nodes_survive_delete_and_undo") else {
        return;
    };
    let file = &common::repeated_sheet(&common::reference_project());
    let mut ed = SchEditor::open(
        &common::root_rel(&common::reference_project()),
        sch_docs(&common::reference_project()),
    )
    .unwrap();
    let (sym_uuid, sym_node, wire_uuid, wire_node) = {
        let s = ed.schematic(file).unwrap();
        (
            s.symbols[3].uuid.clone(),
            s.symbols[3].node.as_u32(),
            s.labels[0].uuid.clone(),
            s.labels[0].node.as_u32(),
        )
    };
    let mut uuids = metaclaw_kicad_sch::SeededUuids::new(7);
    ed.execute(
        &SchCommand::Delete {
            file: file.into(),
            items: vec![sym_uuid.clone(), wire_uuid.clone()],
        },
        &mut uuids,
    )
    .unwrap();
    {
        let s = ed.schematic(file).unwrap();
        assert!(s.symbols.iter().all(|x| x.uuid != sym_uuid));
        assert!(s.labels.iter().all(|x| x.uuid != wire_uuid));
    }
    ed.undo().unwrap();
    {
        let s = ed.schematic(file).unwrap();
        let sym = s.symbols.iter().find(|x| x.uuid == sym_uuid).unwrap();
        let wire = s.labels.iter().find(|x| x.uuid == wire_uuid).unwrap();
        assert_eq!(
            sym.node.as_u32(),
            sym_node,
            "symbol node after delete + undo"
        );
        assert_eq!(
            wire.node.as_u32(),
            wire_node,
            "label node after delete + undo"
        );
    }
    ed.redo().unwrap();
    ed.undo().unwrap();
    assert_eq!(
        ed.schematic(file)
            .unwrap()
            .symbols
            .iter()
            .find(|x| x.uuid == sym_uuid)
            .unwrap()
            .node
            .as_u32(),
        sym_node
    );

    // Through the session: set the Value of that symbol (a tree step), undo; the node stays, the drawing of
    // every element instance follows each step, and the revision rises each time.
    let s = open(&set, &common::reference_project());
    let tree = s.sch_tree().unwrap();
    // An instance of the repeated sheet (the third, as the earlier arm test used E3, when there are three).
    let repeated_file = file.rsplit_once('/').map(|(_, f)| f.to_string()).unwrap();
    let instances: Vec<_> = tree
        .iter()
        .filter(|n| n.file.ends_with(&repeated_file))
        .collect();
    let e3 = instances[2.min(instances.len() - 1)].path.clone();
    let before = s.sch_drawing(&e3).unwrap();
    let k = before
        .drawing
        .symbols
        .iter()
        .position(|x| x.uuid == sym_uuid)
        .unwrap();
    let node = before.drawing.symbols[k].id.node;
    let docs = sch_docs(&common::reference_project());
    let doc = &docs.iter().find(|(p, _)| p == file).unwrap().1;
    let model = metaclaw_kicad_sch::Schematic::read(doc).unwrap();
    let field = model.symbols[k].field("Value").unwrap();
    let mut path: Vec<u32> = doc.path_of(field.node).iter().map(|&i| i as u32).collect();
    path.push(2);
    let r0 = s.revision();
    s.execute(
        vec![CommandSpec::SetString {
            document: file.into(),
            path,
            value: "W3-probe".into(),
            label: None,
        }],
        None,
    )
    .unwrap();
    let after = s.sch_drawing(&e3).unwrap();
    assert_eq!(after.revision, r0 + 1);
    assert_eq!(after.drawing.symbols[k].id.node, node);
    let shown = |d: &metaclaw_kicad_web::sch::DrawingReply| {
        d.drawing.symbols[k]
            .fields
            .iter()
            .find(|f| f.name == "Value")
            .unwrap()
            .value
            .clone()
    };
    assert_eq!(shown(&after), "W3-probe");
    // Another instance of the same file (the seventh, as the earlier arm test used E7, when there are seven).
    let e7 = instances[6.min(instances.len() - 1)].path.clone();
    assert_eq!(
        shown(&s.sch_drawing(&e7).unwrap()),
        "W3-probe",
        "every instance of the file"
    );
    s.undo().unwrap();
    let undone = s.sch_drawing(&e3).unwrap();
    assert_eq!(undone.drawing.symbols[k].id.node, node);
    assert_eq!(shown(&undone), shown(&before));
}

// --------------------------------------------------------------------------------------------- queries

fn symbol_item(node: u32) -> SchItem {
    SchItem {
        node,
        kind: "symbol".into(),
        pin: None,
        field: None,
        sheet_pin: None,
    }
}

#[test]
fn hits_rects_attached_properties_nets_find() {
    let Some(set) = common::reference_set("hits_rects_attached_properties_nets_find") else {
        return;
    };
    let s = open(&set, &common::reference_project());
    let tree = s.sch_tree().unwrap();
    // The instance of the largest sub-sheet file of the project (a generator sheet with a label per pin).
    let largest = common::sub_sheet_files(&common::reference_project())
        .into_iter()
        .max_by_key(|f| {
            std::fs::metadata(common::reference_dir().join(f))
                .map(|m| m.len())
                .unwrap_or(0)
        })
        .unwrap();
    let largest_file = largest
        .rsplit_once('/')
        .map(|(_, f)| f.to_string())
        .unwrap();
    let power = tree
        .iter()
        .find(|n| n.file.ends_with(&largest_file))
        .unwrap()
        .path
        .clone();
    let d = s.sch_drawing(&power).unwrap();
    // A part with pins: hit its first pin end, get that pin back; the address resolves to the same pin.
    let sym = d
        .drawing
        .symbols
        .iter()
        .find(|x| !x.power && x.pins.len() >= 2 && !x.reference.starts_with('#'))
        .unwrap();
    let pin = &sym.pins[0];
    let t = Instant::now();
    let hits = s.sch_hit(&power, pin.end.x, pin.end.y, 0.2).unwrap();
    let hit_ms = t.elapsed().as_secs_f64() * 1e3;
    assert!(
        hits.iter()
            .any(|h| h.item.node == sym.id.node
                && h.item.pin.as_deref() == Some(pin.number.as_str())),
        "hit at the pin end names the pin: {hits:?}"
    );
    let mut ds = hits.iter().map(|h| h.distance);
    let mut last = 0.0;
    assert!(ds.all(|x| {
        let ok = x >= last;
        last = x;
        ok
    }));
    println!(
        "hit on the largest sheet: {} hits in {hit_ms:.2} ms native (query built per call)",
        hits.len()
    );
    // 1,000 hovers over the sheet: the per-call cost of the query.
    let t = Instant::now();
    for i in 0..1000 {
        let x = d.drawing.paper.width * (i as f64 / 1000.0);
        let _ = s
            .sch_hit(&power, x, d.drawing.paper.height / 2.0, 1.0)
            .unwrap();
    }
    println!(
        "1,000 hits on the largest sheet: {:.1} ms native",
        t.elapsed().as_secs_f64() * 1e3
    );

    // Rectangle around the symbol's box takes it (inside), and touching takes it too.
    let b = &sym.bbox;
    let inside = s
        .sch_rect(
            &power,
            b.min.x - 0.1,
            b.min.y - 0.1,
            b.max.x + 0.1,
            b.max.y + 0.1,
            false,
        )
        .unwrap();
    assert!(inside.contains(&symbol_item(sym.id.node)));
    let touching = s
        .sch_rect(&power, b.min.x, b.min.y, b.min.x + 0.5, b.min.y + 0.5, true)
        .unwrap();
    assert!(touching.contains(&symbol_item(sym.id.node)));

    // Attached: the reference project's sheets connect by a label per pin; moving a part carries labels (or power symbols).
    let mut carried = 0usize;
    let mut stretched = 0usize;
    for x in d.drawing.symbols.iter().filter(|x| !x.power).take(40) {
        let a = s
            .sch_attached(&power, &[symbol_item(x.id.node)], true)
            .unwrap();
        carried += a.follow.len();
        stretched += a.wires.len();
        assert!(a.follow.iter().all(|f| f.node != x.id.node));
        for w in &a.wires {
            assert!(w.end <= 1 && w.fixed.iter().all(|v| v.is_finite()));
        }
        let plain = s
            .sch_attached(&power, &[symbol_item(x.id.node)], false)
            .unwrap();
        assert!(plain.wires.is_empty());
        assert_eq!(plain.follow, a.follow);
    }
    assert!(carried > 0, "labels or power symbols follow");
    println!(
        "attached on 40 power-sheet parts: {carried} items follow, {stretched} wire ends stretch"
    );

    // Properties: "This instance" with the reference, the file group, a link to the board.
    let p = s.sch_properties(&power, &symbol_item(sym.id.node)).unwrap();
    assert_eq!(p.groups[0].scope, "instance");
    assert_eq!(p.groups[0].rows[0].key, "Reference");
    assert_eq!(p.groups[0].rows[0].value, sym.reference.as_str());
    assert!(
        p.groups
            .iter()
            .any(|g| g.scope == "file" && g.rows.iter().any(|r| r.key == "Value" && r.editable))
    );
    let link = p
        .groups
        .iter()
        .flat_map(|g| &g.rows)
        .find(|r| r.kind == "link")
        .unwrap();
    assert!(matches!(link.probe, Some(CrossProbe::Component { .. })));
    let pin_item = SchItem {
        pin: Some(pin.number.clone()),
        ..symbol_item(sym.id.node)
    };
    let pp = s.sch_properties(&power, &pin_item).unwrap();
    assert_eq!(pp.groups[0].rows[0].value, pin.number.as_str());
    assert!(
        pp.groups[0]
            .rows
            .iter()
            .any(|r| r.key == "net" && r.value.as_str().is_some_and(|v| !v.is_empty()))
    );
    // The pin-to-net table (lane C's request W-C-2): one row per pin of the drawn unit, in the drawing's pin
    // order, each with the net of that pin's own sheet; power symbols have none. Every part of the largest sheet.
    let mut pin_rows = 0usize;
    for x in &d.drawing.symbols {
        let sheet = s.sch_properties(&power, &symbol_item(x.id.node)).unwrap();
        let pins = sheet.groups.iter().find(|g| g.label == "Pins");
        if x.power || x.pins.is_empty() {
            assert!(pins.is_none(), "{}: no pin table", x.reference);
            continue;
        }
        let pins = pins.unwrap_or_else(|| panic!("{} has a pin table", x.reference));
        assert_eq!(pins.scope, "item");
        assert_eq!(pins.rows.len(), x.pins.len(), "{}", x.reference);
        let keys: BTreeSet<&str> = pins.rows.iter().map(|r| r.key.as_str()).collect();
        assert_eq!(
            keys.len(),
            pins.rows.len(),
            "{}: distinct keys",
            x.reference
        );
        for (row, pin) in pins.rows.iter().zip(&x.pins) {
            assert_eq!(row.key, format!("pin:{}", pin.number), "{}", x.reference);
            assert!(!row.editable && row.kind == "text");
            let own = s
                .sch_properties(
                    &power,
                    &SchItem {
                        pin: Some(pin.number.clone()),
                        ..symbol_item(x.id.node)
                    },
                )
                .unwrap();
            let net = own.groups[0].rows.iter().find(|r| r.key == "net").unwrap();
            assert_eq!(row.value, net.value, "{} pin {}", x.reference, pin.number);
            let name = own.groups[0]
                .rows
                .iter()
                .find(|r| r.key == "pin_name")
                .and_then(|r| r.value.as_str())
                .unwrap_or("");
            let label = if name.is_empty() || name == "~" {
                pin.number.clone()
            } else {
                format!("{} {name}", pin.number)
            };
            assert_eq!(row.label, label, "{} pin {}", x.reference, pin.number);
            pin_rows += 1;
        }
    }
    assert!(pin_rows > 0, "the sheet's pin rows: {pin_rows}");
    println!(
        "pin-to-net tables of the largest sheet: {pin_rows} rows equal to the pins' own sheets"
    );
    // The repeated sheet: "All <n> instances", and "This instance" carries that instance's reference.
    let a = &s;
    let atree = a.sch_tree().unwrap();
    let repeated = common::repeated_sheet(&common::reference_project());
    let repeated_file = repeated
        .rsplit_once('/')
        .map(|(_, f)| f.to_string())
        .unwrap();
    let uses = atree
        .iter()
        .filter(|n| n.file.ends_with(&repeated_file))
        .count();
    let mut refs = BTreeSet::new();
    for n in atree.iter().filter(|n| n.file.ends_with(&repeated_file)) {
        let d = a.sch_drawing(&n.path).unwrap();
        let x = d
            .drawing
            .symbols
            .iter()
            .find(|x| !x.power && !x.reference.starts_with('#'))
            .unwrap();
        let p = a.sch_properties(&n.path, &symbol_item(x.id.node)).unwrap();
        assert!(
            p.groups
                .iter()
                .any(|g| g.label == format!("All {uses} instances"))
        );
        refs.insert(p.groups[0].rows[0].value.as_str().unwrap().to_string());
    }
    assert_eq!(refs.len(), uses, "one reference per instance: {refs:?}");

    // Nets and where one appears.
    let nets = s.sch_nets().unwrap();
    let docs = sch_docs(&common::reference_project());
    let name = common::reference_project();
    let model = Project::build(
        &format!("{name}/{name}.kicad_sch"),
        docs.iter().map(|(p, d)| (p.as_str(), d)),
    )
    .unwrap();
    assert_eq!(
        nets.len(),
        metaclaw_kicad_sch::build_netlist(&model).nets.len()
    );
    let gnd = nets.iter().find(|n| n.name == "GND").unwrap();
    let places = s.sch_net("GND").unwrap();
    assert!(
        places.len() >= gnd.nodes as usize / 4,
        "{} places",
        places.len()
    );
    for pl in places.iter().take(50) {
        let probe = s.sch_probe_of(&pl.sheet, &pl.item).unwrap();
        match probe {
            Some(CrossProbe::Net { name }) => assert_eq!(name, "GND"),
            Some(CrossProbe::Pin { .. }) => assert!(pl.item.pin.is_some()),
            other => panic!("{other:?} for a GND place {pl:?}"),
        }
    }
    assert_eq!(
        s.sch_net("no such net").unwrap_err().kind,
        ErrorKind::UnknownItem
    );

    // Find.
    // A placed part of the root's first instance, found by its reference.
    let tree = s.sch_tree().unwrap();
    let target = tree
        .iter()
        .find_map(|n| {
            s.sch_drawing(&n.path)
                .unwrap()
                .drawing
                .symbols
                .iter()
                .find(|x| !x.power && !x.reference.starts_with('#') && !x.reference.contains('?'))
                .map(|x| x.reference.clone())
        })
        .unwrap();
    let found = s.sch_find(&target).unwrap();
    assert!(
        found
            .iter()
            .any(|r| r.kind == "symbol" && r.label == target)
    );
    assert!(s.sch_find("GND").unwrap().iter().any(|r| r.kind == "net"));
    let all = s.sch_find("a").unwrap();
    assert!(all.len() <= 200);
    for r in &found {
        if let SchFindTarget::Item { sheet, item } = &r.target {
            assert!(s.sch_properties(sheet, item).is_ok());
        }
    }
    // Placeable symbols.
    let syms = s.sch_symbols().unwrap();
    assert!(syms.iter().any(|x| x.power) && syms.iter().any(|x| !x.power));
}

/// Cross-probe both ways on the footprint's schematic path: every footprint of each reference board names a
/// schematic symbol (`locate`), and that symbol's `probeOf` names the same footprint on the board; and every
/// placed part of the schematic finds its footprint.
#[cfg(feature = "pcb")]
#[test]
fn cross_probe_both_ways_on_both_boards() {
    let Some(set) = common::reference_set("cross_probe_both_ways_on_both_boards") else {
        return;
    };
    for name in common::reference_projects().iter().map(String::as_str) {
        let s = open(&set, name);
        let parts = s.board_parts().unwrap();
        let mut by_path = 0usize;
        let mut pins = 0usize;
        for p in &parts {
            let probe = s.board_probe_of(p.id).unwrap().unwrap();
            let CrossProbe::Component { path, reference } = &probe else {
                panic!("{probe:?}")
            };
            let place = s
                .sch_locate(&probe)
                .unwrap()
                .unwrap_or_else(|| panic!("{reference} ({path}) is not in the schematic"));
            let back = s.sch_probe_of(&place.sheet, &place.item).unwrap().unwrap();
            let CrossProbe::Component {
                path: p2,
                reference: r2,
            } = &back
            else {
                panic!("{back:?}")
            };
            assert_eq!(r2, reference);
            if !path.is_empty() {
                assert_eq!(
                    p2, path,
                    "{reference}: the symbol's path is the footprint's"
                );
                by_path += 1;
            }
            assert_eq!(
                s.board_locate(&back).unwrap(),
                p.id,
                "{reference}: back to the same footprint"
            );
            // One pin of the footprint, both ways.
            let members = s.board_members(p.id).unwrap();
            if let Some(&pad) = members
                .iter()
                .find(|&&m| matches!(s.board_probe_of(m).unwrap(), Some(CrossProbe::Pin { .. })))
            {
                let pp = s.board_probe_of(pad).unwrap().unwrap();
                let CrossProbe::Pin { pin, .. } = &pp else {
                    unreachable!()
                };
                if let Some(pl) = s.sch_locate(&pp).unwrap()
                    && pl.item.pin.as_deref() == Some(pin.as_str())
                {
                    let back = s.sch_probe_of(&pl.sheet, &pl.item).unwrap().unwrap();
                    assert_eq!(s.board_locate(&back).unwrap(), pad, "{reference}.{pin}");
                    pins += 1;
                }
            }
        }
        // Every placed, on-board, annotated part of the schematic reaches a footprint.
        let tree = s.sch_tree().unwrap();
        let mut sch_parts = 0usize;
        let mut missing = Vec::new();
        for n in &tree {
            let d = s.sch_drawing(&n.path).unwrap();
            for x in &d.drawing.symbols {
                if x.power || x.reference.starts_with('#') {
                    continue;
                }
                let Some(probe) = s.sch_probe_of(&n.path, &symbol_item(x.id.node)).unwrap() else {
                    continue;
                };
                sch_parts += 1;
                if s.board_locate(&probe).unwrap() == metaclaw_kicad_web::board::NO_ITEM {
                    missing.push(x.reference.clone());
                }
            }
        }
        missing.sort();
        missing.dedup();
        println!(
            "{name}: {} footprints -> schematic -> same footprint ({by_path} by path), {pins} pads both ways; {sch_parts} placed units -> board, {} references without a footprint {:?}",
            parts.len(),
            missing.len(),
            &missing[..missing.len().min(8)]
        );
        assert_eq!(
            by_path,
            parts.len(),
            "every reference footprint carries its symbol path"
        );
    }
}

/// Refusals change nothing: unknown sheet, unknown node, a kind that does not match, a part that does not
/// exist, non-finite numbers.
#[test]
fn refusals_leave_everything_unchanged() {
    let Some(set) = common::reference_set("refusals_leave_everything_unchanged") else {
        return;
    };
    let s = open(&set, &common::reference_project());
    let tree = s.sch_tree().unwrap();
    let root = tree[0].path.clone();
    let d = s.sch_drawing(&root).unwrap();
    let sym = &d.drawing.symbols[0];
    let r0 = s.revision();
    let h0 = s.history().unwrap();
    fn kind<T>(r: Result<T, metaclaw_kicad_web::ApiError>) -> ErrorKind {
        match r {
            Ok(_) => panic!("expected a refusal"),
            Err(e) => e.kind,
        }
    }
    fn v<T>(r: Result<T, metaclaw_kicad_web::ApiError>) -> Result<T, metaclaw_kicad_web::ApiError> {
        r
    }
    assert_eq!(kind(v(s.sch_drawing("/nope"))), ErrorKind::UnknownItem);
    assert_eq!(
        kind(v(s.sch_hit(&root, f64::NAN, 0.0, 1.0))),
        ErrorKind::BadCommand
    );
    assert_eq!(
        kind(v(s.sch_hit(&root, 0.0, 0.0, f64::INFINITY))),
        ErrorKind::BadCommand
    );
    assert_eq!(
        kind(v(s.sch_rect(&root, 0.0, 0.0, 1e9, 1.0, true))),
        ErrorKind::BadCommand
    );
    let bad_node = SchItem {
        node: u32::MAX - 3,
        ..symbol_item(0)
    };
    assert_eq!(
        kind(v(s.sch_properties(&root, &bad_node))),
        ErrorKind::UnknownItem
    );
    let wrong_kind = SchItem {
        kind: "label".into(),
        ..symbol_item(sym.id.node)
    };
    assert_eq!(
        kind(v(s.sch_properties(&root, &wrong_kind))),
        ErrorKind::UnknownItem
    );
    let no_pin = SchItem {
        pin: Some("no-such-pin".into()),
        ..symbol_item(sym.id.node)
    };
    assert_eq!(
        kind(v(s.sch_probe_of(&root, &no_pin))),
        ErrorKind::UnknownItem
    );
    let two_parts = SchItem {
        pin: Some("1".into()),
        field: Some("Value".into()),
        ..symbol_item(sym.id.node)
    };
    assert_eq!(
        kind(v(s.sch_properties(&root, &two_parts))),
        ErrorKind::BadCommand
    );
    // A node of another file is not an item of this instance.
    let power = tree.iter().find(|n| n.human_path == "/Power/").unwrap();
    let other = s.sch_drawing(&power.path).unwrap();
    let foreign = symbol_item(other.drawing.symbols.last().unwrap().id.node);
    if !d.drawing.symbols.iter().any(|x| x.id.node == foreign.node) {
        assert_eq!(
            kind(v(s.sch_properties(&root, &foreign))),
            ErrorKind::UnknownItem
        );
    }
    // A schematic command on a sheet that does not exist is refused (step W4) and changes nothing.
    let e = s
        .step_json(r#"{"execute":{"op":"sch_delete","sheet":"/x","items":[]}}"#)
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::UnknownItem);
    assert_eq!(s.revision(), r0);
    assert_eq!(s.history().unwrap(), h0);
    assert_eq!(
        serde_json::to_string(&s.sch_drawing(&root).unwrap()).unwrap(),
        serde_json::to_string(&d).unwrap()
    );
}

/// The CLI twins: `netlist` writes the text `sch.netlist()` makes, `draw-sheet --all` one drawing per instance.
#[test]
fn cli_netlist_and_draw_sheet() {
    if common::reference_projects().is_empty() {
        skip(
            "cli_netlist_and_draw_sheet",
            "the reference project is absent",
        );
        return;
    }
    let name = common::reference_project();
    let bin = Path::new(env!("CARGO_BIN_EXE_metaclaw-kicad"));
    let tmp = std::env::temp_dir().join(format!("metaclaw-web-sch-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let net = tmp.join("reference.net");
    let st = Command::new(bin)
        .arg("netlist")
        .arg(common::reference_dir())
        .args(["--project", &name, "--out"])
        .arg(&net)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let set = common::reference_set("cli_netlist_and_draw_sheet").unwrap();
    let s = open(&set, &common::reference_project());
    assert_eq!(
        std::fs::read_to_string(&net).unwrap(),
        s.sch_netlist(None, None).unwrap()
    );
    let dir = tmp.join("draw");
    let st = Command::new(bin)
        .arg("draw-sheet")
        .arg(common::reference_dir())
        .args(["--project", &name, "--all", "--out"])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    let index: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("index.json")).unwrap()).unwrap();
    assert_eq!(index.len(), s.sch_tree().unwrap().len());
    let a = &s;
    for row in &index {
        let text = std::fs::read_to_string(dir.join(row["drawing"].as_str().unwrap())).unwrap();
        let ours =
            serde_json::to_string(&a.sch_drawing(row["path"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(text, ours);
    }
    let st = Command::new(bin)
        .arg("draw-sheet")
        .arg(common::reference_dir())
        .args(["--project", &name, "--sheet", "/nope"])
        .output()
        .unwrap();
    assert_eq!(st.status.code(), Some(1));
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// Wire ends that follow a moved symbol (`attached(.., stretch: true)`). The reference project has no wires (its sheets connect
/// by a label per pin), so this runs on KiCad's own `complex_hierarchy` demo (`KICAD_DEMOS`, default under
/// the KiCad 10 install) and skips without it.
#[test]
fn attached_wire_ends_on_kicad_demo() {
    let demos = std::env::var_os("KICAD_DEMOS")
        .map(PathBuf::from)
        .unwrap_or_else(common::demos_dir);
    let dir = demos.join("complex_hierarchy");
    if !dir.join("complex_hierarchy.kicad_sch").exists() {
        skip(
            "attached_wire_ends_on_kicad_demo",
            &format!("{} is absent", dir.display()),
        );
        return;
    }
    let set = FileSet::new();
    for (p, b) in wfs::read_folder(&dir, &[], &file_set_limits()).unwrap() {
        set.put(&p, b).unwrap();
    }
    let s = set.open_project("complex_hierarchy", false).unwrap();
    let tree = s.sch_tree().unwrap();
    let mut ends = 0usize;
    for n in &tree {
        let d = s.sch_drawing(&n.path).unwrap();
        for x in &d.drawing.symbols {
            let a = s
                .sch_attached(&n.path, &[symbol_item(x.id.node)], true)
                .unwrap();
            for w in &a.wires {
                // The end that follows is on one of the symbol's pins; `fixed` is the wire's other point.
                let line = d
                    .drawing
                    .lines
                    .iter()
                    .find(|l| l.id.node == w.item.node)
                    .unwrap();
                let at = if w.end == 0 {
                    line.points[0]
                } else {
                    *line.points.last().unwrap()
                };
                assert!(
                    x.pins
                        .iter()
                        .any(|p| (p.end.x - at.x).abs() < 1e-6 && (p.end.y - at.y).abs() < 1e-6)
                );
                let other = if w.end == 0 {
                    line.points[1]
                } else {
                    line.points[line.points.len() - 2]
                };
                assert_eq!(w.fixed, [other.x, other.y]);
                ends += 1;
            }
            assert!(
                s.sch_attached(&n.path, &[symbol_item(x.id.node)], false)
                    .unwrap()
                    .wires
                    .is_empty()
            );
        }
    }
    assert!(ends > 0, "wire ends follow");
    println!(
        "complex_hierarchy: {} instances, {ends} wire ends follow their symbols",
        tree.len()
    );
}
