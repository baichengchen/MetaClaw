//! Acceptance tests of the adapter (feature `kicad-model`).
//!
//! - `fixture_*`: a small KiCad project in `tests/fixtures/kicad/` (root sheet, one sheet used twice, a board whose
//!   footprints link to the symbols): export, links, implied netlist = KiCad's netlist from the schematic crate,
//!   determinism.
//! - `reference_board_equals_pcbnew` (ACCEPTANCE A): for each board of the reference project the `KicadBoard` of the adapter equals,
//!   field by field, the one `scripts/altium_verify/kicad_board_json.py` fills from pcbnew (1 nm positions, exact
//!   strings and counts); every remaining difference class is printed with its count and must be one of the
//!   explained classes.
//! - `reference_schematic_netlist_and_links` (ACCEPTANCE B): the netlist the flattened schematic implies equals
//!   `metaclaw_kicad_sch::build_netlist`, and every board footprint with a schematic path finds its symbol.
//!
//! Reference tests read `demos/metacapsule_rx32/kicad_array` (`REFERENCE_PROJECT`, override `METACLAW_REFERENCE_PROJECT`:
//! a folder with one sub-folder per KiCad project and a shared `lib/`; every expected count is read from its files);
//! the pcbnew reference comes from
//! KiCad 10's python (`KICAD_ROOT`, default `%LOCALAPPDATA%/Programs/KiCad/10.0`) run on a copy of
//! the board in the OS temp folder, or from `METACLAW_BOARD_JSON_DIR/<name>.board.json`. Without them the tests
//! print `SKIPPED <test>: <reason>` and pass.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use metaclaw_kicad_altium::adapter::{
    BoardInputs, ExportOptions, ExportOutput, IdentifierSource, ProjectDocuments, compare_netlists,
    export_altium_project, implied_netlist, kicad_board_from_model, kicad_schematic_from_project,
    prepare,
};
use metaclaw_kicad_altium::kicad_board::*;
use metaclaw_kicad_altium::kicad_sch::SchematicOptions;
use metaclaw_kicad_altium::records;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

/// The reference project's folder, relative to the repository root. The one place that names it.
const REFERENCE_PROJECT: &str = "demos/metacapsule_rx32/kicad_array";

/// The reference folder and its projects (sub-folders `<f>` with `<f>.kicad_pro` and `<f>.kicad_pcb`), or None.
fn reference() -> Option<(PathBuf, Vec<String>)> {
    let p = std::env::var("METACLAW_REFERENCE_PROJECT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| repo().join(REFERENCE_PROJECT));
    let mut names: Vec<String> = std::fs::read_dir(&p)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|f| {
            p.join(f).join(format!("{f}.kicad_pro")).is_file()
                && p.join(f).join(format!("{f}.kicad_pcb")).is_file()
        })
        .collect();
    names.sort();
    (!names.is_empty()).then_some((p, names))
}

struct Loaded {
    name: String,
    pro: Option<String>,
    sheets: Vec<(String, metaclaw_kicad::Document)>,
    board: Option<metaclaw_kicad::Document>,
}

fn load(dir: &Path, name: &str) -> Loaded {
    let mut sheets = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for p in entries {
        if p.extension().and_then(|e| e.to_str()) == Some("kicad_sch") {
            let rel = p.file_name().unwrap().to_str().unwrap().to_string();
            sheets.push((
                rel,
                metaclaw_kicad::parse_bytes(&std::fs::read(&p).unwrap()).unwrap(),
            ));
        }
    }
    let bp = dir.join(format!("{name}.kicad_pcb"));
    let board = bp
        .exists()
        .then(|| metaclaw_kicad::parse_bytes(&std::fs::read(&bp).unwrap()).unwrap());
    let pro = std::fs::read_to_string(dir.join(format!("{name}.kicad_pro"))).ok();
    Loaded {
        name: name.to_string(),
        pro,
        sheets,
        board,
    }
}

impl Loaded {
    fn docs<'a>(
        &'a self,
        sheets: &'a [(&'a str, &'a metaclaw_kicad::Document)],
    ) -> ProjectDocuments<'a> {
        ProjectDocuments {
            name: &self.name,
            project_file: self.pro.as_deref(),
            root_schematic: None,
            sheets,
            board: self.board.as_ref(),
        }
    }
}

fn sheet_refs(l: &Loaded) -> Vec<(&str, &metaclaw_kicad::Document)> {
    l.sheets.iter().map(|(p, d)| (p.as_str(), d)).collect()
}

// ------------------------------------------------------------------------------------------------ fixture

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kicad/adapter_small")
}

#[test]
fn fixture_export_links_and_netlist() {
    let l = load(&fixture(), "adapter_small");
    let refs = sheet_refs(&l);
    let docs = l.docs(&refs);
    let prepared = prepare(&docs).unwrap();
    let k = prepared.schematic.as_ref().unwrap();
    // root first, then the two instances of the child sheet
    assert_eq!(k.sheets.len(), 3);
    assert_eq!(k.sheets[0].path, "/");
    assert_eq!(k.sheets[1].path_names, "/Ch1/");
    assert_eq!(k.sheets[2].path_names, "/Ch2/");
    let p = prepared.sch_project.as_ref().unwrap();
    let kicad = metaclaw_kicad_sch::build_netlist(p);
    // the schematic crate's netlist is KiCad's (kicad-cli's netlist of the fixture is kept beside it)
    let reference =
        metaclaw_kicad::parse_bytes(&std::fs::read(fixture().join("kicad.net")).unwrap()).unwrap();
    let reference = metaclaw_kicad_sch::read_kicad_netlist(&reference).unwrap();
    assert!(metaclaw_kicad_sch::compare(&kicad, &reference, 10).exact());
    let implied = implied_netlist(k, &SchematicOptions::default());
    let c = compare_netlists(&implied, &kicad);
    println!("fixture netlist comparison: {c:?}");
    assert_eq!(c.kicad_nets, 6);
    assert!(c.exact(), "{c:?}");
    // every footprint finds its symbol
    let out = export_altium_project(&docs, &ExportOptions::default()).unwrap();
    println!("fixture counts {:?}", out.counts);
    assert_eq!(out.counts.unlinked, 0);
    assert_eq!(out.counts.linked, out.counts.board_components);
    let names: Vec<&str> = out.files.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "adapter_small.PrjPcb",
            "adapter_small.SchDoc",
            "child_1.SchDoc",
            "child_2.SchDoc",
            "adapter_small.PcbDoc"
        ]
    );
    // the PCB components carry the schematic ids of their symbols
    let pcb = &out.files.last().unwrap().1;
    let recs = records::parse(pcb);
    let srcs: HashSet<String> = recs
        .iter()
        .filter(|r| r.get("RECORD") == Some("Component"))
        .filter_map(|r| r.get("SOURCEUNIQUEID").map(str::to_string))
        .collect();
    assert_eq!(srcs.len(), out.counts.board_components);
    assert!(srcs.iter().all(|s| s.starts_with('\\')));
    // deterministic for a seed, different for another seed
    let again = export_altium_project(&docs, &ExportOptions::default()).unwrap();
    assert_eq!(out.files, again.files);
    let other = export_altium_project(
        &docs,
        &ExportOptions {
            ids: IdentifierSource::Seeded { seed: 7 },
            ..Default::default()
        },
    )
    .unwrap();
    assert_ne!(out.files[0].1, other.files[0].1);
}

#[test]
fn fixture_board_fields() {
    let l = load(&fixture(), "adapter_small");
    let doc = l.board.as_ref().unwrap();
    let mut b = metaclaw_kicad_pcb::Board::build(doc).unwrap();
    let rules = metaclaw_kicad_pcb::ProjectRules::parse(l.pro.as_deref().unwrap()).unwrap();
    b.apply_rules(&rules);
    let k = kicad_board_from_model(
        &b,
        doc,
        &BoardInputs {
            rules: Some(&rules),
            settings: None,
            name: "adapter_small",
        },
    );
    assert_eq!(k.footprints.len(), 6);
    let r1 = k.footprints.iter().find(|f| f.reference == "R1").unwrap();
    assert_eq!(r1.side, "top");
    assert_eq!(r1.pads.len(), 2);
    assert!(
        r1.body_height_mm.is_some(),
        "body height from the board crate"
    );
    // the 0402 chip height of the board crate's table, not the writer's 0.3 x rule
    assert!((r1.body_height_mm.unwrap() - 0.5).abs() < 1e-9);
    let r3 = k.footprints.iter().find(|f| f.reference == "R3").unwrap();
    assert_eq!(r3.side, "bottom");
    assert_eq!(r3.rotation, -90.0);
    assert!(k.nets.contains(&"/Ch1/MID".to_string()));
    assert_eq!(k.tracks.len(), 1);
    assert_eq!(k.vias.len(), 1);
    assert_eq!(k.zones.len(), 1);
    assert_eq!(k.outline.len(), 1);
    assert_eq!(k.outline[0].outer.len(), 4);
    let conv = convert_board(&k, &BoardOptions::default()).unwrap();
    assert_eq!(conv.board.components.len(), 6);
}

#[test]
fn fixture_schematic_flattening() {
    let l = load(&fixture(), "adapter_small");
    let refs = sheet_refs(&l);
    let p = metaclaw_kicad_sch::Project::build(
        "adapter_small.kicad_sch",
        refs.iter().map(|(a, b)| (*a, *b)),
    )
    .unwrap();
    let (k, skips) = kicad_schematic_from_project(&p, "adapter_small");
    println!("skips {:?}", skips.counts);
    let ch1 = &k.sheets[1];
    let ch2 = &k.sheets[2];
    // per-instance references
    let r1: Vec<&str> = ch1
        .symbols
        .iter()
        .filter(|s| !s.power)
        .map(|s| s.reference.as_str())
        .collect();
    let r2: Vec<&str> = ch2
        .symbols
        .iter()
        .filter(|s| !s.power)
        .map(|s| s.reference.as_str())
        .collect();
    assert_ne!(r1, r2);
    // symbol bodies and pins come from lib_symbols
    let s = ch1.symbols.iter().find(|s| !s.power).unwrap();
    assert!(!s.body.is_empty());
    assert_eq!(s.pins.len(), 2);
    // sheet symbols point to the instances
    assert_eq!(k.sheets[0].sheet_symbols.len(), 2);
    assert_eq!(k.sheets[0].sheet_symbols[0].child_path, ch1.path);
    assert!(!k.sheets[0].sheet_symbols[0].pins.is_empty());
}

fn note_codes(o: &ExportOutput) -> Vec<String> {
    o.notes.iter().map(|n| n.code.clone()).collect()
}

fn file_names(o: &ExportOutput) -> Vec<String> {
    o.files.iter().map(|(p, _)| p.clone()).collect()
}

/// Hostile inputs through the one export function: an error or notes as data, never a panic (review 2026-11-15).
#[test]
fn hostile_project_inputs_error_or_note_never_panic() {
    let l = load(&fixture(), "adapter_small");
    let all = sheet_refs(&l);
    let opt = ExportOptions::default();

    // 1. a project with a missing sheet file: the root names child.kicad_sch, which is not among the documents
    let root_only: Vec<_> = all
        .iter()
        .filter(|(p, _)| *p == "adapter_small.kicad_sch")
        .cloned()
        .collect();
    assert_eq!(root_only.len(), 1);
    let e = export_altium_project(&l.docs(&root_only), &opt).unwrap_err();
    println!("missing sheet file: {e}");
    assert_eq!(e.stage, "schematic");
    assert!(e.message.contains("child.kicad_sch"), "{e}");

    // 2. a board without a schematic: the board-only project and a note that says so
    let out = export_altium_project(&l.docs(&[]), &opt).unwrap();
    println!("board only: {:?} {:?}", file_names(&out), out.counts);
    assert_eq!(
        file_names(&out),
        ["adapter_small.PrjPcb", "adapter_small.PcbDoc"]
    );
    assert!(note_codes(&out).contains(&"project.no_schematic".to_string()));
    assert!(!note_codes(&out).contains(&"link.unmatched".to_string()));
    assert_eq!(
        (out.counts.sheets, out.counts.linked, out.counts.unlinked),
        (0, 0, 0)
    );
    assert_eq!(out.counts.board_components, 6);
    let prj = String::from_utf8_lossy(&out.files[0].1).to_string();
    assert!(prj.contains("DocumentPath=adapter_small.PcbDoc") && !prj.contains(".SchDoc"));

    // 3. a schematic without a board: the sheets only and a note that says so
    let mut docs = l.docs(&all);
    docs.board = None;
    let out = export_altium_project(&docs, &opt).unwrap();
    println!("schematic only: {:?} {:?}", file_names(&out), out.counts);
    assert_eq!(
        file_names(&out),
        [
            "adapter_small.PrjPcb",
            "adapter_small.SchDoc",
            "child_1.SchDoc",
            "child_2.SchDoc"
        ]
    );
    assert!(note_codes(&out).contains(&"project.no_board".to_string()));
    assert_eq!(out.counts.board_components, 0);
    let prj = String::from_utf8_lossy(&out.files[0].1).to_string();
    assert!(!prj.contains(".PcbDoc"));

    // neither a schematic nor a board: an error, not an empty project
    let mut docs = l.docs(&[]);
    docs.board = None;
    let e = export_altium_project(&docs, &opt).unwrap_err();
    println!("nothing: {e}");
    assert_eq!(e.stage, "input");

    // the root schematic is not among the sheets (only the child given)
    let child_only: Vec<_> = all
        .iter()
        .filter(|(p, _)| *p == "child.kicad_sch")
        .cloned()
        .collect();
    let e = export_altium_project(&l.docs(&child_only), &opt).unwrap_err();
    println!("root missing: {e}");
    assert_eq!(e.stage, "schematic");

    // a project file that is not JSON, and JSON of another shape: an error or KiCad's defaults, no panic
    for text in [
        "not json at all {",
        "[1, 2, 3]",
        r#"{"board": 7, "net_settings": "x"}"#,
        "",
    ] {
        let mut docs = l.docs(&all);
        docs.project_file = Some(text);
        match export_altium_project(&docs, &opt) {
            Ok(o) => println!(
                "project file {text:?}: exported {} files, {} notes",
                o.files.len(),
                o.notes.len()
            ),
            Err(e) => println!("project file {text:?}: {e}"),
        }
    }

    // a board document handed over as the root sheet and a sheet as the board: an error that names the stage
    let board_doc = l.board.as_ref().unwrap();
    let swapped = [("adapter_small.kicad_sch", board_doc)];
    let mut docs = l.docs(&swapped);
    docs.board = Some(all[0].1);
    let e = export_altium_project(&docs, &opt).unwrap_err();
    println!("swapped documents: {e}");

    // a project name that is not a file name: refused, or cleaned; never written as a path
    let mut docs = l.docs(&all);
    docs.name = "../evil|name";
    docs.root_schematic = Some("adapter_small.kicad_sch");
    match export_altium_project(&docs, &opt) {
        Ok(o) => {
            println!("hostile name: files {:?}", file_names(&o));
            assert!(
                file_names(&o).iter().all(|n| !n.contains("..")
                    && !n.contains('/')
                    && !n.contains('\\')
                    && !n.contains('|')),
                "{:?}",
                file_names(&o)
            );
        }
        Err(e) => println!("hostile name: {e}"),
    }
}

/// KiCad's rule for a symbol field's drawn angle and justification (`field_placement`).
#[test]
fn field_placement_follows_kicad() {
    use metaclaw_kicad_altium::adapter::field_placement;
    use metaclaw_kicad_altium::kicad_sch::altium_justification;
    use metaclaw_kicad_sch::{Mirror, Transform};
    let l = load(&fixture(), "adapter_small");
    let refs = sheet_refs(&l);
    let p = metaclaw_kicad_sch::Project::build(
        "adapter_small.kicad_sch",
        refs.iter().map(|(a, b)| (*a, *b)),
    )
    .unwrap();
    let sch = p.schematic(1);
    let mut f = sch
        .symbols
        .iter()
        .find(|s| !s.fields.is_empty())
        .unwrap()
        .fields[0]
        .clone();
    let mut at = |angle: f64, h: i8, v: i8, rot: f64, mirror: Option<Mirror>| {
        f.angle = angle;
        f.style.h_justify = h;
        f.style.v_justify = v;
        field_placement(&f, &Transform::of(rot, mirror))
    };
    // KiCad's default field: centred, stays centred under every transform; it turns with the symbol
    assert_eq!(at(0.0, 0, 0, 0.0, None), (0.0, 0, 0));
    assert_eq!(at(0.0, 0, 0, 90.0, None), (90.0, 0, 0));
    assert_eq!(at(90.0, 0, 0, 90.0, None), (0.0, 0, 0));
    assert_eq!(at(0.0, 0, 0, 180.0, Some(Mirror::Y)), (0.0, 0, 0));
    // left / bottom on an unrotated symbol: as stored
    assert_eq!(at(0.0, -1, 1, 0.0, None), (0.0, -1, 1));
    // a symbol turned by 180 flips both; mirrored about the vertical axis flips left and right only
    assert_eq!(at(0.0, -1, 1, 180.0, None), (0.0, 1, -1));
    assert_eq!(at(0.0, -1, 1, 0.0, Some(Mirror::Y)), (0.0, 1, 1));
    assert_eq!(at(0.0, -1, 1, 0.0, Some(Mirror::X)), (0.0, -1, -1));
    // every combination gives a drawn angle of 0 or 90, and a centred axis stays centred
    for angle in [0.0, 90.0] {
        for rot in [0.0, 90.0, 180.0, 270.0] {
            for m in [None, Some(Mirror::X), Some(Mirror::Y)] {
                for h in -1..=1 {
                    for v in -1..=1 {
                        let (a, eh, ev) = at(angle, h, v, rot, m);
                        assert!(a == 0.0 || a == 90.0);
                        assert_eq!(eh == 0, h == 0);
                        assert_eq!(ev == 0, v == 0);
                        assert!(altium_justification(eh, ev) <= 8);
                    }
                }
            }
        }
    }
    assert_eq!(altium_justification(-1, 1), 0);
    assert_eq!(altium_justification(0, 0), 4);
    assert_eq!(altium_justification(1, -1), 8);
}

/// The fixture with one text replaced (exactly one occurrence, or the test's premise is gone).
fn replaced(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "fixture text {from:?}");
    text.replace(from, to)
}

fn fixture_text(file: &str) -> String {
    // the same text whether the checkout has LF or CRLF line ends
    std::fs::read_to_string(fixture().join(file))
        .unwrap()
        .replace("\r\n", "\n")
}

fn doc(text: &str) -> metaclaw_kicad::Document {
    metaclaw_kicad::parse_bytes(text.as_bytes()).unwrap()
}

fn area_of(polys: &[KPoly]) -> f64 {
    polys.iter().map(poly_area).sum()
}

/// Hostile and edge inputs for the sheet polish of 2026-11-15 through the one export function (polish review):
/// zero-size text, a label of 200 characters, a part that is DNP and excluded from the BOM and from the board, and
/// custom pads whose primitives lie apart or cross themselves. An error or notes as data, never a panic, and no
/// copper lost without a word.
#[test]
fn hostile_polish_inputs_error_or_note_never_panic() {
    let opt = ExportOptions::default();
    let long = "N".repeat(200);
    // ---- schematic: R2 / R3 (child sheet, used twice) not fitted, out of the BOM and off the board; its value,
    // its pin numbers and a label with text of height 0; a local label of 200 characters
    let child = fixture_text("child.kicad_sch");
    let child = replaced(
        &child,
        "(symbol (lib_id \"Device:R\") (at 63.5 50.8 0) (unit 1) (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp no)",
        "(symbol (lib_id \"Device:R\") (at 63.5 50.8 0) (unit 1) (exclude_from_sim no) (in_bom no) (on_board no) (dnp yes)",
    );
    let child = replaced(
        &child,
        "(property \"Value\" \"1k\" (at 60.96 50.8 0) (effects (font (size 1.27 1.27))))",
        "(property \"Value\" \"1k\" (at 60.96 50.8 0) (effects (font (size 0 0))))",
    );
    let child = replaced(
        &child,
        "(label \"MID\" (at 88.9 46.99 0) (effects (font (size 1.27 1.27))",
        "(label \"MID\" (at 88.9 46.99 0) (effects (font (size 0 0))",
    );
    let child = replaced(
        &child,
        "(label \"MID\" (at 63.5 54.61 0)",
        &format!("(label \"{long}\" (at 63.5 54.61 0)"),
    );
    // every pin number of the library resistor in text of height 0
    let child = child.replace(
        "(number \"1\"\n\t\t\t\t\t\t(effects\n\t\t\t\t\t\t\t(font\n\t\t\t\t\t\t\t\t(size 1.27 1.27)",
        "(number \"1\"\n\t\t\t\t\t\t(effects\n\t\t\t\t\t\t\t(font\n\t\t\t\t\t\t\t\t(size 0 0)",
    );
    assert!(child.contains("(size 0 0)\n"), "library pin text replaced");
    let root = fixture_text("adapter_small.kicad_sch");
    let (root_doc, child_doc) = (doc(&root), doc(&child));
    let sheets = [
        ("adapter_small.kicad_sch", &root_doc),
        ("child.kicad_sch", &child_doc),
    ];
    let l = load(&fixture(), "adapter_small");
    let out = export_altium_project(&l.docs(&sheets), &opt).unwrap();
    println!("hostile schematic: {:?}", out.counts);
    for n in &out.notes {
        println!("  note {} [{}] {}", n.code, n.item, n.text);
    }
    let file = |name: &str| -> String {
        let bytes = &out.files.iter().find(|(p, _)| p == name).unwrap().1;
        bytes.iter().map(|&b| b as char).collect()
    };
    for name in ["child_1.SchDoc", "child_2.SchDoc"] {
        let text = file(name);
        let recs = records::parse(text.as_bytes());
        // every font of the sheet has a size Altium can draw, and every font id names one of them
        let head = recs.iter().find(|r| r.get("RECORD") == Some("31")).unwrap();
        let fonts: usize = head.get("FONTIDCOUNT").unwrap().parse().unwrap();
        for k in 1..=fonts {
            let size: u32 = head.get(&format!("SIZE{k}")).unwrap().parse().unwrap();
            assert!((1..=400).contains(&size), "{name} font {k} size {size}");
        }
        for r in &recs {
            for key in ["FONTID", "Name_CustomFontID", "Designator_CustomFontID"] {
                if let Some(id) = r.get(key) {
                    let id: usize = id.parse().unwrap();
                    assert!((1..=fonts).contains(&id), "{name} {key}={id} of {fonts}");
                }
            }
        }
        // the 200 characters arrive whole, behind the instance path
        let label = recs
            .iter()
            .find(|r| {
                r.get("RECORD") == Some("25") && r.get("TEXT").is_some_and(|t| t.ends_with(&long))
            })
            .unwrap_or_else(|| panic!("{name}: the long label"));
        assert!(label.get("TEXT").unwrap().len() > 200);
        // the part off the board and out of the BOM is Altium's "Graphical" kind, crossed out
        let part = recs
            .iter()
            .find(|r| r.get("RECORD") == Some("1") && r.get("COMPONENTKIND").is_some())
            .unwrap_or_else(|| panic!("{name}: a component with a kind"));
        assert_eq!(part.get("COMPONENTKIND"), Some("2"), "{name}");
        assert_eq!(part.get("COMPONENTKINDVERSION2"), None, "{name}");
        let crosses = recs
            .iter()
            .filter(|r| r.get("RECORD") == Some("13") && r.get("COLOR") == Some("255"))
            .count();
        assert_eq!(crosses, 2, "{name}: the DNP cross");
    }
    // not fitted in the variant, once per designator; the board still has the footprints, which the notes say
    let prj = String::from_utf8_lossy(&out.files[0].1).to_string();
    assert!(prj.contains("VariationCount=2"), "{prj}");
    assert!(prj.contains("Designator=R2|") && prj.contains("Designator=R3|"));
    let off_board: Vec<&str> = out
        .notes
        .iter()
        .filter(|n| n.text.contains("excluded from the board"))
        .map(|n| n.text.as_str())
        .collect();
    assert_eq!(off_board.len(), 1, "{:?}", out.notes);
    assert!(off_board[0].contains("R2") && off_board[0].contains("R3"));

    // ---- board: custom pads. (a) two primitives far from the anchor and from each other: three pieces of copper;
    // (b) a primitive that crosses itself (a bow tie) beside a plain one; (c) primitives that touch in one point
    let board = fixture_text("adapter_small.kicad_pcb");
    let custom = |number: &str, x: f64, prims: &str| {
        format!(
            "(pad \"{number}\" smd custom (at {x} 3) (size 0.4 0.4) (layers \"F.Cu\" \"F.Mask\" \"F.Paste\") \
             (options (clearance outline) (anchor rect)) (primitives {prims}) (net \"GND\") \
             (uuid \"b0000000-0000-4000-8000-0000000009{number}\"))\n\t\t(embedded_fonts no)"
        )
    };
    let poly = |pts: &[(f64, f64)]| {
        let pts: String = pts.iter().map(|(x, y)| format!("(xy {x} {y}) ")).collect();
        format!("(gr_poly (pts {pts}) (width 0) (fill yes))")
    };
    let apart = [
        poly(&[(2.0, -0.5), (3.0, -0.5), (3.0, 0.5), (2.0, 0.5)]),
        poly(&[(-3.0, -0.5), (-2.0, -0.5), (-2.0, 0.5), (-3.0, 0.5)]),
    ]
    .concat();
    let bow_tie = [
        poly(&[(1.0, 0.0), (2.0, 1.0), (2.0, 0.0), (1.0, 1.0)]),
        poly(&[(-0.1, -1.0), (0.1, -1.0), (0.1, 1.0), (-0.1, 1.0)]),
    ]
    .concat();
    let corner = [
        poly(&[(0.2, 0.2), (1.0, 0.2), (1.0, 1.0), (0.2, 1.0)]),
        poly(&[(-1.0, -1.0), (-0.2, -1.0), (-0.2, -0.2), (-1.0, -0.2)]),
    ]
    .concat();
    for (what, prims, pieces, min_area) in [
        ("apart", apart.as_str(), Some(3), 0.16 + 1.0 + 1.0),
        // anchor 0.16 + bar 0.4 - their overlap 0.08 + the bow tie's two triangles of 0.25 (signed area 0)
        (
            "bow tie",
            bow_tie.as_str(),
            Some(3),
            0.16 + 0.4 - 0.08 + 0.5,
        ),
        ("corner touch", corner.as_str(), None, 0.16 + 0.64 + 0.64),
    ] {
        // the pad is added to footprint R1 (first `(embedded_fonts no)` of a footprint)
        let at = board.find("\t\t(embedded_fonts no)\n\t)").unwrap();
        let text = format!(
            "{}\t\t{}{}",
            &board[..at],
            custom("7", 0.0, prims),
            &board[at + "\t\t(embedded_fonts no)".len()..]
        );
        let board_doc = doc(&text);
        let all = sheet_refs(&l);
        let mut docs = l.docs(&all);
        docs.board = Some(&board_doc);
        let prepared = prepare(&docs).unwrap();
        let kb = prepared.board.as_ref().unwrap();
        let pad = kb
            .footprints
            .iter()
            .flat_map(|f| f.pads.iter())
            .find(|p| p.number == "7")
            .unwrap_or_else(|| panic!("{what}: pad 7"));
        let area = area_of(&pad.polygon);
        println!(
            "custom pad, {what}: {} pieces, area {area:.4} mm2 (at least {min_area:.4})",
            pad.polygon.len()
        );
        if let Some(n) = pieces {
            assert_eq!(pad.polygon.len(), n, "{what}: pieces kept apart");
        }
        assert!(
            area >= min_area - 1e-6,
            "{what}: copper lost ({area} < {min_area})"
        );
        for p in &pad.polygon {
            assert!(p.outer.len() >= 3);
            assert!(p.outer.iter().all(|q| q[0].is_finite() && q[1].is_finite()));
        }
        let out = export_altium_project(&docs, &opt).unwrap();
        let pcb = &out.files.last().unwrap().1;
        assert!(out.files.last().unwrap().0.ends_with(".PcbDoc"));
        let regions = records::parse(pcb)
            .iter()
            .filter(|r| r.get("RECORD") == Some("Region") && r.get("LAYER") == Some("TOP"))
            .count();
        println!("  exported: {regions} copper regions on TOP");
        assert!(regions >= pad.polygon.len());
    }
}

/// KiCad's ERC severities (polish review, 2026-11-15): nothing is translated, whatever the project sets, and what it
/// sets is named in a note; a project without an "erc" section, with an empty table and with a set table all give
/// the same `.PrjPcb`, without an `[Electrical Rules Check]` section (Altium's defaults).
#[test]
fn erc_severities_are_named_not_translated() {
    use metaclaw_kicad_altium::adapter::erc_severities_set;
    let l = load(&fixture(), "adapter_small");
    let all = sheet_refs(&l);
    let opt = ExportOptions::default();
    let pro: serde_json::Value = serde_json::from_str(l.pro.as_deref().unwrap()).unwrap();
    assert!(
        pro.get("erc").is_none(),
        "the fixture sets no ERC severities"
    );
    let with = |erc: Option<serde_json::Value>| {
        let mut v = pro.clone();
        if let Some(e) = erc {
            v.as_object_mut().unwrap().insert("erc".into(), e);
        }
        serde_json::to_string(&v).unwrap()
    };
    let none = with(None);
    let empty = with(Some(serde_json::json!({ "rule_severities": {} })));
    let set = with(Some(serde_json::json!({
        "rule_severities": { "pin_not_driven": "ignore", "label_dangling": "warning", "odd": 7 }
    })));
    assert_eq!(erc_severities_set(&none), None);
    assert_eq!(erc_severities_set(&empty), Some(vec![]));
    assert_eq!(erc_severities_set("not json"), None);
    assert_eq!(erc_severities_set("[1]"), None);
    assert_eq!(
        erc_severities_set(&set).unwrap(),
        [
            ("label_dangling".to_string(), "warning".to_string()),
            ("odd".to_string(), "7".to_string()),
            ("pin_not_driven".to_string(), "ignore".to_string()),
        ]
    );
    let mut prj: Vec<Vec<u8>> = Vec::new();
    for (text, named) in [(&none, 0), (&empty, 0), (&set, 1)] {
        let mut docs = l.docs(&all);
        docs.project_file = Some(text);
        let out = export_altium_project(&docs, &opt).unwrap();
        let notes: Vec<&str> = out
            .notes
            .iter()
            .filter(|n| n.code == "project.skipped")
            .map(|n| n.text.as_str())
            .collect();
        assert_eq!(notes.len(), named, "{notes:?}");
        if named == 1 {
            assert!(notes[0].starts_with("3 ERC severities"), "{}", notes[0]);
            assert!(notes[0].contains("pin_not_driven = ignore"), "{}", notes[0]);
        }
        let text = String::from_utf8_lossy(&out.files[0].1).to_string();
        for section in [
            "[Electrical Rules Check]",
            "[ERC Connection Matrix]",
            "[Modification Levels]",
            "[Difference Levels]",
        ] {
            assert!(!text.contains(section), "{section}");
        }
        prj.push(out.files[0].1.clone());
    }
    assert!(
        prj[0] == prj[1] && prj[1] == prj[2],
        "one .PrjPcb whatever the ERC table"
    );
}

// ------------------------------------------------------------------------------------------- reference

fn kicad_python() -> Option<PathBuf> {
    let root = std::env::var_os("KICAD_ROOT")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA").map(|d| PathBuf::from(d).join("Programs/KiCad/10.0"))
        })?;
    let p = root.join("bin/python.exe");
    p.exists().then_some(p)
}

/// pcbnew's KicadBoard of a reference board.
fn pcbnew_board(rx: &Path, name: &str) -> Result<KicadBoard, String> {
    if let Ok(dir) = std::env::var("METACLAW_BOARD_JSON_DIR") {
        let p = Path::new(&dir).join(format!("{name}.board.json"));
        let t = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        return metaclaw_kicad_altium::kicad_board_from_json(&t).map_err(|e| e.to_string());
    }
    let py = kicad_python().ok_or("KiCad 10's python not found")?;
    let tmp = std::env::temp_dir().join(format!(
        "metaclaw-altium-adapter-{}-{name}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    for ext in ["kicad_pcb", "kicad_pro"] {
        std::fs::copy(
            rx.join(name).join(format!("{name}.{ext}")),
            tmp.join(format!("{name}.{ext}")),
        )
        .map_err(|e| e.to_string())?;
    }
    let script = repo().join("scripts/altium_verify/kicad_board_json.py");
    let out = tmp.join(format!("{name}.board.json"));
    let st = std::process::Command::new(&py)
        .arg(&script)
        .arg(tmp.join(format!("{name}.kicad_pcb")))
        .arg("-o")
        .arg(&out)
        .output()
        .map_err(|e| e.to_string())?;
    if !st.status.success() {
        return Err(format!(
            "pcbnew dump failed: {}",
            String::from_utf8_lossy(&st.stderr)
        ));
    }
    let t = std::fs::read_to_string(&out).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&tmp);
    metaclaw_kicad_altium::kicad_board_from_json(&t).map_err(|e| e.to_string())
}

/// Difference classes and their counts.
#[derive(Default)]
struct Diffs {
    classes: BTreeMap<String, (usize, String)>,
    compared: BTreeMap<&'static str, usize>,
}

impl Diffs {
    fn add(&mut self, class: &str, example: String) {
        let e = self
            .classes
            .entry(class.to_string())
            .or_insert((0, example));
        e.0 += 1;
    }
    fn n(&mut self, what: &'static str) {
        *self.compared.entry(what).or_insert(0) += 1;
    }
}

const NM: f64 = 1.0e-6;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}
fn pt_close(a: Mm, b: Mm) -> bool {
    close(a[0], b[0], NM * 1.01) && close(a[1], b[1], NM * 1.01)
}
fn ang_eq(a: f64, b: f64) -> bool {
    let d = (a - b).rem_euclid(360.0);
    d < 1e-6 || (360.0 - d) < 1e-6
}

fn ring_area(r: &[Mm]) -> f64 {
    let n = r.len();
    let mut s = 0.0;
    for i in 0..n {
        let (a, b) = (r[i], r[(i + 1) % n]);
        s += a[0] * b[1] - b[0] * a[1];
    }
    s / 2.0
}

fn poly_area(p: &KPoly) -> f64 {
    ring_area(&p.outer).abs() - p.holes.iter().map(|h| ring_area(h).abs()).sum::<f64>()
}

fn bbox(ps: &[KPoly]) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in ps {
        for q in &p.outer {
            b[0] = b[0].min(q[0]);
            b[1] = b[1].min(q[1]);
            b[2] = b[2].max(q[0]);
            b[3] = b[3].max(q[1]);
        }
    }
    b
}

/// Rings equal as cyclic vertex lists (either direction), positions within 1 nm, consecutive repeats ignored.
fn ring_eq(a: &[Mm], b: &[Mm]) -> bool {
    let clean = |r: &[Mm]| {
        let mut v: Vec<Mm> = Vec::new();
        for p in r {
            if v.last().is_none_or(|l| !pt_close(*l, *p)) {
                v.push(*p);
            }
        }
        while v.len() > 1 && pt_close(v[0], *v.last().unwrap()) {
            v.pop();
        }
        v
    };
    let (a, b) = (clean(a), clean(b));
    if a.len() != b.len() {
        return false;
    }
    if a.is_empty() {
        return true;
    }
    let n = a.len();
    for start in 0..n {
        if pt_close(a[0], b[start]) {
            if (0..n).all(|i| pt_close(a[i], b[(start + i) % n])) {
                return true;
            }
            if (0..n).all(|i| pt_close(a[i], b[(start + n - i) % n])) {
                return true;
            }
        }
    }
    false
}

fn polys_eq(a: &[KPoly], b: &[KPoly]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            ring_eq(&x.outer, &y.outer)
                && x.holes.len() == y.holes.len()
                && x.holes.iter().zip(&y.holes).all(|(h, g)| ring_eq(h, g))
        })
}

fn set_of(v: &[String]) -> Vec<String> {
    let mut s = v.to_vec();
    s.sort();
    s.dedup();
    s
}

/// Layers of a pad without pcbnew's copper layers the board does not have (`*.Cu` is all 32 copper layers there).
fn pad_layers_on_board(v: &[String], copper: &HashSet<String>) -> Vec<String> {
    set_of(
        &v.iter()
            .filter(|l| !l.ends_with(".Cu") || copper.contains(*l))
            .cloned()
            .collect::<Vec<_>>(),
    )
}

fn compare_text(d: &mut Diffs, what: &str, a: &KText, p: &KText) {
    d.n("texts");
    if a.layer != p.layer {
        d.add(
            &format!("{what} layer"),
            format!("{} vs {}", a.layer, p.layer),
        );
    }
    if a.text != p.text {
        d.add(
            &format!("{what} text"),
            format!("{:?} vs {:?}", a.text, p.text),
        );
    }
    if !pt_close(a.at, p.at) {
        d.add(
            &format!("{what} position"),
            format!("{:?} vs {:?}", a.at, p.at),
        );
    }
    if !ang_eq(a.rotation, p.rotation) {
        d.add(
            &format!("{what} rotation"),
            format!("{} vs {}", a.rotation, p.rotation),
        );
    } else if a.rotation != p.rotation {
        d.add(
            &format!("{what} rotation written differently (same angle)"),
            format!("{} vs {}", a.rotation, p.rotation),
        );
    }
    if !close(a.height, p.height, NM) || !close(a.width, p.width, NM) {
        d.add(
            &format!("{what} size"),
            format!("{}x{} vs {}x{}", a.width, a.height, p.width, p.height),
        );
    }
    if !close(a.thickness, p.thickness, NM) {
        d.add(
            &format!("{what} thickness"),
            format!("{} vs {}", a.thickness, p.thickness),
        );
    }
    if a.mirrored != p.mirrored {
        d.add(&format!("{what} mirrored"), String::new());
    }
    if a.role != p.role {
        d.add(&format!("{what} role"), format!("{} vs {}", a.role, p.role));
    }
    if a.visible != p.visible {
        d.add(
            &format!("{what} visible"),
            format!("{} vs {} ({:?})", a.visible, p.visible, a.text),
        );
    }
    match (a.bbox, p.bbox) {
        (Some(x), Some(y)) => {
            let c = |b: [f64; 4]| [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
            let (ca, cp) = (c(x), c(y));
            let dist = ((ca[0] - cp[0]).powi(2) + (ca[1] - cp[1]).powi(2)).sqrt();
            d.add(
                &format!("{what} drawn box (pcbnew measures glyphs; the adapter estimates)"),
                String::new(),
            );
            let key = format!(
                "{what} drawn-box centre off by more than 0.1 x height or 2 % of the width"
            );
            if dist > (0.1 * p.height).max(0.02 * (y[2] - y[0])).max(0.01) {
                d.add(&key, format!("{:?}: {:.4} mm", a.text, dist));
            }
        }
        (None, None) => {}
        _ => d.add(
            &format!("{what} drawn box present on one side"),
            String::new(),
        ),
    }
}

fn compare_graphic(d: &mut Diffs, what: &str, a: &KGraphic, p: &KGraphic) {
    d.n("graphics");
    if a.layer != p.layer || a.kind != p.kind {
        d.add(
            &format!("{what} layer / kind"),
            format!("{}/{} vs {}/{}", a.layer, a.kind, p.layer, p.kind),
        );
        return;
    }
    if !close(a.width, p.width, NM) {
        d.add(
            &format!("{what} width"),
            format!("{} vs {}", a.width, p.width),
        );
    }
    if a.filled != p.filled {
        d.add(
            &format!("{what} filled"),
            format!("{} vs {}", a.filled, p.filled),
        );
    }
    if a.net != p.net {
        d.add(
            &format!("{what} net"),
            format!("{:?} vs {:?}", a.net, p.net),
        );
    }
    match a.kind.as_str() {
        "segment" => {
            if !(pt_close(a.start, p.start) && pt_close(a.end, p.end)) {
                d.add(
                    &format!("{what} segment ends"),
                    format!("{:?}-{:?} vs {:?}-{:?}", a.start, a.end, p.start, p.end),
                );
            }
        }
        "rect" => {
            if !ring_eq(&a.corners, &p.corners) {
                d.add(
                    &format!("{what} rect corners"),
                    format!("{:?} vs {:?}", a.corners, p.corners),
                );
            } else if !(pt_close(a.start, p.start) && pt_close(a.end, p.end)) {
                d.add(
                    &format!("{what} rect start / end order (pcbnew keeps the file's corner order; same rectangle)"),
                    String::new(),
                );
            }
        }
        "circle" => {
            if !pt_close(a.center, p.center) || !close(a.radius, p.radius, NM * 1.5) {
                d.add(
                    &format!("{what} circle"),
                    format!(
                        "{:?} r {} vs {:?} r {}",
                        a.center, a.radius, p.center, p.radius
                    ),
                );
            }
        }
        "arc" => {
            if !(pt_close(a.start, p.start) && pt_close(a.end, p.end))
                || !(close(a.mid[0], p.mid[0], 2e-6) && close(a.mid[1], p.mid[1], 2e-6))
            {
                d.add(
                    &format!("{what} arc points"),
                    format!(
                        "{:?} vs {:?}",
                        (a.start, a.mid, a.end),
                        (p.start, p.mid, p.end)
                    ),
                );
            }
        }
        _ => {
            if !polys_eq(&a.polys, &p.polys) {
                d.add(
                    &format!("{what} polygon points"),
                    format!("{} vs {} rings", a.polys.len(), p.polys.len()),
                );
            }
        }
    }
}

fn compare_zone(d: &mut Diffs, a: &KZone, p: &KZone) {
    d.n("zones");
    let tag = format!("{:?} {:?}", p.name, p.footprint);
    if a.name != p.name || a.net != p.net || a.footprint != p.footprint {
        d.add(
            "zone name / net / owner",
            format!("{tag}: {:?}/{:?}/{:?}", a.name, a.net, a.footprint),
        );
    }
    if set_of(&a.layers) != set_of(&p.layers) {
        d.add(
            "zone layers",
            format!("{tag}: {:?} vs {:?}", a.layers, p.layers),
        );
    } else if a.layers != p.layers {
        d.add("zone layer order", tag.clone());
    }
    if a.priority != p.priority {
        d.add(
            "zone priority",
            format!("{tag}: {} vs {}", a.priority, p.priority),
        );
    }
    if !close(a.min_thickness_mm, p.min_thickness_mm, NM) {
        d.add(
            "zone min thickness",
            format!("{tag}: {} vs {}", a.min_thickness_mm, p.min_thickness_mm),
        );
    }
    if a.keepout != p.keepout {
        d.add(
            "zone keep-out settings",
            format!("{tag}: {:?} vs {:?}", a.keepout, p.keepout),
        );
    }
    if !polys_eq(&a.outline, &p.outline) {
        d.add("zone outline", tag.clone());
    }
    let la: Vec<&String> = a.fills.keys().collect();
    let lp: Vec<&String> = p.fills.keys().collect();
    if la != lp {
        d.add("zone fill layers", format!("{tag}: {la:?} vs {lp:?}"));
        return;
    }
    for (l, fa) in &a.fills {
        let fp = &p.fills[l];
        d.n("fill polygons");
        if fa.len() != fp.len() {
            d.add(
                "zone fill polygon count",
                format!("{tag} {l}: {} vs {}", fa.len(), fp.len()),
            );
            continue;
        }
        for (x, y) in fa.iter().zip(fp) {
            if !ring_eq(&x.outer, &y.outer) || x.holes.len() != y.holes.len() {
                d.add("zone fill polygon points", format!("{tag} {l}"));
            }
        }
    }
}

fn compare_pad(d: &mut Diffs, fp: &str, a: &KPad, p: &KPad, copper: &HashSet<String>) {
    d.n("pads");
    let tag = format!("{fp}.{}", p.number);
    if a.number != p.number {
        d.add("pad number", tag.clone());
    }
    if a.net != p.net {
        d.add("pad net", format!("{tag}: {:?} vs {:?}", a.net, p.net));
    }
    if !pt_close(a.at, p.at) {
        d.add("pad position", format!("{tag}: {:?} vs {:?}", a.at, p.at));
    }
    if !ang_eq(a.orientation, p.orientation) {
        d.add(
            "pad orientation",
            format!("{tag}: {} vs {}", a.orientation, p.orientation),
        );
    } else if a.orientation != p.orientation {
        d.add(
            "pad orientation written differently (same angle)",
            format!("{tag}: {} vs {}", a.orientation, p.orientation),
        );
    }
    if a.shape != p.shape {
        d.add("pad shape", format!("{tag}: {} vs {}", a.shape, p.shape));
    }
    if !close(a.size[0], p.size[0], NM) || !close(a.size[1], p.size[1], NM) {
        d.add("pad size", format!("{tag}: {:?} vs {:?}", a.size, p.size));
    }
    if !close(a.roundrect_rratio, p.roundrect_rratio, 1e-9) {
        d.add(
            "pad corner ratio",
            format!("{tag}: {} vs {}", a.roundrect_rratio, p.roundrect_rratio),
        );
    }
    if a.attribute != p.attribute {
        d.add(
            "pad attribute",
            format!("{tag}: {} vs {}", a.attribute, p.attribute),
        );
    }
    let (la, lp) = (set_of(&a.layers), set_of(&p.layers));
    if la != lp {
        if pad_layers_on_board(&a.layers, copper) == pad_layers_on_board(&p.layers, copper) {
            d.add(
                "pad layers: pcbnew's *.Cu lists all 32 copper layers, the model the board's (same on the board)",
                tag.clone(),
            );
        } else {
            d.add("pad layers", format!("{tag}: {la:?} vs {lp:?}"));
        }
    } else if a.layers != p.layers {
        d.add("pad layer order", tag.clone());
    }
    if a.drill != p.drill {
        let same = match (&a.drill, &p.drill) {
            (Some(x), Some(y)) => {
                x.shape == y.shape
                    && close(x.size[0], y.size[0], NM)
                    && close(x.size[1], y.size[1], NM)
            }
            _ => false,
        };
        if !same {
            d.add(
                "pad drill",
                format!("{tag}: {:?} vs {:?}", a.drill, p.drill),
            );
        }
    }
    if !pt_close(a.offset, p.offset) {
        d.add(
            "pad offset",
            format!("{tag}: {:?} vs {:?}", a.offset, p.offset),
        );
    }
    if a.anchor_shape != p.anchor_shape {
        d.add(
            "pad anchor shape",
            format!("{tag}: {:?} vs {:?}", a.anchor_shape, p.anchor_shape),
        );
    }
    if a.mask_margin_mm.map(|v| (v * 1e6).round()) != p.mask_margin_mm.map(|v| (v * 1e6).round()) {
        d.add(
            "pad mask margin",
            format!("{tag}: {:?} vs {:?}", a.mask_margin_mm, p.mask_margin_mm),
        );
    }
    if a.paste_margin_mm.map(|v| (v * 1e6).round()) != p.paste_margin_mm.map(|v| (v * 1e6).round())
    {
        d.add(
            "pad paste margin",
            format!("{tag}: {:?} vs {:?}", a.paste_margin_mm, p.paste_margin_mm),
        );
    }
    if a.padstack_mode != p.padstack_mode {
        d.add(
            "pad padstack mode",
            format!("{tag}: {:?} vs {:?}", a.padstack_mode, p.padstack_mode),
        );
    }
    if a.polygon.is_empty() != p.polygon.is_empty() {
        d.add(
            "pad polygon present on one side",
            format!("{tag}: {} vs {}", a.polygon.len(), p.polygon.len()),
        );
    } else if !p.polygon.is_empty() {
        d.n("pad polygons");
        let (ba, bp) = (bbox(&a.polygon), bbox(&p.polygon));
        let tol = 0.006; // KiCad's 5 um maximum error each side
        let box_ok = (0..4).all(|i| close(ba[i], bp[i], tol));
        let area_a: f64 = a.polygon.iter().map(poly_area).sum();
        let area_p: f64 = p.polygon.iter().map(poly_area).sum();
        if a.polygon.len() == p.polygon.len() && polys_eq(&a.polygon, &p.polygon) {
        } else if !box_ok {
            d.add("pad polygon extent", format!("{tag}: {ba:?} vs {bp:?}"));
        } else if a.polygon.len() > 1 && area_a + 1e-6 >= area_p {
            d.add(
                "pad polygon: more pieces than pcbnew's merged outline (same copper, same extent)",
                format!(
                    "{tag}: {} polygons, sum of areas {:.5} vs union {:.5} mm2",
                    a.polygon.len(),
                    area_a,
                    area_p
                ),
            );
        } else if (area_a - area_p).abs() <= 0.02 * area_p.max(1e-9) {
            d.add(
                "pad polygon: arcs tessellated differently (same extent within 6 um, area within 2 %)",
                format!("{tag}: {area_a:.5} vs {area_p:.5}"),
            );
        } else {
            d.add(
                "pad polygon area",
                format!("{tag}: {area_a:.5} vs {area_p:.5}"),
            );
        }
    }
}

fn compare_boards(a: &KicadBoard, p: &KicadBoard) -> Diffs {
    let mut d = Diffs::default();
    if a.stack != p.stack {
        d.add("stack", format!("{:?}\nvs {:?}", a.stack, p.stack));
    }
    if a.layer_user_names != p.layer_user_names {
        d.add(
            "layer user names",
            format!("{:?} vs {:?}", a.layer_user_names, p.layer_user_names),
        );
    }
    if !polys_eq(&a.outline, &p.outline) {
        let aa: f64 = a.outline.iter().map(poly_area).sum();
        let pa: f64 = p.outline.iter().map(poly_area).sum();
        d.add(
            "outline",
            format!(
                "area {aa:.4} vs {pa:.4}; vertices {:?} vs {:?}",
                a.outline.iter().map(|x| x.outer.len()).collect::<Vec<_>>(),
                p.outline.iter().map(|x| x.outer.len()).collect::<Vec<_>>()
            ),
        );
    }
    if set_of(&a.nets) != set_of(&p.nets) {
        d.add("net names", format!("{} vs {}", a.nets.len(), p.nets.len()));
    } else if a.nets != p.nets {
        d.add(
            "net order (pcbnew numbers nets itself; same names)",
            String::new(),
        );
    }
    let ca: Vec<_> = a
        .net_classes
        .iter()
        .map(|c| {
            (
                c.name.clone(),
                (c.clearance_mm * 1e6).round() as i64,
                (c.track_width_mm * 1e6).round() as i64,
                (c.via_diameter_mm * 1e6).round() as i64,
                (c.via_drill_mm * 1e6).round() as i64,
                set_of(&c.members),
            )
        })
        .collect();
    let cp: Vec<_> = p
        .net_classes
        .iter()
        .map(|c| {
            (
                c.name.clone(),
                (c.clearance_mm * 1e6).round() as i64,
                (c.track_width_mm * 1e6).round() as i64,
                (c.via_diameter_mm * 1e6).round() as i64,
                (c.via_drill_mm * 1e6).round() as i64,
                set_of(&c.members),
            )
        })
        .collect();
    if ca != cp {
        d.add(
            "net classes",
            format!(
                "{:?}",
                ca.iter()
                    .zip(&cp)
                    .filter(|(x, y)| x != y)
                    .map(|(x, y)| (x.0.clone(), x.5.len(), y.0.clone(), y.5.len()))
                    .collect::<Vec<_>>()
            ),
        );
    }
    if a.rules != p.rules {
        d.add("rules", format!("{:?}\nvs {:?}", a.rules, p.rules));
    }
    if a.tenting != p.tenting {
        d.add("tenting", format!("{:?} vs {:?}", a.tenting, p.tenting));
    }
    if a.skipped != p.skipped {
        d.add(
            "skipped kinds",
            format!("{:?}\nvs {:?}", a.skipped, p.skipped),
        );
    }
    let copper: HashSet<String> = p.stack.copper.iter().map(|c| c.name.clone()).collect();
    // footprints by reference + uuid
    if a.footprints.len() != p.footprints.len() {
        d.add(
            "footprint count",
            format!("{} vs {}", a.footprints.len(), p.footprints.len()),
        );
    }
    let pmap: HashMap<&str, &KFootprint> =
        p.footprints.iter().map(|f| (f.uuid.as_str(), f)).collect();
    for fa in &a.footprints {
        d.n("footprints");
        let Some(fp) = pmap.get(fa.uuid.as_str()) else {
            d.add("footprint missing in pcbnew", fa.reference.clone());
            continue;
        };
        let r = &fa.reference;
        if fa.reference != fp.reference || fa.value != fp.value || fa.lib_id != fp.lib_id {
            d.add(
                "footprint reference / value / library id",
                format!(
                    "{r}: {:?} vs {:?}",
                    (&fa.value, &fa.lib_id),
                    (&fp.value, &fp.lib_id)
                ),
            );
        }
        if !pt_close(fa.at, fp.at) {
            d.add(
                "footprint position",
                format!("{r}: {:?} vs {:?}", fa.at, fp.at),
            );
        }
        if !ang_eq(fa.rotation, fp.rotation) {
            d.add(
                "footprint rotation",
                format!("{r}: {} vs {}", fa.rotation, fp.rotation),
            );
        } else if fa.rotation != fp.rotation {
            d.add(
                "footprint rotation written differently (same angle)",
                format!("{r}: {} vs {}", fa.rotation, fp.rotation),
            );
        }
        if fa.side != fp.side {
            d.add("footprint side", r.clone());
        }
        if fa.path != fp.path || fa.sheet_name != fp.sheet_name || fa.sheet_file != fp.sheet_file {
            d.add(
                "footprint schematic path / sheet",
                format!(
                    "{r}: {:?} vs {:?}",
                    (&fa.path, &fa.sheet_name, &fa.sheet_file),
                    (&fp.path, &fp.sheet_name, &fp.sheet_file)
                ),
            );
        }
        if fa.dnp != fp.dnp || fa.net_tie != fp.net_tie {
            d.add("footprint DNP / net tie", r.clone());
        }
        if fa.body_height_mm.is_some() && fp.body_height_mm.is_none() {
            d.add("footprint body height (from the board crate's body_height; pcbnew has none, the writer used its own rule)", String::new());
        }
        if fa.pads.len() != fp.pads.len() {
            d.add(
                "footprint pad count",
                format!("{r}: {} vs {}", fa.pads.len(), fp.pads.len()),
            );
        } else {
            for (x, y) in fa.pads.iter().zip(&fp.pads) {
                compare_pad(&mut d, r, x, y, &copper);
            }
        }
        if fa.graphics.len() != fp.graphics.len() {
            d.add(
                "footprint graphic count",
                format!("{r}: {} vs {}", fa.graphics.len(), fp.graphics.len()),
            );
        } else {
            for (x, y) in fa.graphics.iter().zip(&fp.graphics) {
                compare_graphic(&mut d, "footprint graphic", x, y);
            }
        }
        if fa.texts.len() != fp.texts.len() {
            d.add(
                "footprint text count",
                format!("{r}: {} vs {}", fa.texts.len(), fp.texts.len()),
            );
        } else {
            for (x, y) in fa.texts.iter().zip(&fp.texts) {
                compare_text(&mut d, "footprint text", x, y);
            }
        }
    }
    // tracks, arcs, vias in file order
    if a.tracks.len() != p.tracks.len() {
        d.add(
            "track count",
            format!("{} vs {}", a.tracks.len(), p.tracks.len()),
        );
    } else {
        for (x, y) in a.tracks.iter().zip(&p.tracks) {
            d.n("tracks");
            if x.layer != y.layer
                || x.net != y.net
                || !pt_close(x.start, y.start)
                || !pt_close(x.end, y.end)
                || !close(x.width, y.width, NM)
            {
                d.add("track", format!("{x:?} vs {y:?}"));
            }
        }
    }
    if a.arcs.len() != p.arcs.len() {
        d.add("arc count", format!("{} vs {}", a.arcs.len(), p.arcs.len()));
    } else {
        for (x, y) in a.arcs.iter().zip(&p.arcs) {
            d.n("arcs");
            if x.layer != y.layer
                || x.net != y.net
                || !pt_close(x.start, y.start)
                || !pt_close(x.end, y.end)
                || !close(x.width, y.width, NM)
                || !(close(x.mid[0], y.mid[0], 2e-6) && close(x.mid[1], y.mid[1], 2e-6))
            {
                d.add("arc", format!("{x:?} vs {y:?}"));
            }
        }
    }
    if a.vias.len() != p.vias.len() {
        d.add("via count", format!("{} vs {}", a.vias.len(), p.vias.len()));
    } else {
        for (x, y) in a.vias.iter().zip(&p.vias) {
            d.n("vias");
            if x.net != y.net
                || !pt_close(x.at, y.at)
                || !close(x.diameter, y.diameter, NM)
                || !close(x.drill, y.drill, NM)
                || x.top_layer != y.top_layer
                || x.bottom_layer != y.bottom_layer
            {
                d.add("via", format!("{x:?} vs {y:?}"));
            }
            if x.via_type != y.via_type {
                d.add("via type", format!("{} vs {}", x.via_type, y.via_type));
            }
        }
    }
    if a.zones.len() != p.zones.len() {
        d.add(
            "zone count",
            format!("{} vs {}", a.zones.len(), p.zones.len()),
        );
    } else {
        for (x, y) in a.zones.iter().zip(&p.zones) {
            compare_zone(&mut d, x, y);
        }
    }
    if a.graphics.len() != p.graphics.len() {
        d.add(
            "board graphic count",
            format!("{} vs {}", a.graphics.len(), p.graphics.len()),
        );
    } else {
        for (x, y) in a.graphics.iter().zip(&p.graphics) {
            compare_graphic(&mut d, "board graphic", x, y);
        }
    }
    if a.texts.len() != p.texts.len() {
        d.add(
            "board text count",
            format!("{} vs {}", a.texts.len(), p.texts.len()),
        );
    } else {
        for (x, y) in a.texts.iter().zip(&p.texts) {
            compare_text(&mut d, "board text", x, y);
        }
    }
    d
}

/// Difference classes that are explained (a value pcbnew derives itself, or the same value written another
/// way); anything else fails the test.
const EXPLAINED: &[&str] = &[
    "drawn box (pcbnew measures glyphs; the adapter estimates)",
    "net order (pcbnew numbers nets itself; same names)",
    "pad layers: pcbnew's *.Cu lists all 32 copper layers, the model the board's (same on the board)",
    // (the class "pcbnew merges a custom pad's anchor and primitives into one outline; the adapter gives each" is no
    // longer explained: the adapter merges them too since the polish of 2026-11-15, geom::polygon_union)
    "pad polygon: arcs tessellated differently (same extent within 6 um, area within 2 %)",
    "footprint body height (from the board crate's body_height; pcbnew has none, the writer used its own rule)",
    "rect start / end order (pcbnew keeps the file's corner order; same rectangle)",
    "written differently (same angle)",
];

#[test]
fn reference_board_equals_pcbnew() {
    let Some((rx, names)) = reference() else {
        println!("SKIPPED reference_board_equals_pcbnew: the reference project is absent");
        return;
    };
    let mut unexplained = Vec::new();
    for name in names.iter().map(String::as_str) {
        let reference = match pcbnew_board(&rx, name) {
            Ok(r) => r,
            Err(e) => {
                println!("SKIPPED reference_board_equals_pcbnew ({name}): {e}");
                return;
            }
        };
        let l = load(&rx.join(name), name);
        let doc = l.board.as_ref().unwrap();
        let t0 = std::time::Instant::now();
        let mut b = metaclaw_kicad_pcb::Board::build(doc).unwrap();
        let rules = metaclaw_kicad_pcb::ProjectRules::parse(l.pro.as_deref().unwrap()).unwrap();
        b.apply_rules(&rules);
        let pf =
            metaclaw_kicad_project::ProjectFile::parse("p", l.pro.as_deref().unwrap().as_bytes())
                .unwrap();
        let settings = pf.settings();
        let k = kicad_board_from_model(
            &b,
            doc,
            &BoardInputs {
                rules: Some(&rules),
                settings: Some(&settings),
                name,
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let d = compare_boards(&k, &reference);
        println!(
            "== {name}: model + adapter {ms:.0} ms; compared {:?}",
            d.compared
        );
        for (class, (n, ex)) in &d.classes {
            let ok = EXPLAINED.iter().any(|e| class.contains(e));
            println!(
                "  {} {n:>6}  {class}{}",
                if ok { "explained" } else { "DIFFERENT" },
                if ex.is_empty() {
                    String::new()
                } else {
                    format!("  e.g. {}", ex.chars().take(300).collect::<String>())
                }
            );
            if !ok {
                unexplained.push(format!("{name}: {class} ({n})"));
            }
        }
        // the writer converts both the same way
        let ca = convert_board(&k, &BoardOptions::default()).unwrap();
        let cp = convert_board(&reference, &BoardOptions::default()).unwrap();
        println!(
            "  converted: components {} / {}, nets {} / {}, tracks {} / {}, vias {} / {}, polygons {} / {}",
            ca.board.components.len(),
            cp.board.components.len(),
            ca.board.nets.len(),
            cp.board.nets.len(),
            ca.board.free.tracks.len(),
            cp.board.free.tracks.len(),
            ca.board.free.vias.len(),
            cp.board.free.vias.len(),
            ca.board.polygons.len(),
            cp.board.polygons.len()
        );
        assert_eq!(ca.board.components.len(), cp.board.components.len());
        assert_eq!(ca.board.free.tracks.len(), cp.board.free.tracks.len());
        assert_eq!(ca.board.free.vias.len(), cp.board.free.vias.len());
    }
    assert!(
        unexplained.is_empty(),
        "unexplained differences: {unexplained:#?}"
    );
}

#[test]
fn reference_schematic_netlist_and_links() {
    let Some((rx, names)) = reference() else {
        println!("SKIPPED reference_schematic_netlist_and_links: the reference project is absent");
        return;
    };
    for name in names.iter().map(String::as_str) {
        let l = load(&rx.join(name), name);
        // Every footprint of the board is a placed part of the schematic (the reference boards have no
        // board-only footprint with a symbol path missing): their count is the board's.
        let parts = metaclaw_kicad_pcb::Board::build(l.board.as_ref().unwrap())
            .unwrap()
            .footprints
            .len();
        let refs = sheet_refs(&l);
        let docs = l.docs(&refs);
        let t0 = std::time::Instant::now();
        let prepared = prepare(&docs).unwrap();
        let k = prepared.schematic.as_ref().unwrap();
        let p = prepared.sch_project.as_ref().unwrap();
        let kicad = metaclaw_kicad_sch::build_netlist(p);
        let implied = implied_netlist(k, &SchematicOptions::default());
        let c = compare_netlists(&implied, &kicad);
        let t = t0.elapsed().as_secs_f64();
        println!(
            "== {name}: {} sheet instances from {} files; components KiCad {} implied {}; nets KiCad {} implied {}; several names {}; unnamed multi-pin {}; {t:.2} s",
            k.sheets.len(),
            p.files.len(),
            c.kicad_components,
            c.implied_components,
            c.kicad_nets,
            c.implied_nets,
            c.several_names,
            c.unnamed_multi_pin
        );
        for x in c.components_only_kicad.iter().take(10) {
            println!("  only KiCad: {x}");
        }
        for x in c.components_only_implied.iter().take(10) {
            println!("  only implied: {x}");
        }
        for x in c.pin_set_diffs.iter().take(10) {
            println!("  pins differ: {x:?}");
        }
        for x in c.partition_diffs.iter().take(10) {
            println!("  partition: {x}");
        }
        for x in c.name_diffs.iter().take(10) {
            println!("  name: {x}");
        }
        assert!(c.exact(), "{name}: netlist differs");
        let instances = p.instances.len();
        let files: HashSet<&str> = p.instances.iter().map(|i| i.file.as_str()).collect();
        assert_eq!(c.kicad_components, parts);
        assert_eq!(k.sheets.len(), instances);
        assert_eq!(p.files.len(), files.len());
        // links: every board footprint with a schematic path finds its symbol
        let out = export_altium_project(&docs, &ExportOptions::default()).unwrap();
        println!(
            "  export counts {:?}; files {}",
            out.counts,
            out.files.len()
        );
        assert_eq!(out.counts.unlinked, 0, "{name}: unlinked footprints");
        assert_eq!(out.counts.linked, parts);
        assert_eq!(out.files.len(), 2 + instances);
    }
}
