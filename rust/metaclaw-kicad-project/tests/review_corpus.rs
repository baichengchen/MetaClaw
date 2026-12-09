//! Independent review over the real corpora: random `.kicad_pro` edit sequences undone by their inverses, damaged
//! copies of every real text file, interoperability with Windows' own zip tools, hostile archive names, and random
//! session edits undone.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use metaclaw_kicad::{EditError, Session};
use metaclaw_kicad_project::json::{JsonKind, JsonNode, JsonValue, Key};
use metaclaw_kicad_project::{
    Compression, Limits, Manifest, OpenOptions, ProjectError, ProjectFile, Workspace, ZipOptions,
    ZipTime, changed_files, discover, open_project, save_session,
};

fn time() -> ZipTime {
    ZipTime {
        year: 2026,
        month: 11,
        day: 14,
        hour: 23,
        minute: 30,
        second: 0,
    }
}

/// xorshift64*: deterministic sequences without a dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk(&p, ext, out);
        } else if p.extension().is_some_and(|e| e == ext) {
            out.push(p);
        }
    }
}

fn project_files() -> Vec<PathBuf> {
    let mut out = Vec::new();
    walk(&common::demos_dir(), "kicad_pro", &mut out);
    walk(&common::reference_dir(), "kicad_pro", &mut out);
    walk(&common::fixtures(), "kicad_pro", &mut out);
    out
}

#[derive(Clone, Debug)]
enum Step {
    Name(String),
    Index(usize),
}

fn keys(path: &[Step]) -> Vec<Key<'_>> {
    path.iter()
        .map(|s| match s {
            Step::Name(n) => Key::Name(n),
            Step::Index(i) => Key::Index(*i),
        })
        .collect()
}

/// Every node with its path.
fn nodes(n: &JsonNode, path: &mut Vec<Step>, out: &mut Vec<(Vec<Step>, JsonNode)>) {
    out.push((path.clone(), n.clone()));
    match &n.kind {
        JsonKind::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                path.push(Step::Index(i));
                nodes(x, path, out);
                path.pop();
            }
        }
        JsonKind::Object(m) => {
            for x in m {
                path.push(Step::Name(x.key.clone()));
                nodes(&x.value, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

/// The inverse of one edit.
enum Undo {
    /// Put this value back at the path.
    Set(Vec<Step>, JsonValue),
    /// Remove the member or element that the edit added.
    Remove(Vec<Step>),
}

/// One random edit on `pf`, returning its inverse (None when the chosen edit did not apply).
fn random_edit(pf: &mut ProjectFile, rng: &mut Rng, n: usize) -> Option<Undo> {
    let mut all = Vec::new();
    nodes(pf.json().root(), &mut Vec::new(), &mut all);
    let (path, node) = all[rng.below(all.len())].clone();
    let k = keys(&path);
    match (&node.kind, rng.below(4)) {
        // Change a leaf.
        (JsonKind::Number(_) | JsonKind::String(_) | JsonKind::Bool(_) | JsonKind::Null, _) => {
            let new = match &node.kind {
                JsonKind::Number(_) => {
                    JsonValue::Float((rng.below(100_000) as f64) / 1000.0 + 0.0005)
                }
                JsonKind::String(s) => JsonValue::str(format!("{s}\u{e9}\"\\/{n}")),
                JsonKind::Bool(b) => JsonValue::Bool(!b),
                _ => JsonValue::Int(n as i64),
            };
            let old = node.to_value();
            pf.set(&k, new).unwrap().then_some(Undo::Set(path, old))
        }
        // Add a member to an object.
        (JsonKind::Object(_), 0 | 1) => {
            let mut p = path.clone();
            let name = format!("{}review_{n}", ["a", "m", "zz"][rng.below(3)]);
            p.push(Step::Name(name));
            let value = match rng.below(3) {
                0 => JsonValue::Float(0.25),
                1 => JsonValue::Array(vec![JsonValue::Int(1), JsonValue::str("x")]),
                _ => JsonValue::Object(vec![("k".into(), JsonValue::Null)]),
            };
            pf.set(&keys(&p), value).unwrap().then_some(Undo::Remove(p))
        }
        // Append to an array.
        (JsonKind::Array(a), 0 | 1) => {
            let mut p = path.clone();
            p.push(Step::Index(a.len()));
            pf.set(&keys(&p), JsonValue::Float(1.5))
                .unwrap()
                .then_some(Undo::Remove(p))
        }
        // Replace a container wholesale (one span), then put it back.
        _ if !path.is_empty() => {
            let old = node.to_value();
            pf.set(&k, JsonValue::Array(vec![]))
                .unwrap()
                .then_some(Undo::Set(path, old))
        }
        _ => None,
    }
}

/// Random edit sequences on every project file, each followed by its inverses in reverse order, give the exact
/// original bytes; every intermediate text is JSON that serde_json reads.
#[test]
fn project_file_edits_and_inverses_restore_bytes() {
    let files = project_files();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut sequences, mut edits, mut failures) = (0usize, 0usize, Vec::new());
    let t = Instant::now();
    for f in &files {
        let original = std::fs::read(f).unwrap();
        let Ok(base) = ProjectFile::parse(&f.display().to_string(), &original) else {
            failures.push(format!("{}: does not parse", f.display()));
            continue;
        };
        for _ in 0..24 {
            let mut pf = base.clone();
            let mut undo = Vec::new();
            for n in 0..1 + rng.below(6) {
                if let Some(u) = random_edit(&mut pf, &mut rng, n) {
                    edits += 1;
                    undo.push(u);
                    let text = pf.bytes();
                    if serde_json::from_slice::<serde_json::Value>(&text).is_err() {
                        failures.push(format!("{}: an edit gave invalid JSON", f.display()));
                    }
                }
            }
            for u in undo.into_iter().rev() {
                match u {
                    Undo::Set(p, v) => {
                        pf.set(&keys(&p), v).unwrap();
                    }
                    Undo::Remove(p) => {
                        assert!(pf.remove(&keys(&p)).unwrap());
                    }
                }
            }
            sequences += 1;
            if pf.bytes() != original {
                failures.push(format!(
                    "{}: inverses do not restore the bytes",
                    f.display()
                ));
                break;
            }
        }
    }
    println!(
        "kicad_pro edit/inverse: {} files, {sequences} sequences, {edits} edits, {} failures, {:.2} s",
        files.len(),
        failures.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Damage: every truncation (a sample on long files) and random byte changes; each call returns, never panics.
fn mutants(original: &[u8], rng: &mut Rng, random: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let step = (original.len() / 400).max(1);
    for n in (0..original.len()).step_by(step) {
        out.push(original[..n].to_vec());
    }
    const NASTY: &[u8] = b"{}[]\",:\\()\x00\xff\xc3\x80-0e.";
    for _ in 0..random {
        let mut m = original.to_vec();
        for _ in 0..1 + rng.below(4) {
            if m.is_empty() {
                break;
            }
            let at = rng.below(m.len());
            match rng.below(3) {
                0 => m[at] = NASTY[rng.below(NASTY.len())],
                1 => {
                    m.remove(at);
                }
                _ => m.insert(at, NASTY[rng.below(NASTY.len())]),
            }
        }
        out.push(m);
    }
    out
}

#[test]
fn damaged_real_files_never_panic() {
    let mut rng = Rng(42);
    let t = Instant::now();
    let (mut runs, mut accepted, mut panics) = (0usize, 0usize, Vec::new());
    // Project files: parse, read settings, edit.
    for f in project_files() {
        let original = std::fs::read(&f).unwrap();
        for m in mutants(&original, &mut rng, 150) {
            runs += 1;
            let r = catch_unwind(AssertUnwindSafe(|| {
                if let Ok(mut pf) = ProjectFile::parse("x.kicad_pro", &m) {
                    let s = pf.settings();
                    let _ = pf.set_rule("min_clearance", 0.123);
                    let _ = pf.set_text_variable("R", "1");
                    if let Some(c) = s.net_classes.first() {
                        let mut c = c.clone();
                        c.clearance = Some(0.3);
                        let _ = pf.set_net_class(&c);
                    }
                    let _ = pf.set_netclass_patterns(&[]);
                    let _ = pf.remove_net_class("X");
                    true
                } else {
                    false
                }
            }));
            match r {
                Ok(true) => accepted += 1,
                Ok(false) => {}
                Err(_) => panics.push(format!("{}: kicad_pro mutant", f.display())),
            }
        }
    }
    // Manifests: the site's schema-1 manifest and a schema-2 manifest of the mini fixture.
    let mut manifests = Vec::new();
    if let Ok(b) = std::fs::read(common::site_examples().join("manifest.json")) {
        manifests.push(b);
    }
    let mini = common::mini();
    let info = metaclaw_kicad_project::WorkspaceInfo {
        id: "mini".into(),
        title: "Mini".into(),
        description: "d".into(),
    };
    manifests.push(
        Manifest::for_workspace(&mini, &info, &[("mini", "Mini", "mini")])
            .unwrap()
            .to_json()
            .unwrap()
            .into_bytes(),
    );
    for original in &manifests {
        for m in mutants(original, &mut rng, 1500) {
            runs += 1;
            let r = catch_unwind(AssertUnwindSafe(|| {
                if let Ok(man) = Manifest::parse(&m, &Limits::default()) {
                    let _ = man.to_json();
                    let _ = Workspace::from_manifest(&man, mini.to_entries(), &Limits::default());
                    true
                } else {
                    false
                }
            }));
            match r {
                Ok(true) => accepted += 1,
                Ok(false) => {}
                Err(_) => panics.push("manifest mutant".to_string()),
            }
        }
    }
    // KiCad documents of the mini fixture: each damaged in turn, then the project discovered and opened.
    let documents: Vec<String> = mini
        .paths()
        .filter(|p| metaclaw_kicad_project::classify(p).is_sexpr())
        .map(str::to_string)
        .collect();
    for d in &documents {
        let original = mini.get(d).unwrap().to_vec();
        for m in mutants(&original, &mut rng, 200) {
            runs += 1;
            let mut ws = mini.clone();
            ws.replace(d, m).unwrap();
            let r = catch_unwind(AssertUnwindSafe(|| {
                for p in discover(&ws) {
                    let _ = p.missing();
                    let _ = p.files(&ws);
                    let mut s = Session::new();
                    let _ = open_project(
                        &ws,
                        &p,
                        &OpenOptions {
                            libraries: true,
                            ..OpenOptions::default()
                        },
                        &mut s,
                    );
                    let _ = changed_files(&ws, &s);
                    let _ = ws.project_zip(&p, &ZipOptions::new(time()));
                }
            }));
            if r.is_err() {
                panics.push(format!("{d}: document mutant"));
            }
        }
    }
    println!(
        "damaged real files: {runs} runs, {accepted} accepted where parsing was attempted, {} panics, {:.2} s",
        panics.len(),
        t.elapsed().as_secs_f64()
    );
    assert!(panics.is_empty(), "{panics:#?}");
}

fn powershell() -> Option<&'static str> {
    ["powershell", "pwsh"].into_iter().find(|c| {
        Command::new(c)
            .args(["-NoProfile", "-NonInteractive", "-Command", "exit 0"])
            .output()
            .is_ok_and(|o| o.status.success())
    })
}

fn ps(shell: &str, script: &str) -> std::process::Output {
    Command::new(shell)
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
        .unwrap()
}

/// Windows' own tools: an archive made by `Compress-Archive` (Windows PowerShell 5.1 writes `\` separators)
/// opens here with the same files and bytes; archives written here (deflate and stored, with and without folder
/// entries) extract with `Expand-Archive` to exactly our files.
#[test]
fn windows_compress_and_expand_archive() {
    let Some(shell) = powershell() else {
        return common::skip("windows_compress_and_expand_archive", "no PowerShell");
    };
    let tmp = common::TempDir::new("winzip");
    let src = tmp.0.join("src");
    let mut files = common::mini().to_entries();
    files.push((
        "unicode/\u{e9} \u{fc} \u{4e2d}.kicad_sch".into(),
        b"(kicad_sch)\n".to_vec(),
    ));
    files.push(("empty.txt".into(), Vec::new()));
    files.push(("big/zeros.bin".into(), vec![0u8; 300_000]));
    metaclaw_kicad_project::fs::write_files(
        &src,
        files.iter().map(|(p, b)| (p.as_str(), b.as_slice())),
    )
    .unwrap();
    let made = tmp.0.join("made.zip");
    let out = ps(
        shell,
        &format!(
            "Compress-Archive -Path '{}' -DestinationPath '{}'",
            src.join("*").display(),
            made.display()
        ),
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&made).unwrap();
    let names = metaclaw_kicad_project::list_zip(&bytes, &Limits::default()).unwrap();
    let backslashes = names.iter().filter(|e| e.name.contains('\\')).count();
    let ws = Workspace::from_zip(&bytes, &Limits::default()).unwrap();
    let mut want = files.clone();
    want.sort();
    assert_eq!(ws.to_entries(), want);
    println!(
        "Compress-Archive ({shell}): {} entries, {backslashes} with '\\' separators, all {} files equal",
        names.len(),
        want.len()
    );

    let source = Workspace::from_entries(files.clone(), &Limits::default()).unwrap();
    for (label, options) in [
        ("deflate+folders", ZipOptions::new(time())),
        (
            "stored",
            ZipOptions {
                compression: Compression::Stored,
                folders: false,
                ..ZipOptions::new(time())
            },
        ),
        (
            "deflate9",
            ZipOptions {
                compression: Compression::Deflate(9),
                ..ZipOptions::new(time())
            },
        ),
    ] {
        let z = tmp.0.join(format!("{label}.zip"));
        std::fs::write(&z, source.to_zip(&options).unwrap()).unwrap();
        let dest = tmp.0.join(format!("out-{label}"));
        let out = ps(
            shell,
            &format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}'",
                z.display(),
                dest.display()
            ),
        );
        assert!(
            out.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(common::read_tree(&dest), want, "{label}");
    }
    tmp.done();
}

/// Archive names written by other tools that must be refused, written with the `zip` crate (which takes any
/// name), and the refusal names the reason.
#[test]
fn hostile_archive_names() {
    use std::io::Write;
    let make = |names: &[&str]| {
        let mut w = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for n in names {
            w.start_file(*n, zip::write::SimpleFileOptions::default())
                .unwrap();
            w.write_all(b"x").unwrap();
        }
        w.finish().unwrap().into_inner()
    };
    let l = Limits::default();
    for (names, what) in [
        (&["../evil.txt"][..], "escape"),
        (&["a/../../evil.txt"], "escape"),
        (&["a\\..\\..\\evil.txt"], "escape (backslashes)"),
        (&["/etc/passwd"], "absolute"),
        (&["\\\\server\\share\\x"], "UNC"),
        (&["C:/Windows/x"], "drive"),
        (&["C:x"], "drive-relative"),
        (&["a/b:stream"], "NTFS stream"),
        (&["a/con.txt"], "device name"),
        (&["a/b?.kicad_sch"], "wildcard"),
        (&["A/x.kicad_sch", "a/X.kicad_sch"], "case collision"),
        (&["a/b", "a/b/c"], "file and folder"),
        (&["a\\b", "a/b"], "same file by separator"),
    ] {
        let z = make(names);
        let r = Workspace::from_zip(&z, &l);
        assert!(r.is_err(), "{what}: {names:?} accepted");
        let e = r.unwrap_err();
        assert!(
            matches!(
                e,
                ProjectError::Path { .. }
                    | ProjectError::Duplicate { .. }
                    | ProjectError::FileIsFolder { .. }
            ),
            "{what}: {e:?}"
        );
    }
    // A very long but legal path, and one over the path limit.
    let long = format!("{}/x.kicad_sch", vec!["folder"; 100].join("/"));
    assert!(long.len() < 1024);
    assert!(Workspace::from_zip(&make(&[&long]), &l).is_ok());
    let longer = format!("{}/x.kicad_sch", vec!["folder"; 200].join("/"));
    assert!(matches!(
        Workspace::from_zip(&make(&[&longer]), &l),
        Err(ProjectError::Path { .. })
    ));
}

/// Random value edits across the first reference project's schematics and board, then undo of every step: the
/// session reports no
/// changed file; a save after a partial undo writes exactly the files still changed.
#[test]
fn session_random_edits_undone() {
    let Some(ws) = common::reference("session_random_edits_undone") else {
        return;
    };
    let project = ws.project(&common::reference_projects()[0]).unwrap();
    let mut session = Session::new();
    let keys = open_project(&ws, &project, &OpenOptions::default(), &mut session).unwrap();
    let schematics: Vec<String> = keys
        .iter()
        .filter(|k| k.ends_with(".kicad_sch"))
        .cloned()
        .collect();
    let mut rng = Rng(7);
    let mut steps: Vec<String> = Vec::new();
    for n in 0..30 {
        let key = schematics[rng.below(schematics.len())].clone();
        let pick = rng.next();
        let k = key.clone();
        let r = session.edit("random value", &[&key], move |rec| {
            rec.edit(&k, |doc| {
                let root = doc.root();
                let props: Vec<_> = doc
                    .lists_with_head(root, "symbol")
                    .flat_map(|s| doc.find_lists(s, "property"))
                    .collect();
                if props.is_empty() {
                    return Err(EditError::UnknownNode);
                }
                let p = props[(pick % props.len() as u64) as usize];
                doc.set_string_at(p, 2, &format!("review {n} \u{e9}\"\\"))
            })
        });
        if r.is_ok() {
            steps.push(key);
        }
    }
    let changed: std::collections::BTreeSet<String> = steps.iter().cloned().collect();
    let listed: std::collections::BTreeSet<String> = changed_files(&ws, &session)
        .unwrap()
        .into_iter()
        .map(|c| c.path)
        .collect();
    assert_eq!(listed, changed);
    // Undo all but the first step, save: only the first step's file is written.
    for _ in 1..steps.len() {
        session.undo().unwrap();
    }
    let mut saved_ws = ws.clone();
    let written = save_session(&mut saved_ws, &mut session).unwrap();
    assert_eq!(written, vec![steps[0].clone()]);
    for (p, b) in ws.files() {
        if p != steps[0] {
            assert_eq!(saved_ws.get(p).unwrap(), b, "{p}");
        }
    }
    // Undo the last step after the save: the file's original bytes are the change.
    session.undo().unwrap();
    let back = changed_files(&saved_ws, &session).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].bytes, ws.get(&steps[0]).unwrap());
    println!(
        "session: {} random edits over {} files undone",
        steps.len(),
        changed.len()
    );
}

fn kicad_cli() -> Option<PathBuf> {
    let p = common::kicad_root().join("bin/kicad-cli.exe");
    p.is_file().then_some(p)
}

/// Lines that name where or when a file was written, which differ between two copies of one project.
fn comparable(text: &str) -> String {
    text.lines()
        .filter(|l| {
            ![
                "(source ",
                "(date ",
                "(tool ",
                "(uri ",
                "\"date\"",
                "\"source\"",
                "\"kicad_version\"",
            ]
            .iter()
            .any(|k| l.contains(k))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// The referee: KiCad's own command-line tool reads each project exported alone (its folder plus the shared files
/// this crate resolves) exactly as it reads the original folder: the same netlist and the same DRC report with
/// schematic parity. A file the export forgot would change both (unresolved symbols, footprints, sheets).
#[test]
fn kicad_reads_exported_projects_like_the_originals() {
    let Some(cli) = kicad_cli() else {
        return common::skip(
            "kicad_reads_exported_projects_like_the_originals",
            "kicad-cli absent",
        );
    };
    let Some(ws) = common::reference("kicad_reads_exported_projects_like_the_originals") else {
        return;
    };
    // DRC with schematic parity takes minutes on a large board; it runs when METACLAW_KICAD_DRC=1.
    let with_drc = std::env::var_os("METACLAW_KICAD_DRC").is_some_and(|v| v == "1");
    if !with_drc {
        common::skip(
            "kicad_reads_exported_projects_like_the_originals (DRC part)",
            "set METACLAW_KICAD_DRC=1 (about 7 minutes)",
        );
    }
    let t = Instant::now();
    let tmp = common::TempDir::new("kicadcli");
    for name in common::reference_projects() {
        let name = name.as_str();
        let p = ws.project(name).unwrap();
        let entries = ws.project_entries(&p);
        let root = tmp.0.join(name);
        metaclaw_kicad_project::fs::write_files(
            &root,
            entries.iter().map(|(p, b)| (p.as_str(), b.as_slice())),
        )
        .unwrap();
        let run = |args: &[&str]| {
            let out = Command::new(&cli).args(args).output().unwrap();
            assert!(
                out.status.success() || out.status.code() == Some(5),
                "{args:?}: {}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        };
        let original = common::reference_dir().join(name);
        let exported = root.join(name);
        // KiCad writes reports next to nothing it reads; outputs go to the temp folder.
        let mut texts = Vec::new();
        for (label, dir) in [("original", &original), ("exported", &exported)] {
            let net = tmp.0.join(format!("{name}-{label}.net"));
            run(&[
                "sch",
                "export",
                "netlist",
                "-o",
                net.to_str().unwrap(),
                dir.join(format!("{name}.kicad_sch")).to_str().unwrap(),
            ]);
            let drc = tmp.0.join(format!("{name}-{label}-drc.json"));
            if with_drc {
                run(&[
                    "pcb",
                    "drc",
                    "--schematic-parity",
                    "--format",
                    "json",
                    "-o",
                    drc.to_str().unwrap(),
                    dir.join(format!("{name}.kicad_pcb")).to_str().unwrap(),
                ]);
            }
            texts.push((
                std::fs::read_to_string(&net).unwrap(),
                std::fs::read_to_string(&drc).unwrap_or_else(|_| "{}".to_string()),
            ));
        }
        assert_eq!(
            comparable(&texts[0].0),
            comparable(&texts[1].0),
            "{name} netlist"
        );
        let drc: Vec<serde_json::Value> = texts
            .iter()
            .map(|(_, d)| serde_json::from_str(d).unwrap())
            .collect();
        for key in ["violations", "unconnected_items", "schematic_parity"]
            .into_iter()
            .filter(|_| with_drc)
        {
            let count = |v: &serde_json::Value| v[key].as_array().map_or(0, Vec::len);
            assert_eq!(count(&drc[0]), count(&drc[1]), "{name} DRC {key}");
            println!("{name}: DRC {key}: {} in both", count(&drc[0]));
        }
        println!(
            "{name}: {} files exported; netlist {} bytes, identical apart from source/date lines",
            entries.len(),
            texts[1].0.len()
        );
    }
    println!("kicad-cli referee: {:.1} s", t.elapsed().as_secs_f64());
    tmp.done();
}
