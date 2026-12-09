//! Zip export and import: round trips of the reference project, determinism, and archives exchanged with Python's `zipfile`.

mod common;

use std::process::Command;
use std::time::Instant;

use metaclaw_kicad_project::{
    Compression, Limits, ProjectError, Workspace, ZipOptions, ZipTime, list_zip,
};

fn time() -> ZipTime {
    ZipTime {
        year: 2026,
        month: 11,
        day: 14,
        hour: 21,
        minute: 30,
        second: 0,
    }
}

fn same_files(a: &Workspace, b: &Workspace) {
    assert_eq!(a.len(), b.len());
    for ((pa, ba), (pb, bb)) in a.files().zip(b.files()) {
        assert_eq!(pa, pb);
        assert!(ba == bb, "{pa} differs after the round trip");
    }
}

#[test]
fn reference_workspace_round_trip() {
    let Some(ws) = common::reference("reference_workspace_round_trip") else {
        return;
    };
    let options = ZipOptions::new(time());
    let t = Instant::now();
    let zip = ws.to_zip(&options).unwrap();
    let write = t.elapsed();
    let t = Instant::now();
    let back = Workspace::from_zip(&zip, &Limits::default()).unwrap();
    let read = t.elapsed();
    println!(
        "reference zip: {} files, {} bytes -> {} bytes archive; write {:.0} ms, read {:.0} ms",
        ws.len(),
        ws.total_bytes(),
        zip.len(),
        write.as_secs_f64() * 1e3,
        read.as_secs_f64() * 1e3
    );
    same_files(&ws, &back);
    assert_eq!(back.projects(), ws.projects());
    // Deterministic: the same files and options give the same bytes; a second round trip changes nothing.
    assert!(back.to_zip(&options).unwrap() == zip);
    let entries = list_zip(&zip, &Limits::default()).unwrap();
    let folders: Vec<&str> = entries
        .iter()
        .filter(|e| e.is_folder)
        .map(|e| e.name.as_str())
        .collect();
    for f in common::reference_folders() {
        assert!(folders.contains(&format!("{f}/").as_str()), "{f}");
    }
    assert!(
        folders
            .iter()
            .any(|f| f.starts_with("lib/") && f.ends_with(".pretty/"))
    );
    assert!(
        entries
            .iter()
            .filter(|e| !e.is_folder)
            .all(|e| e.method == 8)
    );
    let stored = ws
        .to_zip(&ZipOptions {
            compression: Compression::Stored,
            folders: false,
            ..options
        })
        .unwrap();
    println!("reference stored zip: {} bytes", stored.len());
    same_files(
        &ws,
        &Workspace::from_zip(&stored, &Limits::default()).unwrap(),
    );
}

#[test]
fn reference_project_zip_and_entries() {
    let Some(ws) = common::reference("reference_project_zip_and_entries") else {
        return;
    };
    for p in ws.projects() {
        let zip = ws.project_zip(&p, &ZipOptions::new(time())).unwrap();
        let back = Workspace::from_zip(&zip, &Limits::default()).unwrap();
        let entries = ws.project_entries(&p);
        assert_eq!(back.to_entries(), entries);
        // The exported project is complete: discovered again from its own files, nothing is missing.
        let again = back.project(&p.name).unwrap();
        assert!(again.missing().is_empty(), "{:?}", again.missing());
        assert_eq!(again.references, p.references);
        println!(
            "{}: {} files, {} bytes zipped",
            p.name,
            entries.len(),
            zip.len()
        );
    }
}

/// Python reads our archive: every file extracts to the same bytes, and names and folders are as written.
#[test]
fn python_reads_our_archive() {
    let Some(py) = common::python() else {
        return common::skip("python_reads_our_archive", "no Python 3 found");
    };
    let ws = match common::reference("python_reads_our_archive") {
        Some(ws) => ws,
        None => common::mini(),
    };
    let mut ws = ws;
    ws.insert(
        "unicode/é ü 中文.kicad_sch",
        "(kicad_sch)\n".as_bytes().to_vec(),
        &Limits::default(),
    )
    .unwrap();
    ws.insert("unicode/empty.txt", Vec::new(), &Limits::default())
        .unwrap();
    let tmp = common::TempDir::new("pyread");
    let zip_path = tmp.0.join("ours.zip");
    std::fs::write(&zip_path, ws.to_zip(&ZipOptions::new(time())).unwrap()).unwrap();
    let out_dir = tmp.0.join("out");
    let script = "import sys, zipfile\n\
        z = zipfile.ZipFile(sys.argv[1])\n\
        bad = z.testzip()\n\
        assert bad is None, bad\n\
        names = z.namelist()\n\
        print(len(names), sum(1 for n in names if n.endswith('/')))\n\
        z.extractall(sys.argv[2])\n";
    let t = Instant::now();
    let out = Command::new(&py)
        .args(["-I", "-c", script])
        .arg(&zip_path)
        .arg(&out_dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    println!(
        "python {} read {} files: {} (entries, folders) in {:.0} ms",
        py.display(),
        ws.len(),
        String::from_utf8_lossy(&out.stdout).trim(),
        t.elapsed().as_secs_f64() * 1e3
    );
    let extracted = common::read_tree(&out_dir);
    assert_eq!(extracted, ws.to_entries());
    tmp.done();
}

/// Archives written by Python (stored and deflate entries, folder entries, Unicode names) open here.
#[test]
fn python_archives_open_here() {
    let Some(py) = common::python() else {
        return common::skip("python_archives_open_here", "no Python 3 found");
    };
    let tmp = common::TempDir::new("pywrite");
    let src = tmp.0.join("src");
    let mut files: Vec<(String, Vec<u8>)> = common::mini().to_entries();
    files.push((
        "unicode/é ü 中文.kicad_sch".to_string(),
        "(kicad_sch)\n".as_bytes().to_vec(),
    ));
    files.push(("unicode/zero.bin".to_string(), Vec::new()));
    files.push((
        "bin/noise.bin".to_string(),
        (0..70_000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect(),
    ));
    for (p, b) in &files {
        let f = src.join(p);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b).unwrap();
    }
    // Every other file stored, the rest deflated; folder entries for each folder; one empty folder.
    let script = "import os, sys, zipfile\n\
        src, dst = sys.argv[1], sys.argv[2]\n\
        with zipfile.ZipFile(dst, 'w') as z:\n\
        \x20   z.writestr(zipfile.ZipInfo('empty/'), b'')\n\
        \x20   i = 0\n\
        \x20   for root, dirs, names in sorted(os.walk(src)):\n\
        \x20       rel = os.path.relpath(root, src).replace(os.sep, '/')\n\
        \x20       if rel != '.':\n\
        \x20           z.write(root, rel + '/')\n\
        \x20       for n in sorted(names):\n\
        \x20           p = os.path.join(root, n)\n\
        \x20           arc = (n if rel == '.' else rel + '/' + n)\n\
        \x20           z.write(p, arc, compress_type=zipfile.ZIP_STORED if i % 2 else zipfile.ZIP_DEFLATED)\n\
        \x20           i += 1\n";
    let zip_path = tmp.0.join("python.zip");
    let out = Command::new(&py)
        .args(["-I", "-c", script])
        .arg(&src)
        .arg(&zip_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = std::fs::read(&zip_path).unwrap();
    let entries = list_zip(&bytes, &Limits::default()).unwrap();
    let methods: std::collections::BTreeSet<u16> = entries
        .iter()
        .filter(|e| !e.is_folder)
        .map(|e| e.method)
        .collect();
    assert_eq!(methods, [0u16, 8].into());
    assert!(entries.iter().any(|e| e.name == "empty/" && e.is_folder));
    let ws = Workspace::from_zip(&bytes, &Limits::default()).unwrap();
    files.sort();
    assert_eq!(ws.to_entries(), files);
    assert_eq!(ws.project("mini").unwrap().missing().len(), 9);

    // zip64 written by Python is refused with its own error.
    let script64 = "import sys, zipfile\n\
        with zipfile.ZipFile(sys.argv[1], 'w') as z:\n\
        \x20   with z.open('a.txt', 'w', force_zip64=True) as f:\n\
        \x20       f.write(b'x')\n";
    let p64 = tmp.0.join("z64.zip");
    let out = Command::new(&py)
        .args(["-I", "-c", script64])
        .arg(&p64)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        Workspace::from_zip(&std::fs::read(&p64).unwrap(), &Limits::default()),
        Err(ProjectError::Zip64)
    );

    // An entry whose name leaves the root.
    let script_escape = "import sys, zipfile\n\
        with zipfile.ZipFile(sys.argv[1], 'w') as z:\n\
        \x20   z.writestr('ok.txt', b'x')\n\
        \x20   z.writestr('../evil.txt', b'x')\n";
    let pe = tmp.0.join("escape.zip");
    let out = Command::new(&py)
        .args(["-I", "-c", script_escape])
        .arg(&pe)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let err = Workspace::from_zip(&std::fs::read(&pe).unwrap(), &Limits::default()).unwrap_err();
    assert!(matches!(err, ProjectError::Path { .. }), "{err:?}");
    println!("escape refused: {err}");
    tmp.done();
}
