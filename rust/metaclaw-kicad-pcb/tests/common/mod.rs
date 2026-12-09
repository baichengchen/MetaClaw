//! Real KiCad files used by the tests, named in ONE place.
//!
//! - **Neutral boards** (`neutral_boards`): KiCad's own demo projects, read in place (never copied into
//!   the repository). Every referee and performance test runs on them, so the crate's evidence does not
//!   rest on one design. `NEUTRAL_BOARDS` lists them; `METACLAW_NEUTRAL_BOARDS` (paths separated by `;`,
//!   relative to the demos folder or absolute) replaces the list.
//! - **The reference project** (`reference_boards`): the design the product is built for, one more input
//!   where a test reads it. `REFERENCE_PROJECT` names its folder (relative to the repository);
//!   `METACLAW_REFERENCE_PROJECT` replaces it. Its boards are found in the folder (every `.kicad_pcb`
//!   with a `.kicad_pro` of the same name beside it), so swapping in a new design is one edit here. No
//!   test names a part, sheet or count of it: the parts a test acts on are chosen from the loaded board
//!   by a rule (`largest_footprint`, `small_two_pad_footprint`, `busiest_net`, ...).
//!
//! A set is empty when its folder is absent; tests then skip with a printed reason. Other overrides:
//! `KICAD_ROOT` (a KiCad 10 install with `bin/python.exe` and `share/kicad/demos`; default
//! `%LOCALAPPDATA%/Programs/KiCad/10.0`), `KICAD_DEMOS`,
//! `METACLAW_LMX2820_PCB`.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use metaclaw_kicad::{Document, parse};
use metaclaw_kicad_pcb::{Board, ItemKind, ItemRef, NetIdx, ProjectRules};

/// The reference project's folder, relative to the repository root.
pub const REFERENCE_PROJECT: &str = "demos/metacapsule_rx32/kicad_array";

/// KiCad demo boards every referee and performance test runs on (relative to the demos folder): one with
/// blind and micro vias and many zones, one with many footprints and zones, one with many vias, one
/// six-layer module carrier.
pub const NEUTRAL_BOARDS: [&str; 4] = [
    "royalblue54L_feather/RoyalBlue54L-Feather.kicad_pcb",
    "tiny_tapeout/tinytapeout-demo.kicad_pcb",
    "video/video.kicad_pcb",
    "cm5_minima/CM5_MINIMA_3.kicad_pcb",
];

/// The fewest neutral boards a referee or performance test must have run on when the demos are present.
pub const MIN_NEUTRAL: usize = 3;

/// A board a test runs on.
#[derive(Clone, Debug)]
pub struct TestBoard {
    /// The file stem (printed in the test output).
    pub name: String,
    pub path: PathBuf,
    /// A KiCad demo (true) or a board of the reference project (false).
    pub neutral: bool,
}

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

pub fn reference_project() -> PathBuf {
    match std::env::var_os("METACLAW_REFERENCE_PROJECT") {
        Some(p) => PathBuf::from(p),
        None => repo_root().join(REFERENCE_PROJECT),
    }
}

pub fn kicad_root() -> PathBuf {
    if let Some(p) = std::env::var_os("KICAD_ROOT") {
        return PathBuf::from(p);
    }
    std::env::var_os("LOCALAPPDATA")
        .map(|d| PathBuf::from(d).join("Programs/KiCad/10.0"))
        .unwrap_or_else(|| PathBuf::from("KiCad/10.0"))
}

pub fn demos_dir() -> PathBuf {
    std::env::var_os("KICAD_DEMOS")
        .map(PathBuf::from)
        .unwrap_or_else(|| kicad_root().join("share/kicad/demos"))
}

pub fn kicad_python() -> PathBuf {
    kicad_root().join("bin/python.exe")
}

pub fn lmx2820() -> PathBuf {
    std::env::var_os("METACLAW_LMX2820_PCB")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
        })
}

fn test_board(path: PathBuf, neutral: bool) -> TestBoard {
    TestBoard {
        name: path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default(),
        path,
        neutral,
    }
}

/// The neutral boards that are present (see `NEUTRAL_BOARDS`).
pub fn neutral_boards() -> Vec<TestBoard> {
    let list: Vec<String> = match std::env::var("METACLAW_NEUTRAL_BOARDS") {
        Ok(v) => v
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        Err(_) => NEUTRAL_BOARDS.iter().map(|s| s.to_string()).collect(),
    };
    list.iter()
        .map(|s| {
            let p = Path::new(s);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                demos_dir().join(p)
            }
        })
        .filter(|p| p.exists())
        .map(|p| test_board(p, true))
        .collect()
}

/// The boards of the reference project: every `.kicad_pcb` under its folder with a `.kicad_pro` of the
/// same name beside it (sorted by path; build outputs without a project are not boards of it).
pub fn reference_boards() -> Vec<TestBoard> {
    let mut v = Vec::new();
    walk(&reference_project(), &mut v);
    v.into_iter()
        .filter(|p| project_of(p).is_some())
        .map(|p| test_board(p, false))
        .collect()
}

/// The neutral boards, then the reference project's boards.
pub fn boards_under_test() -> Vec<TestBoard> {
    let mut v = neutral_boards();
    v.extend(reference_boards());
    v
}

/// After a referee or performance test: when KiCad's demos are present, at least `MIN_NEUTRAL` neutral
/// boards must have been run (the evidence must not rest on the reference project alone).
pub fn assert_neutral_coverage(test: &str, neutral_ran: usize) {
    if !demos_dir().exists() {
        skip(test, "KiCad's demos absent: neutral coverage not checked");
        return;
    }
    assert!(
        neutral_ran >= MIN_NEUTRAL,
        "{test}: ran on {neutral_ran} neutral boards, at least {MIN_NEUTRAL} required"
    );
}

/// The live, unlocked footprint with the most pads (ties: the first in the file).
pub fn largest_footprint(b: &Board) -> Option<u32> {
    (0..b.footprints.len() as u32)
        .filter(|&i| movable_footprint(b, i))
        .max_by_key(|&i| (b.footprints[i as usize].pads.len(), std::cmp::Reverse(i)))
}

/// A live, unlocked footprint with exactly two pads, both with a net: the one whose pads lie closest
/// together (a small passive; ties: the first in the file).
pub fn small_two_pad_footprint(b: &Board) -> Option<u32> {
    (0..b.footprints.len() as u32)
        .filter(|&i| movable_footprint(b, i))
        .filter(|&i| {
            let f = &b.footprints[i as usize];
            f.pads.len() == 2 && f.pads.clone().all(|p| b.pads[p as usize].net != 0)
        })
        .min_by(|&x, &y| {
            let span = |i: u32| {
                let f = &b.footprints[i as usize];
                let p = &b.pads[f.pads.start as usize];
                let q = &b.pads[f.pads.start as usize + 1];
                p.pos.dist(q.pos)
            };
            span(x).total_cmp(&span(y)).then(x.cmp(&y))
        })
}

fn movable_footprint(b: &Board, i: u32) -> bool {
    let f = &b.footprints[i as usize];
    !f.locked
        && b.is_live(ItemRef {
            kind: ItemKind::Footprint,
            index: i,
        })
}

/// The net with the most pads (the ground net on most boards; ties: the lowest index).
pub fn busiest_net(b: &Board) -> Option<NetIdx> {
    let mut count = vec![0usize; b.nets.len()];
    for p in &b.pads {
        if p.net != 0 && (p.net as usize) < count.len() {
            count[p.net as usize] += 1;
        }
    }
    (1..count.len())
        .filter(|&n| count[n] > 0)
        .max_by_key(|&n| (count[n], std::cmp::Reverse(n)))
        .map(|n| n as NetIdx)
}

/// Live, unlocked items of a kind that satisfy `f`, in file order.
pub fn live(b: &Board, kind: ItemKind, f: impl Fn(u32) -> bool) -> Vec<u32> {
    (0..b.len_of(kind) as u32)
        .filter(|&i| b.is_live(ItemRef { kind, index: i }) && f(i))
        .collect()
}

/// The middle element of a list (a part chosen by position in the file, not by name).
pub fn middle(v: &[u32]) -> Option<u32> {
    v.get(v.len() / 2).copied()
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Print why a test does nothing; the test then returns early (and passes).
pub fn skip(test: &str, reason: &str) {
    println!("SKIPPED {test}: {reason}");
}

pub fn read(path: &Path) -> String {
    match std::fs::read(path) {
        Ok(bytes) => String::from_utf8(bytes)
            .unwrap_or_else(|e| panic!("{} is not UTF-8: {e}", path.display())),
        Err(e) => panic!("cannot read {}: {e}", path.display()),
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|e| e == "kicad_pcb") {
            out.push(p);
        }
    }
}

/// Every `.kicad_pcb` of KiCad's demos (sorted), empty when the demos are absent.
pub fn demo_boards() -> Vec<PathBuf> {
    let mut v = Vec::new();
    walk(&demos_dir(), &mut v);
    v
}

/// The `.kicad_pro` beside a board, when there is one.
pub fn project_of(board: &Path) -> Option<PathBuf> {
    let p = board.with_extension("kicad_pro");
    p.exists().then_some(p)
}

/// The project rules beside a board, when there is a `.kicad_pro`.
pub fn rules_of(board: &Path) -> Option<ProjectRules> {
    project_of(board)
        .map(|p| ProjectRules::parse(&read(&p)).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
}

/// The DRC rules (KiCad's violation type names) the board's `.kicad_pro` sets to `ignore`: KiCad's report
/// leaves them out, so a test does not compare them (StickHub ignores `courtyards_overlap`, One-Air-Max
/// `track_dangling` and `via_dangling`).
pub fn ignored_rules(board: &Path) -> std::collections::BTreeSet<String> {
    project_of(board)
        .and_then(|p| serde_json::from_str::<serde_json::Value>(&read(&p)).ok())
        .and_then(|v| {
            v["board"]["design_settings"]["rule_severities"]
                .as_object()
                .map(|m| {
                    m.iter()
                        .filter(|(_, s)| s.as_str() == Some("ignore"))
                        .map(|(k, _)| k.clone())
                        .collect()
                })
        })
        .unwrap_or_default()
}

pub struct Loaded {
    pub doc: Document,
    pub board: Board,
    pub parse_ms: f64,
    pub build_ms: f64,
}

/// Parse and build a board (and apply its project's rules when a `.kicad_pro` lies beside it).
pub fn load(path: &Path) -> Loaded {
    let text = read(path);
    let t = Instant::now();
    let doc = parse(text).unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
    let parse_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mut board = Board::build(&doc).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let build_ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(rules) = rules_of(path) {
        board.apply_rules(&rules);
    }
    Loaded {
        doc,
        board,
        parse_ms,
        build_ms,
    }
}

pub fn kicad_cli() -> PathBuf {
    kicad_root().join("bin/kicad-cli.exe")
}

/// A folder under the OS temp folder for one test, emptied first; remove it with `remove_scratch` when
/// the test passes.
pub fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("metaclaw-kicad-pcb-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap_or_else(|e| panic!("cannot create {}: {e}", d.display()));
    d
}

pub fn remove_scratch(d: &Path) {
    let _ = std::fs::remove_dir_all(d);
}

/// Copy a board (and the `.kicad_pro` beside it) into `dir`; returns the copy's path.
pub fn copy_board(board: &Path, dir: &Path) -> PathBuf {
    let to = dir.join(board.file_name().unwrap_or_default());
    std::fs::copy(board, &to).unwrap_or_else(|e| panic!("copy {}: {e}", board.display()));
    if let Some(pro) = project_of(board) {
        let _ = std::fs::copy(&pro, to.with_extension("kicad_pro"));
    }
    to
}

/// `kicad-cli pcb drc --severity-all --all-track-errors --format json` on a board file (every violation
/// of a track, not only its first, as this crate reports them; the file must lie in a scratch folder:
/// KiCad writes a lock file beside it). `None` when kicad-cli is absent. For development only,
/// `METACLAW_DRC_REPORTS` names a folder with `<board stem>.json` reports to use instead.
/// KiCad 10.0's DRC lists the unconnected items of a board only up to a limit per type: on the unrouted
/// reference board (2,202 footprints, no tracks) `kicad-cli pcb drc` listed 499 while pcbnew's connectivity and
/// this crate count 5,192 (measured 2026-11-16). A report that holds this many is a truncated list.
pub const KICAD_DRC_UNCONNECTED_LISTED: usize = 499;

/// The report lists every unconnected item (it stayed below KiCad's limit), so its count and pairs can be compared.
pub fn unconnected_listed_in_full(drc: &serde_json::Value) -> bool {
    drc["unconnected_items"].as_array().map_or(0, Vec::len) < KICAD_DRC_UNCONNECTED_LISTED
}

pub fn drc_json(board: &Path) -> Option<serde_json::Value> {
    if let Some(dir) = std::env::var_os("METACLAW_DRC_REPORTS") {
        let stem = board.file_stem()?.to_string_lossy().to_string();
        let p = Path::new(&dir).join(format!("{stem}.json"));
        if p.exists() {
            println!("DRC report reused from {}", p.display());
            return serde_json::from_str(&read(&p)).ok();
        }
    }
    let cli = kicad_cli();
    if !cli.exists() {
        return None;
    }
    let out = board.with_extension("drc.json");
    let t = Instant::now();
    let status = std::process::Command::new(&cli)
        .args([
            "pcb",
            "drc",
            "--severity-all",
            "--all-track-errors",
            "--format",
            "json",
            "-o",
        ])
        .arg(&out)
        .arg(board)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap_or_else(|e| panic!("kicad-cli: {e}"));
    println!(
        "kicad-cli pcb drc {}: {:.1} s",
        board.display(),
        t.elapsed().as_secs_f64()
    );
    assert!(
        status.success() || out.exists(),
        "kicad-cli drc failed on {}",
        board.display()
    );
    serde_json::from_str(&read(&out)).ok()
}
