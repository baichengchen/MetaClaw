//! Referee of the fill policy: random edit sequences (footprint moves, rotations and flips, via and
//! track deletions and additions) on copies of the boards under test (`common::boards_under_test`: KiCad
//! demo boards, then the reference project's boards). After each sequence the edited board is
//! printed and `kicad-cli pcb drc --severity-all --format json` (no `--refill-zones`: KiCad uses the
//! stored fills as they are) is run on it; the crate's connectivity under the default
//! `FillPolicy::AsFile` must give the same unconnected items, net for net, and KiCad's pairs must join the
//! crate's islands of each net into one tree (the same islands, perhaps joined at other anchors). The
//! count under `FillPolicy::LeaveOutStale` (the earlier rule) is printed beside it. The first sequence
//! of every board is the standard one (`standard_sequence`: the footprint with the most pads moved
//! +2.54 mm, rotated, flipped, and a via of the net with the most pads deleted).
//!
//! One difference is tolerated and printed: where a track of one net ends in a fill of another net,
//! KiCad can name that other net's zone as the item of the track's island; the counts per net still
//! agree. Such a pair (two items of two nets) is the line of one of the two nets, and KiCad's report
//! names the first item's net only: it is counted under the one of its two nets that lacks a line
//! (RoyalBlue54L-Feather: a GND zone and a Net-(U5-XC2) teardrop for the line between a via and a
//! teardrop of Net-(U5-XC2); pcbnew's own clusters of that board give Net-(U5-XC2) two islands).
//!
//! KiCad is not deterministic where a cluster without pads joins two nets (the same file gave 2 and 3
//! unconnected in four runs): on a difference the DRC runs again, up to three times, and an agreeing
//! run is printed.
//!
//! `METACLAW_FILL_SEQUENCES` sets the number of sequences per board (default 20);
//! `METACLAW_DRC_JOBS` the number of kicad-cli processes run at once (default 8). Skips with a printed
//! reason when kicad-cli or a board is absent.

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use metaclaw_kicad::Session;
use metaclaw_kicad_pcb::{
    BoardCommand, BoardEditor, FillPolicy, FlipDirection, ItemKind, ItemRef, ProjectRules,
    SequentialUuids, dangling_track_ends, dangling_vias,
};
use serde_json::Value;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() % 1_000_000) as f64 / 1e6
    }
}

fn live(e: &BoardEditor, kind: ItemKind, f: impl Fn(u32) -> bool) -> Vec<u32> {
    let b = e.board();
    (0..b.len_of(kind) as u32)
        .filter(|&i| b.is_live(ItemRef { kind, index: i }) && f(i))
        .collect()
}

fn pick(r: &mut Rng, v: &[u32]) -> Option<u32> {
    (!v.is_empty()).then(|| v[r.below(v.len())])
}

/// A random command of the kinds the referee covers.
fn random_command(e: &BoardEditor, r: &mut Rng) -> Option<BoardCommand> {
    let b = e.board();
    let key = |kind, i: u32| b.key_of(ItemRef { kind, index: i }).to_string();
    let fps = live(e, ItemKind::Footprint, |i| !b.footprints[i as usize].locked);
    let tracks = live(e, ItemKind::Track, |i| !b.tracks[i as usize].locked);
    let vias = live(e, ItemKind::Via, |i| !b.vias[i as usize].locked);
    let pads = live(e, ItemKind::Pad, |i| b.pads[i as usize].net != 0);
    let copper: Vec<String> = b
        .layers
        .copper
        .iter()
        .map(|&l| b.layers.name(l).to_string())
        .collect();
    Some(match r.below(9) {
        0 | 1 => BoardCommand::MoveFootprints {
            footprints: vec![key(ItemKind::Footprint, pick(r, &fps)?)],
            by: [r.f(-2.6, 2.6), r.f(-2.6, 2.6)],
        },
        2 => BoardCommand::RotateFootprint {
            footprint: key(ItemKind::Footprint, pick(r, &fps)?),
            angle: [90.0, -90.0, 180.0, 45.0][r.below(4)],
        },
        3 => BoardCommand::FlipFootprint {
            footprint: key(ItemKind::Footprint, pick(r, &fps)?),
            direction: if r.below(2) == 0 {
                FlipDirection::TopBottom
            } else {
                FlipDirection::LeftRight
            },
        },
        4 => BoardCommand::Delete {
            items: vec![key(ItemKind::Via, pick(r, &vias)?)],
        },
        5 => BoardCommand::Delete {
            items: vec![key(ItemKind::Track, pick(r, &tracks)?)],
        },
        6 => {
            let p = &b.pads[pick(r, &pads)? as usize];
            BoardCommand::AddVia {
                at: [p.pos.x + r.f(-1.5, 1.5), p.pos.y + r.f(-1.5, 1.5)],
                size: 0.45,
                drill: 0.2,
                from: None,
                to: None,
                net: b.net(p.net).name.clone(),
            }
        }
        _ => {
            let p = &b.pads[pick(r, &pads)? as usize];
            BoardCommand::AddTrack {
                start: [p.pos.x, p.pos.y],
                end: [p.pos.x + r.f(-2.0, 2.0), p.pos.y + r.f(-2.0, 2.0)],
                mid: None,
                width: [0.15, 0.2, 0.25][r.below(3)],
                layer: copper[r.below(copper.len())].clone(),
                net: b.net(p.net).name.clone(),
            }
        }
    })
}

/// The standard sequence: the footprint with the most pads moved +2.54 mm in x, rotated by 90 degrees,
/// flipped; one via of the net with the most pads deleted (parts chosen by rule, not by name).
fn standard_sequence(e: &BoardEditor) -> Vec<BoardCommand> {
    let b = e.board();
    let mut v = Vec::new();
    if let Some(fi) = common::largest_footprint(b) {
        let k = b.footprints[fi as usize].key.to_string();
        v.push(BoardCommand::MoveFootprints {
            footprints: vec![k.clone()],
            by: [2.54, 0.0],
        });
        v.push(BoardCommand::RotateFootprint {
            footprint: k.clone(),
            angle: 90.0,
        });
        v.push(BoardCommand::FlipFootprint {
            footprint: k,
            direction: FlipDirection::TopBottom,
        });
    }
    if let Some(net) = common::busiest_net(b)
        && let Some(vi) = live(e, ItemKind::Via, |i| {
            b.vias[i as usize].net == net && !b.vias[i as usize].locked
        })
        .first()
    {
        v.push(BoardCommand::Delete {
            items: vec![b.vias[*vi as usize].key.to_string()],
        });
    }
    v
}

/// The crate's connectivity of one state, by item keys.
#[derive(Default)]
struct Snapshot {
    /// Per net name: the ratsnest pairs (item keys).
    pairs: BTreeMap<String, Vec<(String, String)>>,
    /// Per net name: the counted islands, each the set of its item keys (a fill as its zone's key).
    islands: BTreeMap<String, Vec<BTreeSet<String>>>,
    dangling_tracks: BTreeSet<String>,
    dangling_vias: BTreeSet<String>,
    unconnected: usize,
    unconnected_leave_out: usize,
    stale: usize,
}

fn snapshot(e: &mut BoardEditor) -> Snapshot {
    let mut s = Snapshot::default();
    {
        let b = e.board();
        let conn = e.connectivity();
        for edge in conn.edges() {
            s.pairs
                .entry(unescape(&b.net(edge.net).name))
                .or_default()
                .push((
                    b.key_of(edge.from).to_string(),
                    b.key_of(edge.to).to_string(),
                ));
        }
        for n in conn.nets() {
            let Some(nc) = conn.net(n) else { continue };
            if nc.edges.is_empty() {
                continue;
            }
            let v: Vec<BTreeSet<String>> = nc
                .islands
                .iter()
                .filter(|i| i.counted)
                .map(|i| {
                    i.copper
                        .iter()
                        .filter_map(|&id| e.copper().get(id))
                        .map(|c| b.key_of(c.item).to_string())
                        .collect()
                })
                .collect();
            s.islands.insert(unescape(&b.net(n).name), v);
        }
        let left_out = e.left_out_fills();
        s.dangling_tracks = dangling_track_ends(b, e.copper(), left_out, None)
            .iter()
            .map(|d| b.key_of(d.track).to_string())
            .collect();
        s.dangling_vias = dangling_vias(b, e.copper(), left_out, None)
            .into_iter()
            .map(|r| b.key_of(r).to_string())
            .collect();
        s.unconnected = conn.unconnected();
        s.stale = e.stale_zones().len();
    }
    e.set_fill_policy(FillPolicy::LeaveOutStale);
    s.unconnected_leave_out = e.connectivity().unconnected();
    e.set_fill_policy(FillPolicy::AsFile);
    assert_eq!(e.connectivity().unconnected(), s.unconnected);
    s
}

/// A net name as KiCad's DRC report writes it (`UnescapeString`: `{slash}` is `/`, and so on); the file
/// keeps the escaped form.
fn unescape(name: &str) -> String {
    const TOKENS: [(&str, &str); 11] = [
        ("{slash}", "/"),
        ("{backslash}", "\\"),
        ("{lt}", "<"),
        ("{gt}", ">"),
        ("{colon}", ":"),
        ("{dblquote}", "\""),
        ("{quote}", "'"),
        ("{comma}", ","),
        ("{space}", " "),
        ("{tab}", "\t"),
        ("{return}", "\n"),
    ];
    let mut out = name.to_string();
    for (t, v) in TOKENS {
        out = out.replace(t, v);
    }
    out
}

fn net_of_description(d: &str) -> Option<String> {
    let a = d.find('[')?;
    let b = d[a..].find(']')? + a;
    Some(d[a + 1..b].to_string())
}

fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Differences between the crate's snapshot and KiCad's DRC report (empty when they agree).
fn compare(label: &str, s: &Snapshot, drc: &Value, notes: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    type Pair = (String, String, String, String);
    let mut theirs: BTreeMap<String, Vec<Pair>> = BTreeMap::new();
    // Pairs whose two items name different nets (KiCad names a zone of another net as the item of an
    // island, see the module comment): placed after the others.
    let mut mixed: Vec<(String, String, Pair)> = Vec::new();
    for u in drc["unconnected_items"]
        .as_array()
        .cloned()
        .unwrap_or_default()
    {
        let items = u["items"].as_array().cloned().unwrap_or_default();
        if items.len() != 2 {
            out.push(format!(
                "{label}: KiCad item with {} parts: {u}",
                items.len()
            ));
            continue;
        }
        let d0 = items[0]["description"].as_str().unwrap_or("").to_string();
        let d1 = items[1]["description"].as_str().unwrap_or("").to_string();
        let n0 = net_of_description(&d0).unwrap_or_default();
        let n1 = net_of_description(&d1).unwrap_or_default();
        let pair = (
            items[0]["uuid"].as_str().unwrap_or("").to_string(),
            items[1]["uuid"].as_str().unwrap_or("").to_string(),
            d0,
            d1,
        );
        if n0 == n1 {
            theirs.entry(n0).or_default().push(pair);
        } else {
            mixed.push((n0, n1, pair));
        }
    }
    // A mixed pair is the ratsnest line of one of its two nets; the report does not say which (it
    // names the net of its first item). It is counted under the net of the two that still lacks a line
    // here, else under the first item's net.
    for (n0, n1, pair) in mixed {
        let lacks = |n: &String, theirs: &BTreeMap<String, Vec<Pair>>| {
            s.pairs.get(n).map_or(0, Vec::len) > theirs.get(n).map_or(0, Vec::len)
        };
        let net = if !lacks(&n0, &theirs) && lacks(&n1, &theirs) {
            n1
        } else {
            n0
        };
        theirs.entry(net).or_default().push(pair);
    }
    let nets: BTreeSet<&String> = s.pairs.keys().chain(theirs.keys()).collect();
    for net in nets {
        let a = s.pairs.get(net).cloned().unwrap_or_default();
        let k = theirs.get(net).cloned().unwrap_or_default();
        if a.len() != k.len() {
            out.push(format!(
                "{label}: net {net}: ours {} unconnected, KiCad {} (ours {a:?}; KiCad {:?})",
                a.len(),
                k.len(),
                k.iter().map(|x| (&x.2, &x.3)).collect::<Vec<_>>()
            ));
            continue;
        }
        let islands = s.islands.get(net).cloned().unwrap_or_default();
        let mut parent: Vec<usize> = (0..islands.len()).collect();
        let mut ok = true;
        let mut foreign = 0usize;
        for (u0, u1, d0, d1) in &k {
            // Known difference: where a track of this net ends in a fill of another net, KiCad can
            // name that other net's zone as the island's item. It cannot be placed in this net's
            // islands; the pair still counts, and the tree may stay open by one island per such pair.
            if [d0, d1]
                .iter()
                .any(|d| net_of_description(d).is_some_and(|n| &n != net))
            {
                foreign += 1;
                notes.push(format!(
                    "{label}: net {net}: KiCad names an item of another net: {d0} / {d1}"
                ));
                continue;
            }
            let of = |u: &String| -> Vec<usize> {
                islands
                    .iter()
                    .enumerate()
                    .filter(|(_, i)| i.contains(u))
                    .map(|(x, _)| x)
                    .collect()
            };
            let (i0, i1) = (of(u0), of(u1));
            let mut best = None;
            for &x in &i0 {
                for &y in &i1 {
                    if x == y {
                        continue;
                    }
                    if find(&mut parent, x) != find(&mut parent, y) {
                        best = Some((x, y));
                        break;
                    }
                    best.get_or_insert((x, y));
                }
            }
            match best {
                Some((x, y)) => {
                    let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                    parent[rx] = ry;
                }
                None => {
                    ok = false;
                    out.push(format!(
                        "{label}: net {net}: KiCad's pair {d0} / {d1} is not between two of our islands \
                         (islands {i0:?} / {i1:?})"
                    ));
                }
            }
        }
        let roots: BTreeSet<usize> = (0..islands.len()).map(|x| find(&mut parent, x)).collect();
        if ok && roots.len() > 1 + foreign {
            out.push(format!(
                "{label}: net {net}: KiCad's {} pairs do not join our {} islands into one",
                k.len(),
                islands.len()
            ));
        }
    }
    let mut kicad_tracks = BTreeSet::new();
    let mut kicad_vias = BTreeSet::new();
    for v in drc["violations"].as_array().cloned().unwrap_or_default() {
        let uuid = v["items"][0]["uuid"].as_str().unwrap_or("").to_string();
        match v["type"].as_str() {
            Some("track_dangling") => {
                kicad_tracks.insert(uuid);
            }
            Some("via_dangling") => {
                kicad_vias.insert(uuid);
            }
            _ => {}
        }
    }
    for (what, a, k) in [
        ("dangling tracks", &s.dangling_tracks, &kicad_tracks),
        ("dangling vias", &s.dangling_vias, &kicad_vias),
    ] {
        if a != k {
            notes.push(format!(
                "{label}: {what}: ours {} KiCad {}; only ours {:?}; only KiCad {:?}",
                a.len(),
                k.len(),
                a.difference(k).collect::<Vec<_>>(),
                k.difference(a).collect::<Vec<_>>()
            ));
        }
    }
    out
}

struct Case {
    label: String,
    file: PathBuf,
    commands: Vec<String>,
    snap: Snapshot,
}

/// Run `sequences` edit sequences on a copy of `path`; every edited board is written under `dir`.
fn edit_board(name: &str, path: &Path, sequences: usize, dir: &Path, seed: u64) -> Vec<Case> {
    let original = std::fs::read(path).unwrap();
    let l = common::load(path);
    let rules = common::project_of(path).map(|p| ProjectRules::parse(&common::read(&p)).unwrap());
    let mut s = Session::new();
    s.open(name, l.doc).unwrap();
    let mut e = BoardEditor::open(name, s.document(name).unwrap(), rules).unwrap();
    assert_eq!(e.fill_policy(), FillPolicy::AsFile);
    let mut u = SequentialUuids::new(seed);
    let mut r = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut cases = Vec::new();
    for k in 0..sequences {
        let planned: Vec<BoardCommand> = if k == 0 {
            standard_sequence(&e)
        } else {
            Vec::new()
        };
        let want = if planned.is_empty() {
            1 + r.below(6)
        } else {
            planned.len()
        };
        let mut done = 0usize;
        let mut names = Vec::new();
        let mut tries = 0;
        while done < want && tries < 200 {
            tries += 1;
            let cmd = if planned.is_empty() {
                match random_command(&e, &mut r) {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                planned[done].clone()
            };
            if e.execute(&mut s, &cmd, &mut u).is_ok() {
                done += 1;
                names.push(format!("{cmd:?}").chars().take(160).collect::<String>());
            } else if !planned.is_empty() {
                panic!("{name}: a step of the standard sequence was refused: {cmd:?}");
            }
        }
        let label = format!("{name}#{k:02}");
        let sub = dir.join(label.replace('#', "_"));
        std::fs::create_dir_all(&sub).unwrap();
        let file = sub.join(path.file_name().unwrap());
        std::fs::write(&file, s.serialize(name).unwrap()).unwrap();
        if let Some(pro) = common::project_of(path) {
            std::fs::copy(&pro, file.with_extension("kicad_pro")).unwrap();
        }
        let snap = snapshot(&mut e);
        cases.push(Case {
            label,
            file,
            commands: names,
            snap,
        });
        for _ in 0..done {
            e.undo(&mut s).unwrap();
        }
        assert!(e.stale_zones().is_empty(), "{name}: stale after undo");
    }
    assert!(
        s.serialize(name).unwrap() == original,
        "{name}: every byte restored"
    );
    cases
}

#[test]
fn edited_boards_count_as_kicad_drc() {
    if !common::kicad_cli().exists() {
        common::skip("edited_boards_count_as_kicad_drc", "kicad-cli absent");
        return;
    }
    let per_board: usize = std::env::var("METACLAW_FILL_SEQUENCES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let jobs: usize = std::env::var("METACLAW_DRC_JOBS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
        .max(1);
    let dir = common::scratch("fill-policy");
    let mut cases = Vec::new();
    let mut neutral = 0;
    let mut neutral_names = BTreeSet::new();
    for tb in common::boards_under_test() {
        let (name, path) = (tb.name.as_str(), &tb.path);
        // A seed of the board's name, so that a board keeps its sequences when the list changes.
        let seed = name
            .bytes()
            .fold(0x51u64, |h, c| h.wrapping_mul(31).wrapping_add(c as u64));
        let t = Instant::now();
        cases.extend(edit_board(name, path, per_board, &dir, seed));
        if tb.neutral {
            neutral += 1;
            neutral_names.insert(name.to_string());
        }
        println!(
            "{name}: {per_board} sequences edited, printed and undone in {:.1} s",
            t.elapsed().as_secs_f64()
        );
    }
    common::assert_neutral_coverage("edited_boards_count_as_kicad_drc", neutral);
    if cases.is_empty() {
        return;
    }
    let t = Instant::now();
    let next = AtomicUsize::new(0);
    let reports: Mutex<HashMap<usize, Value>> = Mutex::new(HashMap::new());
    std::thread::scope(|sc| {
        for _ in 0..jobs.min(cases.len()) {
            sc.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= cases.len() {
                        break;
                    }
                    if let Some(v) = common::drc_json(&cases[i].file) {
                        reports.lock().unwrap().insert(i, v);
                    }
                }
            });
        }
    });
    println!(
        "kicad-cli drc of {} boards ({jobs} at once): {:.1} s",
        cases.len(),
        t.elapsed().as_secs_f64()
    );
    let reports = reports.into_inner().unwrap();
    let mut failures = Vec::new();
    let mut notes = Vec::new();
    let mut agree = 0;
    let mut agree_neutral = (0, 0);
    for (i, c) in cases.iter().enumerate() {
        let Some(drc) = reports.get(&i) else {
            failures.push(format!("{}: no DRC report", c.label));
            continue;
        };
        if !common::unconnected_listed_in_full(drc) {
            println!(
                "SKIPPED {}: KiCad's report lists only its first {} unconnected items",
                c.label,
                common::KICAD_DRC_UNCONNECTED_LISTED
            );
            continue;
        }
        let mut theirs = drc["unconnected_items"].as_array().map_or(0, Vec::len);
        let mut f = compare(&c.label, &c.snap, drc, &mut notes);
        // KiCad itself is not deterministic where a cluster without pads joins two nets (the net it
        // keeps depends on its item order: the same file gave 2 and 3 unconnected in four runs on
        // 2026-11-15). On a difference, run KiCad's DRC again, up to three times.
        let mut runs = 1;
        while !f.is_empty() && runs < 4 {
            runs += 1;
            let Some(again) = common::drc_json(&c.file) else {
                break;
            };
            let g = compare(&c.label, &c.snap, &again, &mut Vec::new());
            if g.is_empty() {
                notes.push(format!(
                    "{}: KiCad's run {runs} agrees; an earlier run gave {theirs} unconnected: {f:?}",
                    c.label
                ));
                theirs = again["unconnected_items"].as_array().map_or(0, Vec::len);
                f = g;
            }
        }
        println!(
            "{}: {} commands, zones needing refill {}; unconnected: KiCad {theirs}, ours (as file) {}, \
             ours leaving stale fills out {}; {}",
            c.label,
            c.commands.len(),
            c.snap.stale,
            c.snap.unconnected,
            c.snap.unconnected_leave_out,
            if f.is_empty() { "same" } else { "DIFFERENT" }
        );
        let on_neutral = neutral_names.contains(c.label.split('#').next().unwrap_or(""));
        if on_neutral {
            agree_neutral.1 += 1;
        }
        if f.is_empty() {
            agree += 1;
            if on_neutral {
                agree_neutral.0 += 1;
            }
        } else {
            for cmd in &c.commands {
                println!("    {cmd}");
            }
        }
        failures.extend(f);
    }
    for n in &notes {
        println!("  note: {n}");
    }
    for f in &failures {
        println!("FAIL {f}");
    }
    println!(
        "{agree} of {} edited boards agree with KiCad ({} of {} on the {neutral} neutral boards)",
        cases.len(),
        agree_neutral.0,
        agree_neutral.1
    );
    assert!(failures.is_empty(), "{} differences", failures.len());
    common::remove_scratch(&dir);
}
