//! Connectivity against KiCad: `kicad-cli pcb drc --severity-all --format json` on an untouched copy of
//! each board lists the unconnected items (pairs of items, one per missing connection), the dangling track
//! ends and the dangling vias. This crate must find the same number per net, and for every pair KiCad
//! names either the same pair or two items in different islands of that net whose islands KiCad's pairs
//! join into one tree (the same islands, joined at other anchors); every difference is printed item by
//! item. Boards: the boards under test (`common::boards_under_test`: KiCad demo boards, then the
//! reference project's boards), the LMX2820 board and seven more KiCad demos.

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Instant;

use metaclaw_kicad_pcb::{
    Board, Connectivity, Copper, ItemRef, Untrusted, dangling_track_ends, dangling_vias,
};
use serde_json::Value;

fn net_of_description(d: &str) -> Option<String> {
    let a = d.find('[')?;
    let b = d[a..].find(']')? + a;
    Some(d[a + 1..b].to_string())
}

struct Ours {
    board: Board,
    copper: Copper,
    conn: Connectivity,
}

fn island_of(o: &Ours, net: u32, r: ItemRef) -> Vec<usize> {
    let ids: Vec<u32> = o.copper.of_item(r).to_vec();
    let Some(nc) = o.conn.net(net) else {
        return Vec::new();
    };
    nc.islands
        .iter()
        .enumerate()
        .filter(|(_, i)| i.counted && ids.iter().any(|id| i.copper.binary_search(id).is_ok()))
        .map(|(k, _)| k)
        .collect()
}

fn check_board(name: &str, path: &Path, failures: &mut Vec<String>) {
    let dir = common::scratch(&format!("conn-{name}"));
    let copy = common::copy_board(path, &dir);
    let Some(drc) = common::drc_json(&copy) else {
        common::skip("connectivity", "kicad-cli absent");
        return;
    };
    if !common::unconnected_listed_in_full(&drc) {
        common::skip(
            &format!("connectivity of {name}"),
            &format!(
                "KiCad's DRC report lists only its first {} unconnected items",
                common::KICAD_DRC_UNCONNECTED_LISTED
            ),
        );
        common::remove_scratch(&dir);
        return;
    }
    let l = common::load(path);
    let t = Instant::now();
    let copper = Copper::build(&l.board, &l.doc);
    let copper_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let none = Untrusted::new();
    let conn = Connectivity::build(&l.board, &copper, &none);
    let conn_ms = t.elapsed().as_secs_f64() * 1e3;
    let o = Ours {
        board: l.board,
        copper,
        conn,
    };
    let b = &o.board;
    let key = |r: ItemRef| b.key_of(r).to_string();
    // Ours: per net the pairs of item keys.
    let mut ours: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for e in o.conn.edges() {
        ours.entry(b.net(e.net).name.clone())
            .or_default()
            .push((key(e.from), key(e.to)));
    }
    let mut theirs: BTreeMap<String, Vec<(String, String, String, String)>> = BTreeMap::new();
    for u in drc["unconnected_items"]
        .as_array()
        .cloned()
        .unwrap_or_default()
    {
        let items = u["items"].as_array().cloned().unwrap_or_default();
        if items.len() != 2 {
            continue;
        }
        let d0 = items[0]["description"].as_str().unwrap_or("").to_string();
        let net = net_of_description(&d0).unwrap_or_default();
        theirs.entry(net).or_default().push((
            items[0]["uuid"].as_str().unwrap_or("").to_string(),
            items[1]["uuid"].as_str().unwrap_or("").to_string(),
            d0,
            items[1]["description"].as_str().unwrap_or("").to_string(),
        ));
    }
    let n_ours: usize = ours.values().map(Vec::len).sum();
    let n_theirs: usize = theirs.values().map(Vec::len).sum();
    let mut same_pairs = 0;
    let mut same_islands = 0;
    let mut notes = Vec::new();
    let nets: BTreeSet<&String> = ours.keys().chain(theirs.keys()).collect();
    for net in nets {
        let a = ours.get(net).cloned().unwrap_or_default();
        let k = theirs.get(net).cloned().unwrap_or_default();
        if a.len() != k.len() {
            failures.push(format!(
                "{name}: net {net}: ours {} unconnected, KiCad {} (ours {:?}, KiCad {:?})",
                a.len(),
                k.len(),
                a,
                k.iter().map(|x| (&x.2, &x.3)).collect::<Vec<_>>()
            ));
            continue;
        }
        let Some(ni) = b.net_by_name(net) else {
            failures.push(format!("{name}: net {net} unknown here"));
            continue;
        };
        let ours_set: BTreeSet<(String, String)> = a
            .iter()
            .map(|(x, y)| {
                if x <= y {
                    (x.clone(), y.clone())
                } else {
                    (y.clone(), x.clone())
                }
            })
            .collect();
        // KiCad's pairs must join our counted islands into one tree.
        let counted: Vec<usize> = o
            .conn
            .net(ni)
            .map(|nc| {
                nc.islands
                    .iter()
                    .enumerate()
                    .filter(|(_, i)| i.counted)
                    .map(|(k, _)| k)
                    .collect()
            })
            .unwrap_or_default();
        let mut parent: HashMap<usize, usize> = counted.iter().map(|&c| (c, c)).collect();
        fn find(p: &mut HashMap<usize, usize>, x: usize) -> usize {
            let mut x = x;
            while p[&x] != x {
                x = p[&x];
            }
            x
        }
        let mut tree_ok = true;
        for (u0, u1, d0, d1) in &k {
            let pair = if u0 <= u1 {
                (u0.clone(), u1.clone())
            } else {
                (u1.clone(), u0.clone())
            };
            let (Some(r0), Some(r1)) = (b.find_key(u0), b.find_key(u1)) else {
                notes.push(format!(
                    "{name}: {net}: KiCad item not found here: {d0} / {d1}"
                ));
                tree_ok = false;
                continue;
            };
            if ours_set.contains(&pair) {
                same_pairs += 1;
            } else {
                notes.push(format!(
                    "{name}: {net}: KiCad joins {d0} ({u0}) and {d1} ({u1}); ours joins {:?}",
                    a
                ));
            }
            let (i0, i1) = (island_of(&o, ni, r0), island_of(&o, ni, r1));
            // A zone has one island per filled polygon: take one that is not the other item's.
            let pick = i0
                .iter()
                .flat_map(|&x| i1.iter().map(move |&y| (x, y)))
                .find(|(x, y)| x != y);
            match pick {
                Some((x, y)) => {
                    let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                    parent.insert(rx, ry);
                }
                None => {
                    notes.push(format!(
                        "{name}: {net}: KiCad's pair {d0} / {d1} is not between two of our islands                          (islands {i0:?} / {i1:?})"
                    ));
                    tree_ok = false;
                }
            }
        }
        let roots: BTreeSet<usize> = counted.iter().map(|&c| find(&mut parent, c)).collect();
        if tree_ok && roots.len() <= 1 {
            same_islands += k.len();
        } else {
            failures.push(format!(
                "{name}: net {net}: KiCad's {} pairs do not join our {} islands into one",
                k.len(),
                counted.len()
            ));
        }
    }
    // Dangling ends and vias.
    let mut kicad_tracks: BTreeSet<String> = BTreeSet::new();
    let mut kicad_vias: BTreeSet<String> = BTreeSet::new();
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
    let ends = dangling_track_ends(b, &o.copper, &none, None);
    let our_tracks: BTreeSet<String> = ends.iter().map(|e| key(e.track)).collect();
    let our_vias: BTreeSet<String> = dangling_vias(b, &o.copper, &none, None)
        .into_iter()
        .map(key)
        .collect();
    // Explained differences (README, "Connectivity"): two LMX2820 arcs lying wholly inside one pad, which
    // KiCad flags although its DRC ignores tracks inside pads; KiCad's pad shape here (imported board)
    // does not reach both ends, ours does.
    let known: BTreeSet<&str> = [
        "7c4ce064-1097-4e40-928c-a74631d8c218",
        "fba20715-caf7-48f8-9fc5-e2c1e098ba86",
    ]
    .into_iter()
    .collect();
    // A rule the project sets to "ignore" is not in KiCad's report (One-Air-Max ignores both).
    let ignored = common::ignored_rules(path);
    for (what, rule, a, k) in [
        (
            "dangling tracks",
            "track_dangling",
            &our_tracks,
            &kicad_tracks,
        ),
        ("dangling vias", "via_dangling", &our_vias, &kicad_vias),
    ] {
        if ignored.contains(rule) {
            println!(
                "  {name}: {what}: not compared (the project ignores {rule}; ours {})",
                a.len()
            );
            continue;
        }
        let only_ours: Vec<&String> = a.difference(k).collect();
        let only_kicad: Vec<&String> = k
            .difference(a)
            .filter(|u| {
                let explained = known.contains(u.as_str());
                if explained {
                    println!("  {name}: {what}: KiCad only {u} (explained)");
                }
                !explained
            })
            .collect();
        if !only_ours.is_empty() || !only_kicad.is_empty() {
            failures.push(format!(
                "{name}: {what}: ours {} KiCad {}; only ours {only_ours:?}; only KiCad {only_kicad:?}",
                a.len(),
                k.len()
            ));
        }
    }
    println!(
        "{name}: unconnected ours {n_ours}, KiCad {n_theirs}; same pairs {same_pairs}, same islands {same_islands}; \
         dangling tracks ours {} KiCad {}, dangling vias ours {} KiCad {}; copper {} pieces built in {copper_ms:.1} ms, \
         connectivity of {} nets {conn_ms:.1} ms",
        our_tracks.len(),
        kicad_tracks.len(),
        our_vias.len(),
        kicad_vias.len(),
        o.copper.len(),
        o.conn.nets().len()
    );
    for n in &notes {
        println!("  {n}");
    }
    if n_ours != n_theirs {
        failures.push(format!(
            "{name}: unconnected ours {n_ours} KiCad {n_theirs}"
        ));
    }
    common::remove_scratch(&dir);
}

#[test]
fn connectivity_matches_kicad() {
    if !common::kicad_cli().exists() && std::env::var_os("METACLAW_DRC_REPORTS").is_none() {
        common::skip("connectivity_matches_kicad", "kicad-cli absent");
        return;
    }
    let demos = common::demos_dir();
    let under_test = common::boards_under_test();
    let neutral = under_test.iter().filter(|b| b.neutral).count();
    let mut boards: Vec<(String, std::path::PathBuf)> =
        under_test.into_iter().map(|b| (b.name, b.path)).collect();
    for (name, p) in [
        ("lmx2820", common::lmx2820()),
        (
            "pic_programmer",
            demos.join("pic_programmer/pic_programmer.kicad_pcb"),
        ),
        ("stickhub", demos.join("stickhub/StickHub.kicad_pcb")),
        (
            "multichannel_unrouted",
            demos.join("multichannel/multichannel_mixer-unrouted.kicad_pcb"),
        ),
        // Copper drawings with a net (two filled `gr_rect` join a USB shell's pads).
        (
            "one_air_max",
            demos.join("openair-max/One-Air-Max.kicad_pcb"),
        ),
        // Teardrop zones without a uuid in the file.
        (
            "complex_hierarchy",
            demos.join("complex_hierarchy/complex_hierarchy.kicad_pcb"),
        ),
        (
            "multichannel",
            demos.join("multichannel/multichannel_mixer.kicad_pcb"),
        ),
        (
            "coldfire",
            demos.join("kit-dev-coldfire-xilinx_5213/kit-dev-coldfire-xilinx_5213.kicad_pcb"),
        ),
    ] {
        boards.push((name.to_string(), p));
    }
    common::assert_neutral_coverage("connectivity_matches_kicad", neutral);
    let mut failures = Vec::new();
    let mut ran = 0;
    for (name, p) in &boards {
        if !p.exists() {
            common::skip(
                "connectivity_matches_kicad",
                &format!("{name}: {} absent", p.display()),
            );
            continue;
        }
        check_board(name, p, &mut failures);
        ran += 1;
    }
    println!("connectivity: {ran} boards");
    for f in &failures {
        println!("FAIL {f}");
    }
    assert!(failures.is_empty(), "{} differences", failures.len());
}

#[allow(dead_code)]
fn print_value(v: &Value) {
    println!("{v}");
}

/// A small board: two pads of net A joined only by a filled copper drawing with net A, and a via of net
/// A standing on a pad of net B, free or not.
fn drawing_and_via_board(drawing_net: &str, via_free: &str) -> Ours {
    let text = format!(
        r#"(kicad_pcb (version 20241229) (generator "hand")
  (layers (0 "F.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user))
  (net 0 "") (net 1 "A") (net 2 "B")
  (footprint "T:Two" (layer "F.Cu") (uuid "f0000000-0000-0000-0000-000000000001") (at 10 10)
    (pad "1" smd rect (at -2 0) (size 1 1) (layers "F.Cu") (net 1 "A") (uuid "a0000000-0000-0000-0000-000000000001"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 1 "A") (uuid "a0000000-0000-0000-0000-000000000002")))
  (footprint "T:One" (layer "F.Cu") (uuid "f0000000-0000-0000-0000-000000000002") (at 20 10)
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "B") (uuid "b0000000-0000-0000-0000-000000000001")))
  (gr_rect (start 7.5 9.8) (end 12.5 10.2) (stroke (width 0.1) (type solid)) (fill yes) (layer "F.Cu")
    {drawing_net} (uuid "c0000000-0000-0000-0000-000000000001"))
  (via (at 20.3 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") {via_free} (net 1)
    (uuid "d0000000-0000-0000-0000-000000000001"))
)"#
    );
    let doc = metaclaw_kicad::parse(text).expect("parse");
    let board = Board::build(&doc).expect("build");
    let copper = Copper::build(&board, &doc);
    let conn = Connectivity::build(&board, &copper, &Untrusted::new());
    Ours {
        board,
        copper,
        conn,
    }
}

#[test]
fn copper_drawings_with_a_net_connect_and_free_vias_keep_their_net() {
    let net = |o: &Ours, name: &str| o.board.net_by_name(name).expect("net");
    let unconnected = |o: &Ours, name: &str| o.conn.net(net(o, name)).map_or(0, |n| n.edges.len());
    // The drawing with net A joins the two pads of A (KiCad 9+: a board drawing on copper with a net is
    // connected copper); without a net it is not copper, and A has one unconnected item. The free via
    // stands alone in A (an island of its own); B's pad is alone in B.
    let joined = drawing_and_via_board("(net 1)", "(free yes)");
    assert!(
        joined.conn.propagated().is_empty(),
        "a free via keeps its net"
    );
    assert_eq!(
        unconnected(&joined, "A"),
        1,
        "the two pads joined, the via apart"
    );
    let apart = drawing_and_via_board("", "(free yes)");
    assert_eq!(unconnected(&apart, "A"), 2, "pad, pad and via apart");
    // A via that is not free takes the net of the pad it stands on (KiCad's net propagation).
    let moved = drawing_and_via_board("(net 1)", "");
    let p = moved.conn.propagated();
    assert_eq!(p.len(), 1, "the via takes B's net: {p:?}");
    assert_eq!(p[0].2, net(&moved, "B"));
    assert_eq!(
        unconnected(&moved, "A"),
        0,
        "A: the two pads joined by the drawing"
    );
}
