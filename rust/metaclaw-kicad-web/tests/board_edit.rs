//! Step W2 (feature `pcb`): board commands across the boundary, natively (the same code the browser's
//! `KicadProject.step` runs). Real-file tests read the reference project (`tests/common/mod.rs`, `METACLAW_REFERENCE_PROJECT`) and skip with a
//! printed reason when it is absent. No count of a board is written here: expected values come from the model
//! itself or from a board rebuilt from the printed text. The edits of existing copper (a via, a track) run on
//! `common::routed_project` (the reference project when routed, else KiCad's `video` demo).
//!
//! What is proved: every page command op runs on each board and its undo gives back the original bytes; the
//! page's slots after applying the step replies' buffers equal a full rebuild from the printed text (slot by
//! slot, record by record, items named by key); ids are the same before and after 200 random commands with
//! undo and redo; a refused command leaves bytes, revision, history and ids unchanged. Times are printed.
#![cfg(feature = "pcb")]

mod common;

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use common::{fixture, read};
use metaclaw_kicad::parse_bytes;
use metaclaw_kicad_pcb::ItemKind;
use metaclaw_kicad_web::ErrorKind;
use metaclaw_kicad_web::board::{BOARD_WIDE_LAYER, BoardModel, NO_ITEM, Slot, cls};
use metaclaw_kicad_web::board_edit::{BoardStepPart, DragTransform};
use metaclaw_kicad_web::project::{FileSet, ProjectSession, StepReply};

fn board_path(name: &str) -> String {
    format!("{name}/{name}.kicad_pcb")
}

/// The page's view of the board: every slot it loaded, replaced by the buffers of each step reply.
#[derive(Default)]
struct Page {
    slots: BTreeMap<(u32, u32), Slot>,
}

impl Page {
    fn load(s: &ProjectSession) -> Page {
        let n = s.board_summary().unwrap().layers.len() as u8;
        let all: Vec<u8> = (0..n).collect();
        let mut p = Page::default();
        // Every (layer, class) pair is asked for, so every pair is "loaded" (empty ones too).
        for l in &all {
            for c in cls::LAYER_ORDER {
                p.slots.insert(
                    (u32::from(*l), c),
                    Slot {
                        layer: u32::from(*l),
                        cls: c,
                        ..Slot::default()
                    },
                );
            }
        }
        for sl in s.board_layers(&all, cls::LAYER_ALL).unwrap() {
            p.slots.insert((sl.layer, sl.cls), sl);
        }
        let d = s.board_drills().unwrap();
        p.slots.insert((BOARD_WIDE_LAYER, cls::DRILL), d);
        let o = s.board_outline().unwrap();
        p.slots.insert((BOARD_WIDE_LAYER, cls::LINE), o);
        p
    }

    fn apply(&mut self, part: &BoardStepPart) {
        for b in &part.buffers {
            self.slots.insert((b.layer, b.cls), b.clone());
        }
    }
}

/// A slot as a map from item key to its records (each record the bits of its numbers, sorted), so two slots of
/// the same content compare equal whatever order the items were appended in and whatever ids they carry.
fn canon(s: &Slot, key: &dyn Fn(u32) -> String) -> BTreeMap<String, Vec<Vec<u32>>> {
    let mut out: BTreeMap<String, Vec<Vec<u32>>> = BTreeMap::new();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
    let name = |id: u32| {
        if id == NO_ITEM {
            "-".to_string()
        } else {
            key(id)
        }
    };
    match s.cls {
        cls::SEG | cls::LINE | cls::ZONE_OUTLINE | cls::CIRCLE | cls::DRILL => {
            let stride = if s.cls == cls::CIRCLE { 3 } else { 5 };
            for k in 0..s.count as usize {
                let mut r = bits(&s.floats[stride * k..stride * k + stride]);
                if s.cls == cls::DRILL {
                    r.push(u32::from(s.bytes[k]));
                }
                out.entry(name(s.items[k])).or_default().push(r);
            }
        }
        cls::SHAPE | cls::ZONE => {
            for t in s.indices.chunks(3) {
                let mut r = Vec::new();
                for &v in t {
                    r.extend(bits(&s.floats[2 * v as usize..2 * v as usize + 2]));
                }
                out.entry(name(s.items[t[0] as usize])).or_default().push(r);
            }
        }
        cls::TEXT => {
            for k in 0..s.count as usize {
                let mut r = bits(&s.floats[7 * k..7 * k + 7]);
                r.push(u32::from(s.flags[k]));
                let (a, b) = (s.indices[k] as usize, s.indices[k + 1] as usize);
                r.extend(s.bytes[a..b].iter().map(|&x| u32::from(x)));
                out.entry(name(s.items[k])).or_default().push(r);
            }
        }
        _ => {}
    }
    for v in out.values_mut() {
        v.sort();
    }
    out
}

/// The page's slots equal those of a board model built from the session's printed text: slot by slot.
fn page_equals_rebuild(s: &ProjectSession, name: &str, page: &Page, what: &str) {
    let path = board_path(name);
    let bytes = s.serialize(&path).unwrap();
    let doc = parse_bytes(&bytes).unwrap();
    let pro = common::pro_text(name);
    let mut fresh = BoardModel::open(&path, &doc, pro.as_deref(), None).unwrap();
    let keys: HashMap<u32, String> = s.board_id_keys().unwrap().into_iter().collect();
    let ours = |id: u32| {
        keys.get(&id)
            .cloned()
            .unwrap_or_else(|| format!("dead#{id}"))
    };
    let n = fresh.board().layers.list.len() as u8;
    let all: Vec<u8> = (0..n).collect();
    let mut theirs: BTreeMap<(u32, u32), Slot> = BTreeMap::new();
    for sl in fresh.layers(&doc, &all, cls::LAYER_ALL).unwrap() {
        theirs.insert((sl.layer, sl.cls), sl);
    }
    theirs.insert((BOARD_WIDE_LAYER, cls::DRILL), fresh.drills());
    theirs.insert((BOARD_WIDE_LAYER, cls::LINE), fresh.outline());
    let fresh_key = |id: u32| {
        fresh
            .ids
            .item(id)
            .map(|r| fresh.board().key_of(r).to_string())
            .unwrap_or_else(|| format!("unknown#{id}"))
    };
    let mut differ = Vec::new();
    for (k, mine) in &page.slots {
        let a = canon(mine, &ours);
        let b = theirs
            .get(k)
            .map(|t| canon(t, &fresh_key))
            .unwrap_or_default();
        if a != b {
            let extra: Vec<&String> = a
                .keys()
                .filter(|x| a.get(*x) != b.get(*x))
                .take(3)
                .collect();
            differ.push(format!(
                "{k:?} ({} vs {} items; first {extra:?})",
                a.len(),
                b.len()
            ));
        }
    }
    for k in theirs.keys() {
        if !page.slots.contains_key(k) && theirs[k].count > 0 {
            differ.push(format!("{k:?} missing on the page"));
        }
    }
    assert!(
        differ.is_empty(),
        "{name} after {what}: slots differ from a rebuild: {differ:?}"
    );
}

fn step(s: &ProjectSession, json: serde_json::Value) -> StepReply {
    s.step_json(&json.to_string())
        .unwrap_or_else(|e| panic!("step {json} refused: {e:?}"))
}

fn part(r: &StepReply) -> &BoardStepPart {
    r.board.as_ref().expect("a board step has a board part")
}

/// Ids of footprints by reference, and the first via, the first straight track, a 0402 part.
struct Picks {
    by_ref: HashMap<String, u32>,
    via: u32,
    track: u32,
    track_net: String,
    small: u32,
    small_ref: String,
}

fn picks(s: &ProjectSession) -> Picks {
    let parts = s.board_parts().unwrap();
    let by_ref: HashMap<String, u32> = parts.iter().map(|p| (p.reference.clone(), p.id)).collect();
    let keys = s.board_id_keys().unwrap();
    let mut via = NO_ITEM;
    let mut track = NO_ITEM;
    for (id, _) in &keys {
        let sheet = s.board_properties(&[*id]).unwrap();
        let group = sheet
            .groups
            .first()
            .map(|g| g.label.clone())
            .unwrap_or_default();
        if via == NO_ITEM && group == "Via" {
            via = *id;
        }
        if track == NO_ITEM && group == "Track" {
            track = *id;
        }
        if via != NO_ITEM && track != NO_ITEM {
            break;
        }
    }
    let net = s
        .board_properties(&[track])
        .unwrap()
        .groups
        .iter()
        .flat_map(|g| g.rows.iter())
        .find(|r| r.key == "net")
        .and_then(|r| r.value.as_str().map(str::to_string))
        .unwrap_or_default();
    let small = parts
        .iter()
        .find(|p| p.lib_id.contains("0402") && p.side == "front")
        .or_else(|| parts.iter().find(|p| p.side == "front"))
        .unwrap();
    Picks {
        by_ref,
        via,
        track,
        track_net: net,
        small: small.id,
        small_ref: small.reference.clone(),
    }
}

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Every op of the page union, one after the other on the routed project: the page's slots equal a rebuild after
/// each, the reply names what changed, and undoing all of them gives back the original bytes.
#[test]
fn every_op_on_both_boards_matches_a_rebuild_and_undoes_to_the_bytes() {
    let Some((set, project)) =
        common::routed_project("every_op_on_both_boards_matches_a_rebuild_and_undoes_to_the_bytes")
    else {
        return;
    };
    for name in [project.as_str()] {
        let s = set.open_project(name, true).unwrap();
        let path = board_path(name);
        let original = s.serialize(&path).unwrap();
        let mut page = Page::load(&s);
        let start_ids = s.board_id_keys().unwrap();
        let p = picks(&s);
        let fp = p.small;
        let ops: Vec<(&str, serde_json::Value)> = vec![
            (
                "move",
                serde_json::json!({ "execute": { "op": "pcb_move", "items": [fp], "dx": 2.54, "dy": -1.27 } }),
            ),
            (
                "rotate",
                serde_json::json!({ "execute": { "op": "pcb_rotate", "items": [fp], "angle": 90 } }),
            ),
            (
                "rotate about",
                serde_json::json!({ "execute": { "op": "pcb_rotate", "items": [fp], "angle": -45, "about": [10.0, 10.0] } }),
            ),
            (
                "flip",
                serde_json::json!({ "execute": { "op": "pcb_flip", "items": [fp] } }),
            ),
            (
                "set value",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "value", "value": "4.7k" } }),
            ),
            (
                "set x",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "x", "value": 50.0 } }),
            ),
            (
                "set rotation",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "rotation", "value": 30.0 } }),
            ),
            (
                "set side",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "side", "value": "front" } }),
            ),
            (
                "set locked",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "locked", "value": true } }),
            ),
            (
                "set width",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.track], "key": "width", "value": 0.2 } }),
            ),
            (
                "move track",
                serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.track], "dx": 0.5, "dy": 0.0 } }),
            ),
            (
                "delete via",
                serde_json::json!({ "execute": { "op": "pcb_delete", "items": [p.via] } }),
            ),
            (
                "add track",
                serde_json::json!({ "execute": { "op": "pcb_add_track", "net": p.track_net, "layer": "F.Cu", "width": 0.15, "points": [[30.0, 40.0], [32.0, 40.0], [33.0, 41.0]] } }),
            ),
            (
                "add via",
                serde_json::json!({ "execute": { "op": "pcb_add_via", "at": [31.0, 45.0], "net": p.track_net, "diameter": 0.6, "drill": 0.3, "from": "F.Cu", "to": "B.Cu" } }),
            ),
            (
                "move+rotate+flip",
                serde_json::json!({ "execute": [
                { "op": "pcb_set", "items": [fp], "key": "locked", "value": false },
                { "op": "pcb_move", "items": [fp], "dx": 1.0, "dy": 1.0 },
                { "op": "pcb_rotate", "items": [fp], "angle": 90, "about": [20.0, 20.0] },
                { "op": "pcb_flip", "items": [fp] } ] }),
            ),
        ];
        let mut applied = 0usize;
        for (what, json) in &ops {
            let t = Instant::now();
            let r = step(&s, json.clone());
            let took = ms(t);
            let bp = part(&r);
            page.apply(bp);
            println!(
                "{name} {what}: {took:.1} ms; label {:?}; slots {}, buffers {}, added {}, changed {}, removed {}, stale zones {}, ratsnest {}, scene3d {}",
                r.label,
                bp.slots.len(),
                bp.buffers.len(),
                bp.added.len(),
                bp.changed.len(),
                bp.removed.len(),
                bp.stale_zones.len(),
                bp.ratsnest,
                bp.scene3d
            );
            assert!(r.documents.contains(&path));
            assert!(
                !bp.slots.is_empty() || *what == "set locked",
                "{what}: no dirty slot"
            );
            if what.starts_with("add") {
                assert!(
                    !bp.added.is_empty() && r.select == bp.added,
                    "{what}: selects what it added"
                );
            }
            if *what == "delete via" {
                assert_eq!(bp.removed, vec![p.via]);
            }
            page_equals_rebuild(&s, name, &page, what);
            applied += 1;
        }
        // Undo every step: the original bytes, the original ids.
        for k in 0..applied {
            let t = Instant::now();
            let r = s.undo().unwrap();
            if k == 0 {
                println!("{name} undo of {:?}: {:.1} ms", r.label, ms(t));
            }
            page.apply(part(&r));
        }
        assert_eq!(
            s.serialize(&path).unwrap(),
            original,
            "{name}: undo gives the original bytes"
        );
        assert_eq!(
            s.board_id_keys().unwrap(),
            start_ids,
            "{name}: the original ids"
        );
        page_equals_rebuild(&s, name, &page, "undo of every step");
        // Redo all and undo all again.
        for _ in 0..applied {
            page.apply(part(&s.redo().unwrap()));
        }
        page_equals_rebuild(&s, name, &page, "redo of every step");
        for _ in 0..applied {
            page.apply(part(&s.undo().unwrap()));
        }
        assert_eq!(s.serialize(&path).unwrap(), original);
        assert_eq!(s.board_id_keys().unwrap(), start_ids);
        let _ = p.by_ref.len();
        let _ = &p.small_ref;
    }
}

/// A refused command (several kinds) changes nothing: bytes, revision, history, ids.
#[test]
fn refused_commands_change_nothing() {
    let Some((set, project)) = common::routed_project("refused_commands_change_nothing") else {
        return;
    };
    let name = project.as_str();
    let s = set.open_project(name, true).unwrap();
    let path = board_path(name);
    let p = picks(&s);
    // A locked footprint to refuse moving.
    step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.small], "key": "locked", "value": true } }),
    );
    let bytes = s.serialize(&path).unwrap();
    let rev = s.revision();
    let hist = s.history().unwrap();
    let ids = s.board_id_keys().unwrap();
    let cap = s.board_summary().unwrap().item_capacity;
    let cases: Vec<(serde_json::Value, ErrorKind)> = vec![
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.small], "dx": 1, "dy": 0 } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [cap + 7], "dx": 1, "dy": 0 } }),
            ErrorKind::UnknownItem,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.via], "dx": 0, "dy": 0 } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [], "dx": 1, "dy": 0 } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.via], "dx": 1, "dy": 0, "bogus": 1 } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.via], "dx": 5000, "dy": 0 } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.via], "key": "diameter", "value": 0.5 } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.via], "key": "colour", "value": 1 } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.track], "key": "width", "value": "wide" } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_set", "items": [p.track], "key": "width", "value": -1 } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.2, "points": [[1, 1], [1, 1]] } }),
            ErrorKind::BadCommand,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "No.Such", "width": 0.2, "points": [[1, 1], [2, 1]] } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_add_via", "at": [1, 1], "diameter": 0.6, "drill": 0.3, "from": "F.Cu", "to": "F.Cu" } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_flip", "items": [p.track] } }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_adopt", "path": "x.kicad_pcb", "scope": "fills" } }),
            ErrorKind::Unavailable,
        ),
        // No routing in the studio (2026-11-15): there is no "routing" scope.
        (
            serde_json::json!({ "execute": { "op": "pcb_adopt", "path": "x.kicad_pcb", "scope": "routing" } }),
            ErrorKind::BadCommand,
        ),
        // A list whose second command fails: the first is taken back.
        (
            serde_json::json!({ "execute": [
            { "op": "pcb_move", "items": [p.via], "dx": 1, "dy": 0 },
            { "op": "pcb_delete", "items": [cap + 9] } ] }),
            ErrorKind::UnknownItem,
        ),
        (
            serde_json::json!({ "execute": [
            { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.2, "points": [[1, 1], [2, 1]] },
            { "op": "pcb_move", "items": [p.small], "dx": 1, "dy": 0 } ] }),
            ErrorKind::Refused,
        ),
        (
            serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.via], "dx": 1, "dy": 0 }, "expectRevision": rev + 3 }),
            ErrorKind::StaleRevision,
        ),
    ];
    for (json, kind) in cases {
        let e = s.step_json(&json.to_string()).unwrap_err();
        assert_eq!(e.kind, kind, "{json}: {e:?}");
        assert!(
            !e.message.contains("-4"),
            "no uuid in the sentence: {}",
            e.message
        );
        assert_eq!(
            s.serialize(&path).unwrap(),
            bytes,
            "{json} changed the bytes"
        );
        assert_eq!(s.revision(), rev, "{json} changed the revision");
        assert_eq!(s.history().unwrap(), hist, "{json} changed the history");
        assert_eq!(s.board_id_keys().unwrap(), ids, "{json} changed the ids");
    }
    let e = s
        .step_json(&serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.small], "dx": 1, "dy": 0 } }).to_string())
        .unwrap_err();
    println!("locked sentence: {:?}", e.message);
    assert_eq!(e.message, format!("{} is locked.", p.small_ref));
}

/// Ids are the same before and after 200 random commands with undo and redo: an item keeps its id for the
/// life of the session, a restored item gets its old id, a new item never takes an id another item had. The
/// page's slots equal a rebuild at checkpoints, and undoing everything gives the original bytes and ids.
#[test]
fn ids_survive_200_random_commands_with_undo_and_redo() {
    let Some((set, project)) =
        common::routed_project("ids_survive_200_random_commands_with_undo_and_redo")
    else {
        return;
    };
    let name = project.as_str();
    let s = set.open_project(name, true).unwrap();
    let path = board_path(name);
    let original = s.serialize(&path).unwrap();
    let mut page = Page::load(&s);
    let start = s.board_id_keys().unwrap();
    let parts = s.board_parts().unwrap();
    let movable: Vec<u32> = parts.iter().map(|p| p.id).collect();
    let mut id_of: HashMap<String, u32> = start.iter().map(|(i, k)| (k.clone(), *i)).collect();
    let mut key_of: HashMap<u32, String> = start.iter().cloned().collect();
    let mut rng: u64 = 0x5eed_1234_abcd_0001;
    let mut next = |n: u64| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng % n
    };
    let mut done = 0usize;
    let mut undone = 0usize;
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    let mut steps = 0usize;
    let t0 = Instant::now();
    while steps < 200 {
        let choice = next(100);
        let fp = movable[next(movable.len() as u64) as usize];
        let (kind, json) = match choice {
            0..=19 => (
                "move",
                serde_json::json!({ "execute": { "op": "pcb_move", "items": [fp], "dx": (next(9) as f64 - 4.0) * 0.5, "dy": 0.25 } }),
            ),
            20..=29 => (
                "rotate",
                serde_json::json!({ "execute": { "op": "pcb_rotate", "items": [fp], "angle": 90 } }),
            ),
            30..=34 => (
                "flip",
                serde_json::json!({ "execute": { "op": "pcb_flip", "items": [fp] } }),
            ),
            35..=42 => (
                "value",
                serde_json::json!({ "execute": { "op": "pcb_set", "items": [fp], "key": "value", "value": format!("v{}", next(1000)) } }),
            ),
            43..=50 => {
                let x = 30.0 + next(100) as f64;
                let y = 30.0 + next(60) as f64;
                (
                    "add track",
                    serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.1, "points": [[x, y], [x + 1.0, y]] } }),
                )
            }
            51..=55 => {
                let x = 30.0 + next(100) as f64;
                (
                    "add via",
                    serde_json::json!({ "execute": { "op": "pcb_add_via", "at": [x, 50.0], "diameter": 0.4, "drill": 0.2, "from": "F.Cu", "to": "B.Cu" } }),
                )
            }
            56..=63 => {
                // Delete one of the items the board has now (a footprint, or anything else by id).
                let live = s.board_id_keys().unwrap();
                let (id, _) = live[next(live.len() as u64) as usize].clone();
                (
                    "delete",
                    serde_json::json!({ "execute": { "op": "pcb_delete", "items": [id] } }),
                )
            }
            64..=83 => ("undo", serde_json::json!({ "undo": true })),
            _ => ("redo", serde_json::json!({ "redo": true })),
        };
        let r = match s.step_json(&json.to_string()) {
            Ok(r) => r,
            Err(e) => {
                // Refusals are part of a random walk (nothing to undo, a deleted item, a footprint field).
                assert!(
                    matches!(
                        e.kind,
                        ErrorKind::History | ErrorKind::Refused | ErrorKind::UnknownItem
                    ),
                    "{kind}: {e:?}"
                );
                continue;
            }
        };
        steps += 1;
        *kinds.entry(kind).or_default() += 1;
        match kind {
            "undo" => {
                undone += 1;
                done = done.saturating_sub(1);
            }
            "redo" => {
                done += 1;
                undone = undone.saturating_sub(1);
            }
            _ => {
                done += 1;
                undone = 0;
            }
        }
        if let Some(bp) = &r.board {
            page.apply(bp);
        }
        for (id, key) in s.board_id_keys().unwrap() {
            if let Some(&old) = id_of.get(&key) {
                assert_eq!(old, id, "step {steps} {kind}: {key} changed its id");
            }
            if let Some(old) = key_of.get(&id) {
                assert_eq!(old, &key, "step {steps} {kind}: id {id} names another item");
            }
            id_of.insert(key.clone(), id);
            key_of.insert(id, key);
        }
        if steps.is_multiple_of(50) {
            page_equals_rebuild(&s, name, &page, &format!("random step {steps}"));
        }
    }
    let _ = undone;
    println!("200 random steps on {name} in {:.0} ms: {kinds:?}", ms(t0));
    while s.history().unwrap().can_undo {
        page.apply(part(&s.undo().unwrap()));
    }
    assert_eq!(
        s.serialize(&path).unwrap(),
        original,
        "undo of everything gives the bytes"
    );
    assert_eq!(
        s.board_id_keys().unwrap(),
        start,
        "undo of everything gives the ids"
    );
    page_equals_rebuild(&s, name, &page, "undo of everything");
    let _ = done;
}

/// Times of 3.5's step rows natively (release builds give the numbers; debug only checks they run), and the
/// ratsnest: lines equal the crate's unconnected count; `ratsnestOf` of a moving 0402 and of a moving BGA.
#[test]
fn step_and_ratsnest_times_on_the_routed_project() {
    let Some((set, project)) =
        common::routed_project("step_and_ratsnest_times_on_the_routed_project")
    else {
        return;
    };
    let s = set.open_project(&project, true).unwrap();
    let _page = Page::load(&s);
    let t = Instant::now();
    let r = s.board_ratsnest().unwrap();
    println!(
        "{project}: ratsnest (first: makes the board editable) {:.0} ms, {} lines",
        ms(t),
        r.open
    );
    assert_eq!(r.lines.len(), 4 * r.open as usize);
    assert_eq!(r.nets.len(), r.open as usize);
    assert_eq!(Some(r.open), s.board_summary().unwrap().unrouted);
    let t = Instant::now();
    let r2 = s.board_ratsnest().unwrap();
    println!("{project}: ratsnest again {:.1} ms", ms(t));
    assert_eq!(r, r2);
    let p = picks(&s);
    // The footprint with the most pads (a BGA or a large IC).
    let bga = s
        .board_parts()
        .unwrap()
        .iter()
        .max_by_key(|q| {
            s.board_properties(&[q.id]).unwrap().groups[0]
                .rows
                .iter()
                .find(|r| r.key == "pads")
                .and_then(|r| r.value.as_u64())
                .unwrap_or(0)
        })
        .map(|q| q.id)
        .unwrap();
    let _ = &p.by_ref;
    for (what, id) in [("0402", p.small), ("largest footprint", bga)] {
        let t = Instant::now();
        let lines = s
            .board_ratsnest_of(
                &[id],
                DragTransform {
                    dx: 3.0,
                    dy: 1.0,
                    ..DragTransform::default()
                },
            )
            .unwrap();
        println!(
            "{project}: ratsnestOf {what}: {:.1} ms, {} lines",
            ms(t),
            lines.len() / 4
        );
        assert!(lines.len() / 4 <= 512 && lines.len().is_multiple_of(4));
        assert!(!lines.is_empty());
    }
    let row = |what: &str, json: serde_json::Value| -> StepReply {
        let t = Instant::now();
        let r = step(&s, json);
        println!("{project}: {what} {:.1} ms", ms(t));
        r
    };
    row(
        "move 0402",
        serde_json::json!({ "execute": { "op": "pcb_move", "items": [p.small], "dx": 0.5, "dy": 0 } }),
    );
    row(
        "move largest footprint",
        serde_json::json!({ "execute": { "op": "pcb_move", "items": [bga], "dx": 0.5, "dy": 0 } }),
    );
    row(
        "add track",
        serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.12, "points": [[10.0, 10.0], [12.0, 10.0]] } }),
    );
    row(
        "delete via",
        serde_json::json!({ "execute": { "op": "pcb_delete", "items": [p.via] } }),
    );
    let t = Instant::now();
    s.undo().unwrap();
    println!("{project}: undo (delete via) {:.1} ms", ms(t));
    let t = Instant::now();
    let r3 = s.board_ratsnest().unwrap();
    println!(
        "{project}: ratsnest after steps {:.1} ms, {} lines",
        ms(t),
        r3.open
    );
}

/// W-V-1 (2026-11-15): background work never builds the editor. The zone units run out with the board still
/// read only; `scene3d` (the 2D -> 3D switch) and `ratsnest` answer from the read core between and after them;
/// only the first board command builds the editor.
#[test]
fn background_units_and_view_requests_never_build_the_editor() {
    let set = FileSet::new();
    set.put(
        "demo/kicad_saved_small.kicad_pcb",
        read(&fixture("kicad_saved_small.kicad_pcb")),
    )
    .unwrap();
    let name = set.projects().unwrap()[0].name.clone();
    let s = set.open_project(&name, false).unwrap();
    let all: Vec<u8> = (0..s.board_summary().unwrap().layers.len() as u8).collect();
    // The first `layers()` answer queues the zone build (without its fills).
    s.board_layers(&all, cls::LAYER_ALL & !cls::ZONE).unwrap();
    let mut units = 0;
    loop {
        // A view request between two units answers from the read core.
        s.board_scene3d().unwrap();
        assert!(!s.board_editing(), "a 3D scene request built the editor");
        if !s.board_zone_step().unwrap() {
            break;
        }
        units += 1;
        assert!(units < 10_000, "the zone build does not end");
    }
    assert_eq!(s.board_zones_pending(), 0);
    // Once the zone layers are done the background work is over: no further unit, still read only.
    assert!(!s.board_zone_step().unwrap());
    assert!(!s.board_editing(), "the background work built the editor");
    let read_only = s.board_ratsnest().unwrap();
    assert!(!s.board_editing(), "ratsnest() built the editor");
    let parts = s.board_parts().unwrap();
    step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_move", "items": [parts[0].id], "dx": 1, "dy": 1 } }),
    );
    assert!(
        s.board_editing(),
        "the first board command builds the editor"
    );
    // A finite but absurd angle is refused, as NaN is (review of 2026-11-15); ten turns are the limit.
    let revision = s.info().unwrap().revision;
    for angle in [1e308, -1e20, 3600.5] {
        let json = serde_json::json!({ "execute": { "op": "pcb_rotate", "items": [parts[0].id], "angle": angle } });
        let e = s.step_json(&json.to_string()).unwrap_err();
        assert_eq!(e.kind, ErrorKind::BadCommand, "angle {angle}");
    }
    assert_eq!(s.info().unwrap().revision, revision);
    s.undo().unwrap();
    assert_eq!(s.board_ratsnest().unwrap().open, read_only.open);
}

/// The fixture board through a session: a step before any board call builds the model and still answers its
/// part; tree commands on the board document give a board part too.
#[test]
fn fixture_board_commands_and_tree_commands() {
    let set = FileSet::new();
    set.put(
        "demo/kicad_saved_small.kicad_pcb",
        read(&fixture("kicad_saved_small.kicad_pcb")),
    )
    .unwrap();
    let name = set.projects().unwrap()[0].name.clone();
    let s = set.open_project(&name, false).unwrap();
    let path = "demo/kicad_saved_small.kicad_pcb";
    let original = s.serialize(path).unwrap();
    let parts = s.board_parts().unwrap();
    assert!(!s.board_editing());
    let r = step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_move", "items": [parts[0].id], "dx": 1, "dy": 1 } }),
    );
    assert!(s.board_editing());
    assert!(part(&r).changed.contains(&parts[0].id));
    assert_eq!(r.select, vec![parts[0].id]);
    s.undo().unwrap();
    assert_eq!(s.serialize(path).unwrap(), original);
    // A group of the page's: two steps, one undo.
    s.begin_group("Route").unwrap();
    let a = step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.2, "points": [[1, 1], [3, 1]] } }),
    );
    let b = step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_add_via", "at": [3, 1], "diameter": 0.6, "drill": 0.3, "from": "F.Cu", "to": "B.Cu" } }),
    );
    assert!(!part(&a).added.is_empty() && !part(&b).added.is_empty());
    let end = s.end_group().unwrap();
    assert_eq!(end.history.undo_len, 1);
    let u = s.undo().unwrap();
    let up = part(&u);
    let mut gone = part(&a).added.clone();
    gone.extend(part(&b).added.iter());
    gone.sort_unstable();
    assert_eq!(up.removed, gone, "undo of the group removes both");
    assert_eq!(s.serialize(path).unwrap(), original);
    // A cancelled group restores the bytes and says what it removed.
    s.begin_group("Route").unwrap();
    let a = step(
        &s,
        serde_json::json!({ "execute": { "op": "pcb_add_track", "layer": "F.Cu", "width": 0.2, "points": [[1, 1], [3, 1]] } }),
    );
    let c = s.cancel_group().unwrap();
    assert_eq!(part(&c).removed, part(&a).added);
    assert_eq!(s.serialize(path).unwrap(), original);
    let _ = ItemKind::Track;
}
