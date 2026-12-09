//! Commands, history, grouping, the change journal and a derived model kept consistent through it.

use std::collections::BTreeMap;

use metaclaw_kicad::{
    BOARD_DECIMALS, Composite, Document, EditCommand, EditError, Layout, NetChanges, NodeId,
    Session, Sx, TopLevelEvent, TreeCommand, parse,
};

const BOARD: &str = "(kicad_pcb\n\t(version 20260206)\n\t(footprint \"R\"\n\t\t(at 10 20 90)\n\t)\n\t(segment\n\t\t(start 1 2)\n\t\t(end 3 4)\n\t)\n\t(segment\n\t\t(start 5 6)\n\t\t(end 7 8)\n\t)\n\t(via\n\t\t(at 3 4)\n\t)\n)\n";
const SCH: &str = "(kicad_sch\n\t(version 20260306)\n\t(symbol\n\t\t(property \"Value\" \"10k\"\n\t\t\t(at 0 0 0)\n\t\t)\n\t)\n)\n";

fn session() -> Session {
    let mut s = Session::new();
    s.open("board.kicad_pcb", parse(BOARD).unwrap()).unwrap();
    s.open("usb.kicad_sch", parse(SCH).unwrap()).unwrap();
    s
}

fn seg(x: f64) -> Sx {
    Sx::list(
        "segment",
        [
            Sx::list("start", [Sx::num(x), Sx::num(0.0)]),
            Sx::list("end", [Sx::num(x + 1.0), Sx::num(0.0)]),
        ],
    )
}

/// A model with derived data: the start point of every top-level segment, keyed by node id, kept up to date
/// from the journal instead of being rebuilt.
struct SegmentIndex {
    key: String,
    cursor: u64,
    starts: BTreeMap<NodeId, (f64, f64)>,
    updates: usize,
}

fn start_of(doc: &Document, seg: NodeId) -> (f64, f64) {
    let s = doc.find_list(seg, "start").unwrap();
    (doc.f64_at(s, 1).unwrap(), doc.f64_at(s, 2).unwrap())
}

fn full_index(doc: &Document) -> BTreeMap<NodeId, (f64, f64)> {
    doc.lists_with_head(doc.root(), "segment")
        .map(|s| (s, start_of(doc, s)))
        .collect()
}

impl SegmentIndex {
    fn new(s: &Session, key: &str) -> Self {
        let doc = s.document(key).unwrap();
        SegmentIndex {
            key: key.into(),
            cursor: doc.journal_end(),
            starts: full_index(doc),
            updates: 0,
        }
    }
    fn refresh(&mut self, s: &Session) {
        let doc = s.document(&self.key).unwrap();
        let entries = doc.journal_since(self.cursor).expect("journal kept");
        let net = NetChanges::of(entries);
        for n in &net.removed {
            self.starts.remove(n);
        }
        for &n in net.inserted.iter().chain(&net.changed) {
            if doc.has_head(n, "segment") {
                self.starts.insert(n, start_of(doc, n));
                self.updates += 1;
            }
        }
        self.cursor = doc.journal_end();
    }
}

#[test]
fn a_tree_command_undoes_and_redoes_with_the_same_nodes_and_bytes() {
    let mut s = session();
    let key = "board.kicad_pcb";
    let created = std::sync::Arc::new(std::sync::Mutex::new(None));
    let slot = created.clone();
    let step = s
        .edit("Add segment", &[key], move |rec| {
            let doc = rec.doc_mut(key)?;
            let node = doc.build(&seg(9.0))?;
            *slot.lock().unwrap() = Some(node);
            rec.edit(key, |d| {
                let root = d.root();
                d.append_child(root, node, Layout::Kicad)
            })
        })
        .unwrap();
    assert_eq!(step.label, "Add segment");
    assert_eq!(step.documents, [key]);
    let after = s.document(key).unwrap().print();
    assert!(after.contains("\t(segment\n\t\t(start 9 0)\n\t\t(end 10 0)\n\t)\n)"));
    let node = created.lock().unwrap().unwrap();
    s.undo().unwrap();
    assert_eq!(s.document(key).unwrap().print(), BOARD);
    assert!(!s.is_dirty(key));
    assert_eq!(s.serialize(key).unwrap(), BOARD.as_bytes());
    s.redo().unwrap();
    assert_eq!(s.document(key).unwrap().print(), after);
    assert_eq!(
        s.document(key).unwrap().parent(node),
        Some(s.document(key).unwrap().root())
    );
    assert_eq!(s.dirty_documents(), [key]);
    assert_eq!(s.history().undo_label(), Some("Add segment"));
    assert!(matches!(s.redo(), Err(EditError::History(_))));
}

#[test]
fn one_command_over_two_documents_is_one_step() {
    let mut s = session();
    s.edit(
        "Rename and move",
        &["usb.kicad_sch", "board.kicad_pcb"],
        |rec| {
            rec.edit("usb.kicad_sch", |d| {
                let sym = d.find_list(d.root(), "symbol").unwrap();
                let prop = d.find_list(sym, "property").unwrap();
                d.set_string_at(prop, 2, "4.7k")
            })?;
            rec.edit("board.kicad_pcb", |d| {
                let fp = d.find_list(d.root(), "footprint").unwrap();
                let at = d.find_list(fp, "at").unwrap();
                d.set_number_at(at, 1, 12.7, Some(BOARD_DECIMALS))
            })
        },
    )
    .unwrap();
    assert!(
        s.document("usb.kicad_sch")
            .unwrap()
            .print()
            .contains("\"4.7k\"")
    );
    assert!(
        s.document("board.kicad_pcb")
            .unwrap()
            .print()
            .contains("(at 12.7 20 90)")
    );
    assert_eq!(s.dirty_documents().len(), 2);
    s.mark_saved("usb.kicad_sch").unwrap();
    assert_eq!(s.dirty_documents(), ["board.kicad_pcb"]);
    let step = s.undo().unwrap();
    assert_eq!(step.documents, ["usb.kicad_sch", "board.kicad_pcb"]);
    assert_eq!(s.document("usb.kicad_sch").unwrap().print(), SCH);
    assert_eq!(s.document("board.kicad_pcb").unwrap().print(), BOARD);
    // Saved with the edit, so the reverted schematic is dirty and the untouched board is not.
    assert_eq!(s.dirty_documents(), ["usb.kicad_sch"]);
}

#[test]
fn a_failing_body_or_part_leaves_every_document_as_it_was() {
    let mut s = session();
    let err = s
        .edit("Half", &["board.kicad_pcb"], |rec| {
            rec.edit("board.kicad_pcb", |d| {
                let fp = d.find_list(d.root(), "footprint").unwrap();
                let at = d.find_list(fp, "at").unwrap();
                d.set_number_at(at, 1, 99.0, Some(BOARD_DECIMALS))
            })?;
            rec.edit("nope.kicad_pcb", |d| {
                let r = d.root();
                d.remove_child(r, 1)
            })
        })
        .unwrap_err();
    assert_eq!(err, EditError::UnknownDocument("nope.kicad_pcb".into()));
    assert_eq!(s.document("board.kicad_pcb").unwrap().print(), BOARD);
    assert!(!s.history().can_undo());

    let good: Box<dyn EditCommand> =
        Box::new(TreeCommand::new("Move", &["board.kicad_pcb"], |rec| {
            rec.edit("board.kicad_pcb", |d| {
                let fp = d.find_list(d.root(), "footprint").unwrap();
                let at = d.find_list(fp, "at").unwrap();
                d.set_number_at(at, 2, 1.0, Some(BOARD_DECIMALS))
            })
        }));
    let bad: Box<dyn EditCommand> = Box::new(TreeCommand::new("Fail", &["usb.kicad_sch"], |_| {
        Err(EditError::Command("boom".into()))
    }));
    let both = Composite::new("Both", vec![good, bad]);
    assert_eq!(both.documents(), ["board.kicad_pcb", "usb.kicad_sch"]);
    assert_eq!(
        s.execute(Box::new(both)).unwrap_err(),
        EditError::Command("boom".into())
    );
    assert_eq!(s.document("board.kicad_pcb").unwrap().print(), BOARD);
    assert!(!s.is_dirty("board.kicad_pcb"));
}

#[test]
fn groups_make_one_step_and_can_be_cancelled() {
    let mut s = session();
    let key = "board.kicad_pcb";
    let nudge = |s: &mut Session, x: f64| {
        s.edit("Nudge", &[key], move |rec| {
            rec.edit(key, |d| {
                let fp = d.find_list(d.root(), "footprint").unwrap();
                let at = d.find_list(fp, "at").unwrap();
                d.set_number_at(at, 1, x, Some(BOARD_DECIMALS))
            })
        })
        .unwrap();
    };
    s.begin_group("Drag R").unwrap();
    for k in 0..10 {
        nudge(&mut s, 10.0 + k as f64 * 0.1);
    }
    assert!(!s.history().can_undo());
    let step = s.end_group().unwrap().unwrap();
    assert_eq!(step.label, "Drag R");
    assert_eq!(s.history().undo_len(), 1);
    assert!(s.document(key).unwrap().print().contains("(at 10.9 20 90)"));
    s.undo().unwrap();
    assert_eq!(s.document(key).unwrap().print(), BOARD);
    s.redo().unwrap();
    assert!(s.document(key).unwrap().print().contains("(at 10.9 20 90)"));
    s.begin_group("Drag again").unwrap();
    nudge(&mut s, 50.0);
    nudge(&mut s, 51.0);
    assert_eq!(s.cancel_group().unwrap(), [key]);
    assert!(s.document(key).unwrap().print().contains("(at 10.9 20 90)"));
    assert_eq!(s.history().undo_len(), 1);
    assert!(s.history().can_redo() || s.history().redo_len() == 0);
    s.undo().unwrap();
    assert_eq!(s.document(key).unwrap().print(), BOARD);
    assert!(matches!(s.end_group(), Err(EditError::History(_))));
}

#[test]
fn the_journal_lets_a_derived_index_follow_apply_undo_and_redo() {
    let mut s = session();
    let key = "board.kicad_pcb";
    let mut index = SegmentIndex::new(&s, key);
    assert_eq!(index.starts.len(), 2);
    // Add two segments, remove one existing segment, move another's start.
    s.edit("Route", &[key], |rec| {
        let (a, b) = {
            let d = rec.doc_mut(key)?;
            (d.build(&seg(20.0))?, d.build(&seg(30.0))?)
        };
        rec.edit(key, |d| {
            let r = d.root();
            d.insert_child(r, 2, a, Layout::Kicad)
        })?;
        rec.edit(key, |d| {
            let r = d.root();
            d.append_child(r, b, Layout::Kicad)
        })?;
        let first = rec
            .doc(key)?
            .lists_with_head(rec.doc(key)?.root(), "segment")
            .nth(1)
            .unwrap();
        rec.edit(key, |d| d.remove_node(first))?;
        let other = rec
            .doc(key)?
            .lists_with_head(rec.doc(key)?.root(), "segment")
            .nth(1)
            .unwrap();
        rec.edit(key, |d| {
            let st = d.find_list(other, "start").unwrap();
            d.set_number_at(st, 1, -1.5, Some(BOARD_DECIMALS))
        })
    })
    .unwrap();
    for step in 0..6 {
        index.refresh(&s);
        assert_eq!(
            index.starts,
            full_index(s.document(key).unwrap()),
            "after step {step}"
        );
        if step % 2 == 0 {
            s.undo().unwrap();
        } else {
            s.redo().unwrap();
        }
    }
    let doc = s.document(key).unwrap();
    let entries = doc.journal_since(0).unwrap();
    assert!(
        entries
            .iter()
            .any(|e| matches!(e.event, TopLevelEvent::Inserted { index: 2, .. }))
    );
    assert!(
        entries
            .iter()
            .any(|e| matches!(e.event, TopLevelEvent::Removed { .. }))
    );
    assert!(
        entries
            .iter()
            .any(|e| matches!(e.event, TopLevelEvent::Changed { .. }))
    );
    // Incremental updates touched only the segments named by the journal, never all of them.
    assert!(index.updates < 6 * 4);
}

#[test]
fn net_changes_cancel_out_and_trimming_tells_readers_to_rebuild() {
    let mut doc = parse(BOARD).unwrap();
    let start = doc.journal_end();
    let root = doc.root();
    let a = doc.build(&seg(1.0)).unwrap();
    let mut add = doc.append_child(root, a, Layout::Kicad).unwrap();
    doc.revert(&mut add).unwrap();
    let net = NetChanges::of(doc.journal_since(start).unwrap());
    assert!(net.inserted.is_empty() && net.removed.is_empty(), "{net:?}");
    let via = doc.find_list(root, "via").unwrap();
    let i = doc.index_of(via).unwrap();
    let mut mv = doc.move_child(root, i, root, 1, Layout::Kicad).unwrap();
    let net = NetChanges::of(doc.journal_since(start).unwrap());
    assert_eq!(net.changed, [via]);
    doc.revert(&mut mv).unwrap();
    let end = doc.journal_end();
    doc.trim_journal(end);
    assert!(doc.journal_since(start).is_err());
    assert!(doc.journal_since(end).unwrap().is_empty());
    let mut c = doc
        .set_number_at(
            doc.find_list(via, "at").unwrap(),
            1,
            0.5,
            Some(BOARD_DECIMALS),
        )
        .unwrap();
    assert_eq!(
        doc.journal_since(end).unwrap()[0].event,
        TopLevelEvent::Changed { node: via }
    );
    doc.revert(&mut c).unwrap();
    assert_eq!(doc.print(), BOARD);
}

#[test]
fn a_session_refuses_a_second_document_under_one_key_and_closing_clears_history() {
    let mut s = session();
    assert!(s.open("board.kicad_pcb", parse(BOARD).unwrap()).is_err());
    s.edit("x", &["board.kicad_pcb"], |rec| {
        rec.edit("board.kicad_pcb", |d| {
            let v = d.find_list(d.root(), "version").unwrap();
            d.set_number_at(v, 1, 20260207.0, None)
        })
    })
    .unwrap();
    assert!(s.history().can_undo());
    let closed = s.close("usb.kicad_sch").unwrap();
    assert_eq!(closed.print(), SCH);
    assert!(!s.history().can_undo());
    assert!(s.serialize("usb.kicad_sch").is_err());
}

#[test]
fn documents_and_sessions_can_move_between_threads() {
    fn send<T: Send>() {}
    send::<Document>();
    send::<Session>();
    send::<metaclaw_kicad::Change>();
}
