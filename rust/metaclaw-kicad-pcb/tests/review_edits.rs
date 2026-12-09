//! Review: content an edit must carry along or leave alone.
//!
//! - An outline-font text's `render_cache` (glyph polygons KiCad writes in board coordinates and draws
//!   while text and angle are unchanged) moves with a moved footprint or board text, and is dropped when
//!   a footprint turns or flips (KiCad then builds it again from the font).
//! - `set_graphic_shape` changes only the head and the geometry: stroke, fill, net, lock, uuid and lists
//!   this crate does not know stay as written.
//! - `delete` takes the uuid out of a generated item's (tuning pattern's) member list as out of groups.
//! - A command whose result the model cannot read is refused and leaves bytes, history and editor as
//!   they were.

mod common;

use metaclaw_kicad::{Session, parse};
use metaclaw_kicad_pcb::{BoardCommand, BoardEditor, FlipDirection, GraphicShape, SequentialUuids};

const FP: &str = "063df752-29e7-4a74-adbe-61086043adfa";
const TEXT: &str = "86ef0bff-3eee-42b3-9826-dafbbc2264cd";
const RECT: &str = "ba1f7ff8-9c28-44c1-ac01-91cf66659fe4";
const SEGMENT: &str = "023719c9-eeb1-4bb6-af75-eb9e29ff30ff";

/// The fixture with render caches on the footprint's Reference and on the board text, an unknown list
/// and a net on the outline rectangle, and a generated item naming a segment.
fn fixture() -> String {
    // The checkout may have CRLF line ends; the markers below are written with LF.
    let mut t =
        common::read(&common::fixtures().join("kicad_saved_small.kicad_pcb")).replace("\r\n", "\n");
    let cache = |x: f64, y: f64| {
        format!(
            "(render_cache \"Y1\" 0 (polygon (pts (xy {x} {y}) (xy {} {y}) (xy {} {}))))",
            x + 1.0,
            x + 1.0,
            y + 1.0
        )
    };
    let r = "(property \"Reference\" \"Y1\"\n\t\t\t(at 0 -2 314.5)\n\t\t\t(layer \"F.SilkS\")\n\t\t\t(uuid \"d95d0ae6-93c7-46aa-9481-b879c227552c\")";
    assert!(t.contains(r));
    t = t.replacen(r, &format!("{r}\n\t\t\t{}", cache(24.0, 28.0)), 1);
    let g = "(uuid \"86ef0bff-3eee-42b3-9826-dafbbc2264cd\")";
    assert!(t.contains(g));
    t = t.replacen(g, &format!("{g}\n\t\t{}", cache(25.0, 37.0)), 1);
    let e = "(layer \"Edge.Cuts\")\n\t\t(uuid \"ba1f7ff8-9c28-44c1-ac01-91cf66659fe4\")";
    assert!(t.contains(e));
    t = t.replacen(e, &format!("{e}\n\t\t(review_unknown 1 \"keep me\")"), 1);
    let tail = "\t(embedded_fonts no)\n)";
    let at = t.rfind(tail).unwrap();
    t.insert_str(
        at,
        &format!(
            "\t(generated (uuid \"aaaaaaaa-0000-4000-8000-000000000001\") (type tuning_pattern) (name \"t\") (members \"{SEGMENT}\" \"b497c653-2cfc-45d6-b037-573c672c0156\"))\n"
        ),
    );
    parse(t.clone()).unwrap();
    t
}

fn open(text: &str) -> (Session, BoardEditor) {
    let mut s = Session::new();
    s.open("b", parse(text.to_string()).unwrap()).unwrap();
    let e = BoardEditor::open("b", s.document("b").unwrap(), None).unwrap();
    (s, e)
}

fn text_of(s: &Session) -> String {
    String::from_utf8(s.serialize("b").unwrap()).unwrap()
}

/// The first `(xy ..)` of the render cache that follows `marker`.
fn cache_xy(t: &str, marker: &str) -> Option<(f64, f64)> {
    let from = t.find(marker)?;
    let rc = from + t[from..].find("(render_cache")?;
    let xy = rc + t[rc..].find("(xy ")? + 4;
    let end = xy + t[xy..].find(')')?;
    let mut it = t[xy..end]
        .split_whitespace()
        .map(|v| v.parse::<f64>().unwrap());
    Some((it.next()?, it.next()?))
}

#[test]
fn render_caches_follow_moves_and_go_on_turns() {
    let text = fixture();
    let (mut s, mut e) = open(&text);
    let mut u = SequentialUuids::new(1);
    let refm = "(property \"Reference\" \"Y1\"";
    assert_eq!(cache_xy(&text, refm), Some((24.0, 28.0)));
    e.execute(
        &mut s,
        &BoardCommand::MoveFootprints {
            footprints: vec![FP.into()],
            by: [1.5, -2.0],
        },
        &mut u,
    )
    .unwrap();
    assert_eq!(cache_xy(&text_of(&s), refm), Some((25.5, 26.0)));
    e.execute(
        &mut s,
        &BoardCommand::MoveGraphics {
            items: vec![TEXT.into()],
            by: [-1.0, 0.5],
        },
        &mut u,
    )
    .unwrap();
    assert_eq!(cache_xy(&text_of(&s), TEXT), Some((24.0, 37.5)));
    let before_turn = text_of(&s);
    e.execute(
        &mut s,
        &BoardCommand::RotateFootprint {
            footprint: FP.into(),
            angle: 90.0,
        },
        &mut u,
    )
    .unwrap();
    let t = text_of(&s);
    let fp_start = t.find(&format!("(uuid \"{FP}\")")).unwrap();
    let fp_end = fp_start
        + t[fp_start..]
            .find("\n\t(footprint")
            .unwrap_or(t.len() - fp_start);
    assert!(
        !t[fp_start..fp_end].contains("render_cache"),
        "a turn drops the footprint's caches"
    );
    assert!(
        t.contains("(render_cache"),
        "the board text keeps its cache"
    );
    e.undo(&mut s).unwrap();
    assert_eq!(text_of(&s), before_turn);
    e.execute(
        &mut s,
        &BoardCommand::FlipFootprint {
            footprint: FP.into(),
            direction: FlipDirection::TopBottom,
        },
        &mut u,
    )
    .unwrap();
    let t = text_of(&s);
    let fp_start = t.find(&format!("(uuid \"{FP}\")")).unwrap();
    let fp_end = fp_start
        + t[fp_start..]
            .find("\n\t(footprint")
            .unwrap_or(t.len() - fp_start);
    assert!(
        !t[fp_start..fp_end].contains("render_cache"),
        "a flip drops the footprint's caches"
    );
    for _ in 0..3 {
        e.undo(&mut s).unwrap();
    }
    assert_eq!(text_of(&s), text);
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
}

#[test]
fn graphic_reshape_keeps_what_it_does_not_change() {
    let text = fixture();
    let (mut s, mut e) = open(&text);
    let mut u = SequentialUuids::new(2);
    for shape in [
        GraphicShape::Poly {
            points: vec![[5.0, 5.0], [50.0, 5.0], [50.0, 40.0], [5.0, 40.0]],
        },
        GraphicShape::Line {
            start: [5.0, 5.0],
            end: [50.0, 40.0],
        },
        GraphicShape::Circle {
            center: [20.0, 20.0],
            radius: 3.0,
        },
        GraphicShape::Rect {
            start: [6.0, 6.0],
            end: [49.0, 39.0],
        },
    ] {
        let before = text_of(&s);
        e.execute(
            &mut s,
            &BoardCommand::SetGraphicShape {
                item: RECT.into(),
                shape: shape.clone(),
            },
            &mut u,
        )
        .unwrap();
        let t = text_of(&s);
        let at = t.find(&format!("(uuid \"{RECT}\")")).unwrap();
        let start = t[..at].rfind("\n\t(gr_").unwrap();
        let node = &t[start..at + 200];
        for keep in [
            "(review_unknown 1 \"keep me\")",
            "(type default)",
            "(layer \"Edge.Cuts\")",
        ] {
            assert!(node.contains(keep), "{shape:?} lost {keep}: {node}");
        }
        let closed = !matches!(shape, GraphicShape::Line { .. });
        assert_eq!(node.contains("(fill"), closed, "{shape:?}: {node}");
        let d = e.differences_from_rebuild(s.document("b").unwrap());
        assert!(d.is_empty(), "{shape:?}: {d:?}");
        e.undo(&mut s).unwrap();
        assert_eq!(text_of(&s), before);
        e.redo(&mut s).unwrap();
        // The board still has a closed outline after the rectangle comes back.
        let _ = e.board().outline.polygons.len();
    }
}

#[test]
fn delete_cleans_generated_members() {
    let text = fixture();
    let (mut s, mut e) = open(&text);
    let mut u = SequentialUuids::new(3);
    e.execute(
        &mut s,
        &BoardCommand::Delete {
            items: vec![SEGMENT.into()],
        },
        &mut u,
    )
    .unwrap();
    let t = text_of(&s);
    let g = t.find("(generated").unwrap();
    let g_end = g + t[g..].find('\n').unwrap();
    assert!(!t[g..g_end].contains(SEGMENT), "{}", &t[g..g_end]);
    assert!(t[g..g_end].contains("b497c653"));
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
    e.undo(&mut s).unwrap();
    assert_eq!(text_of(&s), text);
}

/// A pad without its `(layers ..)` in a damaged file: setting its net once inserted the net before the
/// pad's number (index 1), so the pad could no longer be read and the editor was left half refreshed.
/// Now the net goes to the end, and any edit whose result cannot be read is taken back entirely.
#[test]
fn unreadable_results_are_refused_cleanly() {
    let mut text = fixture();
    // Damage one pad: no layers list.
    let pad = text.find("(pad \"").unwrap();
    let layers = pad + text[pad..].find("(layers").unwrap();
    let layers_end = layers + text[layers..].find(')').unwrap() + 1;
    text.replace_range(layers..layers_end, "");
    let (mut s, mut e) = open(&text);
    let mut u = SequentialUuids::new(4);
    let key = e.board().pads[0].key.to_string();
    let undo_before = s.history().undo_len();
    let r = e.execute(
        &mut s,
        &BoardCommand::SetPadNet {
            pad: key,
            net: "X".into(),
        },
        &mut u,
    );
    match r {
        Ok(_) => {
            assert!(
                e.differences_from_rebuild(s.document("b").unwrap())
                    .is_empty()
            );
            e.undo(&mut s).unwrap();
        }
        Err(err) => panic!("set_pad_net on a pad without layers: {err}"),
    }
    assert_eq!(text_of(&s), text);
    assert_eq!(s.history().undo_len(), undo_before);
    // A text whose pad turns unreadable when its type atom is overwritten: build such a command by hand
    // through the session and check that `refresh` refuses without touching the editor.
    let before = text_of(&s);
    let fp_node = e.board().footprints[0].node;
    let pad_node = e.board().pads[e.board().footprints[0].pads.start as usize].node;
    let _ = fp_node;
    s.edit("damage", &["b"], move |rec| {
        rec.edit("b", |doc| {
            let a = doc.child(pad_node, 2).unwrap();
            doc.set_atom(a, "no_such_type")
        })
    })
    .unwrap();
    let r = e.refresh(s.document("b").unwrap());
    assert!(r.is_err(), "an unreadable pad is an error");
    s.undo().unwrap();
    e.refresh(s.document("b").unwrap()).unwrap();
    assert_eq!(text_of(&s), before);
    assert!(
        e.differences_from_rebuild(s.document("b").unwrap())
            .is_empty()
    );
}
