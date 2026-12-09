//! Nodes, queries, edits and point lists on small texts (ported from the TypeScript reference's tests).

mod common;

use metaclaw_kicad::{
    BOARD_DECIMALS, Change, EditError, Layout, NodeId, POINT_ARC, POINT_XY, PointList,
    SCHEMATIC_DECIMALS, Sx, parse, parse_bytes,
};

const BOARD: &str = "(kicad_pcb
\t(version 20260206)
\t(generator \"pcbnew\")
\t(net 1 \"GND\")
\t(footprint \"R_0402\"
\t\t(layer \"F.Cu\")
\t\t(at 10 20 90)
\t\t(property \"Reference\" \"R1\"
\t\t\t(at 0 -1 90)
\t\t)
\t)
\t(segment
\t\t(start 1 2)
\t\t(end 3 4)
\t\t(width 0.2)
\t\t(layer \"F.Cu\")
\t\t(net 1)
\t\t(uuid \"00000000-0000-4000-8000-000000000001\")
\t)
\t(via
\t\t(at 3 4)
\t\t(size 0.6)
\t\t(drill 0.3)
\t\t(layers \"F.Cu\" \"B.Cu\")
\t\t(net 1)
\t\t(uuid \"00000000-0000-4000-8000-000000000002\")
\t)
\t(zone
\t\t(polygon
\t\t\t(pts
\t\t\t\t(xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)
\t\t\t)
\t\t)
\t)
\t(embedded_fonts no)
)
";

fn segment(sx: f64, sy: f64, ex: f64, ey: f64, uuid: &str) -> Sx {
    Sx::list(
        "segment",
        [
            Sx::list("start", [Sx::num(sx), Sx::num(sy)]),
            Sx::list("end", [Sx::num(ex), Sx::num(ey)]),
            Sx::list("width", [Sx::num(0.2)]),
            Sx::list("layer", [Sx::str("F.Cu")]),
            Sx::list("net", [Sx::int(1)]),
            Sx::list("uuid", [Sx::str(uuid)]),
        ],
    )
}

fn find(doc: &metaclaw_kicad::Document, path: &[&str]) -> NodeId {
    let mut at = doc.root();
    for head in path {
        at = doc
            .find_list(at, head)
            .unwrap_or_else(|| panic!("no {head}"));
    }
    at
}

#[test]
fn atoms_keep_raw_text_quoting_and_value_lists_know_head_children_parent() {
    let doc = parse("(a \"x\\\"y\\\\z\\n\" bare 1.5 (b) )\n").unwrap();
    let root = doc.root();
    assert_eq!(doc.head(root), Some("a"));
    let kids = doc.children(root);
    let (quoted, bare, number, inner) = (kids[1], kids[2], kids[3], kids[4]);
    assert_eq!(doc.raw(quoted), Some("\"x\\\"y\\\\z\\n\""));
    assert!(doc.is_quoted(quoted));
    assert_eq!(doc.value(quoted).unwrap(), "x\"y\\z\n");
    assert!(!doc.is_quoted(bare));
    assert_eq!(doc.value(bare).unwrap(), "bare");
    assert_eq!(doc.f64_at(root, 3), Some(1.5));
    assert_eq!(doc.parent(number), Some(root));
    assert_eq!(doc.index_of(number), Some(3));
    assert_eq!(doc.head(inner), Some("b"));
    assert!(doc.is_lazy(inner));
    assert_eq!(doc.close_ws(root), " ");
    assert_eq!(doc.tail(), "\n");
    assert_eq!(doc.print(), "(a \"x\\\"y\\\\z\\n\" bare 1.5 (b) )\n");
}

#[test]
fn byte_order_marks_comment_lines_and_text_after_the_root_are_kept() {
    let text = "\u{feff}# comment\n(fp_lib_table (version 7))\n)stray\n";
    let doc = parse(text).unwrap();
    assert_eq!(doc.head(doc.root()), Some("fp_lib_table"));
    assert!(doc.has_trailing_text());
    assert_eq!(doc.lead(), "\u{feff}# comment\n");
    assert_eq!(doc.print(), text);
}

#[test]
fn unbalanced_truncated_and_binary_input_are_refused_with_an_offset() {
    let e = parse("(a\n(b \"c)\n").unwrap_err();
    assert_eq!((e.offset, e.line), (6, 2));
    let e = parse("(a\n(b c)\n").unwrap_err();
    assert_eq!((e.offset, e.line), (0, 1));
    assert_eq!(parse("x").unwrap_err().offset, 0);
    assert_eq!(parse("").unwrap_err().offset, 0);
    assert_eq!(parse("   \n").unwrap_err().offset, 4);
    let e = parse_bytes(b"(a \"\xff\xfe\")").unwrap_err();
    assert_eq!(e.offset, 4);
    let e = parse_bytes(&[0u8, 1, 2, 3, 0x28]).unwrap_err();
    assert_eq!(e.offset, 0);
    let mut doc = parse("(a)").unwrap();
    assert!(doc.parse_node("(a) (b)").is_err());
    assert!(doc.parse_node("(a").is_err());
    assert!(doc.parse_node(")").is_err());
    assert!(doc.parse_node("").is_err());
}

#[test]
fn no_panic_on_any_prefix_of_a_real_file() {
    let file = common::fixtures().join("kicad_saved_small.kicad_pcb");
    let text = common::read(&file);
    let mut ok = 0;
    let mut refused = 0;
    for cut in (0..text.len()).step_by(7) {
        let Some(prefix) = text.get(..cut) else {
            continue;
        };
        match parse(prefix) {
            Ok(d) => {
                assert_eq!(d.print(), prefix);
                ok += 1;
            }
            Err(e) => {
                assert!(e.offset <= prefix.len());
                refused += 1;
            }
        }
    }
    // Every cut inside the root is unbalanced.
    assert_eq!(ok, 0);
    assert!(refused > 2000);
    // Byte soup.
    let mut seed: u32 = 7;
    for _ in 0..2000 {
        let bytes: Vec<u8> = (0..64)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                const SOUP: &[u8] = b"()\" \\\nab1";
                SOUP[(seed >> 16) as usize % SOUP.len()]
            })
            .collect();
        if let Ok(d) = parse_bytes(&bytes) {
            assert_eq!(d.serialize(), bytes);
        }
    }
}

#[test]
fn only_the_lists_asked_for_are_materialised() {
    let doc = parse(BOARD).unwrap();
    let root = doc.root();
    let segments: Vec<NodeId> = doc.lists_with_head(root, "segment").collect();
    assert_eq!(segments.len(), 1);
    assert!(doc.child_lists(root).all(|c| doc.is_lazy(c)));
    let zone = doc.find_list(root, "zone").unwrap();
    assert!(doc.is_lazy(zone));
    let counts = doc.count_heads(root);
    assert_eq!(counts["segment"], 1);
    assert_eq!(counts["version"], 1);
    assert!(doc.child_lists(root).all(|c| doc.is_lazy(c)));
}

#[test]
fn queries_find_lists_atoms_and_paths() {
    let doc = parse(BOARD).unwrap();
    let footprint = find(&doc, &["footprint"]);
    let at = doc.find_list(footprint, "at").unwrap();
    assert_eq!(doc.str_at(footprint, 1).unwrap(), "R_0402");
    assert_eq!(
        [doc.f64_at(at, 1), doc.f64_at(at, 2), doc.f64_at(at, 3)],
        [Some(10.0), Some(20.0), Some(90.0)]
    );
    assert_eq!(doc.i64_at(at, 3), Some(90));
    assert_eq!(doc.f64_at(footprint, 1), None);
    assert_eq!(doc.atom_at(at, 9), None);
    assert_eq!(doc.find_lists(doc.root(), "net").len(), 1);
    let property = doc.find_list(footprint, "property").unwrap();
    let inner = doc.find_list(property, "at").unwrap();
    assert_eq!(doc.describe_path(inner), "kicad_pcb/footprint/property/at");
    assert_eq!(doc.node_at(doc.root(), &doc.path_of(inner)), Some(inner));
    assert_eq!(
        doc.describe_path(doc.atom_at(inner, 2).unwrap()),
        "kicad_pcb/footprint/property/at/#2"
    );
    assert_eq!(doc.depth_of(inner), 3);
    assert_eq!(doc.atom_values(at), ["10", "20", "90"]);
    let two = parse("(a (b) (c) (b))").unwrap();
    let second = doc_child(&two, 3);
    assert_eq!(two.describe_path(second), "a/b[1]");
}

fn doc_child(doc: &metaclaw_kicad::Document, k: usize) -> NodeId {
    doc.child(doc.root(), k).unwrap()
}

#[test]
fn setting_atoms_changes_only_those_bytes_and_reverts_exactly() {
    let mut doc = parse(BOARD).unwrap();
    let footprint = find(&doc, &["footprint"]);
    let at = doc.find_list(footprint, "at").unwrap();
    let property = doc.find_list(footprint, "property").unwrap();
    let mut changes = [
        doc.set_number_at(at, 1, 12.3456789, Some(BOARD_DECIMALS))
            .unwrap(),
        doc.set_number_at(at, 2, -5.0, Some(BOARD_DECIMALS))
            .unwrap(),
        doc.set_string_at(property, 2, "R \"7\"").unwrap(),
    ];
    assert_eq!(
        doc.print(),
        BOARD
            .replace("(at 10 20 90)", "(at 12.345679 -5 90)")
            .replace("\"R1\"", "\"R \\\"7\\\"\"")
    );
    assert!(doc.is_dirty());
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert_eq!(doc.print(), BOARD);
    assert!(!doc.is_dirty());
    assert!(doc.is_untouched());
    let a1 = doc.atom_at(at, 1).unwrap();
    assert!(matches!(
        doc.set_atom(a1, ""),
        Err(EditError::NotOneAtom(_))
    ));
    assert!(matches!(
        doc.set_symbol_at(at, 1, "two words"),
        Err(EditError::NotBareSymbol(_))
    ));
    assert!(matches!(
        doc.set_number_at(at, 1, f64::NAN, None),
        Err(EditError::NotFinite(_))
    ));
    assert!(matches!(
        doc.set_number_at(at, 7, 1.0, None),
        Err(EditError::IndexOutOfRange { .. })
    ));
    assert!(matches!(
        doc.set_number_at(footprint, 2, 1.0, None),
        Err(EditError::NotAnAtom)
    ));
    assert_eq!(doc.print(), BOARD);
}

#[test]
fn a_new_segment_is_written_in_kicad_layout_and_removing_it_restores_the_file() {
    let mut doc = parse(BOARD).unwrap();
    let root = doc.root();
    let index = doc
        .index_of(doc.find_list(root, "segment").unwrap())
        .unwrap()
        + 1;
    let seg = doc
        .build(&segment(
            3.0,
            4.0,
            5.5,
            4.0,
            "00000000-0000-4000-8000-000000000003",
        ))
        .unwrap();
    let mut change = doc.insert_child(root, index, seg, Layout::Kicad).unwrap();
    let expected = BOARD.replace(
        "\t(via\n",
        &[
            "\t(segment",
            "\t\t(start 3 4)",
            "\t\t(end 5.5 4)",
            "\t\t(width 0.2)",
            "\t\t(layer \"F.Cu\")",
            "\t\t(net 1)",
            "\t\t(uuid \"00000000-0000-4000-8000-000000000003\")",
            "\t)",
            "\t(via",
            "",
        ]
        .join("\n"),
    );
    assert_eq!(doc.print(), expected);
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), BOARD);
    doc.apply(&mut change).unwrap();
    assert_eq!(doc.print(), expected);
    assert_eq!(doc.parent(seg), Some(root));
}

#[test]
fn removing_a_via_and_moving_a_footprint_keep_every_other_byte() {
    let mut doc = parse(BOARD).unwrap();
    let root = doc.root();
    let footprint = doc.find_list(root, "footprint").unwrap();
    let via = doc.find_list(root, "via").unwrap();
    let segment_node = doc.find_list(root, "segment").unwrap();
    let mut removal = doc.remove_node(via).unwrap();
    assert_eq!(doc.parent(via), None);
    let at = doc.find_list(footprint, "at").unwrap();
    let new_at = doc
        .build(&Sx::list(
            "at",
            [Sx::num(11.0), Sx::num(21.0), Sx::num_with(90.0, None)],
        ))
        .unwrap();
    let mut mv = doc.replace_node(at, new_at, Layout::Kicad).unwrap();
    let without_via = {
        let start = BOARD.find("\t(via\n").unwrap();
        let end = start + BOARD[start..].find("\n\t)\n").unwrap() + 4;
        format!("{}{}", &BOARD[..start], &BOARD[end..])
    };
    assert_eq!(
        doc.print(),
        without_via.replace("(at 10 20 90)", "(at 11 21 90)")
    );
    assert_eq!(doc.find_list(root, "segment"), Some(segment_node));
    doc.revert(&mut mv).unwrap();
    doc.revert(&mut removal).unwrap();
    assert_eq!(doc.print(), BOARD);
    assert_eq!(doc.find_list(root, "via"), Some(via));
    assert_eq!(doc.find_list(footprint, "at"), Some(at));
}

#[test]
fn closing_parentheses_move_as_kicad_would() {
    let text = "(kicad_pcb\n\t(general\n\t\t(thickness 1.6)\n\t)\n\t(fill yes)\n)\n";
    let mut doc = parse(text).unwrap();
    let fill = doc.find_list(doc.root(), "fill").unwrap();
    let mode = doc.build(&Sx::list("mode", [Sx::sym("hatch")])).unwrap();
    let mut add = doc.append_child(fill, mode, Layout::Kicad).unwrap();
    assert_eq!(
        doc.print(),
        "(kicad_pcb\n\t(general\n\t\t(thickness 1.6)\n\t)\n\t(fill yes\n\t\t(mode hatch)\n\t)\n)\n"
    );
    let general = doc.find_list(doc.root(), "general").unwrap();
    let mut drop = doc.remove_child(general, 1).unwrap();
    assert_eq!(
        doc.print(),
        "(kicad_pcb\n\t(general)\n\t(fill yes\n\t\t(mode hatch)\n\t)\n)\n"
    );
    doc.revert(&mut drop).unwrap();
    doc.revert(&mut add).unwrap();
    assert_eq!(doc.print(), text);
}

#[test]
fn points_join_the_line_of_the_points_before_them_and_give_way_to_the_next() {
    let mut doc = parse(BOARD).unwrap();
    let pts = find(&doc, &["zone", "polygon", "pts"]);
    let xy = doc
        .build(&Sx::list("xy", [Sx::num(5.0), Sx::num(0.0)]))
        .unwrap();
    let mut add = doc.insert_child(pts, 3, xy, Layout::Kicad).unwrap();
    assert!(
        doc.print()
            .contains("\t\t\t\t(xy 0 0) (xy 10 0) (xy 5 0) (xy 10 10) (xy 0 10)\n")
    );
    let mut drop = doc.remove_child(pts, 1).unwrap();
    assert!(
        doc.print()
            .contains("\t\t\t\t(xy 10 0) (xy 5 0) (xy 10 10) (xy 0 10)\n")
    );
    doc.revert(&mut drop).unwrap();
    doc.revert(&mut add).unwrap();
    assert_eq!(doc.print(), BOARD);
}

#[test]
fn a_moved_node_is_laid_out_for_its_new_depth() {
    let mut doc = parse(BOARD).unwrap();
    let root = doc.root();
    let footprint = doc.find_list(root, "footprint").unwrap();
    let property = doc.find_list(footprint, "property").unwrap();
    let index = doc.index_of(property).unwrap();
    let mut change = doc
        .move_child(footprint, index, root, 1, Layout::Kicad)
        .unwrap();
    assert!(doc.print().starts_with(
        "(kicad_pcb\n\t(property \"Reference\" \"R1\"\n\t\t(at 0 -1 90)\n\t)\n\t(version 20260206)\n"
    ));
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), BOARD);
}

#[test]
fn uses_the_line_ends_of_a_crlf_file() {
    let text = BOARD.replace('\n', "\r\n");
    let mut doc = parse(text.as_str()).unwrap();
    assert_eq!(doc.newline(), "\r\n");
    let footprint = doc.find_list(doc.root(), "footprint").unwrap();
    let attr = doc.build(&Sx::list("attr", [Sx::sym("smd")])).unwrap();
    let mut change = doc.append_child(footprint, attr, Layout::Kicad).unwrap();
    assert!(
        doc.print()
            .contains("\r\n\t\t(attr smd)\r\n\t)\r\n\t(segment")
    );
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), text);
}

#[test]
fn a_library_table_row_inserted_verbatim_keeps_the_table_style() {
    let table = "(fp_lib_table\r\n  (version 7)\r\n  (lib (name \"A\")(type \"KiCad\")(uri \"a.pretty\")(options \"\")(descr \"\"))\r\n)\r\n";
    let mut doc = parse(table).unwrap();
    let row = doc
        .parse_node("\r\n  (lib (name \"B\")(type \"KiCad\")(uri \"${KIPRJMOD}/b.pretty\")(options \"\")(descr \"\"))")
        .unwrap();
    let root = doc.root();
    let mut change = doc.append_child(root, row, Layout::Verbatim).unwrap();
    assert_eq!(
        doc.print(),
        table.replace(
            "\r\n)",
            "\r\n  (lib (name \"B\")(type \"KiCad\")(uri \"${KIPRJMOD}/b.pretty\")(options \"\")(descr \"\"))\r\n)"
        )
    );
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), table);
}

#[test]
fn refuses_attached_nodes_and_bad_indices() {
    let mut doc = parse(BOARD).unwrap();
    let root = doc.root();
    let via = doc.find_list(root, "via").unwrap();
    assert_eq!(
        doc.append_child(root, via, Layout::Kicad).unwrap_err(),
        EditError::AlreadyAttached
    );
    let x = doc.new_symbol("x").unwrap();
    assert!(matches!(
        doc.insert_child(root, 999, x, Layout::Kicad),
        Err(EditError::IndexOutOfRange { .. })
    ));
    let copy = doc.clone_node(via).unwrap();
    assert_eq!(doc.print_node(copy), doc.print_node(via));
    let mut change = doc.append_child(root, copy, Layout::Kicad).unwrap();
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), BOARD);
    assert_eq!(
        doc.append_child(via, root, Layout::Kicad).unwrap_err(),
        EditError::AlreadyAttached
    );
    let other = parse("(a)").unwrap();
    assert_eq!(
        doc.apply(&mut Change::combine(vec![]).unwrap()),
        Err(EditError::AlreadyApplied)
    );
    let mut foreign = {
        let mut o = other;
        let r = o.root();
        let s = o.new_symbol("b").unwrap();
        o.append_child(r, s, Layout::Kicad).unwrap()
    };
    assert_eq!(doc.revert(&mut foreign), Err(EditError::WrongDocument));
}

#[test]
fn nodes_from_another_document_are_imported_as_copies() {
    let lib = parse("(footprint \"R\"\n\t(pad \"1\" smd rect\n\t\t(at 0 0)\n\t)\n)\n").unwrap();
    let mut board = parse(BOARD).unwrap();
    let copy = board.import_node(&lib, lib.root()).unwrap();
    let root = board.root();
    let mut change = board.insert_child(root, 4, copy, Layout::Kicad).unwrap();
    assert!(board.print().contains("\t(footprint \"R\"\n\t\t(pad \"1\" smd rect\n\t\t\t(at 0 0)\n\t\t)\n\t)\n\t(footprint \"R_0402\""));
    board.revert(&mut change).unwrap();
    assert_eq!(board.print(), BOARD);
}

#[test]
fn a_long_series_of_edits_on_a_real_schematic_reverts_and_replays() {
    let file = common::fixtures().join("usb_sheet.kicad_sch");
    let text = common::read(&file);
    let mut doc = parse(text.as_str()).unwrap();
    let root = doc.root();
    let mut changes: Vec<Change> = Vec::new();
    let mut step = 0;
    for child in doc.children(root) {
        if !doc.is_list(child) || doc.parent(child).is_none() {
            continue;
        }
        step += 1;
        let at = doc.find_list(child, "at");
        if step % 7 == 0 && at.is_some_and(|a| doc.f64_at(a, 1).is_some()) {
            let a = at.unwrap();
            let x = doc.f64_at(a, 1).unwrap();
            changes.push(
                doc.set_number_at(a, 1, x + 2.54, Some(SCHEMATIC_DECIMALS))
                    .unwrap(),
            );
        } else if step % 11 == 0 {
            let i = doc.index_of(child).unwrap();
            changes.push(doc.remove_child(root, i).unwrap());
        } else if step % 13 == 0 {
            let note = doc
                .build(&Sx::list("note", [Sx::str(&format!("edit {step}"))]))
                .unwrap();
            changes.push(doc.append_child(child, note, Layout::Kicad).unwrap());
        } else if step % 17 == 0 {
            let extra = doc
                .build(&Sx::list("extra", [Sx::int(step), Sx::str("x")]))
                .unwrap();
            changes.push(doc.insert_child(root, 1, extra, Layout::Kicad).unwrap());
        }
    }
    assert!(changes.len() > 5);
    let edited = doc.print();
    assert_ne!(edited, text);
    for c in changes.iter_mut().rev() {
        doc.revert(c).unwrap();
    }
    assert!(doc.print() == text);
    assert!(doc.serialize() == text.as_bytes());
    for c in changes.iter_mut() {
        doc.apply(c).unwrap();
    }
    assert!(doc.print() == edited);
    // One parse: an id of one document (here the root of a second parse) names no node in another.
    let reread = parse(edited.as_str()).unwrap();
    assert_eq!(reread.head(reread.root()), Some("kicad_sch"));
}

#[test]
fn reads_a_lazy_point_list_from_its_text_and_agrees_with_the_materialised_read() {
    let doc = parse(
        "(polygon (pts (xy 1 2) (xy -3.5 4e-3) (arc (start 0 0) (mid 1 1) (end 2 0)) (xy 7 8)))",
    )
    .unwrap();
    let pts = doc.find_list(doc.root(), "pts").unwrap();
    let lazy = doc.read_points(pts).unwrap();
    assert!(doc.is_lazy(pts));
    assert_eq!(lazy.count(), 4);
    assert_eq!(lazy.arcs, 1);
    assert_eq!(lazy.kinds, [POINT_XY, POINT_XY, POINT_ARC, POINT_XY]);
    assert_eq!(lazy.offsets, [0, 2, 4, 10]);
    assert_eq!(
        lazy.coords,
        [
            1.0, 2.0, -3.5, 0.004, 0.0, 0.0, 1.0, 1.0, 2.0, 0.0, 7.0, 8.0
        ]
    );
    let _ = doc.children(pts);
    assert_eq!(doc.read_points(pts).unwrap(), lazy);
    let mut bad = parse("(a)").unwrap();
    let n = bad.parse_node("(pts (xy 1 a))").unwrap();
    assert!(bad.read_points(n).is_err());
    let n = bad.parse_node("(pts (xy 1 2) (foo 1 2))").unwrap();
    assert!(bad.read_points(n).is_err());
}

#[test]
fn builds_a_point_list_laid_out_as_kicad_writes_it() {
    let mut doc = parse(BOARD).unwrap();
    let polygon = find(&doc, &["zone", "polygon"]);
    let old = doc.find_list(polygon, "pts").unwrap();
    let coords: Vec<f64> = (0..40)
        .flat_map(|k| [k as f64 * 1.25, -(k as f64) / 3.0])
        .collect();
    let points = PointList::from_xy(&coords).unwrap();
    let node = doc
        .pts_node_like(old, &points, Some(BOARD_DECIMALS))
        .unwrap();
    assert!(doc.is_lazy(node));
    let index = doc.index_of(old).unwrap();
    let mut change = doc
        .replace_child(polygon, index, node, Layout::Keep)
        .unwrap();
    // The same points laid out by the general rules give the same text.
    let mut via_rules = parse(BOARD).unwrap();
    let target = find(&via_rules, &["zone", "polygon", "pts"]);
    let sx = Sx::list(
        "pts",
        (0..40).map(|k| Sx::list("xy", [Sx::num(k as f64 * 1.25), Sx::num(-(k as f64) / 3.0)])),
    );
    let built = via_rules.build(&sx).unwrap();
    let _kept_applied = via_rules
        .replace_node(target, built, Layout::Kicad)
        .unwrap();
    assert_eq!(doc.print(), via_rules.print());
    let reread = parse(doc.print()).unwrap();
    let pts = find(&reread, &["zone", "polygon", "pts"]);
    assert_eq!(reread.read_points(pts).unwrap().count(), 40);
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), BOARD);
    let small = doc
        .pts_node(
            &PointList::from_xy(&[1.0, 2.0, 3.0, 4.0]).unwrap(),
            2,
            Some(BOARD_DECIMALS),
        )
        .unwrap();
    assert_eq!(
        doc.print_node(small),
        "\n\t\t(pts\n\t\t\t(xy 1 2) (xy 3 4)\n\t\t)"
    );
    let arc = PointList {
        kinds: vec![POINT_ARC],
        offsets: vec![0],
        coords: vec![0.0, 0.0, 1.0, 1.0, 2.0, 0.0],
        arcs: 1,
    };
    let arc_node = doc.pts_node(&arc, 1, Some(BOARD_DECIMALS)).unwrap();
    assert_eq!(doc.read_points(arc_node).unwrap(), arc);
}

#[test]
fn putting_a_node_before_a_head_keeps_atoms_apart_and_removing_a_head_promotes_the_next() {
    let mut doc = parse("(a (b c))").unwrap();
    let b = doc.child(doc.root(), 1).unwrap();
    let z = doc.new_symbol("z").unwrap();
    let mut insert = doc.insert_child(b, 0, z, Layout::Kicad).unwrap();
    assert_eq!(doc.print(), "(a (z b c))");
    doc.revert(&mut insert).unwrap();
    assert_eq!(doc.print(), "(a (b c))");
    let mut removal = doc.remove_child(b, 0).unwrap();
    assert_eq!(doc.print(), "(a (c))");
    doc.revert(&mut removal).unwrap();
    assert_eq!(doc.print(), "(a (b c))");
    let root = doc.root();
    for layout in [Layout::Kicad, Layout::Keep, Layout::Verbatim] {
        let x = doc.build(&Sx::list("x", [Sx::int(1)])).unwrap();
        let mut change = doc.insert_child(root, 0, x, layout).unwrap();
        let reread = parse(doc.print()).unwrap();
        assert_eq!(reread.len(reread.root()), 3, "{layout:?}");
        assert_eq!(
            reread.raw(reread.child(reread.root(), 1).unwrap()),
            Some("a")
        );
        doc.revert(&mut change).unwrap();
        assert_eq!(doc.print(), "(a (b c))");
    }
    let x = doc.parse_node("(x)").unwrap();
    let mut replaced = doc.replace_child(root, 0, x, Layout::Verbatim).unwrap();
    let reread = parse(doc.print()).unwrap();
    assert_eq!(reread.len(reread.root()), 2);
    doc.revert(&mut replaced).unwrap();
    assert_eq!(doc.print(), "(a (b c))");
}

#[test]
fn a_verbatim_replacement_keeps_the_whitespace_it_was_given() {
    let table = "(sym_lib_table\n  (version 7)\n  (lib (name \"A\"))\n)\n";
    let mut doc = parse(table).unwrap();
    let row = doc
        .parse_node("\n  (lib (name \"B\")(type \"KiCad\"))")
        .unwrap();
    let root = doc.root();
    let mut change = doc.replace_child(root, 2, row, Layout::Verbatim).unwrap();
    assert_eq!(
        doc.print(),
        table.replace("(lib (name \"A\"))", "(lib (name \"B\")(type \"KiCad\"))")
    );
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.print(), table);
}

#[test]
fn a_list_cannot_be_moved_or_inserted_into_itself() {
    let text = "(a\n\t(b\n\t\t(c 1 2)\n\t)\n)\n";
    let mut doc = parse(text).unwrap();
    let root = doc.root();
    let b = doc.child(root, 1).unwrap();
    let c = doc.child(b, 1).unwrap();
    assert_eq!(
        doc.move_child(root, 1, c, 1, Layout::Kicad).unwrap_err(),
        EditError::WouldContainItself
    );
    assert_eq!(doc.print(), text);
    let mut removal = doc.remove_child(root, 1).unwrap();
    assert_eq!(
        doc.insert_child(c, 1, b, Layout::Kicad).unwrap_err(),
        EditError::WouldContainItself
    );
    assert_eq!(
        doc.replace_child(c, 1, b, Layout::Kicad).unwrap_err(),
        EditError::WouldContainItself
    );
    doc.revert(&mut removal).unwrap();
    assert_eq!(doc.print(), text);
}

#[test]
fn an_atom_edit_must_stay_one_atom() {
    let text = "(a\n\t(b\n\t\t(c 1 2)\n\t)\n)\n";
    let mut doc = parse(text).unwrap();
    let c = find(&doc, &["b", "c"]);
    let one = doc.child(c, 1).unwrap();
    for bad in ["", "\"abc", "1 2", "(x", "a)", "\"a\"b", "x\"y"] {
        assert!(doc.set_atom(one, bad).is_err(), "{bad}");
        assert!(doc.new_atom(bad).is_err(), "{bad}");
        assert!(doc.build(&Sx::raw(bad)).is_err(), "{bad}");
    }
    let mut c1 = doc.set_atom(one, "\"a\\\"b\"").unwrap();
    doc.revert(&mut c1).unwrap();
    assert_eq!(doc.print(), text);
    assert!(doc.build(&Sx::num(f64::INFINITY)).is_err());
}

#[test]
fn empty_lists_deep_nesting_and_odd_whitespace_print_back_unchanged() {
    for t in [
        "()",
        "(a)",
        "( )",
        "(a\r\t(b)\r)\r",
        "(a\x0cb\x0bc)",
        "(a \"\" \"\\\\\" \"\\\"\")",
        "(a))",
        "(a)\n\n\n",
    ] {
        let mut doc = parse(t).unwrap();
        assert_eq!(doc.print(), t);
        let root = doc.root();
        doc.expand(root);
        assert_eq!(doc.print(), t);
    }
    // Parsing and printing are iterative: no stack depth limit.
    let deep = format!("{}x{}", "(".repeat(1_000_000), ")".repeat(1_000_000));
    assert!(parse(deep.as_str()).unwrap().print() == deep);
    // Materialising level by level rescans each level's text, so keep this one smaller.
    let deep = format!("{}x{}", "(".repeat(5000), ")".repeat(5000));
    let mut doc = parse(deep.as_str()).unwrap();
    let root = doc.root();
    doc.expand(root);
    assert!(doc.print() == deep);
    let mut empty = parse("(a\n\t()\n)\n").unwrap();
    let inner = empty.child(empty.root(), 1).unwrap();
    let x = empty.new_symbol("x").unwrap();
    let mut change = empty.append_child(inner, x, Layout::Kicad).unwrap();
    assert_eq!(empty.print(), "(a\n\t(x)\n)\n");
    empty.revert(&mut change).unwrap();
    assert_eq!(empty.print(), "(a\n\t()\n)\n");
}

#[test]
fn a_change_cannot_be_applied_or_reverted_twice_and_refuses_to_replay_over_a_foreign_edit() {
    let text = "(a\n\t(b\n\t\t(c 1 2)\n\t)\n)\n";
    let mut doc = parse(text).unwrap();
    let b = doc.child(doc.root(), 1).unwrap();
    let mut change = doc.remove_child(b, 1).unwrap();
    assert_eq!(doc.apply(&mut change), Err(EditError::AlreadyApplied));
    doc.revert(&mut change).unwrap();
    assert_eq!(doc.revert(&mut change), Err(EditError::NotApplied));
    let y = doc.new_symbol("y").unwrap();
    let mut other = doc.replace_child(b, 1, y, Layout::Kicad).unwrap();
    let before = doc.print();
    assert_eq!(doc.apply(&mut change), Err(EditError::ForeignEdit));
    assert_eq!(doc.print(), before);
    doc.revert(&mut other).unwrap();
    assert_eq!(doc.print(), text);
}

#[test]
fn dirty_tracking_and_serialize() {
    let mut doc = parse(BOARD).unwrap();
    assert!(!doc.is_dirty());
    let at = find(&doc, &["footprint", "at"]);
    let mut c = doc.set_number_at(at, 1, 1.0, Some(BOARD_DECIMALS)).unwrap();
    assert!(doc.is_dirty());
    doc.mark_saved();
    assert!(!doc.is_dirty());
    doc.revert(&mut c).unwrap();
    assert!(doc.is_dirty());
    assert!(doc.is_untouched());
    assert_eq!(doc.serialize(), BOARD.as_bytes());
    doc.apply(&mut c).unwrap();
    assert!(!doc.is_dirty());
    assert_eq!(
        String::from_utf8(doc.serialize()).unwrap(),
        BOARD.replace("(at 10 20 90)", "(at 1 20 90)")
    );
    // An edit that writes what is there changes nothing.
    let same = doc
        .set_number_at(at, 2, 20.0, Some(BOARD_DECIMALS))
        .unwrap();
    assert!(same.is_empty());
    assert!(!doc.is_dirty());
}

#[test]
fn ids_held_elsewhere_survive_edits_elsewhere() {
    let mut doc = parse(BOARD).unwrap();
    let root = doc.root();
    let held: Vec<(NodeId, Vec<usize>, String)> = ["zone", "via", "segment"]
        .iter()
        .map(|h| {
            let n = doc.find_list(root, h).unwrap();
            (n, doc.path_of(n), doc.print_node(n))
        })
        .collect();
    let fp = doc.find_list(root, "footprint").unwrap();
    let i = doc.index_of(fp).unwrap();
    let mut removal = doc.remove_child(root, i).unwrap();
    for (n, _, text) in &held {
        assert_eq!(&doc.print_node(*n), text);
        assert_eq!(doc.parent(*n), Some(root));
        assert_eq!(doc.child(root, doc.index_of(*n).unwrap()), Some(*n));
    }
    doc.revert(&mut removal).unwrap();
    for (n, path, _) in &held {
        assert_eq!(&doc.path_of(*n), path);
    }
}
