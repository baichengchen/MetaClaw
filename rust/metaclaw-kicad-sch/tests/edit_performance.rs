//! Cost of an edit step on the reference project's largest sheet: a symbol move with its
//! attached labels, done and undone, against reading that sheet's model again from scratch. Numbers are
//! printed (`--nocapture`); the bound only guards against a full re-read sneaking in.

mod common;
mod edit_common;

use std::time::Instant;

use common::skip;
use edit_common::open_dir;
use edit_common::pick::{clear_move, symbol_with_attachments};
use metaclaw_kicad_sch::{SchCommand, SeededUuids};

#[test]
fn an_edit_step_costs_far_less_than_a_full_read() {
    let Some(c) = common::array_project() else {
        return skip(
            "an_edit_step_costs_far_less_than_a_full_read",
            "the reference project is absent",
        );
    };
    let dir = c.dir.clone();
    if !dir.join(&c.root).is_file() {
        return skip(
            "an_edit_step_costs_far_less_than_a_full_read",
            "the reference project is absent",
        );
    }
    let mut ed = open_dir(&dir, &c.root);
    let largest = common::largest_sub_sheet(&c).expect("a sub-sheet");
    let file_name = largest.file_name().unwrap().to_string_lossy().into_owned();
    let file = file_name.as_str();
    let part = symbol_with_attachments(&ed, file, true, 2)
        .or_else(|| symbol_with_attachments(&ed, file, false, 2))
        .expect("a part with attachments");
    let sym = ed.project().files[file].symbols[part].uuid.clone();
    let cmd = SchCommand::Move {
        file: file.into(),
        items: vec![sym],
        delta: clear_move(&ed, file, part),
        snap: Some(1.27),
    };
    let mut uuids = SeededUuids::new(1);
    let runs = 50;
    let (mut best_do, mut best_undo, mut sum_do) = (f64::MAX, f64::MAX, 0.0);
    for _ in 0..runs {
        let t = Instant::now();
        ed.execute(&cmd, &mut uuids).unwrap();
        let d = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        ed.undo().unwrap();
        let u = t.elapsed().as_secs_f64() * 1e3;
        best_do = best_do.min(d);
        best_undo = best_undo.min(u);
        sum_do += d;
    }
    ed.execute(&cmd, &mut uuids).unwrap();
    let read = ed.last_refresh().items_read;
    let doc = ed.document(file).unwrap();
    let mut best_read = f64::MAX;
    for _ in 0..7 {
        let t = Instant::now();
        let s = metaclaw_kicad_sch::Schematic::read(doc).unwrap();
        best_read = best_read.min(t.elapsed().as_secs_f64() * 1e3);
        assert!(!s.symbols.is_empty());
    }
    let t = Instant::now();
    let net = ed.netlist();
    let net_ms = t.elapsed().as_secs_f64() * 1e3;
    println!(
        "reference {file} ({} bytes, {} symbols): move with attachments best {best_do:.2} ms (mean {:.2} ms over {runs}), \
         undo best {best_undo:.2} ms, {read} items read again; full model read of the sheet best {best_read:.2} ms; \
         netlist of the edited project {net_ms:.1} ms ({} nets)",
        doc.print().len(),
        ed.project().files[file].symbols.len(),
        sum_do / runs as f64,
        net.nets.len()
    );
    assert!(read < 20, "{read} items read again for one move");
}
