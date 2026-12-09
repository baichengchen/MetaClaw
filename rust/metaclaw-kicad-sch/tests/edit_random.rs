//! Random command sequences: 200 random valid commands on a copy of the reference project (and 120 on the usb fixture,
//! which runs in a clean checkout), then everything undone in reverse order must restore every byte of every
//! file; the incrementally kept models must equal models read again from the printed files after every
//! tenth command; refused commands must change nothing; redo must reach the same bytes again.

mod common;
mod edit_common;

use std::time::Instant;

use common::{fixtures, skip};
use edit_common::random::{Rng, command};
use edit_common::{check_models, open_dir, snapshot};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::{SchEditor, SeededUuids};

fn run(
    name: &str,
    ed: &mut SchEditor,
    goal: usize,
    seed: u64,
    library: Option<(&str, &[&str])>,
    min_kinds: usize,
) {
    let original = snapshot(ed);
    let mut rng = Rng(seed);
    let mut uuids = SeededUuids::new(seed ^ 0x5eed);
    let (mut done, mut refused, mut empty, mut checks) = (0usize, 0usize, 0usize, 0usize);
    let mut kinds = std::collections::BTreeMap::<&str, usize>::new();
    let (mut exec_s, mut check_s, mut items_read) = (0.0f64, 0.0f64, 0usize);
    let mut k = 0;
    while done < goal {
        k += 1;
        assert!(k < goal * 20, "{name}: too few commands could be made");
        let Some(cmd) = command(ed, &mut rng, k, library) else {
            empty += 1;
            continue;
        };
        let before = if refused < 50 {
            Some(snapshot(ed))
        } else {
            None
        };
        let clock = Instant::now();
        match ed.execute(&cmd, &mut uuids) {
            Ok(_) => {
                exec_s += clock.elapsed().as_secs_f64();
                items_read += ed.last_refresh().items_read;
                done += 1;
                *kinds.entry(cmd.kind()).or_default() += 1;
                if done % 10 == 0 {
                    let c = Instant::now();
                    check_models(ed).unwrap_or_else(|d| {
                        panic!(
                            "{name}: after command {done} ({}): {d:?}",
                            serde_json::to_string(&cmd).unwrap()
                        )
                    });
                    check_s += c.elapsed().as_secs_f64();
                    checks += 1;
                }
            }
            Err(_) => {
                refused += 1;
                if let Some(b) = before {
                    assert_eq!(
                        snapshot(ed),
                        b,
                        "{name}: a refused command changed the files: {}",
                        serde_json::to_string(&cmd).unwrap()
                    );
                }
            }
        }
    }
    let edited = snapshot(ed);
    let clock = Instant::now();
    for _ in 0..done {
        ed.undo().unwrap();
    }
    let undo_s = clock.elapsed().as_secs_f64();
    assert_eq!(
        snapshot(ed),
        original,
        "{name}: undoing everything did not restore every byte"
    );
    check_models(ed).unwrap_or_else(|d| panic!("{name}: after undoing everything: {d:?}"));
    for _ in 0..done {
        ed.redo().unwrap();
    }
    assert_eq!(snapshot(ed), edited, "{name}: redoing everything differs");
    check_models(ed).unwrap_or_else(|d| panic!("{name}: after redoing everything: {d:?}"));
    for _ in 0..done {
        ed.undo().unwrap();
    }
    assert_eq!(snapshot(ed), original);
    println!(
        "{name}: {done} commands ({refused} refused, {empty} without a target), {checks} model checks; execute {:.1} ms \
         per command on average, items read again {:.1} per command, check {:.0} ms each, undo of all {:.0} ms; kinds {kinds:?}",
        exec_s * 1e3 / done as f64,
        items_read as f64 / done as f64,
        check_s * 1e3 / checks.max(1) as f64,
        undo_s * 1e3
    );
    assert!(
        kinds.len() >= min_kinds,
        "{name}: only {} kinds were drawn: {kinds:?}",
        kinds.len()
    );
}

#[test]
fn random_sequence_on_the_reference_project_reverts_every_byte() {
    let Some(c) = common::array_project() else {
        return skip(
            "random_sequence_on_the_reference_project_reverts_every_byte",
            "the reference project is absent",
        );
    };
    let dir = c.dir.clone();
    if !dir.join(&c.root).is_file() {
        return skip(
            "random_sequence_on_the_reference_project_reverts_every_byte",
            "the reference project is absent",
        );
    }
    let mut ed = open_dir(&dir, &c.root);
    ed.add_library(
        "switches",
        parse(common::read(&fixtures().join("switches.kicad_sym"))).unwrap(),
    )
    .unwrap();
    run(
        "switches",
        &mut ed,
        200,
        20261115,
        Some(("switches", &["SN74CBTLV3251PW", "SN74CB3Q3245RGY"])),
        19,
    );
}

#[test]
fn random_sequence_on_the_fixture_reverts_every_byte() {
    let name = "usb_sheet.kicad_sch";
    let doc = parse(common::read(&fixtures().join(name))).unwrap();
    let mut ed = SchEditor::open(name, vec![(name.to_string(), doc)]).unwrap();
    ed.add_library(
        "switches",
        parse(common::read(&fixtures().join("switches.kicad_sym"))).unwrap(),
    )
    .unwrap();
    run(
        "usb fixture",
        &mut ed,
        120,
        7,
        Some(("switches", &["SN74CBTLV3251PW", "SN74CB3Q3245RGY"])),
        17,
    );
    let dir = fixtures().join("probes/repeat");
    let mut ed = open_dir(&dir, "root_repeat.kicad_sch");
    run("repeat probe", &mut ed, 120, 11, None, 17);
}
