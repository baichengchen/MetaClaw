//! KiCad as referee after every kind of edit, on the reference project and on wired KiCad demos (buses,
//! junctions, rotated and mirrored parts): one command of each of the 19 kinds is applied on top of the
//! previous ones (chosen at random from what the project holds, so the targets differ from the hand-picked
//! ones of tests/edit_referee.rs), the files are written to the OS temp folder, and kicad-cli's netlist must
//! equal the one this crate predicts (components, partition, names, node attributes, fields and flags);
//! `kicad-cli sch erc` must run. Commands that cannot change connectivity must leave KiCad's partition and
//! names as they were. Then 40 more random commands and one more comparison; undoing everything gives back
//! every byte. Needs the corpora and kicad-cli; prints `SKIPPED` without them.
//!
//! One difference is excused, counted and printed: which of several weakly named nets of one name keeps the
//! plain name. Nets that no label or power symbol names take the name of a sheet pin; where several on a
//! sheet come out equal KiCad adds `_1`, `_2` to all but the last in the order of its spatial index, which
//! depends on bounding boxes no file holds (probe `weak_rv.py`: the same sheets and wires written in another
//! order moved the suffixes; fixture `probes/weak_names`). `only_weak_order` accepts a name difference only
//! when both names belong to one such group of this crate's netlist, the group's names are the plain name
//! and an unbroken run of suffixes, and nothing else differs; `the_weak_order_excuse_is_narrow` spoils a
//! netlist five ways that it must not accept.
//!
//! `METACLAW_SCH_REFEREE_PROJECTS` (comma-separated names as printed) limits the projects. Each project's
//! random seed comes from its name, so its cases are the same whichever other projects are present.
//! `METACLAW_SCH_REFEREE_SEED` (a number, default 0) is mixed into every project's seed: another value gives
//! every project another command sequence.

mod common;
mod edit_common;

use std::time::Instant;

use common::{Corpus, demo_projects, fixtures, kicad_cli, reference_projects, skip};
use edit_common::random::{Rng, command};
use edit_common::{check_models, kicad_erc_of, kicad_netlist_of, snapshot, write_project};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::model::LabelKind;
use metaclaw_kicad_sch::{
    Conn, Netlist, Project, ReferenceNetlist, SchCommand, SchEditor, SeededUuids, compare,
};

const KINDS: [&str; 19] = [
    "move",
    "rotate",
    "mirror",
    "set_field",
    "set_reference",
    "add_field",
    "remove_field",
    "set_field_visible",
    "set_flag",
    "delete",
    "add_wire",
    "add_junction",
    "add_no_connect",
    "add_label",
    "add_text",
    "add_symbol",
    "duplicate",
    "add_sheet_pin",
    "rename_label",
];

/// Kinds that cannot change which pins share a net or what the nets are called.
const KEEPS_NETS: [&str; 4] = ["add_field", "set_field_visible", "add_text", "remove_field"];

fn partition_key(n: &ReferenceNetlist) -> Vec<(String, Vec<String>)> {
    let mut v: Vec<(String, Vec<String>)> = n
        .nets
        .iter()
        .map(|x| {
            let mut p: Vec<String> = x
                .nodes
                .iter()
                .map(|d| format!("{}.{}", d.reference, d.pin))
                .collect();
            p.sort();
            (x.name.clone(), p)
        })
        .collect();
    v.sort();
    v
}

struct Outcome {
    cases: usize,
    failures: Vec<String>,
    /// Cases whose only difference was the order of the suffixes of weakly named nets.
    weak_order: usize,
}

/// The names of the nets that no label and no power pin names (KiCad: weakly driven, named after a sheet
/// pin or a pin), pinless ones included.
fn weak_names(project: &Project, nl: &Netlist) -> std::collections::BTreeSet<String> {
    let mut strong = vec![false; nl.all_net_names.len()];
    for (ii, inst) in nl.instances.iter().enumerate() {
        let conn = &nl.connectivity[inst.connectivity];
        let sch = project.schematic(ii);
        for (g, n) in inst.group_net.iter().enumerate() {
            let Some(n) = *n else { continue };
            for &it in &conn.groups[g] {
                match conn.items[it] {
                    Conn::Label { index } => {
                        if sch.labels[index].kind != LabelKind::Directive {
                            strong[n] = true;
                        }
                    }
                    Conn::Pin { symbol, lib_pin } => {
                        if let Some(lib) = sch.lib_of(&sch.symbols[symbol]) {
                            let pin = &lib.pins[lib_pin];
                            if lib.power.is_some()
                                || (pin.electrical_type == "power_in" && pin.hidden)
                            {
                                strong[n] = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    nl.all_net_names
        .iter()
        .zip(&strong)
        .filter(|(_, s)| !**s)
        .map(|(n, _)| n.clone())
        .collect()
}

/// `name` without a trailing `_<digits>`, when it has one.
fn without_suffix(name: &str) -> Option<&str> {
    let (base, digits) = name.rsplit_once('_')?;
    (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(base)
}

/// Whether every name difference (ours, KiCad's) only says which net of a group of weakly named nets of one
/// name keeps the plain name: both names are weak names of ours, they are the same plain name with or
/// without a suffix, and ours' weak names of that plain name are it and `_1` .. `_n` without a gap.
fn only_weak_order(weak: &std::collections::BTreeSet<String>, diffs: &[(String, String)]) -> bool {
    !diffs.is_empty()
        && diffs.iter().all(|(ours, kicad)| {
            let base = match (without_suffix(ours), without_suffix(kicad)) {
                (Some(a), _) if a == kicad => a,
                (_, Some(b)) if b == ours => b,
                (Some(a), Some(b)) if a == b => a,
                _ => return false,
            };
            if !weak.contains(ours) || !weak.contains(kicad) || !weak.contains(base) {
                return false;
            }
            let group = weak
                .iter()
                .filter(|n| without_suffix(n) == Some(base))
                .count();
            group >= 1 && (1..=group).all(|k| weak.contains(&format!("{base}_{k}")))
        })
}

fn referee(ed: &SchEditor, c: &Corpus, tag: &str, out: &mut Outcome) -> Option<ReferenceNetlist> {
    out.cases += 1;
    // The project in the folder name: a kept folder of a failing case is not reused by the next project.
    let t = write_project(
        ed,
        &c.dir,
        &format!("{}-{tag}", c.name.replace(['/', ' '], "_")),
    );
    let kicad = match kicad_netlist_of(&t) {
        Ok((k, _)) => k,
        Err(e) => {
            out.failures
                .push(format!("{} {tag}: {e} (kept {})", c.name, t.dir.display()));
            return None;
        }
    };
    let ours = ed.netlist();
    let cmp = compare(&ours, &kicad, 5);
    let mut ok = true;
    let mut rest = cmp.clone();
    let names = std::mem::take(&mut rest.name_diffs);
    if rest.exact()
        && rest.attributes_equal()
        && only_weak_order(&weak_names(ed.project(), &ours), &names)
    {
        out.weak_order += 1;
        println!(
            "{} {tag}: {} weakly named net(s) carry the suffixes in another order than in KiCad: {:?}",
            c.name,
            names.len(),
            names.iter().take(3).collect::<Vec<_>>()
        );
    } else if !cmp.exact() || !cmp.attributes_equal() {
        ok = false;
        out.failures.push(format!(
            "{} {tag}: ours differs from KiCad: partition {} names {:?} components {}/{} only ours {:?} only KiCad {:?} \
             values {:?} footprints {:?} attrs {:?} nodes {:?} nets {:?} (kept {})",
            c.name,
            cmp.partition_equal,
            cmp.name_diffs.iter().take(3).collect::<Vec<_>>(),
            cmp.components_ours,
            cmp.components_kicad,
            cmp.components_only_ours.iter().take(3).collect::<Vec<_>>(),
            cmp.components_only_kicad.iter().take(3).collect::<Vec<_>>(),
            cmp.value_diffs.iter().take(3).collect::<Vec<_>>(),
            cmp.footprint_diffs.iter().take(3).collect::<Vec<_>>(),
            cmp.attribute_diffs.iter().take(2).collect::<Vec<_>>(),
            cmp.node_diffs.iter().take(2).collect::<Vec<_>>(),
            cmp.partition_diffs.iter().take(2).collect::<Vec<_>>(),
            t.dir.display()
        ));
    }
    if let Err(e) = kicad_erc_of(&t) {
        ok = false;
        out.failures.push(format!("{} {tag}: {e}", c.name));
    }
    if ok {
        t.finish();
    }
    Some(kicad)
}

fn library_for(c: &Corpus) -> Option<(&'static str, Vec<&'static str>, std::path::PathBuf)> {
    // The reference project's projects get the analog-switch fixture library (two symbols to add).
    if reference_projects().iter().any(|r| r.name == c.name) {
        return Some((
            "switches",
            vec!["SN74CBTLV3251PW", "SN74CB3Q3245RGY"],
            fixtures().join("switches.kicad_sym"),
        ));
    }
    None
}

fn run_project(c: &Corpus, seed: u64, out: &mut Outcome) {
    let clock = Instant::now();
    let mut ed = edit_common::open_dir(&c.dir, &c.root);
    let mut names: Vec<String> = Vec::new();
    let lib = library_for(c);
    if let Some((nick, want, path)) = &lib {
        let doc = parse(common::read(path)).unwrap();
        ed.add_library(nick, doc).unwrap();
        names = want.iter().map(|s| s.to_string()).collect();
        if names.is_empty() {
            // Every library symbol without `extends` (the copy refuses derived symbols).
            let text = common::read(path);
            let d = parse(text).unwrap();
            for s in d.lists_with_head(d.root(), "symbol") {
                if d.find_list(s, "extends").is_none()
                    && let Some(n) = d.str_at(s, 1)
                {
                    names.push(n.into_owned());
                }
            }
            names.truncate(8);
        }
    }
    let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let library = lib
        .as_ref()
        .map(|(nick, _, _)| (*nick, name_refs.as_slice()));
    let original = snapshot(&ed);
    let mut rng = Rng(seed);
    let mut uuids = SeededUuids::new(seed ^ 0xfeed);
    let Some(mut previous) = referee(&ed, c, "start", out) else {
        return;
    };
    let mut done = 0usize;
    let mut skipped = Vec::new();
    for (ki, kind) in KINDS.iter().enumerate() {
        let mut applied: Option<SchCommand> = None;
        for k in 0..4000 {
            let Some(cmd) = command(&ed, &mut rng, 1000 * ki + k, library) else {
                continue;
            };
            if cmd.kind() != *kind {
                continue;
            }
            if ed.execute(&cmd, &mut uuids).is_ok() {
                applied = Some(cmd);
                break;
            }
        }
        let Some(cmd) = applied else {
            skipped.push(*kind);
            continue;
        };
        done += 1;
        if let Err(d) = check_models(&ed) {
            out.failures.push(format!(
                "{} {kind}: model differs from a fresh read: {d:?}",
                c.name
            ));
        }
        let Some(k) = referee(&ed, c, kind, out) else {
            out.failures.push(format!(
                "{} {kind}: {}",
                c.name,
                serde_json::to_string(&cmd).unwrap()
            ));
            continue;
        };
        if KEEPS_NETS.contains(kind) && partition_key(&k) != partition_key(&previous) {
            out.failures.push(format!(
                "{} {kind}: KiCad's nets changed under a command that keeps them: {}",
                c.name,
                serde_json::to_string(&cmd).unwrap()
            ));
        }
        previous = k;
    }
    let mut more = 0;
    let mut k = 0;
    while more < 40 && k < 2000 {
        k += 1;
        if let Some(cmd) = command(&ed, &mut rng, 50_000 + k, library)
            && ed.execute(&cmd, &mut uuids).is_ok()
        {
            more += 1;
        }
    }
    done += more;
    referee(&ed, c, "after-random", out);
    if let Err(d) = check_models(&ed) {
        out.failures
            .push(format!("{} after random: model differs: {d:?}", c.name));
    }
    for _ in 0..done {
        ed.undo().unwrap();
    }
    if snapshot(&ed) != original {
        out.failures.push(format!(
            "{}: undo of {done} commands did not restore every byte",
            c.name
        ));
    }
    println!(
        "{} (seed {seed}): {} kinds applied and refereed, not applicable here {:?}, {more} random more, {:.1} s",
        c.name,
        KINDS.len() - skipped.len(),
        skipped,
        clock.elapsed().as_secs_f64()
    );
}

/// The random seed of a project, from its name alone: the commands a project gets do not depend on which
/// other projects are present (a missing corpus used to shift every later project's seed).
fn seed_of(name: &str, salt: u64) -> u64 {
    let own = name.bytes().fold(20261115u64, |s, b| {
        s.wrapping_mul(0x0100_0000_01b3).wrapping_add(b as u64)
    });
    // Salt 0 leaves the project's own seed as it is.
    own ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[test]
fn kicad_agrees_after_every_kind_of_edit() {
    const NAME: &str = "kicad_agrees_after_every_kind_of_edit";
    if !kicad_cli().is_file() {
        return skip(NAME, "kicad-cli is absent");
    }
    let only: Option<Vec<String>> = std::env::var("METACLAW_SCH_REFEREE_PROJECTS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let wanted = [
        "complex_hierarchy/complex_hierarchy",
        "video/video",
        "multichannel/multichannel_mixer",
        "pic_programmer/pic_programmer",
        "stickhub/StickHub",
        "kit-dev-coldfire-xilinx_5213/kit-dev-coldfire-xilinx_5213",
        "tiny_tapeout/tinytapeout-demo",
    ];
    let mut projects: Vec<Corpus> = reference_projects();
    projects.extend(
        demo_projects()
            .into_iter()
            .filter(|c| wanted.contains(&c.name.as_str())),
    );
    if let Some(o) = &only {
        projects.retain(|c| o.contains(&c.name));
    }
    if projects.is_empty() {
        return skip(NAME, "no corpus project is present");
    }
    let clock = Instant::now();
    let mut out = Outcome {
        cases: 0,
        failures: Vec::new(),
        weak_order: 0,
    };
    let salt: u64 = match std::env::var("METACLAW_SCH_REFEREE_SEED") {
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("METACLAW_SCH_REFEREE_SEED is not a number: {v:?}")),
        Err(_) => 0,
    };
    for c in &projects {
        run_project(c, seed_of(&c.name, salt), &mut out);
    }
    println!(
        "referee after edits (seed salt {salt}): {} projects, {} kicad-cli netlist + erc cases, {} failures, {} \
         with only the suffix order of weakly named nets different, {:.0} s",
        projects.len(),
        out.cases,
        out.failures.len(),
        out.weak_order,
        clock.elapsed().as_secs_f64()
    );
    for f in &out.failures {
        println!("FAIL {f}");
    }
    assert!(out.failures.is_empty(), "{} failures", out.failures.len());
}

/// Debugging aid: `METACLAW_SCH_COMPARE_DIR=<folder kept by a failing case>` prints how our netlist of the
/// folder's sheets differs from KiCad's `out.net` there. Does nothing without the variable.
#[test]
fn compare_a_kept_folder() {
    let Some(dir) = std::env::var_os("METACLAW_SCH_COMPARE_DIR").map(std::path::PathBuf::from)
    else {
        return;
    };
    let pro = common::files_below(&dir, ".kicad_pro")
        .into_iter()
        .next()
        .unwrap();
    let root = pro
        .with_extension("kicad_sch")
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let ed = edit_common::open_dir(&dir, &root);
    let kicad =
        metaclaw_kicad_sch::read_kicad_netlist(&parse(common::read(&dir.join("out.net"))).unwrap())
            .unwrap();
    let c = compare(&ed.netlist(), &kicad, 20);
    println!("{c:#?}");
}

/// The one excuse of this referee accepts a changed order of the suffixes of weakly named nets and nothing
/// that looks like it. tests/fixtures/probes/weak_names: three sheet pins `OUT` name three nets `/OUT`,
/// `/OUT_1`, `/OUT_2`; two labels name `/X` and `/X_1`.
#[test]
fn the_weak_order_excuse_is_narrow() {
    let dir = fixtures().join("probes/weak_names");
    let docs = common::read_documents(&dir);
    let project = Project::build(
        "root_weak_names.kicad_sch",
        docs.iter().map(|(p, d)| (p.as_str(), d)),
    )
    .unwrap();
    let ours = metaclaw_kicad_sch::build_netlist(&project);
    let kicad = metaclaw_kicad_sch::read_kicad_netlist(
        &parse(common::read(&dir.join("kicad.net"))).unwrap(),
    )
    .unwrap();
    assert!(compare(&ours, &kicad, 10).exact());
    let weak = weak_names(&project, &ours);
    for n in ["/OUT", "/OUT_1", "/OUT_2"] {
        assert!(weak.contains(n), "{n} is weakly named: {weak:?}");
    }
    assert!(!weak.contains("/X") && !weak.contains("/X_1"), "{weak:?}");
    let renamed = |pairs: &[(&str, &str)]| -> ReferenceNetlist {
        let mut k = kicad.clone();
        for net in &mut k.nets {
            if let Some((_, to)) = pairs.iter().find(|(from, _)| *from == net.name) {
                net.name = to.to_string();
            }
        }
        k
    };
    let judge = |k: &ReferenceNetlist| -> (usize, bool) {
        let c = compare(&ours, k, 10);
        assert!(c.partition_equal);
        (c.name_diffs.len(), only_weak_order(&weak, &c.name_diffs))
    };
    // KiCad with the suffixes in another order: excused.
    assert_eq!(
        judge(&renamed(&[("/OUT", "/OUT_2"), ("/OUT_2", "/OUT")])),
        (2, true)
    );
    assert_eq!(
        judge(&renamed(&[
            ("/OUT", "/OUT_1"),
            ("/OUT_1", "/OUT_2"),
            ("/OUT_2", "/OUT")
        ])),
        (3, true)
    );
    // Nothing to excuse.
    assert_eq!(judge(&kicad), (0, false));
    // Two labelled nets swapped: the same form, strong names.
    assert_eq!(
        judge(&renamed(&[("/X", "/X_1"), ("/X_1", "/X")])),
        (2, false)
    );
    // A suffix this crate's netlist does not hold, another plain name, a weak name against a strong one.
    assert_eq!(judge(&renamed(&[("/OUT_1", "/OUT_7")])), (1, false));
    assert_eq!(judge(&renamed(&[("/OUT_1", "/OUTX_1")])), (1, false));
    assert_eq!(
        judge(&renamed(&[("/OUT_1", "/X_1"), ("/X_1", "/OUT_1")])),
        (2, false)
    );
    // One excusable difference beside one that is not.
    assert_eq!(
        judge(&renamed(&[
            ("/OUT", "/OUT_2"),
            ("/OUT_2", "/OUT"),
            ("/X", "/Y")
        ])),
        (3, false)
    );
}
