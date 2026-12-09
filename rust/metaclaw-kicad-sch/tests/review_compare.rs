//! The referee's own judge: `compare` must call a netlist exact only when it is. A probe whose netlist equals
//! KiCad's is spoiled one way at a time (a component listed twice, a node listed twice, a pin moved to
//! another net, a net renamed, a pin type changed, a component dropped) and every spoiled copy must fail.

mod common;

use common::{fixtures, read};
use metaclaw_kicad::parse;
use metaclaw_kicad_sch::{Project, build_netlist, compare, read_kicad_netlist};

#[test]
fn compare_rejects_every_kind_of_difference() {
    let dir = fixtures().join("probes/two_labels");
    let docs = common::read_documents(&dir);
    let root = docs
        .iter()
        .find(|(n, _)| n.starts_with("root_"))
        .map(|(n, _)| n.clone())
        .unwrap();
    let project = Project::build(&root, docs.iter().map(|(p, d)| (p.as_str(), d))).unwrap();
    let ours = build_netlist(&project);
    let kicad = read_kicad_netlist(&parse(read(&dir.join("kicad.net"))).unwrap()).unwrap();
    assert!(compare(&ours, &kicad, 10).exact());
    assert!(ours.nets.len() >= 2 && ours.nets.iter().any(|n| n.nodes.len() >= 2));

    let mut spoiled = Vec::new();
    let mut n = ours.clone();
    let c0 = n.components[0].clone();
    n.components.push(c0);
    spoiled.push(("component twice", n));

    let mut n = ours.clone();
    let k = n.nets.iter().position(|x| !x.nodes.is_empty()).unwrap();
    let node = n.nets[k].nodes[0].clone();
    n.nets[k].nodes.push(node);
    spoiled.push(("node twice", n));

    let mut n = ours.clone();
    let k = n.nets.iter().position(|x| x.nodes.len() >= 2).unwrap();
    let other = (k + 1) % n.nets.len();
    let node = n.nets[k].nodes.pop().unwrap();
    n.nets[other].nodes.push(node);
    spoiled.push(("pin moved", n));

    let mut n = ours.clone();
    n.nets[0].name.push('x');
    spoiled.push(("net renamed", n));

    let mut n = ours.clone();
    let k = n.nets.iter().position(|x| !x.nodes.is_empty()).unwrap();
    n.nets[k].nodes[0].pin_type = "bogus".into();
    spoiled.push(("pin type", n));

    let mut n = ours.clone();
    n.components.pop();
    spoiled.push(("component dropped", n));

    let mut n = ours.clone();
    let k = n.nets.iter().position(|x| x.nodes.len() >= 2).unwrap();
    let a = n.nets[k].nodes.pop().unwrap();
    let mut extra = n.nets[k].clone();
    extra.nodes = vec![a];
    extra.name = "split".into();
    n.nets.push(extra);
    spoiled.push(("net split", n));

    for (what, n) in &spoiled {
        assert!(!compare(n, &kicad, 10).exact(), "{what} passed as exact");
    }
}

fn probe(
    name: &str,
) -> (
    metaclaw_kicad_sch::Netlist,
    metaclaw_kicad_sch::ReferenceNetlist,
) {
    let dir = fixtures().join("probes").join(name);
    let docs = common::read_documents(&dir);
    let root = docs
        .iter()
        .find(|(n, _)| n.starts_with("root_"))
        .map(|(n, _)| n.clone())
        .unwrap();
    let project = Project::build(&root, docs.iter().map(|(p, d)| (p.as_str(), d))).unwrap();
    let ours = build_netlist(&project);
    let kicad = read_kicad_netlist(&parse(read(&dir.join("kicad.net"))).unwrap()).unwrap();
    (ours, kicad)
}

/// The names of unannotated symbols' nets (`unconnected-(R?-1a2b3c4d-Pad1)`) are compared like every other
/// name: text for text. A name of the same form that is wrong in one place must fail.
#[test]
fn a_wrong_name_of_the_unannotated_form_is_caught() {
    let (ours, kicad) = probe("unannotated_deep");
    let c = compare(&ours, &kicad, 10);
    assert!(c.exact() && c.attributes_equal(), "{c:#?}");
    let plain = ours
        .nets
        .iter()
        .position(|n| n.name.starts_with("unconnected-(R?-") && n.name.ends_with("-Pad1)"))
        .expect("an unannotated name");
    let suffixed = ours
        .nets
        .iter()
        .position(|n| n.name.starts_with("unconnected-(R?-") && n.name.ends_with("-Pad1)_1"))
        .expect("a suffixed unannotated name");
    let name = ours.nets[plain].name.clone();
    // "unconnected-(R?-" is 16 characters, then the eight digits.
    let digits = &name[16..24];
    assert!(digits.bytes().all(|b| b.is_ascii_hexdigit()), "{name}");
    let other_digit = if &digits[7..8] == "0" { "1" } else { "0" };
    let spoiled: Vec<(&str, usize, String)> = vec![
        (
            "one digit",
            plain,
            format!("{}{}{}", &name[..23], other_digit, &name[24..]),
        ),
        (
            "digits upper case",
            plain,
            name.replace(digits, &digits.to_uppercase()),
        ),
        (
            "placeholder digits",
            plain,
            name.replace(digits, "????????"),
        ),
        ("other pad", plain, name.replace("-Pad1)", "-Pad2)x")),
        ("other reference", plain, name.replace("(R?-", "(C?-")),
        (
            "other prefix",
            plain,
            name.replace("unconnected-(", "Net-("),
        ),
        ("no digits", plain, "unconnected-(R?-Pad1)".to_string()),
        (
            "other suffix",
            suffixed,
            ours.nets[suffixed].name.replace(")_1", ")_2"),
        ),
        (
            "suffix dropped",
            suffixed,
            ours.nets[suffixed].name.replace(")_1", ")x"),
        ),
    ];
    for (what, k, wrong) in spoiled {
        if wrong == ours.nets[k].name {
            // Upper-casing digits that hold no letter changes nothing.
            assert_eq!(what, "digits upper case");
            continue;
        }
        let mut n = ours.clone();
        n.nets[k].name = wrong.clone();
        let c = compare(&n, &kicad, 10);
        assert!(!c.exact(), "{what}: {wrong} passed as exact");
        assert_eq!(c.name_diffs.len(), 1, "{what}: {:?}", c.name_diffs);
        assert!(c.partition_equal, "{what}");
    }
}

/// KiCad lists a reference of single-unit parts once per sheet. Components that share a reference are
/// paired by their sheet path, so a value on the wrong sheet, a missing one and one too many all fail.
#[test]
fn components_with_one_reference_pair_by_sheet() {
    let (ours, kicad) = probe("component_list");
    let c = compare(&ours, &kicad, 10);
    assert!(c.exact() && c.attributes_equal(), "{c:#?}");
    let of = |r: &str| -> Vec<usize> {
        ours.components
            .iter()
            .enumerate()
            .filter(|(_, c)| c.reference == r)
            .map(|(i, _)| i)
            .collect()
    };
    let r5 = of("R5");
    let rq = of("R?");
    assert_eq!(
        r5.len(),
        2,
        "an annotated reference on two sheets is two components"
    );
    assert_eq!(
        rq.len(),
        4,
        "R? on the root, twice in the repeated sheet, in the other sheet"
    );
    assert_eq!(
        of("U?").len(),
        1,
        "a multi-unit U? is one component on any number of sheets"
    );
    assert_eq!(
        of("R6").len(),
        1,
        "one reference twice on one sheet is one component"
    );
    assert_ne!(ours.components[r5[0]].value, ours.components[r5[1]].value);

    let mut n = ours.clone();
    let (a, b) = (
        n.components[r5[0]].value.clone(),
        n.components[r5[1]].value.clone(),
    );
    n.components[r5[0]].value = b;
    n.components[r5[1]].value = a;
    let c = compare(&n, &kicad, 10);
    assert_eq!(
        c.value_diffs.len(),
        2,
        "values on each other's sheet: {c:#?}"
    );
    assert!(!c.exact());

    let mut n = ours.clone();
    n.components.remove(rq[0]);
    let c = compare(&n, &kicad, 10);
    assert!(!c.exact() && c.components_only_kicad == ["R?"], "{c:#?}");

    let mut n = ours.clone();
    let extra = n.components[rq[0]].clone();
    n.components.push(extra);
    let c = compare(&n, &kicad, 10);
    assert!(!c.exact() && c.components_only_ours == ["R?"], "{c:#?}");

    let mut n = ours.clone();
    n.components[rq[1]].sheet_tstamps = "/00000000-0000-4000-8000-000000000000/".into();
    let c = compare(&n, &kicad, 10);
    assert!(
        !c.exact() && c.components_only_ours == ["R?"] && c.components_only_kicad == ["R?"],
        "{c:#?}"
    );

    let mut n = ours.clone();
    n.components[rq[3]]
        .fields
        .insert("Extra".into(), "x".into());
    let c = compare(&n, &kicad, 10);
    assert!(c.exact() && !c.attributes_equal(), "{c:#?}");

    // A reduced netlist without sheet paths (the older fixtures): the entries of one reference are
    // compared as a set of values, so a value that KiCad does not have still fails.
    let (ours, kicad) = probe("unannotated_parts");
    assert!(kicad.components.iter().all(|k| k.sheet_tstamps.is_empty()));
    assert!(compare(&ours, &kicad, 10).exact());
    let mut n = ours.clone();
    let k = n
        .components
        .iter()
        .position(|c| c.reference == "R?")
        .unwrap();
    n.components[k].value.push('x');
    assert!(!compare(&n, &kicad, 10).exact());
}
