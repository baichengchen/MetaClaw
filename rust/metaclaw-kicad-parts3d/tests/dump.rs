//! The dump (INTERFACE.md 6) reproduces `PartsScene::arrays` exactly: written, read back and compared array by
//! array; offsets are multiples of 4 and the padding between arrays is zero; the JSON names every array.

mod common;

use metaclaw_kicad_parts3d::dump::{DumpBoard, read_dump, write_dump};
use metaclaw_kicad_parts3d::{BuildOptions, PartsScene};

#[test]
fn dump_round_trip() {
    let parts: Vec<_> = common::family_fixtures(1.0)
        .into_iter()
        .map(|(_, p, pads)| (p, pads))
        .collect();
    let inp = common::input_of(&parts);
    let scene = PartsScene::build(&inp, &BuildOptions::default());
    let a = scene.arrays();
    let infos: Vec<_> = (0..scene.len() as u32)
        .filter_map(|i| scene.info(i))
        .collect();
    let board = DumpBoard {
        file: "synthetic.kicad_pcb".into(),
        r#box: [0.0, 0.0, 100.0, 80.0],
        total_thickness: 1.6,
        laminate_bottom: 0.0,
        laminate_top: 1.6,
        z_top: 1.6,
        z_bottom: 0.0,
        outline: Vec::new(),
    };
    let ia = inp.to_arrays();
    let files = write_dump(&a, &board, &infos, Some(&ia));
    let (json, arrays) = read_dump(&files.json, &files.bin).unwrap();
    assert_eq!(json["format"], "metaclaw-parts3d-dump/1");
    assert_eq!(json["version"], 1);
    let written = json["written"].as_str().unwrap();
    assert!(
        written.len() == 24 && written.ends_with('Z') && written.contains('.'),
        "{written}"
    );
    assert_eq!(json["parts"].as_array().unwrap().len(), scene.len());
    assert_eq!(json["meta"]["counts"]["instances"], a.meta.counts.instances);
    assert!(json["input"]["strings"].is_array());
    for (name, arr, stride) in a.named() {
        let entry = &json["arrays"][name];
        assert_eq!(entry["stride"], stride, "{name}");
        assert_eq!(entry["offset"].as_u64().unwrap() % 4, 0, "{name}");
        let same = match arr {
            metaclaw_kicad_parts3d::scene::ArrayRef::F32(v) => arrays
                .f32(name)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .eq(v.iter().map(|x| x.to_bits())),
            metaclaw_kicad_parts3d::scene::ArrayRef::U32(v) => arrays.u32(name).unwrap() == v,
            metaclaw_kicad_parts3d::scene::ArrayRef::U8(v) => arrays.u8(name).unwrap() == v,
        };
        assert!(same, "{name} differs after the round trip");
    }
    for n in ["inParts", "inPartU", "inPads", "inPadU8"] {
        assert!(json["arrays"].get(n).is_some(), "{n}");
    }
    // Zero padding between arrays.
    let mut spans: Vec<(usize, usize)> = json["arrays"]
        .as_object()
        .unwrap()
        .values()
        .map(|e| {
            let size = if e["type"] == "u8" { 1 } else { 4 };
            let o = e["offset"].as_u64().unwrap() as usize;
            (o, o + e["length"].as_u64().unwrap() as usize * size)
        })
        .collect();
    spans.sort();
    let mut end = 0;
    for (o, e) in spans {
        assert!(
            files.bin[end..o].iter().all(|b| *b == 0),
            "padding before offset {o}"
        );
        end = e;
    }
    assert_eq!(files.tsv.lines().count(), scene.len() + 1);
    // Malformed dumps are refused.
    assert!(read_dump("{}", &files.bin).is_err());
    assert!(read_dump(&files.json, &files.bin[..16]).is_err());
}
