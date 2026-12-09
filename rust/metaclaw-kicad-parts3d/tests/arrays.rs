//! Arrays (DESIGN.md 7.7): strides, lengths, batch ranges covering the instances exactly once, local indices
//! inside their mesh, version, palette; the input arrays' round trip and refusals; the incremental update on
//! synthetic inputs (random moves, rotations, flips, deletes, re-adds) against a fresh build, and the delta
//! kinds of INTERFACE.md 4.

mod common;

use common::{apply_delta, assert_same, family_fixtures, input_of, live_view};
use metaclaw_kicad_parts3d::{
    BuildOptions, PARTS3D_VERSION, PartsArrays, PartsInput, PartsScene, part_flag,
};

fn fixtures_input(copies: usize) -> PartsInput {
    let mut all = Vec::new();
    for k in 0..copies {
        for (_, mut p, pads) in family_fixtures(1.0 + 0.25 * k as f64) {
            p.at = [10.0 * all.len() as f64, 5.0 * k as f64];
            p.rotation = (k * 30) as f64;
            if k % 2 == 1 {
                p.side = -1;
                std::mem::swap(&mut p.z_base, &mut p.z_far);
            }
            all.push((p, pads));
        }
    }
    input_of(&all)
}

fn check_arrays(a: &PartsArrays) {
    let m = &a.meta;
    assert_eq!(m.version, PARTS3D_VERSION);
    assert_eq!(a.vertex_positions.len() % 3, 0);
    assert_eq!(a.vertex_normals.len(), a.vertex_positions.len());
    assert_eq!(a.vertex_material.len() * 3, a.vertex_positions.len());
    assert_eq!(a.indices.len() % 3, 0);
    let nv = a.vertex_material.len() as u32;
    assert_eq!(m.meshes.len(), 12);
    let mut tri = 0;
    for mm in &m.meshes {
        assert!(mm.first_vertex + mm.vertex_count <= nv, "{}", mm.name);
        assert_eq!(mm.index_count % 3, 0);
        assert!((mm.first_index + mm.index_count) as usize <= a.indices.len());
        for &i in &a.indices[mm.first_index as usize..(mm.first_index + mm.index_count) as usize] {
            assert!(
                i < mm.vertex_count,
                "{}: local index {i} of {}",
                mm.name,
                mm.vertex_count
            );
        }
        tri += mm.index_count / 3;
    }
    assert_eq!(m.counts.triangles, tri);
    assert_eq!(m.counts.vertices, nv);
    let n = a.inst.instance_item.len();
    assert_eq!(a.inst.instances.len(), n * 12);
    assert_eq!(a.inst.instance_part.len(), n);
    assert_eq!(a.inst.instance_class.len(), n * 4);
    assert_eq!(m.batches.len(), 24);
    let mut next = 0;
    for (b, bm) in m.batches.iter().enumerate() {
        assert_eq!(bm.mesh as usize, b / 2);
        assert_eq!(bm.translucent, b % 2 == 1);
        assert_eq!(bm.first, next, "batch {b} starts where the previous ends");
        next += bm.count;
        let mut last = 0;
        for k in bm.first..bm.first + bm.count {
            let k = k as usize;
            let tr = a.inst.instance_class[k * 4 + 1] & 8 != 0;
            assert_eq!(tr, bm.translucent, "TRANSLUCENT flag equals the batch's");
            assert!(
                a.inst.instance_part[k] >= last,
                "sorted by part inside a batch"
            );
            last = a.inst.instance_part[k];
            assert!((a.inst.instance_part[k] as usize) < a.table.part_item.len());
            assert_eq!(a.inst.instance_item[k], a.table.part_item[last as usize]);
        }
    }
    assert_eq!(
        next as usize, n,
        "the batch ranges cover every instance exactly once"
    );
    assert_eq!(m.counts.instances as usize, n);
    let np = a.table.part_item.len();
    assert_eq!(a.table.parts.len(), np * 8);
    assert_eq!(a.table.part_family.len(), np);
    assert_eq!(a.table.part_confidence.len(), np);
    assert_eq!(m.counts.parts as usize, np);
    assert_eq!(m.palette.len(), 32);
    assert_eq!(m.palette[0].rgba, [0.0; 4]);
    assert_eq!(m.palette[25].name, "box_default");
    assert!((m.palette[13].rgba[3] - 0.65).abs() < 1e-12);
    assert_eq!(m.families.len(), 27);
    assert!(a.inst.instances.iter().all(|x| x.is_finite()));
}

#[test]
fn scene_arrays_are_consistent() {
    let inp = fixtures_input(3);
    let s = PartsScene::build(&inp, &BuildOptions::default());
    let a = s.arrays();
    check_arrays(&a);
    let used = a.meta.batches.iter().filter(|b| b.count > 0).count();
    println!(
        "{} parts, {} instances, {} drawn triangles, {} non-empty batches, extent top {:.2} below {:.2}",
        a.meta.counts.parts,
        a.meta.counts.instances,
        a.meta.counts.drawn_triangles,
        used,
        a.meta.extent.top,
        a.meta.extent.below
    );
    assert!(a.meta.extent.top > 10.0 && a.meta.extent.below >= 0.5);
    // Back parts carry BACK and side -1.
    for i in 0..a.table.part_item.len() {
        let r = &a.table.parts[i * 8..i * 8 + 8];
        let back = (r[6] as u32) & part_flag::BACK as u32 != 0;
        assert_eq!(back, r[5] < 0.0);
    }
    // Meta serialises with the interface's names.
    let j = serde_json::to_value(&a.meta).unwrap();
    for k in [
        "version", "counts", "lod", "extent", "meshes", "batches", "palette", "families", "buildMs",
    ] {
        assert!(j.get(k).is_some(), "meta.{k}");
    }
    assert!(j["counts"].get("drawnTriangles").is_some());
    assert!(j["meshes"][0].get("firstVertex").is_some());
}

#[test]
fn input_arrays_round_trip_and_refusals() {
    let inp = fixtures_input(2);
    let a = inp.to_arrays();
    assert_eq!(a.version, PARTS3D_VERSION);
    assert_eq!(a.in_parts.len(), inp.parts.len() * 14);
    let back = PartsInput::from_arrays(&a).unwrap();
    assert_eq!(back.parts.len(), inp.parts.len());
    assert_eq!(back.pads.len(), inp.pads.len());
    for (p, q) in inp.parts.iter().zip(&back.parts) {
        assert_eq!(p.item, q.item);
        assert_eq!(p.lib_id, q.lib_id);
        assert_eq!(p.reference, q.reference);
        assert_eq!(p.side, q.side);
        assert_eq!(p.fab.is_some(), q.fab.is_some());
        assert!((p.at[0] - q.at[0]).abs() < 1e-4);
    }
    // The same scene from the arrays (to f32).
    let s1 = PartsScene::build(&inp, &BuildOptions::default()).arrays();
    let s2 = PartsScene::build(&back, &BuildOptions::default()).arrays();
    assert_eq!(s1.inst.instance_item.len(), s2.inst.instance_item.len());
    assert_eq!(s1.table.part_family, s2.table.part_family);
    // Meta JSON round trip.
    let m = a.meta_json();
    let mut b = metaclaw_kicad_parts3d::InputArrays::with_meta(&m).unwrap();
    b.in_parts = a.in_parts.clone();
    b.in_part_u = a.in_part_u.clone();
    b.in_pads = a.in_pads.clone();
    b.in_pad_u8 = a.in_pad_u8.clone();
    assert_eq!((b.version, &b.strings), (a.version, &a.strings));
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&b.in_parts), bits(&a.in_parts), "NaN markers kept");
    // Refusals, never panics.
    let bad = |f: &dyn Fn(&mut metaclaw_kicad_parts3d::InputArrays)| {
        let mut c = a.clone();
        f(&mut c);
        PartsInput::from_arrays(&c).unwrap_err()
    };
    println!("{}", bad(&|c| c.version = 2));
    println!(
        "{}",
        bad(&|c| {
            c.in_parts.pop();
        })
    );
    println!("{}", bad(&|c| c.in_part_u[1] = 1_000_000));
    println!("{}", bad(&|c| c.in_part_u[2] = u32::MAX));
    println!("{}", bad(&|c| c.in_pads[0] = f32::NAN));
    println!("{}", bad(&|c| c.in_parts[0] = f32::INFINITY));
    println!("{}", bad(&|c| c.in_parts[6] = f32::INFINITY));
    println!("{}", bad(&|c| c.in_pad_u8[0] = 9));
    println!(
        "{}",
        bad(&|c| {
            c.strings.pop();
        })
    );
    assert!(metaclaw_kicad_parts3d::InputArrays::with_meta("{").is_err());
    assert!(
        metaclaw_kicad_parts3d::InputArrays::with_meta(r#"{"version":1,"strings":[[1]]}"#).is_err()
    );
}

/// A small deterministic generator (no dependency).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn f(&mut self) -> f64 {
        (self.next() % 10_000) as f64 / 10_000.0
    }
}

/// A flip as KiCad writes it: the local frame mirrored in y, the side and surfaces swapped.
fn flip(inp: &mut PartsInput, i: usize) {
    let p = &mut inp.parts[i];
    p.side = -p.side;
    std::mem::swap(&mut p.z_base, &mut p.z_far);
    let m = |b: Option<[f64; 4]>| b.map(|b| [b[0], -b[3], b[2], -b[1]]);
    p.fab = m(p.fab);
    p.courtyard = m(p.courtyard);
    let r = p.pads.clone();
    for q in &mut inp.pads[r.start as usize..r.end as usize] {
        q.at[1] = -q.at[1];
        q.angle = (360.0 - q.angle) % 360.0;
        q.layers = ((q.layers & 1) << 1) | ((q.layers & 2) >> 1) | (q.layers & 4);
    }
}

#[test]
fn update_equals_rebuild_after_random_edits() {
    let base = fixtures_input(3);
    let mut rng = Lcg(0x5eed_7ad5);
    let mut cur = base.clone();
    let mut removed: Vec<metaclaw_kicad_parts3d::PartIn> = Vec::new();
    let mut scene = PartsScene::build(&cur, &BuildOptions::default());
    let mut page = scene.arrays();
    let mut kinds = std::collections::BTreeMap::new();
    for step in 0..300 {
        let op = rng.below(5);
        let n = cur.parts.len();
        let mut expect = None;
        match op {
            0 if n > 0 => {
                let i = rng.below(n);
                cur.parts[i].at[0] += rng.f() * 3.0 - 1.5;
                cur.parts[i].at[1] += rng.f() * 3.0 - 1.5;
                expect = Some("placement");
            }
            1 if n > 0 => {
                let i = rng.below(n);
                cur.parts[i].rotation =
                    (cur.parts[i].rotation + 90.0 * (1 + rng.below(3)) as f64) % 360.0;
                expect = Some("placement");
            }
            2 if n > 0 => {
                let i = rng.below(n);
                flip(&mut cur, i);
            }
            3 if n > 1 => {
                let i = rng.below(n);
                removed.push(cur.parts.remove(i));
                expect = Some("placement");
            }
            _ => {
                if let Some(p) = removed.pop() {
                    cur.parts.push(p);
                    expect = Some("placement");
                }
            }
        }
        let d = scene.update(&cur);
        *kinds.entry(d.meta.kind).or_insert(0) += 1;
        if let Some(e) = expect {
            assert_eq!(d.meta.kind, e, "step {step} op {op}");
        }
        page = apply_delta(&page, &d);
        if d.meta.kind != "batches" {
            assert!(
                d.inst.instance_item.is_empty(),
                "no instance array without batches"
            );
        }
        let fresh = PartsScene::build(&cur, &BuildOptions::default()).arrays();
        assert_same(
            &format!("step {step} op {op}"),
            &live_view(&page),
            &live_view(&fresh),
        );
        assert_same(
            &format!("step {step} (scene)"),
            &live_view(&scene.arrays()),
            &live_view(&fresh),
        );
    }
    println!("300 random edits, update = rebuild after each; delta kinds {kinds:?}");
    // Nothing changed: none.
    assert_eq!(scene.update(&cur).meta.kind, "none");
}

#[test]
fn undo_of_a_delete_gets_the_old_index_back() {
    let inp = fixtures_input(1);
    let mut s = PartsScene::build(&inp, &BuildOptions::default());
    let item = inp.parts[4].item;
    let idx = s.part_of(item).unwrap();
    let mut gone = inp.clone();
    gone.parts.remove(4);
    let d = s.update(&gone);
    assert_eq!(d.meta.kind, "placement");
    let r = &d.table.parts[idx as usize * 8..idx as usize * 8 + 8];
    assert_ne!((r[6] as u32) & part_flag::DELETED as u32, 0);
    let d = s.update(&inp);
    assert_eq!(d.meta.kind, "placement");
    assert_eq!(s.part_of(item), Some(idx));
    let r = &d.table.parts[idx as usize * 8..idx as usize * 8 + 8];
    assert_eq!((r[6] as u32) & part_flag::DELETED as u32, 0);
    // A flip regenerates instances: batches.
    let mut f = inp.clone();
    flip(&mut f, 4);
    assert_eq!(s.update(&f).meta.kind, "batches");
    // A new item whose family draws nothing: placement.
    let mut add = f.clone();
    let mut hole = add.parts.last().unwrap().clone();
    hole.item = 9999;
    hole.lib_id = "MountingHole:MountingHole_3.2mm".into();
    add.parts.push(hole);
    assert_eq!(s.update(&add).meta.kind, "placement");
}
