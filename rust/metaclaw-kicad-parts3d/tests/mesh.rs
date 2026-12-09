//! Catalogue validity (DESIGN.md 7.2): every unit mesh closed (each edge in exactly two triangles, in
//! opposite directions, vertices welded by position), outward (positive signed volume; for convex meshes
//! every face normal points away from the centre), no zero-area triangle, unit normals, indices in range,
//! material classes known, the triangle counts of DESIGN.md 4.1.

use std::collections::HashMap;

use metaclaw_kicad_parts3d::catalogue;
use metaclaw_kicad_parts3d::material::CLASS_COUNT;
use metaclaw_kicad_parts3d::mesh::id;

type V = [f64; 3];

fn v(p: [f32; 3]) -> V {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn twelve_meshes_in_version_order() {
    let names: Vec<&str> = catalogue().iter().map(|m| m.name).collect();
    assert_eq!(
        names,
        [
            "box", "molded", "chip15", "chip22", "chip30", "roundbox", "cyl16", "cyl8", "ball",
            "gull", "dome", "disc"
        ]
    );
    assert_eq!(catalogue().len(), id::COUNT);
}

#[test]
fn triangle_counts_of_the_design() {
    let want = [12, 20, 28, 28, 28, 76, 60, 28, 48, 28, 46, 44];
    for (m, w) in catalogue().iter().zip(want) {
        assert_eq!(m.indices.len(), w, "{}", m.name);
    }
    let (nv, nt): (usize, usize) = catalogue().iter().fold((0, 0), |a, m| {
        (a.0 + m.positions.len(), a.1 + m.indices.len())
    });
    println!("catalogue: {nv} vertices, {nt} triangles");
}

#[test]
fn every_mesh_is_closed_outward_and_clean() {
    for m in catalogue() {
        let n = m.positions.len();
        assert_eq!(m.normals.len(), n, "{}", m.name);
        assert_eq!(m.material.len(), n, "{}", m.name);
        // Weld by position.
        let key = |p: [f32; 3]| {
            (
                (p[0] as f64 * 1e5).round() as i64,
                (p[1] as f64 * 1e5).round() as i64,
                (p[2] as f64 * 1e5).round() as i64,
            )
        };
        let mut weld: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let ids: Vec<usize> = m
            .positions
            .iter()
            .map(|&p| {
                let k = key(p);
                let l = weld.len();
                *weld.entry(k).or_insert(l)
            })
            .collect();
        let mut edges: HashMap<(usize, usize), i32> = HashMap::new();
        let mut volume = 0.0;
        let centre = {
            let s = m.positions.iter().fold([0.0; 3], |a, &p| {
                let q = v(p);
                [a[0] + q[0], a[1] + q[1], a[2] + q[2]]
            });
            [s[0] / n as f64, s[1] / n as f64, s[2] / n as f64]
        };
        for t in &m.indices {
            for &i in t {
                assert!((i as usize) < n, "{}: index {i} of {n}", m.name);
            }
            let (a, b, c) = (
                v(m.positions[t[0] as usize]),
                v(m.positions[t[1] as usize]),
                v(m.positions[t[2] as usize]),
            );
            let nrm = cross(sub(b, a), sub(c, a));
            let area = dot(nrm, nrm).sqrt() / 2.0;
            assert!(area > 1e-9, "{}: zero-area triangle {t:?}", m.name);
            volume += dot(a, cross(b, c)) / 6.0;
            if m.convex {
                let mid = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                assert!(
                    dot(nrm, sub(mid, centre)) > 0.0,
                    "{}: inward face {t:?}",
                    m.name
                );
            }
            let w = [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]];
            for k in 0..3 {
                *edges.entry((w[k], w[(k + 1) % 3])).or_default() += 1;
            }
        }
        for (&(a, b), &c) in &edges {
            assert_eq!(c, 1, "{}: edge {a}->{b} used {c} times", m.name);
            assert_eq!(
                edges.get(&(b, a)).copied().unwrap_or(0),
                1,
                "{}: edge {a}->{b} has no opposite",
                m.name
            );
        }
        assert!(volume > 0.0, "{}: signed volume {volume}", m.name);
        for nr in &m.normals {
            let l = dot(v(*nr), v(*nr)).sqrt();
            assert!((l - 1.0).abs() < 1e-5, "{}: normal length {l}", m.name);
        }
        for &c in &m.material {
            assert!((c as usize) < CLASS_COUNT, "{}: class {c}", m.name);
        }
        for p in &m.positions {
            assert!(p.iter().all(|x| x.is_finite()));
            assert!(
                p[2] >= -1e-6 && p[2] <= 1.0 + 1e-6,
                "{}: z {}",
                m.name,
                p[2]
            );
        }
        println!(
            "{:9} {:4} vertices {:3} triangles, volume {:.4}, closed, outward",
            m.name,
            n,
            m.indices.len(),
            volume
        );
    }
}
