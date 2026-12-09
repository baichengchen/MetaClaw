use metaclaw_rfdesign::flexible_surface::{self as s, C};
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn run(v: Value) -> Result<Value, Box<dyn std::error::Error>> {
    let triangles: Vec<s::Triangle> = serde_json::from_value(v["triangles"].clone())?;
    let (areas, normals) = s::quadrature::triangle_geometry(&triangles)?;
    let n = triangles.len();
    let signs: Vec<[f64; 3]> = serde_json::from_value(v["signs"].clone())?;
    if signs.len() != n {
        return Err("sign dimensions".into());
    }
    let mut b = s::basis::Basis {
        vertices_m: triangles.iter().flatten().copied().collect(),
        triangles: (0..n).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
        triangle_vertices_m: triangles,
        areas_m2: areas,
        normals,
        triangle_basis: vec![[0, 1, 2]; n],
        triangle_signs: signs,
        basis_triangles: vec![],
        basis_edges: vec![],
    };
    let mut cache = s::pair_cache::Cache::new(4096 * 64);
    let mut replies = Vec::new();
    for transformed in [false, true] {
        if transformed {
            for t in &mut b.triangle_vertices_m {
                for p in t {
                    *p = [-p[1] + 0.1, p[0] - 0.2, p[2] + 0.3];
                }
            }
            for n in &mut b.normals {
                *n = [-n[1], n[0], n[2]];
            }
        }
        let raw = cache.evaluate(
            &b,
            0,
            &(1..n).collect::<Vec<_>>(),
            s::pair_cache::Signature {
                frequency_hz: 2.4e9,
                epsilon_r: C(1., 0.),
                order: 4,
                policy: "fixed_reference:static_extraction_direct_far_64diam_v2".into(),
            },
            false,
            &mut s::operator::local,
            &|| false,
        )?;
        replies.push(json!({"electric":raw.electric,"magnetic":raw.magnetic,"curl":raw.curl,"diagnostics":cache.diagnostics()}));
    }
    Ok(json!(replies))
}
fn main() {
    for line in io::stdin().lock().lines() {
        let r = line
            .map_err(|e| e.to_string())
            .and_then(|v| serde_json::from_str(&v).map_err(|e| e.to_string()))
            .and_then(|v| run(v).map_err(|e| e.to_string()));
        println!(
            "{}",
            match r {
                Ok(v) => json!({"ok":true,"value":v}),
                Err(e) => json!({"ok":false,"error":e}),
            }
        );
    }
}
