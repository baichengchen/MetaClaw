//! Bounded one-scene CPU compiler parity tool; no propagation or native solver.
use metaclaw_harp::{
    physical::{
        CpmlSettings, Material, PhysicalMesh, PhysicalObserver, PhysicalPort, Solid, cpml_profiles,
    },
    prepare::{PackedCpml, conduction_coefficients, copper_coefficients, gaussian_source},
};
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

fn nums(x: &Value) -> Vec<f64> {
    x.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}
fn bounds(x: &Value) -> [f64; 6] {
    nums(x).try_into().expect("six bounds")
}
fn compare(
    out: &mut serde_json::Map<String, Value>,
    root: &Path,
    name: &str,
    actual: impl Iterator<Item = f64>,
    f32: bool,
) {
    let raw = fs::read(root.join(format!("{name}.bin"))).expect("oracle array");
    let expected: Vec<f64> = if f32 {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect()
    } else {
        raw.as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect()
    };
    let actual: Vec<_> = actual.collect();
    assert_eq!(actual.len(), expected.len(), "{name}");
    let (mut different, mut absolute, mut relative, mut worst) = (0usize, 0f64, 0f64, 0usize);
    for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
        assert!(a.is_finite() && b.is_finite());
        if a != b {
            different += 1;
        }
        absolute = absolute.max((a - b).abs());
        let r = (a - b).abs() / b.abs().max(1e-300);
        if r > relative {
            relative = r;
            worst = i;
        }
    }
    out.insert(name.into(),json!({"entries":actual.len(),"different_entries":different,"max_absolute":absolute,"max_relative":relative,"worst_index":worst}));
}
fn integers(
    out: &mut serde_json::Map<String, Value>,
    root: &Path,
    name: &str,
    values: impl Iterator<Item = usize>,
    bytes: usize,
) {
    let raw = fs::read(root.join(format!("{name}.bin"))).unwrap();
    let expected: Vec<usize> = raw
        .chunks_exact(bytes)
        .map(|b| match bytes {
            1 => b[0] as usize,
            8 => i64::from_le_bytes(b.try_into().unwrap()) as usize,
            _ => panic!("dtype"),
        })
        .collect();
    let actual: Vec<_> = values.collect();
    assert_eq!(actual.len(), expected.len(), "{name}");
    out.insert(name.into(),json!({"entries":actual.len(),"different_entries":actual.iter().zip(expected).filter(|(a,b)|**a!=*b).count()}));
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "model.json output.json");
    let model_path = Path::new(&args[1]);
    let root = model_path.parent().unwrap();
    let output = Path::new(&args[2]);
    assert!(!output.exists(), "new receipt required");
    let v: Value = serde_json::from_slice(&fs::read(model_path).unwrap()).unwrap();
    let scene = &v["scene"];
    let t = Instant::now();
    let mut phases = serde_json::Map::new();
    let materials: Vec<Material> = scene["materials"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            let diag = |k: &str| {
                if m[k].is_number() {
                    [m[k].as_f64().unwrap(); 3]
                } else {
                    nums(&m[format!("{k}_diagonal")]).try_into().unwrap()
                }
            };
            Material {
                id: m["id"].as_str().unwrap().into(),
                epsilon_r: diag("epsilon_r"),
                mu_r: diag("mu_r"),
                sigma_s_m: m["loss"]["sigma_s_m"].as_f64().unwrap(),
            }
        })
        .collect();
    let boxes = |key: &str| {
        scene[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Solid {
                id: s["id"].as_str().unwrap().into(),
                material: materials
                    .iter()
                    .position(|m| m.id == s["material_id"].as_str().unwrap())
                    .unwrap(),
                bounds: bounds(&s["bounds_m"]),
            })
            .collect::<Vec<_>>()
    };
    let dielectrics = boxes("dielectrics");
    let conductors = boxes("conductors");
    let axes = core::array::from_fn(|a| nums(&scene["mesh"]["axes_m"][["x", "y", "z"][a]]));
    let mut mesh =
        PhysicalMesh::compile(axes, &materials, &dielectrics, &conductors).expect("physical mesh");
    phases.insert("mesh_seconds".into(), json!(t.elapsed().as_secs_f64()));
    let t2 = Instant::now();
    let skin = mesh
        .install_copper_surface(&materials, &conductors)
        .expect("copper geometry");
    phases.insert("copper_seconds".into(), json!(t2.elapsed().as_secs_f64()));
    let t3 = Instant::now();
    let dt = v["dt"].as_f64().unwrap();
    let steps = v["steps"].as_u64().unwrap() as usize;
    let (mut ca, mut cb) = conduction_coefficients(dt, &mesh.loss).unwrap();
    let cu = copper_coefficients(
        dt,
        &nums(&v["constitutive"]["poles_per_s"]),
        &nums(&v["constitutive"]["residues_siemens_per_s"]),
        &skin.area_over_mass,
        &skin
            .indices
            .iter()
            .map(|&i| mesh.loss[i])
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for (m, &i) in skin.indices.iter().enumerate() {
        ca[i] = cu.ca[m];
        cb[i] = cu.cb[m];
    }
    let port_value = &scene["ports"][0];
    let port_bounds = bounds(&port_value["sheet_bounds_m"]);
    let line = core::array::from_fn(|a| {
        nums(&port_value["integration_line_m"][a])
            .try_into()
            .unwrap()
    });
    let port =
        PhysicalPort::compile(&mesh, &skin, port_bounds, line, &cb, &ca, dt, true).expect("port");
    let p = &v["cpml_parameters"];
    let layers: [[usize; 2]; 3] = core::array::from_fn(|a| {
        core::array::from_fn(|s| v["face_cpml_layers"][a][s].as_u64().unwrap() as usize)
    });
    let profiles = cpml_profiles(
        &mesh,
        dt,
        layers,
        CpmlSettings {
            reflection: p["reflection"].as_f64().unwrap(),
            kappa: p["kappa"].as_f64().unwrap(),
            alpha_rate: p["alpha_rate"].as_f64().unwrap(),
            grading_order: p["grading_order"].as_f64().unwrap(),
        },
    )
    .unwrap();
    let profiles32: Vec<_> = profiles.iter().map(|&x| x as f32).collect();
    let packed = PackedCpml::new(&mesh.layout, &profiles32).unwrap();
    phases.insert(
        "coefficients_port_seconds".into(),
        json!(t3.elapsed().as_secs_f64()),
    );
    let t4 = Instant::now();
    let points: Vec<[f64; 3]> = v["field_request"]["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| nums(&p["position_m"]).try_into().unwrap())
        .collect();
    let components: Vec<_> = v["field_request"]["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
                .iter()
                .position(|s| *s == n.as_str().unwrap())
                .unwrap()
        })
        .collect();
    let observer = PhysicalObserver::compile(
        &mesh,
        &points,
        &components,
        &materials,
        &dielectrics,
        &conductors,
        &[port_bounds],
        &port.indices,
        layers,
        &profiles,
    )
    .expect("observer");
    phases.insert("observer_seconds".into(), json!(t4.elapsed().as_secs_f64()));
    let mut comparisons = serde_json::Map::new();
    for (name, values) in [
        ("mesh_mass", &mesh.mass),
        ("mesh_sh", &mesh.sh),
        ("mesh_ie", &mesh.ie),
        ("mesh_loss", &mesh.loss),
        ("mesh_dielectric_loss", &mesh.dielectric_loss),
        ("mesh_copper_loss", &mesh.copper_loss),
        ("skin_areas", &skin.areas),
        ("skin_area_over_mass", &skin.area_over_mass),
        ("profiles_f64", &profiles),
        ("skin_alpha", &cu.alpha),
        ("skin_beta", &cu.beta),
        ("skin_coupling", &cu.coupling),
        ("port_mode_u", &port.u),
        ("obs_coefficients", &observer.coefficients),
    ] {
        compare(&mut comparisons, root, name, values.iter().copied(), false);
    }
    for (name, values) in [("sh", &mesh.sh), ("ie", &mesh.ie), ("widths", &mesh.widths)] {
        compare(
            &mut comparisons,
            root,
            name,
            values.iter().map(|&x| f64::from(x as f32)),
            true,
        );
    }
    for (name, values) in [
        ("ca", &ca),
        ("cb", &cb),
        ("profiles", &profiles32),
        ("g", &port.g),
    ] {
        compare(
            &mut comparisons,
            root,
            name,
            values.iter().copied().map(f64::from),
            true,
        );
    }
    for (name, values) in [
        ("indices", &port.indices),
        ("port_zero_indices", &port.zero_indices),
        ("skin_indices", &skin.indices),
        ("obs_offsets", &observer.offsets),
        ("obs_indices", &observer.indices),
    ] {
        integers(&mut comparisons, root, name, values.iter().copied(), 8);
    }
    integers(
        &mut comparisons,
        root,
        "pec",
        mesh.pec.iter().map(|&x| x as usize),
        1,
    );
    integers(
        &mut comparisons,
        root,
        "h_excluded",
        mesh.h_excluded.iter().map(|&x| x as usize),
        1,
    );
    let s = &v["source"];
    let pulse = gaussian_source(
        steps,
        dt,
        s["amplitude"].as_f64().unwrap(),
        s["frequency_hz"].as_f64().unwrap(),
        s["width_hz"].as_f64().unwrap(),
        s["phase"].as_f64().unwrap(),
    )
    .unwrap();
    compare(&mut comparisons, root, "pulse", pulse.into_iter(), false);
    let prior: Value =
        serde_json::from_slice(&fs::read(root.join("prepared.json")).unwrap()).unwrap();
    let result = json!({"schema":"metaclaw.harp.rust-preparation-comparison/1","case":model_path,"scope":"Rust physical mesh/copper/port/CPML/observer preparation only; no solve and no continuum admission","comparisons":comparisons,"port_metric":port.metric,"original_port_metric":prior["port_metric"],"packed_lengths":[packed.electric_len,packed.magnetic_len],"phase_costs":phases,"total_seconds_including_comparison_io":t.elapsed().as_secs_f64()});
    fs::write(
        output,
        serde_json::to_string_pretty(&result).unwrap() + "\n",
    )
    .unwrap();
    println!("{}", output.display());
}
