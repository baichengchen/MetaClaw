//! Small physical tee shared by H2 contract and discrete-operator tests.
//! The scaled variant shortens the native test trajectory without claiming
//! that its deliberately short observation window is converged.
use serde_json::{Value, json};

pub fn tee(scale: f64) -> Value {
    let points = [
        [-2., -0.5],
        [2., -0.5],
        [2., 0.5],
        [0.5, 0.5],
        [0.5, 2.],
        [-0.5, 2.],
        [-0.5, 0.5],
        [-2., 0.5],
    ]
    .map(|p| p.map(|v| v * scale));
    let ground = [[-3., -1.5], [3., -1.5], [3., 3.], [-3., 3.]].map(|p| p.map(|v| v * scale));
    let ports: Vec<_> = [[-1.5, 0.], [1.5, 0.], [0., 1.5]]
        .into_iter()
        .enumerate()
        .map(|(i, at)| {
            json!({
                "id":format!("P{}",i+1),"polygon_id":"tee","kind":"pad",
                "at_mm":at.map(|v|v*scale),"width_mm":scale,
                "axis":if i==2 {"y"} else {"x"},"reference_ohms":50.
            })
        })
        .collect();
    json!({"schema":"metahz.layout-em-input/2","project_id":"h2_tee",
        "project_revision":0,"conductor_model":"pec",
        "polygons":[{"id":"tee","layer":"signal","points_mm":points,"holes_mm":[]},
            {"id":"ground","layer":"ground","points_mm":ground,"holes_mm":[]}],
        "vias":[],"substrate":{"epsilon_r":2.2,"loss_tangent":0.,
            "thickness_mm":0.5*scale,"bounds_mm":[-3.*scale,3.*scale,-1.5*scale,3.*scale]},
        "ports":ports,"frequencies_hz":[0.5e9,0.75e9,1e9],
        "settings":{"max_cell_mm":0.25*scale,"duration_ns":0.1,
            "air_padding_mm":0.5*scale,"pml_cells":4,"cpu_threads":1,
            "max_wall_s":120.,"memory_limit_mb":1024,"parallel_runs":1}})
}

pub fn stack(scale: f64) -> Value {
    let mut source = tee(scale);
    source["schema"] = json!("metahz.layout-em-input/4");
    source["bounds_mm"] = source["substrate"]["bounds_mm"].clone();
    source["stackup"] = json!([{"kind":"copper","id":"G"},
        {"kind":"dielectric","thickness_mm":0.5*scale,"epsilon_r":2.2,"loss_tangent":0.},
        {"kind":"copper","id":"T"}]);
    source["barrels"] = json!([]);
    source.as_object_mut().unwrap().remove("substrate");
    source.as_object_mut().unwrap().remove("vias");
    for p in source["polygons"].as_array_mut().unwrap() {
        p["layer_id"] = json!(if p["layer"] == "ground" { "G" } else { "T" });
        p.as_object_mut().unwrap().remove("layer");
    }
    for p in source["ports"].as_array_mut().unwrap() {
        p["layer_id"] = json!("T");
        p["reference_layer_id"] = json!("G");
    }
    source
}

pub fn frequencies(source: &Value) -> Vec<f64> {
    source["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}
