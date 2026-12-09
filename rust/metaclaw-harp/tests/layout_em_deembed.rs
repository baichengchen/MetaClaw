//! CIR-004: the optional `deembed` block through the real CPU solve of a small board.
//! The board is deliberately coarse and short, so nothing here is a convergence or physical claim;
//! the test binds the request, the unchanged gap-port result and the reference-plane result.
use metaclaw_harp::layout_em::{self, deembed};
use serde_json::{Value, json};

fn small_board() -> Value {
    json!({"schema":"metahz.layout-em-input/2","project_id":"deembed_native","project_revision":0,
        "conductor_model":"pec",
        "polygons":[
            {"id":"line","layer":"signal","holes_mm":[],
                "points_mm":[[0.,-10.],[80.,-10.],[80.,10.],[0.,10.]]},
            {"id":"ground","layer":"ground","holes_mm":[],
                "points_mm":[[-5.,-20.],[85.,-20.],[85.,20.],[-5.,20.]]}],
        "vias":[],
        "substrate":{"epsilon_r":2.2,"loss_tangent":0.,"thickness_mm":10.,
            "bounds_mm":[-10.,90.,-30.,30.]},
        "ports":[
            {"id":"P1","polygon_id":"line","kind":"pad","at_mm":[10.,0.],"width_mm":20.,"axis":"x",
                "reference_ohms":50.},
            {"id":"P2","polygon_id":"line","kind":"pad","at_mm":[70.,0.],"width_mm":20.,"axis":"x",
                "reference_ohms":50.}],
        "frequencies_hz":[0.5e9],
        "settings":{"max_cell_mm":5.,"duration_ns":0.1,"air_padding_mm":10.,"pml_cells":4,
            "cpu_threads":1,"max_wall_s":120.,"memory_limit_mb":1024,"parallel_runs":1}})
}

fn request(loss_db_per_m: f64) -> Value {
    let line = json!({"z0_ohms":50.,"eps_eff":1.9,"loss_db_per_m":loss_db_per_m});
    json!({"schema":deembed::SCHEMA,"passivity_tolerance":0.01,"ports":[
        {"id":"P1","toward":"+x","shift_mm":10.,"feed_bounds_mm":[0.,80.,-10.,10.],"line":line},
        {"id":"P2","toward":"-x","shift_mm":10.,"feed_bounds_mm":[0.,80.,-10.,10.],"line":line}]})
}

fn assert_bits_equal(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => {
            assert_eq!(a.as_f64().unwrap().to_bits(), b.as_f64().unwrap().to_bits());
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (a, b) in a.iter().zip(b) {
                assert_bits_equal(a, b);
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
            for (key, a) in a {
                assert_bits_equal(a, &b[key]);
            }
        }
        _ => assert_eq!(a, b),
    }
}

fn matrices(value: &Value) -> Vec<deembed::Matrix> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            m.as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|z| {
                            deembed::C64::new(z["re"].as_f64().unwrap(), z["im"].as_f64().unwrap())
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn solved_board_keeps_its_gap_port_result_and_gains_the_reference_plane_block() {
    let source = small_board();
    let plain = layout_em::run(&source, &|| false, &mut |_, _| {}).unwrap();
    assert!(plain.get("deembed").is_none());
    let limitations = plain["limitations"].as_array().unwrap().len();

    let mut with = source.clone();
    with["deembed"] = request(0.);
    let moved = layout_em::run(&with, &|| false, &mut |_, _| {}).unwrap();

    // Everything solved at the gap ports is the same, bit for bit; only the source input, the
    // elapsed time, the new block and its limitation line differ.
    let keys = |dataset: &Value| {
        dataset
            .as_object()
            .unwrap()
            .keys()
            .filter(|key| *key != "deembed")
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&plain), keys(&moved));
    for key in keys(&plain) {
        match key.as_str() {
            "source_input" => assert_eq!(moved[&key], with),
            "elapsed_seconds" | "native_records" | "resources" => {}
            "limitations" => {
                let lines = moved[&key].as_array().unwrap();
                assert_eq!(lines.len(), limitations + 1);
                assert_eq!(lines[..limitations], plain[&key].as_array().unwrap()[..]);
                assert!(lines[limitations].as_str().unwrap().contains("feed lines"));
            }
            _ => assert_bits_equal(&plain[&key], &moved[&key]),
        }
    }

    let block = &moved["deembed"];
    assert_eq!(block["schema"], deembed::SCHEMA);
    assert_eq!(block["raw_s"], "s");
    assert_eq!(block["reference_planes"][0]["position_mm"], json!([20., 0.]));
    assert_eq!(block["reference_planes"][1]["position_mm"], json!([60., 0.]));
    let raw = matrices(&moved["s"]);
    let sigma = deembed::largest_singular_value(&raw[0]);
    // The coarse result is passive (largest singular value about 0.026), so the block applies.
    // A lossless matched feed changes phases only; embedding the block again gives `s`.
    assert!(sigma < 1.);
    assert_eq!(block["status"], "applied", "{}", block["error"]);
    let ports = [("P1", [10., 0.], deembed::Toward::PlusX), ("P2", [70., 0.], deembed::Toward::MinusX)]
        .map(|(id, position_mm, toward)| deembed::LayoutPort {
            id: id.into(),
            position_mm,
            toward,
            feed_bounds_mm: [0., 80., -10., 10.],
            shift_mm: 10.,
            line: deembed::FeedLine { z0_ohms: 50., eps_eff: 1.9, loss_db_per_m: 0. },
            reference_ohms: 50.,
        });
    let planes = deembed::reference_planes(&ports).unwrap();
    let again = deembed::embed(&planes, &[0.5e9], &matrices(&block["s"])).unwrap();
    for (a, b) in again[0].iter().flatten().zip(raw[0].iter().flatten()) {
        assert!((*a - *b).abs() < 1e-12);
    }
    for (a, b) in matrices(&block["s"])[0].iter().flatten().zip(raw[0].iter().flatten()) {
        assert!((a.abs() - b.abs()).abs() < 1e-12);
    }
    assert_eq!(block["passivity"]["passed"], true);
    assert!((block["max_singular_value"][0].as_f64().unwrap() - sigma).abs() < 1e-12);

    // Reevaluation keeps the block.
    let stored = json!({"schema":"metaclaw.layout-em-result/1","status":"completed","dataset":moved});
    let reevaluated = layout_em::reevaluate_result(&stored).unwrap();
    assert_eq!(reevaluated["dataset"]["deembed"], stored["dataset"]["deembed"]);
}

#[test]
fn bad_reference_plane_stops_the_run_before_propagation() {
    let mut source = small_board();
    source["deembed"] = request(0.);
    source["deembed"]["ports"][0]["shift_mm"] = json!(75.);
    let mut progress = 0;
    let error = layout_em::run(&source, &|| false, &mut |_, _| progress += 1).unwrap_err();
    assert!(error.contains("leaves the feed trace"), "{error}");
    assert_eq!(progress, 0);
    source["deembed"]["ports"][0]["shift_mm"] = json!(10.);
    source["deembed"]["ports"][0]["feed_bounds_mm"] = json!([0., 80., -10., 12.]);
    let error = layout_em::run(&source, &|| false, &mut |_, _| progress += 1).unwrap_err();
    assert!(error.contains("signal polygon metal"), "{error}");
    assert_eq!(progress, 0);
}
