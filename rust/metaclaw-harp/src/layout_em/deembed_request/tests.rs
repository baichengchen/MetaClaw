use super::*;

/// A straight 4 mm line on layout input /1 with a gap port at each end.
fn legacy() -> Value {
    json!({"schema":INPUT_SCHEMA,"project_id":"deembed_fixture","project_revision":0,
        "conductor_model":"pec",
        "polygons":[{"id":"line","points_mm":[[0.,-0.5],[4.,-0.5],[4.,0.5],[0.,0.5]]}],
        "substrate":{"epsilon_r":2.2,"loss_tangent":0.,"thickness_mm":0.5,
            "bounds_mm":[-0.5,4.5,-1.5,1.5]},
        "ports":[
            {"id":"P1","polygon_id":"line","at_mm":[0.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.},
            {"id":"P2","polygon_id":"line","at_mm":[4.,0.],"width_mm":1.,"axis":"x","reference_ohms":50.}],
        "frequencies_hz":[8e9,10e9,12e9],
        "settings":{"max_cell_mm":0.25,"duration_ns":3.,"air_padding_mm":2.,"pml_cells":6,
            "cpu_threads":4,"max_wall_s":120.,"memory_limit_mb":1024}})
}

/// The same line on board input /2 with pad ports and a ground polygon.
fn board() -> Value {
    let mut source = legacy();
    source["schema"] = json!(BOARD_INPUT_SCHEMA);
    source["polygons"][0]["layer"] = json!("signal");
    source["polygons"][0]["holes_mm"] = json!([]);
    source["polygons"].as_array_mut().unwrap().push(json!({
        "id":"ground","layer":"ground","holes_mm":[],
        "points_mm":[[-0.25,-1.],[4.25,-1.],[4.25,1.],[-0.25,1.]]}));
    source["vias"] = json!([]);
    for (port, x) in source["ports"].as_array_mut().unwrap().iter_mut().zip([0.5, 3.5]) {
        port["kind"] = json!("pad");
        port["at_mm"] = json!([x, 0.]);
    }
    source
}

/// A three-port tee on stack input /4; the third port runs along y.
fn stack() -> Value {
    json!({"schema":STACK_INPUT_SCHEMA,"project_id":"deembed_tee","project_revision":0,
        "conductor_model":"pec","bounds_mm":[-3.,3.,-1.5,3.],
        "polygons":[
            {"id":"tee","layer_id":"T","holes_mm":[],"points_mm":[[-2.,-0.5],[2.,-0.5],[2.,0.5],
                [0.5,0.5],[0.5,2.],[-0.5,2.],[-0.5,0.5],[-2.,0.5]]},
            {"id":"ground","layer_id":"G","holes_mm":[],
                "points_mm":[[-3.,-1.5],[3.,-1.5],[3.,3.],[-3.,3.]]}],
        "stackup":[{"kind":"copper","id":"G"},
            {"kind":"dielectric","thickness_mm":0.5,"epsilon_r":2.2,"loss_tangent":0.},
            {"kind":"copper","id":"T"}],
        "barrels":[],
        "ports":[
            {"id":"P1","polygon_id":"tee","kind":"pad","at_mm":[-1.5,0.],"width_mm":1.,"axis":"x",
                "reference_ohms":25.,"layer_id":"T","reference_layer_id":"G"},
            {"id":"P2","polygon_id":"tee","kind":"pad","at_mm":[1.5,0.],"width_mm":1.,"axis":"x",
                "reference_ohms":50.,"layer_id":"T","reference_layer_id":"G"},
            {"id":"P3","polygon_id":"tee","kind":"pad","at_mm":[0.,1.5],"width_mm":1.,"axis":"y",
                "reference_ohms":75.,"layer_id":"T","reference_layer_id":"G"}],
        "frequencies_hz":[0.5e9,0.75e9,1e9],
        "settings":{"max_cell_mm":0.25,"duration_ns":0.1,"air_padding_mm":0.5,"pml_cells":4,
            "cpu_threads":1,"max_wall_s":120.,"memory_limit_mb":1024,"parallel_runs":1}})
}

fn row(id: &str, toward: &str, shift_mm: f64, bounds: [f64; 4], line: [f64; 3]) -> Value {
    json!({"id":id,"toward":toward,"shift_mm":shift_mm,"feed_bounds_mm":bounds,
        "line":{"z0_ohms":line[0],"eps_eff":line[1],"loss_db_per_m":line[2]}})
}

const TRACE: [f64; 4] = [0., 4., -0.5, 0.5];
const LINE50: [f64; 3] = [50., 1.87, 0.];

/// Planes 1 mm and 1.5 mm in from the two line ends.
fn request(source: &Value) -> Value {
    let mut source = source.clone();
    source[KEY] = json!({"schema":deembed::SCHEMA,"ports":[
        row("P1", "+x", 1., TRACE, LINE50),
        row("P2", "-x", 1.5, TRACE, LINE50)]});
    source
}

fn stack_request() -> Value {
    let mut source = stack();
    source[KEY] = json!({"schema":deembed::SCHEMA,"passivity_tolerance":1e-6,"ports":[
        row("P1", "+x", 0.75, [-2., -0.5, -0.5, 0.5], [25., 1.9, 0.]),
        row("P2", "-x", 0.5, [0.5, 2., -0.5, 0.5], [50., 1.9, 12.]),
        row("P3", "-y", 0.25, [-0.5, 0.5, 0.5, 2.], [70., 1.8, 30.])]});
    source
}

fn refusal(source: &Value) -> String {
    match plan(source) {
        Ok(_) => panic!("a bad de-embedding request was admitted"),
        Err(error) => error,
    }
}

fn to_solver(s: &[Matrix]) -> Vec<Vec<Vec<Complex64>>> {
    s.iter()
        .map(|m| {
            m.iter()
                .map(|r| r.iter().map(|z| Complex64 { re: z.re, im: z.im }).collect())
                .collect()
        })
        .collect()
}

fn block_matrix(block: &Value) -> Vec<Matrix> {
    block["s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            m.as_array()
                .unwrap()
                .iter()
                .map(|r| {
                    r.as_array()
                        .unwrap()
                        .iter()
                        .map(|z| C64::new(z["re"].as_f64().unwrap(), z["im"].as_f64().unwrap()))
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn largest_difference(a: &[Matrix], b: &[Matrix]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| a.iter().flatten().zip(b.iter().flatten()))
        .map(|(a, b)| (*a - *b).abs())
        .fold(0., f64::max)
}

/// A reciprocal passive N-port device: `gain` times a symmetric unitary-bounded matrix.
fn device(n: usize, frequencies: &[f64]) -> Vec<Matrix> {
    frequencies
        .iter()
        .map(|f| {
            let phase = C64::new(0., -f * 1e-10).exp();
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let magnitude = if i == j { 0.2 } else { 0.6 / (n - 1) as f64 };
                            phase.scale(magnitude) * C64::new(0.8, 0.1 * (i + j) as f64)
                        })
                        .collect()
                })
                .collect()
        })
        .collect()
}

#[test]
fn request_without_the_block_has_no_plan_and_its_lowering_is_unchanged_by_the_block() {
    for (source, with, frequency) in [
        (legacy(), request(&legacy()), 10e9),
        (board(), request(&board()), 10e9),
        (stack(), stack_request(), 0.75e9),
    ] {
        assert!(plan(&source).unwrap().is_none());
        let plain = compile(&source, 1., &[frequency]).unwrap();
        let bound = compile(&with, 1., &[frequency]).unwrap();
        // The block is admitted and then ignored by the lowering: same native input and mesh.
        assert_eq!(
            serde_json::to_string(&plain.native).unwrap(),
            serde_json::to_string(&bound.native).unwrap()
        );
        assert_eq!(
            serde_json::to_string(&plain.mesh).unwrap(),
            serde_json::to_string(&bound.mesh).unwrap()
        );
        assert_eq!(plain.input, source);
        assert_eq!(bound.input, with);
    }
}

#[test]
fn schema_parse_binds_planes_to_the_drawn_ports() {
    let admitted = plan(&request(&board())).unwrap().unwrap();
    // Board default: the board passivity limit of 1.001.
    assert!((admitted.passivity_tolerance - 1e-3).abs() < 1e-15);
    assert_eq!(admitted.planes[0].position_mm, [1.5, 0.]);
    assert_eq!(admitted.planes[1].position_mm, [2., 0.]);
    assert!((admitted.planes[0].shift_m - 1e-3).abs() < 1e-18);
    assert!((admitted.planes[1].shift_m - 1.5e-3).abs() < 1e-18);
    let legacy_plan = plan(&request(&legacy())).unwrap().unwrap();
    assert!(legacy_plan.passivity_tolerance > 0. && legacy_plan.passivity_tolerance < 2e-10);
    assert_eq!(legacy_plan.planes[1].position_mm, [2.5, 0.]);
    let tee = plan(&stack_request()).unwrap().unwrap();
    assert_eq!(tee.passivity_tolerance, 1e-6);
    assert_eq!(tee.planes[2].position_mm, [0., 1.25]);
    assert_eq!(
        tee.planes.iter().map(|p| p.reference_ohms).collect::<Vec<_>>(),
        [25., 50., 75.]
    );
}

#[test]
fn two_port_parse_embed_deembed_recovers_the_device_and_keeps_the_raw_matrix() {
    let source = request(&legacy());
    let admitted = plan(&source).unwrap().unwrap();
    let frequencies = [8e9, 10e9, 12e9];
    let truth = device(2, &frequencies);
    let raw = to_solver(&deembed::embed(&admitted.planes, &frequencies, &truth).unwrap());
    let before = raw.clone();
    let block = admitted.apply(&frequencies, &raw);
    assert_eq!(raw, before);
    assert_eq!(block["schema"], deembed::SCHEMA);
    assert_eq!(block["status"], "applied");
    assert_eq!(block["raw_s"], "s");
    assert!(block.get("error").is_none());
    assert!(largest_difference(&block_matrix(&block), &truth) < 1e-12);
    // A lossless matched feed moves phase only: both planes see the same largest singular value.
    for (raw, moved) in block["max_singular_value_raw"]
        .as_array()
        .unwrap()
        .iter()
        .zip(block["max_singular_value"].as_array().unwrap())
    {
        assert!((raw.as_f64().unwrap() - moved.as_f64().unwrap()).abs() < 1e-12);
    }
    assert_eq!(block["passivity"]["passed"], true);
    assert!(block["passivity"]["max_singular_value"].as_f64().unwrap() <= 1.);
    assert_eq!(block["reference_planes"][0]["port"], "P1");
    assert_eq!(block["reference_planes"][0]["gap_position_mm"], json!([0., 0.]));
    assert_eq!(block["reference_planes"][0]["position_mm"], json!([1., 0.]));
    assert_eq!(block["reference_planes"][1]["toward"], "-x");
    assert_eq!(block["reference_planes"][1]["shift_mm"], 1.5);
    assert_eq!(block["reference_planes"][1]["line"]["eps_eff"], 1.87);
}

#[test]
fn three_port_stack_with_mismatched_lossy_feeds_round_trips() {
    let admitted = plan(&stack_request()).unwrap().unwrap();
    let frequencies = [0.5e9, 0.75e9, 1e9];
    let truth = device(3, &frequencies);
    let raw = to_solver(&deembed::embed(&admitted.planes, &frequencies, &truth).unwrap());
    let block = admitted.apply(&frequencies, &raw);
    assert_eq!(block["status"], "applied", "{}", block["error"]);
    let recovered = block_matrix(&block);
    assert!(largest_difference(&recovered, &truth) < 1e-10);
    // Reciprocity of the device survives the removal.
    for m in &recovered {
        for (i, row) in m.iter().enumerate() {
            for (j, value) in row.iter().enumerate().take(i) {
                assert!((*value - m[j][i]).abs() < 1e-10);
            }
        }
    }
    assert_eq!(block["passivity"]["limit"], 1. + 1e-6);
}

#[test]
fn removal_that_leaves_a_non_passive_matrix_is_refused_without_a_matrix() {
    // The layout is a lossless matched thru, but the request states a very lossy feed:
    // removing that loss would amplify.
    let mut source = request(&board());
    for port in source[KEY]["ports"].as_array_mut().unwrap() {
        port["line"]["loss_db_per_m"] = json!(2000.);
    }
    let admitted = plan(&source).unwrap().unwrap();
    let frequencies = [10e9];
    let thru = C64::new(0., -1.3).exp();
    let raw = to_solver(&[vec![vec![C64::ZERO, thru], vec![thru, C64::ZERO]]]);
    let block = admitted.apply(&frequencies, &raw);
    assert_eq!(block["status"], "refused");
    assert!(block["error"].as_str().unwrap().contains("non-passive"));
    assert!(block.get("s").is_none());
    assert!(block.get("passivity").is_none());
    assert_eq!(block["reference_planes"].as_array().unwrap().len(), 2);
}

#[test]
fn non_passive_solved_matrix_is_refused_and_the_tolerance_is_the_stated_one() {
    let frequencies = [10e9];
    let gain = |g: f64| to_solver(&[vec![vec![C64::ZERO, C64::real(g)], vec![C64::real(g), C64::ZERO]]]);
    let board_plan = plan(&request(&board())).unwrap().unwrap();
    // Inside the board tolerance of 1e-3, outside it, and outside the /1 tolerance.
    assert_eq!(board_plan.apply(&frequencies, &gain(1.0005))["status"], "applied");
    let refused = board_plan.apply(&frequencies, &gain(1.002));
    assert_eq!(refused["status"], "refused");
    assert!(refused["error"].as_str().unwrap().contains("not passive"));
    assert!(refused.get("s").is_none());
    let legacy_plan = plan(&request(&legacy())).unwrap().unwrap();
    assert_eq!(legacy_plan.apply(&frequencies, &gain(1.0005))["status"], "refused");
    let mut strict = request(&board());
    strict[KEY]["passivity_tolerance"] = json!(0.);
    let strict = plan(&strict).unwrap().unwrap();
    assert_eq!(strict.apply(&frequencies, &gain(1.0005))["status"], "refused");
    assert_eq!(strict.apply(&frequencies, &gain(0.999))["status"], "applied");
}

#[test]
fn wrong_matrix_shape_or_frequency_count_is_refused() {
    let admitted = plan(&request(&board())).unwrap().unwrap();
    let one = to_solver(&[vec![vec![C64::ZERO]]]);
    assert_eq!(admitted.apply(&[10e9], &one)["status"], "refused");
    let two = to_solver(&device(2, &[10e9]));
    assert_eq!(admitted.apply(&[10e9, 11e9], &two)["status"], "refused");
    let nonfinite = to_solver(&[vec![
        vec![C64::ZERO, C64::real(f64::NAN)],
        vec![C64::ZERO, C64::ZERO],
    ]]);
    assert_eq!(admitted.apply(&[10e9], &nonfinite)["status"], "refused");
}

#[test]
fn bad_reference_planes_are_refused_at_admission() {
    let good = request(&board());
    let edit = |path: &[&str], value: Value| {
        let mut source = good.clone();
        let mut at = &mut source[KEY];
        for key in path {
            at = match key.parse::<usize>() {
                Ok(index) => &mut at[index],
                Err(_) => &mut at[*key],
            };
        }
        *at = value;
        source
    };
    for (source, expected) in [
        (edit(&["ports", "0", "shift_mm"], json!(-0.1)), "not negative"),
        (edit(&["ports", "0", "shift_mm"], json!(3.6)), "leaves the feed trace"),
        (edit(&["ports", "0", "shift_mm"], json!("1")), "shift_mm must be a finite number"),
        (edit(&["ports", "0", "shift_mm"], Value::Null), "shift_mm must be a finite number"),
        // P1 at x = 0.5 moves 2.5 mm to x = 3; P2 at 3.5 moves 1.5 mm to x = 2.
        (edit(&["ports", "0", "shift_mm"], json!(2.5)), "overlap"),
        (edit(&["ports", "0", "toward"], json!("-x")), "leaves the feed trace"),
        (edit(&["ports", "0", "toward"], json!("+y")), "port axis"),
        (edit(&["ports", "0", "toward"], json!("east")), "+x, -x, +y or -y"),
        (edit(&["ports", "0", "feed_bounds_mm"], json!([1., 4., -0.5, 0.5])), "not on its feed trace"),
        (edit(&["ports", "0", "feed_bounds_mm"], json!([4., 0., -0.5, 0.5])), "xmin < xmax"),
        (edit(&["ports", "0", "feed_bounds_mm"], json!([0., 4., -0.5])), "feed_bounds_mm must be"),
        (edit(&["ports", "0", "feed_bounds_mm"], json!([0., 4.5, -0.5, 0.5])), "signal polygon metal"),
        (edit(&["ports", "0", "feed_bounds_mm"], json!([0., 4., -0.75, 0.5])), "signal polygon metal"),
        (edit(&["ports", "0", "line", "z0_ohms"], json!(0.)), "z0_ohms"),
        (edit(&["ports", "0", "line", "eps_eff"], json!(0.5)), "eps_eff"),
        (edit(&["ports", "0", "line", "loss_db_per_m"], json!(-1.)), "loss_db_per_m"),
        (edit(&["ports", "0", "line", "extra"], json!(1.)), "feed line field"),
        (edit(&["ports", "0", "extra"], json!(1.)), "de-embedding field"),
        (edit(&["ports", "0", "id"], json!("P2")), "exactly once"),
        (edit(&["ports", "1", "id"], json!("P1")), "exactly once"),
        (edit(&["ports"], json!([good[KEY]["ports"][0]])), "exactly once"),
        (edit(&["ports"], json!({})), "exactly once"),
        (edit(&["schema"], json!("metaclaw.layout-em-deembed/2")), "schema must be"),
        (edit(&["passivity_tolerance"], json!(0.5)), "passivity_tolerance"),
        (edit(&["passivity_tolerance"], json!(-1e-6)), "passivity_tolerance"),
        (edit(&["unknown"], json!(true)), "de-embedding field"),
    ] {
        let error = refusal(&source);
        assert!(error.contains(expected), "{expected}: {error}");
        // The same refusal reaches the public compiler and the solver entry before any
        // propagation (the cancel hook would otherwise stop the run with another message).
        assert_eq!(compile(&source, 1., &[10e9]).err(), Some(error.clone()));
        assert_eq!(run(&source, &|| true, &mut |_, _| {}).unwrap_err(), error);
    }
    let mut not_an_object = good.clone();
    not_an_object[KEY] = json!([]);
    assert!(refusal(&not_an_object).contains("de-embedding field"));
}

#[test]
fn feed_rectangle_must_be_metal_of_the_port_polygon() {
    // A hole inside the stated feed rectangle.
    let mut holed = request(&board());
    holed["polygons"][0]["holes_mm"] = json!([[[1.5, -0.25], [2., -0.25], [2., 0.25], [1.5, 0.25]]]);
    assert!(refusal(&holed).contains("signal polygon metal"));
    // The same rectangle stopped short of the hole is metal.
    holed[KEY]["ports"][0]["feed_bounds_mm"] = json!([0., 1.5, -0.5, 0.5]);
    holed[KEY]["ports"][1]["feed_bounds_mm"] = json!([2., 4., -0.5, 0.5]);
    assert!(plan(&holed).unwrap().is_some());
    // The tee: the through arm is metal across the junction, the stem is not part of it.
    let mut tee = stack_request();
    tee[KEY]["ports"][0]["feed_bounds_mm"] = json!([-2., 0.25, -0.5, 0.5]);
    assert!(plan(&tee).unwrap().is_some());
    tee[KEY]["ports"][2]["feed_bounds_mm"] = json!([-0.75, 0.5, 0.5, 2.]);
    assert!(refusal(&tee).contains("signal polygon metal"));
    // The owning polygon must exist once (on the port's layer for /4).
    let mut missing = stack_request();
    missing["ports"][2]["polygon_id"] = json!("ground");
    assert!(refusal(&missing).contains("missing or listed twice"));
    // A rectangle that holds the port and its plane but runs off the polygon end.
    let mut off = request(&legacy());
    off[KEY]["ports"][0]["shift_mm"] = json!(0.1);
    off[KEY]["ports"][0]["feed_bounds_mm"] = json!([-0.5, 0.25, -0.5, 0.5]);
    assert!(refusal(&off).contains("signal polygon metal"));
}

#[test]
fn modes_without_a_full_real_reference_matrix_refuse_the_block() {
    let mut base_only = stack_request();
    base_only["settings"]["base_mesh_only"] = json!(true);
    assert!(refusal(&base_only).contains("base_mesh_only"));
    let mut column = request(&board());
    column["settings"]["excitation_ports"] = json!(["P1"]);
    assert!(compile(&column, 1., &[10e9]).is_err());
    let mut modal = request(&board());
    modal["ports"][0]["line_mode"] = json!({"plane_offset_mm":1.,"probe_spacing_mm":0.25});
    assert!(refusal(&modal).contains("line-mode"));
    // An explicit `false` keeps the ordinary three-mesh route and is admitted.
    let mut explicit = stack_request();
    explicit["settings"]["base_mesh_only"] = json!(false);
    assert!(plan(&explicit).unwrap().is_some());
}
