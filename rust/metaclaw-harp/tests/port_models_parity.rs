//! Parity of `port_models` with the frozen Python HARP reference.
//!
//! Fixtures come from `tools/gen_port_models_fixtures.py`. Comparison rules:
//! - indices, counts, strings and refusal messages: exact;
//! - elementwise arithmetic the Rust code reproduces operation for operation
//!   (distributed preparation, the native distributed step/probe/DFT, port
//!   mode `u`, Norton `cb*B`, NumPy pairwise sums): bitwise (`f64::to_bits`);
//! - BLAS/LAPACK reductions (dot products, matrix products, SVD, LU solves)
//!   and SciPy erf/erfc: <= 1e-12 relative to the largest magnitude of the
//!   compared array (or of the scalar itself).
//!
//! Run with `--nocapture` to print the maximum differences.
use metaclaw_harp::{
    Layout,
    observe::Complex64,
    port_models::{
        self, DISTRIBUTED_EDGES, PortMesh, Real,
        aperture::{self, ApertureMesh, GaussianAperturePort},
        distributed::{
            self, DistributedBinding, DistributedPort, DistributedPortSpec, SampleTimes,
        },
        mode,
        multiport::{self, C64},
        norton::NortonPorts,
        numeric,
    },
};
use nalgebra::DMatrix;
use serde_json::{Value, json};

const RELATIVE: f64 = 1e-12;

fn fixture(name: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/port_models")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture")).expect("fixture JSON")
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}

fn pairs(v: &Value) -> Vec<(usize, f64)> {
    v.as_array()
        .expect("pairs")
        .iter()
        .map(|p| (p[0].as_u64().unwrap() as usize, p[1].as_f64().unwrap()))
        .collect()
}

fn scatter(target: &mut [f64], v: &Value) {
    for (i, x) in pairs(v) {
        target[i] = x;
    }
}

/// Bitwise equality; returns the maximum absolute difference (0 when equal).
fn bitwise(name: &str, actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let mut max = 0f64;
    for (j, (a, b)) in actual.iter().zip(expected).enumerate() {
        max = max.max((a - b).abs());
        assert_eq!(a.to_bits(), b.to_bits(), "{name}[{j}]: {a:e} != {b:e}");
    }
    max
}

/// Maximum difference relative to the largest expected magnitude.
fn relative(name: &str, actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let scale = expected.iter().fold(0f64, |m, x| m.max(x.abs()));
    let difference = actual
        .iter()
        .zip(expected)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()));
    let value = if scale > 0. {
        difference / scale
    } else {
        difference
    };
    assert!(value <= RELATIVE, "{name}: relative difference {value:e}");
    value
}

/// Structural JSON equality: strings, booleans, integers and object keys are
/// exact; floating numbers are compared relative to their own magnitude,
/// bitwise when `tolerance` is zero. Returns the maximum relative difference.
fn json_close(path: &str, actual: &Value, expected: &Value, tolerance: f64) -> f64 {
    match (actual, expected) {
        (Value::Object(a), Value::Object(b)) => {
            let mut ka: Vec<_> = a.keys().collect();
            let mut kb: Vec<_> = b.keys().collect();
            ka.sort();
            kb.sort();
            assert_eq!(ka, kb, "{path}: keys");
            b.iter()
                .map(|(k, v)| json_close(&format!("{path}.{k}"), &a[k], v, tolerance))
                .fold(0., f64::max)
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length");
            a.iter()
                .zip(b)
                .enumerate()
                .map(|(j, (x, y))| json_close(&format!("{path}[{j}]"), x, y, tolerance))
                .fold(0., f64::max)
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            let value = if y == 0. {
                x.abs()
            } else {
                ((x - y) / y).abs()
            };
            if tolerance == 0. {
                assert_eq!(x.to_bits(), y.to_bits(), "{path}: {x:e} != {y:e}");
            } else {
                assert!(value <= tolerance, "{path}: {x:e} vs {y:e}");
            }
            value
        }
        _ => {
            assert_eq!(actual, expected, "{path}");
            0.
        }
    }
}

fn layout_of(case: &Value) -> Layout {
    let cells = usizes(&case["cells"]);
    let layout = Layout::new([cells[0], cells[1], cells[2]]).expect("layout");
    let expected: Vec<i32> = usizes(&case["layout"]).iter().map(|&x| x as i32).collect();
    assert_eq!(
        layout.v.to_vec(),
        expected,
        "Layout::new matches the reference layout"
    );
    layout
}

fn axes_of(case: &Value) -> [Vec<f64>; 3] {
    core::array::from_fn(|a| f64s(&case["axes"][a]))
}

// ---------------------------------------------------------------------------

#[test]
fn numerics_pairwise_sum_and_cephes_erf() {
    let v = fixture("numerics.json");
    for case in v["pairwise_sum"].as_array().unwrap() {
        let values = f64s(&case["values"]);
        let expected = case["sum"].as_f64().unwrap();
        assert_eq!(
            numeric::pairwise_sum(&values).to_bits(),
            expected.to_bits(),
            "np.sum of {} values",
            values.len()
        );
    }
    let x = f64s(&v["erf"]["x"]);
    let (mut erf_max, mut erfc_max) = (0f64, 0f64);
    for (j, &x) in x.iter().enumerate() {
        let (e, c) = (
            v["erf"]["erf"][j].as_f64().unwrap(),
            v["erf"]["erfc"][j].as_f64().unwrap(),
        );
        erf_max = erf_max.max(((numeric::erf(x) - e) / e.abs().max(f64::MIN_POSITIVE)).abs());
        erfc_max = erfc_max.max(((numeric::erfc(x) - c) / c.abs().max(f64::MIN_POSITIVE)).abs());
    }
    println!("numerics: pairwise_sum bitwise; erf max rel {erf_max:e}; erfc max rel {erfc_max:e}");
    assert!(erf_max <= RELATIVE && erfc_max <= RELATIVE);
}

// ---------------------------------------------------------------------------
// Distributed edges: preparation.

struct DistributedInputs {
    layout: Layout,
    axes: [Vec<f64>; 3],
    mass: Vec<f64>,
    sh: Vec<f64>,
    loss: Vec<f64>,
    pec: Vec<u8>,
    copper: Vec<f64>,
    cb: Vec<f64>,
    ca: Vec<f64>,
    ids: Vec<usize>,
    spec: DistributedPortSpec,
    dt: f64,
    float32: bool,
}

impl DistributedInputs {
    /// Full-length arrays are NaN except where the reference reads them, so
    /// any read outside the reference's index set poisons the result.
    fn new(case: &Value) -> Self {
        let layout = layout_of(case);
        let (ne, nh) = (layout.count(true), layout.count(false));
        assert_eq!(ne, case["ne"].as_u64().unwrap() as usize);
        assert_eq!(nh, case["nh"].as_u64().unwrap() as usize);
        let mut s = Self {
            layout,
            axes: axes_of(case),
            mass: vec![f64::NAN; ne],
            sh: vec![f64::NAN; nh],
            loss: vec![f64::NAN; ne],
            pec: vec![0; ne],
            copper: vec![f64::NAN; ne],
            cb: vec![f64::NAN; ne],
            ca: vec![f64::NAN; ne],
            ids: usizes(&case["port_indices"]),
            spec: DistributedPortSpec::from_port(&case["port"]).unwrap(),
            dt: case["dt"].as_f64().unwrap(),
            float32: case["coefficient_dtype"] == "float32",
        };
        scatter(&mut s.mass, &case["mass"]);
        scatter(&mut s.sh, &case["sh"]);
        scatter(&mut s.loss, &case["loss"]);
        scatter(&mut s.copper, &case["copper_loss"]);
        scatter(&mut s.cb, &case["cb"]);
        scatter(&mut s.ca, &case["ca"]);
        for i in usizes(&case["pec"]) {
            s.pec[i] = 1;
        }
        s
    }

    fn mesh(&self) -> PortMesh<'_> {
        PortMesh {
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            layout: self.layout,
            mass: &self.mass,
            sh: &self.sh,
            loss: &self.loss,
            pec: &self.pec,
            copper_loss: &self.copper,
            port_indices: &self.ids,
        }
    }

    fn compile(&self, skin: &[usize]) -> port_models::Result<DistributedPort> {
        let mesh = self.mesh();
        if self.float32 {
            let cb: Vec<f32> = self.cb.iter().map(|&x| x as f32).collect();
            let ca: Vec<f32> = self.ca.iter().map(|&x| x as f32).collect();
            DistributedPort::compile(&self.spec, &mesh, &cb, &ca, self.dt, skin)
        } else {
            DistributedPort::compile(&self.spec, &mesh, &self.cb, &self.ca, self.dt, skin)
        }
    }
}

fn check_distributed_arrays(name: &str, port: &DistributedPort, arrays: &Value) -> f64 {
    assert_eq!(
        port.loop_indices,
        usizes(&arrays["port_loop_indices"]),
        "{name}: loop indices"
    );
    let mut max = 0f64;
    for (key, actual) in [
        ("port_edge_rate", &port.rate),
        ("port_edge_drive", &port.drive),
        ("port_edge_voltage", &port.voltage),
        ("port_loop_weights", &port.loop_weights),
    ] {
        max = max.max(bitwise(
            &format!("{name}.{key}"),
            actual,
            &f64s(&arrays[key]),
        ));
    }
    max
}

#[test]
fn distributed_compile_matches_reference_bitwise() {
    let v = fixture("distributed_compile.json");
    for case in v["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let inputs = DistributedInputs::new(case);
        let port = inputs
            .compile(&[])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(port.indices, inputs.ids);
        let arrays = &case["expected_arrays"];
        let mut max = check_distributed_arrays(name, &port, arrays);
        for (key, actual) in [
            ("edge_conductance_siemens", &port.edge_conductance_siemens),
            ("edge_length_m", &port.edge_length_m),
            ("dual_area_m2", &port.dual_area_m2),
        ] {
            max = max.max(bitwise(
                &format!("{name}.{key}"),
                actual,
                &f64s(&arrays[key]),
            ));
        }
        // The full dictionary, arrays and scalars, is bitwise equal.
        let mut expected = case["expected_metadata"].clone();
        for (k, value) in arrays.as_object().unwrap() {
            expected[k.as_str()] = value.clone();
        }
        json_close(name, &port.record(), &expected, 0.);
        println!(
            "distributed compile {name}: axis {} series {} parallel {} loop {}; max abs diff {max:e} (bitwise)",
            port.axis,
            port.series_edges,
            port.parallel_lines,
            port.loop_indices.len()
        );
    }
}

#[test]
fn distributed_compile_refusals_match_reference_messages() {
    let v = fixture("distributed_compile.json");
    let base = v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == v["base_case"])
        .unwrap();
    for row in v["rejections"].as_array().unwrap() {
        let mut inputs = DistributedInputs::new(base);
        if let Some(ids) = row.get("port_indices") {
            inputs.ids = usizes(ids);
        }
        if let Some(pec) = row.get("pec") {
            for i in usizes(pec) {
                inputs.pec[i] = 1;
            }
        }
        if let Some(copper) = row.get("copper_loss") {
            scatter(&mut inputs.copper, copper);
        }
        if let Some(cb) = row.get("cb") {
            scatter(&mut inputs.cb, cb);
        }
        if let Some(port) = row.get("port") {
            inputs.spec = DistributedPortSpec::from_port(port).unwrap();
        }
        let skin = row.get("skin_indices").map(usizes).unwrap_or_default();
        let error = inputs
            .compile(&skin)
            .expect_err(row["name"].as_str().unwrap());
        assert_eq!(
            error.message,
            row["message"].as_str().unwrap(),
            "{}",
            row["name"]
        );
    }
    println!(
        "distributed refusals: {} messages identical",
        v["rejections"].as_array().unwrap().len()
    );
}

#[test]
fn distributed_binding_rejects_stale_metrics() {
    let v = fixture("distributed_compile.json");
    let base = &v["cases"][2];
    assert_eq!(base["name"], "axis2");
    let inputs = DistributedInputs::new(base);
    let port = inputs.compile(&[]).unwrap();
    let scene = json!({"ports": [{"representation": DISTRIBUTED_EDGES, "reference_ohm": 50.0}]});
    let case = json!({"scene": scene});
    let binding = DistributedBinding::capture(&scene, &inputs.mesh(), &port);
    binding.verify(&case, true, &inputs.mesh(), &port).unwrap();
    assert!(binding.verify(&case, false, &inputs.mesh(), &port).is_err());
    let mut powered = case.clone();
    powered["power_outputs"] = json!(true);
    assert!(
        binding
            .verify(&powered, true, &inputs.mesh(), &port)
            .is_err()
    );
    let mut legacy = case.clone();
    legacy["scene"]["ports"][0]["representation"] = json!(port_models::LEGACY);
    let error = binding
        .verify(&legacy, true, &inputs.mesh(), &port)
        .unwrap_err();
    assert_eq!(
        error.message,
        "Port physical source space differs from the prepared native state"
    );
    let mut changed = DistributedInputs::new(base);
    changed.sh[port.loop_indices[0]] *= 2.;
    let error = binding
        .verify(&case, true, &changed.mesh(), &port)
        .unwrap_err();
    assert!(error.message.ends_with("rebuild required"));
    let mut changed = DistributedInputs::new(base);
    changed.loss[port.indices[0]] += 1.;
    assert!(binding.verify(&case, true, &changed.mesh(), &port).is_err());
}

// ---------------------------------------------------------------------------
// Distributed edges: the production native loop, curl disabled.

fn port_from_plan(arrays: &Value, metadata: &Value, ids: Vec<usize>) -> DistributedPort {
    let nodes = usizes(&metadata["voltage_transverse_nodes"]);
    DistributedPort {
        indices: ids,
        rate: f64s(&arrays["port_edge_rate"]),
        drive: f64s(&arrays["port_edge_drive"]),
        voltage: f64s(&arrays["port_edge_voltage"]),
        loop_indices: usizes(&arrays["port_loop_indices"]),
        loop_weights: f64s(&arrays["port_loop_weights"]),
        edge_conductance_siemens: f64s(&arrays["edge_conductance_siemens"]),
        edge_length_m: f64s(&arrays["edge_length_m"]),
        dual_area_m2: f64s(&arrays["dual_area_m2"]),
        unit_geometry_conductance_m: metadata["unit_geometry_conductance_m"].as_f64().unwrap(),
        axis: metadata["axis"].as_u64().unwrap() as usize,
        gap_length_m: metadata["gap_length_m"].as_f64().unwrap(),
        parallel_lines: metadata["parallel_lines"].as_u64().unwrap() as usize,
        series_edges: metadata["series_edges"].as_u64().unwrap() as usize,
        current_plane_interval: metadata["current_plane_interval"].as_u64().unwrap() as usize,
        voltage_transverse_nodes: [nodes[0], nodes[1], nodes[2]],
        current_plane_m: metadata["current_plane_m"].as_f64().unwrap(),
    }
}

fn native_trajectory<R>(file: &str)
where
    R: Real + core::ops::Mul<Output = R> + core::ops::Add<Output = R>,
{
    let v = fixture(file);
    let ids = usizes(&v["port_indices"]);
    let port = port_from_plan(&v["plan_arrays"], &v["plan_metadata"], ids.clone());
    // The native plan is the one the Rust compiler reproduces bitwise.
    let compiled = fixture("distributed_compile.json");
    let axis2 = &compiled["cases"][2];
    assert_eq!(axis2["name"], "axis2");
    assert_eq!(usizes(&axis2["port_indices"]), ids);
    let rust_plan = DistributedInputs::new(axis2).compile(&[]).unwrap();
    check_distributed_arrays("native plan", &rust_plan, &v["plan_arrays"]);
    json_close(
        "preparation",
        &rust_plan.metadata(),
        &v["preparation_distributed_port"],
        0.,
    );
    assert_eq!(v["preparation_port_representation"], DISTRIBUTED_EDGES);

    let steps = v["steps"].as_u64().unwrap() as usize;
    let dt = v["dt"].as_f64().unwrap();
    let frequencies = f64s(&v["frequencies"]);
    let pulse = f64s(&v["pulse"]);
    let ne = ids.iter().max().unwrap() + 1;
    let nh = port.loop_indices.iter().max().unwrap() + 1;
    let zero = R::from_f64(0.);
    let (mut e, mut h) = (vec![zero; ne], vec![zero; nh]);
    let (mut ca, mut cb) = (vec![zero; ne], vec![zero; ne]);
    for (j, &i) in ids.iter().enumerate() {
        e[i] = R::from_f64(v["e0"][j].as_f64().unwrap());
        ca[i] = R::from_f64(v["ca"][j].as_f64().unwrap());
        cb[i] = R::from_f64(v["cb"][j].as_f64().unwrap());
    }
    for (j, &i) in port.loop_indices.iter().enumerate() {
        h[i] = R::from_f64(v["h0"][j].as_f64().unwrap());
    }
    let mut old = vec![0.; ids.len()];
    let mut state = [0.; 5];
    let mut dft = vec![Complex64::default(); 3 * frequencies.len()];
    let mut history = Vec::new();
    let mut max = 0f64;
    for (k, &source) in pulse.iter().enumerate().take(steps) {
        port.capture_old_e(&e, &mut old);
        // The E update with the curl disabled: ca*e + cb*0 in REAL.
        for &i in &ids {
            e[i] = ca[i] * e[i] + cb[i] * zero;
        }
        port.update(&old, &cb, &mut e, source);
        port.observe(&e, &h, source, &mut state);
        distributed::accumulate_dft(&mut dft, &state, &frequencies, k, dt);
        history.extend([state[1], state[2], state[3]]);
        let actual: Vec<f64> = ids.iter().map(|&i| e[i].to_f64()).collect();
        let row = &v["trajectory"][k];
        max = max.max(bitwise(
            &format!("{file} e step {k}"),
            &actual,
            &f64s(&row["e"]),
        ));
        max = max.max(bitwise(
            &format!("{file} port step {k}"),
            &state,
            &f64s(&row["port"]),
        ));
    }
    let flat: Vec<f64> = dft.iter().flat_map(|z| [z.re, z.im]).collect();
    max = max.max(bitwise(&format!("{file} dft"), &flat, &f64s(&v["dft"])));
    max = max.max(bitwise(
        &format!("{file} history"),
        &history,
        &f64s(&v["history"]),
    ));
    let times = SampleTimes::new(steps, dt);
    let clocks = &v["sample_times"];
    bitwise(
        "voltage clock",
        &times.voltage,
        &f64s(&clocks["port_voltage_sample_times_s"]),
    );
    bitwise(
        "current clock",
        &times.current,
        &f64s(&clocks["port_current_sample_times_s"]),
    );
    bitwise(
        "source clock",
        &times.source,
        &f64s(&clocks["port_source_sample_times_s"]),
    );
    let rows: Vec<f64> = times.rows().into_iter().flatten().collect();
    bitwise("sample rows", &rows, &f64s(&clocks["port_sample_times_s"]));
    println!(
        "distributed native {file}: {steps} steps x {} edges, {} loop H, {} DFT bins; max abs diff {max:e} (bitwise)",
        ids.len(),
        port.loop_indices.len(),
        frequencies.len()
    );
}

#[test]
fn distributed_step_matches_native_float64_loop_bitwise() {
    native_trajectory::<f64>("distributed_native_float64.json");
}

#[test]
fn distributed_step_matches_native_float32_loop_bitwise() {
    native_trajectory::<f32>("distributed_native_float32.json");
}

// ---------------------------------------------------------------------------
// Port modes.

struct ModeInputs {
    layout: Layout,
    axes: [Vec<f64>; 3],
    mass: Vec<f64>,
    sh: Vec<f64>,
    loss: Vec<f64>,
    pec: Vec<u8>,
    copper: Vec<f64>,
    cb: Vec<f64>,
    ca: Vec<f64>,
    g: Vec<f64>,
    ids: Vec<usize>,
    port: Value,
    dt: f64,
    float32: bool,
}

impl ModeInputs {
    fn new(case: &Value) -> Self {
        let layout = layout_of(case);
        let (ne, nh) = (layout.count(true), layout.count(false));
        let mut s = Self {
            layout,
            axes: axes_of(case),
            mass: vec![f64::NAN; ne],
            sh: vec![f64::NAN; nh],
            loss: vec![f64::NAN; ne],
            pec: vec![0; ne],
            copper: vec![f64::NAN; ne],
            cb: vec![f64::NAN; ne],
            ca: vec![f64::NAN; ne],
            g: f64s(&case["g"]),
            ids: usizes(&case["port_indices"]),
            port: case["scene_port"].clone(),
            dt: case["dt"].as_f64().unwrap(),
            float32: case["coefficient_dtype"] == "float32",
        };
        scatter(&mut s.mass, &case["mass"]);
        scatter(&mut s.copper, &case["copper_loss"]);
        scatter(&mut s.cb, &case["cb"]);
        scatter(&mut s.ca, &case["ca"]);
        for i in usizes(&case["pec"]) {
            s.pec[i] = 1;
        }
        s
    }

    fn compile(
        &self,
        skin: &[usize],
        local: &[usize],
    ) -> port_models::Result<Option<mode::PortMode>> {
        let mesh = PortMesh {
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            layout: self.layout,
            mass: &self.mass,
            sh: &self.sh,
            loss: &self.loss,
            pec: &self.pec,
            copper_loss: &self.copper,
            port_indices: &self.ids,
        };
        if self.float32 {
            let cast = |s: &[f64]| s.iter().map(|&x| x as f32).collect::<Vec<_>>();
            mode::compile_mode(
                &self.port,
                &mesh,
                &cast(&self.cb),
                &cast(&self.g),
                &cast(&self.ca),
                self.dt,
                skin,
                local,
            )
        } else {
            mode::compile_mode(
                &self.port, &mesh, &self.cb, &self.g, &self.ca, self.dt, skin, local,
            )
        }
    }
}

#[test]
fn port_mode_matches_reference() {
    let v = fixture("port_mode.json");
    for case in v["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let inputs = ModeInputs::new(case);
        let result = inputs
            .compile(&[], &[])
            .unwrap()
            .expect("modal representation");
        let expected = &case["expected"];
        let max_u = bitwise(&format!("{name}.u"), &result.u, &f64s(&expected["u"]));
        assert_eq!(
            result.zero_indices,
            usizes(&expected["zero_indices"]),
            "{name}"
        );
        // metric and normalization are np.dot (BLAS) reductions.
        let mut actual = result.record();
        let mut reference = expected.clone();
        let mut dot = 0f64;
        for key in ["metric", "voltage_functional_normalization"] {
            dot = dot.max(json_close(
                &format!("{name}.{key}"),
                &actual[key],
                &reference[key],
                RELATIVE,
            ));
            actual.as_object_mut().unwrap().remove(key);
            reference.as_object_mut().unwrap().remove(key);
        }
        json_close(name, &actual, &reference, 0.);
        let preparation = result.preparation();
        assert!(preparation.get("u").is_none() && preparation.get("zero_indices").is_none());
        println!(
            "port mode {name}: u max abs diff {max_u:e} (bitwise); metric/normalization max rel {dot:e}; zero roster {:?}",
            result.zero_indices
        );
    }
    let mut legacy = ModeInputs::new(&v["cases"][0]);
    legacy
        .port
        .as_object_mut()
        .unwrap()
        .remove("representation");
    assert!(v["legacy_returns_none"].as_bool().unwrap());
    assert!(legacy.compile(&[], &[]).unwrap().is_none());
}

#[test]
fn port_mode_refusals_match_reference_messages() {
    let v = fixture("port_mode.json");
    let cases = v["cases"].as_array().unwrap();
    for row in v["rejections"].as_array().unwrap() {
        let base = if row.get("case").is_some_and(|c| c == "single_trace") {
            &cases[1]
        } else {
            &cases[0]
        };
        let mut inputs = ModeInputs::new(base);
        if let Some(port) = row.get("scene_port") {
            inputs.port = port.clone();
        }
        if let Some(pec) = row.get("pec") {
            for i in usizes(pec) {
                inputs.pec[i] = 1;
            }
        }
        if let Some(ids) = row.get("port_indices") {
            inputs.ids = usizes(ids);
        }
        for (key, target) in [
            ("extra_mass", &mut inputs.mass),
            ("extra_cb", &mut inputs.cb),
            ("extra_ca", &mut inputs.ca),
            ("extra_copper_loss", &mut inputs.copper),
        ] {
            if let Some(values) = row.get(key) {
                scatter(target, values);
            }
        }
        if let Some(cb) = row.get("cb") {
            scatter(&mut inputs.cb, cb);
        }
        if let Some(copper) = row.get("copper_loss") {
            scatter(&mut inputs.copper, copper);
        }
        let skin = row.get("skin_indices").map(usizes).unwrap_or_default();
        let local = row.get("local_indices").map(usizes).unwrap_or_default();
        let error = inputs
            .compile(&skin, &local)
            .expect_err(row["name"].as_str().unwrap());
        assert_eq!(
            error.message,
            row["message"].as_str().unwrap(),
            "{}",
            row["name"]
        );
    }
    println!(
        "port mode refusals: {} messages identical",
        v["rejections"].as_array().unwrap().len()
    );
}

// ---------------------------------------------------------------------------
// Norton ports.

#[test]
fn norton_ports_match_reference() {
    let v = fixture("norton_ports.json");
    for case in v["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (p, sources) = (
            case["port_count"].as_u64().unwrap() as usize,
            case["sources"].as_u64().unwrap() as usize,
        );
        let mut ports = NortonPorts::new(
            &f64s(&case["cb"]),
            &f64s(&case["time_offsets_s"]),
            &f64s(&case["loss_rate"]),
            case["dt"].as_f64().unwrap(),
            &f64s(&case["patterns"]),
            p,
            &f64s(&case["resistance_ohm"]),
            16,
        )
        .unwrap();
        bitwise(
            &format!("{name}.correction"),
            ports.correction(),
            &f64s(&case["correction"]),
        );
        let row_major = |m: &DMatrix<f64>| {
            (0..p)
                .flat_map(|j| (0..p).map(move |k| m[(j, k)]))
                .collect::<Vec<_>>()
        };
        let mut max = relative(
            &format!("{name}.D"),
            &row_major(ports.d()),
            &f64s(&case["d"]),
        );
        max = max.max(relative(
            &format!("{name}.loop"),
            &row_major(ports.loop_matrix()),
            &f64s(&case["loop"]),
        ));
        max = max.max(json_close(
            &format!("{name}.metadata"),
            &ports.metadata(),
            &case["metadata"],
            RELATIVE,
        ));
        for (k, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let previous = f64s(&step["previous"]);
            let mut e = f64s(&step["free"]);
            let correction = ports
                .correct(&previous, &mut e, &f64s(&step["source"]), sources)
                .unwrap();
            let label = |key: &str| format!("{name} step {k} {key}");
            max = max.max(relative(
                &label("corrected e"),
                &e,
                &f64s(&step["corrected"]),
            ));
            max = max.max(relative(
                &label("voltage"),
                &correction.voltage,
                &f64s(&step["voltage"]),
            ));
            max = max.max(relative(
                &label("current"),
                &correction.network_current,
                &f64s(&step["network_current"]),
            ));
            let result =
                correction.complete(&f64s(&step["old_energy"]), &f64s(&step["new_energy"]));
            for (key, actual) in [
                ("source_work_j", &result.source_work_j),
                (
                    "reference_resistor_loss_j",
                    &result.reference_resistor_loss_j,
                ),
                ("material_loss_j", &result.material_loss_j),
                ("energy_change_j", &result.energy_change_j),
            ] {
                max = max.max(relative(&label(key), actual, &f64s(&step[key])));
            }
            // The residual cancels to rounding; compare it on the energy scale.
            let scale: f64 = result
                .source_work_j
                .iter()
                .zip(&result.reference_resistor_loss_j)
                .zip(&result.material_loss_j)
                .map(|((w, r), m)| w.abs() + r + m)
                .fold(0., f64::max);
            let residual = result
                .energy_residual_j
                .iter()
                .zip(f64s(&step["energy_residual_j"]))
                .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
                / scale;
            assert!(residual <= RELATIVE, "{name} residual {residual:e}");
            max = max.max(residual);
        }
        assert_eq!(ports.solve_count(), 4);
        println!("norton {name}: correction bitwise; max rel diff {max:e}");
    }
    let mesh = &v["rejection_mesh"];
    let cb = f64s(&mesh["cb"]);
    let zeros = vec![0.; cb.len()];
    for row in v["rejections"].as_array().unwrap() {
        let error = NortonPorts::new(
            &cb,
            &zeros,
            &zeros,
            1e-12,
            &f64s(&row["patterns"]),
            row["port_count"].as_u64().unwrap() as usize,
            &f64s(&row["resistance_ohm"]),
            row["max_ports"].as_u64().unwrap() as usize,
        )
        .err()
        .expect("refusal");
        assert_eq!(
            error.message,
            row["message"].as_str().unwrap(),
            "{}",
            row["name"]
        );
    }
}

// ---------------------------------------------------------------------------
// Finite Gaussian apertures.

struct OwnedApertureMesh {
    closed_pec: bool,
    axes: [Vec<f64>; 3],
    components: Vec<u8>,
    coordinates: Vec<[f64; 3]>,
    mass: Vec<f64>,
}

impl OwnedApertureMesh {
    fn new(record: &Value) -> Self {
        let flat = f64s(&record["coordinates"]);
        Self {
            closed_pec: record["boundary"] == "pec",
            axes: axes_of(record),
            components: usizes(&record["components"])
                .iter()
                .map(|&c| c as u8)
                .collect(),
            coordinates: flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect(),
            mass: f64s(&record["mass"]),
        }
    }

    fn view(&self) -> ApertureMesh<'_> {
        ApertureMesh {
            closed_pec: self.closed_pec,
            axes: [&self.axes[0], &self.axes[1], &self.axes[2]],
            components: &self.components,
            coordinates: &self.coordinates,
            mass: &self.mass,
        }
    }
}

fn ports_of(list: &Value) -> Vec<GaussianAperturePort> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|p| GaussianAperturePort::from_value(p).unwrap())
        .collect()
}

#[test]
fn aperture_projection_matches_reference() {
    let v = fixture("aperture_ports.json");
    let mut max = 0f64;
    for hat in v["hats"].as_array().unwrap() {
        let bounds = f64s(&hat["bounds"]);
        let weights = aperture::gaussian_hat_integrals(
            &f64s(&hat["nodes"]),
            [bounds[0], bounds[1]],
            hat["center"].as_f64().unwrap(),
            hat["sigma"].as_f64().unwrap(),
        )
        .unwrap();
        max = max.max(relative("hat weights", &weights, &f64s(&hat["weights"])));
    }
    let mut meshes = std::collections::HashMap::new();
    for projection in v["projections"].as_array().unwrap() {
        let name = projection["name"].as_str().unwrap();
        let mesh = OwnedApertureMesh::new(&projection["mesh"]);
        let ports = ports_of(&projection["ports"]);
        let result = aperture::project_aperture_ports(&mesh.view(), &ports).unwrap();
        let count = result.port_count;
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        let mut values = Vec::new();
        for (k, &x) in result.patterns.iter().enumerate() {
            if x != 0. {
                rows.push(k / count);
                columns.push(k % count);
                values.push(x);
            }
        }
        assert_eq!(rows, usizes(&projection["nonzero_rows"]), "{name} rows");
        assert_eq!(
            columns,
            usizes(&projection["nonzero_columns"]),
            "{name} columns"
        );
        max = max.max(relative(
            &format!("{name} patterns"),
            &values,
            &f64s(&projection["nonzero_values"]),
        ));
        max = max.max(json_close(
            name,
            &result.metadata,
            &projection["metadata"],
            RELATIVE,
        ));
        meshes.insert(name.to_string(), mesh);
    }
    let from_case = aperture::ports_from_case(&v["ports_from_case"]["config"]).unwrap();
    let records: Vec<Value> = from_case
        .iter()
        .map(GaussianAperturePort::to_value)
        .collect();
    json_close(
        "ports_from_case",
        &Value::Array(records),
        &v["ports_from_case"]["ports"],
        0.,
    );
    for row in v["rejections"].as_array().unwrap() {
        let name = row["name"].as_str().unwrap();
        let message = match name {
            "nonpositive_sigma" => {
                GaussianAperturePort::from_value(&row["port"])
                    .unwrap_err()
                    .message
            }
            "bad_hat_nodes" => {
                let b = f64s(&row["bounds"]);
                aperture::gaussian_hat_integrals(
                    &f64s(&row["nodes"]),
                    [b[0], b[1]],
                    row["center"].as_f64().unwrap(),
                    row["sigma"].as_f64().unwrap(),
                )
                .unwrap_err()
                .message
            }
            "periodic" => {
                let mesh = OwnedApertureMesh::new(&row["periodic_mesh"]);
                aperture::project_aperture_ports(
                    &mesh.view(),
                    &[GaussianAperturePort::from_value(&row["port"]).unwrap()],
                )
                .unwrap_err()
                .message
            }
            _ => {
                let mesh = &meshes[row["projection"].as_str().unwrap()];
                aperture::project_aperture_ports(
                    &mesh.view(),
                    &[GaussianAperturePort::from_value(&row["port"]).unwrap()],
                )
                .unwrap_err()
                .message
            }
        };
        assert_eq!(message, row["message"].as_str().unwrap(), "{name}");
    }
    println!("aperture: rows/columns exact, ports_from_case exact; max rel diff {max:e}");
}

// ---------------------------------------------------------------------------
// Multiport algebra.

fn complex(v: &Value) -> (Vec<usize>, Vec<C64>) {
    let shape = usizes(&v["shape"]);
    let values = f64s(&v["re"])
        .into_iter()
        .zip(f64s(&v["im"]))
        .map(|(r, i)| C64::new(r, i))
        .collect();
    (shape, values)
}

fn matrix(v: &Value) -> DMatrix<C64> {
    let (shape, values) = complex(v);
    DMatrix::from_row_slice(shape[0], shape[1], &values)
}

fn stack(v: &Value) -> Vec<DMatrix<C64>> {
    let (shape, values) = complex(v);
    values
        .chunks(shape[1] * shape[2])
        .map(|c| DMatrix::from_row_slice(shape[1], shape[2], c))
        .collect()
}

fn parts(values: impl IntoIterator<Item = C64>) -> Vec<f64> {
    values.into_iter().flat_map(|z| [z.re, z.im]).collect()
}

fn row_major(m: &DMatrix<C64>) -> Vec<C64> {
    (0..m.nrows())
        .flat_map(|i| (0..m.ncols()).map(move |j| m[(i, j)]))
        .collect()
}

#[test]
fn multiport_algebra_matches_reference() {
    let v = fixture("multiport.json");
    let w = &v["power_waves"];
    let (shape, voltage) = complex(&w["voltage"]);
    let (_, current) = complex(&w["current"]);
    let (a, b) =
        multiport::power_waves(&voltage, &current, shape[0], &f64s(&w["reference_ohm"])).unwrap();
    let max_waves = bitwise("incident", &parts(a), &parts(complex(&w["incident"]).1)).max(bitwise(
        "reflected",
        &parts(b),
        &parts(complex(&w["reflected"]).1),
    ));
    let column: Vec<usize> = (0..shape[0]).map(|p| p * shape[1]).collect();
    let (a, b) = multiport::power_waves(
        &column.iter().map(|&i| voltage[i]).collect::<Vec<_>>(),
        &column.iter().map(|&i| current[i]).collect::<Vec<_>>(),
        shape[0],
        &[50.],
    )
    .unwrap();
    bitwise(
        "scalar incident",
        &parts(a),
        &parts(complex(&w["scalar_incident"]).1),
    );
    bitwise(
        "scalar reflected",
        &parts(b),
        &parts(complex(&w["scalar_reflected"]).1),
    );

    let e = &v["extract_scattering"];
    let (s, meta) = multiport::extract_scattering(
        &matrix(&e["incident"]),
        &matrix(&e["reflected"]),
        multiport::PORT_CONDITION_LIMIT,
        multiport::SOURCE_ABSOLUTE_FLOOR,
    )
    .unwrap();
    let mut max = relative(
        "extract S",
        &parts(row_major(&s)),
        &parts(complex(&e["scattering"]).1),
    );
    max = max.max(json_close(
        "extract metadata",
        &meta,
        &e["metadata"],
        RELATIVE,
    ));
    let singular = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![
        C64::new(1., 0.),
        C64::new(1e-11, 0.),
        C64::new(1., 0.),
    ]));
    let error = multiport::extract_scattering(
        &singular,
        &singular,
        multiport::PORT_CONDITION_LIMIT,
        multiport::SOURCE_ABSOLUTE_FLOOR,
    )
    .unwrap_err();
    assert_eq!(
        error.message,
        v["extract_singular_message"].as_str().unwrap()
    );

    let y = &v["admittance_to_scattering"];
    let s =
        multiport::admittance_to_scattering(&matrix(&y["admittance"]), &f64s(&y["reference_ohm"]))
            .unwrap();
    max = max.max(relative(
        "admittance S",
        &parts(row_major(&s)),
        &parts(complex(&y["scattering"]).1),
    ));

    let c = &v["coherent_coefficients"];
    let weights =
        multiport::coherent_coefficients(&matrix(&c["basis"]), &complex(&c["target"]).1).unwrap();
    max = max.max(relative(
        "coherent weights",
        &parts(weights),
        &parts(complex(&c["weights"]).1),
    ));

    let n = &v["norton_extract"];
    let result = multiport::norton_extract_scattering(
        &stack(&n["voltage"]),
        &stack(&n["source_current"]),
        &f64s(&n["resistances"]),
        multiport::NORTON_CONDITION_MAX,
    )
    .unwrap();
    let flat = |list: &[DMatrix<C64>]| parts(list.iter().flat_map(row_major));
    let mut elementwise = bitwise(
        "norton incident",
        &flat(&result.incident),
        &parts(complex(&n["incident"]).1),
    );
    elementwise = elementwise.max(bitwise(
        "norton reflected",
        &flat(&result.reflected),
        &parts(complex(&n["reflected"]).1),
    ));
    elementwise = elementwise.max(bitwise(
        "norton current",
        &flat(&result.current_into),
        &parts(complex(&n["current_into"]).1),
    ));
    max = max.max(relative(
        "norton S",
        &flat(&result.s),
        &parts(complex(&n["S"]).1),
    ));
    max = max.max(relative(
        "norton condition",
        &result.incident_condition,
        &f64s(&n["incident_condition"]),
    ));
    let identity = n["power_identity_absolute_error"].as_f64().unwrap();
    // Both are rounding-level residuals of the same identity.
    assert!(result.power_identity_absolute_error <= 1e-12 && identity <= 1e-12);
    let zeros = vec![DMatrix::<C64>::zeros(2, 2)];
    let error = multiport::norton_extract_scattering(
        &zeros,
        &zeros,
        &[50., 50.],
        multiport::NORTON_CONDITION_MAX,
    )
    .unwrap_err();
    assert_eq!(
        error.message,
        v["norton_extract_singular_message"].as_str().unwrap()
    );
    println!(
        "multiport: power waves and Norton waves bitwise (max abs {:e}); solves/SVD max rel {max:e}; power identity rust {:e} python {identity:e}",
        max_waves.max(elementwise),
        result.power_identity_absolute_error
    );
}

// ---------------------------------------------------------------------------
// Representation selection and admission.

#[test]
fn representation_and_admission_match_reference() {
    let v = fixture("port_representation.json");
    let constants = &v["constants"];
    assert_eq!(constants["legacy"], port_models::LEGACY);
    assert_eq!(constants["uniform"], port_models::UNIFORM_E);
    assert_eq!(constants["single_trace"], port_models::SINGLE_TRACE);
    for row in v["representation"].as_array().unwrap() {
        let result = port_models::port_representation_for(&row["case"]);
        match row.get("representation") {
            Some(expected) => assert_eq!(
                result.unwrap(),
                expected.as_str().unwrap(),
                "{}",
                row["name"]
            ),
            None => assert_eq!(
                result.unwrap_err().message,
                row["message"].as_str().unwrap(),
                "{}",
                row["name"]
            ),
        }
    }
    for row in v["admission"].as_array().unwrap() {
        let result = port_models::admit_representation(&row["case"], row["mode"].as_str().unwrap());
        match row["message"].as_str() {
            None => assert!(result.is_ok(), "{row}"),
            Some(message) => assert_eq!(result.unwrap_err().message, message, "{row}"),
        }
    }
    println!(
        "representation: {} selections and {} admissions identical",
        v["representation"].as_array().unwrap().len(),
        v["admission"].as_array().unwrap().len()
    );
}
