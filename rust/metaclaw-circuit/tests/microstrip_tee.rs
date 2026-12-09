use metaclaw_circuit::{
    job::{Request, execute},
    microstrip_tee::{MODEL, Tee},
};
use num_complex::Complex64 as Z;
use serde_json::{Value, json};

const H: f64 = 0.0008;
const ER: f64 = 4.2;
const TOL: f64 = 1e-10;

fn request(elements: Vec<Value>, analysis: Value) -> Value {
    json!({
        "schema":"metaclaw.circuit-request/1",
        "network":{"node_count":3,"elements":elements},
        "state_scales":[1.,1.,1.,1e-3,1e-3,1e-3,1.],
        "equation_scales":[1e-3,1e-3,1e-3,1.,1.,1.,1e-3],
        "em":null,"analysis":analysis
    })
}

fn tee(widths_m: [f64; 3]) -> Value {
    json!({"kind":"microstrip_tee","positive":[0,1,2], "model":MODEL,
        "widths_m":widths_m,"height_m":H,"relative_permittivity":ER})
}

fn scattering(element: Value, references: [f64; 3], frequencies: Vec<f64>) -> Value {
    let ports = (0..3)
        .map(|i| {
            json!({"id":format!("P{}",i+1),"positive":i,"negative":null,
            "reference_ohms":references[i]})
        })
        .collect::<Vec<_>>();
    request(
        vec![element],
        json!({"kind":"scattering","ports":ports,"dc_source":vec![0.;7],
        "initial":vec![0.;7],"frequencies_hz":frequencies}),
    )
}

fn run(request: Value) -> metaclaw_circuit::Result<Value> {
    execute(serde_json::from_value::<Request>(request).unwrap())
}

fn read_reference() -> Value {
    serde_json::from_str(include_str!("fixtures/microstrip_tee_reference.json")).unwrap()
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}
fn complex(value: &Value) -> Z {
    Z::new(number(&value["re"]), number(&value["im"]))
}
fn pair(value: &Value) -> Z {
    Z::new(number(&value[0]), number(&value[1]))
}

fn case_parameters(case: &Value) -> ([f64; 3], [f64; 3]) {
    (
        std::array::from_fn(|i| number(&case["widths_mm"][i]) * 1e-3),
        std::array::from_fn(|i| number(&case["port_ohms"][i])),
    )
}

fn terminated(element: Value, refs: [f64; 3]) -> Vec<Value> {
    let mut elements = vec![element];
    elements.extend((0..3).map(|i| {
        json!({"kind":"resistor","positive":i,
        "negative":null,"ohms":refs[i]})
    }));
    elements
}

fn dc_waves(element: Value, refs: [f64; 3]) -> [[Z; 3]; 3] {
    let reference_roots = refs.map(f64::sqrt);
    let elements = terminated(element, refs);
    let mut s = [[Z::new(0., 0.); 3]; 3];
    for input_port in 0..3 {
        let mut source = [0.; 7];
        source[input_port] = 2. / reference_roots[input_port];
        let dc = run(request(
            elements.clone(),
            json!({"kind":"dc","initial":vec![0.;7],"source":source}),
        ))
        .unwrap();
        for output_port in 0..3 {
            let incident = if input_port == output_port { 1. } else { 0. };
            s[output_port][input_port] = Z::new(
                number(&dc["result"]["physical_state"][output_port]) / reference_roots[output_port]
                    - incident,
                0.,
            );
        }
    }
    s
}

#[test]
fn all_frozen_tee_scattering_matrices_and_model_fits_agree() {
    let reference = read_reference();
    let mut largest_s: f64 = 0.;
    let mut largest_power: f64 = 0.;
    let mut largest_reciprocity: f64 = 0.;
    for (name, case) in reference["frozen"]["case_geometry"].as_object().unwrap() {
        let (widths, refs) = case_parameters(case);
        let rows = reference["cases"][name]["rows"].as_array().unwrap();
        let frequencies = rows
            .iter()
            .skip(1)
            .map(|row| number(&row["frequency_hz"]))
            .collect();
        let out = run(scattering(tee(widths), refs, frequencies)).unwrap();
        let fit = Tee::new(MODEL, widths, H, ER).unwrap();
        let native_rows = out["result"]["scattering"]["responses"].as_array().unwrap();
        assert_eq!(native_rows.len() + 1, rows.len());
        let dc = dc_waves(tee(widths), refs);
        for (frequency_index, expected) in rows.iter().enumerate() {
            let frequency = number(&expected["frequency_hz"]);
            let point = fit.at_frequency(frequency).unwrap();
            let s: [[Z; 3]; 3] = if frequency_index == 0 {
                assert_eq!(frequency, 0.);
                dc
            } else {
                let actual = &native_rows[frequency_index - 1];
                assert_eq!(number(&actual["frequency_hz"]), frequency);
                std::array::from_fn(|i| std::array::from_fn(|j| complex(&actual["s"][i][j])))
            };
            for i in 0..3 {
                assert!(
                    (point.signed_lengths_m[i]
                        - 1e-3 * number(&expected["series_line_lengths_mm"][i]))
                    .abs()
                        < 1e-14
                );
                assert!((point.turns_ratio[i] - number(&expected["turn_ratios"][i])).abs() < 1e-13);
            }
            assert!(
                (point.junction_susceptance_s - number(&expected["junction_susceptance_s"])).abs()
                    < 1e-13
            );
            for i in 0..3 {
                for j in 0..3 {
                    let error = (s[i][j] - pair(&expected["s_ri"][i][j])).norm();
                    largest_s = largest_s.max(error);
                    assert!(
                        error < TOL,
                        "{name} at {frequency} Hz S[{i}][{j}] error: {error}"
                    );
                    largest_reciprocity = largest_reciprocity.max((s[i][j] - s[j][i]).norm());
                    let power: Z = (0..3).map(|k| s[k][i].conj() * s[k][j]).sum();
                    let unit = if i == j { 1. } else { 0. };
                    largest_power = largest_power.max((power - unit).norm());
                }
            }
        }
        let meta = &out["result"]["distributed_models"][0];
        assert_eq!(meta["port_order"], json!(["main_a", "main_b", "side"]));
        assert_eq!(meta["signed_reference_plane_shifts"], true);
        assert_eq!(meta["time_domain_realization"], false);
        assert_eq!(meta["ads_equivalent"], false);
        assert_eq!(meta["physical_qualified"], false);
    }
    assert!(largest_s < TOL && largest_power < TOL && largest_reciprocity < TOL);
    println!(
        "16 positive-frequency S matrices and 4 DC limits, exact reference error {largest_s:e}, power identity error {largest_power:e}, reciprocity error {largest_reciprocity:e}"
    );
}

#[test]
fn three_port_model_remains_composable_in_dc_and_small_signal_ac() {
    let reference = read_reference();
    let (widths, refs) = case_parameters(&reference["frozen"]["case_geometry"]["unequal_arms"]);
    let elements = terminated(tee(widths), refs);
    let dc_source = [0.01, 0., 0., 0., 0., 0., 0.];
    let v = 0.01 / refs.into_iter().map(f64::recip).sum::<f64>();
    let dc = run(request(
        elements.clone(),
        json!({"kind":"dc","source":dc_source,
        "initial":vec![0.;7]}),
    ))
    .unwrap();
    let state = &dc["result"]["physical_state"];
    for (i, z) in refs.into_iter().enumerate() {
        assert!((number(&state[i]) - v).abs() < TOL);
        assert!((number(&state[i + 3]) - dc_source[i] + v / z).abs() < TOL);
    }
    assert!((number(&state[6]) - v).abs() < TOL);

    let rows = &reference["cases"]["unequal_arms"]["rows"];
    let excitation: Vec<_> = (0..7)
        .map(|i| {
            let re = if i == 0 { 2. / refs[0].sqrt() } else { 0. };
            json!({"re":re,"im":0.})
        })
        .collect();
    let ac = run(request(
        elements,
        json!({"kind":"ac","dc_source":vec![0.;7],
        "initial":vec![0.;7],"frequencies_hz":[1e9,2e9,3.5e9,5e9],"excitation":excitation}),
    ))
    .unwrap();
    for (sample, native) in ac["result"]["responses"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for (i, z) in refs.into_iter().enumerate() {
            let incident = if i == 0 { 1. } else { 0. };
            let reflected = pair(&rows[sample + 1]["s_ri"][i][0]);
            let actual = complex(&native["physical_state"][i]);
            assert!((actual - z.sqrt() * (incident + reflected)).norm() < TOL);
        }
    }
}

#[test]
fn invalid_model_geometry_fit_frequency_and_periodic_requests_refuse() {
    let element = tee([0.0016; 3]);
    let scattering_request = |element| scattering(element, [50.; 3], vec![5e9]);
    for (key, value, expected) in [
        (
            "model",
            json!("ideal"),
            "explicit mtee_hammerstad_hj_pec_v1",
        ),
        ("widths_m", json!([0.0016, 0.0033, 0.0016]), "W/H ratios"),
        ("widths_m", json!([0.0016, 0., 0.0016]), "positive widths"),
        ("relative_permittivity", json!(1.99), "Er in [2,10]"),
        ("positive", json!([0, 1, 0]), "distinct signal nets"),
        ("positive", json!([0, 1, 3]), "element SI value/domain"),
    ] {
        let mut wrong = element.clone();
        wrong[key] = value;
        let error = run(scattering_request(wrong)).unwrap_err().to_string();
        assert!(error.contains(expected), "{key}: {error}");
    }
    let high = run(scattering(element.clone(), [50.; 3], vec![8e9]))
        .unwrap_err()
        .to_string();
    assert!(high.contains("|f| * H / c <= 0.02"));
    let mut negative_fit = tee([0.0004, 0.0032, 0.0032]);
    negative_fit["relative_permittivity"] = json!(10.);
    let invalid = run(scattering(negative_fit, [50.; 3], vec![7_344_915_221.]))
        .unwrap_err()
        .to_string();
    assert!(invalid.contains("MTEE junction fit"), "{invalid}");
    let transient = request(
        vec![element],
        json!({"kind":"transient","initial":vec![0.;7],
        "source":{"dc":vec![0.;7],"cosines":[]},"duration_s":1e-9,"steps":4}),
    );
    assert!(
        run(transient)
            .unwrap_err()
            .to_string()
            .contains("microstrip discontinuities are admitted only for DC, AC, scattering")
    );
}
