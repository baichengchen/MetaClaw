use super::circuit::{adaptive, characterization as c, envelope, hb, periodic};
use serde_json::{Value, json};
pub(crate) fn base(analysis: Value, _bias: f64) -> Value {
    json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,"network":{"node_count":2,"elements":[
        {"kind":"resistor","positive":0,"negative":null,"ohms":1.},
        {"kind":"capacitor","positive":0,"negative":null,"farads":0.01},
        {"kind":"resistor","positive":0,"negative":1,"ohms":1.},
        {"kind":"resistor","positive":1,"negative":null,"ohms":1.},
        {"kind":"capacitor","positive":1,"negative":null,"farads":0.01},
        {"kind":"diode","positive":1,"negative":null,"saturation_a":1e-14,"ideality":1.,"temperature_k":300.,"junction_farads":0.,"transit_s":0.,"admitted_voltage_v":[-0.1,0.1]}]},
        "state_scales":[1.,1.],"equation_scales":[1.,1.],"em":null,"analysis":analysis})
}
fn options() -> periodic::ShootingOptions {
    let mut o = periodic::ShootingOptions::with_scales(vec![1.; 2]);
    o.time.equation_scales = vec![1.; 2];
    o.time.method = periodic::IntegrationMethod::TrBdf2;
    o
}
fn waveform(bias: f64) -> Value {
    json!({"dc":[0.,bias],"cosines":[{"equation":0,"frequency_hz":1.,"peak":0.01,"phase_rad":0.}]})
}
pub(crate) fn analysis(kind: &str, bias: f64) -> Value {
    let l = hb::Lattice::new(vec![1.], vec![1], 2).unwrap();
    let source = json!([{"equation":1,"mode":[0],"re":bias,"im":0.},{"equation":0,"mode":[1],"re":0.005,"im":0.}]);
    match kind {
        "hb" => json!({"kind":kind,"lattice":l,"source":source,"options":hb::Options::default()}),
        "hb_accelerated" => {
            json!({"kind":kind,"lattice":l,"source":source,"options":hb::AcceleratedOptions::default()})
        }
        "hb_refined" => {
            json!({"kind":kind,"lattice":l,"source":source,"initial_physical_state":[0.,bias],"options":hb::AcceleratedOptions::default(),"aft_tolerance":1e-6,"harmonic_tolerance":1e-6,"require_model_limits":false,"observations":[]})
        }
        "hb_sweep" => {
            json!({"kind":kind,"lattice":l,"dc_source":[{"equation":1,"mode":[0],"re":bias,"im":0.}],"rf_source":[{"equation":0,"mode":[1],"re":0.005,"im":0.}],"parameters":[0.,0.5,1.],"options":{"solver":hb::Options::default(),"source_policy":"fixed_dc_rf_amplitude","family_identity":"guard-fixture","branch_identity":"fixed","maximum_points":3}})
        }
        "envelope" | "envelope_accelerated" => {
            json!({"kind":kind,"lattice":l,"initial_source":source,"sequence":[{"time_s":0.1,"coefficients":source}],"options":if kind=="envelope"{serde_json::to_value(envelope::Options::default()).unwrap()}else{serde_json::to_value(envelope::AcceleratedOptions::default()).unwrap()}})
        }
        "bandlimited_envelope" => {
            let mut o = envelope::BandlimitedOptions::for_dimension(2);
            o.periods = 2;
            o.steps_per_period = 64;
            json!({"kind":kind,"lattice":l,"drive":{"dimension":2,"slow_fundamental_hz":0.02,"terms":[{"equation":1,"carrier_mode":[0],"slow_order":0,"value":{"re":bias,"im":0.}},{"equation":0,"carrier_mode":[1],"slow_order":0,"value":{"re":0.005,"im":0.}}]},"options":o})
        }
        "transient" | "transient_sparse" => {
            let mut time = periodic::TimeOptions::default();
            if kind == "transient_sparse" {
                time.method = periodic::IntegrationMethod::BackwardEuler;
            }
            json!({"kind":kind,"source":waveform(bias),"initial":[0.,bias],"duration_s":0.01,"steps":8,"options":time})
        }
        "adaptive_transient" => {
            let mut o = adaptive::Options::for_dimension(2);
            o.initial_step_s = 0.001;
            o.maximum_step_s = 0.002;
            json!({"kind":kind,"source":waveform(bias),"initial":[0.,bias],"duration_s":0.01,"options":o})
        }
        "driven_pss" => {
            json!({"kind":kind,"source":waveform(bias),"initial":[0.,bias],"period_s":1.,"steps_per_period":32,"options":options()})
        }
        "periodic_rf" => {
            json!({"kind":kind,"request":{"source":waveform(bias),"initial":[0.,bias],"period_s":1.,"steps_per_period":32,"options":options(),"probes":[],"noise":null,"state_refinement_tolerance":0.01,"response_refinement_tolerance":0.01,"noise_refinement_tolerance":0.01,"absolute_scaled_response_floor":1e-9}})
        }
        "dc" => json!({"kind":kind,"source":[0.,bias],"initial":[0.,bias]}),
        "ac" => {
            json!({"kind":kind,"dc_source":[0.,bias],"initial":[0.,bias],"frequencies_hz":[1.],"excitation":[{"re":0.01,"im":0.},{"re":0.,"im":0.}]})
        }
        "scattering" => {
            json!({"kind":kind,"ports":[{"id":"in","positive":0,"negative":null,"reference_ohms":50.}],"dc_source":[0.,bias],"initial":[0.,bias],"frequencies_hz":[1.]})
        }
        "power_characterization" => {
            let port = |positive| c::Port {
                positive,
                negative: None,
            };
            let term = |positive| c::Termination {
                port: port(positive),
                branches: vec![c::Branch::Resistor { ohms: 50. }],
            };
            let req = c::Request {
                lattice: l,
                dc_source: vec![0., bias],
                initial_state: vec![0., bias],
                state_scales: vec![1.; 2],
                equation_scales: vec![1.; 2],
                termination_current_scale_a: 0.01,
                termination_voltage_scale_v: 1.,
                supplies: vec![],
                tones: vec![c::Tone {
                    mode: vec![1],
                    phase_rad: 0.,
                }],
                input_per_tone_dbm: vec![-60.],
                terminations: vec![c::TerminationCase {
                    id: "small-manufactured".into(),
                    source: term(0),
                    load: term(1),
                }],
                controls: c::Controls {
                    refinement_ladder: None,
                    harmonic_balance: hb::AcceleratedOptions::default(),
                    aft_tolerance: 1e-6,
                    harmonic_tolerance: 1e-6,
                    orbit: c::OrbitControls {
                        finite_spectral_reference: None,
                        period_s: 1.,
                        base_steps: 128,
                        time: periodic::TimeOptions {
                            method: periodic::IntegrationMethod::TrBdf2,
                            ..Default::default()
                        },
                        closure_tolerance: 1e-8,
                        full_state_refinement_tolerance: 1e-3,
                        output_waveform_tolerance: 1e-3,
                        stability_margin: 0.,
                        shooting_newton: None,
                    },
                    maximum_points: 1,
                    compression_drop_db: 1.,
                    require_compression_crossing: false,
                    ip3_low_drive_points: 3,
                    ip3_slope_tolerance: 0.1,
                    require_ip3: false,
                    gain_convention: c::GainConvention::Transducer,
                    require_model_limits: false,
                    saturation: None,
                },
            };
            json!({"kind":kind,"request":req})
        }
        _ => panic!("unknown fixture {kind}"),
    }
}
// Shared by the integration reader; unit-only provider tests use the same fixture file.
#[allow(dead_code)]
pub(crate) fn strip_observers(value: &mut Value) {
    for path in [
        "/result/solver_statistics/complete_seconds",
        "/result/linear_statistics/preparation_seconds",
        "/result/linear_statistics/factorization_seconds",
        "/result/linear_statistics/solve_seconds",
    ] {
        if let Some(measured) = value.pointer_mut(path) {
            assert!(measured.is_f64());
            let n = measured.as_f64().unwrap();
            assert!(n.is_finite() && n >= 0.);
            *measured = json!(0.);
        }
    }
    visit_observers(value);
}
fn visit_observers(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for name in ["operating_limits", "sampled_model_domain", "initialization"] {
                map.remove(name);
            }
            for (key, value) in map.iter_mut() {
                if key.contains("wall") || key == "elapsed_s" {
                    assert!(value.is_f64());
                    let n = value.as_f64().unwrap();
                    assert!(n.is_finite() && n >= 0.);
                    *value = json!(0.);
                } else {
                    visit_observers(value);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(visit_observers),
        _ => {}
    }
}

pub(crate) fn ideal_input(mut value: Value) -> Value {
    value["network"]["elements"]
        .as_array_mut()
        .unwrap()
        .retain(|element| element["kind"] != "diode");
    value
}

pub(crate) fn autonomous_input() -> Value {
    let mut o = periodic::ShootingOptions::with_scales(vec![1.; 3]);
    o.time.equation_scales = vec![1.; 3];
    o.closure_tolerance = 0.01;
    o.continuation_tolerance = 0.01;
    let period = 128. * (std::f64::consts::PI / 64.).tan();
    let input = json!({"schema":"metaclaw.circuit-request/1","require_operating_limits":true,"network":{"node_count":2,"elements":[{"kind":"capacitor","positive":0,"negative":null,"farads":1.},{"kind":"inductor","positive":0,"negative":null,"henries":1.,"series_ohms":0.},{"kind":"resistor","positive":1,"negative":null,"ohms":1.},{"kind":"capacitor","positive":1,"negative":null,"farads":1.},{"kind":"diode","positive":1,"negative":null,"saturation_a":1e-14,"ideality":1.,"temperature_k":300.,"junction_farads":0.,"transit_s":0.,"admitted_voltage_v":[-0.1,0.1]}]},"state_scales":[1.,1.,1.],"equation_scales":[1.,1.,1.],"em":null,"analysis":{"kind":"autonomous_rf","request":{"dc_source":[0.,0.,0.],"initial":[1.,0.,0.],"initial_period_s":period,"period_bounds_s":[6.,6.5],"phase_reference":[1.,0.,0.],"phase_normal":[1.,0.,1.],"steps_per_period":64,"options":o,"phase_noise":null,"state_refinement_tolerance":0.01,"period_refinement_tolerance":0.01,"noise_refinement_tolerance":0.01}}});
    input
}
