use metaclaw_circuit::{
    DaeModel, Result,
    characterization::terminations::TerminatedModel,
    characterization::{Branch, Port, Termination},
    network::{Element, Network, ScaledModel},
};
use std::cell::Cell;
fn standard() -> Network {
    use metaclaw_circuit::devices::vbic::standard::{StandardVbicParameters, ThermalProfile};
    Network {
        node_count: 1,
        elements: vec![Element::StandardVbic {
            terminals: [Some(0), None, None, None],
            parameters: Box::new(StandardVbicParameters::bfq790_2015(
                ThermalProfile::Isothermal,
            )),
            ambient_temperature_k: 298.15,
        }],
    }
}
struct Legacy {
    q: Cell<usize>,
    d: Cell<usize>,
}
impl DaeModel for Legacy {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.q.set(self.q.get() + 1);
        q[0] = x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        f[0] = x[0];
        Ok(())
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
        self.d.set(self.d.get() + 1);
        out[0] = b[0] - a[0];
        Ok(())
    }
}
#[test]
fn none_leaves_out_and_old_model_operations_untouched_through_scaling_and_termination() {
    let m = Legacy {
        q: Cell::new(0),
        d: Cell::new(0),
    };
    let source = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    let load = source.clone();
    let t = TerminatedModel {
        circuit: &m,
        source: &source,
        load: &load,
    };
    let s = ScaledModel {
        model: t,
        state_scales: vec![2.],
        equation_scales: vec![0.05],
    };
    let mut out = [123.];
    assert!(
        s.charge_increment_with_witness(&[0.], &[1.], &mut out)
            .unwrap()
            .is_none()
    );
    assert_eq!(out, [123.]);
    assert_eq!((m.q.get(), m.d.get()), (0, 0));
    s.charge_increment(&[0.], &[1.], &mut out).unwrap();
    assert_eq!(out, [40.]);
    assert_eq!(m.d.get(), 1);
}
#[test]
fn generic_capacitor_uses_stable_fourterm_arithmetic_without_request_optout() {
    let m = Network {
        node_count: 2,
        elements: vec![Element::Capacitor {
            positive: Some(0),
            negative: Some(1),
            farads: 1e-9,
        }],
    };
    let mut out = [0.; 2];
    m.charge_increment(
        &[1., 1f64.next_down()],
        &[0.25, 0.25f64.next_up()],
        &mut out,
    )
    .unwrap();
    assert_eq!(out[0].to_bits(), (-1.665334536937735e-25f64).to_bits());
    assert_eq!(out[1], -out[0]);
}
#[test]
fn standard_witness_storage_termination_keeps_actual_aggregate_bits() {
    let core = standard();
    let mut a = core.initial_state(&[0.7]).unwrap();
    let mut b = a.clone();
    b[0] += 0.0001;
    let source = Termination {
        port: Port {
            positive: 0,
            negative: None,
        },
        branches: vec![
            Branch::Resistor { ohms: 50. },
            Branch::Capacitor { farads: 1e-9 },
            Branch::SeriesRl {
                ohms: 1.,
                henries: 1e-6,
            },
        ],
    };
    let load = Termination {
        port: source.port.clone(),
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    let terminated = TerminatedModel {
        circuit: &core,
        source: &source,
        load: &load,
    };
    a.push(0.01);
    b.push(0.01002);
    let mut qa = vec![0.; a.len()];
    let mut qb = qa.clone();
    let mut d = qa.clone();
    terminated.charge(&a, &mut qa).unwrap();
    terminated.charge(&b, &mut qb).unwrap();
    let witness = terminated
        .charge_increment_with_witness(&a, &b, &mut d)
        .unwrap()
        .unwrap();
    witness.validate_against(&qa, &qb, &d).unwrap();
    let model = core;
    a.pop();
    b.pop();
    qa.pop();
    qb.pop();
    d.pop();
    model.charge(&a, &mut qa).unwrap();
    model.charge(&b, &mut qb).unwrap();
    model
        .charge_increment_with_witness(&a, &b, &mut d)
        .unwrap()
        .unwrap()
        .validate_against(&qa, &qb, &d)
        .unwrap();
}
#[test]
fn coupled_model_composes_witness_without_new_unrestricted_time_admission() {
    use metaclaw_circuit::coupling::*;
    let core = standard();
    let mut a = core.initial_state(&[0.7]).unwrap();
    a.push(0.);
    let block = PassiveStateSpace {
        ports: 1,
        states: 1,
        a: vec![-2.],
        b: vec![1.],
        c: vec![1.],
        d: vec![0.],
        e: vec![0.],
        storage: vec![1.],
        state_units: vec!["A".into()],
        minimum_hz: 0.01,
        maximum_hz: 100.,
        dc_valid: true,
    };
    let binding = Binding {
        geometry_id: "charge-witness-test".into(),
        extraction_id: "exact-rl".into(),
        circuit_id: "core".into(),
        port_names: vec!["one".into()],
        reference_planes: vec!["plane".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let coupled = CoupledModel::new(
        core,
        block,
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        binding,
        &[0.],
    )
    .unwrap();
    let mut out = vec![0.; a.len()];
    let witness = coupled
        .charge_increment_with_witness(&a, &a, &mut out)
        .unwrap()
        .unwrap();
    let mut q = vec![0.; a.len()];
    coupled.charge(&a, &mut q).unwrap();
    witness.validate_against(&q, &q, &out).unwrap();
    assert!(coupled.admit_time_domain().is_err());
}
#[test]
#[ignore = "requires explicit independently frozen Source30 fixture and audit; no private paths in production"]
fn all147_saved_rows_match_frozen_charges_compensated_increment_and_opaque_witness() {
    use serde_json::Value;
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("BFQ_CHARGE_WITNESS_FIXTURE").unwrap()).unwrap(),
    )
    .unwrap();
    let reference: Value = serde_json::from_slice(
        &std::fs::read(std::env::var("BFQ_CHARGE_AUDIT_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    let network: Network = serde_json::from_value(fixture["network"].clone()).unwrap();
    let vec = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    let scaled = ScaledModel {
        model: network.clone(),
        state_scales: vec(&fixture["state_scales"]),
        equation_scales: vec(&fixture["equation_scales"]),
    };
    let rows = reference["pairs"].as_array().unwrap();
    assert_eq!(rows.len(), 147);
    let frames = fixture["frames"].as_array().unwrap();
    let terminal = vec(&frames[63]["state"]);
    let direction = vec(&frames[63]["direction"]);
    let mut normalized = Vec::new();
    for damping in vec(&fixture["terminal_dampings"]) {
        normalized.push((
            terminal.clone(),
            terminal
                .iter()
                .zip(&direction)
                .map(|(x, d)| x + damping * d)
                .collect::<Vec<_>>(),
        ));
    }
    for f in &frames[..63] {
        normalized.push((vec(&f["state"]), terminal.clone()));
    }
    for f in frames {
        let x = vec(&f["state"]);
        normalized.push((x.clone(), x));
    }
    assert_eq!(normalized.len(), 147);
    for (pair, (sa, sb)) in rows.iter().zip(normalized) {
        let a = vec(&pair["physical_from"]);
        let b = vec(&pair["physical_to"]);
        let mut qa = vec![0.; 33];
        let mut qb = vec![0.; 33];
        let mut delta = vec![0.; 33];
        network.charge(&a, &mut qa).unwrap();
        network.charge(&b, &mut qb).unwrap();
        let w = network
            .charge_increment_with_witness(&a, &b, &mut delta)
            .unwrap()
            .unwrap();
        w.validate_against(&qa, &qb, &delta).unwrap();
        for i in 0..33 {
            assert_eq!(
                qa[i].to_bits(),
                pair["physical_rows"][i]["oldq"].as_f64().unwrap().to_bits(),
                "{} old row{i}",
                pair["id"]
            );
            assert_eq!(
                qb[i].to_bits(),
                pair["physical_rows"][i]["newq"].as_f64().unwrap().to_bits()
            );
            assert_eq!(
                delta[i].to_bits(),
                pair["counterfactual_compensated_only_C_physical_rows"][i]["stable_delta"]
                    .as_f64()
                    .unwrap()
                    .to_bits()
            );
        }
        scaled.charge(&sa, &mut qa).unwrap();
        scaled.charge(&sb, &mut qb).unwrap();
        let w = scaled
            .charge_increment_with_witness(&sa, &sb, &mut delta)
            .unwrap()
            .unwrap();
        w.validate_against(&qa, &qb, &delta).unwrap();
        for i in 0..33 {
            assert_eq!(
                qa[i].to_bits(),
                pair["scaled_rows"][i]["oldq"].as_f64().unwrap().to_bits()
            );
            assert_eq!(
                qb[i].to_bits(),
                pair["scaled_rows"][i]["newq"].as_f64().unwrap().to_bits()
            );
            assert_eq!(
                delta[i].to_bits(),
                pair["counterfactual_compensated_only_C_scaled_rows"][i]["stable_delta"]
                    .as_f64()
                    .unwrap()
                    .to_bits()
            );
        }
    }
}
