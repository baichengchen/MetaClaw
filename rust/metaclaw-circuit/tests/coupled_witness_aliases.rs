//! Fixed-state arithmetic incidence regression; no circuit/native qualification.
use metaclaw_circuit::{
    DaeModel,
    coupling::{Binding, CoupledModel, PassiveStateSpace, TerminalPair},
    devices::vbic::standard::{StandardVbicParameters, ThermalProfile},
    network::{Element, Network},
};
#[test]
fn opposed_and_tied_port_incidence_preserve_actual_scalar_groups() {
    for opposed in [false, true] {
        let core = Network {
            node_count: 2,
            elements: vec![Element::StandardVbic {
                terminals: [Some(0), Some(1), None, None],
                parameters: Box::new(StandardVbicParameters::bfq790_2015(
                    ThermalProfile::Isothermal,
                )),
                ambient_temperature_k: 298.15,
            }],
        };
        let mut a = core.initial_state(&[1., 0.7]).unwrap();
        let mut b = a.clone();
        b[0] += 0.0001;
        b[1] -= 0.0002;
        a.push(-0.);
        b.push(-0.);
        let block = PassiveStateSpace {
            ports: 2,
            states: 1,
            a: vec![-2.],
            b: vec![1., 1.],
            c: vec![1., 1.],
            d: vec![1., 0., 0., 1.],
            e: vec![2e-12, -1e-12, -1e-12, 2e-12],
            storage: vec![1.],
            state_units: vec!["A".into()],
            minimum_hz: 0.01,
            maximum_hz: 8.,
            dc_valid: true,
        };
        let terminals = vec![
            TerminalPair {
                positive: 0,
                negative: Some(1),
            },
            if opposed {
                TerminalPair {
                    positive: 1,
                    negative: Some(0),
                }
            } else {
                TerminalPair {
                    positive: 0,
                    negative: Some(1),
                }
            },
        ];
        let binding = Binding {
            geometry_id: "source-arithmetic-only".into(),
            extraction_id: "analytic-PSD".into(),
            circuit_id: "no-physical-qualification".into(),
            port_names: vec!["p0".into(), "p1".into()],
            reference_planes: vec!["plane0".into(), "plane1".into()],
            reference_ohms: vec![50.; 2],
            wave_convention: "power-rms:+jwt".into(),
        };
        let m = CoupledModel::new(core, block, terminals, binding, &[0., 1., 3.]).unwrap();
        let mut qa = vec![0.; a.len()];
        let mut qb = qa.clone();
        let mut d = qa.clone();
        m.charge(&a, &mut qa).unwrap();
        m.charge(&b, &mut qb).unwrap();
        m.charge_increment_with_witness(&a, &b, &mut d)
            .unwrap()
            .unwrap()
            .validate_against(&qa, &qb, &d)
            .unwrap();
        assert_eq!(qa.last().unwrap().to_bits(), (-0f64).to_bits());
        assert_eq!(qb.last().unwrap().to_bits(), (-0f64).to_bits());
        assert!(m.admit_time_domain().is_err());
    }
}
