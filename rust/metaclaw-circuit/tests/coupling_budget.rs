use metaclaw_circuit::{DaeModel, Error, Result, coupling::*, periodic::NoiseModel};
use num_complex::Complex64 as C;

struct Core(usize);
impl DaeModel for Core {
    fn dimension(&self) -> usize {
        self.0
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.);
        Ok(())
    }
    fn current(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.);
        Ok(())
    }
}
struct NoDeviceNoise;
impl NoiseModel for NoDeviceNoise {
    fn channel_names(&self) -> Vec<String> {
        vec![]
    }
    fn stationary_covariance(&self, _: f64) -> Result<Vec<Vec<C>>> {
        Ok(vec![])
    }
    fn coupling(&self, _: f64, x: &[f64], _: f64) -> Result<Vec<Vec<C>>> {
        Ok(vec![vec![]; x.len()])
    }
}

fn limits() -> CouplingResourceLimits {
    CouplingResourceLimits {
        maximum_passive_states: 256,
        maximum_noise_channels: 256,
    }
}
fn block(n: usize) -> PassiveStateSpace {
    // Every retained state is an actual positive series RL branch in parallel.
    // R=n/0.1 ohm, L=R/pole H; plus an independent50ohm shunt resistor.
    let mut a = vec![0.; n * n];
    let mut p = vec![0.; n * n];
    let mut b = vec![0.; n];
    for i in 0..n {
        let pole = 1. + i as f64 / n as f64;
        a[i * n + i] = -pole;
        p[i * n + i] = 1.;
        b[i] = (0.1 * pole / n as f64).sqrt();
    }
    PassiveStateSpace {
        ports: 1,
        states: n,
        a,
        b: b.clone(),
        c: b,
        d: vec![0.02],
        e: vec![0.],
        storage: p,
        state_units: vec!["sqrt(J)".into(); n],
        minimum_hz: 1.,
        maximum_hz: 10.,
        dc_valid: true,
    }
}
fn binding() -> Binding {
    Binding {
        geometry_id: "positive-parallel-RL-fixture".into(),
        extraction_id: "analytic-no-native".into(),
        circuit_id: "full-state-budget-fixture".into(),
        port_names: vec!["P1".into()],
        reference_planes: vec!["explicit-node-to-ground".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    }
}
fn terminal() -> Vec<TerminalPair> {
    vec![TerminalPair {
        positive: 0,
        negative: None,
    }]
}
fn analytic_y(n: usize, f: f64) -> C {
    C::new(0.02, 0.)
        + (0..n)
            .map(|i| {
                let pole = 1. + i as f64 / n as f64;
                C::new(0.1 * pole / n as f64, 0.) / C::new(pole, std::f64::consts::TAU * f)
            })
            .sum::<C>()
}

#[test]
fn explicit_207_state_admission_keeps_kyp_and_all_frequency_operator_gates() {
    let m = block(207);
    let resources = limits();
    assert!(matches!(m.validate(), Err(Error::Budget)));
    assert!(m.prepare_admittance().is_err());
    assert!(m.admittance(2.).is_err());
    assert!(m.port_power(2., &[C::new(1., 0.)]).is_err());
    m.validate_with_limits(&resources).unwrap();
    m.admit_frequencies_with_limits(&[0., 1., -1., 10., -10.], &resources)
        .unwrap();
    let prepared = m.prepare_admittance_with_limits(&resources).unwrap();
    assert_eq!(prepared.resource_limits(), resources);
    for f in [0., 1., -2., 10.] {
        let expected = analytic_y(207, f);
        assert!((prepared.admittance(f).unwrap()[0] - expected).norm() < 1e-14);
        assert!((m.admittance_with_limits(f, &resources).unwrap()[0] - expected).norm() < 1e-14);
        m.verify_sample_with_limits(f, &[expected], 1e-12, &resources)
            .unwrap();
        let v = C::new(0.4, -0.3);
        let power = m.port_power_with_limits(f, &[v], &resources).unwrap();
        assert!((power.entering_w - v.norm_sqr() * expected.re).abs() < 1e-14);
    }
    for f in [0.5, 10.1, -10.1, f64::NAN, f64::INFINITY] {
        assert!(prepared.admittance(f).is_err());
        assert!(m.admit_frequencies_with_limits(&[f], &resources).is_err());
        assert!(
            m.port_power_with_limits(f, &[C::new(1., 0.)], &resources)
                .is_err()
        );
    }
    assert!(m.admit_frequencies_with_limits(&[], &resources).is_err());
    let mut no_dc = m.clone();
    no_dc.dc_valid = false;
    assert!(
        no_dc
            .prepare_admittance_with_limits(&resources)
            .unwrap()
            .admittance(0.)
            .is_err()
    );
    // Neither a successful explicit admission nor serialized model metadata
    // silently changes an old consumer's default budget.
    let encoded = serde_json::to_value(&m).unwrap();
    assert!(encoded.get("resources").is_none());
    let restored: PassiveStateSpace = serde_json::from_value(encoded).unwrap();
    assert!(matches!(restored.validate(), Err(Error::Budget)));
}

#[test]
fn explicit_large_coupled_noise_keeps_every_channel_and_recovers_two_sided_fdt() {
    let resources = limits();
    assert!(CoupledModel::new(Core(1), block(207), terminal(), binding(), &[0., 1., 10.]).is_err());
    let coupled = CoupledModel::new_with_limits(
        Core(1),
        block(207),
        terminal(),
        binding(),
        &[0., 1., 10.],
        resources,
    )
    .unwrap();
    assert_eq!(coupled.resource_limits(), resources);
    assert_eq!(coupled.dimension(), 208);
    coupled.admit_frequencies(&[0., -1., 10.]).unwrap();
    assert!(coupled.admit_frequencies(&[10.1]).is_err());
    assert!(coupled.admit_envelope_band(&[1.], &[0.5]).is_err());
    coupled.admit_envelope_band(&[2.], &[0., 1.]).unwrap();
    assert!(coupled.noise(&NoDeviceNoise, 300.).is_err()); // Default still64.
    assert!(
        coupled
            .noise_with_channel_limit(&NoDeviceNoise, 300., 0)
            .is_err()
    );
    assert!(
        coupled
            .noise_with_channel_limit(&NoDeviceNoise, 300., 257)
            .is_err()
    );
    assert!(
        coupled
            .noise_with_channel_limit(&NoDeviceNoise, 300., 207)
            .is_err()
    );
    let noise = coupled
        .noise_with_channel_limit(&NoDeviceNoise, 300., 208)
        .unwrap();
    assert_eq!(noise.channel_names().len(), 208); // Core resistor plus all207RL rows.
    let kt = 1.380649e-23 * 300.;
    let raw = coupled
        .equilibrium_noise_covariance_rhs_two_sided(300.)
        .unwrap();
    let q = noise.stationary_covariance(1.).unwrap();
    assert_eq!(q.len(), 208);
    assert_eq!(q[0][0].re, raw[0]);
    for f in [0., 1., -2., 10.] {
        let covariance = noise.stationary_covariance(f).unwrap();
        let mut reduced = covariance[0][0].re;
        for i in 0..207 {
            let pole = 1. + i as f64 / 207.;
            let coupling = (0.1 * pole / 207.).sqrt();
            let transfer = C::new(coupling, 0.) / C::new(pole, std::f64::consts::TAU * f);
            reduced += transfer.norm_sqr() * covariance[i + 1][i + 1].re;
        }
        assert!((reduced / (2. * kt * analytic_y(207, f).re) - 1.).abs() < 1e-12);
        let positive = noise.coupling(0., &vec![0.; 208], f).unwrap();
        assert_eq!(positive.len(), 208);
        for (i, row) in positive.iter().enumerate() {
            assert_eq!(row.len(), 208);
            assert_eq!(row[i], C::new(1., 0.));
        }
    }
    assert!(noise.stationary_covariance(0.5).is_err());
    assert!(noise.coupling(0., &vec![0.; 208], 10.1).is_err());
    assert!(noise.coupling(0., &[0.], 1.).is_err());
    for t in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            coupled
                .equilibrium_noise_covariance_rhs_two_sided(t)
                .is_err()
        );
    }
}

#[test]
fn legacy_128_state_and_64_default_noise_limits_cannot_expand_implicitly() {
    assert_eq!(
        CouplingResourceLimits::default(),
        CouplingResourceLimits {
            maximum_passive_states: 128,
            maximum_noise_channels: 128,
        }
    );
    block(128).validate().unwrap();
    assert!(block(129).validate().is_err());
    let old = CoupledModel::new(Core(1), block(64), terminal(), binding(), &[1.]).unwrap();
    assert!(old.noise(&NoDeviceNoise, 300.).is_err());
    assert_eq!(
        old.noise_with_channel_limit(&NoDeviceNoise, 300., 128)
            .unwrap()
            .channel_names()
            .len(),
        65
    );
    assert!(
        old.noise_with_channel_limit(&NoDeviceNoise, 300., 129)
            .is_err()
    );
    assert!(
        old.noise_with_channel_limit(&NoDeviceNoise, 300., 256)
            .is_err()
    );
    let exact_default =
        CoupledModel::new(Core(1), block(63), terminal(), binding(), &[1.]).unwrap();
    assert_eq!(
        exact_default
            .noise(&NoDeviceNoise, 300.)
            .unwrap()
            .channel_names()
            .len(),
        64
    );
    let tighter = CouplingResourceLimits {
        maximum_passive_states: 256,
        maximum_noise_channels: 64,
    };
    let bounded =
        CoupledModel::new_with_limits(Core(1), block(64), terminal(), binding(), &[1.], tighter)
            .unwrap();
    assert!(
        bounded
            .noise_with_channel_limit(&NoDeviceNoise, 300., 65)
            .is_err()
    );
}

#[test]
fn enlarged_budget_never_waives_shape_kyp_finiteness_or_total_dimension() {
    for resources in [
        CouplingResourceLimits {
            maximum_passive_states: 0,
            maximum_noise_channels: 128,
        },
        CouplingResourceLimits {
            maximum_passive_states: 257,
            maximum_noise_channels: 256,
        },
        CouplingResourceLimits {
            maximum_passive_states: 256,
            maximum_noise_channels: 0,
        },
        CouplingResourceLimits {
            maximum_passive_states: 256,
            maximum_noise_channels: 257,
        },
    ] {
        assert!(resources.validate().is_err());
        assert!(block(1).validate_with_limits(&resources).is_err());
        assert!(
            CoupledModel::new_with_limits(
                Core(1),
                block(1),
                terminal(),
                binding(),
                &[1.],
                resources
            )
            .is_err()
        );
    }
    assert!(block(257).validate_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.a[0] = 1.;
    assert!(changed.validate_with_limits(&limits()).is_err());
    assert!(changed.prepare_admittance_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.d[0] = -1e-30;
    assert!(changed.validate_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.c[0] += 2.; // Stable A and positive D do not waive full cross-KYP.
    assert!(changed.validate_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.a[0] = f64::NAN;
    assert!(changed.validate_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.storage[0] = 0.;
    assert!(changed.validate_with_limits(&limits()).is_err());
    let mut changed = block(207);
    changed.state_units.pop();
    assert!(changed.validate_with_limits(&limits()).is_err());
    let insufficient = CouplingResourceLimits {
        maximum_passive_states: 206,
        maximum_noise_channels: 256,
    };
    assert!(block(207).validate_with_limits(&insufficient).is_err());
    assert!(
        CoupledModel::new_with_limits(Core(50), block(207), terminal(), binding(), &[1.], limits())
            .is_err()
    );
    let edge =
        CoupledModel::new_with_limits(Core(49), block(207), terminal(), binding(), &[1.], limits())
            .unwrap();
    assert_eq!(edge.dimension(), 256);
}
