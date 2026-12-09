use metaclaw_circuit::{
    DaeModel, Error, JacobianEntries, LinearStateProbe, Result, StateProbeTerm,
    characterization::terminations::{Branch, Port, TerminatedModel, Termination},
    coupling::{Binding, CoupledModel, PassiveStateSpace, TerminalPair},
    devices::vbic::{IhpRecipe, standard::*},
    hb::{self, AcceleratedOptions, Fourier, Lattice, Spectrum, TransformBackend},
    network::{Element, Network, ScaledModel},
};
use std::cell::Cell;

struct Stiff {
    common: f64,
    calls: Cell<usize>,
    bad_probe: u8,
}
impl Stiff {
    fn new(common: f64) -> Self {
        Self {
            common,
            calls: Cell::new(0),
            bad_probe: 0,
        }
    }
    fn stamp(&self, x: &[f64], z: f64, f: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        f[0] = x[0] - self.common;
        f[1] = 1e3 * z + 1e27 * z * z * z;
        Ok(())
    }
    fn jacobian(&self, z: f64) -> JacobianEntries {
        let g = 1e3 + 3e27 * z * z;
        JacobianEntries {
            dimension: 2,
            charge: vec![],
            current: vec![(0, 0, 1.), (1, 0, -g), (1, 1, g)],
        }
    }
}
impl DaeModel for Stiff {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, _: &[f64], q: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        q.fill(0.);
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.stamp(x, x[1] - x[0], f)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(self.jacobian(x[1] - x[0])))
    }
    fn linear_state_probes(&self) -> Result<Vec<LinearStateProbe>> {
        let mut probe = LinearStateProbe::difference(1, 0);
        if self.bad_probe == 1 {
            probe.positive.as_mut().unwrap().state = 2;
        }
        if self.bad_probe == 2 {
            probe.positive.as_mut().unwrap().factor = f64::NAN;
        }
        if self.bad_probe == 3 {
            probe.positive.as_mut().unwrap().factor = 1e300;
        }
        Ok(vec![probe])
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], f: &mut [f64]) -> Result<()> {
        if probes.len() != 1 {
            return Err(Error::Dimension);
        }
        self.stamp(x, probes[0], f)
    }
    fn analytic_jacobian_with_probes(
        &self,
        _: &[f64],
        probes: &[f64],
    ) -> Result<Option<JacobianEntries>> {
        if probes.len() != 1 {
            return Err(Error::Dimension);
        }
        Ok(Some(self.jacobian(probes[0])))
    }
}
struct Legacy<'a>(&'a Stiff);
impl DaeModel for Legacy<'_> {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.0.charge(x, q)
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.0.current(x, f)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        self.0.analytic_jacobian(x)
    }
}
#[test]
fn coefficient_difference_survives_large_common_mode_and_retains_nonlinear_mixing() {
    let model = Stiff::new(1e6);
    let lattice = Lattice::new(vec![1e6], vec![3], 4).unwrap();
    let options = AcceleratedOptions::default();
    let mut state = Spectrum::zeros(2, &lattice).unwrap();
    for row in 0..2 {
        state
            .set(&lattice, row, &[0], Fourier { re: 1e6, im: 0. })
            .unwrap();
    }
    state
        .set(&lattice, 1, &[1], Fourier { re: 1e-12, im: 0. })
        .unwrap();
    let (_, stable) = hb::project_accelerated(
        &model,
        &lattice,
        &state,
        TransformBackend::Fft,
        &options.limits,
    )
    .unwrap();
    let (_, legacy) = hb::project_accelerated(
        &Legacy(&model),
        &lattice,
        &state,
        TransformBackend::Fft,
        &options.limits,
    )
    .unwrap();
    for (mode, expected) in [(1, 4e-9), (3, 1e-9)] {
        let z = stable.get(&lattice, 1, &[mode]).unwrap();
        assert!((z.re - expected).abs() < 1e-21 && z.im.abs() < 1e-21);
        assert_eq!(legacy.get(&lattice, 1, &[mode]).unwrap().re, 0.);
    }
    let (_, direct) = hb::project_accelerated(
        &model,
        &lattice,
        &state,
        TransformBackend::DirectDft,
        &options.limits,
    )
    .unwrap();
    for (a, b) in stable.coefficients.iter().zip(&direct.coefficients) {
        assert!((a.re - b.re).abs() < 1e-21 && (a.im - b.im).abs() < 1e-21);
    }
    let mut source = Spectrum::zeros(2, &lattice).unwrap();
    source
        .set(&lattice, 1, &[1], Fourier { re: 4e-9, im: 0. })
        .unwrap();
    source
        .set(&lattice, 1, &[3], Fourier { re: 1e-9, im: 0. })
        .unwrap();
    let mut initial = state;
    initial
        .set(
            &lattice,
            1,
            &[1],
            Fourier {
                re: 0.5e-12,
                im: 0.,
            },
        )
        .unwrap();
    let controls = AcceleratedOptions {
        newton: metaclaw_circuit::numerics::NewtonOptions {
            absolute_tolerance: 1e-20,
            relative_tolerance: 0.,
            max_iterations: 20,
            ..Default::default()
        },
        krylov: metaclaw_circuit::krylov::Options {
            absolute_tolerance: 1e-24,
            relative_tolerance: 1e-12,
            ..Default::default()
        },
        ..Default::default()
    };
    let report =
        hb::solve_accelerated(&model, &lattice, &source, &controls, Some(&initial)).unwrap();
    assert!(report.failure.is_none(), "{:?}", report.failure);
    let solved = report.solution.unwrap();
    assert!(solved.residual_norm <= 1e-20);
    assert!(solved.newton_iterations > 0);
    assert!((solved.spectrum.get(&lattice, 1, &[1]).unwrap().re - 1e-12).abs() < 1e-23);
}
#[test]
fn probe_validation_overflow_and_workspace_refuse_before_constitutive_calls() {
    let lattice = Lattice::new(vec![1.], vec![3], 4).unwrap();
    let options = AcceleratedOptions::default();
    let mut state = Spectrum::zeros(2, &lattice).unwrap();
    for bad_probe in [1, 2, 3] {
        let model = Stiff {
            bad_probe,
            ..Stiff::new(0.)
        };
        if bad_probe == 3 {
            state
                .set(&lattice, 1, &[0], Fourier { re: 1e300, im: 0. })
                .unwrap();
        }
        assert!(
            hb::project_accelerated(
                &model,
                &lattice,
                &state,
                TransformBackend::Fft,
                &options.limits
            )
            .is_err()
        );
        assert_eq!(model.calls.get(), 0);
    }
    let model = Stiff::new(0.);
    let state = Spectrum::zeros(2, &lattice).unwrap();
    let stable = hb::solve_accelerated(&model, &lattice, &state, &options, None).unwrap();
    let legacy = hb::solve_accelerated(&Legacy(&model), &lattice, &state, &options, None).unwrap();
    assert!(
        stable.statistics.admitted_workspace_bytes > legacy.statistics.admitted_workspace_bytes
    );
    let mut limits = options.limits.clone();
    limits.maximum_workspace_bytes = stable.statistics.admitted_workspace_bytes - 1;
    model.calls.set(0);
    assert_eq!(
        hb::project_accelerated(&model, &lattice, &state, TransformBackend::Fft, &limits)
            .unwrap_err(),
        Error::Budget
    );
    assert_eq!(model.calls.get(), 0);
}
struct Missing;
impl DaeModel for Missing {
    fn dimension(&self) -> usize {
        2
    }
    fn linear_state_probes(&self) -> Result<Vec<LinearStateProbe>> {
        Ok(vec![LinearStateProbe::difference(1, 0)])
    }
    fn charge(&self, _: &[f64], out: &mut [f64]) -> Result<()> {
        out.fill(0.);
        Ok(())
    }
    fn current(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
        panic!("probe capability may not silently fall back")
    }
}
#[test]
fn missing_probe_current_and_jacobian_never_silently_fall_back() {
    assert!(matches!(
        Missing.current_with_probes(&[0.; 2], &[0.], &mut [0.; 2]),
        Err(Error::Unsupported(_))
    ));
    let lattice = Lattice::new(vec![1.], vec![1], 2).unwrap();
    let state = Spectrum::zeros(2, &lattice).unwrap();
    assert!(matches!(
        hb::project_accelerated(
            &Missing,
            &lattice,
            &state,
            TransformBackend::Fft,
            &Default::default()
        ),
        Err(Error::Unsupported(_))
    ));
    assert!(
        LinearStateProbe {
            positive: None,
            negative: None
        }
        .validate(2)
        .is_err()
    );
    assert!(
        LinearStateProbe {
            positive: Some(StateProbeTerm {
                state: 0,
                factor: 0.
            }),
            negative: None
        }
        .validate(2)
        .is_err()
    );
    assert_eq!(
        metaclaw_circuit::state_probes::validate_probes(
            &vec![LinearStateProbe::difference(1, 0); 1025],
            2
        ),
        Err(Error::Budget)
    );
    struct NoJacobian;
    impl DaeModel for NoJacobian {
        fn dimension(&self) -> usize {
            2
        }
        fn linear_state_probes(&self) -> Result<Vec<LinearStateProbe>> {
            Missing.linear_state_probes()
        }
        fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
            Missing.charge(x, out)
        }
        fn current(&self, _: &[f64], _: &mut [f64]) -> Result<()> {
            panic!("no legacy current fallback")
        }
        fn current_with_probes(&self, _: &[f64], _: &[f64], out: &mut [f64]) -> Result<()> {
            out.fill(0.);
            Ok(())
        }
        fn analytic_jacobian_with_probes(
            &self,
            _: &[f64],
            _: &[f64],
        ) -> Result<Option<JacobianEntries>> {
            Ok(None)
        }
    }
    assert!(matches!(
        hb::project_accelerated(
            &NoJacobian,
            &lattice,
            &state,
            TransformBackend::Fft,
            &Default::default()
        ),
        Err(Error::Unsupported(_))
    ));
}
fn core_state() -> [f64; 14] {
    [
        0.2, 0.75, 0., 0., 0.2, 0.2, 0.75, 0.75, 0., 0.200002, 0., 0.001, 0.001, 0.,
    ]
}
fn network(parameters: StandardVbicParameters) -> Network {
    Network {
        node_count: 4,
        elements: vec![Element::StandardVbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(parameters),
            ambient_temperature_k: 298.15,
        }],
    }
}
#[test]
fn all_four_profiles_share_current_heat_and_jacobian_probe_primals() {
    for compatibility in [
        Bfq790CompatibilityProfile::LiteralCommittee12,
        Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
    ] {
        for thermal in [
            ThermalProfile::Isothermal,
            ThermalProfile::SelfHeatingCard2015,
        ] {
            let parameters = compatibility.parameters(thermal);
            let mut x = core_state();
            if thermal == ThermalProfile::SelfHeatingCard2015 {
                x[13] = 10.;
            }
            let legacy = parameters.evaluate(&x, 298.15).unwrap();
            let z = x[9] - x[4];
            let same = parameters
                .evaluate_slices_with_rbp_probe(x[..4].try_into().unwrap(), &x[4..], 298.15, z)
                .unwrap();
            assert_eq!(same.current, legacy.current);
            assert_eq!(same.current_jacobian, legacy.current_jacobian);
            assert_eq!(same.charge, legacy.charge);
            assert_eq!(same.charge_jacobian, legacy.charge_jacobian);
            assert_eq!(same.dissipated_power_w, legacy.dissipated_power_w);
            let shifted = parameters
                .evaluate_slices_with_rbp_probe(
                    x[..4].try_into().unwrap(),
                    &x[4..],
                    298.15,
                    z + 5e-15,
                )
                .unwrap();
            let g = -shifted.current_jacobian[9][4];
            let expected_heat = g * ((z + 5e-15) * (z + 5e-15) - z * z);
            assert!(
                (shifted.dissipated_power_w - legacy.dissipated_power_w - expected_heat).abs()
                    <= 1e-12 * legacy.dissipated_power_w.abs() + 1e-18
            );
            assert_eq!(shifted.charge, legacy.charge);
            let model = network(parameters);
            let probes = model.linear_state_probes().unwrap();
            assert_eq!(probes, [LinearStateProbe::difference(9, 4)]);
            let mut f = [0.; 14];
            model.current_with_probes(&x, &[z + 5e-15], &mut f).unwrap();
            assert_eq!(f.as_slice(), shifted.current);
            assert!(model.current_with_probes(&x, &[f64::NAN], &mut f).is_err());
            assert!(model.current_with_probes(&x, &[0., 0.], &mut f).is_err());
        }
    }
}
#[test]
fn temperature_dependent_probe_jacobian_matches_simultaneous_state_and_probe_perturbation() {
    let p = StandardVbicParameters::bfq790_2015(ThermalProfile::SelfHeatingCard2015);
    let mut values = p
        .parameter_audit()
        .unwrap()
        .into_iter()
        .map(|p| (p.name, p.resolved))
        .collect::<std::collections::BTreeMap<_, _>>();
    values.insert("XRBP".into(), 0.7);
    let model = network(StandardVbicParameters {
        card: StandardCard::Literal {
            identity: "manufactured nonzero-XRBP derivative fixture".into(),
            parameters: values,
        },
        thermal_profile: ThermalProfile::SelfHeatingCard2015,
        numerical_region: None,
    });
    let mut x = core_state();
    x[13] = 10.;
    let probe = model.linear_state_probes().unwrap()[0];
    let z = probe.evaluate(&x).unwrap() + 5e-15;
    let entries = model
        .analytic_jacobian_with_probes(&x, &[z])
        .unwrap()
        .unwrap();
    let mut g = vec![vec![0.; 14]; 14];
    for (r, c, v) in entries.current {
        g[r][c] += v;
    }
    for (column, _) in x.iter().enumerate() {
        let h = 1e-6;
        let mut plus = x;
        let mut minus = x;
        plus[column] += h;
        minus[column] -= h;
        let dz = if column == 9 {
            h
        } else if column == 4 {
            -h
        } else {
            0.
        };
        let mut a = [0.; 14];
        let mut b = [0.; 14];
        model.current_with_probes(&plus, &[z + dz], &mut a).unwrap();
        model
            .current_with_probes(&minus, &[z - dz], &mut b)
            .unwrap();
        for (row, (a, b)) in a.iter().zip(&b).enumerate() {
            let fd = (a - b) / (2. * h);
            let floor = if row == 13 { 1e-7 } else { 1e-9 };
            assert!(
                (fd - g[row][column]).abs() <= 1e-6 * fd.abs().max(g[row][column].abs()) + floor,
                "row{row}/col{column}: {fd} vs {}",
                g[row][column]
            );
        }
    }
}
#[test]
fn scaled_tied_multidevice_and_termination_wrappers_preserve_probe_roster_and_scales() {
    let p = StandardVbicParameters::bfq790_2015(ThermalProfile::Isothermal);
    let mut core = network(p.clone());
    core.elements.push(Element::StandardVbic {
        terminals: [Some(0), Some(1), Some(2), Some(2)],
        parameters: Box::new(p),
        ambient_temperature_k: 298.15,
    });
    let mut x = core_state().to_vec();
    x.extend_from_slice(&core_state()[4..]);
    assert_eq!(
        core.linear_state_probes().unwrap(),
        [
            LinearStateProbe::difference(9, 4),
            LinearStateProbe::difference(19, 14)
        ]
    );
    let mut states = vec![2.; 24];
    states[4] = 3.;
    states[9] = 5.;
    let model = ScaledModel {
        model: core,
        state_scales: states.clone(),
        equation_scales: vec![0.05; 24],
    };
    let scaled: Vec<_> = x.iter().zip(&states).map(|(v, s)| v / s).collect();
    let probes = model.linear_state_probes().unwrap();
    let values: Vec<_> = probes
        .iter()
        .map(|p| p.evaluate(&scaled).unwrap())
        .collect();
    let mut physical = vec![0.; 24];
    let mut normalized = vec![0.; 24];
    model
        .model
        .current_with_probes(&x, &values, &mut physical)
        .unwrap();
    model
        .current_with_probes(&scaled, &values, &mut normalized)
        .unwrap();
    for (a, b) in physical.iter().zip(&normalized) {
        assert!((a / 0.05 - b).abs() < 1e-12);
    }
    let source = Termination {
        port: Port {
            positive: 0,
            negative: Some(2),
        },
        branches: vec![Branch::SeriesRl {
            ohms: 50.,
            henries: 1e-6,
        }],
    };
    let load = Termination {
        port: Port {
            positive: 1,
            negative: Some(2),
        },
        branches: vec![Branch::Resistor { ohms: 50. }],
    };
    let terminated = TerminatedModel {
        circuit: &model,
        source: &source,
        load: &load,
    };
    assert_eq!(terminated.linear_state_probes().unwrap(), probes);
    let mut full = scaled;
    full.push(0.001);
    let mut f = vec![0.; 25];
    terminated
        .current_with_probes(&full, &values, &mut f)
        .unwrap();
    let j = terminated
        .analytic_jacobian_with_probes(&full, &values)
        .unwrap()
        .unwrap();
    assert_eq!(j.dimension, 25);
    assert!(f.iter().all(|v| v.is_finite()));
}
#[test]
fn passive_em_wrapper_forwards_probes_without_widening_frequency_admission() {
    let core = Stiff::new(0.);
    let block = PassiveStateSpace {
        ports: 1,
        states: 0,
        a: vec![],
        b: vec![],
        c: vec![],
        d: vec![0.1],
        e: vec![0.],
        storage: vec![],
        state_units: vec![],
        minimum_hz: 1.,
        maximum_hz: 10.,
        dc_valid: true,
    };
    let binding = Binding {
        geometry_id: "probe test".into(),
        extraction_id: "constant passive conductance".into(),
        circuit_id: "manufactured stiff branch".into(),
        port_names: vec!["p".into()],
        reference_planes: vec!["terminal".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    };
    let model = CoupledModel::new(
        core,
        block,
        vec![TerminalPair {
            positive: 0,
            negative: None,
        }],
        binding,
        &[1.],
    )
    .unwrap();
    assert_eq!(
        model.linear_state_probes().unwrap(),
        [LinearStateProbe::difference(1, 0)]
    );
    let mut f = [0.; 2];
    model
        .current_with_probes(&[0.2, 0.2], &[1e-12], &mut f)
        .unwrap();
    assert!((f[0] - 0.22).abs() < 1e-15);
    assert!((f[1] - 2e-9).abs() < 1e-21);
    assert_eq!(
        model
            .analytic_jacobian_with_probes(&[0.2, 0.2], &[1e-12])
            .unwrap()
            .unwrap()
            .dimension,
        2
    );
    assert!(model.admit_frequencies(&[11.]).is_err());
    assert!(model.admit_time_domain().is_err());
}
#[test]
fn original_ihp_facade_has_no_new_probe_or_request_fields() {
    let p = IhpRecipe::default().resolve().unwrap();
    let model = Network {
        node_count: 4,
        elements: vec![Element::Vbic {
            terminals: [Some(0), Some(1), Some(2), Some(3)],
            parameters: Box::new(p),
            ambient_temperature_k: 300.15,
        }],
    };
    assert!(model.linear_state_probes().unwrap().is_empty());
    let x = model.initial_state(&[1.2, 0.85, 0., 0.]).unwrap();
    let mut a = vec![0.; x.len()];
    let mut b = a.clone();
    model.current(&x, &mut a).unwrap();
    model.current_with_probes(&x, &[], &mut b).unwrap();
    assert_eq!(a, b);
    let a = model.analytic_jacobian(&x).unwrap().unwrap();
    let b = model
        .analytic_jacobian_with_probes(&x, &[])
        .unwrap()
        .unwrap();
    assert_eq!(a.current, b.current);
    assert_eq!(a.charge, b.charge);
    let value = serde_json::to_value(AcceleratedOptions::default()).unwrap();
    assert!(value.get("stable_probes").is_none());
}
