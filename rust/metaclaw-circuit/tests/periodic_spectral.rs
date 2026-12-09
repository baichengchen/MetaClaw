//! Finite manufactured references; no BFQ790 circuit/native/silicon qualification.
use metaclaw_circuit::{
    hb::{self, Fourier},
    periodic::{self, IntegrationMethod, ShootingOptions},
    periodic_spectral::*,
    *,
};
use num_complex::Complex64 as Z;
use std::cell::Cell;
struct BandRc {
    calls: std::rc::Rc<Cell<usize>>,
    band: f64,
    identity: Cell<u32>,
}
impl BandRc {
    fn new(band: f64) -> Self {
        Self {
            calls: std::rc::Rc::new(Cell::new(0)),
            band,
            identity: Cell::new(1),
        }
    }
}
impl DaeModel for BandRc {
    fn dimension(&self) -> usize {
        1
    }
    fn charge(&self, x: &[f64], q: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        q[0] = 0.2 * x[0];
        Ok(())
    }
    fn current(&self, x: &[f64], f: &mut [f64]) -> Result<()> {
        self.calls.set(self.calls.get() + 1);
        f[0] = x[0];
        Ok(())
    }
    fn analytic_jacobian(&self, _: &[f64]) -> Result<Option<JacobianEntries>> {
        Ok(Some(JacobianEntries {
            dimension: 1,
            charge: vec![(0, 0, 0.2)],
            current: vec![(0, 0, 1.)],
        }))
    }
    fn admit_time_domain(&self) -> Result<()> {
        Err(Error::Unsupported("finite periodic fixture only".into()))
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        finite(f)?;
        if f.iter().any(|f| f.abs() > self.band) {
            return Err(Error::Unsupported("fixture declared band".into()));
        }
        Ok(())
    }
    fn admit_periodic_reference(
        &self,
        c: &PeriodicReferenceContext,
    ) -> Result<Option<PeriodicReferenceAdmission>> {
        c.validate()?;
        if !matches!(
            c.method,
            IntegrationMethod::TrBdf2 | IntegrationMethod::ConstrainedTrBdf2
        ) {
            return Err(Error::Unsupported("fixture TRBDF2".into()));
        }
        if let Some(binding) = &c.physical_spectral {
            self.admit_frequencies(&binding.physical_frequencies_hz)?;
        } else {
            self.admit_frequencies(&[c.maximum_represented_frequency_hz()?])?;
        }
        Ok(Some(PeriodicReferenceAdmission::finite(
            c,
            vec![PeriodicModelContract {
                model_identity: "manufactured band-limited RC".into(),
                thermal_profile: "isothermal source-unit".into(),
                numerical_region: serde_json::json!({"source_unit":true}),
                maximum_admitted_frequency_hz: self.band,
                parameter_binding: c
                    .physical_spectral
                    .as_ref()
                    .map(|_| serde_json::json!({"identity":self.identity.get(),"C":0.2,"G":1.})),
            }],
        )?))
    }
}
fn controls() -> FiniteSpectralControls {
    FiniteSpectralControls {
        reported_modes: vec![vec![1]],
        maximum_audit_samples: 65536,
        maximum_audit_workspace_bytes: 512 * 1024 * 1024,
    }
}
fn options() -> ShootingOptions {
    let mut o = ShootingOptions::with_scales(vec![1.]);
    o.time.method = IntegrationMethod::TrBdf2;
    o.time.newton.absolute_tolerance = 1e-11;
    o.time.newton.relative_tolerance = 0.;
    o.newton = o.time.newton.clone();
    o.closure_tolerance = 1e-9;
    o.continuation_tolerance = 1e-9;
    o
}
fn spectra(order: usize, dc: f64) -> (hb::Lattice, hb::Spectrum, hb::Spectrum) {
    let limits = binding_limits();
    let l = hb::Lattice::new_accelerated(vec![1.], vec![order], 2, &limits).unwrap();
    let mut source = hb::Spectrum::zeros_accelerated(1, &l, &limits).unwrap();
    let mut x = source.clone();
    for k in [-1, 0, 1] {
        let s = if k == 0 {
            Z::new(dc, 0.)
        } else {
            Z::new(0.5, 0.)
        };
        source
            .set_accelerated(&l, &limits, 0, &[k], s.into())
            .unwrap();
        x.set_accelerated(
            &l,
            &limits,
            0,
            &[k],
            (s / Z::new(1., std::f64::consts::TAU * k as f64 * 0.2)).into(),
        )
        .unwrap();
    }
    (l, source, x)
}
#[test]
fn actual_three_grid_reference_separates_band_density_and_requires_fresh_tail_proof() {
    let m = BandRc::new(8.);
    let o = options();
    let (l, s, x) = spectra(3, 0.);
    let source = BoundPeriodicSource::from_hb(&m, &l, &s, 1., 64, &o.time, controls()).unwrap();
    assert_eq!(m.calls.get(), 0);
    let mut orbits = Vec::new();
    for steps in [64, 128, 256] {
        orbits.push(periodic::driven_pss(&m, &source, &[0.], 1., steps, &o).unwrap());
    }
    assert!(periodic::floquet(&m, &orbits[2], &o.time).is_err());
    let e = verify_orbits(&m, &mut orbits, &l, &x, &o.time).unwrap();
    assert!(e.all_finite_checks_passed);
    assert!(!e.continuous_spectral_tail_proved);
    assert_eq!(e.audits.len(), 3);
    assert!(
        e.actual_grids
            .iter()
            .all(|g| g.every_state_and_q_f_row_present)
    );
    let f = periodic::floquet(&m, &orbits[2], &o.time).unwrap();
    assert!((f.maximum_multiplier_magnitude - (-5f64).exp()).abs() < 1e-5);
    let json = serde_json::to_value(&orbits[2]).unwrap();
    let replay: periodic::PeriodicOrbit = serde_json::from_value(json).unwrap();
    assert!(
        periodic::floquet(&m, &replay, &o.time).is_err(),
        "deserializing cannot forge a private verified witness"
    );
    let mut stale = orbits[2].clone();
    stale.trajectory.states[1][0] += 1e-5;
    m.calls.set(0);
    assert!(periodic::floquet(&m, &stale, &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
    m.identity.set(2);
    m.calls.set(0);
    assert!(periodic::floquet(&m, &orbits[2], &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
    m.identity.set(1);
    let mut wrong_source = orbits.clone();
    wrong_source[0].source_samples[1][0] += 0.1;
    m.calls.set(0);
    assert!(verify_orbits(&m, &mut wrong_source, &l, &x, &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
    let mut wrong_stage = orbits[2].clone();
    wrong_stage.stage_source_samples[0][0] += 0.1;
    assert!(periodic::floquet(&m, &wrong_stage, &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
    m.calls.set(0);
    assert!(periodic::periodic_noise(&m, &orbits[2], 0.1, &[0], 0, &[], &o.time).is_err());
    assert_eq!(m.calls.get(), 0);
    assert!(periodic::transient(&m, &source, &[0.], 0., 1., 64, &o.time).is_err());
    let plain = |t: f64, out: &mut [f64]| {
        out[0] = (std::f64::consts::TAU * t).cos();
        Ok(())
    };
    assert!(
        periodic::driven_pss(&m, &plain, &[0.], 1., 64, &o).is_err(),
        "legacy strict grid-band policy unchanged"
    );
    assert!(
        periodic::PreparedPeriodicLinearization::new(&m, &orbits[2], &o.time).is_err(),
        "no C/G sideband admission for PAC/noise"
    );
}
#[test]
fn malformed_actual_binding_refuses_before_device_callbacks() {
    let unbounded = BandRc::new(f64::MAX);
    let (ul, us, _) = spectra(3, 0.);
    assert!(
        BoundPeriodicSource::from_hb(&unbounded, &ul, &us, 1., 64, &options().time, controls())
            .is_err()
    );
    assert_eq!(unbounded.calls.get(), 0);
    let m = BandRc::new(3000.);
    let o = options();
    let (l, s, _) = spectra(3, 0.);
    let source = BoundPeriodicSource::from_hb(&m, &l, &s, 1., 64, &o.time, controls()).unwrap();
    let base = source.binding().clone();
    for change in 0..7 {
        let mut bad = base.clone();
        match change {
            0 => bad.period_s = 2.,
            1 => bad.grids[2] = 127,
            2 => bad.harmonic_ids[0] = 999,
            3 => bad.source[0].im = 1.,
            4 => bad.physical_frequencies_hz[0] = 0.,
            5 => bad.state_scales[0] = 0.,
            _ => bad.equation_scales[0] = f64::NAN,
        };
        assert!(bad.validate().is_err());
    }
    let (over, s, _) = spectra(1023, 0.);
    assert!(
        BoundPeriodicSource::from_hb(&m, &over, &s, 1., 256, &o.time, controls()).is_err(),
        "fine1024 cannot strictly resolve harmonic1023"
    );
    assert_eq!(m.calls.get(), 0);
    let mut wrong = o.clone();
    wrong.time.state_scales = vec![2.];
    assert!(periodic::driven_pss(&m, &source, &[0.], 1., 64, &wrong).is_err());
    assert_eq!(m.calls.get(), 0);
    let mut tiny = base.clone();
    tiny.controls.maximum_audit_workspace_bytes = 1;
    assert!(audit_grid_size(&tiny, 3000.).is_err());
    assert_eq!(m.calls.get(), 0);
    assert!(audit_grid_size(&base, 1e9).is_err());
    assert_eq!(m.calls.get(), 0);
}
#[test]
fn large_order_is_optin_bounded_and_analytic_fft_matches_all_retained_modes() {
    for order in [511, 1023] {
        let limits = hb::AcceleratedLimits {
            maximum_order_per_axis: 1023,
            maximum_modes: 2047,
            maximum_unknowns: 4096,
            ..Default::default()
        };
        let m = BandRc::new(2000.);
        let l = hb::Lattice::new_accelerated(vec![1.], vec![order], 4, &limits).unwrap();
        let mut s = hb::Spectrum::zeros_accelerated(1, &l, &limits).unwrap();
        for k in [-1, 1] {
            s.set_accelerated(&l, &limits, 0, &[k], Fourier { re: 0.5, im: 0. })
                .unwrap();
        }
        let opt = hb::AcceleratedOptions {
            limits: limits.clone(),
            ..Default::default()
        };
        let report = hb::solve_accelerated(&m, &l, &s, &opt, None).unwrap();
        let solved = &report.solution.unwrap().spectrum;
        let modes = l.modes_accelerated(&limits).unwrap();
        for k in modes {
            let c = Z::from(solved.get_accelerated(&l, &limits, 0, &k).unwrap());
            let expected = if k[0].abs() == 1 {
                Z::new(0.5, 0.) / Z::new(1., std::f64::consts::TAU * k[0] as f64 * 0.2)
            } else {
                Z::new(0., 0.)
            };
            assert!((c - expected).norm() < 1e-9);
        }
        assert!(
            hb::project_accelerated(&m, &l, &s, hb::TransformBackend::DirectDft, &limits).is_err()
        );
        assert!(
            hb::Lattice::new_accelerated(vec![1.], vec![order], 4, &Default::default()).is_err()
        );
    }
}
#[test]
fn finite_em_reference_keeps_dc_band_and_exact_realization_binding() {
    use metaclaw_circuit::coupling::{Binding, CoupledModel, PassiveStateSpace, TerminalPair};
    let make = |maximum, dc| {
        let core = BandRc::new(8.);
        let calls = core.calls.clone();
        let m = CoupledModel::new(
            core,
            PassiveStateSpace {
                ports: 1,
                states: 0,
                a: vec![],
                b: vec![],
                c: vec![],
                d: vec![0.1],
                e: vec![0.],
                storage: vec![],
                state_units: vec![],
                minimum_hz: 0.1,
                maximum_hz: maximum,
                dc_valid: dc,
            },
            vec![TerminalPair {
                positive: 0,
                negative: None,
            }],
            Binding {
                geometry_id: "manufactured passive finite conductance".into(),
                extraction_id: "source-unit exact0.1S".into(),
                circuit_id: "manufactured RC".into(),
                port_names: vec!["p".into()],
                reference_planes: vec!["terminal".into()],
                reference_ohms: vec![50.],
                wave_convention: "power-rms:+jwt".into(),
            },
            &[1.],
        )
        .unwrap();
        (m, calls)
    };
    let o = options();
    let (l, s, mut x) = spectra(3, 0.);
    for (max, dc) in [(8., false), (2., true)] {
        let (m, calls) = make(max, dc);
        assert!(BoundPeriodicSource::from_hb(&m, &l, &s, 1., 64, &o.time, controls()).is_err());
        assert_eq!(calls.get(), 0);
    }
    let (mut m, calls) = make(8., true);
    let source = BoundPeriodicSource::from_hb(&m, &l, &s, 1., 64, &o.time, controls()).unwrap();
    assert!(m.admit_time_domain().is_err());
    assert!(m.admit_envelope().is_err());
    let limits = binding_limits();
    for k in [-1, 1] {
        x.set_accelerated(
            &l,
            &limits,
            0,
            &[k],
            (Z::new(0.5, 0.) / Z::new(1.1, std::f64::consts::TAU * k as f64 * 0.2)).into(),
        )
        .unwrap();
    }
    let mut orbits = Vec::new();
    for n in [64, 128, 256] {
        orbits.push(periodic::driven_pss(&m, &source, &[0.], 1., n, &o).unwrap());
    }
    assert!(
        verify_orbits(&m, &mut orbits, &l, &x, &o.time)
            .unwrap()
            .all_finite_checks_passed
    );
    assert!(periodic::floquet(&m, &orbits[2], &o.time).is_ok());
    m.binding.geometry_id.push_str(" changed");
    calls.set(0);
    assert!(periodic::floquet(&m, &orbits[2], &o.time).is_err());
    assert_eq!(calls.get(), 0);
    assert!(periodic::driven_pss(&m, &source, &[0.], 1., 64, &o).is_err());
    assert_eq!(calls.get(), 0);
}
