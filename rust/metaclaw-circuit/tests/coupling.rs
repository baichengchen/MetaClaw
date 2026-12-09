use metaclaw_circuit::{DaeModel, Result, coupling::*};
use num_complex::Complex64;
struct Core;
impl DaeModel for Core {
    fn dimension(&self) -> usize {
        2
    }
    fn charge(&self, _: &[f64], o: &mut [f64]) -> Result<()> {
        o.fill(0.);
        Ok(())
    }
    fn current(&self, _: &[f64], o: &mut [f64]) -> Result<()> {
        o.fill(0.);
        Ok(())
    }
}
fn block() -> PassiveStateSpace {
    // Series R=2 ohm/L=1 H: z=current, dz=v-2z, i=z.
    PassiveStateSpace {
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
    }
}
fn binding() -> Binding {
    Binding {
        geometry_id: "rl-coupon".into(),
        extraction_id: "exact-rl".into(),
        circuit_id: "pair".into(),
        port_names: vec!["differential".into()],
        reference_planes: vec!["ends".into()],
        reference_ohms: vec![50.],
        wave_convention: "power-rms:+jwt".into(),
    }
}
#[test]
fn causal_rl_response_and_differential_kcl() {
    let b = block();
    b.validate().unwrap();
    let f = 0.37;
    let expected = Complex64::new(1., 0.) / Complex64::new(2., std::f64::consts::TAU * f);
    assert!((b.admittance(f).unwrap()[0] - expected).norm() < 1e-14);
    let m = CoupledModel::new(
        Core,
        b,
        vec![TerminalPair {
            positive: 0,
            negative: Some(1),
        }],
        binding(),
        &[0., f],
    )
    .unwrap();
    let mut q = vec![0.; 3];
    let mut c = q.clone();
    m.charge(&[3., 1., 0.4], &mut q).unwrap();
    m.current(&[3., 1., 0.4], &mut c).unwrap();
    assert_eq!(q, vec![0., 0., 0.4]);
    assert!((c[0] - 0.4).abs() < 1e-14);
    assert_eq!(c[0] + c[1], 0.);
    assert!((c[2] + 1.2).abs() < 1e-14);
}
#[test]
fn certificate_coverage_and_wrong_extraction_refuse() {
    let mut b = block();
    b.a[0] = 1.;
    assert!(b.validate().is_err());
    let mut b = block();
    b.dc_valid = false;
    assert!(b.admit_frequencies(&[0.]).is_err());
    assert!(b.admit_frequencies(&[101.]).is_err());
    assert!(
        b.verify_sample(1., &[Complex64::new(3., 0.)], 1e-8)
            .is_err()
    );
}
#[test]
fn mixed_units_never_hide_an_active_port_in_a_storage_certificate() {
    let mut b = block();
    b.a[0] = -1e12;
    b.b[0] = 0.;
    b.c[0] = 0.;
    b.d[0] = -1e-6;
    assert!(b.validate().is_err());
    b.d[0] = 1e-6;
    assert!(b.validate().is_ok());
    b.e[0] = -1e-30;
    assert!(b.validate().is_err());
}
#[test]
fn unequal_reference_power_wave_conversion() {
    let s = vec![Complex64::default(); 4];
    let y = scattering_to_admittance(&s, &[25., 100.]).unwrap();
    assert!((y[0].re - 0.04).abs() < 1e-15);
    assert!((y[3].re - 0.01).abs() < 1e-15);
    assert_eq!(y[1], Complex64::default());
    assert!(scattering_to_admittance(&[Complex64::new(1.1, 0.)], &[50.]).is_err());
    assert!(scattering_to_admittance(&[Complex64::new(-1., 0.)], &[50.]).is_err());
}
