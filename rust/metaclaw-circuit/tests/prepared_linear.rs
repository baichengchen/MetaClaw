use metaclaw_circuit::{DaeModel, Error, Result, linear::*, network::*, numerics::NewtonOptions};
use num_complex::Complex64;

fn rc(ohms: f64) -> Network {
    Network {
        node_count: 1,
        elements: vec![
            Element::Resistor {
                positive: Some(0),
                negative: None,
                ohms,
            },
            Element::Capacitor {
                positive: Some(0),
                negative: None,
                farads: 1e-9,
            },
        ],
    }
}

#[test]
fn prepared_rc_reuses_factor_and_matches_closed_form() {
    let model = rc(1000.);
    let options = NewtonOptions::default();
    let point = operating_point(&model, &[0.], &[0.], &options).unwrap();
    let mut prepared =
        PreparedLinearSession::with_backend(&model, &point, &options, LinearBackend::Sparse)
            .unwrap();
    for f in [1e3, 1e5, 1e6] {
        for source in [Complex64::new(0.001, 0.), Complex64::new(0.002, -0.001)] {
            let response = prepared.response(f, &[source]).unwrap();
            let exact = source / Complex64::new(0.001, std::f64::consts::TAU * f * 1e-9);
            assert!((response[0] - exact).norm() / exact.norm() < 1e-10);
        }
    }
    let stats = prepared.statistics();
    assert!(stats.analytic_derivatives);
    assert_eq!(stats.linearizations, 1);
    assert_eq!(stats.symbolic_analyses, 1);
    assert_eq!(stats.factorizations, 3);
    assert_eq!(stats.factorization_attempts, 3);
    assert_eq!(stats.successful_rhs, 6);
    let changed = rc(2000.);
    let changed_point = operating_point(&changed, &[0.], &[0.], &options).unwrap();
    let mut changed_session =
        PreparedLinearSession::new(&changed, &changed_point, &options).unwrap();
    let changed_response = changed_session
        .response(1e3, &[Complex64::new(0.001, 0.)])
        .unwrap();
    let prior = prepared
        .response(1e3, &[Complex64::new(0.001, 0.)])
        .unwrap();
    assert!((changed_response[0] - prior[0]).norm() > 0.5);
}

struct Covered(Network);
impl DaeModel for Covered {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn charge(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.0.charge(x, y)
    }
    fn current(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.0.current(x, y)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        if f.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            Err(Error::Unsupported("coverage".into()))
        } else {
            Ok(())
        }
    }
}
#[test]
fn prepared_bias_coverage_and_failed_rhs_are_checked() {
    let model = Covered(rc(1000.));
    let options = NewtonOptions::default();
    let mut point = operating_point(&model, &[0.], &[0.], &options).unwrap();
    let mut session = PreparedLinearSession::new(&model, &point, &options).unwrap();
    session.response(1e6, &[Complex64::new(1., 0.)]).unwrap();
    assert!(session.response(1e7, &[Complex64::new(1., 0.)]).is_err());
    assert!(
        session
            .response(1e6, &[Complex64::new(f64::NAN, 0.)])
            .is_err()
    );
    assert!(session.response(1e6, &[]).is_err());
    assert_eq!(session.statistics().factorizations, 1);
    assert_eq!(session.statistics().successful_rhs, 1);
    point.state[0] = 1.;
    assert!(PreparedLinearSession::new(&model, &point, &options).is_err());
}

#[test]
fn sparse_dc_reuses_graph_and_preserves_the_nonlinear_root() {
    let model = Network {
        node_count: 1,
        elements: vec![Element::CubicResistor {
            positive: Some(0),
            negative: None,
            linear_s: 0.1,
            cubic_a_v3: 0.2,
        }],
    };
    let options = NewtonOptions::default();
    let dense = operating_point(&model, &[0.5], &[0.], &options).unwrap();
    let (sparse, stats) =
        operating_point_with_backend(&model, &[0.5], &[0.], &options, LinearBackend::Sparse)
            .unwrap();
    assert!((dense.state[0] - sparse.state[0]).abs() < 1e-8);
    assert!(sparse.residual_norm < 1e-9);
    assert_eq!(stats.symbolic_analyses, 1);
    assert!(stats.numeric_factorizations > 1);
}
