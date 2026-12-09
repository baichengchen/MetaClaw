//! Paired original repeated-FD/dense vs prepared analysis. Run in release mode.
use metaclaw_circuit::{DaeModel, Result, linear::*, network::*, numerics::NewtonOptions};
use num_complex::Complex64;
use serde_json::json;
use std::time::Instant;

struct FiniteDifference<'a>(&'a Network);
impl DaeModel for FiniteDifference<'_> {
    fn linear_state_probes(&self) -> Result<Vec<metaclaw_circuit::LinearStateProbe>> {
        if !self.0.linear_state_probes()?.is_empty() {
            return Err(metaclaw_circuit::Error::Unsupported(
                "finite-difference benchmark wrapper has no probe-aware derivative contract".into(),
            ));
        }
        Ok(Vec::new())
    }

    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn charge(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.0.charge(x, y)
    }
    fn current(&self, x: &[f64], y: &mut [f64]) -> Result<()> {
        self.0.current(x, y)
    }
}
fn fixture() -> Network {
    let mut elements = Vec::new();
    for i in 0..32 {
        elements.push(Element::Resistor {
            positive: Some(i),
            negative: None,
            ohms: 1000.,
        });
        elements.push(Element::Capacitor {
            positive: Some(i),
            negative: None,
            farads: 1e-10 * (1. + i as f64 / 32.),
        });
        if i > 0 {
            elements.push(Element::Resistor {
                positive: Some(i),
                negative: Some(i - 1),
                ohms: 200.,
            });
        }
    }
    Network {
        node_count: 32,
        elements,
    }
}
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let model = fixture();
    let reference = FiniteDifference(&model);
    let options = NewtonOptions::default();
    let frequencies: Vec<_> = (0..64)
        .map(|i| 10f64.powf(3. + 6. * i as f64 / 63.))
        .collect();
    let sources: Vec<_> = [0, 10, 20, 31]
        .into_iter()
        .map(|i| {
            let mut s = vec![Complex64::new(0., 0.); 32];
            s[i] = Complex64::new(0.001, 0.);
            s
        })
        .collect();
    let mut pairs = Vec::new();
    for pair in 0..6 {
        let run_reference = || -> Result<_> {
            let start = Instant::now();
            let point = operating_point(&reference, &[0.; 32], &[0.; 32], &options)?;
            let mut values = Vec::new();
            for f in &frequencies {
                for s in &sources {
                    values.push(small_signal(&reference, &point, *f, s, &options)?);
                }
            }
            Ok((start.elapsed().as_secs_f64(), values))
        };
        let run_prepared = |backend| -> Result<_> {
            let start = Instant::now();
            let point = operating_point(&model, &[0.; 32], &[0.; 32], &options)?;
            let mut session =
                PreparedLinearSession::with_backend(&model, &point, &options, backend)?;
            let mut values = Vec::new();
            for f in &frequencies {
                values.extend(session.responses(*f, &sources)?);
            }
            Ok((
                start.elapsed().as_secs_f64(),
                values,
                session.statistics().clone(),
            ))
        };
        let (old, new, sparse) = if pair % 2 == 0 {
            let old = run_reference()?;
            let new = run_prepared(LinearBackend::Dense)?;
            (old, new, run_prepared(LinearBackend::Sparse)?)
        } else {
            let sparse = run_prepared(LinearBackend::Sparse)?;
            let new = run_prepared(LinearBackend::Dense)?;
            (run_reference()?, new, sparse)
        };
        let mut max_error = 0f64;
        let mut sparse_max_error = 0f64;
        for (a, b) in old.1.iter().zip(&sparse.1) {
            let difference = a
                .iter()
                .zip(b)
                .fold(0f64, |v, (a, b)| v.hypot((*a - *b).norm()));
            let scale = a.iter().fold(0f64, |v, z| v.hypot(z.norm()));
            sparse_max_error = sparse_max_error.max(difference / scale.max(f64::MIN_POSITIVE));
        }
        for (a, b) in old.1.iter().zip(&new.1) {
            let difference = a
                .iter()
                .zip(b)
                .fold(0f64, |v, (a, b)| v.hypot((*a - *b).norm()));
            let scale = a.iter().fold(0f64, |v, z| v.hypot(z.norm()));
            max_error = max_error.max(difference / scale.max(f64::MIN_POSITIVE));
        }
        assert!(max_error <= 1e-8, "frozen comparison failed: {max_error}");
        assert!(
            sparse_max_error <= 1e-8,
            "frozen sparse comparison failed: {sparse_max_error}"
        );
        assert_eq!(new.2.linearizations, 1);
        assert_eq!(new.2.factorizations, 64);
        assert_eq!(new.2.successful_rhs, 256);
        assert_eq!(sparse.2.symbolic_analyses, 1);
        assert_eq!(sparse.2.factorizations, 64);
        assert_eq!(sparse.2.successful_rhs, 256);
        pairs.push(json!({"pair":pair,"cold":pair==0,"reference_first":pair%2==0,"reference_seconds":old.0,"prepared_seconds":new.0,"speedup":old.0/new.0,"max_relative_error":max_error,"statistics":new.2,"sparse_seconds":sparse.0,"sparse_speedup":old.0/sparse.0,"sparse_max_relative_error":sparse_max_error,"sparse_statistics":sparse.2}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"metaclaw.linear-optimization-benchmark/1","nodes":32,"frequencies":64,"rhs_per_frequency":4,"pairs":pairs,"includes":"bias,derivatives,factors,solves,residuals; excludes output serialization"})
        )?
    );
    Ok(())
}
