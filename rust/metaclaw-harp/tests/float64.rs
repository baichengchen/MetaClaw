#[path = "support/float64_fixture.rs"]
mod support;
use metaclaw_harp::{
    Error,
    float64::{
        executor::Direct,
        hybrid::{Hybrid, Plan},
    },
    local_coupling::hybrid::HybridError,
};
use support::Fixture;
fn fixture() -> Fixture {
    Fixture::parse(include_str!("fixtures/hybrid-cpu-oracle-01.json"))
}
#[test]
fn first_rank_one_step_retains_full_double_precision() {
    let f = fixture();
    let c = f.config(false);
    let mut d = Direct::new(c, 1 << 20).unwrap();
    d.advance(1, || false).unwrap();
    let beta = c
        .indices
        .iter()
        .zip(c.g)
        .fold(0., |s, (&i, &g)| s + c.coefficients.cb[i] * g * g);
    let current = c.pulse[0] / (50. + 0.5 * beta);
    for (j, &i) in c.indices.iter().enumerate() {
        let exact = c.coefficients.cb[i] * c.g[j] * current;
        assert_eq!(d.state().e[i].to_bits(), exact.to_bits());
        assert_ne!(exact, (exact as f32) as f64);
    }
    assert_eq!(d.state().port[2], current);
}
#[test]
fn direct_local_full_and_identity_projection_reset_fresh() {
    let f = fixture();
    let plan = Plan::prepare(f.config(true), &f.local, &f.loss).unwrap();
    let n = f.local.len();
    let mut basis = vec![0.; n * n];
    for i in 0..n {
        basis[i * n + i] = 1.;
    }
    let maps = plan.project(&basis, n).unwrap();
    let mut full = Hybrid::new(&plan, None, 1 << 20).unwrap();
    let mut reduced = Hybrid::new(&plan, Some(&maps), 1 << 20).unwrap();
    full.advance(12, || false).unwrap();
    reduced.advance(12, || false).unwrap();
    for (a, b) in full.state().e.iter().zip(&reduced.state().e) {
        assert!((a - b).abs() < 1e-18);
    }
    let saved = full.state().clone();
    full.reset();
    assert_eq!(full.state().completed_steps, 0);
    full.advance(12, || false).unwrap();
    assert_eq!(full.state(), &saved);
    let mut direct = Direct::new(f.config(false), 1 << 20).unwrap();
    let mut calls = 0;
    assert_eq!(
        direct
            .advance(12, || {
                calls += 1;
                calls > 3
            })
            .unwrap(),
        3
    );
    assert_eq!(direct.state().completed_steps, 3);
    direct.reset();
    direct.advance(12, || false).unwrap();
    let saved = direct.state().clone();
    direct.reset();
    direct.advance(12, || false).unwrap();
    assert_eq!(direct.state(), &saved);
}
#[test]
fn full_basis_map_uses_original_fp64_source() {
    let f = fixture();
    let plan = Plan::prepare(f.config(true), &f.local, &f.loss).unwrap();
    let maps = plan
        .project(&f.basis, f.raw["rank"].as_u64().unwrap() as usize)
        .unwrap();
    assert_eq!(maps.source_map().len(), 3);
    assert!(
        maps.source_map()
            .iter()
            .any(|&x| x != 0. && (x as f32) as f64 != x)
    );
}
#[test]
fn refuses_local_cpml_observer_source_and_resource_mismatch() {
    let mut f = fixture();
    assert!(matches!(
        Direct::new(f.config(false), 1),
        Err(Error::Overflow)
    ));
    let q = f.local[0];
    let (component, coords) = f.layout.decode(q, true);
    let axis = (component + 1) % 3;
    let row = f.layout.profile_row(axis, coords[axis] + 1, true);
    f.profiles[3 * row + 1] = 1e-60;
    assert!(matches!(
        Plan::prepare(f.config(true), &f.local, &f.loss),
        Err(HybridError::LocalCpml)
    ));
    f.profiles[3 * row + 1] = 0.;
    f.obs[0] = q;
    assert!(matches!(
        Plan::prepare(f.config(true), &f.local, &f.loss),
        Err(HybridError::ObserverOverlap)
    ));
    let f = fixture();
    let mut c = f.config(true);
    c.resistance = 75.;
    assert!(matches!(
        Plan::prepare(c, &f.local, &f.loss),
        Err(HybridError::UnsupportedPort)
    ));
    let mut loss = f.loss.clone();
    loss[f.local[0]] += 0.001;
    assert!(matches!(
        Plan::prepare(f.config(true), &f.local, &loss),
        Err(HybridError::GeometryBinding)
    ));
}
#[test]
fn nonfinite_poison_requires_reset() {
    let f = fixture();
    let c = f.config(false);
    let mut d = Direct::new(c, 1 << 20).unwrap();
    let electric: Vec<_> = f
        .pec
        .iter()
        .enumerate()
        .map(|(i, &pec)| {
            if pec != 0 {
                0.
            } else if i % 2 == 0 {
                f64::MAX
            } else {
                -f64::MAX
            }
        })
        .collect();
    d.initialize(
        &electric,
        &vec![0.; f.layout.count(false)],
        &vec![0.; 2 * f.layout.count(true)],
        &vec![0.; 2 * f.layout.count(false)],
    )
    .unwrap();
    assert_eq!(d.advance(12, || false), Err(Error::NonFinite));
    assert!(d.failed());
    assert_eq!(d.advance(0, || false), Err(Error::InvalidClock));
    d.reset();
    assert!(!d.failed());
    assert_eq!(d.state().completed_steps, 0);
}

#[test]
fn factors_reuse_only_exact_local_operator_without_reusing_fields() {
    let f = fixture();
    let first = Plan::prepare(f.config(true), &f.local, &f.loss).unwrap();
    let cached = first.preparation();
    let repeated =
        Plan::prepare_with_cache(f.config(true), &f.local, &f.loss, Some(&cached)).unwrap();
    assert!(repeated.reused_factors());
    assert!(cached.shares_factor_storage(&repeated.preparation()));
    let mut a = Hybrid::new(&first, None, 1 << 20).unwrap();
    a.advance(12, || false).unwrap();
    let mut b = Hybrid::new(&repeated, None, 1 << 20).unwrap();
    assert_eq!(b.state().completed_steps, 0);
    b.advance(12, || false).unwrap();
    assert_eq!(a.state(), b.state());
    let mut changed = fixture();
    changed.g[0] *= 1.0000000000000002;
    assert!(matches!(
        Plan::prepare_with_cache(
            changed.config(true),
            &changed.local,
            &changed.loss,
            Some(&cached)
        ),
        Err(HybridError::FactorBinding)
    ));
    // Source samples are dynamic input, not a Schur coefficient. Reuse factors
    // while retaining the new waveform; the resulting fields must differ.
    let mut changed = fixture();
    changed.pulse[0] *= 2.;
    let plan = Plan::prepare_with_cache(
        changed.config(true),
        &changed.local,
        &changed.loss,
        Some(&cached),
    )
    .unwrap();
    let mut c = Hybrid::new(&plan, None, 1 << 20).unwrap();
    c.advance(12, || false).unwrap();
    assert_ne!(a.state(), c.state());
}

#[test]
fn resident_native_session_resets_every_query_and_cannot_publish_cancelled_arrays() {
    use metaclaw_harp::float64::session::Session;
    let f = fixture();
    let plan = Plan::prepare(f.config(true), &f.local, &f.loss).unwrap();
    let maps = plan.project(&f.basis, 3).unwrap();
    for local in [0, 1, 2] {
        let mut s = match local {
            0 => Session::direct(f.config(false), 1 << 20),
            1 => Session::local(&plan, None, 1 << 20),
            _ => Session::local(&plan, Some(&maps), 1 << 20),
        }
        .unwrap();
        let first = s.evaluate(|| false).unwrap();
        let state = s.state().clone();
        let mut count = 0;
        assert!(
            s.evaluate(|| {
                count += 1;
                count > 3
            })
            .unwrap_err()
            .contains("cancelled after 3")
        );
        assert_eq!(s.completed_solves(), 1);
        assert_eq!(s.attempted_solves(), 2);
        let fresh = s.evaluate(|| false).unwrap();
        assert_eq!(s.state(), &state);
        for key in [
            "frequencies_hz",
            "voltage",
            "current",
            "source_voltage",
            "s11",
            "impedance_ohm",
            "impedance_pole",
            "excitation_valid",
            "observer_dft",
            "observer_samples",
        ] {
            assert_eq!(first[key], fresh[key], "{key}");
        }
        assert_eq!(fresh["native"]["fresh_solve_count"], 2);
        assert_eq!(fresh["native"]["attempted_solve_count"], 3);
        s.close();
        assert!(s.evaluate(|| false).is_err());
    }
}
