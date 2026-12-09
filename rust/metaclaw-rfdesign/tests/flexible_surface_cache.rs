use metaclaw_rfdesign::flexible_surface::{
    C, compile,
    operator::Local,
    pair_cache::{Cache, Signature},
};
use std::cell::Cell;
#[test]
fn rigid_cache_owns_physics_signs_lru_and_original_zero_capacity_semantics() {
    let d = compile::compile(&compile::Config {
        max_step_m: 0.02,
        ..Default::default()
    })
    .unwrap();
    let signature = Signature {
        frequency_hz: 2.4e9,
        epsilon_r: C(1., 0.),
        order: 4,
        policy: "fixed_reference:static_extraction_direct_far_64diam_v2".into(),
    };
    let calls = Cell::new(0);
    let mut evaluator = |_: &_, _: usize, s: &[usize], _: f64, _: C, _: usize| {
        calls.set(calls.get() + 1);
        Ok(Local {
            source_count: s.len(),
            electric: vec![C(1., 2.); 9 * s.len()],
            magnetic: vec![C(3., 4.); 9 * s.len()],
            curl: vec![C(5., 6.); 9 * s.len()],
        })
    };
    let mut cache = Cache::new(4096 * 2);
    let a = cache
        .evaluate(
            &d.basis,
            0,
            &[0],
            signature.clone(),
            false,
            &mut evaluator,
            &|| false,
        )
        .unwrap();
    let b = cache
        .evaluate(
            &d.basis,
            0,
            &[0],
            signature.clone(),
            false,
            &mut evaluator,
            &|| false,
        )
        .unwrap();
    assert_eq!(a.electric, b.electric);
    assert_eq!(calls.get(), 1);
    assert_eq!(cache.diagnostics().hits, 1);
    let mut moved = d.basis.clone();
    for t in &mut moved.triangle_vertices_m {
        for p in t {
            *p = [-p[1] + 0.01, p[0] - 0.02, p[2] + 0.03];
        }
    }
    for n in &mut moved.normals {
        *n = [-n[1], n[0], n[2]];
    }
    let c = cache
        .evaluate(
            &moved,
            0,
            &[0],
            signature.clone(),
            false,
            &mut evaluator,
            &|| false,
        )
        .unwrap();
    assert_eq!(c.electric, a.electric);
    assert_eq!(calls.get(), 1);
    moved.triangle_signs[0][0] *= -1.;
    let flipped = cache
        .evaluate(
            &moved,
            0,
            &[0],
            signature.clone(),
            false,
            &mut evaluator,
            &|| false,
        )
        .unwrap();
    assert_eq!(flipped.electric[1], a.electric[1] * -1.);
    assert_eq!(flipped.electric[0], a.electric[0]);
    let mut changed = signature.clone();
    changed.frequency_hz = 3e9;
    assert!(
        cache
            .evaluate(&d.basis, 0, &[0], changed, false, &mut evaluator, &|| false)
            .is_err()
    );
    assert!(
        cache
            .evaluate(
                &d.basis,
                0,
                &[0],
                signature.clone(),
                false,
                &mut evaluator,
                &|| true
            )
            .is_err()
    );
    cache
        .evaluate(
            &d.basis,
            0,
            &[1, 4, 7],
            signature.clone(),
            false,
            &mut evaluator,
            &|| false,
        )
        .unwrap();
    assert!(cache.diagnostics().retained_entries <= 2);
    let mut empty = Cache::new(0);
    let before = calls.get();
    for _ in 0..2 {
        empty
            .evaluate(
                &d.basis,
                0,
                &[0],
                signature.clone(),
                false,
                &mut evaluator,
                &|| false,
            )
            .unwrap();
    }
    assert_eq!(calls.get(), before + 2);
    assert_eq!(empty.diagnostics().retained_entries, 0);
}
