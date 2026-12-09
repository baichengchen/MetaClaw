use metaclaw_contracts::ApiError;
use metaclaw_lens::distant_screen::{self as screen, Precision, Surface};
use num_complex::Complex64 as C;
fn surface() -> Surface {
    Surface {
        size: [0.01, 0.015],
        origin: [0., 0., 0.],
        cells: [2, 3],
    }
}
#[test]
fn memory_and_bad_inputs_refuse_before_fft_work() {
    let correction = vec![[C::new(1., 0.); 3]; 16];
    assert!(
        screen::plane(
            &correction,
            surface(),
            4,
            0.1,
            60e9,
            [0., 0.],
            1.,
            Precision::Complex128,
            1,
            &mut || Ok(())
        )
        .is_err()
    );
    for (z, f, pad) in [(0., 60e9, 1.), (0.1, f64::NAN, 1.), (0.1, 60e9, 0.9)] {
        assert!(
            screen::plane(
                &correction,
                surface(),
                4,
                z,
                f,
                [0., 0.],
                pad,
                Precision::Complex128,
                1 << 20,
                &mut || Ok(())
            )
            .is_err()
        );
    }
    let (points, _, area) = surface().grid(4).unwrap();
    assert!(
        screen::direct(&points[..1], &points, &correction, area, 60e9, &mut || Ok(
            ()
        ))
        .is_err()
    );
}
#[test]
fn cancellation_interrupts_native_fft_and_a_fresh_call_stays_clean() {
    let mut correction = vec![[C::new(0., 0.); 3]; 64];
    correction[18][0] = C::new(1., 0.3);
    let mut calls = 0;
    let cancelled = screen::plane(
        &correction,
        surface(),
        8,
        0.2,
        60e9,
        [0., 0.],
        1.,
        Precision::Complex128,
        1 << 20,
        &mut || {
            calls += 1;
            if calls > 12 {
                Err(ApiError::invalid("cancel"))
            } else {
                Ok(())
            }
        },
    );
    assert!(cancelled.is_err());
    assert_eq!(calls, 13);
    let a = screen::plane(
        &correction,
        surface(),
        8,
        0.2,
        60e9,
        [0., 0.],
        1.,
        Precision::Complex128,
        1 << 20,
        &mut || Ok(()),
    )
    .unwrap();
    let b = screen::plane(
        &correction,
        surface(),
        8,
        0.2,
        60e9,
        [0., 0.],
        1.,
        Precision::Complex128,
        1 << 20,
        &mut || Ok(()),
    )
    .unwrap();
    assert_eq!(a.fields, b.fields);
    assert!(
        a.fields
            .iter()
            .all(|p| p[1] == C::new(0., 0.) && p[2] == C::new(0., 0.))
    );
    assert!(screen::sample(&a, &[[1., 0.]]).is_err());
}
