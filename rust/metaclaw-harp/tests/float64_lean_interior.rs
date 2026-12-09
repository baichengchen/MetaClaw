//! Host check of the lean FP64 Yee stages (HARP-048, `kernels = "lean_v1"`):
//! a cell with two identity CPML rows keeps zero histories, so a stage that
//! skips their read and write gives bit-identical fields.
use metaclaw_harp::{
    Layout,
    float64::{
        Coefficients, e_interior, h_interior, update_e_cell, update_e_decoded, update_h_cell,
        update_h_decoded,
    },
};

fn interior_e(t: usize, l: &Layout, c: &Coefficients<'_>) -> bool {
    let (component, q) = l.decode32(t, true);
    e_interior(component, q, l, c)
}
fn interior_h(t: usize, l: &Layout, c: &Coefficients<'_>) -> bool {
    let (a, q) = l.decode32(t, false);
    h_interior(a, q, l, c)
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct State {
    e: Vec<f64>,
    h: Vec<f64>,
    he: Vec<f64>,
    hh: Vec<f64>,
}

fn step(l: &Layout, c: &Coefficients<'_>, dt: f64, s: &mut State, lean: bool, inverse: Option<&[f64]>) {
    let (ne, nh) = (l.count(true), l.count(false));
    let mut next_h = s.h.clone();
    for (t, next) in next_h[..nh].iter_mut().enumerate() {
        let skip = lean && interior_h(t, l, c);
        let history = if skip { [0.; 2] } else { [s.hh[t], s.hh[nh + t]] };
        let out = if lean {
            let (a, q) = l.decode32(t, false);
            update_h_decoded(a, q, t, l, dt, c, &s.e, s.h[t], history, inverse, skip)
        } else {
            update_h_cell(t, l, dt, c, &s.e, s.h[t], history)
        };
        *next = out.value;
        if !skip {
            s.hh[t] = out.history[0];
            s.hh[nh + t] = out.history[1];
        }
    }
    s.h = next_h;
    let mut next_e = s.e.clone();
    for (t, next) in next_e[..ne].iter_mut().enumerate() {
        let skip = lean && interior_e(t, l, c);
        let history = if skip { [0.; 2] } else { [s.he[t], s.he[ne + t]] };
        let out = if lean {
            let (component, q) = l.decode32(t, true);
            update_e_decoded(component, q, t, l, c, &s.h, s.e[t], history, inverse, skip)
        } else {
            update_e_cell(t, l, c, &s.h, s.e[t], history)
        };
        *next = out.value;
        if !skip {
            s.he[t] = out.history[0];
            s.he[ne + t] = out.history[1];
        }
    }
    s.e = next_e;
}

#[test]
fn lean_stages_are_bit_identical_and_interior_histories_stay_zero() {
    let cells = [9usize, 8, 7];
    let l = Layout::new(cells).unwrap();
    let (ne, nh) = (l.count(true), l.count(false));
    let mut r = Random(20261124);
    let widths: Vec<f64> = (0..cells.iter().sum::<usize>())
        .map(|_| 1e-4 * (0.5 + r.next()))
        .collect();
    let sh: Vec<f64> = (0..nh).map(|_| 0.8 + 0.4 * r.next()).collect();
    let ie: Vec<f64> = (0..ne).map(|_| 0.7 + 0.6 * r.next()).collect();
    let ca: Vec<f64> = (0..ne).map(|_| 0.95 + 0.05 * r.next()).collect();
    let cb: Vec<f64> = (0..ne).map(|_| 1e-5 * (0.5 + r.next())).collect();
    let pec: Vec<u8> = (0..ne).map(|_| u8::from(r.next() < 0.05)).collect();
    // Two absorbing rows at each end of each electric and magnetic block;
    // identity rows (stretch 1, no drive, decay 1) between them.
    let mut profiles = Vec::new();
    for &n in &cells {
        for count in [n + 1, n] {
            for i in 0..count {
                if i < 2 || i + 2 >= count {
                    profiles.extend([1. / (1. + r.next()), -0.2 * r.next() - 0.01, 0.9 * r.next()]);
                } else {
                    profiles.extend([1., 0., 1.]);
                }
            }
        }
    }
    assert_eq!(profiles.len(), 3 * l.profile_rows());
    let c = Coefficients {
        widths: &widths,
        sh: &sh,
        ie: &ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &pec,
    };
    c.validate(&l).unwrap();
    for electric in [true, false] {
        for t in 0..l.count(electric) {
            assert_eq!(l.decode(t, electric), l.decode32(t, electric));
        }
    }
    let count_e = (0..ne).filter(|&t| interior_e(t, &l, &c)).count();
    let count_h = (0..nh).filter(|&t| interior_h(t, &l, &c)).count();
    assert!(count_e > 0 && count_e < ne, "{count_e} of {ne}");
    assert!(count_h > 0 && count_h < nh, "{count_h} of {nh}");

    let start = |r: &mut Random| State {
        e: (0..ne).map(|_| r.next() - 0.5).collect(),
        h: (0..nh).map(|_| 1e-3 * (r.next() - 0.5)).collect(),
        he: vec![0.; 2 * ne],
        hh: vec![0.; 2 * nh],
    };
    let inverse: Vec<f64> = widths.iter().map(|w| 1. / w).collect();
    let mut seed = Random(7);
    let mut full = start(&mut seed);
    let mut seed = Random(7);
    let mut lean = start(&mut seed);
    let mut seed = Random(7);
    let mut fast = start(&mut seed);
    let dt = 1e-13;
    for _ in 0..12 {
        step(&l, &c, dt, &mut full, false, None);
        step(&l, &c, dt, &mut lean, true, None);
        step(&l, &c, dt, &mut fast, true, Some(&inverse));
        // History skip and 32-bit decode: bit-identical.
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(same(&full.e, &lean.e) && same(&full.h, &lean.h));
        assert!(same(&full.he, &lean.he) && same(&full.hh, &lean.hh));
        // Reciprocal widths: rounding differences only.
        let close = |a: &[f64], b: &[f64]| {
            let scale = a.iter().fold(0f64, |m, v| m.max(v.abs()));
            a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-12 * scale)
        };
        assert!(close(&full.e, &fast.e) && close(&full.h, &fast.h));
        assert!(close(&full.he, &fast.he) && close(&full.hh, &fast.hh));
        for t in (0..ne).filter(|&t| interior_e(t, &l, &c)) {
            assert_eq!([full.he[t].to_bits(), full.he[ne + t].to_bits()], [0, 0]);
            assert_eq!([fast.he[t].to_bits(), fast.he[ne + t].to_bits()], [0, 0]);
        }
        for t in (0..nh).filter(|&t| interior_h(t, &l, &c)) {
            assert_eq!([full.hh[t].to_bits(), full.hh[nh + t].to_bits()], [0, 0]);
            assert_eq!([fast.hh[t].to_bits(), fast.hh[nh + t].to_bits()], [0, 0]);
        }
    }
    // The absorbing cells did use their histories in this test.
    assert!(full.he.iter().any(|v| *v != 0.) && full.hh.iter().any(|v| *v != 0.));
}
