//! CPU transport arithmetic checks on the same staggered update routines.
use super::{
    plan::SlabPlan,
    staging::{PreparedDomain, Real, SlabPacket},
};
use crate::observe::{self, Complex64};
use crate::{
    Layout,
    tiled_grid::{Bounds64, Field},
};

fn fixture<T: Real>(cells: [usize; 3]) -> PreparedDomain<T> {
    let layout = Layout::new(cells).unwrap();
    let ne = layout.count(true);
    let nh = layout.count(false);
    let mut seed = 91u64;
    let mut fill = |count| {
        (0..count)
            .map(|i| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                T::from_f64(if i % 17 == 0 {
                    -0.
                } else {
                    ((seed >> 11) as f64 / 9007199254740992. - 0.5) * 1e-3
                })
            })
            .collect::<Vec<_>>()
    };
    PreparedDomain {
        layout,
        dt: T::from_f64(0.05),
        widths: vec![T::from_f64(1.); cells.iter().sum()],
        sh: vec![T::from_f64(0.8); nh],
        ie: vec![T::from_f64(0.7); ne],
        ca: vec![T::from_f64(0.99); ne],
        cb: vec![T::from_f64(0.05); ne],
        profiles: (0..layout.profile_rows())
            .flat_map(|i| [1., -0.01 * (1 + i % 3) as f64, 0.92])
            .map(T::from_f64)
            .collect(),
        pec: (0..ne).map(|i| u8::from(i % 53 == 0)).collect(),
        e: fill(ne),
        h: fill(nh),
        he: fill(2 * ne),
        hh: fill(2 * nh),
    }
}
fn exchange<T: Real>(plan: &SlabPlan, slabs: &mut [SlabPacket<T>], f: Field) {
    for e in plan.required_exchanges(f).unwrap() {
        for x in e.bounds.start[0]..e.bounds.end[0] {
            for y in e.bounds.start[1]..e.bounds.end[1] {
                for z in e.bounds.start[2]..e.bounds.end[2] {
                    let gi = plan.grid().index(f, e.component, [x, y, z]).unwrap();
                    let from = slabs[e.from].global_to_local(f, gi).unwrap();
                    let to = slabs[e.to].global_to_local(f, gi).unwrap();
                    let value = slabs[e.from].domain.field(f)[from];
                    slabs[e.to].domain.field_mut(f)[to] = value;
                }
            }
        }
    }
}
fn same<T: Real>(a: &PreparedDomain<T>, b: &PreparedDomain<T>) -> bool {
    [Field::Magnetic, Field::Electric].into_iter().all(|f| {
        a.field(f)
            .iter()
            .chain(a.history(f))
            .zip(b.field(f).iter().chain(b.history(f)))
            .all(|(&x, &y)| x.bit_equal(y))
    })
}
fn synchronized<T: Real>() {
    for axis in 0..3 {
        for n in [2, 3] {
            let mut cells = [7, 6, 8];
            cells[axis] = 12;
            let mut direct = fixture::<T>(cells);
            let mut got = direct.clone();
            let c = cells.map(|x| x as u64);
            let cuts = (1..n).map(|i| (i * 12 / n) as u64).collect::<Vec<_>>();
            let plan = SlabPlan::with_cuts(c, axis, &vec![0; n], &cuts).unwrap();
            let mut slabs = plan
                .slabs()
                .iter()
                .map(|s| SlabPacket::gather(&direct, s.cells, 1).unwrap())
                .collect::<Vec<_>>();
            for _ in 0..40 {
                for f in [Field::Magnetic, Field::Electric] {
                    direct.half_step(f);
                    for p in &mut slabs {
                        p.domain.half_step(f);
                        p.scatter(&mut got, f).unwrap();
                    }
                    exchange(&plan, &mut slabs, f);
                }
                assert!(same(&direct, &got), "axis {axis}, slabs {n}");
            }
        }
    }
}
#[test]
fn slabs_equal_stencil_every_step_f32() {
    synchronized::<f32>();
}
#[test]
fn slabs_equal_stencil_every_step_f64() {
    synchronized::<f64>();
}
fn source64(
    indices: &[usize],
    g: &[f64],
    cb: &[f64],
    e: &mut [f64],
    r: f64,
    u: f64,
    state: &mut [f64; 5],
) {
    let mut free = 0.;
    let mut beta = 0.;
    for (&i, &g) in indices.iter().zip(g) {
        free += g * e[i];
        beta += cb[i] * g * g;
    }
    let current = (u - 0.5 * (state[0] + free)) / (r + 0.5 * beta);
    let mut voltage = 0.;
    for (&i, &g) in indices.iter().zip(g) {
        e[i] += cb[i] * g * current;
        voltage += g * e[i];
    }
    *state = [
        voltage,
        0.5 * (voltage + state[0]),
        current,
        u,
        state[4] + 1.,
    ];
}
fn complex_equal(a: &[Complex64], b: &[Complex64]) {
    for (x, y) in a.iter().zip(b) {
        assert_eq!(
            [x.re.to_bits(), x.im.to_bits()],
            [y.re.to_bits(), y.im.to_bits()]
        );
    }
    assert_eq!(a.len(), b.len());
}
macro_rules! compare_direct {
    ($ty:ty, $projection:ident, $config:expr, $init:expr, $advance:expr, $port:path, $packed:expr, $hist:expr, $axis:expr, $n:expr) => {{
        let mut dims = [12, 7, 6];
        dims.swap(0, $axis);
        let mut d = fixture::<$ty>(dims);
        let cuts: &[u64] = if $n == 2 { &[6] } else { &[4, 8] };
        let plan =
            SlabPlan::with_cuts(dims.map(|x| x as u64), $axis, &[0, 1, 2][..$n], cuts).unwrap();
        let grid = plan.grid();
        let index = |field, x, transverse| {
            let mut p = [transverse; 3];
            p[$axis] = x;
            grid.index(field, 0, p).unwrap() as usize
        };
        let indices = [1, 2, 3].map(|x| index(Field::Electric, x, 3));
        for &i in &indices {
            d.pec[i] = 0;
        }
        for (e, &p) in d.e.iter_mut().zip(&d.pec) {
            if p != 0 {
                *e = -0.;
            }
        }
        let last = cuts.get(1).copied().unwrap_or(9);
        let probe = [
            (Field::Electric, cuts[0] - 1),
            (Field::Magnetic, cuts[0]),
            (Field::Electric, last - 1),
            (Field::Magnetic, last),
        ];
        let probes = probe.map(|(f, x)| index(f, x, 2));
        let dt = d.dt as f64;
        let pulse = (0..40)
            .map(|i| ((i + 1) as f64 * 0.05).sin())
            .collect::<Vec<_>>();
        let frequencies = [1., 2.];
        let g = [0.25 as $ty, -0.5 as $ty, 0.75 as $ty];
        let observer = crate::direct::Observer {
            offsets: &[0, 1, 2, 3, 4],
            indices: &probes,
            coefficients: &[1., -2., 0.75, -1.],
            magnetic: &[false, true, false, true],
            frequencies: &frequencies,
        };
        let config = $config(&d, &indices, &g, &pulse, &frequencies, observer, $packed);
        let split = super::scene_slab::$projection(&config, &plan).unwrap();
        let mut original = $init(config, &d);
        let mut got = d.clone();
        let mut port = original.state().port;
        let mut slabs = plan
            .slabs()
            .iter()
            .map(|s| SlabPacket::gather(&d, s.cells, 1).unwrap())
            .collect::<Vec<_>>();
        let indices = indices.map(|i| slabs[0].global_to_local(Field::Electric, i as u64).unwrap());
        let mut obs = [Complex64::default(); 8];
        let mut dft = [Complex64::default(); 6];
        let mut samples = [0u64; 4];
        let mut history = Vec::new();
        for (step, &u) in pulse.iter().enumerate() {
            $advance(&mut original);
            for p in &mut slabs {
                p.domain.half_step(Field::Magnetic);
            }
            exchange(&plan, &mut slabs, Field::Magnetic);
            for p in &mut slabs {
                p.domain.half_step(Field::Electric);
            }
            let dom = &mut slabs[0].domain;
            $port(&indices, &g, &dom.cb, &mut dom.e, 50., u, &mut port);
            history.push([port[1], port[2], port[3]]);
            for (f, &frequency) in frequencies.iter().enumerate() {
                let mut phase = observe::phase(frequency, step, dt, true);
                phase.re *= dt;
                phase.im *= dt;
                for q in 0..3 {
                    observe::accumulate(&mut dft[3 * f + q], port[q + 1], phase);
                }
            }
            for (slab, cfg) in slabs.iter().zip(&split) {
                let cfg_o = cfg.config();
                if let Some(o) = cfg_o.observer {
                    for (m, &global) in cfg.obs_global.iter().enumerate() {
                        let f = if o.magnetic[m] {
                            Field::Magnetic
                        } else {
                            Field::Electric
                        };
                        let mut value = 0.;
                        for q in o.offsets[m]..o.offsets[m + 1] {
                            value += o.coefficients[q] * slab.domain.field(f)[o.indices[q]] as f64;
                        }
                        for (f, &frequency) in frequencies.iter().enumerate() {
                            let mut phase = observe::phase(frequency, step, dt, o.magnetic[m]);
                            phase.re *= dt;
                            phase.im *= dt;
                            observe::accumulate(&mut obs[global * 2 + f], value, phase);
                        }
                        samples[global] += 1;
                    }
                }
            }
            exchange(&plan, &mut slabs, Field::Electric);
            for p in &slabs {
                for f in [Field::Electric, Field::Magnetic] {
                    p.scatter(&mut got, f).unwrap();
                }
            }
            let s = original.state();
            assert!(s.e.iter().zip(&got.e).all(|(&a, &b)| a.bit_equal(b)));
            assert!(s.h.iter().zip(&got.h).all(|(&a, &b)| a.bit_equal(b)));
            $hist(s, &got, $packed);
            assert_eq!(port.map(f64::to_bits), s.port.map(f64::to_bits));
            complex_equal(&obs, &s.observer_dft);
            complex_equal(&dft, &s.port_dft);
            assert_eq!(samples, s.observer_samples.as_slice());
            assert_eq!(
                history[step].map(f64::to_bits),
                s.history[step].map(f64::to_bits)
            );
        }
    }};
}

fn config32<'a>(
    d: &'a PreparedDomain<f32>,
    indices: &'a [usize],
    g: &'a [f32],
    pulse: &'a [f64],
    frequencies: &'a [f64],
    observer: crate::direct::Observer<'a>,
    packed_cpml: bool,
) -> crate::direct::Config<'a> {
    crate::direct::Config {
        layout: d.layout,
        coefficients: crate::YeeCoefficients {
            widths: &d.widths,
            sh: &d.sh,
            ie: &d.ie,
            ca: &d.ca,
            cb: &d.cb,
            profiles: &d.profiles,
            pec: &d.pec,
        },
        dt: d.dt as f64,
        pulse,
        frequencies,
        resistance: 50.,
        port: crate::direct::Port::RankOne { indices, g },
        copper: None,
        surface: None,
        lumped_elements: &[],
        observer: Some(observer),
        packed_cpml,
    }
}
fn config64<'a>(
    d: &'a PreparedDomain<f64>,
    indices: &'a [usize],
    g: &'a [f64],
    pulse: &'a [f64],
    frequencies: &'a [f64],
    observer: crate::direct::Observer<'a>,
    _: bool,
) -> crate::float64::executor::Config<'a> {
    crate::float64::executor::Config {
        layout: d.layout,
        coefficients: crate::float64::Coefficients {
            widths: &d.widths,
            sh: &d.sh,
            ie: &d.ie,
            ca: &d.ca,
            cb: &d.cb,
            profiles: &d.profiles,
            pec: &d.pec,
        },
        dt: d.dt,
        pulse,
        frequencies,
        resistance: 50.,
        indices,
        g,
        observer: Some(observer),
    }
}

#[test]
fn slab_preparation_refuses_sparse_observer_frequency_rosters() {
    use super::scene_slab::{OBSERVER_REFUSAL, split32, split64};

    let cells = [12, 8, 6];
    let domain32 = fixture::<f32>(cells);
    let domain64 = fixture::<f64>(cells);
    let index = domain32.layout.electric_index(0, [2, 3, 3]).unwrap();
    let indices = [index];
    let plan = SlabPlan::with_cuts(cells.map(|cell| cell as u64), 0, &[0, 1], &[6]).unwrap();
    let frequencies = [0.27, 0.61];
    let full = crate::direct::Observer {
        offsets: &[0, 1],
        indices: &indices,
        coefficients: &[1.0],
        magnetic: &[false],
        frequencies: &frequencies,
    };
    let sparse = crate::direct::Observer { frequencies: &frequencies[1..], ..full };
    let mut c32 = config32(&domain32, &indices, &[0.2], &[1.0], &frequencies, full, true);
    let mut c64 = config64(&domain64, &indices, &[0.2], &[1.0], &frequencies, full, false);
    assert!(split32(&c32, &plan).is_ok());
    assert!(split64(&c64, &plan).is_ok());
    c32.observer = Some(sparse);
    c64.observer = Some(sparse);
    assert_eq!(split32(&c32, &plan).err().unwrap(), OBSERVER_REFUSAL);
    assert_eq!(split64(&c64, &plan).err().unwrap(), OBSERVER_REFUSAL);
}

fn init32<'a>(c: crate::direct::Config<'a>, d: &PreparedDomain<f32>) -> crate::direct::Direct<'a> {
    let mut a = crate::direct::Direct::new(c).unwrap();
    a.initialize_fields(&d.e, &d.h, &d.he, &d.hh, &[]).unwrap();
    a
}
fn init64<'a>(
    c: crate::float64::executor::Config<'a>,
    d: &PreparedDomain<f64>,
) -> crate::float64::executor::Direct<'a> {
    let mut a = crate::float64::executor::Direct::new(c, usize::MAX).unwrap();
    a.initialize(&d.e, &d.h, &d.he, &d.hh).unwrap();
    a
}
#[test]
fn slabs_equal_direct_every_step_f32() {
    for (axis, n, packed) in (0..3).flat_map(|axis| {
        [2, 3]
            .into_iter()
            .flat_map(move |n| [false, true].map(|p| (axis, n, p)))
    }) {
        compare_direct!(
            f32,
            split32,
            config32,
            init32,
            |a: &mut crate::direct::Direct<'_>| a.advance(1).unwrap(),
            crate::port::rank_one,
            packed,
            |s: &crate::direct::State, d: &PreparedDomain<f32>, packed| {
                let (he, hh) = if packed {
                    let p = crate::prepare::PackedCpml::new(&d.layout, &d.profiles).unwrap();
                    (
                        p.pack(&d.layout, &d.he, true).unwrap(),
                        p.pack(&d.layout, &d.hh, false).unwrap(),
                    )
                } else {
                    (d.he.clone(), d.hh.clone())
                };
                assert!(he.iter().zip(&s.he).all(|(&a, &b)| a.bit_equal(b)));
                assert!(hh.iter().zip(&s.hh).all(|(&a, &b)| a.bit_equal(b)));
            },
            axis,
            n
        );
    }
}
#[test]
fn slabs_equal_direct_every_step_f64() {
    for (axis, n) in (0..3).flat_map(|a| [2, 3].map(|n| (a, n))) {
        compare_direct!(
            f64,
            split64,
            config64,
            init64,
            |a: &mut crate::float64::executor::Direct<'_>| {
                a.advance(1, || false).unwrap();
            },
            source64,
            false,
            |s: &crate::float64::executor::State, d: &PreparedDomain<f64>, _| {
                assert!(d.he.iter().zip(&s.he).all(|(&a, &b)| a.bit_equal(b)));
                assert!(d.hh.iter().zip(&s.hh).all(|(&a, &b)| a.bit_equal(b)));
            },
            axis,
            n
        );
    }
}
#[test]
fn window_causality() {
    let mut original = fixture::<f64>([40, 6, 5]);
    // Keep the marginal dependency visible in binary64. At the smaller
    // fixture clock its longest path rounds below the background's ULP.
    original.dt = 0.3;
    original.cb.fill(0.3);
    let core = Bounds64 {
        start: [10, 0, 0],
        end: [30, 6, 5],
    };
    let mut global = original.clone();
    for _ in 0..8 {
        global.half_step(Field::Magnetic);
        global.half_step(Field::Electric);
    }
    for (margin, expected) in [(10, true), (7, false)] {
        let mut local = SlabPacket::gather(&original, core, margin).unwrap();
        for _ in 0..8 {
            local.domain.half_step(Field::Magnetic);
            local.domain.half_step(Field::Electric);
        }
        let mut got = global.clone();
        for f in [Field::Magnetic, Field::Electric] {
            local.scatter(&mut got, f).unwrap();
        }
        assert_eq!(same(&global, &got), expected);
    }
}

#[test]
fn temporal_blocks_require_extra_layout_guard() {
    let initial = fixture::<f64>([12, 7, 6]);
    let grid = initial.grid().unwrap();
    let core = Bounds64 {
        start: [6, 0, 0],
        end: grid.cells(),
    };
    for k in 1..=3 {
        let mut expected = initial.clone();
        for _ in 0..k {
            expected.half_step(Field::Magnetic);
            expected.half_step(Field::Electric);
        }
        for (pad, exact) in [(k, false), (k + 1, true)] {
            let mut packet = SlabPacket::gather(&initial, core, pad).unwrap();
            for _ in 0..k {
                packet.domain.half_step(Field::Magnetic);
                packet.domain.half_step(Field::Electric);
            }
            let mut actual = expected.clone();
            for f in [Field::Magnetic, Field::Electric] {
                packet.scatter(&mut actual, f).unwrap();
            }
            assert_eq!(same(&expected, &actual), exact, "block {k}, guard {pad}");
        }
    }
}
