//! Actual original native CPU trajectories, including exterior CPML and copper.
use metaclaw_harp::{
    Error, Layout, YeeCoefficients,
    direct::{Config, Copper, Observer, Port, SurfaceMonitor},
    local_coupling::hybrid::{Hybrid, HybridError, InitialFields, Metrics, Plan},
};
use serde_json::Value;

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn f32s(v: &Value) -> Vec<f32> {
    f64s(v).into_iter().map(|x| x as f32).collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
struct Fixture {
    value: Value,
    layout: Layout,
    widths: Vec<f32>,
    sh: Vec<f32>,
    ie: Vec<f32>,
    ca: Vec<f32>,
    cb: Vec<f32>,
    profiles: Vec<f32>,
    pec: Vec<u8>,
    indices: Vec<usize>,
    g: Vec<f32>,
    pulse: Vec<f64>,
    frequencies: Vec<f64>,
    skin: Vec<usize>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    coupling: Vec<f64>,
    offsets: Vec<usize>,
    obs: Vec<usize>,
    obs_coefficients: Vec<f64>,
    magnetic: Vec<bool>,
    obs_frequencies: Vec<f64>,
    full_widths: Vec<f64>,
    full_sh: Vec<f64>,
    full_ie: Vec<f64>,
    loss: Vec<f64>,
    source: Vec<f64>,
    local: Vec<usize>,
    basis: Vec<f64>,
    mon_indices: Vec<usize>,
    mon_magnetic: Vec<bool>,
    mon_scales: Vec<f64>,
}
impl Fixture {
    fn new() -> Self {
        Self::from_text(include_str!("fixtures/hybrid-cpu-oracle-01.json"))
    }
    fn power() -> Self {
        Self::from_text(include_str!("fixtures/hybrid-cpu-power-oracle-01.json"))
    }
    fn from_text(text: &str) -> Self {
        let v: Value = serde_json::from_str(text).unwrap();
        let a = &v["arrays"];
        let m = &v["metrics"];
        let n = ids(&v["cells"]);
        Self {
            layout: Layout::new([n[0], n[1], n[2]]).unwrap(),
            widths: f32s(&a["widths"]),
            sh: f32s(&a["sh"]),
            ie: f32s(&a["ie"]),
            ca: f32s(&a["ca"]),
            cb: f32s(&a["cb"]),
            profiles: f32s(&a["profiles"]),
            pec: ids(&a["pec"]).into_iter().map(|x| x as u8).collect(),
            indices: ids(&a["indices"]),
            g: f32s(&a["g"]),
            pulse: f64s(&a["pulse"]),
            frequencies: f64s(&a["frequencies"]),
            skin: ids(&a["skin_indices"]),
            alpha: f64s(&a["skin_alpha"]),
            beta: f64s(&a["skin_beta"]),
            coupling: f64s(&a["skin_coupling"]),
            offsets: ids(&a["obs_offsets"]),
            obs: ids(&a["obs_indices"]),
            obs_coefficients: f64s(&a["obs_coefficients"]),
            magnetic: ids(&a["obs_magnetic"])
                .into_iter()
                .map(|x| x != 0)
                .collect(),
            obs_frequencies: f64s(&a["obs_frequencies"]),
            full_widths: f64s(&m["widths"]),
            full_sh: f64s(&m["sh"]),
            full_ie: f64s(&m["ie"]),
            loss: f64s(&m["loss"]),
            source: f64s(&m["source"]),
            local: ids(&v["local"]["local_indices"]),
            basis: f64s(&v["basis"]),
            mon_indices: a.get("mon_indices").map_or_else(Vec::new, ids),
            mon_magnetic: a
                .get("mon_magnetic")
                .map_or_else(Vec::new, |v| ids(v).into_iter().map(|x| x != 0).collect()),
            mon_scales: a.get("mon_scales").map_or_else(Vec::new, f64s),
            value: v,
        }
    }
    fn config(&self) -> Config<'_> {
        Config {
            layout: self.layout,
            coefficients: YeeCoefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.value["dt"].as_f64().unwrap(),
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: 50.,
            port: Port::RankOne {
                indices: &self.indices,
                g: &self.g,
            },
            copper: Some(Copper {
                indices: &self.skin,
                alpha: &self.alpha,
                beta: &self.beta,
                coupling: &self.coupling,
            }),
            observer: Some(Observer {
                offsets: &self.offsets,
                indices: &self.obs,
                coefficients: &self.obs_coefficients,
                magnetic: &self.magnetic,
                frequencies: &self.obs_frequencies,
            }),
            surface: (!self.mon_indices.is_empty()).then_some(SurfaceMonitor {
                indices: &self.mon_indices,
                magnetic: &self.mon_magnetic,
                scales: &self.mon_scales,
            }),
            packed_cpml: false,
            lumped_elements: &[],
        }
    }
    fn metrics(&self) -> Metrics<'_> {
        Metrics {
            widths: &self.full_widths,
            sh: &self.full_sh,
            ie: &self.full_ie,
            loss: &self.loss,
            source: &self.source,
        }
    }
    fn plan(&self) -> Result<Plan<'_>, HybridError> {
        Plan::prepare(self.config(), &self.local, self.metrics())
    }
}
struct Initial {
    e: Vec<f32>,
    h: Vec<f32>,
    he: Vec<f32>,
    hh: Vec<f32>,
    copper: Vec<f64>,
    z: Vec<f64>,
}
impl Initial {
    fn new(v: &Value) -> Self {
        Self {
            e: f32s(&v["e"]),
            h: f32s(&v["h"]),
            he: f32s(&v["he"]),
            hh: f32s(&v["hh"]),
            copper: f64s(&v["skin_state"]),
            z: f64s(&v["reduced_state"]),
        }
    }
    fn borrow(&self) -> InitialFields<'_> {
        InitialFields {
            e: &self.e,
            h: &self.h,
            he: &self.he,
            hh: &self.hh,
            copper: &self.copper,
            reduced: &self.z,
        }
    }
}
fn compare(executor: &Hybrid<'_>, v: &Value, reduced: bool, layout: &Layout) -> f64 {
    let s = executor.state();
    let mut worst: f64 = 0.;
    // Expand only the test readback; the resident loop keeps packed buffers.
    let expand = |electric: bool, data: &[f32]| {
        let n = layout.count(electric);
        (0..2 * n)
            .map(|i| {
                executor.packed_cpml().map_or_else(
                    || data[i],
                    |p| {
                        p.slot(layout, i % n, i / n, electric)
                            .map_or(0., |j| data[j])
                    },
                )
            })
            .collect::<Vec<_>>()
    };
    let he = if executor.packed_cpml().is_some() {
        expand(true, &s.he)
    } else {
        s.he.clone()
    };
    let hh = if executor.packed_cpml().is_some() {
        expand(false, &s.hh)
    } else {
        s.hh.clone()
    };
    for (actual, name) in [(&s.e, "e"), (&s.h, "h"), (&he, "he"), (&hh, "hh")] {
        let expected = f32s(&v[name]);
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{} {name}[{i}] {a:e} != {b:e}",
                s.completed_steps
            );
        }
    }
    let mut close = |actual: &[f64], name: &str| {
        let expected = f64s(&v[name]);
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
            let error = (a - b).abs() / b.abs().max(1.);
            worst = worst.max(error);
            assert!(
                error <= 5e-13,
                "{name}[{i}] {a:e} != {b:e}, error {error:e}"
            );
        }
    };
    close(&s.port, "port");
    close(&s.copper, "skin_state");
    close(
        &s.history.iter().flatten().copied().collect::<Vec<_>>(),
        "history",
    );
    for (actual, name) in [(&s.port_dft, "dft"), (&s.observer_dft, "obs_dft")] {
        close(
            &actual.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>(),
            name,
        );
    }
    if v.get("mon_dft").is_some() {
        close(
            &s.surface_dft
                .iter()
                .flat_map(|z| [z.re, z.im])
                .collect::<Vec<_>>(),
            "mon_dft",
        );
    }
    if reduced {
        close(executor.reduced_state(), "reduced_state");
    }
    assert_eq!(
        s.observer_samples,
        ids(&v["obs_samples"])
            .into_iter()
            .map(|x| x as u64)
            .collect::<Vec<_>>()
    );
    assert!(!executor.failed());
    worst
}

#[test]
fn actual_native_full_grid_trajectories_and_fresh_reset() {
    replay_oracle(Fixture::new(), false);
}
#[test]
fn native_copper_and_power_including_committed_local_fields() {
    replay_oracle(Fixture::power(), false);
}
#[test]
fn packed_native_copper_power_and_dense_initial_state_are_exact() {
    replay_oracle(Fixture::power(), true);
}
fn replay_oracle(f: Fixture, packed: bool) {
    let mut config = f.config();
    config.packed_cpml = packed;
    let plan = Plan::prepare(config, &f.local, f.metrics()).unwrap();
    let rank = f.value["rank"].as_u64().unwrap() as usize;
    let maps = plan.project(&f.basis, rank).unwrap();
    assert_eq!(plan.magnetic_indices(), ids(&f.value["local"]["local_h"]));
    let mut worst: f64 = 0.;
    for case in f.value["cases"].as_array().unwrap() {
        let reduced = case["reduced"].as_bool().unwrap();
        let initial = Initial::new(&case["initial"]);
        let mut executor = Hybrid::new(&plan, if reduced { Some(&maps) } else { None }).unwrap();
        for replay in 0..2 {
            if replay != 0 {
                executor.reset();
                assert_eq!(executor.state().completed_steps, 0);
                assert!(executor.state().e.iter().all(|x| *x == 0.));
                assert!(
                    executor
                        .state()
                        .observer_dft
                        .iter()
                        .all(|z| z.re == 0. && z.im == 0.)
                );
            }
            executor.initialize_fields(initial.borrow()).unwrap();
            for expected in case["expected"].as_array().unwrap() {
                executor.advance(1).unwrap();
                worst = worst.max(compare(&executor, expected, reduced, &f.layout));
            }
            assert_eq!(
                executor.advance(1),
                Err(HybridError::Input(Error::InvalidClock))
            );
        }
        // A fresh instance with segmented calls must reproduce the same final state.
        let mut segmented = Hybrid::new(&plan, if reduced { Some(&maps) } else { None }).unwrap();
        segmented.initialize_fields(initial.borrow()).unwrap();
        segmented.advance(4).unwrap();
        segmented.advance(8).unwrap();
        compare(&segmented, &case["expected"][11], reduced, &f.layout);
        assert_eq!(executor.state().e, segmented.state().e);
        assert_eq!(executor.state().port_dft, segmented.state().port_dft);
    }
    println!(
        "4 native oracle cases; 144 Rust steps including reset/segmentation; FP32 E/H/CPML exact; max scaled FP64 difference {worst:e}"
    );
}

#[test]
fn unsupported_couplings_and_bindings_fail_closed() {
    let f = Fixture::new();
    let mut c = f.config();
    c.port = Port::Uniform {
        indices: &f.indices,
        u: &[],
        metric: 1.,
        zero_indices: &[],
        reduction: metaclaw_harp::direct::ModalReduction::Sequential,
    };
    assert_eq!(
        Plan::prepare(c, &f.local, f.metrics()).err(),
        Some(HybridError::UnsupportedPort)
    );
    assert_eq!(
        Plan::prepare(f.config(), &vec![0; 513], f.metrics()).err(),
        Some(HybridError::Input(Error::Shape))
    );
    let mut c = f.config();
    c.packed_cpml = true;
    assert!(Plan::prepare(c, &f.local, f.metrics()).is_ok());
    let mut c = f.config();
    c.resistance = 75.;
    assert_eq!(
        Plan::prepare(c, &f.local, f.metrics()).err(),
        Some(HybridError::UnsupportedPort)
    );
    let mut c = f.config();
    c.surface = Some(SurfaceMonitor {
        indices: &[],
        magnetic: &[],
        scales: &[],
    });
    assert_eq!(Plan::prepare(c, &f.local, f.metrics()).err(), None);
    let mut a = Fixture::new();
    a.source[0] += 0.1;
    assert_eq!(a.plan().err(), Some(HybridError::SourceBinding));
    let mut a = Fixture::new();
    a.source[4] = 1e-60;
    assert_eq!(a.plan().err(), Some(HybridError::SourceBinding));
    let mut a = Fixture::new();
    a.full_ie[0] += 0.1;
    assert_eq!(a.plan().err(), Some(HybridError::GeometryBinding));
    let mut a = Fixture::new();
    a.ca[a.local[0]] *= 0.9;
    assert_eq!(a.plan().err(), Some(HybridError::GeometryBinding));
    let mut a = Fixture::new();
    a.local.swap(0, 1);
    assert_eq!(
        a.plan().err(),
        Some(HybridError::Input(Error::DuplicateIndex))
    );
    let mut a = Fixture::new();
    a.local[1] = a.local[0];
    assert_eq!(
        a.plan().err(),
        Some(HybridError::Input(Error::DuplicateIndex))
    );
    let mut a = Fixture::new();
    a.pec[a.local[4]] = 1;
    assert_eq!(a.plan().err(), Some(HybridError::Input(Error::Overlap)));
    let mut a = Fixture::new();
    a.skin[0] = a.local[4];
    assert_eq!(a.plan().err(), Some(HybridError::LocalCopper));
    let mut a = Fixture::new();
    a.obs[0] = a.local[0];
    assert_eq!(a.plan().err(), Some(HybridError::ObserverOverlap));
    let mut a = Fixture::new();
    a.obs[3] = ids(&a.value["local"]["local_h"])[0];
    assert_eq!(a.plan().err(), Some(HybridError::ObserverOverlap));
    for electric in [true, false] {
        let mut a = Fixture::new();
        let id = if electric {
            a.local[0]
        } else {
            ids(&a.value["local"]["local_h"])[0]
        };
        let (component, q) = a.layout.decode(id, electric);
        let axis = (component + 1) % 3;
        let row = a
            .layout
            .profile_row(axis, q[axis] + usize::from(electric), electric);
        a.profiles[3 * row + 1] = -0.1;
        assert_eq!(a.plan().err(), Some(HybridError::LocalCpml));
    }
    let p = f.plan().unwrap();
    let other = f.plan().unwrap();
    let maps = other.project(&f.basis, 3).unwrap();
    assert_eq!(
        Hybrid::new(&p, Some(&maps)).err(),
        Some(HybridError::FactorBinding)
    );
}

#[test]
fn gaussian_source_uses_original_integer_clock() {
    let v: Value =
        serde_json::from_str(include_str!("fixtures/hybrid-source-clock-01.json")).unwrap();
    let dt = v["dt"].as_f64().unwrap();
    let amplitude = v["amplitude"].as_f64().unwrap();
    let frequency = v["frequency"].as_f64().unwrap();
    let width = v["width"].as_f64().unwrap();
    let phase = v["phase"].as_f64().unwrap();
    let steps = v["steps"].as_u64().unwrap() as usize;
    let actual = metaclaw_harp::local_coupling::hybrid::integer_source(
        steps, dt, amplitude, frequency, width, phase,
    )
    .unwrap();
    for (a, b) in actual.iter().zip(f64s(&v["pulse"])) {
        assert!((a - b).abs() <= 8e-14 * b.abs().max(1e-30));
    }
    let direct =
        metaclaw_harp::prepare::gaussian_source(steps, dt, amplitude, frequency, width, phase)
            .unwrap();
    assert!(actual.iter().zip(direct).any(|(a, b)| (a - b).abs() > 1e-5));
}

#[test]
fn initial_state_and_arithmetic_failure_do_not_admit_continuation() {
    let f = Fixture::new();
    let p = f.plan().unwrap();
    let maps = p.project(&f.basis, 3).unwrap();
    let mut h = Hybrid::new(&p, Some(&maps)).unwrap();
    let mut initial = Initial::new(&f.value["cases"][3]["initial"]);
    initial.e[f.local[0]] += 0.1;
    assert_eq!(
        h.initialize_fields(initial.borrow()),
        Err(HybridError::InitialReducedState)
    );
    assert!(h.state().e.iter().all(|x| *x == 0.));
    let mut initial = Initial::new(&f.value["cases"][3]["initial"]);
    initial.hh[p.magnetic_indices()[0]] = 0.01;
    assert_eq!(
        h.initialize_fields(initial.borrow()),
        Err(HybridError::InitialLocalHistory)
    );
    let mut initial = Initial::new(&f.value["cases"][0]["initial"]);
    initial.e.fill(f32::MAX);
    initial.h.fill(-f32::MAX);
    let mut full = Hybrid::new(&p, None).unwrap();
    let mut good = full.checkpoint().unwrap();
    full.initialize_fields(initial.borrow()).unwrap();
    assert_eq!(full.advance(1), Err(HybridError::Input(Error::NonFinite)));
    assert!(full.failed());
    assert_eq!(full.state().completed_steps, 0);
    assert_eq!(full.advance(1), Err(HybridError::FailedState));
    assert!(matches!(full.checkpoint(), Err(HybridError::FailedState)));
    assert_eq!(
        full.checkpoint_into(&mut good),
        Err(HybridError::FailedState)
    );
    assert_eq!(good.completed_steps(), 0);
    assert!(good.state().e.iter().all(|x| *x == 0.));
    full.restore(&good).unwrap();
    assert!(!full.failed());
    full.advance(1).unwrap();
    compare(&full, &f.value["cases"][0]["expected"][0], false, &f.layout);
}

mod allocation_counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;
    pub struct Counted;
    thread_local! {
        static TRACK: Cell<bool> = const { Cell::new(false) };
        static CALLS: Cell<usize> = const { Cell::new(0) };
    }
    fn count() {
        if TRACK.try_with(Cell::get).unwrap_or(false) {
            let _ = CALLS.try_with(|v| v.set(v.get() + 1));
        }
    }
    // SAFETY: All pointers, sizes and layouts are forwarded unchanged to System.
    unsafe impl GlobalAlloc for Counted {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            count();
            // SAFETY: The allocator caller supplies this valid layout.
            unsafe { System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            // SAFETY: The caller owns this live allocation with its layout.
            unsafe { System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, s: usize) -> *mut u8 {
            count();
            // SAFETY: The caller supplies a live allocation and valid new size.
            unsafe { System.realloc(p, l, s) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            count();
            // SAFETY: The allocator caller supplies this valid layout.
            unsafe { System.alloc_zeroed(l) }
        }
    }
    pub fn start() {
        CALLS.with(|v| v.set(0));
        TRACK.with(|v| v.set(true));
    }
    pub fn finish() -> usize {
        TRACK.with(|v| v.set(false));
        CALLS.with(Cell::get)
    }
}
#[global_allocator]
static ALLOCATOR: allocation_counter::Counted = allocation_counter::Counted;

#[test]
fn complete_grid_steps_observers_reset_and_refusal_allocate_nothing() {
    let f = Fixture::power();
    for packed in [false, true] {
        let mut config = f.config();
        config.packed_cpml = packed;
        let plan = Plan::prepare(config, &f.local, f.metrics()).unwrap();
        let maps = plan.project(&f.basis, 3).unwrap();
        for reduced in [false, true] {
            let mut executor =
                Hybrid::new(&plan, if reduced { Some(&maps) } else { None }).unwrap();
            let initial = Initial::new(&f.value["cases"][if reduced { 3 } else { 1 }]["initial"]);
            allocation_counter::start();
            executor.initialize_fields(initial.borrow()).unwrap();
            executor.advance(12).unwrap();
            assert_eq!(
                executor.advance(1),
                Err(HybridError::Input(Error::InvalidClock))
            );
            executor.reset();
            executor.initialize_fields(initial.borrow()).unwrap();
            executor.advance(4).unwrap();
            executor.advance(8).unwrap();
            let allocations = allocation_counter::finish();
            assert_eq!(allocations, 0);
        }
    }
    println!(
        "0 heap allocations across 96 dense/packed full-grid steps, observers, reset, initial import and clock refusal"
    );
}

#[test]
fn packed_nonzero_omitted_history_refuses_before_any_state_write() {
    let f = Fixture::power();
    let mut config = f.config();
    config.packed_cpml = true;
    let plan = Plan::prepare(config, &f.local, f.metrics()).unwrap();
    let mut executor = Hybrid::new(&plan, None).unwrap();
    let mut initial = Initial::new(&f.value["cases"][1]["initial"]);
    let p = executor.packed_cpml().unwrap();
    let omitted = (0..initial.he.len())
        .find(|&i| {
            p.slot(&f.layout, i % initial.e.len(), i / initial.e.len(), true)
                .is_none()
        })
        .unwrap();
    initial.he[omitted] = 0.01;
    assert_eq!(
        executor.initialize_fields(initial.borrow()),
        Err(HybridError::Input(Error::NonzeroOmittedHistory))
    );
    assert!(
        executor
            .state()
            .e
            .iter()
            .chain(&executor.state().h)
            .chain(&executor.state().he)
            .chain(&executor.state().hh)
            .all(|x| *x == 0.)
    );
    assert_eq!(executor.state().completed_steps, 0);
}

fn assert_state_exact(a: &metaclaw_harp::direct::State, b: &metaclaw_harp::direct::State) {
    for (a, b) in [(&a.e, &b.e), (&a.h, &b.h), (&a.he, &b.he), (&a.hh, &b.hh)] {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    for (a, b) in [(&a.port[..], &b.port[..]), (&a.copper, &b.copper)] {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    for (a, b) in [
        (&a.port_dft, &b.port_dft),
        (&a.observer_dft, &b.observer_dft),
        (&a.surface_dft, &b.surface_dft),
    ] {
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter()
                .zip(b)
                .all(|(x, y)| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits())
        );
    }
    assert_eq!(a.history.len(), b.history.len());
    assert!(
        a.history
            .iter()
            .flatten()
            .zip(b.history.iter().flatten())
            .all(|(x, y)| x.to_bits() == y.to_bits())
    );
    assert_eq!(a.observer_samples, b.observer_samples);
    assert_eq!(a.completed_steps, b.completed_steps);
}

#[test]
fn checkpoints_preserve_complete_native_trajectory_and_reuse_allocations() {
    let f = Fixture::power();
    for packed in [false, true] {
        let mut config = f.config();
        config.packed_cpml = packed;
        let plan = Plan::prepare(config, &f.local, f.metrics()).unwrap();
        let maps = plan.project(&f.basis, 3).unwrap();
        for reduced in [false, true] {
            let chosen = if reduced { Some(&maps) } else { None };
            let mut executor = Hybrid::new(&plan, chosen).unwrap();
            let mut resumed = Hybrid::new(&plan, chosen).unwrap();
            let case = &f.value["cases"][if reduced { 3 } else { 1 }];
            let initial = Initial::new(&case["initial"]);
            executor.initialize_fields(initial.borrow()).unwrap();
            executor.advance(4).unwrap();
            let boundary4 = executor.checkpoint().unwrap();
            let mut reusable = executor.checkpoint().unwrap();
            executor.advance(8).unwrap();
            compare(&executor, &case["expected"][11], reduced, &f.layout);
            allocation_counter::start();
            resumed.restore(&boundary4).unwrap();
            resumed.advance(3).unwrap();
            resumed.checkpoint_into(&mut reusable).unwrap();
            resumed.advance(5).unwrap();
            let calls = allocation_counter::finish();
            assert_eq!(calls, 0);
            assert_eq!(boundary4.completed_steps(), 4);
            assert_eq!(reusable.completed_steps(), 7);
            assert_state_exact(executor.state(), resumed.state());
            assert_eq!(executor.reduced_state(), resumed.reduced_state());
            compare(&resumed, &case["expected"][11], reduced, &f.layout);
            resumed.reset();
            assert_eq!(resumed.state().completed_steps, 0);
            resumed.restore(&reusable).unwrap();
            assert_state_exact(resumed.state(), reusable.state());
            assert_eq!(resumed.reduced_state(), reusable.reduced_state());
            resumed.advance(5).unwrap();
            assert_state_exact(executor.state(), resumed.state());
            let terminal = executor.checkpoint().unwrap();
            resumed.reset();
            resumed.restore(&terminal).unwrap();
            assert_eq!(
                resumed.advance(1),
                Err(HybridError::Input(Error::InvalidClock))
            );
        }
    }
    println!(
        "4 dense/packed Hybrid/Reduced cases: complete state bitwise equal after restore; 100 CPU steps; 0 allocations during restore/refresh/continuation; retained native oracle passed"
    );
}

#[test]
fn checkpoint_wrong_plan_mode_or_factor_refuses_without_mutation() {
    let f = Fixture::power();
    let plan = f.plan().unwrap();
    let other_plan = f.plan().unwrap();
    let maps = plan.project(&f.basis, 3).unwrap();
    let equal_but_other_maps = plan.project(&f.basis, 3).unwrap();
    let mut full = Hybrid::new(&plan, None).unwrap();
    full.advance(3).unwrap();
    let full_checkpoint = full.checkpoint().unwrap();
    let reduced = Hybrid::new(&plan, Some(&maps)).unwrap();
    let reduced_checkpoint = reduced.checkpoint().unwrap();
    let others = [
        Hybrid::new(&other_plan, None).unwrap(),
        Hybrid::new(&plan, Some(&maps)).unwrap(),
    ];
    for mut other in others {
        let before = other.checkpoint().unwrap();
        let mut refresh = other.checkpoint().unwrap();
        assert_eq!(
            other.restore(&full_checkpoint),
            Err(HybridError::CheckpointBinding)
        );
        assert_eq!(
            full.checkpoint_into(&mut refresh),
            Err(HybridError::CheckpointBinding)
        );
        assert_state_exact(other.state(), before.state());
        assert_state_exact(refresh.state(), before.state());
        assert!(!other.failed());
    }
    let mut other = Hybrid::new(&plan, Some(&equal_but_other_maps)).unwrap();
    assert_eq!(
        other.restore(&reduced_checkpoint),
        Err(HybridError::CheckpointBinding)
    );
    assert_eq!(other.state().completed_steps, 0);
}
