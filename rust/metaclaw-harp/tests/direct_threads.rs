//! The multithreaded CPU Direct cell sweeps are bitwise independent of the
//! thread count, the step blocking and mid-run thread changes.
//!
//! Scene (`support/distributed_scene.rs`): graded CPML (packed and dense
//! history), a passive Cu surface (copper auxiliary state), physical field
//! observers, a closed power monitor (surface DFT), and either the prepared
//! uniform modal port (Cuda256 and sequential reductions) or a compiled
//! `distributed_edges` port. Every state array is compared bit for bit.
//!
//! Run with `--nocapture` to print the compared scope.
#[path = "support/distributed_scene.rs"]
mod scene;

use metaclaw_harp::direct::{Config, Direct, ModalReduction, OwnedDirect, State, Threads};

const STEPS: usize = 320;

fn bits32(name: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    for (j, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{name}[{j}]: {x:e} != {y:e}");
    }
}

fn bits64<'a>(name: &str, a: impl Iterator<Item = &'a f64>, b: impl Iterator<Item = &'a f64>) {
    let (a, b): (Vec<_>, Vec<_>) = (a.collect(), b.collect());
    assert_eq!(a.len(), b.len(), "{name}: length");
    for (j, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{name}[{j}]: {x:e} != {y:e}");
    }
}

fn assert_bitwise(name: &str, a: &State, b: &State) {
    bits32(&format!("{name} e"), &a.e, &b.e);
    bits32(&format!("{name} h"), &a.h, &b.h);
    bits32(&format!("{name} he"), &a.he, &b.he);
    bits32(&format!("{name} hh"), &a.hh, &b.hh);
    bits64(&format!("{name} port"), a.port.iter(), b.port.iter());
    let complex = |v: &[metaclaw_harp::observe::Complex64]| {
        v.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>()
    };
    for (what, x, y) in [
        ("port_dft", &a.port_dft, &b.port_dft),
        ("observer_dft", &a.observer_dft, &b.observer_dft),
        ("surface_dft", &a.surface_dft, &b.surface_dft),
    ] {
        bits64(
            &format!("{name} {what}"),
            complex(x).iter(),
            complex(y).iter(),
        );
    }
    bits64(
        &format!("{name} history"),
        a.history.iter().flatten(),
        b.history.iter().flatten(),
    );
    bits64(&format!("{name} copper"), a.copper.iter(), b.copper.iter());
    assert_eq!(a.observer_samples, b.observer_samples, "{name} samples");
    assert_eq!(a.completed_steps, b.completed_steps, "{name} clock");
}

fn nonzero(v: &[f32]) -> usize {
    v.iter().filter(|x| **x != 0.).count()
}

fn run(config: Config<'_>, threads: Threads, blocks: &[usize]) -> (State, [usize; 2]) {
    let mut direct = Direct::with_threads(config, threads).unwrap();
    let mut done = 0;
    for &block in blocks {
        direct.advance(block).unwrap();
        done += block;
    }
    direct.advance(STEPS - done).unwrap();
    let partitions = direct.sweep_partitions();
    assert!(direct.is_finite());
    (direct.into_state(), partitions)
}

fn check_scene(name: &str, config: Config<'_>) {
    assert!(config.copper.is_some() && config.observer.is_some() && config.surface.is_some());
    let (ne, nh) = (config.layout.count(true), config.layout.count(false));
    let (reference, partitions) = run(config, Threads::exact(1).unwrap(), &[]);
    assert_eq!(partitions, [1, 1]);
    assert!(reference.port[1] != 0. && reference.port[2] != 0.);
    assert!(nonzero(&reference.he) > 0 && nonzero(&reference.hh) > 0);
    assert!(reference.copper.iter().any(|x| *x != 0.));
    assert!(reference.observer_dft.iter().any(|z| z.re != 0.));
    assert!(reference.surface_dft.iter().any(|z| z.re != 0.));
    for (threads, blocks) in [
        (2, &[1, 37][..]),
        (3, &[160][..]),
        (4, &[][..]),
        (7, &[5, 5, 5][..]),
        (16, &[100][..]),
        (61, &[1][..]),
    ] {
        let (state, partitions) = run(config, Threads::exact(threads).unwrap(), blocks);
        // A real parallel plan, not the sequential fallback.
        assert_eq!(partitions, [threads.min(ne), threads.min(nh)], "{name}");
        assert_bitwise(&format!("{name} threads={threads}"), &state, &reference);
    }
    let (state, _) = run(config, Threads::Auto, &[64]);
    assert_bitwise(&format!("{name} auto"), &state, &reference);
    // Thread changes between steps keep the trajectory bits.
    let mut direct = Direct::with_threads(config, Threads::exact(5).unwrap()).unwrap();
    direct.advance(100).unwrap();
    direct.set_threads(Threads::exact(1).unwrap());
    direct.advance(11).unwrap();
    direct.set_threads(Threads::exact(13).unwrap());
    direct.advance(STEPS - 111).unwrap();
    assert_bitwise(&format!("{name} switched"), direct.state(), &reference);
    println!(
        "{name}: {STEPS} steps, {ne} E / {nh} H cells, {} E / {} H CPML history, {} Cu states, {} observer and {} surface DFT bins; threads 1/2/3/4/7/16/61/auto/switched bitwise identical",
        reference.he.len(),
        reference.hh.len(),
        reference.copper.len(),
        reference.observer_dft.len(),
        reference.surface_dft.len()
    );
}

#[test]
fn thread_count_is_bitwise_invariant_with_distributed_port() {
    let (prepared, port) = scene::physical(0.5e-12, STEPS);
    for packed in [true, false] {
        check_scene(
            &format!("distributed packed={packed}"),
            scene::physical_config(&prepared, &port, packed),
        );
    }
}

#[test]
fn thread_count_is_bitwise_invariant_with_uniform_port() {
    let (prepared, _) = scene::physical(0.5e-12, STEPS);
    for (packed, reduction) in [
        (true, ModalReduction::Cuda256),
        (false, ModalReduction::Sequential),
    ] {
        check_scene(
            &format!("uniform packed={packed} {reduction:?}"),
            prepared.config_with(packed, reduction),
        );
    }
}

#[test]
fn owned_direct_matches_borrowed_direct_and_resets_exactly() {
    let (prepared, port) = scene::physical(0.5e-12, STEPS);
    let config = scene::physical_config(&prepared, &port, true);
    let mut borrowed = Direct::with_threads(config, Threads::exact(1).unwrap()).unwrap();
    borrowed.advance(STEPS).unwrap();
    let mut owned = OwnedDirect::new(config, Threads::exact(6).unwrap()).unwrap();
    assert_eq!(
        OwnedDirect::estimate_bytes(&config).unwrap(),
        owned.owned_bytes()
    );
    owned.advance(200).unwrap();
    owned.reset();
    assert_eq!(owned.state().completed_steps, 0);
    assert!(owned.state().e.iter().all(|x| *x == 0.));
    owned.advance(STEPS).unwrap();
    assert_bitwise("owned after reset", owned.state(), borrowed.state());
    assert_eq!(owned.endpoints(), borrowed.endpoints());
    let endpoints = owned.endpoints();
    assert_eq!(endpoints.port.len(), port.indices.len());
    for (j, &i) in port.indices.iter().enumerate() {
        assert_eq!(endpoints.port[j], f64::from(owned.state().e[i]));
    }
    assert!(endpoints.zero.is_empty());
    assert_eq!(endpoints.copper.len(), prepared.surface.indices.len());
    // Identical structure: resident update resets and replays exactly.
    assert!(owned.same_structure(&config));
    owned.update(config).unwrap();
    assert_eq!(owned.state().completed_steps, 0);
    owned.advance(STEPS).unwrap();
    assert_bitwise("owned after update", owned.state(), borrowed.state());
    // A loss-only change is resident; any structural change refuses.
    let mut lossy = prepared.ca.clone();
    lossy[0] *= 0.5;
    let mut changed = config;
    changed.coefficients.ca = &lossy;
    assert!(owned.same_structure(&changed));
    owned.update(changed).unwrap();
    let mut other = config;
    other.packed_cpml = false;
    assert!(!owned.same_structure(&other));
    assert!(owned.update(other).is_err());
    let mut dt = config;
    dt.dt *= 0.999;
    assert!(!owned.same_structure(&dt));
}
