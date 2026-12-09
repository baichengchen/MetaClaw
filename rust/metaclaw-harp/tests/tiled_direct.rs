//! Actual opt-in halo schedule against native Direct, including global reductions.
#[path = "support/distributed_scene.rs"]
mod scene;
use metaclaw_harp::direct::{Config, Direct, ModalReduction, State, Threads};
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

fn compare(config: Config<'_>) {
    let mut reference = Direct::with_threads(config, Threads::exact(1).unwrap()).unwrap();
    reference.advance(160).unwrap();
    assert!(reference.state().he.iter().any(|&v| v != 0.));
    assert!(reference.state().hh.iter().any(|&v| v != 0.));
    assert!(reference.state().copper.iter().any(|&v| v != 0.));
    assert!(reference.state().observer_dft.iter().any(|v| v.re != 0.));
    assert!(reference.state().surface_dft.iter().any(|v| v.re != 0.));
    for extent in [[5, 7, 3], [8, 8, 8], [32, 32, 32]] {
        let mut tiled = Direct::with_tiles(config, extent, 1 << 20).unwrap();
        assert!(tiled.tile_halo_bytes().unwrap() > 0);
        for n in [1, 17, 42, 100] {
            tiled.advance(n).unwrap();
        }
        assert_bitwise(
            "tiled complete physical state",
            tiled.state(),
            reference.state(),
        );
        assert_eq!(tiled.endpoints(), reference.endpoints());
        tiled.reset();
        tiled.advance(160).unwrap();
        assert_bitwise("tiled reset and replay", tiled.state(), reference.state());
        tiled.reset();
        tiled.advance(41).unwrap();
        tiled.set_threads(Threads::exact(2).unwrap());
        assert!(tiled.tile_halo_bytes().is_none());
        tiled.advance(119).unwrap();
        assert_bitwise(
            "tiled to threaded transition",
            tiled.state(),
            reference.state(),
        );
    }
}
#[test]
fn tiled_uniform_preserves_copper_source_observers_surface_cpml() {
    let (prepared, _) = scene::physical(0.5e-12, 160);
    for reduction in [ModalReduction::Sequential, ModalReduction::Cuda256] {
        compare(prepared.config_with(false, reduction));
    }
}
#[test]
fn tiled_distributed_preserves_copper_source_observers_surface_cpml() {
    let (prepared, port) = scene::physical(0.5e-12, 160);
    compare(scene::physical_config(&prepared, &port, false));
}
#[test]
fn tile_admission_rejects_unsupported_packing_or_scratch_without_changing_config() {
    let (prepared, _) = scene::physical(0.5e-12, 8);
    let config = prepared.config_with(false, ModalReduction::Sequential);
    assert!(Direct::with_tiles(config, [4; 3], 1).is_err());
    assert!(Direct::with_tiles(config, [0, 4, 4], 1 << 20).is_err());
    let packed = prepared.config_with(true, ModalReduction::Sequential);
    assert!(Direct::with_tiles(packed, [4; 3], 1 << 20).is_err());
    let mut a = Direct::new(config).unwrap();
    let mut b = Direct::new(config).unwrap();
    a.advance(8).unwrap();
    b.advance(8).unwrap();
    assert_bitwise("rejected admission preserves default", a.state(), b.state());
}
