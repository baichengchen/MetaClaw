//! Arithmetic and cache-ownership checks; no physical qualification is implied.
use super::*;
use crate::{
    Error, Layout,
    float64::{Coefficients, hybrid::Hybrid},
};

struct Fixture {
    layout: Layout,
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    loss: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
    port: Vec<usize>,
    g: Vec<f64>,
    pulse: Vec<f64>,
    frequencies: Vec<f64>,
    local: Vec<usize>,
    dt: f64,
}

impl Fixture {
    fn new() -> Self {
        let v: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/hybrid-cpu-oracle-01.json"
        ))
        .unwrap();
        let values = |v: &Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect::<Vec<_>>()
        };
        let ids = |v: &Value| {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        };
        let a = &v["arrays"];
        let m = &v["metrics"];
        let shape = ids(&v["cells"]);
        let dt = v["dt"].as_f64().unwrap();
        let loss = values(&m["loss"]);
        let local = ids(&v["local"]["local_indices"]);
        let port = ids(&a["indices"]);
        let source = values(&m["source"]);
        let g = port
            .iter()
            .map(|id| source[local.iter().position(|i| i == id).unwrap()])
            .collect();
        Self {
            layout: Layout::new([shape[0], shape[1], shape[2]]).unwrap(),
            widths: values(&m["widths"]),
            sh: values(&m["sh"]),
            ie: values(&m["ie"]),
            ca: loss
                .iter()
                .map(|r| (1. - dt * r / 2.) / (1. + dt * r / 2.))
                .collect(),
            cb: loss.iter().map(|r| dt / (1. + dt * r / 2.)).collect(),
            loss,
            profiles: values(&a["profiles"]),
            pec: ids(&a["pec"]).iter().map(|x| *x as u8).collect(),
            port,
            g,
            pulse: values(&a["pulse"]),
            frequencies: values(&a["frequencies"]),
            local,
            dt,
        }
    }

    fn config(&self) -> Config<'_> {
        Config {
            layout: self.layout,
            coefficients: Coefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: 50.,
            indices: &self.port,
            g: &self.g,
            observer: None,
        }
    }

    fn update_clock(&mut self, dt: f64) {
        self.dt = dt;
        for i in 0..self.loss.len() {
            let r = self.loss[i];
            self.ca[i] = (1. - dt * r / 2.) / (1. + dt * r / 2.);
            self.cb[i] = dt / (1. + dt * r / 2.);
        }
    }
}

fn seeded(f: &Fixture) -> FactorCache64 {
    let mut cache = FactorCache64::default();
    let stage = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    assert!(!stage.record().cache_hit);
    cache.commit(&stage).unwrap();
    cache
}

fn exact_new_factor(cache: &FactorCache64, changed: &Fixture) {
    let stage = cache
        .stage(changed.config(), &changed.local, &changed.loss, false)
        .unwrap();
    assert!(stage.record().rebuilt);
    assert!(!stage.record().cache_hit);
    let fresh = Plan::prepare(changed.config(), &changed.local, &changed.loss).unwrap();
    for (actual, expected) in [
        (stage.plan().operator().schur(), fresh.operator().schur()),
        (
            stage.plan().operator().old_action(),
            fresh.operator().old_action(),
        ),
        (
            stage.plan().operator().inverse(),
            fresh.operator().inverse(),
        ),
    ] {
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn unchanged_factors_and_source_only_edits_keep_fresh_fields() {
    let f = Fixture::new();
    let cache = seeded(&f);
    let unchanged = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    assert!(unchanged.record().cache_hit);
    let mut changed = Fixture::new();
    changed.pulse[0] *= 2.;
    let source_only = cache
        .stage(changed.config(), &changed.local, &changed.loss, false)
        .unwrap();
    assert!(source_only.record().cache_hit);
    assert!(
        unchanged
            .plan()
            .preparation()
            .shares_factor_storage(&source_only.plan().preparation())
    );
    let mut a = Hybrid::new(unchanged.plan(), None, 1 << 20).unwrap();
    let mut b = Hybrid::new(source_only.plan(), None, 1 << 20).unwrap();
    assert_eq!(a.state(), b.state());
    assert!(a.state().e.iter().chain(&a.state().h).all(|&x| x == 0.));
    a.advance(12, || false).unwrap();
    b.advance(12, || false).unwrap();
    assert_ne!(a.state(), b.state());
    let mut c = Hybrid::new(source_only.plan(), None, 1 << 20).unwrap();
    assert_eq!(c.state().completed_steps, 0);
    c.advance(12, || false).unwrap();
    assert_eq!(b.state(), c.state());
}

#[test]
fn local_material_loss_clock_shared_interface_and_port_rebuild_exactly() {
    let f = Fixture::new();
    let cache = seeded(&f);
    let mut changed = Fixture::new();
    changed.ie[changed.local[0]] *= 1.01;
    exact_new_factor(&cache, &changed);
    let mut changed = Fixture::new();
    changed.loss[changed.local[0]] += 0.125;
    changed.update_clock(changed.dt);
    exact_new_factor(&cache, &changed);
    let mut changed = Fixture::new();
    changed.update_clock(changed.dt * 0.99);
    exact_new_factor(&cache, &changed);
    let prepared = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    let magnetic = prepared.plan().magnetic_indices()[0];
    let mut changed = Fixture::new();
    changed.sh[magnetic] *= 1.01;
    exact_new_factor(&cache, &changed);
    let mut changed = Fixture::new();
    changed.g[0] *= 1.01;
    exact_new_factor(&cache, &changed);
}

#[test]
fn changed_exterior_material_correctly_reuses_local_factors() {
    let f = Fixture::new();
    let cache = seeded(&f);
    let mut changed = Fixture::new();
    let outside = (0..changed.ie.len())
        .find(|i| !changed.local.contains(i))
        .unwrap();
    changed.ie[outside] *= 1.01;
    let stage = cache
        .stage(changed.config(), &changed.local, &changed.loss, false)
        .unwrap();
    assert!(stage.record().cache_hit);
}

#[test]
fn cpml_ordering_grid_and_unsupported_load_refuse_without_mutation() {
    let f = Fixture::new();
    let cache = seeded(&f);
    let mut changed = Fixture::new();
    let (component, coords) = changed.layout.decode(changed.local[0], true);
    let axis = (component + 1) % 3;
    let row = changed.layout.profile_row(axis, coords[axis] + 1, true);
    changed.profiles[3 * row + 1] = 1e-60;
    assert!(matches!(
        cache.stage(changed.config(), &changed.local, &changed.loss, false),
        Err(HybridError::LocalCpml)
    ));
    let mut local = f.local.clone();
    local.swap(0, 1);
    assert!(matches!(
        cache.stage(f.config(), &local, &f.loss, false),
        Err(HybridError::Input(Error::DuplicateIndex))
    ));
    let mut config = f.config();
    config.layout = Layout::new([2, 2, 2]).unwrap();
    assert!(cache.stage(config, &f.local, &f.loss, false).is_err());
    let mut config = f.config();
    config.resistance = 75.;
    assert!(matches!(
        cache.stage(config, &f.local, &f.loss, false),
        Err(HybridError::UnsupportedPort)
    ));
    assert!(
        cache
            .stage(f.config(), &f.local, &f.loss, false)
            .unwrap()
            .record()
            .cache_hit
    );
}

#[test]
fn transaction_rejects_stale_and_foreign_stages_and_preserves_forced_fresh() {
    let f = Fixture::new();
    let mut cache = seeded(&f);
    let a = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    let b = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    let mut foreign = FactorCache64::default();
    assert!(foreign.commit(&a).is_err());
    assert!(!foreign.has_accepted_factors());
    cache.commit(&a).unwrap();
    assert!(cache.commit(&b).is_err());
    let fresh = cache.stage(f.config(), &f.local, &f.loss, true).unwrap();
    assert!(!fresh.record().cache_hit);
    assert!(fresh.record().forced_fresh);
    assert!(
        !a.plan()
            .preparation()
            .shares_factor_storage(&fresh.plan().preparation())
    );
    let check = cache.stage(f.config(), &f.local, &f.loss, false).unwrap();
    assert!(
        a.plan()
            .preparation()
            .shares_factor_storage(&check.plan().preparation())
    );
    assert_eq!(check.record().to_json()["dynamic_state_reused"], false);
}
