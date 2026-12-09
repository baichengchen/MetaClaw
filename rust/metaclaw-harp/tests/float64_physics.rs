//! FP64 Direct physics (surface-admittance copper, closed power monitor,
//! uniform-current mode, distributed edges) against the Python CPU float64
//! native loop (`antenna_cpu.cpp`, REAL=double), and the FP64 scene binding
//! against the Python Evaluator's prepared arrays. Fixture:
//! `tools/gen_float64_physics_fixtures.py` -> `fixtures/float64_physics/coupon.json`.
//!
//! Small arithmetic fixtures only; no physical qualification or timing.
use metaclaw_harp::{
    Error, Layout,
    float64::{
        Coefficients,
        executor::{
            Config, Copper, Direct, Distributed, ModalReduction, Physics, SurfaceMonitor, Terminal,
            Uniform,
        },
    },
    observe::Complex64,
    scene::ScenePlan,
};
use serde_json::Value;
use std::sync::OnceLock;

fn fixture() -> &'static Value {
    static F: OnceLock<Value> = OnceLock::new();
    F.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/float64_physics/coupon.json"
        );
        let v: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("fixture"))
            .expect("fixture JSON");
        assert_eq!(v["schema"], "metaclaw.harp.fp64-physics-oracle/1");
        v
    })
}
fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}
fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}
fn dense(v: &Value) -> Vec<f64> {
    let mut out = vec![0.; v["length"].as_u64().unwrap() as usize];
    for (i, x) in ids(&v["indices"]).into_iter().zip(f64s(&v["values"])) {
        out[i] = x;
    }
    out
}
/// The generator's exact integer formula, `((i*m) % n - n/2) * scale`.
fn initial(n: usize, multiplier: i64, modulus: i64, scale: f64) -> Vec<f64> {
    (0..n as i64)
        .map(|i| ((i * multiplier) % modulus - modulus / 2) as f64 * scale)
        .collect()
}
fn flat(v: &[Complex64]) -> Vec<f64> {
    v.iter().flat_map(|z| [z.re, z.im]).collect()
}

/// Owned arrays of one fixture case.
struct Case {
    raw: &'static Value,
    layout: Layout,
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
    pulse: Vec<f64>,
    frequencies: Vec<f64>,
    indices: Vec<usize>,
    g: Vec<f64>,
    skin: Vec<usize>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    coupling: Vec<f64>,
    u: Vec<f64>,
    zero: Vec<usize>,
    rate: Vec<f64>,
    drive: Vec<f64>,
    voltage: Vec<f64>,
    loop_indices: Vec<usize>,
    loop_weights: Vec<f64>,
    monitor: Option<(Vec<usize>, Vec<bool>, Vec<f64>)>,
}
impl Case {
    fn load(name: &str) -> Self {
        let f = fixture();
        let c = &f["common"];
        let raw = &f["cases"][name];
        let cells = ids(&raw["layout_cells"]);
        let layout = Layout::new([cells[0], cells[1], cells[2]]).unwrap();
        let get = |k: &str| raw.get(k).map_or(vec![], f64s);
        let monitor = raw.get("monitor").map(|m| {
            (
                ids(&m["indices"]),
                ids(&m["magnetic"]).iter().map(|&x| x != 0).collect(),
                f64s(&m["scales"]),
            )
        });
        assert_eq!(f["pec_count"], 0);
        Self {
            raw,
            layout,
            widths: f64s(&c["widths"]),
            sh: f64s(&c["sh"]),
            ie: f64s(&c["ie"]),
            ca: f64s(&c["ca"]),
            cb: f64s(&c["cb"]),
            profiles: f64s(&c["profiles"]),
            pec: vec![0; layout.count(true)],
            pulse: f64s(&raw["pulse"]),
            frequencies: f64s(&raw["frequencies"]),
            indices: ids(&raw["indices"]),
            g: get("g"),
            skin: ids(&raw["skin_indices"]),
            alpha: f64s(&raw["skin_alpha"]),
            beta: f64s(&raw["skin_beta"]),
            coupling: f64s(&raw["skin_coupling"]),
            u: get("port_mode_u"),
            zero: raw.get("port_zero_indices").map_or(vec![], ids),
            rate: get("port_edge_rate"),
            drive: get("port_edge_drive"),
            voltage: get("port_edge_voltage"),
            loop_indices: raw.get("port_loop_indices").map_or(vec![], ids),
            loop_weights: get("port_loop_weights"),
            monitor,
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
            dt: self.raw["dt"].as_f64().unwrap(),
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: self.raw["resistance"].as_f64().unwrap(),
            indices: &self.indices,
            g: &self.g,
            observer: None,
        }
    }
    fn physics(&self, reduction: ModalReduction) -> Physics<'_> {
        let terminal = match self.raw["terminal"].as_str().unwrap() {
            "rank_one" => Terminal::RankOne,
            "uniform" => Terminal::Uniform(Uniform {
                u: &self.u,
                metric: self.raw["port_mode_metric"].as_f64().unwrap(),
                zero_indices: &self.zero,
                reduction,
            }),
            "distributed" => Terminal::Distributed(Distributed {
                rate: &self.rate,
                drive: &self.drive,
                voltage: &self.voltage,
                loop_indices: &self.loop_indices,
                loop_weights: &self.loop_weights,
            }),
            other => panic!("terminal {other}"),
        };
        Physics {
            lumped_elements: &[],
            terminal,
            copper: Some(Copper {
                indices: &self.skin,
                alpha: &self.alpha,
                beta: &self.beta,
                coupling: &self.coupling,
            }),
            surface: self
                .monitor
                .as_ref()
                .map(|(indices, magnetic, scales)| SurfaceMonitor {
                    indices,
                    magnetic,
                    scales,
                }),
        }
    }
    /// The generator's initial E, H and copper state; zero CPML histories.
    fn run<'a>(&'a self, physics: Physics<'a>) -> (Direct<'a>, Vec<(&'static str, Vec<f64>)>) {
        let (ne, nh) = (self.layout.count(true), self.layout.count(false));
        let mut d = Direct::with_physics(self.config(), physics, usize::MAX).unwrap();
        d.initialize(
            &initial(ne, 7919, 2001, 1e-6),
            &initial(nh, 104729, 2003, 1e-9),
            &vec![0.; 2 * ne],
            &vec![0.; 2 * nh],
        )
        .unwrap();
        d.initialize_copper(&initial(self.coupling.len(), 15485863, 1999, 1e-12))
            .unwrap();
        let steps = self.raw["steps"].as_u64().unwrap() as usize;
        assert_eq!(d.advance(steps, || false).unwrap(), steps);
        let s = d.state();
        let mut actual = vec![
            ("e", s.e.clone()),
            ("h", s.h.clone()),
            ("he", s.he.clone()),
            ("hh", s.hh.clone()),
            ("port", s.port.to_vec()),
            ("dft", flat(&s.port_dft)),
            ("history", s.history.iter().flatten().copied().collect()),
            ("skin_state", d.copper_state().to_vec()),
        ];
        if self.monitor.is_some() {
            actual.push(("monitor_dft", flat(d.surface_dft())));
        }
        (d, actual)
    }
    fn expected(&self, name: &str) -> Vec<f64> {
        let v = &self.raw["expected"][name];
        if v.get("length").is_some() {
            dense(v)
        } else {
            f64s(v)
        }
    }
}

/// (max absolute difference, max difference relative to max |reference|,
/// bitwise) for one array.
fn difference(actual: &[f64], reference: &[f64]) -> (f64, f64, bool) {
    assert_eq!(actual.len(), reference.len());
    let max = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let scale = reference.iter().map(|x| x.abs()).fold(0., f64::max);
    let bitwise = actual
        .iter()
        .zip(reference)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    (max, if scale > 0. { max / scale } else { max }, bitwise)
}

fn check(name: &str, case: &Case, actual: &[(&'static str, Vec<f64>)], limit: f64) -> f64 {
    let mut worst = 0f64;
    for (array, values) in actual {
        let reference = case.expected(array);
        assert!(
            values.iter().all(|v| v.is_finite()),
            "{name} {array} nonfinite"
        );
        let (abs, rel, bitwise) = difference(values, &reference);
        println!(
            "{name:>22} {array:>12}: n={:>6} max_abs={abs:.3e} max_rel={rel:.3e} bitwise={bitwise}",
            values.len()
        );
        assert!(rel <= limit, "{name} {array} relative difference {rel:e}");
        worst = worst.max(rel);
    }
    worst
}

#[test]
fn fp64_direct_physics_matches_python_cpu_float64_native_loop() {
    for name in ["rank_one", "uniform", "distributed"] {
        let case = Case::load(name);
        let (_, actual) = case.run(case.physics(ModalReduction::Sequential));
        // The native CPU loop is sequential; every array must be bitwise.
        let worst = check(&format!("{name}/python-cpu"), &case, &actual, 0.);
        assert_eq!(worst, 0.);
        for (array, values) in &actual {
            let (_, _, bitwise) = difference(values, &case.expected(array));
            assert!(bitwise, "{name} {array} not bitwise");
        }
    }
}

#[test]
fn uniform_cuda_reduction_tree_stays_within_rounding_of_the_sequential_native_sum() {
    let case = Case::load("uniform");
    let (_, actual) = case.run(case.physics(ModalReduction::Cuda256));
    // The CUDA 256-lane tree only reassociates the modal reduction.
    let worst = check("uniform/cuda256-vs-cpu", &case, &actual, 1e-13);
    println!("uniform Cuda256 tree vs sequential native: worst relative {worst:.3e}");
}

#[test]
fn reset_reproduces_a_fresh_physics_trajectory_and_cancel_is_between_steps() {
    let case = Case::load("uniform");
    let physics = case.physics(ModalReduction::Sequential);
    let mut d = Direct::with_physics(case.config(), physics, usize::MAX).unwrap();
    d.advance(5, || false).unwrap();
    let state = d.state().clone();
    let copper = d.copper_state().to_vec();
    let surface = d.surface_dft().to_vec();
    assert!(copper.iter().any(|&q| q != 0.));
    assert!(surface.iter().any(|z| z.re != 0. || z.im != 0.));
    d.reset();
    assert!(d.copper_state().iter().all(|&q| q == 0.));
    let mut calls = 0;
    assert_eq!(
        d.advance(5, || {
            calls += 1;
            calls > 2
        })
        .unwrap(),
        2
    );
    d.reset();
    d.advance(5, || false).unwrap();
    assert_eq!(d.state(), &state);
    assert_eq!(d.copper_state(), &copper[..]);
    assert_eq!(d.surface_dft(), &surface[..]);
    assert!(d.initialize_copper(&copper).is_err());
}

#[test]
fn physics_admission_refuses_shape_overlap_coefficient_and_budget_errors() {
    let case = Case::load("uniform");
    let config = case.config();
    let base = case.physics(ModalReduction::Sequential);
    let refuse = |p: Physics<'_>| Direct::with_physics(config, p, usize::MAX).err();
    assert_eq!(refuse(base), None);
    // A copper edge may not coincide with a driven or constrained edge.
    let mut overlap = case.skin.clone();
    overlap[0] = case.indices[0];
    let mut p = base;
    p.copper = Some(Copper {
        indices: &overlap,
        ..base.copper.unwrap()
    });
    assert_eq!(refuse(p), Some(Error::Overlap));
    let mut repeated = case.skin.clone();
    repeated[1] = repeated[0];
    p.copper = Some(Copper {
        indices: &repeated,
        ..base.copper.unwrap()
    });
    assert_eq!(refuse(p), Some(Error::DuplicateIndex));
    let unstable: Vec<f64> = case.alpha.iter().map(|_| 1.5).collect();
    p.copper = Some(Copper {
        alpha: &unstable,
        ..base.copper.unwrap()
    });
    assert_eq!(refuse(p), Some(Error::InvalidCoefficient));
    p.copper = Some(Copper {
        coupling: &case.coupling[1..],
        ..base.copper.unwrap()
    });
    assert_eq!(refuse(p), Some(Error::Shape));
    // The uniform mode replaces g and needs a positive metric and full u.
    let mut with_g = config;
    let g = vec![1.; case.indices.len()];
    with_g.g = &g;
    assert_eq!(
        Direct::with_physics(with_g, base, usize::MAX).err(),
        Some(Error::Shape)
    );
    let Terminal::Uniform(m) = base.terminal else {
        panic!("uniform case")
    };
    p = base;
    p.terminal = Terminal::Uniform(Uniform { metric: 0., ..m });
    assert_eq!(refuse(p), Some(Error::InvalidCoefficient));
    p.terminal = Terminal::Uniform(Uniform {
        u: &case.u[1..],
        ..m
    });
    assert_eq!(refuse(p), Some(Error::Shape));
    let zero_on_port = [case.indices[0]];
    p.terminal = Terminal::Uniform(Uniform {
        zero_indices: &zero_on_port,
        ..m
    });
    assert_eq!(refuse(p), Some(Error::Overlap));
    // Monitor rosters are range-checked per field.
    let (mi, mm, ms) = case.monitor.as_ref().unwrap();
    let mut far = mi.clone();
    far[0] = case.layout.count(mm[0]) + 7;
    p = base;
    p.surface = Some(SurfaceMonitor {
        indices: &far,
        magnetic: mm,
        scales: ms,
    });
    assert_eq!(refuse(p), Some(Error::InvalidIndex));
    p.surface = Some(SurfaceMonitor {
        indices: mi,
        magnetic: mm,
        scales: &ms[1..],
    });
    assert_eq!(refuse(p), Some(Error::Shape));
    // Every extra dynamic buffer is charged to the owned-byte cap.
    let plain = config.workspace_bytes().unwrap();
    let extra = base.workspace_bytes(&config).unwrap();
    assert!(extra > 0);
    assert!(Direct::with_physics(config, base, plain + extra).is_ok());
    assert_eq!(
        Direct::with_physics(config, base, plain + extra - 1).err(),
        Some(Error::Overflow)
    );
}

/// Python-compatible scene request of one fixture case.
fn plan(name: &str) -> Result<ScenePlan, String> {
    let r = &fixture()["cases"][name]["request"];
    ScenePlan::from_request(
        &r["scene"],
        r.get("candidate").filter(|c| !c.is_null()),
        &r["settings"],
    )
}

#[test]
fn fp64_scene_binds_copper_power_and_distributed_port_like_python() {
    for name in ["rank_one", "distributed"] {
        let case = Case::load(name);
        let plan = plan(name).unwrap_or_else(|e| panic!("{name} scene: {e}"));
        let p = plan.prepare_forward_f64(0).unwrap();
        assert!(p.has_extended_physics());
        assert!(p.rank_one_config().is_err());
        assert_eq!(p.mesh.layout.v, case.layout.v);
        assert_eq!(p.indices, case.indices);
        let copper = p.copper.as_ref().expect("bound copper");
        assert_eq!(copper.surface.indices, case.skin);
        let mut rows = vec![
            ("ca", difference(&p.ca, &case.ca)),
            ("cb", difference(&p.cb, &case.cb)),
            ("ie", difference(&p.mesh.ie, &case.ie)),
            ("sh", difference(&p.mesh.sh, &case.sh)),
            ("profiles", difference(&p.profiles, &case.profiles)),
            ("alpha", difference(&copper.coefficients.alpha, &case.alpha)),
            ("beta", difference(&copper.coefficients.beta, &case.beta)),
            (
                "coupling",
                difference(&copper.coefficients.coupling, &case.coupling),
            ),
        ];
        match name {
            "rank_one" => {
                rows.push(("g", difference(&p.g, &case.g)));
                let m = p.radiation.as_ref().expect("bound monitors");
                let (mi, mm, ms) = case.monitor.as_ref().unwrap();
                assert_eq!(&m.indices, mi);
                assert_eq!(&m.magnetic, mm);
                rows.push(("monitor_scales", difference(&m.scales, ms)));
                assert!(p.distributed.is_none());
            }
            _ => {
                let d = p.distributed.as_ref().expect("bound distributed port");
                assert_eq!(d.indices, case.indices);
                assert_eq!(d.loop_indices, case.loop_indices);
                rows.push(("port_edge_rate", difference(&d.rate, &case.rate)));
                rows.push(("port_edge_drive", difference(&d.drive, &case.drive)));
                rows.push(("port_edge_voltage", difference(&d.voltage, &case.voltage)));
                rows.push((
                    "port_loop_weights",
                    difference(&d.loop_weights, &case.loop_weights),
                ));
                assert!(p.radiation.is_none());
            }
        }
        // Away from the copper surface the FP64 coefficients are exact; the
        // shared surface install (areas over masses) is a ULP-class quantity
        // in surface_copper_parity (<= 1e-12 relative), and so are the copper
        // couplings and copper-DOF ca/cb derived from it here.
        let skin: std::collections::BTreeSet<_> = case.skin.iter().copied().collect();
        let away = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .enumerate()
                .all(|(i, (x, y))| skin.contains(&i) || x.to_bits() == y.to_bits())
        };
        assert!(away(&p.ca, &case.ca) && away(&p.cb, &case.cb));
        for (array, (abs, rel, bitwise)) in rows {
            println!(
                "{:>22} {array:>18}: max_abs={abs:.3e} max_rel={rel:.3e} bitwise={bitwise}",
                format!("{name}/scene")
            );
            let copper_derived = ["ca", "cb", "coupling"].contains(&array);
            let limit = if copper_derived { 1e-12 } else { 1e-13 };
            assert!(rel <= limit, "{name} scene {array} relative {rel:e}");
        }
        // The complete binding admits and runs every bound feature.
        let (config, physics) = p.direct_binding();
        assert!(physics.copper.is_some());
        assert_eq!(physics.surface.is_some(), name == "rank_one");
        assert_eq!(
            matches!(physics.terminal, Terminal::Distributed(_)),
            name == "distributed"
        );
        assert_eq!(config.g.is_empty(), name == "distributed");
        let mut d = p.direct(usize::MAX).unwrap();
        assert_eq!(d.advance(4, || false).unwrap(), 4);
        assert_eq!(d.state().port[4], 4.);
    }
}

#[test]
fn rank_one_scene_without_extended_physics_keeps_its_plain_config() {
    let raw = &fixture()["cases"]["rank_one"]["request"];
    let mut settings = raw["settings"].clone();
    let object = settings.as_object_mut().unwrap();
    object.remove("finite_conductor");
    object.remove("power_outputs");
    // Without surface copper the coupon is volume conductivity; still admitted.
    let plan = ScenePlan::from_request(&raw["scene"], None, &settings).expect("plain scene");
    let p = plan.prepare_forward_f64(0).unwrap();
    assert!(!p.has_extended_physics());
    let config = p.rank_one_config().unwrap();
    assert_eq!(config.g, &p.g[..]);
    let (_, physics) = p.direct_binding();
    assert!(physics.is_rank_one_only());
}
