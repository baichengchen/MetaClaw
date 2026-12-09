//! Shared distributed-port executor cases for the CPU Direct test and the GPU
//! example (`metaclaw-cuda/examples/distributed_port_gpu.rs`).
//!
//! - [`NativeCase`]: the `port_models` native transcription fixtures
//!   (`distributed_native_float{32,64}.json`) embedded in a complete Direct
//!   configuration whose magnetic metric `sh` is zero. Then H never changes
//!   and the curl term is exactly `+0`, so a Direct step reduces to the
//!   fixture's `e = ca*e + cb*0`, port update, probe and DFT.
//! - [`physical`]: a prepared copper/CPML/observer/power-monitor scene with a
//!   distributed port compiled on its mesh (2 series x 3 parallel edges).
#![allow(dead_code)]
use metaclaw_harp::{
    Layout, YeeCoefficients,
    compiled::{GaussianSource, PhysicalInput, PreparedPhysical},
    direct::{Config, ModalReduction, Port},
    physical::{CpmlSettings, Material, Solid},
    port_models::{
        PortMesh,
        distributed::{DistributedPort, DistributedPortSpec},
    },
};
use serde_json::Value;
use std::path::Path;

pub fn fixture(dir: &Path, name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join(name)).expect("fixture"))
        .expect("fixture JSON")
}

pub fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

pub fn usizes(v: &Value) -> Vec<usize> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_u64().expect("index") as usize)
        .collect()
}

/// Native fixture case on the `distributed_compile.json` axis2 layout.
pub struct NativeCase {
    pub raw: Value,
    pub layout: Layout,
    pub widths: Vec<f64>,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    pub e0: Vec<f64>,
    pub h0: Vec<f64>,
    pub port: DistributedPort,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
    pub steps: usize,
}

impl NativeCase {
    /// `file` is `distributed_native_float32.json` or `..._float64.json`.
    pub fn load(dir: &Path, file: &str) -> Self {
        let v = fixture(dir, file);
        let compiled = fixture(dir, "distributed_compile.json");
        let axis2 = &compiled["cases"][2];
        assert_eq!(axis2["name"], "axis2");
        let ids = usizes(&v["port_indices"]);
        assert_eq!(usizes(&axis2["port_indices"]), ids);
        let cells = usizes(&axis2["cells"]);
        let layout = Layout::new([cells[0], cells[1], cells[2]]).expect("layout");
        assert_eq!(
            layout.v.to_vec(),
            usizes(&axis2["layout"])
                .iter()
                .map(|&x| x as i32)
                .collect::<Vec<_>>()
        );
        let widths = (0..3)
            .flat_map(|a| {
                f64s(&axis2["axes"][a])
                    .windows(2)
                    .map(|w| w[1] - w[0])
                    .collect::<Vec<_>>()
            })
            .collect();
        let (ne, nh) = (layout.count(true), layout.count(false));
        let a = &v["plan_arrays"];
        let m = &v["plan_metadata"];
        let nodes = usizes(&m["voltage_transverse_nodes"]);
        let port = DistributedPort {
            indices: ids.clone(),
            rate: f64s(&a["port_edge_rate"]),
            drive: f64s(&a["port_edge_drive"]),
            voltage: f64s(&a["port_edge_voltage"]),
            loop_indices: usizes(&a["port_loop_indices"]),
            loop_weights: f64s(&a["port_loop_weights"]),
            edge_conductance_siemens: f64s(&a["edge_conductance_siemens"]),
            edge_length_m: f64s(&a["edge_length_m"]),
            dual_area_m2: f64s(&a["dual_area_m2"]),
            unit_geometry_conductance_m: m["unit_geometry_conductance_m"].as_f64().unwrap(),
            axis: m["axis"].as_u64().unwrap() as usize,
            gap_length_m: m["gap_length_m"].as_f64().unwrap(),
            parallel_lines: m["parallel_lines"].as_u64().unwrap() as usize,
            series_edges: m["series_edges"].as_u64().unwrap() as usize,
            current_plane_interval: m["current_plane_interval"].as_u64().unwrap() as usize,
            voltage_transverse_nodes: [nodes[0], nodes[1], nodes[2]],
            current_plane_m: m["current_plane_m"].as_f64().unwrap(),
        };
        let fixture_ca = f64s(&v["ca"]);
        let fixture_cb = f64s(&v["cb"]);
        let (mut ca, mut cb) = (vec![1.; ne], vec![fixture_cb[0]; ne]);
        let mut e0 = vec![0.; ne];
        for (j, &i) in ids.iter().enumerate() {
            ca[i] = fixture_ca[j];
            cb[i] = fixture_cb[j];
            e0[i] = v["e0"][j].as_f64().unwrap();
        }
        let mut h0 = vec![0.; nh];
        for (j, &i) in port.loop_indices.iter().enumerate() {
            h0[i] = v["h0"][j].as_f64().unwrap();
        }
        Self {
            layout,
            widths,
            ca,
            cb,
            e0,
            h0,
            port,
            pulse: f64s(&v["pulse"]),
            frequencies: f64s(&v["frequencies"]),
            dt: v["dt"].as_f64().unwrap(),
            steps: v["steps"].as_u64().unwrap() as usize,
            raw: v,
        }
    }

    /// FP32 coefficient storage: (widths, sh=0, ie=1, ca, cb, identity CPML, pec).
    pub fn f32_coefficients(&self) -> F32Coefficients {
        let cast = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let (ne, nh) = (self.layout.count(true), self.layout.count(false));
        F32Coefficients {
            widths: cast(&self.widths),
            sh: vec![0.; nh],
            ie: vec![1.; ne],
            ca: cast(&self.ca),
            cb: cast(&self.cb),
            profiles: (0..self.layout.profile_rows())
                .flat_map(|_| [1., 0., 0.])
                .collect(),
            pec: vec![0; ne],
        }
    }

    /// FP32 Direct configuration with the distributed port; no Cu/observers.
    pub fn config<'a>(&'a self, c: &'a F32Coefficients, packed_cpml: bool) -> Config<'a> {
        Config {
            layout: self.layout,
            coefficients: c.borrow(),
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: 50.,
            port: Port::distributed(&self.port),
            copper: None,
            observer: None,
            surface: None,
            packed_cpml,
            lumped_elements: &[],
        }
    }

    /// Per-step port-edge E (as f64) and five-entry port state.
    pub fn trajectory(&self, step: usize) -> (Vec<f64>, Vec<f64>) {
        let row = &self.raw["trajectory"][step];
        (f64s(&row["e"]), f64s(&row["port"]))
    }
}

pub struct F32Coefficients {
    pub widths: Vec<f32>,
    pub sh: Vec<f32>,
    pub ie: Vec<f32>,
    pub ca: Vec<f32>,
    pub cb: Vec<f32>,
    pub profiles: Vec<f32>,
    pub pec: Vec<u8>,
}

impl F32Coefficients {
    pub fn borrow(&self) -> YeeCoefficients<'_> {
        YeeCoefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        }
    }
}

/// Distributed terminal: x gap of two 1 mm cells, three parallel y lines.
pub const PORT_BOUNDS: [f64; 6] = [0.007, 0.009, 0.006, 0.008, 0.007, 0.007];
pub const PORT_LINE: [[f64; 3]; 2] = [[0.007, 0.007, 0.007], [0.009, 0.007, 0.007]];

/// Prepared physical scene plus the distributed port compiled on its mesh
/// from the FP32 installed coefficients. Copper is a disjoint Cu cube.
pub fn physical(dt: f64, steps: usize) -> (PreparedPhysical, DistributedPort) {
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [0.004, 0.006, 0.004, 0.006, 0.004, 0.006],
    }];
    let prepared = PreparedPhysical::compile(PhysicalInput {
        axes: core::array::from_fn(|_| (0..=16).map(|i| i as f64 * 0.001).collect()),
        materials: &materials,
        dielectrics: &[],
        conductors: &copper,
        dt,
        steps,
        source: GaussianSource {
            amplitude: 20.,
            phase: 0.,
            frequency_hz: 60e9,
            width_hz: 20e9,
        },
        frequencies: &[50e9, 60e9, 70e9],
        layers: [[2, 2]; 3],
        cpml: CpmlSettings {
            reflection: 1e-8,
            kappa: 5.,
            alpha_rate: 0.05,
            grading_order: 3.,
        },
        poles: &[1e10, 1e11],
        residues: &[1e12, 1e13],
        fit_band_hz: [40e9, 80e9],
        conductor_sigma_s_m: 58e6,
        port_bounds: PORT_BOUNDS,
        port_line: PORT_LINE,
        single_trace: false,
        field_points: &[[0.0105, 0.0105, 0.0105], [0.0085, 0.0075, 0.0095]],
        field_components: &[0, 1, 2, 3, 4, 5],
        flux_boxes: &[[0.003, 0.012, 0.003, 0.012, 0.003, 0.012]],
    })
    .expect("physical preparation");
    let spec = DistributedPortSpec {
        integration_line_m: PORT_LINE,
        reference_ohm: 50.,
        sheet_bounds_m: PORT_BOUNDS,
    };
    let mesh = PortMesh::from_physical(&prepared.mesh, &prepared.port.indices);
    let port = DistributedPort::compile(
        &spec,
        &mesh,
        &prepared.cb,
        &prepared.ca,
        prepared.dt,
        &prepared.surface.indices,
    )
    .expect("distributed port compile");
    (prepared, port)
}

/// The prepared FP32 Direct configuration with its port replaced.
pub fn physical_config<'a>(
    prepared: &'a PreparedPhysical,
    port: &'a DistributedPort,
    packed_cpml: bool,
) -> Config<'a> {
    let mut config = prepared.config_with(packed_cpml, ModalReduction::Cuda256);
    config.port = Port::distributed(port);
    config
}
