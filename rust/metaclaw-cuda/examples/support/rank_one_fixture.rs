use metaclaw_harp::{
    compiled::{GaussianSource, PhysicalInput},
    local_coupling::physical::PreparedRankOne,
    physical::{CpmlSettings, Material, Solid},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn physical(dt: f64, steps: usize, nodes: Option<&[[usize; 3]]>) -> Result<PreparedRankOne> {
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [0.005, 0.006, 0.005, 0.006, 0.005, 0.006],
    }];
    PreparedRankOne::compile(
        PhysicalInput {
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
            frequencies: &[60e9],
            layers: [[1, 1]; 3],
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
            port_bounds: [0.007, 0.008, 0.007, 0.008, 0.007, 0.007],
            port_line: [[0.007, 0.0075, 0.007], [0.008, 0.0075, 0.007]],
            single_trace: false,
            field_points: &[[0.0105, 0.0105, 0.0105]],
            field_components: &[0, 1, 2, 3, 4, 5],
            flux_boxes: &[[0.003, 0.012, 0.003, 0.012, 0.003, 0.012]],
        },
        nodes,
    )
    .map_err(|e| format!("physical preparation: {e:?}").into())
}
