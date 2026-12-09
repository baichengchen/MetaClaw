//! Owned native preparation from physical SI inputs to a complete Direct config.
//! The constitutive pole table is explicit, reviewed input; no Python importer.
use crate::{
    Error, YeeCoefficients,
    direct::{Config, Copper, ModalReduction, Observer, Port, SurfaceMonitor},
    physical::{
        CpmlSettings, Material, PhysicalMesh, PhysicalObserver, PhysicalPort, Solid,
        SurfaceGeometry, cpml_profiles,
    },
    power::PowerPlan,
    prepare::{CopperCoefficients, conduction_coefficients, copper_coefficients, gaussian_source},
};

#[derive(Clone, Copy, Debug)]
pub struct GaussianSource {
    pub amplitude: f64,
    pub phase: f64,
    pub frequency_hz: f64,
    pub width_hz: f64,
}

pub struct PhysicalInput<'a> {
    pub axes: [Vec<f64>; 3],
    pub materials: &'a [Material],
    pub dielectrics: &'a [Solid],
    pub conductors: &'a [Solid],
    pub dt: f64,
    pub steps: usize,
    pub source: GaussianSource,
    pub frequencies: &'a [f64],
    pub layers: [[usize; 2]; 3],
    pub cpml: CpmlSettings,
    pub poles: &'a [f64],
    pub residues: &'a [f64],
    pub fit_band_hz: [f64; 2],
    pub conductor_sigma_s_m: f64,
    pub port_bounds: [f64; 6],
    pub port_line: [[f64; 3]; 2],
    pub single_trace: bool,
    pub field_points: &'a [[f64; 3]],
    pub field_components: &'a [usize],
    pub flux_boxes: &'a [[f64; 6]],
}

pub struct PreparedPhysical {
    pub mesh: PhysicalMesh,
    pub surface: SurfaceGeometry,
    pub copper: CopperCoefficients,
    pub port: PhysicalPort,
    pub observer: PhysicalObserver,
    pub power: PowerPlan,
    pub widths: Vec<f32>,
    pub sh: Vec<f32>,
    pub ie: Vec<f32>,
    pub ca: Vec<f32>,
    pub cb: Vec<f32>,
    pub profiles: Vec<f32>,
    pub profiles_f64: Vec<f64>,
    pub pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub dt: f64,
}

impl PreparedPhysical {
    pub fn compile(input: PhysicalInput<'_>) -> Result<Self, Error> {
        if input.steps == 0
            || !input.dt.is_finite()
            || input.dt <= 0.
            || input.frequencies.is_empty()
            || input
                .frequencies
                .iter()
                .any(|f| !f.is_finite() || *f <= 0. || *f >= 0.5 / input.dt)
            || input.frequencies.windows(2).any(|w| w[0] >= w[1])
            || !input.fit_band_hz.iter().all(|x| x.is_finite())
            || input.fit_band_hz[0] <= 0.
            || input.fit_band_hz[0] >= input.fit_band_hz[1]
            || input
                .frequencies
                .iter()
                .any(|f| *f < input.fit_band_hz[0] || *f > input.fit_band_hz[1])
        {
            return Err(Error::InvalidCoefficient);
        }
        // The original flux compiler uses one symmetric layer count. Other
        // CPML cases need a distinct power-monitor contract, not silent coercion.
        if input
            .layers
            .iter()
            .flatten()
            .any(|&x| x != input.layers[0][0])
        {
            return Err(Error::InvalidGrid);
        }
        let mut mesh = PhysicalMesh::compile(
            input.axes,
            input.materials,
            input.dielectrics,
            input.conductors,
        )?;
        if input.dt >= mesh.cfl_limit() {
            return Err(Error::InvalidClock);
        }
        for s in input.dielectrics.iter().chain(input.conductors) {
            for a in 0..3 {
                let n = mesh.axes[a].len() - 1;
                if input.layers[a][0] + input.layers[a][1] >= n
                    || s.bounds[2 * a] <= mesh.axes[a][input.layers[a][0]]
                    || s.bounds[2 * a + 1] >= mesh.axes[a][n - input.layers[a][1]]
                {
                    return Err(Error::InvalidGrid);
                }
            }
        }
        let mut surface = mesh.install_copper_surface(input.materials, input.conductors)?;
        if surface.sigma_s_m != input.conductor_sigma_s_m {
            return Err(Error::InvalidCoefficient);
        }
        let (mut ca, mut cb) = conduction_coefficients(input.dt, &mesh.loss)?;
        let copper = copper_coefficients(
            input.dt,
            input.poles,
            input.residues,
            &surface.area_over_mass,
            &surface
                .indices
                .iter()
                .map(|&i| mesh.loss[i])
                .collect::<Vec<_>>(),
        )?;
        for (m, &i) in surface.indices.iter().enumerate() {
            ca[i] = copper.ca[m];
            cb[i] = copper.cb[m];
        }
        let port = PhysicalPort::compile(
            &mesh,
            &surface,
            input.port_bounds,
            input.port_line,
            &cb,
            &ca,
            input.dt,
            input.single_trace,
        )?;
        surface.original_mass = Vec::new();
        let profiles_f64 = cpml_profiles(&mesh, input.dt, input.layers, input.cpml)?;
        let profiles = profiles_f64.iter().map(|&x| x as f32).collect();
        let observer = PhysicalObserver::compile(
            &mesh,
            input.field_points,
            input.field_components,
            input.materials,
            input.dielectrics,
            input.conductors,
            &[input.port_bounds],
            &port.indices,
            input.layers,
            &profiles_f64,
        )?;
        let geometry: Vec<_> = input
            .conductors
            .iter()
            .chain(input.dielectrics)
            .cloned()
            .collect();
        let power = PowerPlan::compile(
            &mesh,
            &geometry,
            &port,
            input.port_bounds,
            &surface,
            input.layers[0][0],
            input.flux_boxes,
        )?;
        let pulse = gaussian_source(
            input.steps,
            input.dt,
            input.source.amplitude,
            input.source.frequency_hz,
            input.source.width_hz,
            input.source.phase,
        )?;
        let cast = |s: &[f64]| s.iter().map(|&x| x as f32).collect();
        Ok(Self {
            widths: cast(&mesh.widths),
            sh: cast(&mesh.sh),
            ie: cast(&mesh.ie),
            mesh,
            surface,
            copper,
            port,
            observer,
            power,
            ca,
            cb,
            profiles,
            profiles_f64,
            pulse,
            frequencies: input.frequencies.to_vec(),
            dt: input.dt,
        })
    }

    pub fn config(&self) -> Config<'_> {
        self.config_with(true, ModalReduction::Cuda256)
    }

    pub fn config_with(&self, packed_cpml: bool, reduction: ModalReduction) -> Config<'_> {
        Config {
            layout: self.mesh.layout,
            coefficients: YeeCoefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.mesh.pec,
            },
            dt: self.dt,
            pulse: &self.pulse,
            frequencies: &self.frequencies,
            resistance: 50.,
            port: Port::Uniform {
                indices: &self.port.indices,
                u: &self.port.u,
                metric: self.port.metric,
                zero_indices: &self.port.zero_indices,
                reduction,
            },
            copper: Some(Copper {
                indices: &self.surface.indices,
                alpha: &self.copper.alpha,
                beta: &self.copper.beta,
                coupling: &self.copper.coupling,
            }),
            observer: Some(Observer {
                offsets: &self.observer.offsets,
                indices: &self.observer.indices,
                coefficients: &self.observer.coefficients,
                magnetic: &self.observer.magnetic,
                frequencies: &self.frequencies,
            }),
            surface: Some(SurfaceMonitor {
                indices: &self.power.indices,
                magnetic: &self.power.magnetic,
                scales: &self.power.scales,
            }),
            packed_cpml,
            lumped_elements: &[],
        }
    }
}
