//! Prepared, opt-in broadband TFSF commutator on the production Yee operator.
//! No solver state or source arrays are allocated during a reference step.
use crate::{
    Layout,
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::{CpmlSettings, PhysicalMesh, cpml_profiles},
    plane_wave::{PreparedPulse, Spec},
};
use rustfft::num_complex::Complex64 as C;

use crate::physical::{MU0, PhysicalAssemblyPlan};
use crate::plane_wave::{Mode, PulseTiming};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialState {
    Exact,
    Zero,
}

fn doubled(layout: &Layout, i: usize, electric: bool) -> (usize, [usize; 3]) {
    let (component, q) = layout.decode(i, electric);
    (
        component,
        std::array::from_fn(|a| {
            if electric {
                2 * q[a] + if a == component { 1 } else { 2 }
            } else {
                2 * q[a] + usize::from(a != component)
            }
        }),
    )
}

fn contains(nodes: &[[usize; 2]; 3], g: [usize; 3], inset: usize) -> bool {
    (0..3)
        .all(|a| (nodes[a][0] + inset) * 2 <= g[a] && g[a] <= nodes[a][1].saturating_sub(inset) * 2)
}

fn box_grid(
    axes: &[Vec<f64>; 3],
    bounds: [[f64; 2]; 3],
    layers: [[usize; 2]; 3],
) -> Result<([[usize; 2]; 3], [f64; 3])> {
    let mut nodes = [[0; 2]; 3];
    let mut widths = [0.; 3];
    for a in 0..3 {
        let axis = &axes[a];
        for side in 0..2 {
            let x = bounds[a][side];
            let p = axis.partition_point(|&v| v < x);
            nodes[a][side] = [p.saturating_sub(1), p]
                .into_iter()
                .find(|&i| {
                    i < axis.len()
                        && (axis[i] - x).abs()
                            <= 1e-9
                                * (axis[i.min(axis.len() - 2) + 1] - axis[i.min(axis.len() - 2)])
                })
                .ok_or("Plane-wave TFSF box faces must lie on mesh nodes")?;
        }
        let [lo, hi] = nodes[a];
        let n = axis.len() - 1;
        if lo >= hi
            || hi - lo < 4
            || lo < layers[a][0].saturating_add(2)
            || hi.saturating_add(2).saturating_add(layers[a][1]) > n
        {
            return Err(
                "Plane-wave TFSF surface requires a two-cell vacuum collar outside CPML".into(),
            );
        }
        widths[a] = axis[lo + 1] - axis[lo];
        if axis[lo - 2..=hi + 2]
            .windows(2)
            .any(|w| ((w[1] - w[0]) / widths[a] - 1.).abs() > 1e-10)
        {
            return Err("Plane-wave analytic propagation requires uniform cells within two cells of the total-field box".into());
        }
    }
    Ok((nodes, widths))
}

fn neighbours(layout: &Layout, i: usize, electric: bool) -> [Option<usize>; 4] {
    let (c, q) = layout.decode(i, electric);
    let mut g = q.map(|x| x as i32);
    let mut out = [None; 4];
    if electric {
        for (a, g) in g.iter_mut().enumerate() {
            *g += i32::from(a != c);
        }
        for (term, a) in (0..3).filter(|&a| a != c).enumerate() {
            let mut next = g;
            next[3 - a - c] -= 1;
            out[2 * term] = layout.magnetic_index(a, g);
            out[2 * term + 1] = layout.magnetic_index(a, next);
        }
    } else {
        for term in 0..2 {
            let mut next = g;
            next[(c + 1 + term) % 3] += 1;
            let a = (c + 2 - term) % 3;
            out[2 * term] = layout.electric_index(a, g);
            out[2 * term + 1] = layout.electric_index(a, next);
        }
    }
    out
}

fn support(
    layout: &Layout,
    nodes: &[[usize; 2]; 3],
    electric: bool,
    dst: &[bool],
    src: &[bool],
) -> (Vec<u64>, BTreeSet<usize>) {
    let mut rows = Vec::new();
    let mut inputs = BTreeSet::new();
    for (i, &inside) in dst.iter().enumerate() {
        let (_, g) = doubled(layout, i, electric);
        if !(0..3).all(|a| g[a] + 1 >= 2 * nodes[a][0] && g[a] <= 2 * nodes[a][1] + 1)
            || (0..3).all(|a| g[a] > 2 * nodes[a][0] && g[a] < 2 * nodes[a][1])
        {
            continue;
        }
        let mut crosses = false;
        for j in neighbours(layout, i, electric).into_iter().flatten() {
            if inside != src[j] {
                inputs.insert(j);
                crosses = true;
            }
        }
        if crosses {
            rows.push(i as u64);
        }
    }
    (rows, inputs)
}

fn sample(
    mesh: &PhysicalMesh,
    mode: &Mode,
    origin: [f64; 3],
    i: usize,
    electric: bool,
    scale: f64,
) -> C {
    let (component, g) = doubled(&mesh.layout, i, electric);
    let pos = std::array::from_fn(|a| {
        let j = g[a] / 2;
        let x = mesh.axes[a][j];
        if g[a] % 2 == 0 {
            x
        } else {
            (x + mesh.axes[a][j + 1]) * 0.5
        }
    });
    let s = if electric {
        mode.electric[component]
    } else {
        mode.magnetic[component]
    };
    s * mode.phase_at(pos, origin) * scale
}

/// One field family's correction rows: destination and source masks, the
/// corrected edge indices and the sampled input edges.
struct CorrectionSide<'a> {
    electric: bool,
    dst: &'a [bool],
    src: &'a [bool],
    indices: Vec<u64>,
    inputs: BTreeSet<usize>,
}

fn corrections(
    mesh: &PhysicalMesh,
    pulse: &PreparedPulse,
    coeff: &Coefficients<'_>,
    side: CorrectionSide<'_>,
    vacuum: &PhysicalAssemblyPlan,
) -> ModalCorrections {
    let CorrectionSide {
        electric,
        dst,
        src,
        indices,
        inputs,
    } = side;
    let mut outside = vec![0.; src.len()];
    let mut inside = vec![0.; src.len()];
    let samples = inputs
        .into_iter()
        .map(|i| {
            let scale = if electric {
                MU0 * mesh.sh[i]
            } else {
                vacuum.electric_at(i).unwrap().mass.sqrt()
            };
            (i, scale)
        })
        .collect::<Vec<_>>();
    let mut real = Vec::with_capacity(indices.len() * pulse.modes.len());
    let mut imag = Vec::with_capacity(real.capacity());
    for mode in &pulse.modes {
        let values = samples
            .iter()
            .map(|&(i, scale)| sample(mesh, mode, pulse.spec.phase_origin_m, i, !electric, scale))
            .collect::<Vec<_>>();
        for (imaginary, out) in [(false, &mut real), (true, &mut imag)] {
            for (&(i, _), v) in samples.iter().zip(&values) {
                let v = if imaginary { v.im } else { v.re };
                if src[i] {
                    inside[i] = -v;
                } else {
                    outside[i] = v;
                }
            }
            for &i in &indices {
                let i = i as usize;
                let input = if dst[i] { &outside } else { &inside };
                let value = if electric {
                    update_e_cell(i, &mesh.layout, coeff, input, 0., [0.; 2]).value
                } else {
                    update_h_cell(i, &mesh.layout, pulse.dt_s, coeff, input, 0., [0.; 2]).value
                };
                out.push(value);
            }
        }
    }
    ModalCorrections {
        indices,
        real,
        imag,
    }
}

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, Default)]
pub struct ModalCorrections {
    pub indices: Vec<u64>,
    /// Mode-major, then edge; source increments already include dt.
    pub real: Vec<f64>,
    pub imag: Vec<f64>,
}
#[derive(Clone, Debug)]
pub struct ReceivePort {
    pub id: String,
    pub indices: Vec<usize>,
    pub g: Vec<f64>,
    pub resistance_ohm: f64,
    pub drive_v: Option<Vec<f64>>,
}
pub struct PreparedTfsf {
    pub initial: InitialState,
    pub box_nodes: [[usize; 2]; 3],
    pub cell_widths_m: [f64; 3],
    pub timing: PulseTiming,
    pub layout: Layout,
    pub dt_s: f64,
    pub widths: Vec<f64>,
    pub sh: Vec<f64>,
    pub ie: Vec<f64>,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    pub profiles: Vec<f64>,
    pub pec: Vec<u8>,
    pub initial_e: Vec<f64>,
    pub initial_h: Vec<f64>,
    pub electric: ModalCorrections,
    pub magnetic: ModalCorrections,
    pub omega_dt: Vec<f64>,
    pub mask_e: Vec<bool>,
    pub mask_h: Vec<bool>,
    pub pulse: PreparedPulse,
    pub receivers: Vec<ReceivePort>,
    pub frequencies_hz: Vec<f64>,
    /// Optional all-step scattered-field amplitude diagnostic; zero inside TF.
    pub leakage_scale: Option<Vec<f64>>,
    /// Optional native Huygens support; DFT clocks stay E(n+1), H(n+1/2).
    pub surface: Option<crate::near_to_far::SamplerSupport>,
}
impl PreparedTfsf {
    pub fn new(
        mesh: &PhysicalMesh,
        dt_s: f64,
        layers: [[usize; 2]; 3],
        cpml: CpmlSettings,
        spec: Spec,
        max_bytes: usize,
    ) -> Result<Self> {
        Self::prepare(mesh, dt_s, layers, cpml, spec, max_bytes, None)
    }

    pub fn new_zero(
        mesh: &PhysicalMesh,
        dt_s: f64,
        layers: [[usize; 2]; 3],
        cpml: CpmlSettings,
        spec: Spec,
        max_bytes: usize,
        steps: usize,
    ) -> Result<Self> {
        Self::prepare(mesh, dt_s, layers, cpml, spec, max_bytes, Some(steps))
    }

    fn prepare(
        mesh: &PhysicalMesh,
        dt_s: f64,
        layers: [[usize; 2]; 3],
        cpml: CpmlSettings,
        mut spec: Spec,
        max_bytes: usize,
        steps: Option<usize>,
    ) -> Result<Self> {
        mesh.layout
            .validate()
            .map_err(|e| format!("Plane-wave mesh layout: {e:?}"))?;
        let (box_nodes, cell_widths_m) = box_grid(&mesh.axes, spec.bounds_m, layers)?;
        spec.bounds_m = std::array::from_fn(|a| box_nodes[a].map(|i| mesh.axes[a][i]));
        let timing = PulseTiming::resolve(&mut spec, dt_s * steps.unwrap_or(0) as f64)?;
        let initial = if steps.is_some() {
            timing.validate()?;
            InitialState::Zero
        } else {
            InitialState::Exact
        };
        let pulse = PreparedPulse::new(spec, cell_widths_m, dt_s)?;
        let layout = mesh.layout;
        let ne = layout.count(true);
        let nh = layout.count(false);
        let base_bytes = 120usize
            .checked_mul(ne + nh)
            .ok_or("Plane-wave preparation exceeds declared memory or cell budget")?;
        if base_bytes > max_bytes {
            return Err("Plane-wave preparation exceeds declared memory or cell budget".into());
        }
        if !dt_s.is_finite() || dt_s <= 0. || dt_s >= mesh.cfl_limit() {
            return Err("Plane-wave clock exceeds material CFL".into());
        }
        let vacuum = PhysicalAssemblyPlan::new(mesh.axes.clone(), &[], &[], &[], false)
            .map_err(|e| format!("Plane-wave vacuum preparation: {e:?}"))?;
        let mut mask_e = Vec::with_capacity(ne);
        for i in 0..ne {
            let (_, g) = doubled(&layout, i, true);
            mask_e.push(contains(&box_nodes, g, 0));
            if !contains(&box_nodes, g, 2)
                && (mesh.pec[i] != 0
                    || mesh.loss[i] != 0.
                    || (mesh.mass[i] / vacuum.electric_at(i).unwrap().mass - 1.).abs() > 1e-12)
            {
                return Err("Material or metal crosses the TFSF vacuum collar".into());
            }
        }
        let mut mask_h = Vec::with_capacity(nh);
        for i in 0..nh {
            let (_, g) = doubled(&layout, i, false);
            mask_h.push(contains(&box_nodes, g, 0));
            if (mesh.sh[i] / vacuum.magnetic_at(i).unwrap().0 - 1.).abs() > 1e-12 {
                return Err("Plane-wave magnetic material is not supported".into());
            }
        }
        let (er, hs) = support(&layout, &box_nodes, true, &mask_e, &mask_h);
        let (hr, es) = support(&layout, &box_nodes, false, &mask_h, &mask_e);
        let bytes = 24usize
            .checked_mul(er.len() + hr.len())
            .and_then(|n| n.checked_mul(pulse.modes.len()))
            .and_then(|n| n.checked_add(base_bytes));
        if bytes.is_none_or(|n| n > max_bytes) {
            return Err("Plane-wave preparation exceeds declared memory or cell budget".into());
        }
        let profiles = cpml_profiles(mesh, dt_s, layers, cpml)
            .map_err(|e| format!("Plane-wave CPML: {e:?}"))?;
        let ca = mesh
            .loss
            .iter()
            .map(|&r| (1. - 0.5 * dt_s * r) / (1. + 0.5 * dt_s * r))
            .collect::<Vec<_>>();
        let cb = mesh
            .loss
            .iter()
            .map(|&r| dt_s / (1. + 0.5 * dt_s * r))
            .collect::<Vec<_>>();
        // Every crossing row and input is within the validated vacuum collar.
        let coeff = Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &mesh.pec,
        };
        coeff
            .validate(&layout)
            .map_err(|e| format!("Plane-wave coefficients: {e:?}"))?;
        let electric = corrections(
            mesh,
            &pulse,
            &coeff,
            CorrectionSide {
                electric: true,
                dst: &mask_e,
                src: &mask_h,
                indices: er,
                inputs: hs,
            },
            &vacuum,
        );
        let magnetic = corrections(
            mesh,
            &pulse,
            &coeff,
            CorrectionSide {
                electric: false,
                dst: &mask_h,
                src: &mask_e,
                indices: hr,
                inputs: es,
            },
            &vacuum,
        );
        let initialize = |electric: bool, mask: &[bool]| {
            if initial == InitialState::Zero {
                return Vec::new();
            }
            mask.iter()
                .enumerate()
                .map(|(i, &inside)| {
                    if !inside || electric && mesh.pec[i] != 0 {
                        return 0.;
                    }
                    let scale = if electric {
                        vacuum.electric_at(i).unwrap().mass.sqrt()
                    } else {
                        MU0 * mesh.sh[i]
                    };
                    pulse
                        .modes
                        .iter()
                        .map(|mode| {
                            let time = if electric {
                                C::new(1., 0.)
                            } else {
                                C::from_polar(1., mode.omega_rad_s * dt_s / 2.)
                            };
                            (time
                                * sample(mesh, mode, pulse.spec.phase_origin_m, i, electric, scale))
                            .re
                        })
                        .sum()
                })
                .collect()
        };
        let initial_e = initialize(true, &mask_e);
        let initial_h = initialize(false, &mask_h);
        let omega_dt = pulse.modes.iter().map(|m| m.omega_rad_s * dt_s).collect();
        Ok(Self {
            layout,
            dt_s,
            widths: mesh.widths.clone(),
            sh: mesh.sh.clone(),
            ie: mesh.ie.clone(),
            ca,
            cb,
            profiles,
            pec: mesh.pec.clone(),
            initial_e,
            initial_h,
            electric,
            magnetic,
            omega_dt,
            mask_e,
            mask_h,
            pulse,
            receivers: Vec::new(),
            frequencies_hz: Vec::new(),
            leakage_scale: None,
            surface: None,
            initial,
            box_nodes,
            cell_widths_m,
            timing,
        })
    }

    pub fn enable_leakage_monitor(&mut self) {
        self.leakage_scale = Some(
            self.mask_e
                .iter()
                .zip(&self.ie)
                .map(|(&inside, &scale)| if inside { 0. } else { scale })
                .collect(),
        );
    }

    pub fn admit_receive_port(&self, port: &ReceivePort) -> Result<()> {
        for &i in &port.indices {
            if !self.mask_e.get(i).copied().unwrap_or(false) {
                return Err("Plane-wave receive port must lie inside the total-field box".into());
            }
            if !contains(&self.box_nodes, doubled(&self.layout, i, true).1, 2) {
                return Err(
                    "Plane-wave receive port must be at least two cells inside the total-field box"
                        .into(),
                );
            }
        }
        Ok(())
    }

    pub fn transmit_twin(mut self, drive_v: Vec<f64>) -> Result<Self> {
        if self.receivers.len() != 1 {
            return Err("Plane-wave transmit twin needs exactly one port".into());
        }
        self.electric = ModalCorrections::default();
        self.magnetic = ModalCorrections::default();
        self.initial = InitialState::Zero;
        self.initial_e.clear();
        self.initial_h.clear();
        self.receivers[0].drive_v = Some(drive_v);
        Ok(self)
    }

    pub fn coefficients(&self) -> Coefficients<'_> {
        Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        }
    }
    pub fn reference_state(&self) -> ReferenceState {
        ReferenceState {
            electric: if self.initial == InitialState::Zero {
                vec![0.; self.mask_e.len()]
            } else {
                self.initial_e.clone()
            },
            magnetic: if self.initial == InitialState::Zero {
                vec![0.; self.mask_h.len()]
            } else {
                self.initial_h.clone()
            },
            electric_history: vec![[0.; 2]; self.mask_e.len()],
            magnetic_history: vec![[0.; 2]; self.mask_h.len()],
            step: 0,
        }
    }
    pub fn step_reference(&self, state: &mut ReferenceState) -> Result<()> {
        if !self.receivers.is_empty() {
            return Err("Reference TFSF step does not implement receiver loads".into());
        }
        let c = self.coefficients();
        for i in 0..state.magnetic.len() {
            let s = update_h_cell(
                i,
                &self.layout,
                self.dt_s,
                &c,
                &state.electric,
                state.magnetic[i],
                state.magnetic_history[i],
            );
            state.magnetic[i] = s.value;
            state.magnetic_history[i] = s.history;
        }
        self.magnetic
            .add(&mut state.magnetic, &self.omega_dt, state.step as f64);
        for i in 0..state.electric.len() {
            let s = update_e_cell(
                i,
                &self.layout,
                &c,
                &state.magnetic,
                state.electric[i],
                state.electric_history[i],
            );
            state.electric[i] = s.value;
            state.electric_history[i] = s.history;
        }
        self.electric
            .add(&mut state.electric, &self.omega_dt, state.step as f64 + 0.5);
        state.step += 1;
        Ok(())
    }
}
impl ModalCorrections {
    fn add(&self, field: &mut [f64], omega_dt: &[f64], time: f64) {
        for (row, &index) in self.indices.iter().enumerate() {
            let mut sum = 0.;
            for (m, &w) in omega_dt.iter().enumerate() {
                let phase = w * time;
                let k = m * self.indices.len() + row;
                sum += self.real[k] * phase.cos() + self.imag[k] * phase.sin();
            }
            field[index as usize] += sum;
        }
    }
}
pub struct ReferenceState {
    pub electric: Vec<f64>,
    pub magnetic: Vec<f64>,
    electric_history: Vec<[f64; 2]>,
    magnetic_history: Vec<[f64; 2]>,
    pub step: usize,
}

const SURFACE_LOCATION: &str = "Plane-wave scattering surface must lie in vacuum at least two cells outside the total-field box and three cells inside CPML";

/// Existing Huygens sampler bound to the scattered-field region.
pub struct ScatteringMonitor {
    sampler: crate::near_to_far::YeeSurfaceSampler,
    grid: crate::near_to_far::AngularGrid,
    pub support: crate::near_to_far::SamplerSupport,
    pub directions_deg: Vec<[f64; 2]>,
}

/// Huygens bounds per axis, far-field directions and quadrature order read
/// from a scattering request.
pub type ScatteringRequest = ([[f64; 2]; 3], Vec<[f64; 2]>, usize);

impl ScatteringMonitor {
    pub fn read_request(v: &serde_json::Value) -> Result<ScatteringRequest> {
        let obj = v
            .as_object()
            .ok_or("Plane-wave scattering must be an object")?;
        for key in obj.keys() {
            if !["huygens_bounds_m", "directions_deg", "quadrature_order"].contains(&key.as_str()) {
                return Err(format!("Unsupported plane-wave scattering key: {key}"));
            }
        }
        let pair = |a: &serde_json::Value| -> Option<[f64; 2]> {
            let a = a.as_array().filter(|a| a.len() == 2)?;
            let a = [a[0].as_f64()?, a[1].as_f64()?];
            a.iter().all(|x| x.is_finite()).then_some(a)
        };
        let b = v["huygens_bounds_m"]
            .as_array()
            .filter(|b| b.len() == 3)
            .ok_or(SURFACE_LOCATION)?;
        let bounds = [pair(&b[0]), pair(&b[1]), pair(&b[2])].map(|x| x.ok_or(SURFACE_LOCATION));
        let [x, y, z] = bounds;
        let angle_error =
            "Plane-wave scattering directions must be finite angles, 1 to 4096 of them";
        let directions = v["directions_deg"]
            .as_array()
            .filter(|a| (1..=4096).contains(&a.len()))
            .ok_or(angle_error)?
            .iter()
            .map(|v| {
                pair(v)
                    .filter(|v| (0. ..=180.).contains(&v[0]))
                    .ok_or(angle_error)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let order = match v.get("quadrature_order") {
            None => 1,
            Some(q) => q
                .as_u64()
                .filter(|&n| n == 1 || n == 2)
                .ok_or("Plane-wave scattering quadrature order must be one or two")?
                as usize,
        };
        Ok(([x?, y?, z?], directions, order))
    }

    pub fn new(
        mesh: &PhysicalMesh,
        prepared: &PreparedTfsf,
        layers: [[usize; 2]; 3],
        bounds: [[f64; 2]; 3],
        directions_deg: Vec<[f64; 2]>,
        order: usize,
    ) -> Result<Self> {
        use crate::near_to_far::{
            self, AngularGrid, HomogeneousMedium, YeeLattice, YeeSurfaceSampler,
        };
        for a in 0..3 {
            let axis = &mesh.axes[a];
            let [lo, hi] = prepared.box_nodes[a];
            let n = axis.len() - 1;
            let margin = 1e-9 * prepared.cell_widths_m[a];
            if layers[a][0].saturating_add(3) > n
                || layers[a][1].saturating_add(3) > n
                || !bounds[a].iter().all(|v| v.is_finite())
                || bounds[a][0] < axis[layers[a][0] + 3] - margin
                || bounds[a][1] > axis[n - layers[a][1] - 3] + margin
                || bounds[a][0] > axis[lo - 2] + margin
                || bounds[a][1] < axis[hi + 2] - margin
            {
                return Err(SURFACE_LOCATION.into());
            }
        }
        let subdivisions = std::array::from_fn(|a| {
            mesh.axes[a]
                .windows(2)
                .filter(|w| {
                    w[0] < bounds[a][1] - 1e-9 * prepared.cell_widths_m[a]
                        && w[1] > bounds[a][0] + 1e-9 * prepared.cell_widths_m[a]
                })
                .count()
        });
        let surface =
            near_to_far::rectangular_box(bounds, subdivisions, order).map_err(|e| e.to_string())?;
        let lattice = YeeLattice::from_physical(mesh).map_err(|e| e.to_string())?;
        let sampler = YeeSurfaceSampler::new(
            &lattice,
            surface,
            HomogeneousMedium::new(1., 1.).map_err(|e| e.to_string())?,
            None,
            None,
        )
        .map_err(|e| e.to_string())?;
        let support = sampler.support();
        if support
            .indices
            .iter()
            .zip(&support.magnetic)
            .any(|(&i, &mag)| {
                if mag {
                    prepared.mask_h[i]
                } else {
                    prepared.mask_e[i]
                }
            })
        {
            return Err(SURFACE_LOCATION.into());
        }
        let n = directions_deg.len();
        let grid = AngularGrid::new(
            directions_deg.iter().map(|p| p[0].to_radians()).collect(),
            directions_deg
                .iter()
                .map(|p| p[1].rem_euclid(360.).to_radians())
                .collect(),
            vec![4. * std::f64::consts::PI / n as f64; n],
            [n, 1],
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            sampler,
            grid,
            support,
            directions_deg,
        })
    }

    pub fn transform(
        &self,
        dft: &[crate::observe::Complex64],
        frequencies: &[f64],
        i: usize,
    ) -> Result<crate::near_to_far::FarField> {
        use crate::near_to_far::{self, PhasorConvention, SampleClock};
        let f = *frequencies
            .get(i)
            .ok_or("Missing plane-wave scattering frequency")?;
        let fields = self
            .sampler
            .sample_support(
                &self.support,
                dft,
                frequencies.len(),
                i,
                0,
                f,
                SampleClock::Physical,
                PhasorConvention::PositiveJwt,
            )
            .map_err(|e| e.to_string())?;
        near_to_far::transform(&fields, f, &self.grid).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::near_to_far::YeeLattice;
    use crate::plane_wave::{Polarization, PulseSpec};
    fn source() -> Spec {
        Spec {
            theta_deg: 47.,
            phi_deg: 63.,
            polarization: Polarization::Circular { right: true },
            electric_peak_v_m: 1.,
            pulse: PulseSpec {
                center_frequency_hz: 1e9,
                bandwidth_hz: 0.4e9,
                delay_s: 0.,
                modes: 3,
                period_s: None,
            },
            bounds_m: [[0.04, 0.10]; 3],
            phase_origin_m: [0.; 3],
        }
    }

    fn reference_fixture(graded: bool, plate: bool, linear: bool) -> (PhysicalMesh, PreparedTfsf) {
        let mut axis = vec![0.];
        for i in 0usize..24 {
            let distance = 6usize.saturating_sub(i).max(i.saturating_sub(17));
            axis.push(
                axis.last().unwrap()
                    + 0.01
                        * if graded {
                            1.2f64.powi(distance as i32)
                        } else {
                            1.
                        },
            );
        }
        let mut mesh =
            PhysicalMesh::compile(std::array::from_fn(|_| axis.clone()), &[], &[], &[]).unwrap();
        let mut s = source();
        s.bounds_m = [[axis[8], axis[16]]; 3];
        s.pulse.bandwidth_hz = 0.8e9;
        s.pulse.modes = 9;
        if linear {
            s.theta_deg = 25.;
            s.phi_deg = 15.;
            s.polarization = Polarization::Linear { angle_deg: 23. };
        }
        if plate {
            for x in 10..14 {
                for y in 10..=14 {
                    mesh.pec[mesh.layout.electric_index(0, [x, y, 12]).unwrap()] = 1;
                }
            }
            for x in 10..=14 {
                for y in 10..14 {
                    mesh.pec[mesh.layout.electric_index(1, [x, y, 12]).unwrap()] = 1;
                }
            }
        }
        let p = PreparedTfsf::new(
            &mesh,
            0.95 * mesh.cfl_limit(),
            [[4; 2]; 3],
            CpmlSettings {
                reflection: 1e-12,
                kappa: 1.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
            s,
            64 * 1024 * 1024,
        )
        .unwrap();
        (mesh, p)
    }

    fn trajectory(graded: bool, plate: bool, linear: bool) -> (f64, f64) {
        let (mesh, p) = reference_fixture(graded, plate, linear);
        let lattice = YeeLattice::from_physical(&mesh).unwrap();
        let mut state = p.reference_state();
        let mut sf = 0f64;
        let mut tf = 0f64;
        for step in 1..=300 {
            p.step_reference(&mut state).unwrap();
            for (i, &e) in state.electric.iter().enumerate() {
                if !p.mask_e[i] {
                    sf = sf.max((e * mesh.ie[i]).abs());
                }
            }
            if !plate {
                for (electric, values, mask, field) in [
                    (true, &state.electric, &p.mask_e, &lattice.electric),
                    (false, &state.magnetic, &p.mask_h, &lattice.magnetic),
                ] {
                    let time = (step as f64 - if electric { 0. } else { 0.5 }) * p.dt_s;
                    for (i, &inside) in mask.iter().enumerate().filter(|(_, inside)| **inside) {
                        debug_assert!(inside);
                        let expected = if electric {
                            p.pulse.sample_e(field.coordinates[i], time)
                        } else {
                            p.pulse.sample_h(field.coordinates[i], time)
                        };
                        tf = tf.max(
                            (values[i] / field.sqrt_mass[i]
                                - expected[field.components[i] as usize])
                                .abs(),
                        );
                    }
                }
            }
        }
        (sf, tf)
    }

    #[test]
    fn cpu_empty_box_leakage_is_roundoff() {
        for linear in [false, true] {
            let (sf, tf) = trajectory(false, false, linear);
            assert!(
                sf <= 1e-11 && tf <= 1e-11,
                "scattered {sf:e}, total residual {tf:e}"
            );
        }
    }

    #[test]
    fn cpu_leakage_with_grading_outside_box() {
        let (sf, tf) = trajectory(true, false, false);
        assert!(
            sf <= 1e-11 && tf <= 1e-11,
            "scattered {sf:e}, total residual {tf:e}"
        );
    }

    #[test]
    fn pec_plate_scatters() {
        assert!(trajectory(false, true, false).0 > 1e-3);
    }

    #[test]
    fn grading_inside_box_is_refused() {
        let mut axes =
            std::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.01).collect::<Vec<_>>());
        axes[0][10] += 1e-8;
        assert!(
            box_grid(&axes, [[0.08, 0.16]; 3], [[4; 2]; 3])
                .unwrap_err()
                .contains("requires uniform cells")
        );
    }

    #[test]
    fn box_faces_snap_to_nodes() {
        let axes = std::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.01).collect());
        assert_eq!(
            box_grid(&axes, [[0.08 + 1e-12, 0.16]; 3], [[4; 2]; 3])
                .unwrap()
                .0,
            [[8, 16]; 3]
        );
        assert!(
            box_grid(&axes, [[0.08 + 1e-8, 0.16]; 3], [[4; 2]; 3])
                .unwrap_err()
                .contains("lie on mesh nodes")
        );
    }
    #[test]
    fn sparse_commutator_matches_dense() {
        let (mesh, p) = reference_fixture(false, false, false);
        let coeff = p.coefficients();
        let lattice = YeeLattice::from_physical(&mesh).unwrap();
        for (electric, dest, src, input, sparse) in [
            (true, &p.mask_e, &p.mask_h, &lattice.magnetic, &p.electric),
            (false, &p.mask_h, &p.mask_e, &lattice.electric, &p.magnetic),
        ] {
            let mut dense_rows = BTreeSet::new();
            let mut maximum = 0f64;
            let mut residual = 0f64;
            for (q, mode) in p.pulse.modes.iter().enumerate() {
                for imaginary in [false, true] {
                    let unmasked = input
                        .sqrt_mass
                        .iter()
                        .enumerate()
                        .map(|(i, &scale)| {
                            let v = sample(
                                &mesh,
                                mode,
                                p.pulse.spec.phase_origin_m,
                                i,
                                !electric,
                                scale,
                            );
                            if imaginary { v.im } else { v.re }
                        })
                        .collect::<Vec<_>>();
                    let masked = unmasked
                        .iter()
                        .zip(src)
                        .map(|(&v, &yes)| if yes { v } else { 0. })
                        .collect::<Vec<_>>();
                    let update = |i, field: &[f64]| {
                        if electric {
                            update_e_cell(i, &p.layout, &coeff, field, 0., [0.; 2]).value
                        } else {
                            update_h_cell(i, &p.layout, p.dt_s, &coeff, field, 0., [0.; 2]).value
                        }
                    };
                    for (i, &inside) in dest.iter().enumerate() {
                        let expected =
                            (if inside { update(i, &unmasked) } else { 0. }) - update(i, &masked);
                        if expected != 0. {
                            dense_rows.insert(i as u64);
                        }
                        let actual = sparse.indices.binary_search(&(i as u64)).map_or(0., |row| {
                            let table = if imaginary {
                                &sparse.imag
                            } else {
                                &sparse.real
                            };
                            table[q * sparse.indices.len() + row]
                        });
                        maximum = maximum.max(expected.abs());
                        residual = residual.max((actual - expected).abs());
                    }
                }
            }
            assert!(
                residual <= 1e-15 * maximum,
                "commutator residual {residual:e}, peak {maximum:e}"
            );
            assert_eq!(dense_rows.into_iter().collect::<Vec<_>>(), sparse.indices);
        }
    }

    #[test]
    fn single_step_commutator_matches_masked_discrete_incident() {
        let mesh = PhysicalMesh::compile(
            std::array::from_fn(|_| (0..=14).map(|i| i as f64 * 0.01).collect()),
            &[],
            &[],
            &[],
        )
        .unwrap();
        let dt = 0.9 * mesh.cfl_limit();
        let p = PreparedTfsf::new(
            &mesh,
            dt,
            [[1; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 1.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
            source(),
            64 * 1024 * 1024,
        )
        .unwrap();
        let mut state = p.reference_state();
        p.step_reference(&mut state).unwrap();
        let lattice = YeeLattice::from_physical(&mesh).unwrap();
        let mut maximum = 0f64;
        for (magnetic, actual, mask, field, time) in [
            (false, &state.electric, &p.mask_e, &lattice.electric, dt),
            (true, &state.magnetic, &p.mask_h, &lattice.magnetic, dt / 2.),
        ] {
            for i in 0..actual.len() {
                let si = if magnetic {
                    p.pulse.sample_h(field.coordinates[i], time)
                } else {
                    p.pulse.sample_e(field.coordinates[i], time)
                };
                let expected = if mask[i] {
                    si[field.components[i] as usize]
                } else {
                    0.
                };
                maximum = maximum.max((actual[i] / field.sqrt_mass[i] - expected).abs());
            }
        }
        assert!(maximum < 2e-13, "single-step SI field residual {maximum}");
        assert!(p.electric.indices.windows(2).all(|x| x[0] < x[1]));
        assert!(p.magnetic.indices.windows(2).all(|x| x[0] < x[1]));
    }
    #[test]
    fn surface_collar_and_budget_fail_closed() {
        let mut mesh = PhysicalMesh::compile(
            std::array::from_fn(|_| (0..=14).map(|i| i as f64 * 0.01).collect()),
            &[],
            &[],
            &[],
        )
        .unwrap();
        let dt = 0.9 * mesh.cfl_limit();
        let cpml = CpmlSettings {
            reflection: 1e-8,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        };
        assert!(PreparedTfsf::new(&mesh, dt, [[1; 2]; 3], cpml, source(), 1).is_err());
        mesh.pec[0] = 1;
        assert!(
            PreparedTfsf::new(&mesh, dt, [[1; 2]; 3], cpml, source(), 64 * 1024 * 1024)
                .err()
                .unwrap()
                .contains("TFSF")
        );
    }
}
