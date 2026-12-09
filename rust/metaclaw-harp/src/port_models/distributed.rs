//! openEMS-compatible `distributed_edges` port: local edge resistors with
//! HARP's Crank-Nicolson Norton drive (`antenna.compile_distributed_port`)
//! and the native per-step update/probe of `native/antenna_yee.hpp`.
//!
//! Native step order (`antenna_cpu.cpp`, Direct, no local partition):
//! 1. before the H update, `old_e[j] = e[indices[j]]` ([`capture_old_e`]);
//! 2. H update, E update and copper surface memory correction;
//! 3. [`port_edge_one`] for every source edge with `pulse[step]`, then
//!    [`port_edge_observe`] writes the five-entry port state;
//! 4. [`accumulate_dft`]: voltage on the integer E clock `(n+1)dt`, current
//!    and source on the half clock `(n+1/2)dt`; history is `port[1..4]`.
use super::{
    PortError, PortMesh, Real, Result, crank_nicolson_close, electric_nodes, fail, number_array,
    numeric::{argmin_abs, pairwise_sum, searchsorted_left},
    port_representation_for, truthy, widths_and_duals,
};
use crate::{Error, Layout, observe::Complex64};
use serde_json::{Value, json};

pub const SOURCE_CONVENTION: &str = "CN Norton target E=integration-line-sign*Vs/gap_length; openEMS additive E increment requires material/dt conversion";
pub const MATERIAL_CONDUCTANCE: &str = "HARP retains authored material loss and adds the port; openEMS overwrites local EC_G, so lossy source cells are not total-operator equivalent";
pub const VOLTAGE_CLOCK: &str = "(n+1)*dt";
pub const CURRENT_CLOCK: &str = "(n+1/2)*dt";
pub const POLARITY: &str = "V=integral_start_to_stop E.dl, I=-direction*dual_H_loop; both negative of openEMS for the same endpoints";
pub const POWER_SCOPE: &str = "centre-line V and a single H loop are not power conjugate for arbitrary nonuniform multi-edge fields";

/// The declared terminal facts compile_distributed_port reads from
/// `scene.ports[0]`.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedPortSpec {
    pub integration_line_m: [[f64; 3]; 2],
    pub reference_ohm: f64,
    pub sheet_bounds_m: [f64; 6],
}

impl DistributedPortSpec {
    /// Read one scene port object. Values are validated by compilation.
    pub fn from_port(port: &Value) -> Result<Self> {
        let line = port
            .get("integration_line_m")
            .and_then(Value::as_array)
            .filter(|l| l.len() == 2)
            .and_then(|l| Some([number_array::<3>(l.first())?, number_array::<3>(l.get(1))?]))
            .ok_or_else(|| {
                PortError::new(
                    Error::Shape,
                    "Distributed port requires two finite Cartesian endpoints",
                )
            })?;
        let reference_ohm = port
            .get("reference_ohm")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                PortError::new(Error::Shape, "Distributed port requires reference_ohm")
            })?;
        let sheet_bounds_m = number_array::<6>(port.get("sheet_bounds_m")).ok_or_else(|| {
            PortError::new(Error::Shape, "Distributed port requires six sheet_bounds_m")
        })?;
        Ok(Self {
            integration_line_m: line,
            reference_ohm,
            sheet_bounds_m,
        })
    }

    /// `scene.ports[0]`.
    pub fn from_scene(scene: &Value) -> Result<Self> {
        let port = scene
            .get("ports")
            .and_then(Value::as_array)
            .and_then(|p| p.first())
            .ok_or_else(|| PortError::new(Error::Shape, "scene.ports[0] is required"))?;
        Self::from_port(port)
    }
}

/// Compiled distributed port: the native arrays (`port_edge_*`,
/// `port_loop_*`) aligned with `indices`, and the reference metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedPort {
    /// Source electric edges (`mesh.port_indices`), in mesh order.
    pub indices: Vec<usize>,
    /// `port_edge_rate`: G_edge*length^2/mass.
    pub rate: Vec<f64>,
    /// `port_edge_drive`: rate*sign*sqrt(mass)/gap_length.
    pub drive: Vec<f64>,
    /// `port_edge_voltage`: centre-line voltage functional.
    pub voltage: Vec<f64>,
    /// `port_loop_indices`: magnetic states of the dual current loop.
    pub loop_indices: Vec<usize>,
    /// `port_loop_weights`.
    pub loop_weights: Vec<f64>,
    pub edge_conductance_siemens: Vec<f64>,
    pub edge_length_m: Vec<f64>,
    pub dual_area_m2: Vec<f64>,
    pub unit_geometry_conductance_m: f64,
    pub axis: usize,
    pub gap_length_m: f64,
    pub parallel_lines: usize,
    pub series_edges: usize,
    pub current_plane_interval: usize,
    pub voltage_transverse_nodes: [usize; 3],
    pub current_plane_m: f64,
}

/// Sparse material sample used by both the full-mesh and resident setup paths.
pub(crate) struct DistributedElectricSample {
    pub mass: f64,
    pub copper_loss: f64,
    pub pec: bool,
    pub ca: f64,
    pub cb: f64,
}

impl DistributedPort {
    /// `antenna.compile_distributed_port(case, mesh, cb, ca, dt, skin_indices=...)`.
    ///
    /// q_e=Adual/l; Q_k=sum(q_e) per longitudinal plane; Q=1/sum(1/Q_k);
    /// G_e=q_e/(R*Q). `cb`/`ca` are the installed REAL coefficient arrays.
    /// Checks and messages follow the reference order.
    pub fn compile<R: Real>(
        spec: &DistributedPortSpec,
        mesh: &PortMesh<'_>,
        cb: &[R],
        ca: &[R],
        dt: f64,
        skin_indices: &[usize],
    ) -> Result<Self> {
        mesh.validate()?;
        if cb.len() != mesh.ne() || ca.len() != mesh.ne() {
            return fail(
                Error::Shape,
                "Distributed port coefficients do not match the mesh",
            );
        }
        Self::compile_sampled(
            spec,
            mesh.axes,
            mesh.layout,
            mesh.port_indices,
            dt,
            skin_indices,
            R::EPSILON,
            |i| DistributedElectricSample {
                mass: mesh.mass[i],
                copper_loss: mesh.copper_loss[i],
                pec: mesh.pec[i] != 0,
                ca: ca[i].to_f64(),
                cb: cb[i].to_f64(),
            },
            |i| mesh.sh[i],
        )
    }

    /// The same compiler with pointwise samples, avoiding full-grid host
    /// arrays when coefficients are assembled and retained on the device.
    #[allow(
        clippy::too_many_arguments,
        reason = "Sparse assembly keeps each validated physical input explicit"
    )]
    pub(crate) fn compile_sampled(
        spec: &DistributedPortSpec,
        axes: [&[f64]; 3],
        layout: Layout,
        ids: &[usize],
        dt: f64,
        skin_indices: &[usize],
        coefficient_epsilon: f64,
        electric: impl Fn(usize) -> DistributedElectricSample,
        magnetic: impl Fn(usize) -> f64,
    ) -> Result<Self> {
        layout
            .validate()
            .map_err(|kind| PortError::new(kind, "Port mesh layout is not a valid HARP layout"))?;
        if (0..3).any(|a| axes[a].len() != layout.v[a] as usize + 1) {
            return fail(Error::Shape, "Port mesh arrays do not match the layout");
        }
        let line = spec.integration_line_m;
        if line.iter().flatten().any(|x| !x.is_finite()) {
            return fail(
                Error::NonFinite,
                "Distributed port requires two finite Cartesian endpoints",
            );
        }
        let delta: [f64; 3] = core::array::from_fn(|a| line[1][a] - line[0][a]);
        let varying: Vec<usize> = (0..3).filter(|&a| delta[a] != 0.).collect();
        if varying.len() != 1 {
            return fail(
                Error::InvalidGrid,
                "Distributed port requires one integration axis",
            );
        }
        let c = varying[0];
        let length = delta[c].abs();
        let sign = delta[c].signum();
        if spec.reference_ohm != 50. {
            return fail(
                Error::InvalidCoefficient,
                "Distributed antenna port currently requires 50 ohms",
            );
        }
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        if ids.is_empty()
            || sorted.windows(2).any(|w| w[0] == w[1])
            || ids.iter().any(|&i| i >= layout.count(true))
        {
            return fail(
                Error::InvalidIndex,
                "Distributed port requires unique unconstrained source edges",
            );
        }
        let samples: Vec<_> = ids.iter().copied().map(electric).collect();
        if samples.iter().any(|sample| sample.pec) {
            return fail(
                Error::InvalidIndex,
                "Distributed port requires unique unconstrained source edges",
            );
        }
        if ids
            .iter()
            .zip(&samples)
            .any(|(i, sample)| skin_indices.contains(i) || sample.copper_loss != 0.)
        {
            return fail(
                Error::Overlap,
                "Distributed port cannot overlap copper surface or volume states",
            );
        }
        let layout = &layout;
        let mut coords = Vec::with_capacity(ids.len());
        for &id in ids {
            let (component, nodes) = electric_nodes(layout, id);
            if component != c {
                return fail(
                    Error::InvalidGrid,
                    "Distributed source edge component differs from integration axis",
                );
            }
            coords.push(nodes);
        }
        let lo: [usize; 3] =
            core::array::from_fn(|q| coords.iter().map(|x| x[q]).min().unwrap_or(0));
        let hi: [usize; 3] =
            core::array::from_fn(|q| coords.iter().map(|x| x[q]).max().unwrap_or(0));
        let count: usize = (0..3).map(|q| hi[q] - lo[q] + 1).product();
        let (line_lo, line_hi) = if line[0][c] <= line[1][c] {
            (line[0][c], line[1][c])
        } else {
            (line[1][c], line[0][c])
        };
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12;
        if ids.len() != count
            || !close(axes[c][lo[c]], line_lo)
            || !close(axes[c][hi[c] + 1], line_hi)
        {
            return fail(
                Error::InvalidGrid,
                "Distributed port requires a complete rectangular support spanning its gap",
            );
        }
        let bounds = spec.sheet_bounds_m;
        if bounds.iter().any(|x| !x.is_finite())
            || (0..3).any(|q| bounds[2 * q + 1] < bounds[2 * q])
            || (0..3).any(|q| {
                axes[q][lo[q]] < bounds[2 * q] - 1e-12
                    || axes[q][hi[q] + usize::from(q == c)] > bounds[2 * q + 1] + 1e-12
            })
        {
            return fail(
                Error::InvalidGrid,
                "Distributed source support lies outside the declared terminal",
            );
        }
        let metrics: [(Vec<f64>, Vec<f64>); 3] =
            core::array::from_fn(|q| widths_and_duals(axes[q]));
        let widths = |q: usize, i: usize| metrics[q].0[i];
        let duals = |q: usize, i: usize| metrics[q].1[i];
        let transverse: Vec<usize> = (0..3).filter(|&q| q != c).collect();
        let ell: Vec<f64> = coords.iter().map(|x| widths(c, x[c])).collect();
        let area: Vec<f64> = coords
            .iter()
            .map(|x| {
                duals(transverse[0], x[transverse[0]]) * duals(transverse[1], x[transverse[1]])
            })
            .collect();
        let qedge: Vec<f64> = area.iter().zip(&ell).map(|(a, l)| a / l).collect();
        let mut qplane = vec![0.; hi[c] - lo[c] + 1];
        for (x, q) in coords.iter().zip(&qedge) {
            qplane[x[c] - lo[c]] += q;
        }
        let inverse: Vec<f64> = qplane.iter().map(|q| 1. / q).collect();
        let unit_gc = 1. / pairwise_sum(&inverse);
        let conductance: Vec<f64> = qedge
            .iter()
            .map(|q| q / (spec.reference_ohm * unit_gc))
            .collect();
        let mass: Vec<f64> = samples.iter().map(|sample| sample.mass).collect();
        let mass_ok = samples.iter().zip(&mass).all(|(sample, &m)| {
            let step = sample.cb;
            m.is_finite()
                && m > 0.
                && step.is_finite()
                && step > 0.
                && crank_nicolson_close(step, sample.ca, dt, coefficient_epsilon)
        });
        if !mass_ok {
            return fail(
                Error::InvalidCoefficient,
                "Distributed port requires positive mass and CN material coefficients",
            );
        }
        let rate: Vec<f64> = (0..ids.len())
            .map(|j| conductance[j] * (ell[j] * ell[j]) / mass[j])
            .collect();
        if rate.iter().any(|r| !r.is_finite() || *r <= 0.) {
            return fail(
                Error::InvalidCoefficient,
                "Distributed local conductance rates must be finite and positive",
            );
        }
        let mut centre = [0usize; 3];
        for &q in &transverse {
            let a = axes[q];
            centre[q] = argmin_abs(a, (a[lo[q]] + a[hi[q]]) / 2.);
        }
        if transverse
            .iter()
            .any(|&q| argmin_abs(axes[q], line[0][q]) != centre[q])
        {
            return fail(
                Error::InvalidGrid,
                "Distributed voltage integration line must snap to the terminal centre line",
            );
        }
        let central: Vec<bool> = coords
            .iter()
            .map(|x| transverse.iter().all(|&q| x[q] == centre[q]))
            .collect();
        if central.iter().filter(|&&b| b).count() != hi[c] - lo[c] + 1 {
            return fail(
                Error::InvalidGrid,
                "Distributed port centre voltage line is absent from its source support",
            );
        }
        let voltage: Vec<f64> = (0..ids.len())
            .map(|j| {
                if central[j] {
                    sign * ell[j] / mass[j].sqrt()
                } else {
                    0.
                }
            })
            .collect();
        // Outward dual snapping: exact normal-node ties use the lower cell.
        let mid = searchsorted_left(axes[c], (line[0][c] + line[1][c]) / 2.) as isize - 1;
        if !(lo[c] as isize <= mid && mid <= hi[c] as isize) {
            return fail(
                Error::InvalidGrid,
                "Distributed current plane is outside the gap",
            );
        }
        let mid = mid as usize;
        let (a, b) = ((c + 1) % 3, (c + 2) % 3);
        let mut loop_indices = Vec::new();
        let mut loop_weights = Vec::new();
        for (component, along, cross) in [(a, a, b), (b, b, a)] {
            let hdims = layout.dims(false, component);
            for side in 0..2 {
                let cross_value = if side == 0 {
                    lo[cross] as isize - 1
                } else {
                    hi[cross] as isize
                };
                let mut points = Vec::new();
                for s in lo[along]..=hi[along] {
                    let mut p = [0isize; 3];
                    p[c] = mid as isize;
                    p[along] = s as isize;
                    p[cross] = cross_value;
                    points.push(p);
                }
                if points
                    .iter()
                    .any(|p| (0..3).any(|q| p[q] < 0 || p[q] >= hdims[q] as isize))
                {
                    return fail(
                        Error::InvalidGrid,
                        "Distributed dual current loop reaches the outer boundary",
                    );
                }
                let orientation =
                    (if side == 0 { 1. } else { -1. }) * (if component == a { 1. } else { -1. });
                for p in points {
                    let p = p.map(|x| x as usize);
                    let hid = layout
                        .magnetic_index(component, p.map(|x| x as i32))
                        .ok_or_else(|| {
                            PortError::new(
                                Error::InvalidGrid,
                                "Distributed dual current loop reaches the outer boundary",
                            )
                        })?;
                    let factor = |q: usize| {
                        if q == component {
                            duals(q, p[q])
                        } else {
                            widths(q, p[q])
                        }
                    };
                    let volume = factor(0) * factor(1) * factor(2);
                    loop_indices.push(hid);
                    loop_weights.push(
                        -sign * orientation * duals(component, p[along]) * magnetic(hid) / volume,
                    );
                }
            }
        }
        let drive: Vec<f64> = (0..ids.len())
            .map(|j| rate[j] * sign * mass[j].sqrt() / length)
            .collect();
        let series_edges = qplane.len();
        Ok(Self {
            indices: ids.to_vec(),
            rate,
            drive,
            voltage,
            loop_indices,
            loop_weights,
            edge_conductance_siemens: conductance,
            edge_length_m: ell,
            dual_area_m2: area,
            unit_geometry_conductance_m: unit_gc,
            axis: c,
            gap_length_m: length,
            parallel_lines: ids.len() / series_edges,
            series_edges,
            current_plane_interval: mid,
            voltage_transverse_nodes: centre,
            current_plane_m: (axes[c][mid] + axes[c][mid + 1]) / 2.,
        })
    }

    /// `Evaluator.preparation['distributed_port']`: scalar metadata only.
    pub fn metadata(&self) -> Value {
        json!({
            "unit_geometry_conductance_m": self.unit_geometry_conductance_m,
            "axis": self.axis,
            "gap_length_m": self.gap_length_m,
            "parallel_lines": self.parallel_lines,
            "series_edges": self.series_edges,
            "current_plane_interval": self.current_plane_interval,
            "voltage_transverse_nodes": self.voltage_transverse_nodes,
            "current_plane_m": self.current_plane_m,
            "source_convention": SOURCE_CONVENTION,
            "material_conductance": MATERIAL_CONDUCTANCE,
            "voltage_clock": VOLTAGE_CLOCK,
            "current_clock": CURRENT_CLOCK,
            "polarity": POLARITY,
            "power_scope": POWER_SCOPE,
        })
    }

    /// The complete `compile_distributed_port` return dictionary.
    pub fn record(&self) -> Value {
        let mut value = self.metadata();
        let map = value.as_object_mut().expect("metadata is an object");
        map.insert("port_edge_rate".into(), json!(self.rate));
        map.insert("port_edge_drive".into(), json!(self.drive));
        map.insert("port_edge_voltage".into(), json!(self.voltage));
        map.insert("port_loop_indices".into(), json!(self.loop_indices));
        map.insert("port_loop_weights".into(), json!(self.loop_weights));
        map.insert(
            "edge_conductance_siemens".into(),
            json!(self.edge_conductance_siemens),
        );
        map.insert("edge_length_m".into(), json!(self.edge_length_m));
        map.insert("dual_area_m2".into(), json!(self.dual_area_m2));
        value
    }

    /// Stage 1 of a step: capture the old source-edge fields.
    pub fn capture_old_e<R: Real>(&self, e: &[R], old_e: &mut [f64]) {
        capture_old_e(&self.indices, e, old_e);
    }

    /// Stage 3a: every edge resistor, after the E update and copper correction.
    pub fn update<R: Real>(&self, old_e: &[f64], cb: &[R], e: &mut [R], source: f64) {
        for j in 0..self.indices.len() {
            port_edge_one(
                j,
                &self.indices,
                &self.rate,
                &self.drive,
                old_e,
                cb,
                e,
                source,
            );
        }
    }

    /// Stage 3b: raw V/H-loop probe into the five-entry port state.
    pub fn observe<R: Real>(&self, e: &[R], h: &[R], source: f64, state: &mut [f64; 5]) {
        port_edge_observe(
            &self.indices,
            &self.voltage,
            e,
            &self.loop_indices,
            &self.loop_weights,
            h,
            source,
            state,
        );
    }
}

/// `port_old_e[t] = double(e[indices[t]])`, taken before the H update.
#[inline(always)]
pub fn capture_old_e<R: Real>(indices: &[usize], e: &[R], old_e: &mut [f64]) {
    for (slot, &i) in old_e.iter_mut().zip(indices) {
        *slot = e[i].to_f64();
    }
}

/// `antenna_port_edge_one`: independent local CN resistor with the uniform
/// Norton target `drive*source`, in the native operation order.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors the native kernel signature argument for argument"
)]
#[inline(always)]
pub fn port_edge_one<R: Real>(
    j: usize,
    indices: &[usize],
    rate: &[f64],
    drive: &[f64],
    old_e: &[f64],
    cb: &[R],
    e: &mut [R],
    source: f64,
) {
    let t = indices[j];
    let step = cb[t].to_f64();
    e[t] = R::from_f64(
        (e[t].to_f64() + step * (drive[j] * source - 0.5 * rate[j] * old_e[j]))
            / (1. + 0.5 * step * rate[j]),
    );
}

/// `antenna_port_edge_observe`: centre-line E integral at the integer E clock
/// and the dual H loop at the magnetic half clock. State is
/// `[v, v, current, source, count+1]`.
#[allow(
    clippy::too_many_arguments,
    reason = "Mirrors the native kernel signature argument for argument"
)]
#[inline(always)]
pub fn port_edge_observe<R: Real>(
    indices: &[usize],
    voltage: &[f64],
    e: &[R],
    loop_indices: &[usize],
    loop_weights: &[f64],
    h: &[R],
    source: f64,
    state: &mut [f64; 5],
) {
    let mut v = 0.;
    for j in 0..indices.len() {
        v += voltage[j] * e[indices[j]].to_f64();
    }
    let mut current = 0.;
    for j in 0..loop_indices.len() {
        current += loop_weights[j] * h[loop_indices[j]].to_f64();
    }
    state[0] = v;
    state[1] = v;
    state[2] = current;
    state[3] = source;
    state[4] += 1.;
}

/// The native distributed-port DFT after `step` (0-based, absolute): entry
/// `3*f+a` of `dft`. The voltage (`a=0`) is shifted to its integer clock by
/// `-pi*f*dt`; current and source use the half clock, as for other ports.
pub fn accumulate_dft(
    dft: &mut [Complex64],
    port: &[f64; 5],
    frequencies: &[f64],
    step: usize,
    dt: f64,
) {
    for (f, &frequency) in frequencies.iter().enumerate() {
        let phase = crate::observe::phase_angle(frequency, step, dt, true);
        let re = phase.cos() * dt;
        let im = phase.sin() * dt;
        let ep = phase - core::f64::consts::PI * frequency * dt;
        let v = port[1];
        dft[3 * f].re += v * ep.cos() * dt;
        dft[3 * f].im += v * ep.sin() * dt;
        for a in 1..3 {
            let v = port[a + 1];
            dft[3 * f + a].re += v * re;
            dft[3 * f + a].im += v * im;
        }
    }
}

/// `collect_observables` sample clocks for a distributed port.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleTimes {
    /// `(n+1)*dt`.
    pub voltage: Vec<f64>,
    /// `(n+1/2)*dt`.
    pub current: Vec<f64>,
    /// `(n+1/2)*dt`.
    pub source: Vec<f64>,
}

impl SampleTimes {
    pub fn new(steps: usize, dt: f64) -> Self {
        let clock = |offset: f64| (0..steps).map(|n| (n as f64 + offset) * dt).collect();
        Self {
            voltage: clock(1.),
            current: clock(0.5),
            source: clock(0.5),
        }
    }

    /// `port_sample_times_s`: one `[voltage, current, source]` row per step.
    pub fn rows(&self) -> Vec<[f64; 3]> {
        (0..self.voltage.len())
            .map(|n| [self.voltage[n], self.current[n], self.source[n]])
            .collect()
    }
}

/// The geometry/material facts a prepared distributed port freezes
/// (`Evaluator._distributed_metrics`); any change requires a rebuild.
#[derive(Clone, Debug, PartialEq)]
pub struct DistributedBinding {
    scene: Value,
    indices: Vec<usize>,
    mass: Vec<f64>,
    loss: Vec<f64>,
    loop_sh: Vec<f64>,
    layout: Layout,
    axes: [Vec<f64>; 3],
}

impl DistributedBinding {
    pub fn capture(scene: &Value, mesh: &PortMesh<'_>, port: &DistributedPort) -> Self {
        Self {
            scene: scene.clone(),
            indices: mesh.port_indices.to_vec(),
            mass: port.indices.iter().map(|&i| mesh.mass[i]).collect(),
            loss: port.indices.iter().map(|&i| mesh.loss[i]).collect(),
            loop_sh: port.loop_indices.iter().map(|&i| mesh.sh[i]).collect(),
            layout: mesh.layout,
            axes: mesh.axes.map(<[f64]>::to_vec),
        }
    }

    /// `Evaluator._check_field_binding` for the distributed port.
    pub fn verify(
        &self,
        case: &Value,
        executed_direct: bool,
        mesh: &PortMesh<'_>,
        port: &DistributedPort,
    ) -> Result<()> {
        if port_representation_for(case)? != super::DISTRIBUTED_EDGES {
            return fail(
                Error::Overlap,
                "Port physical source space differs from the prepared native state",
            );
        }
        let ids = &self.indices;
        let gather = |values: &[f64], at: &[usize]| -> Option<Vec<f64>> {
            at.iter().map(|&i| values.get(i).copied()).collect()
        };
        let stale = !executed_direct
            || case.get("scene") != Some(&self.scene)
            || truthy(case.get("power_outputs"))
            || truthy(case.get("qualification_surface_flux"))
            || mesh.port_indices != ids.as_slice()
            || gather(mesh.mass, ids).as_ref() != Some(&self.mass)
            || gather(mesh.loss, ids).as_ref() != Some(&self.loss)
            || ids.iter().any(|&i| mesh.pec.get(i).is_none_or(|&p| p != 0))
            || gather(mesh.sh, &port.loop_indices).as_ref() != Some(&self.loop_sh)
            || mesh.layout != self.layout
            || (0..3).any(|a| mesh.axes[a] != self.axes[a].as_slice());
        if stale {
            return fail(
                Error::InvalidGrid,
                "Distributed port geometry/material metrics differ from the prepared state; rebuild required",
            );
        }
        Ok(())
    }
}
