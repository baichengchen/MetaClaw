//! Modal-energy / channel-decay observer for HARP Yee fields (FIL-024).
//!
//! Port of `metaclaw_solvers/harp/modal_energy.py`. Separates a resonant
//! mode's loaded decay into independently observed channels: material
//! absorption inside a declared subdomain D, net electromagnetic flux leaving
//! D through its closed boundary, and the work absorbed by each lumped
//! terminal, so `1/QL = 1/Q_material + 1/Q_flux + sum_k 1/Qe_k` comes from
//! field-domain evidence.
//!
//! Exact discrete ledger: for energy-normalized leapfrog states
//! `(e^n, h^(n-1/2))` the D-restricted modified energy
//! `W_D^n = 1/2 (e^n . P_E e^n + h^(n-1/2) . P_H h^(n+1/2))` satisfies, with
//! `q = (e^n + e^(n+1))/2` and `X = K P_E - P_H K`,
//! `W_D^(n+1) - W_D^n = dt [h^(n+1/2) . X q - q . G_D q + sum_k V_k I_k + q . P_E d]`.
//!
//! Modal channels: windowed field DFTs of a free decay that is exactly a sum
//! of K modes are linear in `(a_m, conj(a_m))` with kernels summed over the
//! same sample times, so the per-state least squares is exact. Slow parts of
//! every ledger term are then quadratic forms of the modal phasors, and
//! `sum_c Pbar_in,c = 2 Wbar sinh(sigma dt) / dt` is the completeness check.
//!
//! Offline numerical accounting only: no solve, no HARP default change, no
//! qualification. Evidence of loss separation for the executed discretization.
use super::numeric::{
    C64, Csr, TINY, cabs, format_g, np_cdiv, np_log, pairwise_sum_by, pairwise_sum_complex_by,
    pinv_real,
};
use super::{ObserverError, check_mesh};
use crate::physical::PhysicalMesh;
use nalgebra::DMatrix;
use serde_json::{Map, Value, json};

pub use super::native_coordinates;

pub const SCHEMA: &str = "metaclaw.harp-modal-channel-ledger/1";
pub const IMPLEMENTATION: &str = "harp-modal-energy-observer/1";
const LEDGER_SCOPE: &str = "exact discrete leapfrog identity; FP64 reductions of observed states";
const OVERLAY_SCOPE: &str = "planning arithmetic only; no native overlay has been executed";

/// A legacy current-profile terminal: `V = g . e` on unique E indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Terminal {
    pub label: String,
    pub indices: Vec<usize>,
    pub g: Vec<f64>,
}

/// Subdomain D of an energy-normalized Yee operator and its interface.
///
/// `curl` is K (H rows by E columns) with `h' = -K e` and `e' = K^T h`.
/// `interface` is `X = K P_E - P_H K`. `loss_rate` is the semi-implicit
/// electric rate g (1/s), counted only inside D.
#[derive(Clone, Debug, PartialEq)]
pub struct Partition {
    pub curl: Csr,
    pub electric: Vec<bool>,
    pub magnetic: Vec<bool>,
    pub interface: Csr,
    pub loss_rate: Vec<f64>,
    pub terminals: Vec<Terminal>,
    pub observed_electric: Vec<usize>,
    pub observed_magnetic: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartitionSummary {
    pub electric_states: usize,
    pub magnetic_states: usize,
    pub interface_terms: usize,
    pub observed_electric_states: usize,
    pub observed_magnetic_states: usize,
    pub lossy_electric_states: usize,
    pub terminals: Vec<String>,
}

impl PartitionSummary {
    pub fn to_json(&self) -> Value {
        json!({
            "electric_states": self.electric_states,
            "magnetic_states": self.magnetic_states,
            "interface_terms": self.interface_terms,
            "observed_electric_states": self.observed_electric_states,
            "observed_magnetic_states": self.observed_magnetic_states,
            "lossy_electric_states": self.lossy_electric_states,
            "terminals": self.terminals,
        })
    }
}

impl Partition {
    pub fn interface_terms(&self) -> usize {
        self.interface.nnz()
    }

    pub fn summary(&self) -> PartitionSummary {
        PartitionSummary {
            electric_states: self.electric.iter().filter(|&&x| x).count(),
            magnetic_states: self.magnetic.iter().filter(|&&x| x).count(),
            interface_terms: self.interface_terms(),
            observed_electric_states: self.observed_electric.len(),
            observed_magnetic_states: self.observed_magnetic.len(),
            lossy_electric_states: self
                .loss_rate
                .iter()
                .zip(&self.electric)
                .filter(|&(&r, &inside)| inside && r != 0.0)
                .count(),
            terminals: self.terminals.iter().map(|t| t.label.clone()).collect(),
        }
    }
}

fn union_sorted(a: impl Iterator<Item = usize>, b: impl Iterator<Item = usize>) -> Vec<usize> {
    let mut v: Vec<usize> = a.chain(b).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Validate D and build `X = K P_E - P_H K` without densifying K.
///
/// Terminals must lie wholly inside D: their work is then an internal
/// channel. A terminal straddling D is refused.
pub fn partition(
    curl: Csr,
    electric: Vec<bool>,
    magnetic: Vec<bool>,
    loss_rate: Option<Vec<f64>>,
    terminals: Vec<Terminal>,
) -> Result<Partition, ObserverError> {
    let (nh, ne) = (curl.rows, curl.cols);
    if electric.len() != ne || magnetic.len() != nh {
        return Err(ObserverError::MaskShape);
    }
    if !electric.iter().any(|&x| x) || !magnetic.iter().any(|&x| x) {
        return Err(ObserverError::EmptySubdomain);
    }
    if curl.data.iter().any(|x| !x.is_finite()) {
        return Err(ObserverError::NonFiniteCurl);
    }
    let rate = loss_rate.unwrap_or_else(|| vec![0.0; ne]);
    if rate.len() != ne || rate.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Err(ObserverError::LossRate);
    }
    let mut triplets = Vec::new();
    for r in 0..nh {
        for k in curl.indptr[r]..curl.indptr[r + 1] {
            let c = curl.indices[k];
            let sign = f64::from(u8::from(electric[c])) - f64::from(u8::from(magnetic[r]));
            if sign != 0.0 {
                triplets.push((r, c, curl.data[k] * sign));
            }
        }
    }
    let mut interface = Csr::from_triplets(nh, ne, triplets)?;
    interface.eliminate_zeros();
    for terminal in &terminals {
        let ids = &terminal.indices;
        let g = &terminal.g;
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        if ids.is_empty()
            || ids.len() != g.len()
            || sorted.windows(2).any(|w| w[0] == w[1])
            || ids.iter().any(|&i| i >= ne)
            || g.iter().any(|x| !x.is_finite())
            || !g.iter().any(|&x| x != 0.0)
        {
            return Err(ObserverError::TerminalSupport(terminal.label.clone()));
        }
        let inside: Vec<bool> = ids.iter().map(|&i| electric[i]).collect();
        if inside.iter().any(|&x| x) && !inside.iter().all(|&x| x) {
            return Err(ObserverError::TerminalStraddles(terminal.label.clone()));
        }
        if !inside.iter().all(|&x| x) {
            return Err(ObserverError::TerminalOutside(terminal.label.clone()));
        }
    }
    let mut labels: Vec<&str> = terminals.iter().map(|t| t.label.as_str()).collect();
    labels.sort_unstable();
    if labels.windows(2).any(|w| w[0] == w[1]) {
        return Err(ObserverError::TerminalLabels);
    }
    for a in 0..terminals.len() {
        for b in a + 1..terminals.len() {
            if terminals[a]
                .indices
                .iter()
                .any(|i| terminals[b].indices.contains(i))
            {
                return Err(ObserverError::TerminalOverlap);
            }
        }
    }
    let observed_electric = union_sorted(
        (0..ne).filter(|&i| electric[i]),
        interface.indices.iter().copied(),
    );
    let observed_magnetic = union_sorted(
        (0..nh).filter(|&i| magnetic[i]),
        (0..nh).filter(|&r| interface.indptr[r + 1] > interface.indptr[r]),
    );
    Ok(Partition {
        curl,
        electric,
        magnetic,
        interface,
        loss_rate: rate,
        terminals,
        observed_electric,
        observed_magnetic,
    })
}

fn valid_box(box_m: &[f64; 6]) -> Result<(), ObserverError> {
    if box_m.iter().any(|x| !x.is_finite()) || (0..3).any(|a| box_m[2 * a + 1] <= box_m[2 * a]) {
        return Err(ObserverError::InvalidBox);
    }
    Ok(())
}

fn inside_box(xyz: &[f64; 3], box_m: &[f64; 6]) -> bool {
    (0..3).all(|a| xyz[a] >= box_m[2 * a] - 1e-15 && xyz[a] <= box_m[2 * a + 1] + 1e-15)
}

/// Subdomain of a reference Yee mesh: states whose coordinates lie in
/// `box_m = (x0, x1, y0, y1, z0, z1)`; points on the box surface are inside.
pub fn reference_partition(
    curl: Csr,
    electric_coordinates: &[[f64; 3]],
    magnetic_coordinates: &[[f64; 3]],
    loss_rate: Vec<f64>,
    box_m: [f64; 6],
    terminals: Vec<Terminal>,
) -> Result<Partition, ObserverError> {
    valid_box(&box_m)?;
    let electric = electric_coordinates
        .iter()
        .map(|x| inside_box(x, &box_m))
        .collect();
    let magnetic = magnetic_coordinates
        .iter()
        .map(|x| inside_box(x, &box_m))
        .collect();
    partition(curl, electric, magnetic, Some(loss_rate), terminals)
}

/// The native metric curl of `antenna_yee.hpp` (`whole_device_native.native_curl`):
/// four entries per E column, `C[h, e] = ie[e] sign orientation sh[h] / width`.
pub fn native_curl(mesh: &PhysicalMesh) -> Result<Csr, ObserverError> {
    check_mesh(mesh)?;
    let l = &mesh.layout.v;
    let at = |i: usize| l[i] as usize;
    let mut triplets = Vec::with_capacity(4 * mesh.layout.count(true));
    for c in 0..3 {
        let shape = [at(4 + 3 * c), at(5 + 3 * c), at(6 + 3 * c)];
        let count = shape[0] * shape[1] * shape[2];
        for local in 0..count {
            let mut g = [
                local / shape[2] / shape[1],
                (local / shape[2]) % shape[1],
                local % shape[2],
            ];
            for (a, x) in g.iter_mut().enumerate() {
                if a != c {
                    *x += 1;
                }
            }
            let e = at(13 + c) + local;
            for a in 0..3 {
                if a == c {
                    continue;
                }
                let b = 3 - a - c;
                let sign = if c == (a + 2) % 3 { 1.0 } else { -1.0 };
                for (shift, orientation) in [(0usize, -1.0), (1usize, 1.0)] {
                    let mut q = g;
                    q[b] -= shift;
                    let hs = [at(16 + 3 * a), at(17 + 3 * a), at(18 + 3 * a)];
                    if (0..3).any(|k| q[k] >= hs[k]) {
                        return Err(ObserverError::MeshShape);
                    }
                    let h = at(25 + a) + (q[0] * hs[1] + q[1]) * hs[2] + q[2];
                    let value = mesh.ie[e] * sign * orientation * mesh.sh[h]
                        / mesh.widths[at(28 + b) + q[b]];
                    triplets.push((h, e, value));
                }
            }
        }
    }
    Csr::from_triplets(mesh.layout.count(false), mesh.layout.count(true), triplets)
}

/// Subdomain of a compiled native mesh using the production curl.
///
/// `layers[axis] = [left, right]` CPML cells (zero on a PEC face). The box
/// must stay `cpml_clearance_cells` (>= 2) primal cells inside the CPML start
/// on every absorbing face, so every interface coupling is the plain native
/// curl. Native loss inside D is refused, never silently omitted.
pub fn native_partition(
    mesh: &PhysicalMesh,
    layers: [[usize; 2]; 3],
    box_m: [f64; 6],
    terminals: Vec<Terminal>,
    cpml_clearance_cells: usize,
) -> Result<Partition, ObserverError> {
    if cpml_clearance_cells < 2 {
        return Err(ObserverError::ClearanceCells);
    }
    valid_box(&box_m)?;
    check_mesh(mesh)?;
    for (a, &[left, right]) in layers.iter().enumerate() {
        let axis = &mesh.axes[a];
        let n = axis.len();
        let low = if left > 0 {
            *axis
                .get(left + cpml_clearance_cells)
                .ok_or(ObserverError::CpmlLayers)?
        } else {
            axis[0]
        };
        let high = if right > 0 {
            if right + 1 + cpml_clearance_cells > n {
                return Err(ObserverError::CpmlLayers);
            }
            axis[n - 1 - right - cpml_clearance_cells]
        } else {
            axis[n - 1]
        };
        if box_m[2 * a] < low || box_m[2 * a + 1] > high {
            return Err(ObserverError::CpmlClearance {
                axis: a,
                cells: cpml_clearance_cells,
            });
        }
    }
    let electric: Vec<bool> = native_coordinates(mesh, false)?
        .iter()
        .map(|x| inside_box(x, &box_m))
        .collect();
    let magnetic: Vec<bool> = native_coordinates(mesh, true)?
        .iter()
        .map(|x| inside_box(x, &box_m))
        .collect();
    for (name, values) in [
        ("loss", &mesh.loss),
        ("copper_loss", &mesh.copper_loss),
        ("dielectric_loss", &mesh.dielectric_loss),
    ] {
        if values
            .iter()
            .zip(&electric)
            .any(|(&v, &inside)| inside && v != 0.0)
        {
            return Err(ObserverError::NativeLoss(name));
        }
    }
    partition(native_curl(mesh)?, electric, magnetic, None, terminals)
}

/// FP64 transcription of native `antenna_port_one`, for oracle tests only.
///
/// `state = [V_old, V_mid, I, source, count]`; I is the current delivered to
/// the field (it adds `cb*g*I` to e). A passive load uses `source = 0`.
pub fn reference_terminal_step(
    terminal: &Terminal,
    cb: &[f64],
    e: &mut [f64],
    resistance: f64,
    source: f64,
    state: &mut [f64; 5],
) -> Result<(), ObserverError> {
    let (ids, g) = (&terminal.indices, &terminal.g);
    if ids.len() != g.len() || ids.iter().any(|&i| i >= e.len() || i >= cb.len()) {
        return Err(ObserverError::StateShape);
    }
    let free = pairwise_sum_by(ids.len(), |k| g[k] * e[ids[k]]);
    let beta = pairwise_sum_by(ids.len(), |k| cb[ids[k]] * g[k] * g[k]);
    let current = (source - 0.5 * (state[0] + free)) / (resistance + 0.5 * beta);
    for (k, &i) in ids.iter().enumerate() {
        e[i] += cb[i] * g[k] * current;
    }
    let new = pairwise_sum_by(ids.len(), |k| g[k] * e[ids[k]]);
    let mid = 0.5 * (new + state[0]);
    state[1] = mid;
    state[2] = current;
    state[0] = new;
    state[3] = source;
    state[4] += 1.0;
    Ok(())
}

/// Per-step channel energies (joules entering D).
#[derive(Clone, Debug, PartialEq)]
pub struct StepLedger {
    pub energy_j: f64,
    pub flux_in_j: f64,
    pub material_in_j: f64,
    pub drive_in_j: f64,
    pub terminal_in_j: Vec<f64>,
}

/// Closed channel ledger.
#[derive(Clone, Debug, PartialEq)]
pub struct LedgerReceipt {
    pub steps: usize,
    pub dt_s: f64,
    pub initial_energy_j: f64,
    pub final_energy_j: f64,
    pub energy_change_j: f64,
    pub flux_in_j: f64,
    pub material_in_j: f64,
    pub drive_in_j: f64,
    pub terminal_in_j: Vec<(String, f64)>,
    pub closure_residual_j: f64,
    pub closure_relative: f64,
    pub partition: PartitionSummary,
}

impl LedgerReceipt {
    /// The `metaclaw.harp-modal-channel-ledger/1` JSON document.
    pub fn to_json(&self) -> Value {
        let terminals: Map<String, Value> = self
            .terminal_in_j
            .iter()
            .map(|(k, v)| (k.clone(), json!(v)))
            .collect();
        json!({
            "schema": SCHEMA,
            "implementation": IMPLEMENTATION,
            "steps": self.steps,
            "dt_s": self.dt_s,
            "initial_energy_j": self.initial_energy_j,
            "final_energy_j": self.final_energy_j,
            "energy_change_j": self.energy_change_j,
            "flux_in_j": self.flux_in_j,
            "material_in_j": self.material_in_j,
            "drive_in_j": self.drive_in_j,
            "terminal_in_j": terminals,
            "closure_residual_j": self.closure_residual_j,
            "closure_relative": self.closure_relative,
            "partition": self.partition.to_json(),
            "scope": LEDGER_SCOPE,
        })
    }
}

fn values<T: Copy + Into<f64>>(x: &[T]) -> impl Fn(usize) -> f64 + Copy + '_ {
    move |i| x[i].into()
}

/// Per-step exact accounting of `W_D` and its channels in FP64.
///
/// Call [`ChannelLedger::observe`] once per completed native step with
/// `(e^n, h^(n-1/2), h^(n+1/2), e^(n+1))` and the native midpoint terminal
/// `(V_mid, I_to_field)` of that step in partition terminal order (Direct's
/// `State::port[1..3]`). Binary32 Direct states are widened exactly.
pub struct ChannelLedger<'p> {
    part: &'p Partition,
    dt: f64,
    pe: Vec<f64>,
    ph: Vec<f64>,
    rate: Vec<f64>,
    pub steps: usize,
    pub first_energy: Option<f64>,
    pub last_energy: Option<f64>,
    pub flux_in: f64,
    pub material_in: f64,
    pub drive_in: f64,
    pub terminal_in: Vec<f64>,
    pub energy_history: Vec<f64>,
}

impl<'p> ChannelLedger<'p> {
    pub fn new(part: &'p Partition, dt_s: f64) -> Result<Self, ObserverError> {
        if !dt_s.is_finite() || dt_s <= 0.0 {
            return Err(ObserverError::InvalidDt);
        }
        Ok(Self {
            part,
            dt: dt_s,
            pe: part
                .electric
                .iter()
                .map(|&x| f64::from(u8::from(x)))
                .collect(),
            ph: part
                .magnetic
                .iter()
                .map(|&x| f64::from(u8::from(x)))
                .collect(),
            rate: part
                .electric
                .iter()
                .zip(&part.loss_rate)
                .map(|(&inside, &r)| if inside { r } else { 0.0 })
                .collect(),
            steps: 0,
            first_energy: None,
            last_energy: None,
            flux_in: 0.0,
            material_in: 0.0,
            drive_in: 0.0,
            terminal_in: vec![0.0; part.terminals.len()],
            energy_history: Vec::new(),
        })
    }

    fn check<T>(&self, e: &[T], h_old: &[T], h_new: &[T]) -> Result<(), ObserverError> {
        if e.len() != self.pe.len() || h_old.len() != self.ph.len() || h_new.len() != self.ph.len()
        {
            return Err(ObserverError::StateShape);
        }
        Ok(())
    }

    /// `1/2 (e . P_E e + h_old . P_H h_new)`.
    pub fn energy<T: Copy + Into<f64>>(
        &self,
        e: &[T],
        h_old: &[T],
        h_new: &[T],
    ) -> Result<f64, ObserverError> {
        self.check(e, h_old, h_new)?;
        let (e, ho, hn) = (values(e), values(h_old), values(h_new));
        let electric = pairwise_sum_by(self.pe.len(), |i| e(i) * (self.pe[i] * e(i)));
        let magnetic = pairwise_sum_by(self.ph.len(), |i| ho(i) * (self.ph[i] * hn(i)));
        Ok(0.5 * (electric + magnetic))
    }

    pub fn observe<T: Copy + Into<f64>>(
        &mut self,
        e_old: &[T],
        h_old: &[T],
        h_new: &[T],
        e_new: &[T],
        terminal_states: &[[f64; 2]],
        drive: Option<&[f64]>,
    ) -> Result<StepLedger, ObserverError> {
        self.check(e_old, h_old, h_new)?;
        if e_new.len() != self.pe.len() || drive.is_some_and(|d| d.len() != self.pe.len()) {
            return Err(ObserverError::StateShape);
        }
        let nterm = self.part.terminals.len();
        if nterm > 0
            && (terminal_states.len() != nterm
                || terminal_states.iter().flatten().any(|x| !x.is_finite()))
        {
            return Err(ObserverError::TerminalStates);
        }
        let (eo, en) = (values(e_old), values(e_new));
        let q: Vec<f64> = (0..self.pe.len()).map(|i| 0.5 * (eo(i) + en(i))).collect();
        let energy = self.energy(e_old, h_old, h_new)?;
        if self.first_energy.is_none() {
            self.first_energy = Some(energy);
        }
        let xq = self.part.interface.matvec(&q);
        let hn = values(h_new);
        let flux = self.dt * pairwise_sum_by(xq.len(), |r| hn(r) * xq[r]);
        let material = -self.dt * pairwise_sum_by(q.len(), |i| q[i] * (self.rate[i] * q[i]));
        let drive_work = match drive {
            None => 0.0,
            Some(d) => self.dt * pairwise_sum_by(q.len(), |i| q[i] * (self.pe[i] * d[i])),
        };
        let terminal: Vec<f64> = if nterm > 0 {
            terminal_states
                .iter()
                .map(|s| self.dt * s[0] * s[1])
                .collect()
        } else {
            Vec::new()
        };
        self.flux_in += flux;
        self.material_in += material;
        self.drive_in += drive_work;
        for (acc, t) in self.terminal_in.iter_mut().zip(&terminal) {
            *acc += t;
        }
        self.steps += 1;
        self.energy_history.push(energy);
        Ok(StepLedger {
            energy_j: energy,
            flux_in_j: flux,
            material_in_j: material,
            drive_in_j: drive_work,
            terminal_in_j: terminal,
        })
    }

    /// Close the ledger with the state after the last observed step;
    /// `h_next = h^(N+1/2) = h^(N-1/2) - dt K e^N`.
    pub fn close<T: Copy + Into<f64>>(
        &mut self,
        e_final: &[T],
        h_final: &[T],
        h_next: &[T],
    ) -> Result<LedgerReceipt, ObserverError> {
        let first = self.first_energy.ok_or(ObserverError::NoSteps)?;
        let final_energy = self.energy(e_final, h_final, h_next)?;
        self.last_energy = Some(final_energy);
        let terminal_sum = pairwise_sum_by(self.terminal_in.len(), |k| self.terminal_in[k]);
        let channels = self.flux_in + self.material_in + self.drive_in + terminal_sum;
        let change = final_energy - first;
        let terminal_abs = pairwise_sum_by(self.terminal_in.len(), |k| self.terminal_in[k].abs());
        let mut scale = first.abs();
        for v in [
            final_energy.abs(),
            self.flux_in.abs(),
            self.material_in.abs(),
            terminal_abs,
            TINY,
        ] {
            if v > scale {
                scale = v;
            }
        }
        Ok(LedgerReceipt {
            steps: self.steps,
            dt_s: self.dt,
            initial_energy_j: first,
            final_energy_j: final_energy,
            energy_change_j: change,
            flux_in_j: self.flux_in,
            material_in_j: self.material_in,
            drive_in_j: self.drive_in,
            terminal_in_j: self
                .part
                .terminals
                .iter()
                .zip(&self.terminal_in)
                .map(|(t, &v)| (t.label.clone(), v))
                .collect(),
            closure_residual_j: change - channels,
            closure_relative: (change - channels).abs() / scale,
            partition: self.part.summary(),
        })
    }
}

// ---------------------------------------------------------------- modal part

/// Sample clock: E after step n is `(n+1) dt`; H is `(n+1/2) dt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    E,
    H,
}

/// Absolute sample times of completed steps.
pub fn clock_times(steps: &[usize], dt_s: f64, clock: Clock) -> Vec<f64> {
    let offset = match clock {
        Clock::E => 1.0,
        Clock::H => 0.5,
    };
    steps.iter().map(|&n| (n as f64 + offset) * dt_s).collect()
}

/// Reference accumulator `sum_n dt x(t_n) exp(-i w t_n)`, states by frequencies.
pub fn windowed_dft(
    samples: &[Vec<f64>],
    times_s: &[f64],
    frequencies_hz: &[f64],
    dt_s: f64,
) -> Result<Vec<Vec<C64>>, ObserverError> {
    if samples.iter().any(|row| row.len() != times_s.len()) {
        return Err(ObserverError::SamplesShape);
    }
    let phase: Vec<Vec<C64>> = times_s
        .iter()
        .map(|&t| {
            frequencies_hz
                .iter()
                .map(|&f| {
                    let theta = -core::f64::consts::TAU * (t * f);
                    C64::new(theta.cos() * dt_s, theta.sin() * dt_s)
                })
                .collect()
        })
        .collect();
    Ok(samples
        .iter()
        .map(|row| {
            (0..frequencies_hz.len())
                .map(|j| pairwise_sum_complex_by(row.len(), |n| phase[n][j] * row[n]))
                .collect()
        })
        .collect())
}

/// `g(s, w) = sum_n dt exp((s - i w) t_n)` over the exact sample set.
pub fn modal_kernel(pole: C64, frequency_hz: f64, times_s: &[f64], dt_s: f64) -> C64 {
    let y = pole.im - core::f64::consts::TAU * frequency_hz;
    let sum = pairwise_sum_complex_by(times_s.len(), |n| {
        let t = times_s[n];
        C64::new(pole.re * t, y * t).exp()
    });
    C64::new(sum.re * dt_s, sum.im * dt_s)
}

struct Projector {
    real: DMatrix<f64>,
    pinv: DMatrix<f64>,
    condition: f64,
}

fn projector(
    poles: &[C64],
    frequencies: &[f64],
    times: &[f64],
    dt: f64,
) -> Result<Projector, ObserverError> {
    let nf = frequencies.len();
    let mut real = DMatrix::<f64>::zeros(2 * nf, 2 * poles.len());
    for (m, &s) in poles.iter().enumerate() {
        for (j, &f) in frequencies.iter().enumerate() {
            let g = modal_kernel(s, f, times, dt);
            let gc = modal_kernel(s.conj(), f, times, dt);
            let even = C64::new(0.5 * (g.re + gc.re), 0.5 * (g.im + gc.im));
            let odd = C64::new(-0.5 * (g.im - gc.im), 0.5 * (g.re - gc.re));
            real[(j, 2 * m)] = even.re;
            real[(nf + j, 2 * m)] = even.im;
            real[(j, 2 * m + 1)] = odd.re;
            real[(nf + j, 2 * m + 1)] = odd.im;
        }
    }
    let (singular, pinv) = pinv_real(&real)?;
    let last = *singular.last().ok_or(ObserverError::Decomposition)?;
    let condition = if last > 0.0 {
        singular[0] / last
    } else {
        f64::INFINITY
    };
    Ok(Projector {
        real,
        pinv,
        condition,
    })
}

/// Modal phasors per state from windowed DFTs.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    /// States by poles.
    pub phasors: Vec<Vec<C64>>,
    pub condition: f64,
    pub unexplained_fraction: f64,
}

/// Recover modal phasors `a_m` per state from windowed DFTs.
///
/// Exact when the windowed signal is exactly `sum_m Re(a_m exp(s_m t))`. The
/// unexplained fraction `sum|r|^2/sum|X|^2` measures departure from that
/// K-mode model.
pub fn project_modes(
    dft: &[Vec<C64>],
    frequencies_hz: &[f64],
    poles: &[C64],
    times_s: &[f64],
    dt_s: f64,
) -> Result<Projection, ObserverError> {
    if dft.iter().any(|row| row.len() != frequencies_hz.len()) || poles.is_empty() {
        return Err(ObserverError::ProjectionInputs);
    }
    if poles.iter().any(|s| s.re >= 0.0 || s.im <= 0.0) {
        return Err(ObserverError::PoleNotDecaying);
    }
    if frequencies_hz.len() < poles.len() {
        return Err(ObserverError::TooFewFrequencies);
    }
    let p = projector(poles, frequencies_hz, times_s, dt_s)?;
    let nf = frequencies_hz.len();
    let nk = 2 * poles.len();
    let stacked: Vec<Vec<f64>> = dft
        .iter()
        .map(|row| {
            row.iter()
                .map(|z| z.re)
                .chain(row.iter().map(|z| z.im))
                .collect()
        })
        .collect();
    let coefficients: Vec<Vec<f64>> = stacked
        .iter()
        .map(|row| {
            (0..nk)
                .map(|j| pairwise_sum_by(2 * nf, |k| row[k] * p.pinv[(j, k)]))
                .collect()
        })
        .collect();
    let width = 2 * nf;
    let total = pairwise_sum_by(stacked.len() * width, |q| {
        let x = stacked[q / width][q % width];
        x * x
    });
    let residual = pairwise_sum_by(stacked.len() * width, |q| {
        let (s, k) = (q / width, q % width);
        let fitted = pairwise_sum_by(nk, |j| coefficients[s][j] * p.real[(k, j)]);
        let r = stacked[s][k] - fitted;
        r * r
    });
    Ok(Projection {
        phasors: coefficients
            .iter()
            .map(|c| {
                (0..poles.len())
                    .map(|m| C64::new(c[2 * m], c[2 * m + 1]))
                    .collect()
            })
            .collect(),
        condition: p.condition,
        unexplained_fraction: if total > 0.0 {
            residual / total
        } else {
            f64::INFINITY
        },
    })
}

/// Matrix-pencil poles of a uniformly sampled real free decay.
///
/// Hua and Sarkar, IEEE Trans. Acoust. Speech Signal Process. 38(5), 814-824
/// (1990). Returns `count` decaying poles with positive frequency, sorted by
/// frequency. A pole estimate, not loss separation. `pencil` defaults to n/3.
pub fn estimate_poles(
    signal: &[f64],
    dt_s: f64,
    count: usize,
    pencil: Option<usize>,
) -> Result<Vec<C64>, ObserverError> {
    let n = signal.len();
    let rank = 2 * count;
    if count < 1 || n < 4 * rank {
        return Err(ObserverError::TooFewSamples);
    }
    let pencil = match pencil {
        Some(p) if p > 0 => p,
        _ => n / 3,
    };
    if pencil + 1 > n {
        return Err(ObserverError::PencilWindow);
    }
    let (rows, cols) = (n - pencil, pencil + 1);
    if rank > rows.min(cols) || cols < 2 {
        return Err(ObserverError::PencilPairs);
    }
    let hankel = DMatrix::<f64>::from_fn(rows, cols, |i, j| signal[i + j]);
    let svd = nalgebra::SVD::try_new(hankel, false, true, f64::EPSILON, 100_000)
        .ok_or(ObserverError::Decomposition)?;
    let vt = svd.v_t.ok_or(ObserverError::Decomposition)?;
    let v0 = DMatrix::<f64>::from_fn(cols - 1, rank, |i, j| vt[(j, i)]);
    let v1 = DMatrix::<f64>::from_fn(cols - 1, rank, |i, j| vt[(j, i + 1)]);
    let (_, pinv) = pinv_real(&v0)?;
    let pencil_matrix = pinv * v1;
    let schur = nalgebra::Schur::try_new(pencil_matrix, f64::EPSILON, 100_000)
        .ok_or(ObserverError::Decomposition)?;
    let z = schur.complex_eigenvalues();
    let mut s: Vec<C64> = z
        .iter()
        .map(|&z| np_cdiv(np_log(z), C64::new(dt_s, 0.0)))
        .filter(|s| s.im > 0.0)
        .collect();
    if s.len() != count {
        return Err(ObserverError::PencilPairs);
    }
    s.sort_by(|a, b| a.im.total_cmp(&b.im));
    Ok(s)
}

/// Per-mode stored energy, channel powers (leaving D) and Q values.
#[derive(Clone, Debug, PartialEq)]
pub struct ModeChannels {
    pub pole_per_s: [f64; 2],
    pub frequency_hz: f64,
    pub loaded_q_pole: f64,
    pub loaded_q_ledger: f64,
    pub stored_energy_coefficient_j: f64,
    pub rate_energy_j: f64,
    /// `flux`, `material`, then terminal labels.
    pub power_out_w: Vec<(String, f64)>,
    pub channel_q: Vec<(String, f64)>,
    pub intrinsic_q: f64,
    pub radiation_q: f64,
    pub material_q: f64,
    pub external_q: Vec<(String, f64)>,
    pub terminal_voltage_consistency: Vec<(String, f64)>,
    pub negative_channels: Vec<String>,
    pub pole_closure_relative: f64,
}

fn number(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::String(format_g(x, 6))
    }
}

fn named(values: &[(String, f64)]) -> Value {
    Value::Object(
        values
            .iter()
            .map(|(k, v)| (k.clone(), number(*v)))
            .collect(),
    )
}

impl ModeChannels {
    /// JSON view; non-finite numbers are written as `"inf"`/`"nan"` strings.
    pub fn to_json(&self) -> Value {
        json!({
            "pole_per_s": [number(self.pole_per_s[0]), number(self.pole_per_s[1])],
            "frequency_hz": number(self.frequency_hz),
            "loaded_q_pole": number(self.loaded_q_pole),
            "loaded_q_ledger": number(self.loaded_q_ledger),
            "stored_energy_coefficient_j": number(self.stored_energy_coefficient_j),
            "rate_energy_j": number(self.rate_energy_j),
            "power_out_w": named(&self.power_out_w),
            "channel_q": named(&self.channel_q),
            "intrinsic_q": number(self.intrinsic_q),
            "radiation_q": number(self.radiation_q),
            "material_q": number(self.material_q),
            "external_q": named(&self.external_q),
            "terminal_voltage_consistency": named(&self.terminal_voltage_consistency),
            "negative_channels": self.negative_channels,
            "pole_closure_relative": number(self.pole_closure_relative),
        })
    }
}

/// Per-mode channels from projected phasors.
///
/// `e_phasors`/`h_phasors`: observed states by poles on `part.observed_*`,
/// referenced to absolute E/H clock times. `terminal_phasors`: terminals by
/// poles of `(V_mid, I)` at the H clock, from projecting the native terminal
/// histories; required when the partition has terminals.
pub fn modal_channels(
    part: &Partition,
    e_phasors: &[Vec<C64>],
    h_phasors: &[Vec<C64>],
    poles: &[C64],
    dt_s: f64,
    terminal_phasors: Option<&[Vec<[C64; 2]>]>,
) -> Result<Vec<ModeChannels>, ObserverError> {
    modal_channels_impl(part, e_phasors, h_phasors, poles, dt_s, terminal_phasors, None)
}

pub(crate) struct ReactiveClosure {
    pub flux_in_var: f64,
    pub relative: f64,
}

pub(crate) fn modal_channels_with_reactive_closure(
    part: &Partition,
    e_phasors: &[Vec<C64>],
    h_phasors: &[Vec<C64>],
    poles: &[C64],
    dt_s: f64,
) -> Result<(Vec<ModeChannels>, Vec<ReactiveClosure>), ObserverError> {
    if !part.terminals.is_empty() {
        return Err(ObserverError::TerminalPhasors);
    }
    let mut reactive = Vec::with_capacity(poles.len());
    let modes = modal_channels_impl(part, e_phasors, h_phasors, poles, dt_s, None, Some(&mut reactive))?;
    Ok((modes, reactive))
}

fn reactive_closure(phi: C64, a2: f64, b2: f64, sigma: f64, omega: f64, dt: f64) -> ReactiveClosure {
    // With d=2*sinh(s*dt/2)/dt, the Yee equations read
    // (d+g*c)*a=K^T*b and d*b=-K*a. The projected interface identity is
    // 2*Phi=conj(c)*(d*A+conj(d)*B)+|c|^2*G, with A,B the masked norms squared.
    // The loss term is real. Im(conj(c)*d)=sin(omega*dt)/dt, and
    // Im(conj(c)*conj(d))=-cosh(sigma*dt)*sin(omega*dt)/dt.
    // Thus reactive We=A/4, Wm=cosh(sigma*dt)*B/4 and kappa=x/sin(x).
    let x = omega * dt;
    let kappa = x / x.sin();
    let we = a2 * 0.25;
    let wm = (sigma * dt).cosh() * b2 * 0.25;
    let relative = (2.0 * omega * (we - wm) - kappa * phi.im).abs() / (2.0 * omega * (we + wm));
    ReactiveClosure { flux_in_var: phi.im, relative }
}

fn modal_channels_impl(
    part: &Partition,
    e_phasors: &[Vec<C64>],
    h_phasors: &[Vec<C64>],
    poles: &[C64],
    dt_s: f64,
    terminal_phasors: Option<&[Vec<[C64; 2]>]>,
    mut reactive: Option<&mut Vec<ReactiveClosure>>,
) -> Result<Vec<ModeChannels>, ObserverError> {
    let count = poles.len();
    let (ne, nh) = (part.curl.cols, part.curl.rows);
    if e_phasors.len() != part.observed_electric.len()
        || h_phasors.len() != part.observed_magnetic.len()
        || e_phasors
            .iter()
            .chain(h_phasors)
            .any(|row| row.len() != count)
    {
        return Err(ObserverError::PhasorCoverage);
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if !part.terminals.is_empty() {
        match terminal_phasors {
            None => return Err(ObserverError::TerminalPhasors),
            Some(tp) => {
                if tp.len() != part.terminals.len() || tp.iter().any(|row| row.len() != count) {
                    return Err(ObserverError::StateShape);
                }
            }
        }
    }
    if let Some(t) = part
        .terminals
        .iter()
        .find(|t| t.label == "flux" || t.label == "material")
    {
        return Err(ObserverError::ReservedTerminalLabel(t.label.clone()));
    }
    if dt_s == 0.0 || poles.iter().any(|s| s.re == 0.0) {
        return Err(ObserverError::ZeroDivision);
    }
    let mut full_e = vec![vec![C64::new(0.0, 0.0); count]; ne];
    let mut full_h = vec![vec![C64::new(0.0, 0.0); count]; nh];
    for (row, &i) in part.observed_electric.iter().enumerate() {
        full_e[i].clone_from(&e_phasors[row]);
    }
    for (row, &i) in part.observed_magnetic.iter().enumerate() {
        full_h[i].clone_from(&h_phasors[row]);
    }
    let rate: Vec<f64> = part
        .electric
        .iter()
        .zip(&part.loss_rate)
        .map(|(&inside, &r)| if inside { r } else { 0.0 })
        .collect();
    let electric_rows: Vec<usize> = (0..ne).filter(|&i| part.electric[i]).collect();
    let magnetic_rows: Vec<usize> = (0..nh).filter(|&i| part.magnetic[i]).collect();
    let mut modes = Vec::with_capacity(count);
    for (m, &s) in poles.iter().enumerate() {
        let (sigma, omega) = (s.re, s.im);
        let c = C64::new(s.re * dt_s * 0.5, s.im * dt_s * 0.5).cosh();
        let a = |i: usize| full_e[i][m];
        let b = |i: usize| full_h[i][m];
        let electric_energy = pairwise_sum_by(electric_rows.len(), |k| {
            let h = cabs(a(electric_rows[k]));
            h * h
        });
        let magnetic_energy = pairwise_sum_by(magnetic_rows.len(), |k| {
            let h = cabs(b(magnetic_rows[k]));
            h * h
        });
        let energy = 0.25 * (electric_energy + (omega * dt_s).cos() * magnetic_energy);
        let ac: Vec<C64> = (0..ne).map(|i| a(i) * c).collect();
        let xac = part.interface.matvec_complex(&ac);
        let interface_sum = pairwise_sum_complex_by(nh, |r| b(r) * xac[r].conj());
        let flux_in = 0.5 * interface_sum.re;
        if let Some(out) = &mut reactive {
            out.push(reactive_closure(interface_sum * 0.5, electric_energy, magnetic_energy, sigma, omega, dt_s));
        }
        let material_in = -0.5
            * pairwise_sum_by(ne, |i| {
                let h = cabs(ac[i]);
                rate[i] * (h * h)
            });
        let mut powers_out = vec![
            ("flux".to_string(), -flux_in),
            ("material".to_string(), -material_in),
        ];
        let mut consistency = Vec::new();
        for (k, terminal) in part.terminals.iter().enumerate() {
            let [v, i] = terminal_phasors.expect("validated")[k][m];
            let v_field = pairwise_sum_complex_by(terminal.indices.len(), |j| {
                C64::new(terminal.g[j], 0.0) * (a(terminal.indices[j]) * c)
            });
            powers_out.push((terminal.label.clone(), -0.5 * (v * i.conj()).re));
            let mut denominator = cabs(v);
            for x in [cabs(v_field), TINY] {
                if x > denominator {
                    denominator = x;
                }
            }
            consistency.push((terminal.label.clone(), cabs(v - v_field) / denominator));
        }
        let total_out = powers_out.iter().fold(0.0, |acc, (_, p)| acc + p);
        let expected_out = -2.0 * energy * (sigma * dt_s).sinh() / dt_s;
        let x = -sigma * dt_s;
        let rate_energy = energy * if x > 0.0 { x.sinh() / x } else { 1.0 };
        let q_of = |value: f64| {
            if value > 0.0 {
                omega * rate_energy / value
            } else {
                f64::INFINITY
            }
        };
        let channel_q: Vec<(String, f64)> = powers_out
            .iter()
            .map(|(k, v)| (k.clone(), q_of(*v)))
            .collect();
        let loaded_ledger = q_of(total_out);
        let intrinsic_rate = 0.0 + 1.0 / channel_q[0].1 + 1.0 / channel_q[1].1;
        let mut negative: Vec<String> = powers_out
            .iter()
            .filter(|(_, v)| *v < 0.0)
            .map(|(k, _)| k.clone())
            .collect();
        negative.sort();
        let mut closure_denominator = expected_out.abs();
        if TINY > closure_denominator {
            closure_denominator = TINY;
        }
        modes.push(ModeChannels {
            pole_per_s: [sigma, omega],
            frequency_hz: omega / core::f64::consts::TAU,
            loaded_q_pole: omega / (-2.0 * sigma),
            loaded_q_ledger: loaded_ledger,
            stored_energy_coefficient_j: energy,
            rate_energy_j: rate_energy,
            radiation_q: channel_q[0].1,
            material_q: channel_q[1].1,
            external_q: channel_q[2..].to_vec(),
            intrinsic_q: if intrinsic_rate > 0.0 {
                1.0 / intrinsic_rate
            } else {
                f64::INFINITY
            },
            channel_q,
            terminal_voltage_consistency: consistency,
            negative_channels: negative,
            pole_closure_relative: (total_out - expected_out).abs() / closure_denominator,
            power_out_w: powers_out,
        });
    }
    Ok(modes)
}

/// Declared observer defaults of [`admit_channels`] (not FIL-024 gates).
#[derive(Clone, Copy, Debug)]
pub struct AdmissionTolerances {
    pub pole_closure: f64,
    pub terminal_consistency: f64,
    pub unexplained: f64,
}

impl Default for AdmissionTolerances {
    fn default() -> Self {
        Self {
            pole_closure: 1e-3,
            terminal_consistency: 1e-3,
            unexplained: 1e-3,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Admission {
    pub accepted: bool,
    pub reasons: Vec<String>,
    pub intrinsic_q: Option<f64>,
    pub external_q: Option<Vec<(String, f64)>>,
    pub quantity: &'static str,
    pub status: &'static str,
    pub evidence_scope: &'static str,
}

impl Admission {
    pub fn to_json(&self) -> Value {
        json!({
            "accepted": self.accepted,
            "reasons": self.reasons,
            "intrinsic_q": self.intrinsic_q.map(number),
            "external_q": self.external_q.as_deref().map(named),
            "quantity": self.quantity,
            "status": self.status,
            "evidence_scope": self.evidence_scope,
        })
    }
}

/// Refuse loss separation unless the modal ledger closes independently.
///
/// Gates: every channel nonnegative, ledger power equals the pole decay,
/// terminal voltage from fields agrees with the native terminal history, and
/// the projection explains the field.
pub fn admit_channels(
    mode: &ModeChannels,
    tolerances: AdmissionTolerances,
    unexplained_fraction: Option<f64>,
) -> Admission {
    let mut reasons = Vec::new();
    if !mode.negative_channels.is_empty() {
        reasons.push(format!(
            "Negative channel power: {}",
            mode.negative_channels.join(", ")
        ));
    }
    if !(mode.pole_closure_relative <= tolerances.pole_closure) {
        reasons.push(format!(
            "Modal ledger does not match the pole decay ({})",
            format_g(mode.pole_closure_relative, 3)
        ));
    }
    for (label, value) in &mode.terminal_voltage_consistency {
        if !(*value <= tolerances.terminal_consistency) {
            reasons.push(format!(
                "Terminal {label} history disagrees with projected fields ({})",
                format_g(*value, 3)
            ));
        }
    }
    match unexplained_fraction {
        None => reasons.push("Projection residual was not supplied".into()),
        Some(u) if !(u <= tolerances.unexplained) => reasons.push(format!(
            "Projection leaves {} of the field unexplained",
            format_g(u, 3)
        )),
        Some(_) => {}
    }
    let accepted = reasons.is_empty();
    Admission {
        accepted,
        intrinsic_q: accepted.then_some(mode.intrinsic_q),
        external_q: accepted.then(|| mode.external_q.clone()),
        reasons,
        quantity: "modal_channel_q",
        status: if accepted { "EXTRACTED" } else { "UNQUALIFIED" },
        evidence_scope: "executed discretization only; em_run/unqualified",
    }
}

/// Planning arithmetic for a chunk-boundary DFT overlay; not a measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayCost {
    pub observed_states: usize,
    pub accumulator_bytes: usize,
    pub samples: usize,
    pub complex_mac: usize,
    pub scope: &'static str,
}

/// Accumulators hold one complex value per observed state and frequency.
pub fn overlay_cost(
    part: &Partition,
    frequencies: usize,
    stride_steps: usize,
    steps: usize,
    accumulator_bytes_per_value: usize,
) -> Result<OverlayCost, ObserverError> {
    if stride_steps == 0 {
        return Err(ObserverError::ZeroDivision);
    }
    let observed = part.observed_electric.len() + part.observed_magnetic.len();
    let samples = steps / stride_steps;
    Ok(OverlayCost {
        observed_states: observed,
        accumulator_bytes: observed * frequencies * accumulator_bytes_per_value,
        samples,
        complex_mac: observed * frequencies * samples,
        scope: OVERLAY_SCOPE,
    })
}

#[cfg(test)]
#[test]
fn reactive_interface_closes_on_damped_yee_mode() {
    let dt = 0.2;
    let s = C64::new(-0.8, 2.2);
    let d = (s * (dt * 0.5)).sinh() * (2.0 / dt);
    let g = -2.0 * (s.re * dt).tanh() / dt;
    let c = (s * (dt * 0.5)).cosh();
    // For one E state, d*(d+g*c)=-K^T*K. Choose equal curl couplings
    // to two H states and exclude the second H state from the domain.
    let k = (-(d * (d + g * c)).re * 0.5).sqrt();
    let curl = Csr::from_triplets(2, 1, vec![(0, 0, k), (1, 0, k)]).unwrap();
    let part = partition(curl, vec![true], vec![true, false], Some(vec![g]), vec![]).unwrap();
    let a = C64::new(1.0, 0.0);
    let b = -k * a / d;
    let expected_phi = 0.5 * b * (k * a * c).conj();
    let (channels, reactive) = modal_channels_with_reactive_closure(
        &part, &[vec![a]], &[vec![b], vec![b]], &[s], dt,
    )
    .unwrap();
    let closure = reactive[0].relative;
    assert!(expected_phi.im.abs() > 0.1);
    assert!((reactive[0].flux_in_var - expected_phi.im).abs() < 1e-12);
    assert!(channels[0].pole_closure_relative < 1e-10);
    println!("reactive_phi={} closure={closure:e}", reactive[0].flux_in_var);
    assert!(closure <= 1e-10, "{closure:e}");
}
