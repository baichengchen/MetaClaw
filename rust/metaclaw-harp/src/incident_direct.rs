//! Opt-in no-terminal FP64 Direct runner with a closed-box TFSF plane source.
//!
//! Reuses the production Yee cell kernels and physical coefficients, including
//! loss and exterior CPML. All six TFSF faces are discrete mask-curl commutators;
//! there are no artificial internal absorbing boundaries and no dummy port.
//! Initial capability: uniform vacuum background, +z Ex monochromatic plane,
//! its exact Yee dispersion, plus continuous ideal-dipole surface injection.
//! Dipole injection requires mesh/exterior checks and is not a measured radar.
//! Initialization is the masked incident field; scattered transients must decay.
use crate::{
    Layout,
    float64::{Coefficients, update_e_cell, update_h_cell},
    near_to_far::YeeLattice,
    physical::{CpmlSettings, EPS0, MU0, PhysicalMesh, cpml_profiles},
};
use rustfft::num_complex::Complex64 as C;
use std::f64::consts::PI;
type Result<T> = std::result::Result<T, String>;
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub max_cells: usize,
    pub max_steps: usize,
    /// Heuristic preparation admission budget, not an OS-enforced RSS ceiling.
    /// Caller-owned inputs/readback and allocator/runtime overhead need separate accounting.
    pub max_bytes: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct PlaneSource {
    pub frequency_hz: f64,
    pub electric_peak_v_m: f64,
    pub phase_origin_z_m: f64,
    /// Strictly interior total-field box bounds, metres.
    pub bounds: [[f64; 2]; 3],
}
struct OwnedCoefficients {
    widths: Vec<f64>,
    sh: Vec<f64>,
    ie: Vec<f64>,
    ca: Vec<f64>,
    cb: Vec<f64>,
    profiles: Vec<f64>,
    pec: Vec<u8>,
}
impl OwnedCoefficients {
    fn borrow(&self) -> Coefficients<'_> {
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
    fn from_mesh(m: &PhysicalMesh, dt: f64, profiles: Vec<f64>) -> Self {
        let ca = m
            .loss
            .iter()
            .map(|r| (1. - 0.5 * dt * r) / (1. + 0.5 * dt * r))
            .collect();
        let cb = m.loss.iter().map(|r| dt / (1. + 0.5 * dt * r)).collect();
        Self {
            widths: m.widths.clone(),
            sh: m.sh.clone(),
            ie: m.ie.clone(),
            ca,
            cb,
            profiles,
            pec: m.pec.clone(),
        }
    }
}
/// Harmonic least-squares readback in native exp(+i omega t), peak SI units.
/// Residual measures time-window fit only, not mesh or exterior convergence.
#[derive(Clone, Debug)]
pub struct HarmonicObservation {
    /// Time-average material conductivity loss over this window, watts.
    /// Excludes CPML absorption. Finite-window and mesh errors still apply.
    pub mean_material_loss_w: f64,
    pub phasors: Vec<crate::observe::Complex64>,
    pub relative_fit_residual: Vec<f64>,
    pub sample_start_step: usize,
    pub sample_steps: usize,
}
/// Exact owned Vec-capacity payload plus inline struct bytes at observation time.
/// This is NOT allocator committed bytes, resident memory, or constructor peak.
#[derive(Clone, Copy, Debug)]
pub struct MemoryReceipt {
    pub coefficient_payload_bytes: usize,
    pub dynamic_field_payload_bytes: usize,
    pub incident_payload_bytes: usize,
    pub correction_payload_bytes: usize,
    pub owned_vec_capacity_bytes: usize,
    pub inline_struct_bytes: usize,
    pub owned_state_payload_bytes: usize,
    pub preparation_peak_estimate_bytes: usize,
    pub admission_estimate_budget_bytes: usize,
}
impl MemoryReceipt {
    pub fn to_json(self) -> serde_json::Value {
        serde_json::json!({"schema":"metaclaw.harp.legacy-tfsf-memory/1",
            "coefficient_payload_bytes":self.coefficient_payload_bytes,
            "dynamic_field_payload_bytes":self.dynamic_field_payload_bytes,
            "incident_payload_bytes":self.incident_payload_bytes,
            "correction_payload_bytes":self.correction_payload_bytes,
            "owned_vec_capacity_bytes":self.owned_vec_capacity_bytes,
            "inline_struct_bytes":self.inline_struct_bytes,
            "owned_state_payload_bytes":self.owned_state_payload_bytes,
            "preparation_peak_estimate_bytes":self.preparation_peak_estimate_bytes,
            "admission_estimate_budget_bytes":self.admission_estimate_budget_bytes,
            "os_rss_limit_enforced":false,
            "exact_quantity":"owned Vec capacities times element sizes plus inline solver struct only",
            "excluded_from_exact_payload":["allocator bookkeeping and rounding","thread stacks and runtime","caller-owned PhysicalMesh and observers","harmonic readback workspace/results","temporary preparation buffers","other process allocations"],
            "estimate_status":"padded heuristic based on observed underprediction; not a proof or measured peak"})
    }
}
fn payload_bytes<T>(v: &Vec<T>) -> Result<usize> {
    v.capacity()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| "Owned payload multiplication overflow".into())
}
fn sum_bytes(parts: &[usize]) -> Result<usize> {
    parts.iter().try_fold(0usize, |sum, &n| {
        sum.checked_add(n)
            .ok_or_else(|| "Owned payload sum overflow".into())
    })
}
/// Owned CPU state; no port, terminal resistance, source normalization or ROM.
pub struct TfsfDirect {
    layout: Layout,
    coefficients: OwnedCoefficients,
    dt: f64,
    source: PlaneSource,
    electric: Vec<f64>,
    magnetic: Vec<f64>,
    electric_history: Vec<[f64; 2]>,
    magnetic_history: Vec<[f64; 2]>,
    incident_e: Vec<C>,
    incident_h: Vec<C>,
    mask_e: Vec<bool>,
    mask_h: Vec<bool>,
    correction_e: Vec<(usize, C)>,
    correction_h: Vec<(usize, C)>,
    step: usize,
    max_steps: usize,
    threads: usize,
    pub numerical_wavenumber_rad_m: f64,
    /// Heuristic preparation estimate, never a measured or OS-enforced RSS limit.
    pub admitted_estimate_bytes: usize,
    admission_estimate_budget_bytes: usize,
}
impl TfsfDirect {
    pub fn new(
        mesh: &PhysicalMesh,
        dt: f64,
        pml_layers: usize,
        source: PlaneSource,
        budget: Budget,
    ) -> Result<Self> {
        Self::prepare(mesh, dt, pml_layers, source, budget, None)
    }
    /// Experimental continuous ideal dipole surface injection. The source must
    /// lie outside the entire mesh. Unlike the plane source, analytic samples
    /// do not satisfy discrete Yee dispersion exactly: mesh and boundary
    /// convergence against vacuum analytic fields are mandatory before use.
    /// No volume residual correction is applied, and no measured radar is implied.
    pub fn new_ideal_dipole(
        mesh: &PhysicalMesh,
        dt: f64,
        pml_layers: usize,
        dipole: &crate::incident_field::Dipole,
        bounds: [[f64; 2]; 3],
        budget: Budget,
    ) -> Result<Self> {
        let p = dipole.position_m();
        if (0..3).all(|q| p[q] >= mesh.axes[q][0] && p[q] <= *mesh.axes[q].last().unwrap()) {
            return Err("Ideal dipole must lie outside entire simulation mesh".into());
        }
        Self::prepare(
            mesh,
            dt,
            pml_layers,
            PlaneSource {
                frequency_hz: dipole.frequency_hz(),
                electric_peak_v_m: 1.,
                phase_origin_z_m: 0.,
                bounds,
            },
            budget,
            Some(dipole),
        )
    }
    fn prepare(
        mesh: &PhysicalMesh,
        dt: f64,
        pml_layers: usize,
        source: PlaneSource,
        budget: Budget,
        dipole: Option<&crate::incident_field::Dipole>,
    ) -> Result<Self> {
        let map = |e| format!("TFSF preparation: {e:?}");
        let cells = (mesh.layout.v[0] as usize)
            .checked_mul(mesh.layout.v[1] as usize)
            .and_then(|n| n.checked_mul(mesh.layout.v[2] as usize))
            .ok_or("Grid overflow")?;
        // Version2 conservative legacy preparation estimate. A 1,800,964-cell
        // run measured 2,023,841,792 bytes peak resident memory, above the old
        // 1000 bytes/cell estimate. This tightens admission; caps are unchanged.
        let bytes = cells
            .checked_mul(1200)
            .and_then(|n| n.checked_add(32 * 1024 * 1024))
            .ok_or("Memory estimate overflow")?;
        if cells > budget.max_cells
            || cells > 2_000_000
            || bytes > budget.max_bytes
            || budget.max_steps == 0
            || budget.max_steps > 1_000_000
        {
            return Err("TFSF bounded execution resource gate".into());
        }
        if !dt.is_finite()
            || dt <= 0.
            || dt >= mesh.cfl_limit()
            || !source.frequency_hz.is_finite()
            || source.frequency_hz <= 0.
            || !source.electric_peak_v_m.is_finite()
            || source.electric_peak_v_m <= 0.
            || !source.phase_origin_z_m.is_finite()
        {
            return Err("Invalid source or CFL clock".into());
        }
        let dx = mesh.axes[0][1] - mesh.axes[0][0];
        if !dx.is_finite()
            || dx <= 0.
            || mesh.axes.iter().any(|a| {
                a.windows(2)
                    .any(|p| ((p[1] - p[0]) / dx - 1.).abs() > 1e-10)
            })
        {
            return Err("Initial TFSF route requires uniform cubic Yee cells".into());
        }
        for a in 0..3 {
            let axis = &mesh.axes[a];
            let [lo, hi] = source.bounds[a];
            if pml_layers + 3 >= axis.len() / 2
                || !lo.is_finite()
                || !hi.is_finite()
                || lo >= hi
                || lo < axis[pml_layers + 2]
                || hi > axis[axis.len() - pml_layers - 3]
            {
                return Err("TFSF box must have two-cell vacuum collar outside CPML".into());
            }
        }
        let background = PhysicalMesh::compile(mesh.axes.clone(), &[], &[], &[]).map_err(map)?;
        let lattice =
            YeeLattice::from_physical(&background).map_err(|e| format!("TFSF lattice: {e:?}"))?;
        let inside = |p: [f64; 3], margin: f64| {
            (0..3).all(|a| {
                p[a] >= source.bounds[a][0] + margin && p[a] <= source.bounds[a][1] - margin
            })
        };
        for i in 0..mesh.mass.len() {
            if ((mesh.mass[i] / background.mass[i] - 1.).abs() > 1e-12
                || mesh.loss[i] != 0.
                || mesh.pec[i] != 0)
                && !inside(lattice.electric.coordinates[i], 2. * dx)
            {
                return Err("Material/conductor touches TFSF vacuum collar or exterior".into());
            }
        }
        for i in 0..mesh.sh.len() {
            if (mesh.sh[i] / background.sh[i] - 1.).abs() > 1e-12 {
                return Err("Magnetic materials not admitted by initial plane source".into());
            }
        }
        let omega = 2. * PI * source.frequency_hz;
        let c = 1. / (EPS0 * MU0).sqrt();
        let arg = (omega * dt / 2.).sin() * dx / (c * dt);
        if omega * dt >= PI || arg.abs() >= 1. {
            return Err("Source lies outside propagating Yee dispersion band".into());
        }
        let k = 2. * arg.asin() / dx;
        let profiles = cpml_profiles(
            &background,
            dt,
            [[pml_layers; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .map_err(map)?;
        let vacuum = OwnedCoefficients::from_mesh(&background, dt, profiles.clone());
        let v = vacuum.borrow();
        v.validate(&mesh.layout).map_err(map)?;
        let coefficients = OwnedCoefficients::from_mesh(mesh, dt, profiles);
        coefficients.borrow().validate(&mesh.layout).map_err(map)?;
        let mk = |f: &crate::near_to_far::LatticeField, component: u8, amplitude: f64| {
            f.coordinates
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    if f.components[i] == component {
                        C::from_polar(
                            amplitude * f.sqrt_mass[i],
                            k * (p[2] - source.phase_origin_z_m),
                        )
                    } else {
                        C::new(0., 0.)
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut incident_e = mk(&lattice.electric, 0, source.electric_peak_v_m);
        let mut incident_h = mk(
            &lattice.magnetic,
            1,
            source.electric_peak_v_m / (MU0 / EPS0).sqrt(),
        );
        if let Some(d) = dipole {
            for (out, field, magnetic) in [
                (&mut incident_e, &lattice.electric, false),
                (&mut incident_h, &lattice.magnetic, true),
            ] {
                for (i, sample) in out.iter_mut().enumerate() {
                    let value = d
                        .field(field.coordinates[i])
                        .map_err(|e| format!("dipole sampling: {e:?}"))?;
                    *sample = (if magnetic { value.h } else { value.e })
                        [field.components[i] as usize]
                        * field.sqrt_mass[i];
                    if !sample.re.is_finite() || !sample.im.is_finite() {
                        return Err("Nonfinite dipole energy sample".into());
                    }
                }
            }
        }
        let mask_e = lattice
            .electric
            .coordinates
            .iter()
            .map(|&p| inside(p, 0.))
            .collect::<Vec<_>>();
        let mask_h = lattice
            .magnetic
            .coordinates
            .iter()
            .map(|&p| inside(p, 0.))
            .collect::<Vec<_>>();
        let er = incident_e.iter().map(|x| x.re).collect::<Vec<_>>();
        let ei = incident_e.iter().map(|x| x.im).collect::<Vec<_>>();
        let hr = incident_h.iter().map(|x| x.re).collect::<Vec<_>>();
        let hi = incident_h.iter().map(|x| x.im).collect::<Vec<_>>();
        let masked = |f: &[f64], m: &[bool]| {
            f.iter()
                .zip(m)
                .map(|(&x, &b)| if b { x } else { 0. })
                .collect::<Vec<_>>()
        };
        let mer = masked(&er, &mask_e);
        let mei = masked(&ei, &mask_e);
        let mhr = masked(&hr, &mask_h);
        let mhi = masked(&hi, &mask_h);
        let mut correction_h = Vec::new();
        let mut correction_e = Vec::new();
        for (i, &masked) in mask_h.iter().enumerate() {
            let f = if masked { 1. } else { 0. };
            let re = f * update_h_cell(i, &mesh.layout, dt, &v, &er, 0., [0.; 2]).value
                - update_h_cell(i, &mesh.layout, dt, &v, &mer, 0., [0.; 2]).value;
            let im = f * update_h_cell(i, &mesh.layout, dt, &v, &ei, 0., [0.; 2]).value
                - update_h_cell(i, &mesh.layout, dt, &v, &mei, 0., [0.; 2]).value;
            if re != 0. || im != 0. {
                correction_h.push((i, C::new(re, im)));
            }
        }
        for (i, &masked) in mask_e.iter().enumerate() {
            let f = if masked { 1. } else { 0. };
            let re = f * update_e_cell(i, &mesh.layout, &v, &hr, 0., [0.; 2]).value
                - update_e_cell(i, &mesh.layout, &v, &mhr, 0., [0.; 2]).value;
            let im = f * update_e_cell(i, &mesh.layout, &v, &hi, 0., [0.; 2]).value
                - update_e_cell(i, &mesh.layout, &v, &mhi, 0., [0.; 2]).value;
            if re != 0. || im != 0. {
                correction_e.push((i, C::new(re, im)));
            }
        }
        let magnetic = incident_h
            .iter()
            .zip(&mask_h)
            .map(|(&z, &m)| {
                if m {
                    (z * C::from_polar(1., omega * dt / 2.)).re
                } else {
                    0.
                }
            })
            .collect();
        let ne = incident_e.len();
        let nh = incident_h.len();
        Ok(Self {
            layout: mesh.layout,
            coefficients,
            dt,
            source,
            electric: mer,
            magnetic,
            electric_history: vec![[0.; 2]; ne],
            magnetic_history: vec![[0.; 2]; nh],
            incident_e,
            incident_h,
            mask_e,
            mask_h,
            correction_e,
            correction_h,
            step: 0,
            max_steps: budget.max_steps,
            threads: 1,
            numerical_wavenumber_rad_m: if dipole.is_some() { omega / c } else { k },
            admitted_estimate_bytes: bytes,
            admission_estimate_budget_bytes: budget.max_bytes,
        })
    }
    pub fn memory_receipt(&self) -> Result<MemoryReceipt> {
        let c = &self.coefficients;
        let coefficient_payload_bytes = sum_bytes(&[
            payload_bytes(&c.widths)?,
            payload_bytes(&c.sh)?,
            payload_bytes(&c.ie)?,
            payload_bytes(&c.ca)?,
            payload_bytes(&c.cb)?,
            payload_bytes(&c.profiles)?,
            payload_bytes(&c.pec)?,
        ])?;
        let dynamic_field_payload_bytes = sum_bytes(&[
            payload_bytes(&self.electric)?,
            payload_bytes(&self.magnetic)?,
            payload_bytes(&self.electric_history)?,
            payload_bytes(&self.magnetic_history)?,
        ])?;
        let incident_payload_bytes = sum_bytes(&[
            payload_bytes(&self.incident_e)?,
            payload_bytes(&self.incident_h)?,
            payload_bytes(&self.mask_e)?,
            payload_bytes(&self.mask_h)?,
        ])?;
        let correction_payload_bytes = sum_bytes(&[
            payload_bytes(&self.correction_e)?,
            payload_bytes(&self.correction_h)?,
        ])?;
        let owned_vec_capacity_bytes = sum_bytes(&[
            coefficient_payload_bytes,
            dynamic_field_payload_bytes,
            incident_payload_bytes,
            correction_payload_bytes,
        ])?;
        let inline_struct_bytes = std::mem::size_of::<Self>();
        Ok(MemoryReceipt {
            coefficient_payload_bytes,
            dynamic_field_payload_bytes,
            incident_payload_bytes,
            correction_payload_bytes,
            owned_vec_capacity_bytes,
            inline_struct_bytes,
            owned_state_payload_bytes: sum_bytes(&[owned_vec_capacity_bytes, inline_struct_bytes])?,
            preparation_peak_estimate_bytes: self.admitted_estimate_bytes,
            admission_estimate_budget_bytes: self.admission_estimate_budget_bytes,
        })
    }
    /// Shared-memory ownership only: each cell/history is written once, reads
    /// the complete opposite field, and joins before the next half-step.
    pub fn set_threads(&mut self, threads: usize) -> Result<()> {
        if !(1..=64).contains(&threads) {
            return Err("Thread budget must be 1..64".into());
        }
        self.threads = threads;
        Ok(())
    }
    /// Sparse additive electric half-step increments in exp(-i omega t).
    /// Applied at the magnetic clock (n+1/2)dt, already multiplied by dt.
    pub fn electric_source_corrections(&self) -> &[(usize, C)] {
        &self.correction_e
    }
    /// Sparse additive magnetic half-step increments in exp(-i omega t).
    /// Applied at the electric clock n dt, already multiplied by dt.
    pub fn magnetic_source_corrections(&self) -> &[(usize, C)] {
        &self.correction_h
    }
    pub fn physical_coefficients(&self) -> Coefficients<'_> {
        self.coefficients.borrow()
    }
    pub fn source_frequency_hz(&self) -> f64 {
        self.source.frequency_hz
    }
    pub fn electric_history(&self) -> &[[f64; 2]] {
        &self.electric_history
    }
    pub fn magnetic_history(&self) -> &[[f64; 2]] {
        &self.magnetic_history
    }
    pub fn electric(&self) -> &[f64] {
        &self.electric
    }
    pub fn magnetic(&self) -> &[f64] {
        &self.magnetic
    }
    pub fn completed_steps(&self) -> usize {
        self.step
    }
    pub fn time_step_s(&self) -> f64 {
        self.dt
    }
    /// Explicit fixed-step native execution. No settling or convergence claim.
    pub fn advance(&mut self, steps: usize) -> Result<()> {
        if self
            .step
            .checked_add(steps)
            .is_none_or(|n| n > self.max_steps)
        {
            return Err("TFSF step budget exhausted".into());
        }
        let c = self.coefficients.borrow();
        let omega = 2. * PI * self.source.frequency_hz;
        for _ in 0..steps {
            let layout = &self.layout;
            let dt = self.dt;
            let electric = &self.electric;
            let chunk = self.magnetic.len().div_ceil(self.threads);
            std::thread::scope(|scope| {
                for (part, (values, histories)) in self
                    .magnetic
                    .chunks_mut(chunk)
                    .zip(self.magnetic_history.chunks_mut(chunk))
                    .enumerate()
                {
                    scope.spawn(move || {
                        for (local, (value, history)) in
                            values.iter_mut().zip(histories).enumerate()
                        {
                            let q = update_h_cell(
                                part * chunk + local,
                                layout,
                                dt,
                                &c,
                                electric,
                                *value,
                                *history,
                            );
                            *value = q.value;
                            *history = q.history;
                        }
                    });
                }
            });
            let hphase = C::from_polar(1., -omega * self.step as f64 * self.dt);
            for &(i, z) in &self.correction_h {
                self.magnetic[i] += (z * hphase).re;
            }
            let magnetic = &self.magnetic;
            let chunk = self.electric.len().div_ceil(self.threads);
            std::thread::scope(|scope| {
                for (part, (values, histories)) in self
                    .electric
                    .chunks_mut(chunk)
                    .zip(self.electric_history.chunks_mut(chunk))
                    .enumerate()
                {
                    scope.spawn(move || {
                        for (local, (value, history)) in
                            values.iter_mut().zip(histories).enumerate()
                        {
                            let q = update_e_cell(
                                part * chunk + local,
                                layout,
                                &c,
                                magnetic,
                                *value,
                                *history,
                            );
                            *value = q.value;
                            *history = q.history;
                        }
                    });
                }
            });
            let ephase = C::from_polar(1., -omega * (self.step as f64 + 0.5) * self.dt);
            for &(i, z) in &self.correction_e {
                self.electric[i] += (z * ephase).re;
            }
            self.step += 1;
            if self
                .electric
                .iter()
                .chain(&self.magnetic)
                .any(|v| !v.is_finite())
            {
                return Err("TFSF native state became nonfinite".into());
            }
        }
        Ok(())
    }
    /// Advance while collecting the existing admitted physical observer's SI
    /// interpolation. Each E/H component uses its actual staggered time clock.
    pub fn observe_harmonic(
        &mut self,
        observer: &crate::physical::PhysicalObserver,
        samples: usize,
    ) -> Result<HarmonicObservation> {
        let n = observer.magnetic.len();
        if samples < 3
            || n == 0
            || observer.offsets.len() != n + 1
            || observer.offsets[0] != 0
            || observer.offsets[n] != observer.indices.len()
            || observer.indices.len() != observer.coefficients.len()
            || observer.offsets.windows(2).any(|p| p[0] > p[1])
            || observer.coefficients.iter().any(|v| !v.is_finite())
            || self
                .step
                .checked_add(samples)
                .is_none_or(|v| v > self.max_steps)
        {
            return Err("Invalid observer or sample budget".into());
        }
        for j in 0..n {
            let count = if observer.magnetic[j] {
                self.magnetic.len()
            } else {
                self.electric.len()
            };
            if observer.indices[observer.offsets[j]..observer.offsets[j + 1]]
                .iter()
                .any(|&i| i >= count)
            {
                return Err("Observer index outside native state".into());
            }
        }
        let start = self.step;
        let omega = 2. * PI * self.source.frequency_hz;
        let mut sum = vec![[0.; 6]; n];
        let losses = self
            .coefficients
            .ca
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| {
                let rate = 2. / self.dt * (1. - a) / (1. + a);
                if rate > 0. { Some((i, rate)) } else { None }
            })
            .collect::<Vec<_>>();
        let mut material_loss_sum = 0.;
        for _ in 0..samples {
            self.advance(1)?;
            material_loss_sum += losses
                .iter()
                .map(|&(i, r)| r * self.electric[i] * self.electric[i])
                .sum::<f64>();
            for (j, q) in sum.iter_mut().enumerate() {
                let magnetic = observer.magnetic[j];
                let field = if magnetic {
                    &self.magnetic
                } else {
                    &self.electric
                };
                let value = (observer.offsets[j]..observer.offsets[j + 1])
                    .map(|k| field[observer.indices[k]] * observer.coefficients[k])
                    .sum::<f64>();
                let phase = omega * (self.step as f64 - if magnetic { 0.5 } else { 0. }) * self.dt;
                let (co, si) = (phase.cos(), phase.sin());
                q[0] += co * co;
                q[1] += si * si;
                q[2] += co * si;
                q[3] += value * co;
                q[4] += value * si;
                q[5] += value * value;
            }
        }
        let mut phasors = Vec::with_capacity(n);
        let mut relative_fit_residual = Vec::with_capacity(n);
        for q in sum {
            let det = q[0] * q[1] - q[2] * q[2];
            if !det.is_finite() || det <= 1e-12 * (samples as f64).powi(2) {
                return Err("Ill-conditioned harmonic sample window".into());
            }
            let a = (q[3] * q[1] - q[4] * q[2]) / det;
            let b = (q[4] * q[0] - q[3] * q[2]) / det;
            phasors.push(crate::observe::Complex64 { re: a, im: -b });
            relative_fit_residual
                .push(((q[5] - a * q[3] - b * q[4]).max(0.) / q[5].max(1e-300)).sqrt());
        }
        Ok(HarmonicObservation {
            mean_material_loss_w: material_loss_sum / samples as f64,
            phasors,
            relative_fit_residual,
            sample_start_step: start,
            sample_steps: samples,
        })
    }
    /// Error against masked incident wave. Only a vacuum reproduction test;
    /// in a material scene this difference is the physical scattered response.
    /// Separate electric and magnetic energy norms; includes outside-box leakage.
    /// Only meaningful as analytic reproduction error for an empty vacuum scene.
    pub fn vacuum_reproduction_relative_errors(&self) -> [f64; 2] {
        let omega = 2. * PI * self.source.frequency_hz;
        let mut out = [0.; 2];
        for (q, (actual, phasors, mask, time)) in [
            (
                &self.electric,
                &self.incident_e,
                &self.mask_e,
                self.step as f64 * self.dt,
            ),
            (
                &self.magnetic,
                &self.incident_h,
                &self.mask_h,
                (self.step as f64 - 0.5) * self.dt,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let phase = C::from_polar(1., -omega * time);
            let mut err = 0.;
            let mut norm = 0.;
            for i in 0..actual.len() {
                let expected = if mask[i] { (phasors[i] * phase).re } else { 0. };
                err += (actual[i] - expected).powi(2);
                norm += expected.powi(2);
            }
            out[q] = (err / norm.max(1e-300)).sqrt();
        }
        out
    }
    pub fn vacuum_reproduction_relative_error(&self) -> f64 {
        let omega = 2. * PI * self.source.frequency_hz;
        let mut error = 0.;
        let mut norm = 0.;
        for (actual, phasors, mask, time) in [
            (
                &self.electric,
                &self.incident_e,
                &self.mask_e,
                self.step as f64 * self.dt,
            ),
            (
                &self.magnetic,
                &self.incident_h,
                &self.mask_h,
                (self.step as f64 - 0.5) * self.dt,
            ),
        ] {
            let phase = C::from_polar(1., -omega * time);
            for i in 0..actual.len() {
                let expected = if mask[i] { (phasors[i] * phase).re } else { 0. };
                error += (actual[i] - expected).powi(2);
                norm += expected.powi(2);
            }
        }
        (error / norm).sqrt()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn setup() -> (PhysicalMesh, f64, PlaneSource, Budget) {
        let dx = 0.0005;
        let axes = std::array::from_fn(|_| (0..25).map(|i| i as f64 * dx).collect());
        let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).unwrap();
        let dt = 0.8 * mesh.cfl_limit();
        (
            mesh,
            dt,
            PlaneSource {
                frequency_hz: 20e9,
                electric_peak_v_m: 1.,
                phase_origin_z_m: 0.,
                bounds: [[0.0035, 0.0085]; 3],
            },
            Budget {
                max_cells: 24usize.pow(3),
                max_steps: 100,
                max_bytes: 64 * 1024 * 1024,
            },
        )
    }
    #[test]
    fn closed_six_face_tfsf_reproduces_discrete_plane_without_terminal() {
        let (m, dt, s, b) = setup();
        let mut run = TfsfDirect::new(&m, dt, 3, s, b).unwrap();
        run.advance(60).unwrap();
        let error = run.vacuum_reproduction_relative_error();
        assert!(error < 2e-12, "error={error}");
    }
    #[test]
    fn budgets_and_source_collar_fail_closed() {
        let (m, dt, mut s, b) = setup();
        s.bounds[0][0] = 0.;
        assert!(TfsfDirect::new(&m, dt, 3, s, b).is_err());
        let (m, dt, s, mut b) = setup();
        b.max_cells = 1;
        assert!(TfsfDirect::new(&m, dt, 3, s, b).is_err());
    }
    #[test]
    fn stepped_lossy_pla_remains_globally_coupled_and_matches_explicit_boxes() {
        use crate::physical::{HeightField, Material, Solid};
        let (base, dt, s, b) = setup();
        let dx = 0.0005;
        let materials = [Material {
            id: "PLA-assumed".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 2. * PI * s.frequency_hz * EPS0 * 2.57 * 0.015,
        }];
        let heights = HeightField {
            id: "small-stepped-PLA".into(),
            material: 0,
            origin_m: [0.005; 3],
            pitch_m: [dx; 2],
            shape: [2, 2],
            heights_m: vec![dx, 2. * dx, 2. * dx, 3. * dx],
        };
        let mut solids = Vec::new();
        for y in 0..2 {
            for x in 0..2 {
                solids.push(Solid {
                    id: format!("tile{x}{y}"),
                    material: 0,
                    bounds: [
                        0.005 + x as f64 * dx,
                        0.005 + (x + 1) as f64 * dx,
                        0.005 + y as f64 * dx,
                        0.005 + (y + 1) as f64 * dx,
                        0.005,
                        0.005 + heights.heights_m[y * 2 + x],
                    ],
                });
            }
        }
        let explicit = PhysicalMesh::compile(base.axes.clone(), &materials, &solids, &[]).unwrap();
        let compact = PhysicalMesh::compile_with_height_fields(
            base.axes.clone(),
            &materials,
            &[],
            &[],
            &[heights],
            false,
        )
        .unwrap();
        let mut a = TfsfDirect::new(&explicit, dt, 3, s, b).unwrap();
        let mut c = TfsfDirect::new(&compact, dt, 3, s, b).unwrap();
        a.advance(60).unwrap();
        c.advance(60).unwrap();
        assert_eq!(a.electric, c.electric);
        assert_eq!(a.magnetic, c.magnetic);
        assert_eq!(a.electric_history, c.electric_history);
        assert_eq!(a.magnetic_history, c.magnetic_history);
        assert!(
            a.vacuum_reproduction_relative_error() > 1e-3,
            "nonzero coupled scattering required"
        );
    }
    #[test]
    fn harmonic_probe_clocks_recover_native_complex_incident_field() {
        let (m, dt, s, b) = setup();
        let mut run = TfsfDirect::new(&m, dt, 3, s, b).unwrap();
        let lattice = YeeLattice::from_physical(&m).unwrap();
        let e = lattice
            .electric
            .coordinates
            .iter()
            .enumerate()
            .find(|(i, p)| {
                lattice.electric.components[*i] == 0
                    && (p[0] - 0.00525).abs() < 1e-12
                    && (p[1] - 0.006).abs() < 1e-12
                    && (p[2] - 0.006).abs() < 1e-12
            })
            .unwrap()
            .0;
        let h = lattice
            .magnetic
            .coordinates
            .iter()
            .enumerate()
            .find(|(i, p)| {
                lattice.magnetic.components[*i] == 1
                    && (p[0] - 0.00525).abs() < 1e-12
                    && (p[1] - 0.006).abs() < 1e-12
                    && (p[2] - 0.00625).abs() < 1e-12
            })
            .unwrap()
            .0;
        let observer = crate::physical::PhysicalObserver {
            offsets: vec![0, 1, 2],
            indices: vec![e, h],
            coefficients: vec![
                1. / lattice.electric.sqrt_mass[e],
                1. / lattice.magnetic.sqrt_mass[h],
            ],
            magnetic: vec![false, true],
        };
        let result = run.observe_harmonic(&observer, 60).unwrap();
        for (q, z, scale) in [
            (
                result.phasors[0],
                run.incident_e[e],
                lattice.electric.sqrt_mass[e],
            ),
            (
                result.phasors[1],
                run.incident_h[h],
                lattice.magnetic.sqrt_mass[h],
            ),
        ] {
            assert!((C::new(q.re, q.im) - z.conj() / scale).norm() < 1e-12);
        }
    }
    #[test]
    fn memory_receipt_counts_capacity_not_rss_or_peak() {
        let (m, dt, s, b) = setup();
        let mut run = TfsfDirect::new(&m, dt, 3, s, b).unwrap();
        let before = run.memory_receipt().unwrap();
        let old_capacity = run.correction_e.capacity();
        run.correction_e.reserve_exact(old_capacity + 7);
        let after = run.memory_receipt().unwrap();
        let delta =
            (run.correction_e.capacity() - old_capacity) * std::mem::size_of::<(usize, C)>();
        assert_eq!(
            after.owned_vec_capacity_bytes - before.owned_vec_capacity_bytes,
            delta
        );
        assert_eq!(
            after.owned_state_payload_bytes,
            after.owned_vec_capacity_bytes + std::mem::size_of::<TfsfDirect>()
        );
        assert_eq!(after.admission_estimate_budget_bytes, b.max_bytes);
        assert_eq!(after.to_json()["os_rss_limit_enforced"], false);
        assert_eq!(
            after.preparation_peak_estimate_bytes,
            before.preparation_peak_estimate_bytes
        );
    }
    #[test]
    fn no_terminal_threaded_sweeps_are_bitwise_identical() {
        let (m, dt, s, b) = setup();
        let mut a = TfsfDirect::new(&m, dt, 3, s, b).unwrap();
        let mut c = TfsfDirect::new(&m, dt, 3, s, b).unwrap();
        c.set_threads(4).unwrap();
        a.advance(30).unwrap();
        c.advance(30).unwrap();
        assert_eq!(a.electric, c.electric);
        assert_eq!(a.magnetic, c.magnetic);
        assert_eq!(a.electric_history, c.electric_history);
        assert_eq!(a.magnetic_history, c.magnetic_history);
    }
}
