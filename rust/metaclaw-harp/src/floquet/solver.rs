//! SI, binary64 Cartesian Yee Direct propagation with periodic X/Y and Z-only CPML.
//!
//! A separate one-dimensional Yee incident line feeds an exact discrete TFSF
//! sheet. The line has the same dz, dt, clocks and CPML recurrence as this grid.
//! There is no terminal, resistance, incident-amplitude calibration or subtraction.
use super::{
    contract::{ModelKind, Request},
    geometry,
    modal::{C, EPS0, MU0},
};
use std::{path::Path, time::Instant};

/// Physical auxiliary-line drive, evaluated at its actual electric sample clock.
/// Schema1's81GHz expression and arithmetic order are retained exactly.
fn source_drive(r: &Request, t: f64) -> f64 {
    let envelope = (-0.5 * ((t - r.pulse_delay_s) / r.pulse_sigma_s).powi(2)).exp();
    envelope * (std::f64::consts::TAU * r.pulse_carrier_hz * (t - r.pulse_delay_s)).cos()
}

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub inv_kappa: f64,
    pub b: f64,
    pub c: f64,
}
impl Profile {
    fn vacuum() -> Self {
        Self {
            inv_kappa: 1.,
            b: 1.,
            c: 0.,
        }
    }
    #[inline]
    fn apply(self, value: f64, history: &mut f64) -> f64 {
        *history = self.b * *history + self.c * value;
        self.inv_kappa * value + *history
    }
}

/// CPML rate is sigma/epsilon (s^-1); magnetic matching uses the same rate.
fn profile_at(z: f64, r: &Request) -> Profile {
    let a = r.exterior.cpml_inner_z_m[0]
        .abs()
        .min(r.exterior.cpml_inner_z_m[1].abs());
    let thickness = r.exterior.cpml_thickness_m;
    let u = ((z.abs() - a) / thickness).clamp(0., 1.);
    if u == 0. {
        return Profile::vacuum();
    }
    let p = u.powi(r.exterior.cpml_order as i32);
    let c0 = 1. / (EPS0 * MU0).sqrt();
    let rate = -(r.exterior.cpml_order as f64 + 1.) * c0 * r.exterior.cpml_target_reflection.ln()
        / (2. * thickness)
        * p;
    let kappa = 1. + (r.exterior.cpml_kappa_max - 1.) * p;
    let alpha = r.exterior.cpml_alpha_max_per_s * (1. - u);
    let b = (-(rate / kappa + alpha) * r.dt_s).exp();
    let c = if rate == 0. {
        0.
    } else {
        rate * (b - 1.) / (rate * kappa + kappa * kappa * alpha)
    };
    Profile {
        inv_kappa: 1. / kappa,
        b,
        c,
    }
}

pub struct Plan {
    pub request: Request,
    pub fractions: [Vec<f64>; 3],
    ca: Vec<f64>,
    cb: Vec<f64>,
    pe: Vec<Profile>,
    ph: Vec<Profile>,
    pub monitor_k: [usize; 2],
    pub source_k: [usize; 2],
    pub loss_indices: Vec<(usize, usize, f64)>,
    /// Actual bounded CPU worker count used by each Direct field sweep.
    pub threads: usize,
    z_kinds: [Vec<usize>; 3],
}
impl Plan {
    pub fn new(request: Request) -> Result<Self, String> {
        let g = &request.grid;
        let nxy = g.nx.checked_mul(g.ny).ok_or("grid overflow")?;
        let fractions = geometry::component_material_fractions(&request.geometry, g.nx, g.ny);
        let mut ca = vec![1.; 9 * nxy];
        let mut cb = vec![request.dt_s / EPS0; 9 * nxy];
        for (component, component_fractions) in fractions.iter().enumerate() {
            for kind in 0..3 {
                for (ij, &fraction) in component_fractions.iter().enumerate() {
                    let fill = match request.control {
                        ModelKind::Empty => 0.,
                        ModelKind::Screen => fraction,
                        _ => 1.,
                    } * (kind as f64 / 2.);
                    let eps = EPS0 * (1. + 2. * fill);
                    let sigma = 10. * fill;
                    let loss = sigma * request.dt_s / (2. * eps);
                    let q = (component * 3 + kind) * nxy + ij;
                    ca[q] = (1. - loss) / (1. + loss);
                    cb[q] = request.dt_s / eps / (1. + loss);
                }
            }
        }
        let pe = (0..g.nz)
            .map(|k| profile_at(g.z_min + k as f64 * g.dz, &request))
            .collect();
        let ph = (0..g.nz)
            .map(|k| profile_at(g.z_min + (k as f64 + 0.5) * g.dz, &request))
            .collect();
        let index = |z: f64| ((z - g.z_min) / g.dz).round() as usize;
        let monitor_k = request.measurement_z_m.map(index);
        let source_k = std::array::from_fn(|p| {
            index(
                request.measurement_z_m[p]
                    + if p == 0 {
                        request.exterior.source_gap_m
                    } else {
                        -request.exterior.source_gap_m
                    },
            )
        });
        if monitor_k.iter().any(|k| *k < 2 || *k + 2 >= g.nz)
            || source_k[0] <= monitor_k[0] + 2
            || source_k[1] + 2 >= monitor_k[1]
        {
            return Err("source/monitor separation unresolved on this mesh".into());
        }
        let drive_gap = (request.exterior.source_to_cpml_gap_m / g.dz * 0.4)
            .floor()
            .max(3.) as usize;
        for port in 0..2 {
            let monitor_z = g.z_min + monitor_k[port] as f64 * g.dz;
            let drive_k = if port == 0 {
                source_k[port].checked_add(drive_gap)
            } else {
                source_k[port].checked_sub(drive_gap)
            }
            .ok_or("auxiliary source index overflow")?;
            let drive_z = g.z_min + drive_k as f64 * g.dz;
            if monitor_z.abs() <= request.geometry.thickness_mm * 0.0005 + g.dz
                || drive_k >= g.nz
                || drive_z.abs() + 2. * g.dz >= request.exterior.cpml_inner_z_m[port].abs()
            {
                return Err("source or observation support intersects screen/CPML; increase explicit exterior separations".into());
            }
        }
        let mut loss_indices = vec![];
        if !matches!(request.control, ModelKind::Empty | ModelKind::SolidPec) {
            for (c, component_fractions) in fractions.iter().enumerate() {
                for k in 1..g.nz - 1 {
                    let fill_z = z_fill(&request, k, c);
                    if fill_z == 0. {
                        continue;
                    }
                    for (ij, &fraction) in component_fractions.iter().enumerate() {
                        let fill = fill_z
                            * if request.control == ModelKind::Screen {
                                fraction
                            } else {
                                1.
                            };
                        if fill > 0. {
                            loss_indices.push((c, k * nxy + ij, 10. * fill * g.dx * g.dy * g.dz));
                        }
                    }
                }
            }
        }
        let z_kinds = std::array::from_fn(|c| (0..g.nz).map(|k| z_kind(&request, k, c)).collect());
        let threads = if g.cells() < 100_000 {
            1
        } else {
            let requested = std::thread::available_parallelism()
                .map_or(1, std::num::NonZeroUsize::get)
                .min(16)
                .min((g.nz / 8).max(1));
            g.nz.div_ceil(g.nz.div_ceil(requested))
        };
        Ok(Self {
            request,
            fractions,
            ca,
            cb,
            pe,
            ph,
            monitor_k,
            source_k,
            loss_indices,
            threads,
            z_kinds,
        })
    }
    /// Set an explicit bounded execution count without changing the experiment.
    pub fn set_threads(&mut self, threads: usize) -> Result<(), String> {
        if !(1..=16).contains(&threads) {
            return Err("Direct CPU threads must be in 1..=16".into());
        }
        self.threads = self
            .request
            .grid
            .nz
            .div_ceil(self.request.grid.nz.div_ceil(threads));
        Ok(())
    }
    pub fn actual_measurement_z(&self) -> [f64; 2] {
        self.monitor_k
            .map(|k| self.request.grid.z_min + k as f64 * self.request.grid.dz)
    }
    pub fn profiles(&self) -> (&[Profile], &[Profile]) {
        (&self.pe, &self.ph)
    }
    pub fn electric_coefficients(&self) -> (&[f64], &[f64]) {
        (&self.ca, &self.cb)
    }
    pub fn z_kinds(&self) -> &[Vec<usize>; 3] {
        &self.z_kinds
    }
    pub fn coefficient_arrays(&self) -> (&[f64], &[f64], &[Vec<usize>; 3]) {
        (&self.ca, &self.cb, &self.z_kinds)
    }
    pub fn auxiliary_drive_k(&self, port: usize) -> usize {
        let gap = (self.request.exterior.source_to_cpml_gap_m / self.request.grid.dz * 0.4)
            .floor()
            .max(3.) as usize;
        if port == 0 {
            self.source_k[port] + gap
        } else {
            self.source_k[port] - gap
        }
    }
    pub fn estimated_bytes(r: &Request) -> Result<u64, String> {
        let g = &r.grid;
        let n =
            g.nx.checked_mul(g.ny)
                .and_then(|v| v.checked_mul(g.nz))
                .ok_or("grid overflow")? as u64;
        let nxy = (g.nx * g.ny) as u64;
        let nf = r.frequencies_hz.len() as u64;
        // Six fields, four CPML histories, material arrays, plane and screen DFTs,
        // plus conservative output/allocator allowance. No full-volume histories.
        let zloss = (r.geometry.thickness_mm * 1e-3 / g.dz).ceil() as u64 + 3;
        n.checked_mul(80)
            .and_then(|fields| {
                zloss
                    .checked_mul(3)?
                    .checked_add(12)?
                    .checked_mul(16)?
                    .checked_mul(nf)?
                    .checked_add(200)?
                    .checked_mul(nxy)?
                    .checked_add(fields)
            })
            .and_then(|bytes| bytes.checked_add(64 * 1024 * 1024))
            .and_then(|bytes| (r.steps as u64).checked_mul(32)?.checked_add(bytes))
            .ok_or_else(|| "native memory estimate overflow".to_owned())
    }
}

/// Exact auxiliary discrete incident trajectory, independent of the scatterer.
/// E is sampled before the H step; Hy after that H step, at the TFSF sheet.
/// This precomputation is a source waveform, never a stored scattering answer.
pub fn incident_waveforms(p: &Plan, port: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    incident_waveforms_with_guard(p, port, || Ok(()))
}

pub fn incident_waveforms_bounded(
    p: &Plan,
    port: usize,
    start: Instant,
    out: &Path,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    incident_waveforms_with_guard(p, port, || guard(start, p, out))
}

/// Same air-line operator with once-rounded reciprocal spacing, admitted only
/// through explicit FP64 FAST executor qualification against canonical Direct.
pub fn incident_waveforms_reciprocal_bounded(
    p: &Plan,
    port: usize,
    start: Instant,
    out: &Path,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if port > 1 {
        return Err("incident source port must be P1 or P2".into());
    }
    let r = &p.request;
    let g = &r.grid;
    let nz = g.nz;
    let inv_dz = g.dz.recip();
    let h_scale = r.dt_s / MU0;
    let e_scale = r.dt_s / EPS0;
    let mut e = vec![0.; nz];
    let mut h = vec![0.; nz];
    let mut he = vec![0.; nz];
    let mut hh = vec![0.; nz];
    let mut source_e = Vec::new();
    let mut source_h = Vec::new();
    source_e
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("source allocation refused: {e}"))?;
    source_h
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("source allocation refused: {e}"))?;
    let b = p.source_k[port];
    let hk = if port == 0 { b } else { b - 1 };
    let drive_k = p.auxiliary_drive_k(port);
    for step in 0..r.steps {
        if step % 256 == 0 {
            guard(start, p, out)?;
        }
        source_e.push(e[b]);
        for k in 0..nz {
            let d = p.ph[k].apply(
                (if k + 1 < nz { e[k + 1] } else { 0. } - e[k]) * inv_dz,
                &mut hh[k],
            );
            h[k] -= h_scale * d;
        }
        source_h.push(h[hk]);
        for k in 1..nz {
            let d = p.pe[k].apply((h[k] - h[k - 1]) * inv_dz, &mut he[k]);
            e[k] -= e_scale * d;
        }
        let t = (step + 1) as f64 * r.dt_s;
        e[drive_k] += source_drive(r, t);
    }
    guard(start, p, out)?;
    Ok((source_e, source_h))
}

/// FP32 Direct auxiliary line, with coefficients rounded once exactly as the
/// declared FP32 device operator. Time and the analytic drive remain binary64.
pub fn incident_waveforms_f32_bounded(
    p: &Plan,
    port: usize,
    start: Instant,
    out: &Path,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if port > 1 {
        return Err("incident source port must be P1 or P2".into());
    }
    let r = &p.request;
    let g = &r.grid;
    let nz = g.nz;
    let h_scale = (r.dt_s / MU0) as f32;
    let e_scale = (r.dt_s / EPS0) as f32;
    let dz = g.dz as f32;
    let mut e = vec![0_f32; nz];
    let mut h = vec![0_f32; nz];
    let mut he = vec![0_f32; nz];
    let mut hh = vec![0_f32; nz];
    let mut source_e = Vec::new();
    let mut source_h = Vec::new();
    source_e
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("FP32 source allocation refused: {e}"))?;
    source_h
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("FP32 source allocation refused: {e}"))?;
    let apply = |profile: Profile, d: f32, history: &mut f32| {
        *history = profile.b as f32 * *history + profile.c as f32 * d;
        profile.inv_kappa as f32 * d + *history
    };
    let b = p.source_k[port];
    let hk = if port == 0 { b } else { b - 1 };
    let drive_k = p.auxiliary_drive_k(port);
    for step in 0..r.steps {
        if step % 256 == 0 {
            guard(start, p, out)?;
        }
        source_e.push(e[b]);
        for k in 0..nz {
            let d = apply(
                p.ph[k],
                (if k + 1 < nz { e[k + 1] } else { 0. } - e[k]) / dz,
                &mut hh[k],
            );
            h[k] -= h_scale * d;
        }
        source_h.push(h[hk]);
        for k in 1..nz {
            let d = apply(p.pe[k], (h[k] - h[k - 1]) / dz, &mut he[k]);
            e[k] -= e_scale * d;
        }
        let t = (step + 1) as f64 * r.dt_s;
        e[drive_k] += source_drive(r, t) as f32;
    }
    guard(start, p, out)?;
    Ok((source_e, source_h))
}

fn incident_waveforms_with_guard(
    p: &Plan,
    port: usize,
    mut guard: impl FnMut() -> Result<(), String>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if port > 1 {
        return Err("incident source port must be P1 or P2".into());
    }
    let r = &p.request;
    let g = &r.grid;
    let nz = g.nz;
    let dt = r.dt_s;
    let mut e = vec![0.; nz];
    let mut h = vec![0.; nz];
    let mut he = vec![0.; nz];
    let mut hh = vec![0.; nz];
    let mut source_e = Vec::new();
    let mut source_h = Vec::new();
    source_e
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("source waveform allocation refused: {e}"))?;
    source_h
        .try_reserve_exact(r.steps)
        .map_err(|e| format!("source waveform allocation refused: {e}"))?;
    let b = p.source_k[port];
    let hk = if port == 0 { b } else { b - 1 };
    let drive_k = p.auxiliary_drive_k(port);
    for step in 0..r.steps {
        if step % 256 == 0 {
            guard()?;
        }
        source_e.push(e[b]);
        for k in 0..nz {
            let d = p.ph[k].apply(
                (if k + 1 < nz { e[k + 1] } else { 0. } - e[k]) / g.dz,
                &mut hh[k],
            );
            h[k] -= dt / MU0 * d;
        }
        source_h.push(h[hk]);
        for k in 1..nz {
            let d = p.pe[k].apply((h[k] - h[k - 1]) / g.dz, &mut he[k]);
            e[k] -= dt / EPS0 * d;
        }
        let t = (step + 1) as f64 * dt;
        e[drive_k] += source_drive(r, t);
    }
    guard()?;
    Ok((source_e, source_h))
}

fn z_fill(r: &Request, k: usize, c: usize) -> f64 {
    let g = &r.grid;
    let z = g.z_min + (k as f64 + if c == 2 { 0.5 } else { 0. }) * g.dz;
    let face = r.geometry.thickness_mm * 0.0005;
    ((z + g.dz * 0.5).min(face) - (z - g.dz * 0.5).max(-face)).max(0.) / g.dz
}
fn z_kind(r: &Request, k: usize, c: usize) -> usize {
    let f = z_fill(r, k, c);
    if f < 1e-8 {
        0
    } else if f < 1. - 1e-8 {
        1
    } else {
        2
    }
}

fn magnetic_sweep(
    p: &Plan,
    e: &[Vec<f64>; 3],
    h: &mut [Vec<f64>; 3],
    histories: &mut [Vec<f64>; 2],
) {
    let [hx, hy, hz] = h;
    let [hist_x, hist_y] = histories;
    if p.threads == 1 {
        magnetic_slab(p, e, [hx, hy, hz], [hist_x, hist_y], 0);
        return;
    }
    let g = &p.request.grid;
    let planes = g.nz.div_ceil(p.threads);
    let chunk = planes * g.nx * g.ny;
    std::thread::scope(|scope| {
        for (slab, ((((hx, hy), hz), hist_x), hist_y)) in hx
            .chunks_mut(chunk)
            .zip(hy.chunks_mut(chunk))
            .zip(hz.chunks_mut(chunk))
            .zip(hist_x.chunks_mut(chunk))
            .zip(hist_y.chunks_mut(chunk))
            .enumerate()
        {
            scope.spawn(move || {
                magnetic_slab(p, e, [hx, hy, hz], [hist_x, hist_y], slab * planes);
            });
        }
    });
}

fn magnetic_slab(
    p: &Plan,
    e: &[Vec<f64>; 3],
    fields: [&mut [f64]; 3],
    histories: [&mut [f64]; 2],
    start_k: usize,
) {
    let [hx, hy, hz] = fields;
    let [hist_x, hist_y] = histories;
    let g = &p.request.grid;
    let nx = g.nx;
    let ny = g.ny;
    let nz = g.nz;
    let nxy = nx * ny;
    let dt = p.request.dt_s;
    for k in start_k..start_k + hx.len() / nxy {
        for j in 0..ny {
            let jp = (j + 1) % ny;
            for i in 0..nx {
                let ip = (i + 1) % nx;
                let q = k * nxy + j * nx + i;
                let local = (k - start_k) * nxy + j * nx + i;
                let qx = k * nxy + j * nx + ip;
                let qy = k * nxy + jp * nx + i;
                let qz = q + nxy;
                let dezdy = (e[2][qy] - e[2][q]) / g.dy;
                let deydz = p.ph[k].apply(
                    (if k + 1 < nz { e[1][qz] } else { 0. } - e[1][q]) / g.dz,
                    &mut hist_x[local],
                );
                let dexdz = p.ph[k].apply(
                    (if k + 1 < nz { e[0][qz] } else { 0. } - e[0][q]) / g.dz,
                    &mut hist_y[local],
                );
                let dezdx = (e[2][qx] - e[2][q]) / g.dx;
                hx[local] += dt / MU0 * (deydz - dezdy);
                hy[local] += dt / MU0 * (dezdx - dexdz);
                hz[local] += dt / MU0 * ((e[0][qy] - e[0][q]) / g.dy - (e[1][qx] - e[1][q]) / g.dx);
            }
        }
    }
}

fn electric_sweep(
    p: &Plan,
    h: &[Vec<f64>; 3],
    e: &mut [Vec<f64>; 3],
    histories: &mut [Vec<f64>; 2],
) {
    let [ex, ey, ez] = e;
    let [hist_x, hist_y] = histories;
    if p.threads == 1 {
        electric_slab(p, h, [ex, ey, ez], [hist_x, hist_y], 0);
        return;
    }
    let g = &p.request.grid;
    let planes = g.nz.div_ceil(p.threads);
    let chunk = planes * g.nx * g.ny;
    std::thread::scope(|scope| {
        for (slab, ((((ex, ey), ez), hist_x), hist_y)) in ex
            .chunks_mut(chunk)
            .zip(ey.chunks_mut(chunk))
            .zip(ez.chunks_mut(chunk))
            .zip(hist_x.chunks_mut(chunk))
            .zip(hist_y.chunks_mut(chunk))
            .enumerate()
        {
            scope.spawn(move || {
                electric_slab(p, h, [ex, ey, ez], [hist_x, hist_y], slab * planes);
            });
        }
    });
}

fn electric_slab(
    p: &Plan,
    h: &[Vec<f64>; 3],
    fields: [&mut [f64]; 3],
    histories: [&mut [f64]; 2],
    start_k: usize,
) {
    let [ex, ey, ez] = fields;
    let [hist_x, hist_y] = histories;
    let mut fields = [ex, ey, ez];
    let r = &p.request;
    let g = &r.grid;
    let nx = g.nx;
    let ny = g.ny;
    let nxy = nx * ny;
    for k in start_k..start_k + fields[0].len() / nxy {
        for j in 0..ny {
            let jm = (j + ny - 1) % ny;
            for i in 0..nx {
                let im = (i + nx - 1) % nx;
                let ij = j * nx + i;
                let q = k * nxy + ij;
                let local = (k - start_k) * nxy + ij;
                let qx = k * nxy + j * nx + im;
                let qy = k * nxy + jm * nx + i;
                let qz = q.saturating_sub(nxy);
                let dhydz = p.pe[k].apply((h[1][q] - h[1][qz]) / g.dz, &mut hist_x[local]);
                let dhxdz = p.pe[k].apply((h[0][q] - h[0][qz]) / g.dz, &mut hist_y[local]);
                let curl = [
                    (h[2][q] - h[2][qy]) / g.dy - dhydz,
                    dhxdz - (h[2][q] - h[2][qx]) / g.dx,
                    (h[1][q] - h[1][qx]) / g.dx - (h[0][q] - h[0][qy]) / g.dy,
                ];
                for (c, (field, curl_component)) in fields.iter_mut().zip(curl).enumerate() {
                    if k == 0 && c < 2 {
                        continue;
                    }
                    let kind = p.z_kinds[c][k];
                    let coeff = (c * 3 + kind) * nxy + ij;
                    field[local] = if r.control == ModelKind::SolidPec && kind > 0 {
                        0.
                    } else {
                        p.ca[coeff] * field[local] + p.cb[coeff] * curl_component
                    };
                }
            }
        }
    }
}

pub struct State {
    pub e: [Vec<f64>; 3],
    pub h: [Vec<f64>; 3],
    he: [Vec<f64>; 2],
    hh: [Vec<f64>; 2],
    incident_e: Vec<f64>,
    incident_h: Vec<f64>,
    incident_he: Vec<f64>,
    incident_hh: Vec<f64>,
    pub completed_steps: usize,
    pub peak_field: f64,
    pub late_peak: f64,
}
impl State {
    pub fn new(p: &Plan) -> Self {
        let g = &p.request.grid;
        let n = g.nx * g.ny * g.nz;
        Self {
            e: std::array::from_fn(|_| vec![0.; n]),
            h: std::array::from_fn(|_| vec![0.; n]),
            he: std::array::from_fn(|_| vec![0.; n]),
            hh: std::array::from_fn(|_| vec![0.; n]),
            incident_e: vec![0.; g.nz],
            incident_h: vec![0.; g.nz],
            incident_he: vec![0.; g.nz],
            incident_hh: vec![0.; g.nz],
            completed_steps: 0,
            peak_field: 0.,
            late_peak: 0.,
        }
    }
    pub fn step(&mut self, p: &Plan, column: usize) {
        self.advance(p, column, || Ok(()))
            .expect("unbounded software step has no cancellation callback");
    }
    pub fn step_bounded(
        &mut self,
        p: &Plan,
        column: usize,
        start: Instant,
        out: &Path,
    ) -> Result<(), String> {
        let mut last_marker_check = Instant::now();
        self.advance(p, column, || {
            if start.elapsed().as_secs_f64() > p.request.resources.max_wall_seconds {
                return Err("wall-time resource limit (not convergence)".into());
            }
            if last_marker_check.elapsed().as_secs_f64() > 0.25 {
                if out.join("CANCEL").exists() {
                    return Err("cancelled by owned CANCEL marker".into());
                }
                last_marker_check = Instant::now();
            }
            Ok(())
        })
    }
    fn advance(
        &mut self,
        p: &Plan,
        column: usize,
        mut guard: impl FnMut() -> Result<(), String>,
    ) -> Result<(), String> {
        let r = &p.request;
        let g = &r.grid;
        let nz = g.nz;
        let nxy = g.nx * g.ny;
        let dt = r.dt_s;
        // Each stage joins before its dependent source/field stage begins.
        // Thread slabs own disjoint fields and CPML history; no reduction changes
        // a cell's arithmetic or the E/H clocks.
        guard()?;
        magnetic_sweep(p, &self.e, &mut self.h, &mut self.hh);
        guard()?;
        let port = column / 2;
        let pol = column % 2;
        let b = p.source_k[port];
        let down = port == 0;
        let hk = if down { b } else { b - 1 };
        let s = if down { -1. } else { 1. };
        let hcomp = 1 - pol;
        let polsign = if pol == 0 { 1. } else { -1. };
        let correction = s * polsign * dt / MU0 / g.dz * self.incident_e[b];
        for field in &mut self.h[hcomp][hk * nxy..(hk + 1) * nxy] {
            *field += correction;
        }
        // Same auxiliary Yee dispersion as the complete periodic cell at k_parallel=0.
        for k in 0..nz {
            let d = p.ph[k].apply(
                (if k + 1 < nz {
                    self.incident_e[k + 1]
                } else {
                    0.
                } - self.incident_e[k])
                    / g.dz,
                &mut self.incident_hh[k],
            );
            self.incident_h[k] -= dt / MU0 * d;
        }
        guard()?;
        electric_sweep(p, &self.h, &mut self.e, &mut self.he);
        guard()?;
        let ecorrection = s * polsign * dt / EPS0 / g.dz * (polsign * self.incident_h[hk]);
        // Incident line is X polarized; convert its H sign for global +Y drive.
        for field in &mut self.e[pol][b * nxy..(b + 1) * nxy] {
            *field += ecorrection;
        }
        for k in 1..nz {
            let d = p.pe[k].apply(
                (self.incident_h[k] - self.incident_h[k - 1]) / g.dz,
                &mut self.incident_he[k],
            );
            self.incident_e[k] -= dt / EPS0 * d;
        }
        // Soft line source lies outside the total-field region and inside CPML.
        let drive_k = p.auxiliary_drive_k(port);
        let t = (self.completed_steps + 1) as f64 * dt;
        self.incident_e[drive_k] += source_drive(r, t);
        self.completed_steps += 1;
        guard()?;
        Ok(())
    }
    /// Read-only resident CPML state, ordered electric-X/Y, magnetic-X/Y.
    pub fn cpml_histories(&self) -> [&[f64]; 4] {
        [&self.he[0], &self.he[1], &self.hh[0], &self.hh[1]]
    }
    pub fn check_fields(&mut self, r: &Request) -> Result<f64, String> {
        let mut peak = 0_f64;
        for (electric, magnetic) in self.e.iter().zip(&self.h) {
            for (&e, &h) in electric.iter().zip(magnetic) {
                if !e.is_finite() || !h.is_finite() {
                    return Err("nonfinite field / instability".into());
                }
                peak = peak.max(e.abs()).max(h.abs() * (MU0 / EPS0).sqrt());
            }
        }
        self.peak_field = self.peak_field.max(peak);
        if self.completed_steps > r.steps * 9 / 10 {
            self.late_peak = self.late_peak.max(peak);
        }
        if peak > 1e10 {
            return Err("field growth exceeds stability guard".into());
        }
        Ok(peak)
    }
}

/// Conductive material spectra only, with the same staggered control volumes.
pub struct LossDft {
    values: Vec<Vec<C>>,
}
impl LossDft {
    pub fn new(p: &Plan) -> Self {
        Self {
            values: p
                .request
                .frequencies_hz
                .iter()
                .map(|_| vec![C::new(0., 0.); p.loss_indices.len()])
                .collect(),
        }
    }
    pub fn sample(&mut self, p: &Plan, s: &State) {
        for (fi, &f) in p.request.frequencies_hz.iter().enumerate() {
            let phase = crate::observe::phase(f, s.completed_steps - 1, p.request.dt_s, false);
            let w = C::new(phase.re, phase.im) * p.request.dt_s;
            for (q, &(c, i, _)) in p.loss_indices.iter().enumerate() {
                self.values[fi][q] += s.e[c][i] * w;
            }
        }
    }
    pub fn watts(&self, p: &Plan, fi: usize) -> f64 {
        self.values[fi]
            .iter()
            .zip(&p.loss_indices)
            .map(|(v, (_, _, sigma_dv))| 0.5 * sigma_dv * v.norm_sqr())
            .sum()
    }
}

pub fn guard(start: Instant, p: &Plan, out: &Path) -> Result<(), String> {
    if out.join("CANCEL").exists() {
        return Err("cancelled by owned CANCEL marker".into());
    }
    if start.elapsed().as_secs_f64() > p.request.resources.max_wall_seconds {
        return Err("wall-time resource limit (not convergence)".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpml_recurrence_preserves_zero_and_no_lateral_term() {
        let p = Profile::vacuum();
        let mut h = 0.;
        assert_eq!(p.apply(3., &mut h), 3.);
        assert_eq!(h, 0.);
        let p = Profile {
            inv_kappa: 0.8,
            b: 0.9,
            c: -0.1,
        };
        assert!((p.apply(2., &mut h) - 1.4).abs() < 1e-14);
    }
}
