//! Discrete plane-mask TFSF source preparation on the native Yee operator.
//!
//! A source is the commutator `M C - C M` of the total-field mask and the
//! unmodified discrete curl. The input phasors are energy-coordinate samples
//! of one admitted mode with convention `exp(+i omega t)`. This compiler does
//! not manufacture or certify an eigenmode: the cross-section compiler owns
//! that evidence. It introduces no internal absorbing boundary.
use crate::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    physical::PhysicalMesh,
};
use nalgebra::Complex;
use std::collections::BTreeMap;

pub type C = Complex<f64>;
pub type Result<T> = std::result::Result<T, String>;

/// Immutable sparse source, reusable across repeated fresh trajectories.
/// Apply `correction_h` after H at `n dt`, then `correction_e` after E at
/// `(n+1/2)dt`; take the real part after multiplying by `exp(+i omega t)`.
#[derive(Clone, Debug)]
pub struct PreparedTfsf {
    pub correction_e: Vec<(usize, C)>,
    pub correction_h: Vec<(usize, C)>,
    pub initial_e: Vec<f64>,
    pub initial_h: Vec<f64>,
    pub mask_e: Vec<bool>,
    pub mask_h: Vec<bool>,
    pub frequency_hz: f64,
    pub dt_s: f64,
    pub normal_axis: usize,
    pub plane_node: usize,
    pub direction: i8,
    /// Inclusive node interval checked for material, PEC and cell-width
    /// continuation: outward to the domain face, plus two inward cells.
    pub checked_nodes: [usize; 2],
}

impl PreparedTfsf {
    /// Source-only arithmetic cost. The CUDA sparse kernel reads an index,
    /// a complex increment, and one field value, then writes that field value.
    /// Its shared two-word phase is cached; this excludes CUDA launch overhead.
    pub fn nominal_bytes_per_step(&self, field_bytes: usize) -> Result<usize> {
        if !matches!(field_bytes, 4 | 8) {
            return Err("TFSF field precision must be four or eight bytes.".into());
        }
        (self.correction_e.len() + self.correction_h.len())
            .checked_mul(24 + 2 * field_bytes)
            .ok_or_else(|| "TFSF source byte count overflows.".into())
    }
    pub fn nominal_flops_per_step(&self) -> usize {
        4 * (self.correction_e.len() + self.correction_h.len())
    }
}

fn close(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-12 * a.abs().max(b.abs())
}

fn volume(mesh: &PhysicalMesh, index: usize, magnetic: bool) -> f64 {
    let b = mesh.control(index, magnetic);
    (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])
}

// Twice the longitudinal grid coordinate: nodes even, cell centres odd.
fn longitudinal(mesh: &PhysicalMesh, index: usize, magnetic: bool, axis: usize) -> usize {
    let (c, q) = mesh.layout.decode(index, !magnetic);
    if magnetic {
        2 * q[axis] + usize::from(c != axis)
    } else if c == axis {
        2 * q[axis] + 1
    } else {
        2 * (q[axis] + 1)
    }
}

fn admit_continuation(
    mesh: &PhysicalMesh,
    axis: usize,
    plane: usize,
    direction: i8,
    layers: [[usize; 2]; 3],
    inward_node: Option<usize>,
) -> Result<[usize; 2]> {
    mesh.layout
        .validate()
        .map_err(|_| "TFSF requires a valid native Yee layout.".to_owned())?;
    if axis >= 3 || !matches!(direction, -1 | 1) {
        return Err("TFSF requires an axis and a direction of minus or plus one.".into());
    }
    let counts: [usize; 3] = std::array::from_fn(|a| mesh.layout.v[a] as usize);
    if (0..3).any(|a| {
        mesh.axes[a].len() != counts[a] + 1
            || mesh.axes[a].iter().any(|x| !x.is_finite())
            || mesh.axes[a].windows(2).any(|x| x[0] >= x[1])
            || layers[a][0] + layers[a][1] >= counts[a]
    }) {
        return Err("TFSF mesh axes or CPML layer counts are invalid.".into());
    }
    if (0..3).any(|a| a != axis && layers[a] != [0, 0]) {
        return Err("Wave-port TFSF requires zero transverse CPML layers.".into());
    }
    let n = counts[axis];
    if plane < layers[axis][0] + 2 || plane + layers[axis][1] + 2 > n {
        return Err("Wave-port plane requires two interior cells clear of both absorbers.".into());
    }
    let side = usize::from(direction < 0);
    if layers[axis][side] == 0 {
        return Err("Wave-port outward continuation requires a declared CPML absorber.".into());
    }
    let inward = inward_node.unwrap_or(if direction > 0 { plane + 2 } else { plane - 2 });
    if inward > n || (direction > 0 && inward < plane) || (direction < 0 && inward > plane) {
        return Err("Wave-port reference plane must lie in its declared inward direction.".into());
    }
    let span = if direction > 0 {
        [0, (plane + 2).max(inward)]
    } else {
        [(plane - 2).min(inward), n]
    };
    let dx = mesh.axes[axis][span[0] + 1] - mesh.axes[axis][span[0]];
    if mesh.axes[axis][span[0]..=span[1]]
        .windows(2)
        .any(|p| !close(p[1] - p[0], dx))
    {
        return Err(
            "Wave-port continuation requires uniform normal cell widths through CPML.".into(),
        );
    }
    let ne = mesh.layout.count(true);
    let nh = mesh.layout.count(false);
    if mesh.mass.len() != ne
        || mesh.ie.len() != ne
        || mesh.loss.len() != ne
        || mesh.copper_loss.len() != ne
        || mesh.dielectric_loss.len() != ne
        || mesh.pec.len() != ne
        || mesh.sh.len() != nh
        || mesh.h_excluded.len() != nh
    {
        return Err("TFSF physical coefficient arrays do not match the native layout.".into());
    }
    let transverse: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
    let mut electric = BTreeMap::<(usize, usize, usize), (f64, u8)>::new();
    for i in 0..ne {
        let longitudinal = longitudinal(mesh, i, false, axis);
        if longitudinal < 2 * span[0] || longitudinal > 2 * span[1] {
            continue;
        }
        if mesh.loss[i] != 0. || mesh.copper_loss[i] != 0. || mesh.dielectric_loss[i] != 0. {
            return Err(
                "Wave-port TFSF currently requires lossless material through its continuation."
                    .into(),
            );
        }
        let (c, q) = mesh.layout.decode(i, true);
        let epsilon = mesh.mass[i] / volume(mesh, i, false);
        if !epsilon.is_finite()
            || epsilon <= 0.
            || mesh.pec[i] > 1
            || !close(mesh.ie[i], 1. / mesh.mass[i].sqrt())
        {
            return Err("Wave-port electric material or energy metric is invalid.".into());
        }
        let key = (c, q[transverse[0]], q[transverse[1]]);
        if let Some(&(previous, pec)) = electric.get(&key) {
            if !close(epsilon, previous) || mesh.pec[i] != pec {
                return Err("Wave-port conductor or dielectric cross-section ends before the absorber terminates it.".into());
            }
        } else {
            electric.insert(key, (epsilon, mesh.pec[i]));
        }
    }
    let mut magnetic = BTreeMap::<(usize, usize, usize), (f64, u8)>::new();
    for i in 0..nh {
        let longitudinal = longitudinal(mesh, i, true, axis);
        if longitudinal < 2 * span[0] || longitudinal > 2 * span[1] {
            continue;
        }
        let (c, q) = mesh.layout.decode(i, false);
        let mu = volume(mesh, i, true) / mesh.sh[i].powi(2);
        if !mu.is_finite() || mu <= 0. || mesh.h_excluded[i] > 1 {
            return Err("Wave-port magnetic material or energy metric is invalid.".into());
        }
        let key = (c, q[transverse[0]], q[transverse[1]]);
        if let Some(&(previous, excluded)) = magnetic.get(&key) {
            if !close(mu, previous) || mesh.h_excluded[i] != excluded {
                return Err(
                    "Wave-port magnetic cross-section is not uniform through the absorber.".into(),
                );
            }
        } else {
            magnetic.insert(key, (mu, mesh.h_excluded[i]));
        }
    }
    Ok(span)
}

/// Admit a uniform de-embedding section to an exact inward mesh node.
/// This repeats setup validation only; it performs no solve and changes no
/// source. The caller chooses an enclosing node so the checked span covers the
/// entire requested distance; the phase shift itself may be subcell exact.
pub fn validate_reference_section(
    mesh: &PhysicalMesh,
    normal_axis: usize,
    plane_node: usize,
    direction: i8,
    layers: [[usize; 2]; 3],
    inward_node: usize,
) -> Result<[usize; 2]> {
    admit_continuation(
        mesh,
        normal_axis,
        plane_node,
        direction,
        layers,
        Some(inward_node),
    )
}

/// Compile a plane source from the exact native energy-coordinate eigenfields.
///
/// `direction` points into the total-field region. Incident E is at integer
/// time and H at half time; both input phasors are referred to time zero at
/// their own spatial coordinates. Conductivity in the continuing section is
/// refused because its CPML/mode termination has not been admitted here.
#[allow(clippy::too_many_arguments)]
pub fn compile_tfsf(
    mesh: &PhysicalMesh,
    dt_s: f64,
    frequency_hz: f64,
    normal_axis: usize,
    plane_node: usize,
    direction: i8,
    incident_e: &[C],
    incident_h: &[C],
    layers: [[usize; 2]; 3],
) -> Result<PreparedTfsf> {
    let span = admit_continuation(mesh, normal_axis, plane_node, direction, layers, None)?;
    if !dt_s.is_finite()
        || dt_s <= 0.
        || dt_s >= mesh.cfl_limit()
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.
        || frequency_hz * dt_s >= 0.5
    {
        return Err(
            "TFSF requires a stable positive timestep and a frequency below Nyquist.".into(),
        );
    }
    let ne = mesh.layout.count(true);
    let nh = mesh.layout.count(false);
    if incident_e.len() != ne
        || incident_h.len() != nh
        || incident_e
            .iter()
            .chain(incident_h)
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(
            "TFSF incident phasors must be finite native electric and magnetic arrays.".into(),
        );
    }
    if incident_e
        .iter()
        .zip(&mesh.pec)
        .any(|(z, &pec)| pec != 0 && *z != C::new(0., 0.))
    {
        return Err("TFSF incident electric field violates a native PEC constraint.".into());
    }
    let mask = |i, magnetic| {
        let p = longitudinal(mesh, i, magnetic, normal_axis);
        if direction > 0 {
            p >= 2 * plane_node
        } else {
            p <= 2 * plane_node
        }
    };
    let mask_e: Vec<bool> = (0..ne).map(|i| mask(i, false)).collect();
    let mask_h: Vec<bool> = (0..nh).map(|i| mask(i, true)).collect();
    let er: Vec<f64> = incident_e.iter().map(|z| z.re).collect();
    let ei: Vec<f64> = incident_e.iter().map(|z| z.im).collect();
    let hr: Vec<f64> = incident_h.iter().map(|z| z.re).collect();
    let hi: Vec<f64> = incident_h.iter().map(|z| z.im).collect();
    let masked = |f: &[f64], m: &[bool]| -> Vec<f64> {
        f.iter()
            .zip(m)
            .map(|(&v, &keep)| if keep { v } else { 0. })
            .collect()
    };
    let mer = masked(&er, &mask_e);
    let mei = masked(&ei, &mask_e);
    let mhr = masked(&hr, &mask_h);
    let mhi = masked(&hi, &mask_h);
    let ca = vec![1.; ne];
    let cb = vec![dt_s; ne];
    // Corrections are supported strictly outside the absorber. Identity
    // profiles let us use the existing curl arithmetic without allocating any
    // convolution histories or importing an absorber into the source.
    let profiles: Vec<f64> = (0..mesh.layout.profile_rows())
        .flat_map(|_| [1., 0., 0.])
        .collect();
    let coefficients = Coefficients {
        widths: &mesh.widths,
        sh: &mesh.sh,
        ie: &mesh.ie,
        ca: &ca,
        cb: &cb,
        profiles: &profiles,
        pec: &mesh.pec,
    };
    coefficients
        .validate(&mesh.layout)
        .map_err(|_| "TFSF native coefficients are invalid.".to_owned())?;
    let mut correction_h = Vec::new();
    let mut correction_e = Vec::new();
    for (i, &keep) in mask_h.iter().enumerate() {
        let m = if keep { 1. } else { 0. };
        let re = m * update_h_cell(i, &mesh.layout, dt_s, &coefficients, &er, 0., [0.; 2]).value
            - update_h_cell(i, &mesh.layout, dt_s, &coefficients, &mer, 0., [0.; 2]).value;
        let im = m * update_h_cell(i, &mesh.layout, dt_s, &coefficients, &ei, 0., [0.; 2]).value
            - update_h_cell(i, &mesh.layout, dt_s, &coefficients, &mei, 0., [0.; 2]).value;
        if re != 0. || im != 0. {
            correction_h.push((i, C::new(re, im)));
        }
    }
    for (i, &keep) in mask_e.iter().enumerate() {
        let m = if keep { 1. } else { 0. };
        let re = m * update_e_cell(i, &mesh.layout, &coefficients, &hr, 0., [0.; 2]).value
            - update_e_cell(i, &mesh.layout, &coefficients, &mhr, 0., [0.; 2]).value;
        let im = m * update_e_cell(i, &mesh.layout, &coefficients, &hi, 0., [0.; 2]).value
            - update_e_cell(i, &mesh.layout, &coefficients, &mhi, 0., [0.; 2]).value;
        if re != 0. || im != 0. {
            correction_e.push((i, C::new(re, im)));
        }
    }
    if correction_e
        .iter()
        .chain(&correction_h)
        .any(|(_, z)| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("TFSF source correction overflows finite arithmetic.".into());
    }
    let phase = C::from_polar(1., -std::f64::consts::PI * frequency_hz * dt_s);
    let initial_h = incident_h
        .iter()
        .zip(&mask_h)
        .map(|(&z, &keep)| if keep { (z * phase).re } else { 0. })
        .collect();
    Ok(PreparedTfsf {
        correction_e,
        correction_h,
        initial_e: mer,
        initial_h,
        mask_e,
        mask_h,
        frequency_hz,
        dt_s,
        normal_axis,
        plane_node,
        direction,
        checked_nodes: span,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> PhysicalMesh {
        PhysicalMesh::compile(
            [
                vec![0., 0.1, 0.2, 0.3],
                vec![0., 0.1, 0.2, 0.3],
                (0..=12).map(|n| n as f64 * 0.1).collect(),
            ],
            &[],
            &[],
            &[],
        )
        .unwrap()
    }
    #[test]
    fn localized_commutator_and_staggered_initial_state() {
        let mesh = fixture();
        let e = vec![C::new(2., 3.); mesh.layout.count(true)];
        let h = vec![C::new(-1., 4.); mesh.layout.count(false)];
        let dt = 1e-11;
        let f = 1e8;
        let p = compile_tfsf(&mesh, dt, f, 2, 4, 1, &e, &h, [[0, 0], [0, 0], [2, 2]]).unwrap();
        assert!(!p.correction_e.is_empty() && !p.correction_h.is_empty());
        assert!(
            p.correction_e
                .iter()
                .all(|&(i, _)| longitudinal(&mesh, i, false, 2) == 8)
        );
        assert!(
            p.correction_h
                .iter()
                .all(|&(i, _)| longitudinal(&mesh, i, true, 2) == 7)
        );
        let hi = mesh.layout.magnetic_index(1, [0, 1, 3]).unwrap();
        let ei = mesh.layout.electric_index(0, [0, 1, 4]).unwrap();
        let scale = dt * mesh.sh[hi] * mesh.ie[ei] / 0.1;
        let dh = p.correction_h.iter().find(|(i, _)| *i == hi).unwrap().1;
        let de = p.correction_e.iter().find(|(i, _)| *i == ei).unwrap().1;
        assert!((dh - scale * e[ei]).norm() < 1e-12);
        assert!((de - scale * h[hi]).norm() < 1e-12);
        let expected = (h[0] * C::from_polar(1., -std::f64::consts::PI * f * dt)).re;
        for i in 0..h.len() {
            assert_eq!(p.initial_h[i], if p.mask_h[i] { expected } else { 0. });
        }
        let q = compile_tfsf(&mesh, dt, f, 2, 8, -1, &e, &h, [[0, 0], [0, 0], [2, 2]]).unwrap();
        assert_eq!(q.checked_nodes, [6, 12]);
        assert!(
            q.correction_e
                .iter()
                .all(|&(i, _)| longitudinal(&mesh, i, false, 2) == 16)
        );
        assert!(
            q.correction_h
                .iter()
                .all(|&(i, _)| longitudinal(&mesh, i, true, 2) == 17)
        );
    }
    #[test]
    fn continuation_refuses_loss_and_ended_conductor() {
        let mut mesh = fixture();
        let e = vec![C::new(0., 0.); mesh.layout.count(true)];
        let h = vec![C::new(0., 0.); mesh.layout.count(false)];
        let index = mesh.layout.electric_index(0, [0, 1, 1]).unwrap();
        mesh.pec[index] = 1;
        assert!(
            compile_tfsf(&mesh, 1e-11, 1e8, 2, 4, 1, &e, &h, [[0, 0], [0, 0], [2, 2]])
                .unwrap_err()
                .contains("cross-section ends")
        );
        mesh.pec[index] = 0;
        mesh.loss[index] = 1.;
        assert!(
            compile_tfsf(&mesh, 1e-11, 1e8, 2, 4, 1, &e, &h, [[0, 0], [0, 0], [2, 2]])
                .unwrap_err()
                .contains("lossless")
        );
    }
    #[test]
    fn continuation_refuses_transverse_absorber_and_normal_grading() {
        let mut mesh = fixture();
        let e = vec![C::new(0., 0.); mesh.layout.count(true)];
        let h = vec![C::new(0., 0.); mesh.layout.count(false)];
        assert!(
            compile_tfsf(&mesh, 1e-11, 1e8, 2, 4, 1, &e, &h, [[1, 0], [0, 0], [2, 2]])
                .unwrap_err()
                .contains("transverse CPML")
        );
        mesh.axes[2][1] += 0.001;
        assert!(
            compile_tfsf(&mesh, 1e-11, 1e8, 2, 4, 1, &e, &h, [[0, 0], [0, 0], [2, 2]])
                .unwrap_err()
                .contains("uniform normal cell")
        );
    }
    #[test]
    fn reference_shift_requires_the_whole_uniform_section() {
        let mut mesh = fixture();
        let e = vec![C::new(0., 0.); mesh.layout.count(true)];
        let h = vec![C::new(0., 0.); mesh.layout.count(false)];
        let index = mesh.layout.electric_index(0, [0, 1, 8]).unwrap();
        mesh.pec[index] = 1;
        assert!(
            compile_tfsf(&mesh, 1e-11, 1e8, 2, 4, 1, &e, &h, [[0, 0], [0, 0], [2, 2]]).is_ok()
        );
        // The full-volume phasor cannot violate any physical PEC. Use zero
        // fields so the source boundary itself remains otherwise valid.
        assert!(validate_reference_section(&mesh, 2, 4, 1, [[0, 0], [0, 0], [2, 2]], 6).is_ok());
        assert!(validate_reference_section(&mesh, 2, 4, 1, [[0, 0], [0, 0], [2, 2]], 9).is_err());
    }
}
