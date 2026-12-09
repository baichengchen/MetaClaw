//! Bounded coupled 3D Yee adjoint control, not the radar-fed open lens objective.
//! Exact discrete-frequency symbol, lossy dielectric, PEC outer wall; no CPML/TFSF.
//! Physical impressed-current and E-intensity normalization both vary with mass.
//! No dense Maxwell matrix: sparse curls and restarted GMRES. <=512 E unknowns,
//! <=16 height variables; no scalability or continuum-accuracy claim.
use super::{
    EPS0, HeightField, Material, PhysicalMesh, Solid, height_derivative::HeightDerivativePlan,
};
use crate::{
    copper_edit::{
        C64,
        harmonic::{HarmonicExecutor, HarmonicMode, gmres, native_curl},
        sparse::{Csr, norm2, vdot},
    },
    tiled_grid::{Field, GlobalYee64},
};
type Result<T> = std::result::Result<T, String>;
pub struct ControlResult {
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub localized_gradient: Option<Vec<f64>>,
    pub forward_residual: f64,
    pub adjoint_residual: Option<f64>,
    pub electric_unknowns: usize,
}
fn solve(apply: &dyn Fn(&[C64]) -> Vec<C64>, rhs: &[C64]) -> Result<(Vec<C64>, f64)> {
    let (x, _) = gmres(
        apply,
        rhs,
        None,
        2e-13,
        0.,
        rhs.len(),
        8,
        &|v| v.to_vec(),
        &mut |_| {},
    );
    let ax = apply(&x);
    let r: Vec<_> = ax.iter().zip(rhs).map(|(a, b)| a - b).collect();
    let residual = norm2(&r) / norm2(rhs);
    if !residual.is_finite() || residual > 1e-10 {
        return Err(format!(
            "unconverged full-wave solve: true residual {residual}"
        ));
    }
    Ok((x, residual))
}
#[allow(clippy::too_many_arguments)]
pub fn solve_height_control(
    axes: [Vec<f64>; 3],
    materials: &[Material],
    boxes: &[Solid],
    heights: &[HeightField],
    frequency_hz: f64,
    dt: f64,
    source: (usize, [u64; 3]),
    probe: (usize, [u64; 3]),
    gradient: bool,
) -> Result<ControlResult> {
    let counts = axes.each_ref().map(|a| a.len().saturating_sub(1) as u64);
    let layout = GlobalYee64::new(counts).map_err(|e| format!("{e:?}"))?;
    let ne = usize::try_from(layout.count(Field::Electric)).map_err(|e| e.to_string())?;
    if ne > 512 || heights.iter().map(|h| h.heights_m.len()).sum::<usize>() > 16 {
        return Err("bounded adjoint control dimension budget".into());
    }
    if !frequency_hz.is_finite() || frequency_hz <= 0. || !dt.is_finite() || dt <= 0. {
        return Err("invalid frequency/clock".into());
    }
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        materials,
        boxes,
        &[],
        heights,
        true,
    )
    .map_err(|e| format!("{e:?}"))?;
    if dt >= mesh.cfl_limit() {
        return Err("clock exceeds material CFL".into());
    }
    let source_index = layout
        .index(Field::Electric, source.0, source.1)
        .ok_or("invalid current edge")? as usize;
    let probe_index = layout
        .index(Field::Electric, probe.0, probe.1)
        .ok_or("invalid probe edge")? as usize;
    let vacuum_ie = |i| {
        let b = mesh.control(i, false);
        1. / (EPS0 * (b[1] - b[0]) * (b[3] - b[2]) * (b[5] - b[4])).sqrt()
    };
    let si = vacuum_ie(source_index);
    let pi = vacuum_ie(probe_index);
    let omega = std::f64::consts::TAU * frequency_hz;
    let scale = 1. / omega.powi(2);
    let curl = native_curl(&mesh.layout, &mesh.ie, &mesh.sh, &mesh.widths)
        .map_err(|e| format!("{e:?}"))?;
    let executor = HarmonicExecutor::new(
        &curl,
        &mesh.loss,
        Some(dt),
        HarmonicMode::Discrete,
        None,
        &[],
    )
    .map_err(|e| format!("{e:?}"))?;
    let pencil = executor.pencil(omega).map_err(|e| format!("{e:?}"))?;
    let apply = |x: &[C64]| {
        pencil
            .apply(x)
            .into_iter()
            .map(|v| v * scale)
            .collect::<Vec<_>>()
    };
    // Fixed physical impressed current amplitude: the vacuum-reference scaling
    // stays fixed across every geometry solve, while mass^-1/2 is differentiated.
    let mut rhs = vec![C64::new(0., 0.); ne];
    rhs[source_index] = C64::new(0., -mesh.ie[source_index] / si);
    let (x, forward_residual) = solve(&apply, &rhs)?;
    let w = mesh.ie[probe_index] / pi;
    let y = x[probe_index] * w;
    let objective = y.norm_sqr();
    if !gradient {
        return Ok(ControlResult {
            objective,
            gradient: Vec::new(),
            localized_gradient: None,
            forward_residual,
            adjoint_residual: None,
            electric_unknowns: ne,
        });
    }
    // The real metric curl gives complex-symmetric A, but loss makes A non-Hermitian.
    // A^H x = conjugate(A conjugate(x)); never substitute plain transpose.
    let adjoint = |v: &[C64]| {
        apply(&v.iter().map(|z| z.conj()).collect::<Vec<_>>())
            .into_iter()
            .map(|z| z.conj())
            .collect::<Vec<_>>()
    };
    let mut arhs = vec![C64::new(0., 0.); ne];
    arhs[probe_index] = y * w;
    let (lambda, adjoint_residual) = solve(&adjoint, &arhs)?;
    let derivatives = HeightDerivativePlan::new(&axes, materials, boxes, heights)
        .map_err(|e| format!("{e:?}"))?;
    let (wd, cosine) = executor.symbols(omega).map_err(|e| format!("{e:?}"))?;
    let cx = curl.matvec_c(&x);
    let mut gradients = Vec::new();
    let mut localized = Vec::new();
    let mut local_scope = materials.iter().all(|m| m.mu_r == [1.; 3])
        && mesh.loss[source_index] == 0.
        && mesh.loss[probe_index] == 0.
        && (mesh.ie[source_index] / si - 1.).abs() < 1e-14
        && (mesh.ie[probe_index] / pi - 1.).abs() < 1e-14;
    for (fi, h) in heights.iter().enumerate() {
        for pixel in 0..h.heights_m.len() {
            let mut die = vec![0.; ne];
            let mut dl = vec![0.; ne];
            let mut dsh = vec![0.; mesh.sh.len()];
            for i in 0..ne {
                let (c, q) = layout.decode(Field::Electric, i as u64).unwrap();
                let d = derivatives
                    .electric(fi, pixel, c, q)
                    .map_err(|e| format!("height derivative unavailable: {e:?}"))?;
                die[i] = d.ie;
                dl[i] = d.loss;
            }
            for (i, v) in dsh.iter_mut().enumerate() {
                let (c, q) = layout.decode(Field::Magnetic, i as u64).unwrap();
                *v = derivatives
                    .magnetic(fi, pixel, c, q)
                    .map_err(|e| format!("height derivative unavailable: {e:?}"))?
                    .sh;
            }
            local_scope &=
                die[source_index] == 0. && die[probe_index] == 0. && dsh.iter().all(|v| *v == 0.);
            let mut contraction = C64::new(0., 0.);
            for i in 0..ne {
                let de_over_eps = -2. * die[i] / mesh.ie[i];
                let ds_over_eps_eps0 = dl[i] + mesh.loss[i] * de_over_eps;
                let factor = C64::new(wd * wd * de_over_eps, -wd * cosine * ds_over_eps_eps0);
                contraction += lambda[i].conj() * x[i] * factor * scale;
            }
            localized.push(2. * contraction.re);
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut values = Vec::new();
            for (row, &ds) in dsh.iter().enumerate() {
                let (indices, entries) = curl.row(row);
                for (&col, &value) in indices.iter().zip(entries) {
                    rows.push(row);
                    cols.push(col);
                    values.push(value * (ds / mesh.sh[row] + die[col] / mesh.ie[col]));
                }
            }
            let dc = Csr::from_triplets(mesh.sh.len(), ne, &rows, &cols, &values);
            let dcx = dc.matvec_c(&x);
            let first = dc.transpose().matvec_c(&cx);
            let second = curl.transpose().matvec_c(&dcx);
            let dax: Vec<_> = (0..ne)
                .map(|i| (first[i] + second[i] + C64::new(0., wd * cosine * dl[i]) * x[i]) * scale)
                .collect();
            let mut correction: Vec<_> = dax.iter().map(|v| -v).collect();
            correction[source_index] += C64::new(0., -die[source_index] / si);
            let explicit = 2. * (y.conj() * x[probe_index] * (die[probe_index] / pi)).re;
            gradients.push(2. * vdot(&lambda, &correction).re + explicit);
        }
    }
    Ok(ControlResult {
        objective,
        gradient: gradients,
        localized_gradient: if local_scope { Some(localized) } else { None },
        forward_residual,
        adjoint_residual: Some(adjoint_residual),
        electric_unknowns: ne,
    })
}
