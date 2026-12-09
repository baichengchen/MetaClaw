//! Isolated normal-incidence 1D Maxwell/Yee-frequency-domain validation.
//! Does not alter or dispatch the frozen HARP 3D Floquet worker.
use rustfft::num_complex::Complex64 as C;
use serde_json::{json, Value};
use std::{f64::consts::PI, fs, path::Path, time::Instant};
const F: f64 = 60e9;
const C0: f64 = 299792458.;
const ER: f64 = 2.57;
const TD: f64 = 0.015;
fn cis(x: f64) -> C {
    C::new(x.cos(), x.sin())
}
fn transfer(h: f64, eps: f64, td: f64) -> (C, C) {
    let k = 2. * PI * F / C0;
    let n = C::new(eps, eps * td).sqrt();
    let p = (C::new(0., k) * n * h).exp();
    let den = (n + C::new(1., 0.)).powu(2) - (n - C::new(1., 0.)).powu(2) * p * p;
    (
        4. * n * p / den,
        (C::new(1., 0.) - n * n) * (C::new(1., 0.) - p * p) / den,
    )
}
struct Sol {
    t: C,
    r: C,
    abs: f64,
    closure: f64,
    cells: usize,
    dz: f64,
    residual: f64,
}
// Staggered Yee first-order Maxwell equations eliminated to the nodal E system:
// E[j-1] + (-2 + k0^2 epsilon[j] dz^2) E[j] + E[j+1] = 0.
// Boundary q is the exact outgoing root of the exterior discrete dispersion.
fn solve(h: f64, eps: f64, td: f64, m: usize, pad_factor: f64) -> Sol {
    let k = 2. * PI * F / C0;
    let dz = h / m as f64;
    let theta = (1. - (k * dz).powi(2) / 2.).acos();
    let q = cis(theta);
    let air = (pad_factor * C0 / F / dz).ceil() as usize;
    let last = m + 2 * air;
    let count = last + 1;
    let mut a = vec![C::new(1., 0.); count];
    let mut b = vec![C::new(0., 0.); count];
    let mut c = a.clone();
    let mut rhs = vec![C::new(0., 0.); count];
    let mut fill = vec![0.; count];
    for j in 1..last {
        fill[j] = if j == air || j == air + m {
            0.5
        } else if j > air && j < air + m {
            1.
        } else {
            0.
        };
        let e = C::new(1. + (eps - 1.) * fill[j], eps * td * fill[j]);
        b[j] = C::new(-2., 0.) + e * (k * dz).powi(2);
    }
    a[0] = C::new(0., 0.);
    b[0] = -q.conj();
    rhs[0] = q - q.conj();
    a[last] = -q;
    b[last] = C::new(1., 0.);
    c[last] = C::new(0., 0.);
    let original = b.clone();
    let source = rhs.clone();
    for j in 1..count {
        let w = a[j] / b[j - 1];
        let prev = c[j - 1];
        b[j] -= w * prev;
        let d = rhs[j - 1];
        rhs[j] -= w * d;
    }
    let mut e = vec![C::new(0., 0.); count];
    e[last] = rhs[last] / b[last];
    for j in (0..last).rev() {
        e[j] = (rhs[j] - c[j] * e[j + 1]) / b[j];
    }
    let t = e[last] / q.powu((2 * air) as u32);
    let r = (e[0] - C::new(1., 0.)) / q.powu((2 * air) as u32);
    // Independent nonnegative conductivity work, divided by incident discrete flux.
    let abs = k * k * eps * td * dz * dz / theta.sin()
        * e.iter()
            .zip(&fill)
            .map(|(v, f)| v.norm_sqr() * f)
            .sum::<f64>();
    let closure = (r.norm_sqr() + t.norm_sqr() + abs - 1.).abs();
    let mut residual: f64 = 0.;
    for j in 0..count {
        let mut v = original[j] * e[j] - source[j];
        if j > 0 {
            v += a[j] * e[j - 1];
        }
        if j < last {
            v += c[j] * e[j + 1];
        }
        residual = residual.max(v.norm());
    }
    Sol {
        t,
        r,
        abs,
        closure,
        cells: count,
        dz,
        residual,
    }
}
fn pair(c: C) -> Value {
    json!({"re":c.re,"im":c.im})
}
fn main() {
    let dest = std::env::args()
        .nth(1)
        .expect("new output JSON path required");
    assert!(!Path::new(&dest).exists());
    let start = Instant::now();
    let mut records = Vec::new();
    let (mut maxerr, mut maxmesh, mut maxpower, mut maxpad, mut maxres, mut maxabs): (
        f64,
        f64,
        f64,
        f64,
        f64,
        f64,
    ) = (0., 0., 0., 0., 0., 0.);
    let mut maxcells = 0;
    for level in 0..128 {
        let h = 0.0005 + level as f64 / 127. * (C0 / F) / (ER.sqrt() - 1.);
        let base = (h / (C0 / F / ER.sqrt() / 80.)).ceil() as usize;
        let (mut ts, mut rs, mut meshes) = (Vec::new(), Vec::new(), Vec::new());
        let (t, r) = transfer(h, ER, TD);
        for mult in [1, 2, 4] {
            let s = solve(h, ER, TD, base * mult, 1.);
            maxpower = maxpower.max(s.closure);
            maxres = maxres.max(s.residual);
            maxcells = maxcells.max(s.cells);
            ts.push(s.t);
            rs.push(s.r);
            meshes.push(json!({"slabCells":base*mult,"totalNodes":s.cells,"dzMm":s.dz*1e3,"tPhysical":pair(s.t),"rPhysical":pair(s.r),"powerTransmission":s.t.norm_sqr(),"powerReflection":s.r.norm_sqr(),"volumeAbsorption":s.abs,"powerClosureError":s.closure,"linearResidual":s.residual}));
            if mult == 4 {
                maxabs = maxabs.max((s.abs - (1. - t.norm_sqr() - r.norm_sqr())).abs());
            }
        }
        let err = (ts[2] - t).norm().max((rs[2] - r).norm());
        let mesh = (ts[2] - ts[1]).norm().max((rs[2] - rs[1]).norm());
        maxerr = maxerr.max(err);
        maxmesh = maxmesh.max(mesh);
        let padded = solve(h, ER, TD, base * 4, 2.);
        let padding = (padded.t - ts[2]).norm().max((padded.r - rs[2]).norm());
        maxpad = maxpad.max(padding);
        records.push(json!({"heightIndex":level,"heightMm":h*1e3,"analyticPhysicalT":pair(t),"analyticPhysicalR":pair(r),"nativeExtraPathTransmission":pair(ts[2]*cis(-2.*PI*F/C0*h)),"analyticExtraPathTransmission":pair(t*cis(-2.*PI*F/C0*h)),"finestComplexError":err,"lastMeshComplexChange":mesh,"airPaddingComplexChange":padding,"meshes":meshes}));
    }
    let vacuum = solve(0.004, 1., 0., 160, 1.);
    let vacuum_error = (vacuum.t.norm_sqr() - 1.).abs().max(vacuum.r.norm());
    let lossless = solve(0.004, ER, 0., 320, 1.);
    let passed = maxerr < 0.002
        && maxmesh < 0.002
        && maxpower < 1e-8
        && maxpad < 1e-8
        && maxres < 1e-10
        && maxabs < 0.002
        && vacuum_error < 1e-8
        && lossless.closure < 1e-8;
    let result = json!({"schema":"metaclaw.pla-slab-maxwell-check/1","backend":"rust-harp-pla-slab-1d-fdfd-experimental","status":if passed{"passed_representative_slab_checks"}else{"failed_representative_slab_checks"},"passed":passed,"frequencyGHz":60.,"epsilonR":ER,"lossTangent":TD,"heightLevels":128,"method":"Native Rust 1D normal-incidence Yee-grid Maxwell frequency-domain solve, complex tridiagonal system","phaseConvention":"exp(-i omega t), outgoing exp(+ikz); tPhysical and rPhysical deembedded to slab faces; extraPathTransmission removes exp(ik0 h)","lossModel":"epsilonComplex=epsilon_r*(1+i*tanDelta), equivalent conductivity omega*epsilon0*epsilon_r*tanDelta at60GHz only; interface control volumes use half material fill","boundary":"Exact outgoing discrete air-wave boundary; no absorbing layer. Air padding doubled with identical material mesh and deembedded reference planes.","mesh":"At least80,160,320 cells per dielectric wavelength; integer slab cell counts doubled at every refinement","checks":{"maxAnalyticComplexError":maxerr,"maxLastMeshComplexChange":maxmesh,"maxVolumePowerClosureError":maxpower,"maxAbsorptionAnalyticError":maxabs,"maxAirPaddingComplexChange":maxpad,"maxLinearResidual":maxres,"vacuumError":vacuum_error,"losslessPowerClosureError":lossless.closure,"frozenThresholds":{"complexAnalytic":0.002,"lastMeshComplex":0.002,"powerClosure":1e-8,"airPadding":1e-8,"linearResidual":1e-10,"absorptionAnalytic":0.002,"vacuumAndLossless":1e-8}},"scope":["All128 actual scalar optimizer thickness choices solved as infinite uniform PLA slabs","Normal-incidence, homogeneous isotropic PLA; one polarization sufficient by symmetry","Independent analytic comparison, mesh refinement, conductivity volume-work power balance and exterior reference-plane check","This validates a local slab response approximation, not stepped-neighbor coupling or million-cell full-wave accuracy","New isolated example is not the production3D HARP worker or HARP acceleration"],"maxGridNodes":maxcells,"nativeSolveCount":128*4+2,"elapsedSeconds":start.elapsed().as_secs_f64(),"records":records});
    fs::write(&dest, serde_json::to_string_pretty(&result).unwrap()).unwrap();
    println!(
        "passed={} complex={} mesh={} power={} padding={} residual={} absorption={} elapsed={}s",
        passed, maxerr, maxmesh, maxpower, maxpad, maxres, maxabs, result["elapsedSeconds"]
    );
    assert!(
        passed,
        "Frozen slab checks failed; output retained as failed"
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vacuum() {
        let s = solve(0.004, 1., 0., 128, 1.);
        assert!(s.r.norm() < 1e-9);
        assert!((s.t.norm_sqr() - 1.).abs() < 1e-9);
    }
    #[test]
    fn lossy_energy() {
        let s = solve(0.004, ER, TD, 256, 1.);
        assert!(s.abs > 0. && s.closure < 1e-8);
    }
    #[test]
    fn fresnel_convergence() {
        let h = 0.004;
        let (t, r) = transfer(h, ER, TD);
        let a = solve(h, ER, TD, 64, 1.);
        let b = solve(h, ER, TD, 128, 1.);
        assert!((b.t - t).norm() < (a.t - t).norm());
        assert!((b.r - r).norm() < (a.r - r).norm());
    }
}
