//! Million-cell reduced-order PLA optimizer. Not a Maxwell/FDTD solve.
//! Each tile is an independent normal-incidence air/PLA/air slab, followed by
//! scalar free-space propagation. Finite cell extent is retained with sinc.
use rustfft::{num_complex::Complex64 as C, FftPlanner};
use serde_json::{json, Value};
use std::{f64::consts::PI, fs, path::Path, time::Instant};
const N: usize = 1024;
const LAMBDA: f64 = 299792458.0 / 60e9;
const K: f64 = 2.0 * PI / LAMBDA;
const FOCUS: f64 = 3000.0;
const FEED: f64 = 5.0;
const ER: f64 = 2.57;
const LOSS: f64 = 0.015;
const LEVELS: usize = 128;
fn cis(p: f64) -> C {
    C::new(p.cos(), p.sin())
}
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        x.sin() / x
    }
}
fn delta(r: f64, rho2: f64) -> f64 {
    rho2 / ((r * r + rho2).sqrt() + r)
}
fn db(x: f64) -> f64 {
    10.0 * x.max(1e-12).log10()
}
fn slab(h: f64, loss: f64) -> (C, C) {
    let n = C::new(ER, ER * loss).sqrt();
    let p = (C::new(0.0, K) * n * h).exp();
    let den = (n + C::new(1.0, 0.0)).powu(2) - (n - C::new(1.0, 0.0)).powu(2) * p * p;
    let t = 4.0 * n * p / den * cis(-K * h);
    let r = (C::new(1.0, 0.0) - n * n) * (C::new(1.0, 0.0) - p * p) / den;
    (t, r)
}
fn heights() -> Vec<f64> {
    (0..LEVELS)
        .map(|j| 0.0005 + j as f64 / (LEVELS - 1) as f64 * LAMBDA / (ER.sqrt() - 1.0))
        .collect()
}
struct Design {
    indices: Vec<usize>,
    history: Vec<Value>,
    target: C,
    incident_sum: f64,
    incident_power: f64,
    elapsed: f64,
}
fn optimize(p: f64, focus: f64, ts: &[C], hs: &[f64]) -> Design {
    let start = Instant::now();
    let f = FEED;
    let mut a = Vec::with_capacity(N * N);
    let mut indices = Vec::with_capacity(N * N);
    let mut sum = C::new(0., 0.);
    let mut incident_sum = 0.;
    let mut incident_power = 0.;
    for iy in 0..N {
        let y = (iy as f64 - (N - 1) as f64 / 2.) * p;
        for ix in 0..N {
            let x = (ix as f64 - (N - 1) as f64 / 2.) * p;
            let rho = x * x + y * y;
            let amp = f / (f * f + rho).sqrt();
            let path = delta(f, rho)
                + if focus.is_finite() {
                    delta(focus, rho)
                } else {
                    0.
                };
            let v = cis(K * path) * amp;
            a.push(v);
            incident_sum += amp;
            incident_power += amp * amp;
            let wanted = (-path).rem_euclid(LAMBDA) / (ER.sqrt() - 1.);
            let index =
                ((wanted / (hs[LEVELS - 1] - hs[0])) * (LEVELS - 1) as f64).round() as usize;
            indices.push(index.min(LEVELS - 1));
            sum += v * ts[index.min(LEVELS - 1)];
        }
    }
    let uniform: C = a.iter().map(|v| *v * ts[0]).sum();
    let mut history = vec![
        json!({"iteration":0,"label":"Quantized phase-conjugate initialization","normalizedObjective":sum.norm_sqr()/incident_sum.powi(2),"uniformSlabObjective":uniform.norm_sqr()/incident_sum.powi(2)}),
    ];
    for iteration in 1..=5 {
        let before = sum.norm_sqr();
        let mut changed = 0;
        for i in 0..a.len() {
            let old = indices[i];
            let rest = sum - a[i] * ts[old];
            let q = rest.conj() * a[i];
            let amp2 = a[i].norm_sqr();
            let mut best = old;
            let mut score = 2. * (q * ts[old]).re + amp2 * ts[old].norm_sqr();
            for (j, t) in ts.iter().enumerate() {
                let trial = 2. * (q * *t).re + amp2 * t.norm_sqr();
                if trial > score {
                    score = trial;
                    best = j;
                }
            }
            if best != old {
                sum = rest + a[i] * ts[best];
                indices[i] = best;
                changed += 1;
            }
        }
        // Recompute, so no incremental-sum drift enters retained history.
        sum = a.iter().zip(&indices).map(|(v, j)| *v * ts[*j]).sum();
        assert!(
            sum.norm_sqr() + 1e-10 * before >= before,
            "Coordinate objective decreased"
        );
        history.push(json!({"iteration":iteration,"label":"Coordinate ascent","normalizedObjective":sum.norm_sqr()/incident_sum.powi(2),"changedCells":changed}));
        if changed == 0 {
            break;
        }
    }
    Design {
        indices,
        history,
        target: sum,
        incident_sum,
        incident_power,
        elapsed: start.elapsed().as_secs_f64(),
    }
}
fn profile(des: &Design, ts: &[C], p: f64, at_focus: f64) -> Vec<C> {
    let f = FEED;
    let mut rows = vec![C::new(0., 0.); N];
    for iy in 0..N {
        let y = (iy as f64 - (N - 1) as f64 / 2.) * p;
        for (ix, row) in rows.iter_mut().enumerate() {
            let x = (ix as f64 - (N - 1) as f64 / 2.) * p;
            let rho = x * x + y * y;
            let a = cis(K * delta(f, rho)) * (f / (f * f + rho).sqrt());
            *row += a * ts[des.indices[iy * N + ix]] * cis(K * rho / (2. * at_focus));
        }
    }
    rows
}
fn angular_cut(rows: &[C], p: f64, u: f64) -> C {
    let v: C = rows
        .iter()
        .enumerate()
        .map(|(i, a)| *a * cis(-K * (i as f64 - (N - 1) as f64 / 2.) * p * u))
        .sum();
    v * sinc(K * p * u / 2.)
}
fn cut_at(rows: &[C], p: f64, x: f64, z: f64) -> C {
    let range = z.hypot(x);
    angular_cut(rows, p, x / range) * (z / range)
}
fn exact_field(des: &Design, ts: &[C], p: f64, xo: f64, z: f64, sub: usize) -> C {
    let f = FEED;
    let mut s = C::new(0., 0.);
    for iy in 0..N {
        for ix in 0..N {
            let t = ts[des.indices[iy * N + ix]];
            for sy in 0..sub {
                for sx in 0..sub {
                    let x = (ix as f64 - (N - 1) as f64 / 2. + (sx as f64 + 0.5) / sub as f64
                        - 0.5)
                        * p;
                    let y = (iy as f64 - (N - 1) as f64 / 2. + (sy as f64 + 0.5) / sub as f64
                        - 0.5)
                        * p;
                    let rho = x * x + y * y;
                    let rf = (f * f + rho).sqrt();
                    let rt = (z * z + (x - xo).powi(2) + y * y).sqrt();
                    // Stable relative phases; z/rt is finite-distance Green-function amplitude.
                    s += t
                        * cis(K * (delta(f, rho) + delta(z, (x - xo).powi(2) + y * y)))
                        * (f / rf)
                        * (z / rt);
                }
            }
        }
    }
    s / (sub * sub) as f64
}
fn run_case(id: &str, divisor: f64, out: &Path) -> Value {
    let start = Instant::now();
    let p = LAMBDA / divisor;
    let d = N as f64 * p;
    let hs = heights();
    let ts: Vec<C> = hs.iter().map(|h| slab(*h, LOSS).0).collect();
    let design = optimize(p, FOCUS, &ts, &hs);
    fs::write(
        out.join(format!("{id}-height-indices.u8")),
        design.indices.iter().map(|j| *j as u8).collect::<Vec<_>>(),
    )
    .unwrap();
    let col = optimize(p, f64::INFINITY, &ts, &hs);
    let rows = profile(&design, &ts, p, FOCUS);
    let colrows = profile(&col, &ts, p, FOCUS);
    let refpower = cut_at(&rows, p, 0., FOCUS).norm_sqr();
    let span = 4. * LAMBDA * FOCUS / d;
    let samples:Vec<Value>=(0..401).map(|j|{let x=(j as f64/400.*2.-1.)*span;json!({"xM":x,"relativeIntensityDb":db(cut_at(&rows,p,x,FOCUS).norm_sqr()/refpower),"collimatedRelativeIntensityDb":db(cut_at(&colrows,p,x,FOCUS).norm_sqr()/refpower)})}).collect();
    let mut lo = 0.;
    let mut hi = LAMBDA * FOCUS / d;
    for _ in 0..50 {
        let mid = (lo + hi) / 2.;
        if cut_at(&rows, p, mid, FOCUS).norm_sqr() / refpower > 0.5 {
            lo = mid
        } else {
            hi = mid
        }
    }
    let exact0 = exact_field(&design, &ts, p, 0., FOCUS, 1);
    let exact2 = exact_field(&design, &ts, p, 0., FOCUS, 2);
    let exact4 = exact_field(&design, &ts, p, 0., FOCUS, 4);
    let mut max_fresnel: f64 = 0.;
    for x in [0., lo, 2. * lo] {
        let exact = exact_field(&design, &ts, p, x, FOCUS, 1) * cis(-K * delta(FOCUS, x * x));
        let approx = cut_at(&rows, p, x, FOCUS);
        max_fresnel = max_fresnel.max((exact - approx).norm() / exact0.norm());
    }
    let q12 = (exact2 - exact0).norm() / exact4.norm();
    let q24 = (exact4 - exact2).norm() / exact4.norm();
    let mut axial = Vec::new();
    for z in [
        250., 500., 750., 1000., 1500., 2000., 2500., 3000., 3500., 4000., 5000., 6000., 8000.,
        10000., 15000.,
    ] {
        let row = profile(&design, &ts, p, z);
        let pow = cut_at(&row, p, 0., z).norm_sqr() / refpower;
        axial.push(json!({"zM":z,"relativeIntensityDb":db(pow*(FOCUS/z).powi(2)),"rangeCompensatedDb":db(pow)}));
    }
    let preview: Vec<Vec<f64>> = (0..64)
        .map(|y| {
            (0..64)
                .map(|x| hs[design.indices[(y * 16 + 8) * N + x * 16 + 8]] * 1e3)
                .collect()
        })
        .collect();
    let mut aperture = Vec::with_capacity(N * N);
    let f = FEED;
    let mut transmitted = 0.;
    let mut maxh: f64 = 0.;
    let mut minh: f64 = 1.;
    let mut cell_counts = vec![0usize; LEVELS];
    for iy in 0..N {
        let y = (iy as f64 - (N - 1) as f64 / 2.) * p;
        for ix in 0..N {
            let x = (ix as f64 - (N - 1) as f64 / 2.) * p;
            let rho = x * x + y * y;
            let j = design.indices[iy * N + ix];
            cell_counts[j] += 1;
            minh = minh.min(hs[j]);
            maxh = maxh.max(hs[j]);
            let v = cis(K * delta(f, rho)) * (f / (f * f + rho).sqrt()) * ts[j];
            transmitted += v.norm_sqr();
            aperture.push(v);
        }
    }
    let input_power: f64 = aperture.iter().map(|v| v.norm_sqr()).sum();
    let mut fft = aperture.clone();
    let mut planner = FftPlanner::new();
    let plan = planner.plan_fft_forward(N);
    for row in fft.chunks_mut(N) {
        plan.process(row);
    }
    let mut column = vec![C::new(0., 0.); N];
    for x in 0..N {
        for y in 0..N {
            column[y] = fft[y * N + x];
        }
        plan.process(&mut column);
        for y in 0..N {
            fft[y * N + x] = column[y];
        }
    }
    let parseval = (fft.iter().map(|v| v.norm_sqr()).sum::<f64>() / (N * N) as f64 - input_power)
        .abs()
        / input_power;
    let mut fft_error: f64 = 0.;
    for (kx, ky) in [(0, 0), (1, 0), (2, 3), (N - 1, 2)] {
        let direct: C = aperture
            .iter()
            .enumerate()
            .map(|(i, v)| *v * cis(-2. * PI * (kx * (i % N) + ky * (i / N)) as f64 / N as f64))
            .sum();
        fft_error = fft_error.max((direct - fft[ky * N + kx]).norm() / design.incident_sum);
    }
    let farrows = profile(&design, &ts, p, 1e100);
    let farnorm = cut_at(&farrows, p, 0., 1.).norm_sqr();
    let cut: Vec<Value> = (0..401)
        .map(|j| {
            let u = (j as f64 / 400. * 2. - 1.) * 4. * LAMBDA / d;
            let angle = u.asin().to_degrees();
            json!({"angleDeg":angle,"relativeDb":db(angular_cut(&farrows,p,u).norm_sqr()/farnorm)})
        })
        .collect();
    println!(
        "{} checks: parseval={} fft={} fresnel={} sub12={} sub24={}",
        id, parseval, fft_error, max_fresnel, q12, q24
    );
    assert!(
        parseval < 1e-10 && fft_error < 1e-10 && max_fresnel < 1e-4 && q24 < 0.002,
        "Frozen reduced-model numerical checks failed"
    );
    json!({"id":id,"n":N,"cellCount":N*N,"pitchMm":p*1e3,"apertureM":d,"feedDistanceM":f,"heightMinMm":minh*1e3,"heightMaxMm":maxh*1e3,"transmittedPowerFraction":transmitted/design.incident_power,"targetCoherentEfficiency":design.target.norm_sqr()/design.incident_sum.powi(2),"hpbwDeg":2.*(lo/FOCUS).atan().to_degrees(),"idealUniformFirstNullDeg":(LAMBDA/d).asin().to_degrees(),"farFieldStartM":2.*d*d/LAMBDA,"elapsedSeconds":start.elapsed().as_secs_f64(),"peakWorkingSetEstimateMiB":128,"heightPreviewMm":preview,"cut":cut,
 "focalPlane":{"distanceM":FOCUS,"samples":samples,"fwhmM":lo+hi,"method":"Spherical-reference Fresnel scalar propagation, exact-distance cross-checks; both curves share optimized focus peak normalization"},"axialProfile":axial,
 "collimationComparison":{"targetIntensityRatioDb":db(refpower/cut_at(&colrows,p,0.,FOCUS).norm_sqr()),"edgeFocusPhaseRadians":K*delta(FOCUS,d*d/4.),"cornerFocusPhaseRadians":K*delta(FOCUS,d*d/2.)},
 "optimization":{"method":"Sequential discrete coordinate ascent over all 1,048,576 independent slab heights","objective":"Squared coherent complex field at (0,0,3000m), normalized to ideal lossless phase-conjugate aperture","globalOptimalityProven":false,"levels":LEVELS,"heightStepMm":(hs[1]-hs[0])*1e3,"history":design.history,"elapsedSeconds":design.elapsed,"collimatedOptimizationSeconds":col.elapsed,"initialObjective":design.history[0]["normalizedObjective"],"finalObjective":design.target.norm_sqr()/design.incident_sum.powi(2),"idealObjective":1.,"uniformSlabObjective":design.history[0]["uniformSlabObjective"],"cellCountsByHeight":cell_counts,"heightsMm":hs.iter().map(|x|x*1e3).collect::<Vec<_>>()},
 "checks":{"passed":true,"fftDirectSumRelativeError":fft_error,"fftParsevalRelativeError":parseval,"fresnelExactFieldRelativeError":max_fresnel,"subcell1to2RelativeFieldChange":q12,"subcell2to4RelativeFieldChange":q24,"quadratureTolerance":0.002,"phaseOptimizationMonotone":true,"fullWaveValidated":false},"geometry":{"type":"Stepped contiguous square PLA tiles with independent-slab approximation","plane":"XY","normal":"+Z skyward","feedPositionM":[0.,0.,-f],"focusPositionM":[0.,0.,FOCUS],"heightOrigin":"Equivalent thin screen at z=0; actual relief thickness omitted from propagation geometry"}})
}
fn controls() -> Value {
    let mut lossless: f64 = 0.;
    for h in heights() {
        let (t, r) = slab(h, 0.);
        lossless = lossless.max((t.norm_sqr() + r.norm_sqr() - 1.).abs());
    }
    let (t, r) = slab(0., LOSS);
    assert!((t - C::new(1., 0.)).norm() < 1e-12 && r.norm() < 1e-12 && lossless < 1e-12);
    let n = 128usize;
    let p = LAMBDA / 4.;
    let mut maxerr: f64 = 0.;
    for u in [0., 0.002, 0.01, 0.03] {
        let direct: C = (0..n)
            .map(|j| cis(-K * (j as f64 - (n - 1) as f64 / 2.) * p * u))
            .sum();
        let closed = n as f64 * sinc(n as f64 * K * p * u / 2.) / sinc(K * p * u / 2.);
        maxerr = maxerr.max((direct - C::new(closed, 0.)).norm() / n as f64);
    }
    assert!(maxerr < 1e-12);
    json!({"passed":true,"losslessSlabPowerClosure":lossless,"zeroThicknessVacuumPassed":true,"uniformArrayAnalyticRelativeError":maxerr,"fullWaveValidated":false,"thresholdsFrozenBeforeRun":{"slabPower":1e-12,"uniformArray":1e-12,"fftDirect":1e-10,"parseval":1e-10,"fresnelExact":1e-4,"subcell2to4Field":0.002}})
}
fn main() {
    let path = std::env::args().nth(1).expect("output JSON path required");
    assert!(
        !Path::new(&path).exists(),
        "Refusing to overwrite retained output"
    );
    let checks = controls();
    let start = Instant::now();
    let out = Path::new(&path).parent().unwrap();
    let cases = vec![run_case("quarter", 4., out), run_case("eighth", 8., out)];
    let result = json!({"schema":"metaclaw.skyward-pla/1","model":{"label":"Rust reduced-order, independently optimized PLA transmitarray focused at 3 km","frequencyGHz":60.,"focusDistanceM":FOCUS,"epsilonR":ER,"lossTangent":LOSS,"materialBasis":"Assumed custom PLA from retained MetaClaw 60GHz campaign; not measured for this filament or print","backend":"Native Rust metaclaw-harp skyward_pla example; independent slabs + scalar diffraction, not HARP Maxwell propagation","phasorConvention":"exp(-i omega t), outgoing exp(+i kr)","assumptions":["1024x1024 contiguous square PLA height pixels; 128 manufacturable height choices","Point-source scalar illumination at (0,0,-5m), fixed scalar polarization; normal-incidence air/PLA/air slab per pixel","Normal-incidence slab transfer includes Fresnel reflection, Fabry-Perot phase and dielectric absorption","Each height is independently optimized for coherent intensity at (0,0,3000m)","Finite pixel sinc envelope retained; exact distance and subcell numerical checks reported"],"limitations":["No inter-cell coupling, step-edge scattering, full-vector polarization or oblique-incidence slab physics","Thin equivalent screen: relief height is not included in source/observation path","PLA properties are assumed, isotropic and frequency-local; print anisotropy/tolerance not calibrated","Five coordinate-ascent sweeps are local optimization, not proof of global optimum","Focal profiles are reduced-model predictions, not measured or full-wave qualified","3km lies beyond Fraunhofer distance: broad transverse spot and weak axial localization","No radar antenna impedance, feed pattern, absolute gain, radar range, atmosphere or uniqueness claim"]},"cases":cases,"checks":checks,"totalElapsedSeconds":start.elapsed().as_secs_f64()});
    fs::write(&path, serde_json::to_string_pretty(&result).unwrap()).unwrap();
    println!("Wrote {}", path);
    for c in result["cases"].as_array().unwrap() {
        println!(
            "{}: FWHM {} m, objective {}, elapsed {} s",
            c["id"],
            c["focalPlane"]["fwhmM"],
            c["optimization"]["finalObjective"],
            c["elapsedSeconds"]
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn analytic_controls() {
        assert_eq!(controls()["passed"], true);
    }
    #[test]
    fn stable_path() {
        assert!((delta(3000., 1.) - 1. / 6000.).abs() < 1e-11);
    }
    #[test]
    fn passive_slabs() {
        for h in heights() {
            let (t, r) = slab(h, LOSS);
            assert!(t.norm_sqr() + r.norm_sqr() <= 1. + 1e-12);
        }
    }
}
