//! Streaming port of lens/hemisphere.py and hemisphere_symmetry.py.
//! Same scalar Kirchhoff/local-slab sum, with bounded memory and fresh sums.
use metaclaw_contracts::{ApiError, ErrorCode, hemisphere as contract};
use num_complex::Complex64 as C;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    f64::consts::{PI, TAU},
    time::Instant,
};

type Result<T> = std::result::Result<T, ApiError>;
pub const LIMITATIONS: [&str; 7] = [
    "Scalar Kirchhoff surface correction with a normal-incidence local slab; not a vector Maxwell or native full-wave solve.",
    "One exact-area midpoint per irregular spherical patch does not establish patch quadrature convergence.",
    "The designed shell has an open mounting aperture and a rim wall; the scalar integral models only its inner hemisphere.",
    "Stepped outer-surface normals, lateral walls, seams, multiple scattering, coupling and source back reaction are omitted.",
    "The assumed 60 GHz PLA permittivity and loss are unmeasured; phase-to-thickness and structural properties are unqualified.",
    "Free-space propagation omits 60 GHz atmospheric loss, weather, blockage and multipath.",
    "Sparse axial probes and target-point intensity do not establish an axial 3 km focus or link performance.",
];

#[derive(Clone, Copy, Default)]
struct Sum {
    value: f64,
    correction: f64,
}
impl Sum {
    fn add(&mut self, x: f64) {
        let y = self.value + x;
        self.correction += if self.value.abs() >= x.abs() {
            (self.value - y) + x
        } else {
            (x - y) + self.value
        };
        self.value = y;
    }
    fn get(self) -> f64 {
        self.value + self.correction
    }
}
#[derive(Clone, Copy, Default)]
struct ComplexSum {
    re: Sum,
    im: Sum,
}
impl ComplexSum {
    fn add(&mut self, x: C) {
        self.re.add(x.re);
        self.im.add(x.im);
    }
    fn get(self) -> C {
        C::new(self.re.get(), self.im.get())
    }
}
fn vector(v: &Value) -> [f64; 3] {
    std::array::from_fn(|i| v[i].as_f64().unwrap())
}
fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn outgoing(k: f64, r: f64) -> C {
    C::new(0., -k * r).exp() / r
}
fn complex(values: &[C]) -> Value {
    json!({"real":values.iter().map(|x|x.re).collect::<Vec<_>>(),"imag":values.iter().map(|x|x.im).collect::<Vec<_>>()})
}

/// Air/slab/air transmission relative to the same air path, exp(+jwt).
pub fn slab_transmission(thickness: f64, frequency: f64, epsilon: f64, loss: f64) -> Result<C> {
    if ![thickness, frequency, epsilon, loss]
        .iter()
        .all(|x| x.is_finite())
        || thickness < 0.
        || frequency <= 0.
        || epsilon <= 0.
        || loss < 0.
    {
        return Err(ApiError::invalid("Invalid slab input"));
    }
    let k = TAU * frequency / contract::C0;
    let n = C::new(epsilon, -epsilon * loss).sqrt();
    let r = (n - 1.) / (n + 1.);
    let travel = (C::new(0., -k * thickness) * n).exp();
    let t =
        (1. - r * r) * travel / (1. - r * r * travel * travel) * C::new(0., k * thickness).exp();
    if !t.re.is_finite() || !t.im.is_finite() {
        return Err(ApiError::new(
            ErrorCode::NativeFailure,
            "Nonfinite slab transmission",
        ));
    }
    Ok(t)
}

pub fn candidate(scene: &Value, id: &str, control: &str) -> Result<Value> {
    contract::validate_scene(scene)?;
    let c = json!({"schema":contract::CANDIDATE_SCHEMA,"id":id,"representation":"quantized_hemisphere_shell_height_function","control":control,"coefficients_rad":scene["design"]["coefficients_rad"]});
    validate_candidate(scene, &c)?;
    Ok(c)
}
fn validate_candidate(s: &Value, c: &Value) -> Result<()> {
    let keys = [
        "schema",
        "id",
        "representation",
        "control",
        "coefficients_rad",
    ];
    if !c
        .as_object()
        .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(*k)))
        || c["schema"] != contract::CANDIDATE_SCHEMA
        || c["representation"] != "quantized_hemisphere_shell_height_function"
        || !c["id"]
            .as_str()
            .is_some_and(|s| !s.is_empty() && s.chars().count() <= 200)
        || !["design", "uniform", "bare"].contains(&c["control"].as_str().unwrap_or(""))
    {
        return Err(ApiError::invalid("Invalid hemisphere candidate"));
    }
    contract::validate_coefficients(s, &c["coefficients_rad"])
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub phase: &'static str,
    pub patches_completed: u64,
    pub total_patches: u64,
    pub probe_count: usize,
    pub elapsed_seconds: f64,
}

/// Entire physical sum is performed afresh; ring grouping is only admitted for
/// the same original axisymmetric geometry and guarded quantized thicknesses.
pub fn evaluate(
    scene: &Value,
    candidate: &Value,
    use_symmetry: bool,
    mut cancelled: impl FnMut() -> bool,
    mut progress: impl FnMut(&Progress),
) -> Result<Value> {
    let started = Instant::now();
    contract::validate_scene(scene)?;
    validate_candidate(scene, candidate)?;
    let seconds = scene["optimization"]["max_seconds"].as_f64().unwrap();
    let mut check = || {
        if cancelled() {
            Err(ApiError::new(
                ErrorCode::Cancelled,
                "Hemisphere evaluation cancelled",
            ))
        } else if started.elapsed().as_secs_f64() >= seconds {
            Err(ApiError::new(
                ErrorCode::ResourceUnavailable,
                "Hemisphere wall-time budget exhausted",
            ))
        } else {
            Ok(())
        }
    };
    check()?;
    let mut compiled_scene = scene.clone();
    compiled_scene["design"]["coefficients_rad"] = candidate["coefficients_rad"].clone();
    let shell = contract::Shell::new(&compiled_scene)?;
    let total = shell.rings().summary().patches;
    let source = vector(&scene["source_m"]);
    let center = vector(&scene["center_m"]);
    let target = vector(&scene["target_m"]);
    let offsets = scene["observation"]["offsets_m"].as_array().unwrap();
    let points: Vec<[f64; 3]> = offsets
        .iter()
        .map(|x| {
            let v = vector(x);
            std::array::from_fn(|i| target[i] + v[i])
        })
        .collect();
    let f = scene["frequency_Hz"].as_f64().unwrap();
    let k = TAU * f / contract::C0;
    let er = scene["material"]["epsilon_r"].as_f64().unwrap();
    let loss = scene["material"]["loss_tangent"].as_f64().unwrap();
    let low = scene["realization"]["min_thickness_m"].as_f64().unwrap();
    let step = scene["realization"]["thickness_step_m"].as_f64().unwrap();
    let slope = k * (er.sqrt() - 1.);
    let radius = scene["shell"]["inner_radius_m"].as_f64().unwrap();
    let control = candidate["control"].as_str().unwrap();
    let bare: Vec<C> = points
        .iter()
        .map(|&p| outgoing(k, norm(minus(p, source))))
        .collect();
    let mut fields = vec![ComplexSum::default(); points.len()];
    let mut axial = Vec::new();
    let mut reason = if use_symmetry {
        "geometry or illumination is not axisymmetric"
    } else {
        "disabled for diagnostic"
    };
    let mut symmetry_seconds = 0.;
    let estimate = 4096 * shell.rings().counts.len() + 1024 * 1024;
    if use_symmetry
        && control != "bare"
        && source[..2] == center[..2]
        && target[..2] == center[..2]
        && candidate["coefficients_rad"][3].as_f64() == Some(0.)
    {
        if estimate as u64 > scene["optimization"]["max_memory_mb"].as_u64().unwrap() * 1024 * 1024
        {
            return Err(ApiError::new(
                ErrorCode::ResourceUnavailable,
                "Axial ring workspace exceeds declared memory budget",
            ));
        }
        axial = (0..points.len())
            .filter(|&i| offsets[i][0].as_f64() == Some(0.) && offsets[i][1].as_f64() == Some(0.))
            .collect();
        if control == "design" {
            let tick = Instant::now();
            let scale = 1.
                + k * (norm(center)
                    + norm(source)
                    + norm(target)
                    + radius
                    + norm(minus(target, source)))
                + candidate["coefficients_rad"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap().abs())
                    .sum::<f64>();
            let margin = 1024. * f64::EPSILON * scale;
            for &id in &shell.rings().offsets[..shell.rings().counts.len()] {
                check()?;
                let p = shell.patch(id)?;
                let wrapped = (-p.phase_rad - slope * low).rem_euclid(TAU);
                let units = wrapped / (slope * step);
                if wrapped.min(TAU - wrapped) <= margin
                    || (units - (units.floor() + 0.5)).abs() <= margin / (slope * step)
                {
                    axial.clear();
                    reason = "A design ring is too close to a thickness quantization boundary for stable grouping";
                    break;
                }
            }
            symmetry_seconds += tick.elapsed().as_secs_f64();
        }
        if !axial.is_empty() {
            reason = "exact ring grouping of admitted axial probes";
        }
    }
    let full: Vec<usize> = (0..points.len()).filter(|i| !axial.contains(i)).collect();
    let mut transmitted = Sum::default();
    let mut area = Sum::default();
    let mut evaluated = 0;
    let mut kernel_samples = 0u64;
    let mut evaluated_rings = 0;
    let chunk = scene["solver"]["patch_chunk_size"].as_u64().unwrap();
    let mut last_progress = Instant::now();
    let tick = Instant::now();
    // A scalar term uses no per-patch heap allocation or retained field history.
    let term = |patch: &contract::Patch,
                multiplicity: f64,
                indices: &[usize],
                sums: &mut [ComplexSum]|
     -> Result<(f64, f64)> {
        let thickness = if control == "uniform" {
            low
        } else {
            patch.thickness_m
        };
        let transmission = slab_transmission(thickness, f, er, loss)?;
        let incoming = minus(patch.point_m, source);
        let ri = norm(incoming);
        let ci = dot(incoming, patch.normal) / ri;
        let area = patch.area_m2 * multiplicity;
        let delta = (transmission - 1.) * outgoing(k, ri) * area;
        for &index in indices {
            let outgoing_vector = minus(points[index], patch.point_m);
            let ro = norm(outgoing_vector);
            let co = dot(outgoing_vector, patch.normal) / ro;
            let green = outgoing(k, ro) / (4. * PI);
            sums[index].add(green * (C::new(1. / ri, k) * ci + C::new(1. / ro, k) * co) * delta);
        }
        Ok((transmission.norm_sqr() * area, area))
    };
    if control != "bare" {
        if !axial.is_empty() {
            let t = Instant::now();
            for (ring, &id) in shell.rings().offsets[..shell.rings().counts.len()]
                .iter()
                .enumerate()
            {
                check()?;
                let (tr, ar) = term(
                    &shell.patch(id)?,
                    shell.rings().counts[ring] as f64,
                    &axial,
                    &mut fields,
                )?;
                if full.is_empty() {
                    transmitted.add(tr);
                    area.add(ar);
                }
            }
            evaluated_rings = shell.rings().counts.len();
            kernel_samples += evaluated_rings as u64 * axial.len() as u64;
            symmetry_seconds += t.elapsed().as_secs_f64();
        }
        if !full.is_empty() {
            for id in 0..total {
                if id % chunk == 0 {
                    check()?;
                }
                let (tr, ar) = term(&shell.patch(id)?, 1., &full, &mut fields)?;
                transmitted.add(tr);
                area.add(ar);
                if (id + 1) % chunk == 0 && last_progress.elapsed().as_secs_f64() >= 0.5 {
                    progress(&Progress {
                        phase: "hemisphere_evaluate",
                        patches_completed: id + 1,
                        total_patches: total,
                        probe_count: points.len(),
                        elapsed_seconds: started.elapsed().as_secs_f64(),
                    });
                    last_progress = Instant::now();
                }
            }
            kernel_samples += total * full.len() as u64;
        }
        evaluated = total;
    }
    let kernel_seconds = tick.elapsed().as_secs_f64();
    check()?;
    let field: Vec<C> = bare.iter().zip(fields).map(|(&b, s)| b + s.get()).collect();
    if field.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
        return Err(ApiError::new(
            ErrorCode::NativeFailure,
            "Nonfinite scalar field",
        ));
    }
    let intensity = field[0].norm_sqr();
    let bare_intensity = bare[0].norm_sqr();
    let fraction = if area.get() > 0. {
        transmitted.get() / area.get()
    } else {
        1.
    };
    let mut preview = contract::geometry_preview(&compiled_scene, 17, 32)?;
    if control != "design" {
        for v in preview["thickness_m"].as_array_mut().unwrap() {
            *v = json!(if control == "bare" { 0. } else { low });
        }
    }
    progress(&Progress {
        phase: "hemisphere_evaluate",
        patches_completed: evaluated,
        total_patches: total,
        probe_count: points.len(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
    });
    check()?;
    Ok(
        json!({"schema":contract::RESULT_SCHEMA,"scene":scene,"source_scene":scene,"candidate":candidate,"candidate_id":candidate["id"],"fidelity":"analytical",
        "metrics":{"target_intensity":intensity,"bare_target_intensity":bare_intensity,"target_enhancement_dB":10.*(intensity/bare_intensity).max(1e-300).log10(),"local_slab_transmission_fraction":fraction},
        "observation":{"points_m":points,"bare":complex(&bare),"lens":complex(&field)},
        "evaluation":{"physical_patch_count":total,"evaluated_patch_count":evaluated,"probe_count":points.len(),"surface_rule":"spherical_ring_exact_area_midpoint","full_surface_evaluated":evaluated==total,"full_wave":false,
            "elapsed_seconds":started.elapsed().as_secs_f64(),"kernel_wall_seconds":kernel_seconds,"symmetry_wall_seconds":symmetry_seconds,
            "symmetry":{"axial_probe_indices":axial,"full_patch_probe_indices":if control=="bare" {vec![]}else{full.clone()},"reason":reason,"evaluated_ring_count":evaluated_rings,
                "full_patch_geometry_samples":if control!="bare" && !full.is_empty(){total}else{0},"probe_kernel_samples":kernel_samples,"scope":"Same scalar midpoint surface sum; no Maxwell or continuum qualification"},
            "max_patch_chunk":if control!="bare" && !full.is_empty(){chunk.min(total)}else{0},"complex_dtype":"complex128","summation":"Compensated binary64 real/imaginary sums; same physical terms, different reduction order",
            "baseline_shortcut":if control=="bare" {Some("bare point source; no shell integral")}else{None},"array_workspace_estimate_bytes":estimate,"workspace_estimate_is_measured_memory":false},
        "geometry_preview":preview,"normalization":"Same unit scalar point-source amplitude exp(-ikR)/R for all candidates and controls",
        "provenance":{"model":"hemisphere-kirchhoff-local-slab-v2","implementation":"metaclaw-lens Rust","phasor":"exp(+j omega t), outgoing exp(-j k R)","scientific_validation":false,"calibrated":false,"candidate_binding":"complete scene and compact quantized shell thickness function"},"limitations":LIMITATIONS}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    fn small() -> Value {
        let mut s = contract::default_scene();
        s["shell"]["inner_radius_m"] = json!(0.02);
        s["shell"]["nominal_pitch_m"] = json!(0.002);
        s
    }
    #[test]
    fn fresh_evaluations_bare_control_and_cancel() {
        let s = small();
        let c = candidate(&s, "test", "design").unwrap();
        let first = evaluate(&s, &c, true, || false, |_| {}).unwrap();
        let second = evaluate(&s, &c, true, || false, |_| {}).unwrap();
        assert_eq!(first["observation"], second["observation"]);
        let bare = evaluate(
            &s,
            &candidate(&s, "bare", "bare").unwrap(),
            true,
            || false,
            |_| {},
        )
        .unwrap();
        assert_eq!(bare["observation"]["bare"], bare["observation"]["lens"]);
        assert_eq!(
            evaluate(&s, &c, true, || true, |_| {}).unwrap_err().code,
            ErrorCode::Cancelled
        );
        let mut checks = 0;
        assert_eq!(
            evaluate(
                &s,
                &c,
                false,
                || {
                    checks += 1;
                    checks > 1
                },
                |_| {}
            )
            .unwrap_err()
            .code,
            ErrorCode::Cancelled
        );
    }
    #[test]
    fn grouping_preserves_small_scalar_model() {
        let s = small();
        let c = candidate(&s, "test", "design").unwrap();
        let a = evaluate(&s, &c, true, || false, |_| {}).unwrap();
        let b = evaluate(&s, &c, false, || false, |_| {}).unwrap();
        for part in ["real", "imag"] {
            for (x, y) in a["observation"]["lens"][part]
                .as_array()
                .unwrap()
                .iter()
                .zip(b["observation"]["lens"][part].as_array().unwrap())
            {
                assert!((x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-12);
            }
        }
        assert_eq!(a["evaluation"]["full_wave"], false);
    }
    #[test]
    fn passive_slab_limits_and_invalid_inputs() {
        assert!((slab_transmission(0., 60e9, 2.57, 0.015).unwrap() - 1.).norm() < 1e-15);
        assert!(slab_transmission(0.01, 60e9, 2.57, 0.015).unwrap().norm() < 1.);
        assert!(slab_transmission(0.01, 60e9, 2.57, -0.015).is_err());
    }
}
