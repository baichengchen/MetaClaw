//! Analytic Hertzian data on the actual staggered sampling support. No solve.
use metaclaw_harp::{
    near_to_far::{Complex64 as C, HomogeneousMedium, SceneBounds, SurfaceFields, YeeLattice},
    physical::{EPS0, MU0},
    scene_radiation::{self, RadiationRequest},
};
use serde_json::json;
use std::f64::consts::PI;

fn add(a: C, b: C) -> C {
    C {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}
fn scale(a: C, b: f64) -> C {
    C {
        re: a.re * b,
        im: a.im * b,
    }
}
fn mul(a: C, b: C) -> C {
    C {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}

// SI peak fields of a unit current element oriented along z; includes the
// 1/r^3 electrostatic and 1/r^2 induction terms, independently of the transform.
fn hertzian(p: [f64; 3], frequency: f64) -> ([C; 3], [C; 3]) {
    let r = p.iter().map(|x| x * x).sum::<f64>().sqrt();
    let ct = p[2] / r;
    let st = (1. - ct * ct).max(0.).sqrt();
    let phi = p[1].atan2(p[0]);
    let er = [st * phi.cos(), st * phi.sin(), ct];
    let et = [ct * phi.cos(), ct * phi.sin(), -st];
    let ep = [-phi.sin(), phi.cos(), 0.];
    let eta = (MU0 / EPS0).sqrt();
    let k = 2. * PI * frequency * (MU0 * EPS0).sqrt();
    let kr = k * r;
    let phase = C {
        re: kr.cos(),
        im: -kr.sin(),
    };
    let radial = scale(
        mul(
            C {
                re: 1.,
                im: -1. / kr,
            },
            phase,
        ),
        eta * ct / (2. * PI * r * r),
    );
    let theta = scale(
        mul(
            C {
                re: 1. / kr,
                im: 1. - 1. / (kr * kr),
            },
            phase,
        ),
        eta * k * st / (4. * PI * r),
    );
    let magnetic = scale(
        mul(
            C {
                re: 1. / kr,
                im: 1.,
            },
            phase,
        ),
        k * st / (4. * PI * r),
    );
    (
        core::array::from_fn(|a| add(scale(radial, er[a]), scale(theta, et[a]))),
        core::array::from_fn(|a| scale(magnetic, ep[a])),
    )
}

// Reconstruct exactly the sampled physical clock over four complete periods.
// Using the same phase primitive as the device catches a half-step convention
// mismatch without any time-domain field solve or large history allocation.
fn harmonic_projection(value: C, frequency: f64, magnetic: bool) -> C {
    let steps = 400usize;
    let dt = 4. / (frequency * steps as f64);
    let mut sum = C::default();
    for step in 0..steps {
        let t = (step as f64 + if magnetic { 0.5 } else { 1. }) * dt;
        let angle = 2. * PI * frequency * t;
        let sample = value.re * angle.cos() - value.im * angle.sin();
        let phase = metaclaw_harp::observe::phase(frequency, step, dt, magnetic);
        sum = add(sum, scale(phase, sample * 2. / steps as f64));
    }
    sum
}

#[test]
fn staggered_hertzian_deep_near_field() {
    let frequency = 1e9;
    let wavelength = 1. / (frequency * (MU0 * EPS0).sqrt());
    let h = wavelength / 300.;
    let axes: [Vec<f64>; 3] = core::array::from_fn(|_| (-14..=14).map(|i| i as f64 * h).collect());
    let bounds = [-9. * h, 9. * h, -9. * h, 9. * h, -9. * h, 9. * h];
    let source = [-h / 4., h / 4., -h / 4., h / 4., -h / 4., h / 4.];
    let scene = SceneBounds {
        geometry: vec![source],
        sources: Some(vec![source]),
        pml_cells: 2,
    };
    let request = RadiationRequest::parse(
        &json!({"box_bounds_m":bounds,"grid_step_deg":5}),
        &[frequency],
    )
    .unwrap();
    let prepared = scene_radiation::prepare(&axes, &scene, &request).unwrap();
    let observer = prepared.observer();
    let widths: [Vec<f64>; 3] =
        core::array::from_fn(|a| axes[a].windows(2).map(|w| w[1] - w[0]).collect());
    let lattice =
        YeeLattice::from_widths(widths.each_ref().map(Vec::as_slice), [-14. * h; 3], 1., 1.)
            .unwrap();
    // Evaluate only sampled support; multiply SI by mass to emulate raw states.
    let mut rows = Vec::new();
    for row in 0..observer.magnetic.len() {
        let magnetic = observer.magnetic[row];
        let field = if magnetic {
            &lattice.magnetic
        } else {
            &lattice.electric
        };
        let mut value = C::default();
        for q in observer.offsets[row]..observer.offsets[row + 1] {
            let index = observer.indices[q];
            let (e, hf) = hertzian(field.coordinates[index], frequency);
            let exact = if magnetic { hf } else { e }[field.components[index] as usize];
            let raw = scale(
                harmonic_projection(exact, frequency, magnetic),
                field.sqrt_mass[index],
            );
            value = add(value, scale(raw, observer.coefficients[q]));
        }
        rows.push(value);
    }
    let staggered = prepared.surface(&rows).unwrap();
    let exact: Vec<_> = prepared
        .huygens
        .points_m()
        .iter()
        .map(|&p| hertzian(p, frequency))
        .collect();
    let colocated = SurfaceFields::new(
        &prepared.huygens,
        exact.iter().map(|v| v.0).collect(),
        exact.iter().map(|v| v.1).collect(),
        HomogeneousMedium::default(),
    )
    .unwrap();
    for (name, surface) in [
        ("exact-midpoint", &colocated),
        ("yee-staggered", &staggered),
    ] {
        let power = surface.outward_power_w();
        let result =
            scene_radiation::summarize(surface, &request, frequency, power, power).unwrap();
        let d = result.header["peak"]["directivity"].as_f64().unwrap();
        let sphere = result.header["far_sphere_power_w"].as_f64().unwrap();
        println!(
            "{name}: D={d:.12} P_box={power:.12e} P_sphere={sphere:.12e} relative={:.12e}",
            sphere / power - 1.
        );
        if name == "yee-staggered" {
            assert!((d - 1.5).abs() <= 2e-3, "staggered directivity {d}");
            assert!(
                (sphere / power - 1.).abs() <= 2e-3,
                "staggered power ratio {}",
                sphere / power
            );
            assert_eq!(result.header["pattern_trustworthy"], true);
            assert_eq!(result.header["power_consistency"]["passed"], true);
            assert!(result.header["pattern_warning"].is_null());
        }
    }
}

#[test]
fn production_asymmetric_scene_matches_independent_yee_sampling() {
    let scene: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/scene_spectral/dipole.json")).unwrap();
    let settings = json!({"duration_ns":0.02,"harp_mode":"direct","radiation":{
        "box_bounds_m":[-0.010,0.011,-0.010,0.011,-0.010,0.010],"grid_step_deg":5
    }});
    let plan = metaclaw_harp::scene::ScenePlan::from_request(&scene, None, &settings).unwrap();
    let forward = plan.prepare_forward(0).unwrap();
    let native = &plan
        .spectral_support()
        .unwrap()
        .radiation
        .as_ref()
        .unwrap()
        .1;
    let request = RadiationRequest::parse(&settings["radiation"], plan.frequencies()).unwrap();
    let reference = scene_radiation::prepare(
        &forward.mesh.axes,
        &SceneBounds::from_scene(&scene).unwrap(),
        &request,
    )
    .unwrap();
    assert_eq!(native.huygens, reference.huygens);
    let lattice = YeeLattice::from_physical(&forward.mesh).unwrap();
    let sample = |observer: metaclaw_harp::physical::PhysicalObserver| {
        (0..observer.magnetic.len())
            .map(|row| {
                let magnetic = observer.magnetic[row];
                let field = if magnetic {
                    &lattice.magnetic
                } else {
                    &lattice.electric
                };
                let mut out = C::default();
                for q in observer.offsets[row]..observer.offsets[row + 1] {
                    let i = observer.indices[q];
                    let p = field.coordinates[i];
                    // The actual fixture is y-oriented and offset by half a cell.
                    let (e, h) = hertzian([p[0] - 0.0005, p[2], p[1] - 0.0005], 1e9);
                    let c = [0, 2, 1][field.components[i] as usize];
                    // Swapping y and z also reverses the axial magnetic vector.
                    let value = if magnetic { scale(h[c], -1.) } else { e[c] };
                    let raw = scale(value, field.sqrt_mass[i]);
                    out = add(out, scale(raw, observer.coefficients[q]));
                }
                out
            })
            .collect::<Vec<_>>()
    };
    let a = sample(native.observer());
    let b = sample(reference.observer());
    assert_eq!(a.len(), b.len());
    let mut errors = [0f64; 2];
    let mut peaks = [0f64; 2];
    let magnetic = native.observer().magnetic;
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        let kind = usize::from(magnetic[i]);
        errors[kind] = errors[kind].max((x.re - y.re).hypot(x.im - y.im));
        peaks[kind] = peaks[kind].max(y.re.hypot(y.im));
    }
    // Normalize E and H independently by their array peaks. A component on a
    // dipole symmetry plane is mathematically zero, so pointwise relative error
    // there is not a meaningful interpolation error measure.
    let relative = [errors[0] / peaks[0], errors[1] / peaks[1]];
    println!(
        "production-versus-reference asymmetric Yee support: E={:.12e}, H={:.12e}",
        relative[0], relative[1]
    );
    assert!(relative.iter().all(|e| *e < 1e-12));

    let power = native.surface(&a).unwrap().outward_power_w();
    let result = native.summarize(&request, 1e9, &a, power, power).unwrap();
    let padding = plan.resource().get("exterior_padding").unwrap();
    assert_eq!(result.header.get("exterior_padding"), Some(padding));
}

#[test]
fn inconsistent_box_flux_is_flagged_without_redefining_directivity() {
    let frequency = 1e9;
    let surface_box =
        metaclaw_harp::near_to_far::rectangular_box([[-0.07, 0.07]; 3], [4; 3], 4).unwrap();
    let fields: Vec<_> = surface_box
        .points_m()
        .iter()
        .map(|&p| hertzian(p, frequency))
        .collect();
    // Deliberately inconsistent Cauchy data tests the result contract, not
    // physical accuracy. An H amplitude mismatch changes net box flux.
    let surface = SurfaceFields::new(
        &surface_box,
        fields.iter().map(|f| f.0).collect(),
        fields.iter().map(|f| f.1.map(|h| scale(h, 0.1))).collect(),
        HomogeneousMedium::default(),
    )
    .unwrap();
    let request = RadiationRequest::parse(&json!({}), &[frequency]).unwrap();
    let accepted = 1e7;
    let result =
        scene_radiation::summarize(&surface, &request, frequency, accepted, 2. * accepted).unwrap();
    let h = &result.header;
    let sphere = h["far_sphere_power_w"].as_f64().unwrap();
    let box_power = h["box_power_w"].as_f64().unwrap();
    assert_eq!(h["radiated_power_w"].as_f64().unwrap(), sphere);
    assert_eq!(
        h["radiation_efficiency"].as_f64().unwrap(),
        sphere / accepted
    );
    assert_eq!(
        h["box_flux_efficiency"].as_f64().unwrap(),
        box_power / accepted
    );
    assert!((sphere / box_power - 1.).abs() > 0.02);
    assert_eq!(h["pattern_trustworthy"], false);
    assert_eq!(h["power_consistency"]["passed"], false);
    assert_eq!(
        h["pattern_warning"],
        "The radiation pattern is not trustworthy because sphere power and box flux differ by more than 2%."
    );
    let grid = scene_radiation::angular_grid(request.step_degrees).unwrap();
    let integral: f64 = result
        .binary
        .as_chunks::<112>()
        .0
        .iter()
        .zip(grid.weights_sr())
        .map(|(row, w)| {
            let directivity = f64::from_le_bytes(row[80..88].try_into().unwrap());
            directivity * w
        })
        .sum();
    println!(
        "inconsistent Cauchy data: sphere/box={:.12}, integral(D)={integral:.12}",
        sphere / box_power
    );
    assert!((integral - 4. * PI).abs() < 1e-10);
    assert!(
        scene_radiation::summarize(&surface, &request, frequency, f64::MIN_POSITIVE, 1.)
            .err()
            .unwrap()
            .contains("finite")
    );
}
