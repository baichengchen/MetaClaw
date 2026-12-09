//! GPU-only single broadband sphere comparison, using the production TFSF and Huygens owners.
//! Usage: plane_wave_sphere PTX NEW_OUTPUT_DIRECTORY pec|dielectric DURATION_NS
use metaclaw_cuda::{plane_wave::CudaPlane, plane_wave_scene::incident_spectrum_at};
use metaclaw_harp::{
    physical::{CpmlSettings, PhysicalMesh},
    plane_wave::{Polarization, PulseSpec, Spec},
    plane_wave_reference::{MieSphere, scattered_rcs_m2},
    plane_wave_tfsf::{PreparedTfsf, ScatteringMonitor},
};
use serde_json::{Value, json};
use std::{error::Error, f64::consts::PI, fs, path::Path, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn install_sphere(mesh: &mut PhysicalMesh, radius: f64, dx: f64, pec: bool) -> usize {
    let mut occupied = 0;
    let limit = (radius / dx).ceil() as usize + 2;
    let centre = mesh.layout.v[0] as usize / 2;
    for component in 0..3 {
        for x in centre - limit..=centre + limit {
            for y in centre - limit..=centre + limit {
                for z in centre - limit..=centre + limit {
                    let g = [x, y, z];
                    let i = mesh
                        .layout
                        .electric_index(component, g.map(|j| j as i32))
                        .unwrap();
                    let p = std::array::from_fn::<_, 3, _>(|a| {
                        let x = mesh.axes[a][g[a]];
                        if a == component { x + dx / 2. } else { x }
                    });
                    let inside = |point: [f64; 3]| {
                        point.iter().map(|x| x * x).sum::<f64>() <= radius * radius
                    };
                    if pec {
                        if inside(p) {
                            mesh.pec[i] = 1;
                            occupied += 1;
                        }
                    } else {
                        let distance = p.iter().map(|x| x * x).sum::<f64>().sqrt();
                        let half_diagonal = 3f64.sqrt() * dx / 2.;
                        let fraction = if distance + half_diagonal <= radius {
                            1.
                        } else if distance - half_diagonal >= radius {
                            0.
                        } else {
                            let mut count = 0;
                            for a in 0..6 {
                                for b in 0..6 {
                                    for c in 0..6 {
                                        let q = [a, b, c];
                                        count += usize::from(inside(std::array::from_fn(|d| {
                                            p[d] + dx * ((q[d] as f64 + 0.5) / 6. - 0.5)
                                        })));
                                    }
                                }
                            }
                            count as f64 / 216.
                        };
                        if fraction > 0. {
                            let epsilon = 1. + 3. * fraction;
                            mesh.mass[i] *= epsilon;
                            mesh.ie[i] /= epsilon.sqrt();
                            occupied += 1;
                        }
                    }
                }
            }
        }
    }
    occupied
}

fn run(ptx: &str, kind: &str, duration_ns: f64, cells_per_radius: usize) -> Result<Value> {
    let started = Instant::now();
    let pec = kind == "pec";
    let radius = 0.05;
    let dx = radius / cells_per_radius as f64;
    let scale = |base: usize| (base * cells_per_radius).div_ceil(40);
    let cells = 2 * scale(116);
    let layers = scale(16);
    let incident_half_width = scale(44) as f64 * dx;
    let monitor_half_width = scale(48) as f64 * dx;
    let gib = 1024 * 1024 * 1024;
    let host_budget = if cells_per_radius == 56 { 32 * gib } else { 16 * gib };
    let axes = std::array::from_fn(|_| {
        (0..=cells)
            .map(|n| (n as f64 - cells as f64 / 2.) * dx)
            .collect()
    });
    let mut mesh =
        PhysicalMesh::compile(axes, &[], &[], &[]).map_err(|e| format!("Sphere mesh: {e:?}"))?;
    let occupied = install_sphere(&mut mesh, radius, dx, pec);
    let dt = 0.95 * mesh.cfl_limit();
    let steps = (duration_ns * 1e-9 / dt).ceil() as usize;
    let f1 = 299_792_458. / (2. * PI * radius);
    let frequencies = vec![f1, 2. * f1, 3. * f1];
    let spec = Spec {
        theta_deg: 47.,
        phi_deg: 63.,
        polarization: Polarization::Linear { angle_deg: 23. },
        electric_peak_v_m: 1.,
        pulse: PulseSpec {
            center_frequency_hz: 2. * f1,
            bandwidth_hz: 3.2 * f1,
            delay_s: f64::INFINITY,
            modes: 0,
            period_s: None,
        },
        bounds_m: [[-incident_half_width, incident_half_width]; 3],
        phase_origin_m: [0.; 3],
    };
    let mut p = PreparedTfsf::new_zero(
        &mesh,
        dt,
        [[layers; 2]; 3],
        CpmlSettings {
            reflection: 1e-12,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
        spec,
        host_budget,
        steps,
    )?;
    let k = p.pulse.spec.direction();
    let mode = &p.pulse.modes[p.timing.modes / 2];
    let phase = mode.omega_rad_s * p.timing.delay_s;
    let e = mode
        .electric
        .map(|z| z.re * phase.cos() + z.im * phase.sin());
    let norm = e.iter().map(|v| v * v).sum::<f64>().sqrt();
    let e = e.map(|v| v / norm);
    let h = cross(k, e);
    let hnorm = h.iter().map(|v| v * v).sum::<f64>().sqrt();
    let h = h.map(|v| v / hnorm);
    let mut relative = Vec::new();
    let mut directions = Vec::new();
    for i in 0..=36 {
        let theta = i as f64 * PI / 36.;
        for (plane, basis) in [e, h].into_iter().enumerate() {
            let r: [f64; 3] = std::array::from_fn(|a| k[a] * theta.cos() + basis[a] * theta.sin());
            let xy = r[0].hypot(r[1]);
            directions.push([xy.atan2(r[2]).to_degrees(), r[1].atan2(r[0]).to_degrees()]);
            relative.push((theta, plane as f64));
        }
    }
    let monitor = ScatteringMonitor::new(
        &mesh,
        &p,
        [[layers; 2]; 3],
        [[-monitor_half_width, monitor_half_width]; 3],
        directions,
        1,
    )?;
    drop(mesh);
    p.surface = Some(monitor.support.clone());
    p.frequencies_hz = frequencies.clone();
    let incident = incident_spectrum_at(&p.pulse, &frequencies, steps, [0.; 3], 1.);
    let mut gpu = CudaPlane::new(&p, steps, ptx, 0, 16 * gib)?;
    let preparation_s = started.elapsed().as_secs_f64();
    let outcome = (|| -> Result<Value> {
        gpu.advance(steps, || false)?;
        let dft = gpu.surface_dft()?.ok_or("Missing sphere DFT")?;
        let threshold = if pec { 0.5 } else { 0.7 };
        let mut bands = Vec::new();
        for (i, (&f, inc)) in frequencies.iter().zip(&incident).enumerate() {
            let far = monitor.transform(&dft, &frequencies, i)?;
            let intensity = inc.iter().flat_map(|p| p.iter()).map(|x| x * x).sum();
            let actual = scattered_rcs_m2(&far, intensity)?;
            let mie = if pec {
                MieSphere::pec(radius, f)?
            } else {
                MieSphere::dielectric(radius, f, 4.)?
            };
            let reference = relative
                .iter()
                .map(|&(t, p)| mie.rcs_m2(t.cos(), p))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let floor = reference.iter().copied().fold(0., f64::max) / 10f64.powf(1.5);
            let mut maximum = 0f64;
            let mut monostatic = 0f64;
            let samples=relative.iter().zip(actual.iter().zip(&reference)).map(|(&(t,p),(&x,&r))|{
                let error=10.*(x/r).log10();
                let admitted=r>=floor;
                if admitted {maximum=maximum.max(error.abs());}
                if t==PI && admitted {monostatic=monostatic.max(error.abs());}
                json!({"scattering_angle_deg":t.to_degrees(),"perpendicular_fraction":p,"rcs_m2":x,
                    "reference_m2":r,"error_db":error,"admitted":admitted})
            }).collect::<Vec<_>>();
            bands.push(json!({"ka":i+1,"frequency_hz":f,"max_error_db":maximum,
                "monostatic_max_error_db":monostatic,"threshold_db":threshold,"pass":maximum<=threshold,"samples":samples}));
        }
        let (wall_s, gpu_s) = gpu.timings_s();
        Ok(
            json!({"schema":"metaclaw.harp-plane-wave-sphere/1","status":"completed","kind":kind,
            "cells":([cells;3]),"dx_m":dx,"radius_m":radius,"a_over_dx":radius/dx,"affected_e_rows":occupied,
            "material":if pec {"binary PEC"} else {"6^3 dual-cell permittivity averaging, epsilon_r=4"},
            "dt_s":dt,"steps":steps,"duration_s":steps as f64*dt,"initial_state":"zero","cpml_layers":layers,
            "mode_count":p.timing.modes,"delay_s":p.timing.delay_s,"pulse_period_s":p.timing.period_s,
            "source_rows":[p.electric.indices.len(),p.magnetic.indices.len()],"allocated_bytes":gpu.allocated_bytes(),
            "host_budget_bytes":host_budget,"device_budget_bytes":16 * gib,
            "setup_s":preparation_s,"propagation_gpu_s":gpu_s,"propagation_wall_s":wall_s,"bands":bands}),
        )
    })();
    let closed = gpu.close();
    match (outcome, closed) {
        (Ok(mut v), Ok(())) => {
            v["explicit_close_completed"] = json!(true);
            v["total_s"] = json!(started.elapsed().as_secs_f64());
            Ok(v)
        }
        (Err(e), Ok(())) => Err(e),
        (Ok(_), Err(e)) => Err(e.into()),
        (Err(e), Err(c)) => Err(format!("{e}; cleanup: {c}").into()),
    }
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if !matches!(args.len(), 5 | 6) || !matches!(args[3].as_str(), "pec" | "dielectric") {
        return Err("Usage: plane_wave_sphere PTX NEW_OUTPUT_DIRECTORY pec|dielectric DURATION_NS [56]".into());
    }
    let duration = args[4].parse::<f64>()?;
    if !matches!(
        (args[3].as_str(), duration),
        ("pec", 20. | 30.) | ("dielectric", 50. | 75.)
    ) {
        return Err("Use the prescribed sphere duration".into());
    }
    let cells_per_radius = match args.get(5).map(String::as_str) {
        None => 40,
        Some("56") => 56,
        _ => return Err("The optional sphere refinement requires 56 cells per radius".into()),
    };
    let ptx = fs::read_to_string(&args[1])?;
    let output = Path::new(&args[2]);
    fs::create_dir(output)?;
    let outcome = run(&ptx, &args[3], duration, cells_per_radius);
    let report = match &outcome {
        Ok(v) => v.clone(),
        Err(e) => json!({"status":"failed","error":e.to_string()}),
    };
    fs::write(
        output.join("result.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    outcome.map(|_| ())
}
