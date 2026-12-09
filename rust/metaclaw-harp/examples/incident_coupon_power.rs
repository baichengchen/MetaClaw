//! Bounded finite stepped PLA TFSF qualification; not the million-cell radar result.
use metaclaw_harp::{
    incident_direct::{Budget, PlaneSource, TfsfDirect},
    physical::{
        CpmlSettings, EPS0, HeightField, Material, PhysicalMesh, PhysicalObserver, cpml_profiles,
    },
};
use std::{f64::consts::PI, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dx: f64 = args
        .get(1)
        .map_or(Ok(0.00025), |x| x.parse())
        .map_err(|e| format!("{e:?}"))?;
    let clearance: f64 = args
        .get(2)
        .map_or(Ok(0.005), |x| x.parse())
        .map_err(|e| format!("{e:?}"))?;
    let settle: usize = args
        .get(3)
        .map_or(Ok(600), |x| x.parse())
        .map_err(|e| format!("{e:?}"))?;
    if !(0.000125..=0.0005).contains(&dx) || !(0.005..=0.0075).contains(&clearance) || settle > 3000
    {
        return Err("bounded qualification arguments exceeded".into());
    }
    let start = Instant::now();
    let p = 299792458. / 60e9 / 4.;
    let layers = 8;
    let axis = |lo: f64, hi: f64| {
        let a = (lo / dx).floor() as i64 - layers as i64;
        let b = (hi / dx).ceil() as i64 + layers as i64;
        (a..=b).map(|i| i as f64 * dx).collect::<Vec<_>>()
    };
    let axes = [
        axis(-p - clearance, p + clearance),
        axis(-p - clearance, p + clearance),
        axis(-clearance, 0.0025 + clearance),
    ];
    let dims = axes.each_ref().map(|a| a.len() - 1);
    let cells = dims.iter().product::<usize>();
    let material = [Material {
        id: "assumed-PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 2. * PI * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = HeightField {
        id: "stepped-2x2".into(),
        material: 0,
        origin_m: [-p, -p, 0.],
        pitch_m: [p; 2],
        shape: [2, 2],
        heights_m: vec![0.001, 0.0015, 0.002, 0.0025],
    };
    let mesh =
        PhysicalMesh::compile_with_height_fields(axes, &material, &[], &[], &[heights], true)
            .map_err(|e| format!("{e:?}"))?;
    let dt = 0.8 * mesh.cfl_limit();
    let source = PlaneSource {
        frequency_hz: 60e9,
        electric_peak_v_m: 1.,
        phase_origin_z_m: 0.,
        bounds: [
            [-p - clearance + 3. * dx, p + clearance - 3. * dx],
            [-p - clearance + 3. * dx, p + clearance - 3. * dx],
            [-clearance + 3. * dx, 0.0025 + clearance - 3. * dx],
        ],
    };
    let mut run = TfsfDirect::new(
        &mesh,
        dt,
        layers,
        source,
        Budget {
            max_cells: 2_000_000,
            max_steps: 6000,
            max_bytes: 2_100_000_000,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    run.set_threads(4).map_err(|e| format!("{e:?}"))?;
    let mut points = vec![
        [0., 0., -0.001],
        [0., 0., 0.0035],
        [0., 0., 0.005],
        [0.00075, 0., 0.0035],
        [-0.00075, 0., 0.0035],
        [0., 0.00075, 0.0035],
        [0., -0.00075, 0.0035],
    ];
    let panels: usize = args.get(4).map_or(Ok(16), |x| x.parse())?;
    if !(8..=32).contains(&panels) {
        return Err("flux quadrature budget exceeded".into());
    }
    let lo = [-0.0025, -0.0025, -0.0005];
    let hi = [0.0025, 0.0025, 0.003];
    if !(0..3)
        .all(|q| lo[q] > source.bounds[q][0] + 2. * dx && hi[q] < source.bounds[q][1] - 2. * dx)
    {
        return Err("Flux surface not strictly inside total-field box".into());
    }
    let mut faces = Vec::new();
    for axis in 0..3 {
        let a = (axis + 1) % 3;
        let b = (axis + 2) % 3;
        let da = (hi[a] - lo[a]) / panels as f64;
        let db = (hi[b] - lo[b]) / panels as f64;
        for upper in [false, true] {
            for i in 0..panels {
                for j in 0..panels {
                    let mut pos = lo;
                    pos[axis] = if upper { hi[axis] } else { lo[axis] };
                    pos[a] += (i as f64 + 0.5) * da;
                    pos[b] += (j as f64 + 0.5) * db;
                    points.push(pos);
                    faces.push((axis, if upper { 1. } else { -1. }, da * db));
                }
            }
        }
    }
    let profiles = cpml_profiles(
        &mesh,
        dt,
        [[layers; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    let observer = PhysicalObserver::compile(
        &mesh,
        &points,
        &[0, 1, 2, 3, 4, 5],
        &material,
        &[],
        &[],
        &[],
        &[],
        [[layers; 2]; 3],
        &profiles,
    )
    .map_err(|e| format!("{e:?}"))?;
    if args
        .get(5)
        .is_some_and(|m| m == "baseline" || m == "reprocess_v2")
    {
        use rustfft::num_complex::Complex64 as C;
        let lattice = metaclaw_harp::near_to_far::YeeLattice::from_physical(&mesh)
            .map_err(|e| format!("{e:?}"))?;
        let mut phasors = Vec::new();
        for row in 0..observer.magnetic.len() {
            let magnetic = observer.magnetic[row];
            let field = if magnetic {
                &lattice.magnetic
            } else {
                &lattice.electric
            };
            let component = if magnetic { 1 } else { 0 };
            let amplitude = if magnetic { 1. / 376.730313668 } else { 1. };
            phasors.push(
                (observer.offsets[row]..observer.offsets[row + 1])
                    .map(|j| {
                        let i = observer.indices[j];
                        if field.components[i] == component {
                            C::from_polar(
                                amplitude * field.sqrt_mass[i],
                                -run.numerical_wavenumber_rad_m * field.coordinates[i][2],
                            ) * observer.coefficients[j]
                        } else {
                            C::new(0., 0.)
                        }
                    })
                    .sum::<C>(),
            );
        }
        let mut flux = 0.;
        for (i, &(axis, sign, area)) in faces.iter().enumerate() {
            let j = 6 * (7 + i);
            let a = (axis + 1) % 3;
            let b = (axis + 2) % 3;
            flux +=
                0.5 * (phasors[j + a] * phasors[j + b + 3].conj()
                    - phasors[j + b] * phasors[j + a + 3].conj())
                .re * sign
                    * area;
        }
        if args.get(5).is_some_and(|m| m == "reprocess_v2") {
            use metaclaw_harp::incident_field::{Fields, scattered_interference_power_sample};
            let input = args
                .get(6)
                .ok_or("v2 reprocessing needs retained recording path")?;
            let recording: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(input)?)?;
            if recording["dx_m"].as_f64() != Some(dx)
                || recording["clearance_m"].as_f64() != Some(clearance)
                || recording["power_quadrature_panels"].as_u64() != Some(panels as u64)
                || recording["dt_s"].as_f64() != Some(dt)
                || recording["probe_points_m"] != serde_json::to_value(&points)?
                || recording["phasor_convention"] != "exp(+i omega t)"
            {
                return Err("retained recording does not match exact observer inputs".into());
            }
            let measured = recording["window_b"]
                .as_array()
                .ok_or("missing retained phasors")?;
            if measured.len() != phasors.len() {
                return Err("retained phasor shape mismatch".into());
            }
            let mut values = Vec::new();
            for z in measured {
                let pair = z.as_array().filter(|v| v.len() == 2).ok_or("bad phasor")?;
                values.push(C::new(
                    pair[0].as_f64().ok_or("nonfinite real")?,
                    pair[1].as_f64().ok_or("nonfinite imaginary")?,
                ));
            }
            let mut v2 = 0.;
            let mut raw = 0.;
            for (i, &(axis, sign, area)) in faces.iter().enumerate() {
                let j = 6 * (7 + i);
                let mut normal = [0.; 3];
                normal[axis] = sign;
                let total = Fields {
                    e: std::array::from_fn(|q| values[j + q]),
                    h: std::array::from_fn(|q| values[j + q + 3]),
                };
                let sampled = Fields {
                    e: std::array::from_fn(|q| phasors[j + q]),
                    h: std::array::from_fn(|q| phasors[j + q + 3]),
                };
                let phase = C::from_polar(1., -run.numerical_wavenumber_rad_m * points[7 + i][2]);
                let exact = Fields {
                    e: [phase, C::new(0., 0.), C::new(0., 0.)],
                    h: [C::new(0., 0.), phase / 376.730313668, C::new(0., 0.)],
                };
                v2 += scattered_interference_power_sample(total, sampled, exact, normal, area)?;
                let a = (axis + 1) % 3;
                let b = (axis + 2) % 3;
                raw += 0.5
                    * (total.e[a] * total.h[b].conj() - total.e[b] * total.h[a].conj()).re
                    * sign
                    * area;
            }
            let original = recording["net_outward_flux_w"]
                .as_f64()
                .ok_or("missing original flux")?;
            if (raw - original).abs() > 1e-20 {
                return Err("retained raw flux replay mismatch".into());
            }
            let loss = recording["mean_material_loss_w"]
                .as_f64()
                .ok_or("missing original loss")?;
            let error = (v2 + loss).abs() / loss.max(1e-30);
            println!(
                "{}",
                serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"schema":"metaclaw.harp.passive-flux-observer/2","source_recording":input,"post_frozen_snapshot_change":true,"dx_m":dx,"panels":panels,"original_flux_w":original,"sampled_incident_flux_w":flux,"scattered_plus_interference_flux_w":v2,"unchanged_material_loss_w":loss,"relative_closure_error":error,"closure_gate":0.03,"power_closure_gate_passed":error<=0.03,"overall_physical_qualification_passed":false,"method":"subtract incident at same sampling operator to obtain scattered E/H; add interference with continuous evaluation of frozen dispersion-matched plane; analytic incident closed-surface integral zero; no fitted scale or offset","elapsed_s":start.elapsed().as_secs_f64()})
            );
            return Ok(());
        }
        println!(
            "{}",
            serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"scope":"diagnostic only: exact discrete incident wave sampled through same continuum flux observer; expected continuum closed flux is zero; no correction applied to qualification","dx_m":dx,"panels":panels,"interpolated_incident_closed_flux_w":flux,"elapsed_s":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    if args.get(5).is_some_and(|m| m == "discrete") {
        use metaclaw_harp::{float64::update_e_cell, near_to_far::YeeLattice};
        let lattice = YeeLattice::from_physical(&mesh).map_err(|e| format!("{e:?}"))?;
        let inside = |p: [f64; 3], margin: f64| {
            (0..3).all(|q| p[q] >= lo[q] - margin && p[q] <= hi[q] + margin)
        };
        let mut local = PhysicalObserver {
            offsets: vec![0],
            indices: Vec::new(),
            coefficients: Vec::new(),
            magnetic: Vec::new(),
        };
        for (magnetic, field) in [(false, &lattice.electric), (true, &lattice.magnetic)] {
            for (i, &pos) in field.coordinates.iter().enumerate() {
                if inside(pos, 2. * dx) {
                    local.indices.push(i);
                    local.coefficients.push(1.);
                    local.magnetic.push(magnetic);
                    local.offsets.push(local.indices.len());
                }
            }
        }
        if local.indices.len() > 400000 || mesh.mass.len() + mesh.sh.len() > 8_000_000 {
            return Err("discrete balance diagnostic budget exceeded".into());
        }
        run.advance(settle)?;
        let window = (10. / (60e9 * dt)).ceil() as usize;
        run.advance(window)?;
        let measured = run.observe_harmonic(&local, window)?;
        let mut er = vec![0.; mesh.mass.len()];
        let mut ei = er.clone();
        let mut hr = vec![0.; mesh.sh.len()];
        let mut hi_field = hr.clone();
        for (j, &i) in local.indices.iter().enumerate() {
            let z = measured.phasors[j];
            if local.magnetic[j] {
                hr[i] = z.re;
                hi_field[i] = z.im;
            } else {
                er[i] = z.re;
                ei[i] = z.im;
            }
        }
        let coefficients = run.physical_coefficients();
        let mut curl_power = 0.;
        let mut loss = 0.;
        for (i, &pos) in lattice.electric.coordinates.iter().enumerate() {
            if inside(pos, 0.) {
                let cr = update_e_cell(i, &mesh.layout, &coefficients, &hr, 0., [0.; 2]).value
                    / coefficients.cb[i];
                let ci = update_e_cell(i, &mesh.layout, &coefficients, &hi_field, 0., [0.; 2])
                    .value
                    / coefficients.cb[i];
                curl_power += 0.5 * (er[i] * cr + ei[i] * ci) / (PI * 60e9 * dt).cos();
                loss += 0.5 * mesh.loss[i] * (er[i] * er[i] + ei[i] * ei[i]);
            }
        }
        println!(
            "{}",
            serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"scope":"diagnostic exact discrete harmonic Yee electric energy balance in source-free non-CPML subvolume; not continuum surface-flux validation","dx_m":dx,"native_curl_inward_power_w":curl_power,"harmonic_material_loss_w":loss,"time_average_material_loss_w":measured.mean_material_loss_w,"relative_discrete_balance_error":(curl_power-loss).abs()/loss.max(1e-30),"local_dofs":local.indices.len(),"elapsed_s":start.elapsed().as_secs_f64()})
        );
        return Ok(());
    }
    eprintln!(
        "admitted {cells} cells {dims:?}, dt={dt}, bytes={}, preparation={}s",
        run.admitted_estimate_bytes,
        start.elapsed().as_secs_f64()
    );
    run.advance(settle).map_err(|e| format!("{e:?}"))?;
    let window = (10. / (60e9 * dt)).ceil() as usize;
    let a = run
        .observe_harmonic(&observer, window)
        .map_err(|e| format!("{e:?}"))?;
    let b = run
        .observe_harmonic(&observer, window)
        .map_err(|e| format!("{e:?}"))?;
    let values = |r: &metaclaw_harp::incident_direct::HarmonicObservation| {
        r.phasors.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>()
    };
    let mut flux = 0.;
    for (i, &(axis, sign, area)) in faces.iter().enumerate() {
        let j = 6 * (7 + i);
        let z = |q: usize| {
            let v = b.phasors[j + q];
            rustfft::num_complex::Complex64::new(v.re, v.im)
        };
        let a = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        flux += 0.5 * (z(a) * z(c + 3).conj() - z(c) * z(a + 3).conj()).re * sign * area;
    }
    let loss = b.mean_material_loss_w;
    let closure = (flux + loss).abs() / loss.max(1e-30);
    println!(
        "{}",
        serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"schema":"metaclaw.harp.finite-stepped-power-qualification/1","power_quadrature_panels":panels,"enclosing_box_m":[lo,hi],"tfsf_bounds_m":source.bounds,"surface_field":"total field: enclosing box strictly inside TFSF with vacuum clearance","magnetic_clock":"native staggered H at (n-0.5)dt fitted with its own phasor clock","quadrature_ladder":[16,24,32],"net_outward_flux_w":flux,"mean_material_loss_w":loss,"relative_absorption_balance_error":closure,"incident_power_through_box_lower_face_w":0.005*0.005/(2.*376.730313668),"power_gate":0.03,"power_gate_passed":loss>=0.&&closure<=0.03,"scope":"finite 2x2 coupled Yee plane-wave qualification, not radar or full array", "dx_m":dx,"clearance_m":clearance,"dims":dims,"cells":cells,"dt_s":dt,"cpml_layers":layers,"settle_steps":settle,"window_steps":window,"numeric_wavenumber":run.numerical_wavenumber_rad_m,"elapsed_s":start.elapsed().as_secs_f64(),"phasor_convention":"exp(+i omega t)","probe_points_m":points,"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"window_a":values(&a),"window_b":values(&b),"fit_residual_b":b.relative_fit_residual,"source":"discrete dispersion-matched +z Ex=1 V/m plane; not measured radar","geometry":"2x2 quarter-wavelength tiles; heights 1,1.5,2,2.5mm; epsilon_r2.57 tan_delta0.015"})
    );
    Ok(())
}
