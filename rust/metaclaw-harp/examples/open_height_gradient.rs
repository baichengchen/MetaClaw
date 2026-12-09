//! Shifted-mesh open 2x2 PLA derivative control, ideal dipole feed -5m and target +3km.
//! Same physical coupon; distinct from aligned comparison. No optimization/accuracy claim.
use metaclaw_harp::{
    copper_edit::C64,
    incident_direct::{Budget, TfsfDirect},
    incident_field::{Dipole, reciprocal_electric_weights},
    physical::{
        EPS0, HeightField, Material, PhysicalMesh, PhysicalObserver, Solid,
        height_derivative::HeightDerivativePlan,
        open_harmonic::{LinearFieldObjective, OpenHarmonic},
    },
    tiled_grid::{Field, GlobalYee64},
};
use serde_json::json;
pub(crate) fn evaluate(
    heights_m: [f64; 4],
    gradient: bool,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let dx = 0.0005;
    let clearance = 0.005;
    let layers = 8usize;
    let pitch = 299792458. / 60e9 / 4.;
    let shift = 0.137 * dx;
    let axis = |lo: f64, hi: f64| {
        let a = (lo / dx).floor() as i64 - layers as i64;
        let b = (hi / dx).ceil() as i64 + layers as i64;
        (a..=b).map(|i| i as f64 * dx + shift).collect::<Vec<_>>()
    };
    let axes = [
        axis(-pitch - clearance, pitch + clearance),
        axis(-pitch - clearance, pitch + clearance),
        axis(-clearance, 0.0025 + clearance),
    ];
    let layout = GlobalYee64::new(axes.each_ref().map(|a| (a.len() - 1) as u64))
        .map_err(|e| format!("{e:?}"))?;
    let estimate = OpenHarmonic::estimated_total_bytes(
        layout.count(Field::Electric) as usize,
        layout.count(Field::Magnetic) as usize,
        80,
    )?;
    if estimate > 1 << 30 {
        return Err("complete live memory cap".into());
    }
    let materials = [Material {
        id: "assumed-PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "steps".into(),
        material: 0,
        origin_m: [-pitch, -pitch, 0.],
        pitch_m: [pitch; 2],
        shape: [2, 2],
        heights_m: heights_m.to_vec(),
    }];
    let mesh = PhysicalMesh::compile_with_height_fields(
        axes.clone(),
        &materials,
        &[],
        &[],
        &heights,
        true,
    )
    .map_err(|e| format!("{e:?}"))?;
    let dt = 0.8 * mesh.cfl_limit();
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C64::new(1e-15, 0.), C64::new(0., 0.), C64::new(0., 0.)],
        "ideal x electric dipole; not measured radar",
    )?;
    let source_bounds = [
        [-pitch - clearance + 3. * dx, pitch + clearance - 3. * dx],
        [-pitch - clearance + 3. * dx, pitch + clearance - 3. * dx],
        [-clearance + 3. * dx, 0.0025 + clearance - 3. * dx],
    ];
    let run = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        layers,
        &dipole,
        source_bounds,
        Budget {
            max_cells: 2_000_000,
            max_steps: 100,
            max_bytes: 2_100_000_000,
        },
    )?;
    let profiles = run.physical_coefficients().profiles.to_vec();
    let mut fe = vec![C64::new(0., 0.); mesh.ie.len()];
    let mut fh = vec![C64::new(0., 0.); mesh.sh.len()];
    for &(i, z) in run.electric_source_corrections() {
        if mesh.loss[i] != 0. {
            return Err("lossy source collar".into());
        }
        fe[i] = z.conj() / dt;
    }
    for &(i, z) in run.magnetic_source_corrections() {
        fh[i] = z.conj() / dt;
    }
    drop(run);
    let operator = OpenHarmonic::new(&mesh, dt, 60e9, &profiles, 250000, 1 << 30, 80, 100)?;
    let solution = operator.solve(&fe, &fh, 1e-11)?;
    // Fixed closed vacuum cube, midpoint surface quadrature. Quadrature accuracy
    // is not claimed; derivative checks bind the exact same discrete objective.
    let bounds = [[-0.003, 0.003], [-0.003, 0.003], [-0.001, 0.004]];
    let panels = 4;
    let mut points = Vec::new();
    let mut kernels = Vec::new();
    for normal_axis in 0..3 {
        let transverse: Vec<_> = (0..3).filter(|a| *a != normal_axis).collect();
        for side in 0..2 {
            let mut normal = [0.; 3];
            normal[normal_axis] = if side == 0 { -1. } else { 1. };
            for u in 0..panels {
                for v in 0..panels {
                    let mut point = [0.; 3];
                    point[normal_axis] = bounds[normal_axis][side];
                    for (a, i) in [(transverse[0], u), (transverse[1], v)] {
                        point[a] = bounds[a][0]
                            + (i as f64 + 0.5) * (bounds[a][1] - bounds[a][0]) / panels as f64;
                    }
                    let area = (bounds[transverse[0]][1] - bounds[transverse[0]][0])
                        * (bounds[transverse[1]][1] - bounds[transverse[1]][0])
                        / (panels * panels) as f64;
                    points.push(point);
                    kernels.push(
                        reciprocal_electric_weights(60e9, [0., 0., 3000.], point, normal, area, 0)?
                            .map(|z| z.conj()),
                    );
                }
            }
        }
    }
    let envelope = [Solid {
        id: "conservative-coupon-envelope".into(),
        material: 0,
        bounds: heights[0].bounds(),
    }];
    let observer = PhysicalObserver::compile(
        &mesh,
        &points,
        &[0, 1, 2, 3, 4, 5],
        &materials,
        &envelope,
        &[],
        &[],
        &[],
        [[layers; 2]; 3],
        &profiles,
    )
    .map_err(|e| format!("observer:{e:?}"))?;
    let mut objective = LinearFieldObjective {
        electric: Vec::new(),
        magnetic: Vec::new(),
        offset: dipole.field([0., 0., 3000.])?.e[0].conj(),
    };
    for j in 0..observer.magnetic.len() {
        for k in observer.offsets[j]..observer.offsets[j + 1] {
            let item = (
                observer.indices[k],
                kernels[j / 6][j % 6] * observer.coefficients[k],
            );
            if observer.magnetic[j] {
                objective.magnetic.push(item)
            } else {
                objective.electric.push(item)
            }
        }
    }
    let mut target = objective.offset;
    for &(i, w) in &objective.electric {
        target += w * solution.electric[i];
    }
    for &(i, w) in &objective.magnetic {
        target += w * solution.magnetic[i];
    }
    let mut output = json!({"heights_m":heights_m,"objective_abs_Ex_squared":target.norm_sqr(),"target_Ex_v_m":[target.re,target.im],"forward_residual":solution.relative_residual,"forward_iterations":solution.iterations,"forward_seconds":solution.solve_seconds,"estimated_bytes":estimate,"shift_m":shift,"panels_per_face_axis":panels});
    if gradient {
        let adjoint = operator.objective_adjoint(&solution, &objective, 1e-11)?;
        let derivatives = HeightDerivativePlan::new(&axes, &materials, &[], &heights)
            .map_err(|e| format!("{e:?}"))?;
        let mut gradients = Vec::new();
        let mut radii = Vec::new();
        for pixel in 0..4 {
            let mut radius = f64::INFINITY;
            let mut die = vec![0.; mesh.ie.len()];
            let mut dl = vec![0.; mesh.ie.len()];
            for i in 0..die.len() {
                let (c, q) = layout.decode(Field::Electric, i as u64).unwrap();
                let d = derivatives
                    .electric(0, pixel, c, q)
                    .map_err(|e| format!("{e:?}"))?;
                radius = radius.min(d.valid_radius_m);
                die[i] = d.ie / mesh.ie[i];
                dl[i] = d.loss;
                if die[i] != 0. && fe[i] != C64::new(0., 0.) {
                    return Err("height derivative intersects source".into());
                }
            }
            if objective.electric.iter().any(|(i, _)| die[*i] != 0.)
                || objective
                    .magnetic
                    .iter()
                    .any(|(i, _)| operator.ch.row(*i).0.iter().any(|e| die[*e] != 0.))
            {
                return Err("height derivative intersects observer collar".into());
            }
            radii.push(radius);
            gradients.push(operator.height_objective_derivative(
                &solution,
                &adjoint,
                &objective,
                &die,
                &vec![0.; mesh.sh.len()],
                &dl,
                (std::f64::consts::PI * 60e9 * dt).cos(),
            )?);
        }
        output["gradient_per_m"] = json!(gradients);
        output["valid_radius_m"] = json!(radii);
        output["adjoint_residual"] = json!(adjoint.residual);
    }
    Ok(output)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let h = [0.001, 0.0015, 0.002, 0.0025];
    let baseline = evaluate(h, true)?;
    println!(
        "{}",
        json!({"stage":"baseline","scope":"shifted-mesh full-wave discrete objective; not qualified full array","result":baseline})
    );
    let delta = 1e-7;
    for pixel in 0..4 {
        let mut p = h;
        let mut n = h;
        p[pixel] += delta;
        n[pixel] -= delta;
        let plus = evaluate(p, false)?;
        let minus = evaluate(n, false)?;
        let fd = (plus["objective_abs_Ex_squared"].as_f64().unwrap()
            - minus["objective_abs_Ex_squared"].as_f64().unwrap())
            / (2. * delta);
        let analytic = baseline["gradient_per_m"][pixel].as_f64().unwrap();
        let relative = (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(1e-30);
        println!(
            "{}",
            json!({"stage":"finite_difference","pixel":pixel,"delta_m":delta,"adjoint":analytic,"finite_difference":fd,"relative_error":relative,"plus":plus,"minus":minus})
        );
        if relative > 2e-4 {
            return Err(format!("open objective derivative gate pixel{pixel}: {relative}").into());
        }
    }
    Ok(())
}
