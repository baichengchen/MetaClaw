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
    if !(0.00015..=0.0005).contains(&dx) || !(0.005..=0.0075).contains(&clearance) || settle > 3000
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
    let points = [
        [0., 0., -0.001],
        [0., 0., 0.0035],
        [0., 0., 0.005],
        [0.00075, 0., 0.0035],
        [-0.00075, 0., 0.0035],
        [0., 0.00075, 0.0035],
        [0., -0.00075, 0.0035],
    ];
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
    println!(
        "{}",
        serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"schema":"metaclaw.harp.finite-stepped-tfsf-qualification/1","scope":"finite 2x2 coupled Yee plane-wave qualification, not radar or full array", "dx_m":dx,"clearance_m":clearance,"dims":dims,"cells":cells,"dt_s":dt,"cpml_layers":layers,"settle_steps":settle,"window_steps":window,"numeric_wavenumber":run.numerical_wavenumber_rad_m,"elapsed_s":start.elapsed().as_secs_f64(),"phasor_convention":"exp(+i omega t)","probe_points_m":points,"components":["Ex","Ey","Ez","Hx","Hy","Hz"],"window_a":values(&a),"window_b":values(&b),"fit_residual_b":b.relative_fit_residual,"source":"discrete dispersion-matched +z Ex=1 V/m plane; not measured radar","geometry":"2x2 quarter-wavelength tiles; heights 1,1.5,2,2.5mm; epsilon_r2.57 tan_delta0.015"})
    );
    Ok(())
}
