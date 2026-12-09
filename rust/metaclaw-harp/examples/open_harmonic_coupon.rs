//! Same frozen 2x2 PLA plane-wave coupon as incident_stepped_coupon, harmonic bridge.
use metaclaw_harp::{
    copper_edit::C64,
    incident_direct::{Budget, PlaneSource, TfsfDirect},
    physical::{
        EPS0, HeightField, Material, PhysicalMesh, PhysicalObserver, open_harmonic::OpenHarmonic,
    },
    tiled_grid::{Field, GlobalYee64},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dx = 0.0005;
    let clearance = 0.005;
    let layers = 8usize;
    let p = 299792458. / 60e9 / 4.;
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
    let g = GlobalYee64::new(dims.map(|v| v as u64)).map_err(|e| format!("{e:?}"))?;
    let estimate = OpenHarmonic::estimated_total_bytes(
        g.count(Field::Electric) as usize,
        g.count(Field::Magnetic) as usize,
        80,
    )?;
    if estimate > 1 << 30 {
        return Err(format!("pre-allocation full-live-byte gate: {estimate}").into());
    }
    eprintln!(
        "coupon admission dims={dims:?} electric={} magnetic={} complete_estimated_bytes={estimate}",
        g.count(Field::Electric),
        g.count(Field::Magnetic)
    );
    let m = [Material {
        id: "assumed-PLA".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "stepped-2x2".into(),
        material: 0,
        origin_m: [-p, -p, 0.],
        pitch_m: [p; 2],
        shape: [2, 2],
        heights_m: vec![0.001, 0.0015, 0.002, 0.0025],
    }];
    let mesh = PhysicalMesh::compile_with_height_fields(axes, &m, &[], &[], &heights, true)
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
    )?;
    run.set_threads(4)?;
    let profiles = run.physical_coefficients().profiles.to_vec();
    let operator = OpenHarmonic::new(&mesh, dt, 60e9, &profiles, 250000, 1 << 30, 80, 100)?;
    let mut fe = vec![C64::new(0., 0.); mesh.ie.len()];
    let mut fh = vec![C64::new(0., 0.); mesh.sh.len()];
    for &(i, z) in run.electric_source_corrections() {
        if mesh.loss[i] != 0. {
            return Err("source collar is lossy".into());
        }
        fe[i] = z.conj() / dt;
    }
    for &(i, z) in run.magnetic_source_corrections() {
        fh[i] = z.conj() / dt;
    }
    let solution = operator.solve(&fe, &fh, 1e-8)?;
    let points = [
        [0., 0., -0.001],
        [0., 0., 0.0035],
        [0., 0., 0.005],
        [0.00075, 0., 0.0035],
        [-0.00075, 0., 0.0035],
        [0., 0.00075, 0.0035],
        [0., -0.00075, 0.0035],
    ];
    let observer = PhysicalObserver::compile(
        &mesh,
        &points,
        &[0, 1, 2, 3, 4, 5],
        &m,
        &[],
        &[],
        &[],
        &[],
        [[layers; 2]; 3],
        &profiles,
    )
    .map_err(|e| format!("{e:?}"))?;
    let mut harmonic = Vec::new();
    for j in 0..observer.magnetic.len() {
        let mut value = C64::new(0., 0.);
        let v = if observer.magnetic[j] {
            &solution.magnetic
        } else {
            &solution.electric
        };
        for k in observer.offsets[j]..observer.offsets[j + 1] {
            value += v[observer.indices[k]] * observer.coefficients[k];
        }
        harmonic.push(value);
    }
    run.advance(2000)?;
    let window = (10. / (60e9 * dt)).ceil() as usize;
    let a = run.observe_harmonic(&observer, window)?;
    let b = run.observe_harmonic(&observer, window)?;
    let av: Vec<_> = a.phasors.iter().map(|v| C64::new(v.re, v.im)).collect();
    let bv: Vec<_> = b.phasors.iter().map(|v| C64::new(v.re, v.im)).collect();
    let metric = |x: &[C64], y: &[C64]| {
        let n = x
            .iter()
            .zip(y)
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>();
        let d = y.iter().map(|v| v.norm_sqr()).sum::<f64>();
        (n / d).sqrt()
    };
    let agreement = metric(&harmonic, &bv);
    let component_agreement: [f64; 2] = core::array::from_fn(|group| {
        let x: Vec<_> = harmonic
            .iter()
            .enumerate()
            .filter(|(i, _)| observer.magnetic[*i] == (group == 1))
            .map(|(_, v)| *v)
            .collect();
        let y: Vec<_> = bv
            .iter()
            .enumerate()
            .filter(|(i, _)| observer.magnetic[*i] == (group == 1))
            .map(|(_, v)| *v)
            .collect();
        metric(&x, &y)
    });
    let drift = metric(&av, &bv);
    let convert = |v: &[C64]| v.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"scope":"same finite lossy 2x2 plane coupon harmonic/transient bridge; no radar or array qualification","dims":dims,"estimated_total_bytes":estimate,"forward_residual":solution.relative_residual,"iterations":solution.iterations,"harmonic_solve_seconds":solution.solve_seconds,"normalized_EH_agreement":agreement,"separate_E_H_agreement":component_agreement,"transient_window_drift":drift,"harmonic":convert(&harmonic),"transient":convert(&bv),"transient_fit_residual":b.relative_fit_residual})
        )?
    );
    if component_agreement
        .iter()
        .any(|v| !v.is_finite() || *v > 1e-4)
        || drift > 1e-4
    {
        return Err("same-problem harmonic/transient agreement gate failed".into());
    }
    Ok(())
}
