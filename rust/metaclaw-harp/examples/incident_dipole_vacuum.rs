//! Qualification only: surface-injected continuous ideal 5m dipole vs vacuum analytic field.
use metaclaw_harp::{
    incident_direct::{Budget, TfsfDirect},
    incident_field::Dipole,
    physical::{CpmlSettings, PhysicalMesh, PhysicalObserver, cpml_profiles},
};
use rustfft::num_complex::Complex64 as C;
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dx: f64 = std::env::args()
        .nth(1)
        .unwrap_or("0.00025".into())
        .parse()
        .map_err(|e| format!("{e:?}"))?;
    if !(0.00015..=0.0005).contains(&dx) {
        return Err("qualification mesh outside budget".into());
    }
    let span: f64 = std::env::args().nth(2).unwrap_or("0.012".into()).parse()?;
    if !(0.012..=0.016).contains(&span) {
        return Err("vacuum boundary span outside qualification budget".into());
    }
    let n = (span / dx).round() as usize;
    let axes = std::array::from_fn(|_| (0..=n).map(|i| (i as f64 - n as f64 / 2.) * dx).collect());
    let mesh = PhysicalMesh::compile(axes, &[], &[], &[]).map_err(|e| format!("{e:?}"))?;
    let dt = 0.8 * mesh.cfl_limit();
    let dipole = Dipole::from_power(
        [0., 0., -5.],
        60e9,
        1.,
        [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
        "ideal x-oriented Hertzian electric dipole, assumed 1W radiated power; not measured radar",
    )
    .map_err(|e| format!("{e:?}"))?;
    let cycles: f64 = std::env::args().nth(3).unwrap_or("12".into()).parse()?;
    let pml: usize = std::env::args().nth(4).unwrap_or("6".into()).parse()?;
    if !(12.0..=24.0).contains(&cycles) || !(6..=10).contains(&pml) {
        return Err("time/PML qualification budget exceeded".into());
    }
    let steps = (cycles / (60e9 * dt)).ceil() as usize;
    let start = Instant::now();
    let mut run = TfsfDirect::new_ideal_dipole(
        &mesh,
        dt,
        pml,
        &dipole,
        [[-0.002, 0.002]; 3],
        Budget {
            max_cells: 2_000_000,
            max_steps: 3000,
            max_bytes: 2_100_000_000,
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    run.set_threads(4).map_err(|e| format!("{e:?}"))?;
    run.advance(steps).map_err(|e| format!("{e:?}"))?;
    let state_error = run.vacuum_reproduction_relative_errors();
    let points = [
        [0., 0., 0.],
        [0.001, 0., 0.],
        [-0.001, 0., 0.],
        [0., 0.001, 0.],
        [0., -0.001, 0.],
        [0., 0., 0.001],
        [0., 0., -0.001],
    ];
    let profiles = cpml_profiles(
        &mesh,
        dt,
        [[pml; 2]; 3],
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
        &[],
        &[],
        &[],
        &[],
        &[],
        [[pml; 2]; 3],
        &profiles,
    )
    .map_err(|e| format!("{e:?}"))?;
    let window = (4. / (60e9 * dt)).ceil() as usize;
    let a = run.observe_harmonic(&observer, window)?;
    let b = run.observe_harmonic(&observer, window)?;
    let values = |r: &metaclaw_harp::incident_direct::HarmonicObservation| {
        r.phasors.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>()
    };
    let mut exact = Vec::new();
    for point in points {
        let f = dipole.field(point)?;
        for z in f.e.into_iter().chain(f.h) {
            exact.push([z.re, -z.im]);
        }
    }
    println!(
        "{}",
        serde_json::json!({"memory_accounting":run.memory_receipt()?.to_json(),"dx_m":dx,"domain_span_m":span,"cells":n.pow(3),"steps":steps,"elapsed_s":start.elapsed().as_secs_f64(),"separate_E_H_relative_energy_state_error":state_error,"cycles":cycles,"pml_layers":pml,"probe_points_m":points,"window_a":values(&a),"window_b":values(&b),"analytic_probes":exact,"window_steps":window,"phasor_convention":"exp(+i omega t)","scope":"vacuum continuous ideal dipole surface injection vs analytic staggered fields, both interior mismatch and exterior leakage; not material result","source_position_m":[0.,0.,-5.],"radiated_power_w":1.,"frequency_hz":60e9})
    );
    Ok(())
}
