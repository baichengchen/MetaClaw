//! Bounded empty-space diagnostic of the global64 target observer. No lens solve.
use metaclaw_harp::{
    Error,
    incident_field::Dipole,
    physical::{CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64},
    source_transport64::{DipoleTfsf64, SourceBudget64},
    target_stream64::TargetStream64,
    yee_transport64::DielectricYee64,
};
use rustfft::num_complex::Complex64 as C;
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run().map_err(|e| format!("{e:?}").into())
}
fn run() -> Result<(), Error> {
    for (n, dx, pml) in [(28usize, 0.0003, 2), (42, 0.0002, 3), (56, 0.00015, 4)] {
        let started = Instant::now();
        let dt = 0.95 * dx / (299_792_458. * 3f64.sqrt());
        let steps = (160e-12 / dt).ceil() as u64;
        let axes: [Vec<f64>; 3] =
            core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - n as f64 / 2.) * dx).collect());
        let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false)?;
        let profiles = exterior_cpml(
            &axes,
            dt,
            [[pml, pml]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )?;
        let dipole = Dipole::from_power(
            [0., 0., -5.],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "1W ideal x Hertzian feed, empty-space observer diagnostic",
        )
        .map_err(|_| Error::InvalidCoefficient)?;
        let mut source = DipoleTfsf64::prepare(
            &axes,
            &sampler,
            &profiles,
            dt,
            dipole,
            [[-0.0024, 0.0024]; 3],
            SourceBudget64 {
                max_candidates: 2_000_000,
                max_bytes: 128 * 1024 * 1024,
                max_steps: steps,
            },
        )?;
        let mut runner = DielectricYee64::new(
            sampler,
            &axes,
            &profiles,
            dt,
            [16; 3],
            65536,
            256 * 1024 * 1024,
            2 * 1024 * 1024,
        )?;
        source.initialize(&mut runner)?;
        let make = || {
            TargetStream64::new(
                &axes,
                &runner,
                &source,
                [[-0.0012, 0.0012]; 3],
                [0., 0., 3000.],
                0,
                100_000,
                10_000,
            )
        };
        let mut first = make()?;
        let mut second = make()?;

        let preparation = started.elapsed().as_secs_f64();
        let solve = Instant::now();
        for step in 1..=steps {
            source.advance(&mut runner)?;
            let t = step as f64 * dt;
            if (80e-12..120e-12).contains(&t) {
                first.push(&runner)?;
            } else if t >= 120e-12 {
                second.push(&runner)?;
            }
        }
        let solve_seconds = solve.elapsed().as_secs_f64();
        let a = first.reading()?;
        let b = second.reading()?;
        let complex = |z: C| [z.re, z.im];
        println!(
            "{}",
            serde_json::json!({"grid":[n,n,n],"dx_m":dx,"domain_m":[[-0.0042,0.0042],[-0.0042,0.0042],[-0.0042,0.0042]],"pml_cells":pml,"pml_thickness_m":0.0006,"dt_s":dt,"steps":steps,"physical_horizon_s":steps as f64*dt,"frequency_hz":60e9,"feed_m":[0.,0.,-5.],"ideal_radiated_power_w":1.,"target_m":[0.,0.,3000.],"component":"Ex","windows_s":[[80e-12,120e-12],[120e-12,steps as f64*dt]],"samples":[a.samples,b.samples],"relative_direct_target_errors":[a.enclosed_e.norm()/a.direct_feed_e.norm(),b.enclosed_e.norm()/b.direct_feed_e.norm()],"relative_window_change":(b.total_e-a.total_e).norm()/b.direct_feed_e.norm(),"raw_surface_projection":complex(b.raw_enclosed_e),"known_incident_interpolation_leakage":complex(b.incident_surface_leakage_e),"remaining_scattered_residual":complex(b.enclosed_e),"direct_analytic_target":complex(b.direct_feed_e),"corrected_total_target":complex(b.total_e),"preparation_seconds":preparation,"advance_and_observe_seconds":solve_seconds,"max_explicit_budget_bytes":512u64*1024*1024,"accepted":false,"scope":"bounded empty-space diagnostics; no empirical vacuum subtraction, no fullarray or lens qualification"})
        );
    }
    Ok(())
}
