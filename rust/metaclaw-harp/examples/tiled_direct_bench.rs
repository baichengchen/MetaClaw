//! Resident halo transport timing/parity diagnostic; not a lens accuracy run.
//! cargo run -p metaclaw-harp --release --example tiled_direct_bench -- 40 8
use metaclaw_harp::{
    compiled::{GaussianSource, PhysicalInput, PreparedPhysical},
    direct::{Direct, ModalReduction, State, Threads},
    physical::{CpmlSettings, Material, Solid},
};
use std::time::Instant;

fn same(a: &State, b: &State) -> bool {
    let f32s = |x: &[f32], y: &[f32]| {
        x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
    };
    let complex = |x: &[metaclaw_harp::observe::Complex64],
                   y: &[metaclaw_harp::observe::Complex64]| {
        x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(p, q)| p.re.to_bits() == q.re.to_bits() && p.im.to_bits() == q.im.to_bits())
    };
    f32s(&a.e, &b.e)
        && f32s(&a.h, &b.h)
        && f32s(&a.he, &b.he)
        && f32s(&a.hh, &b.hh)
        && a.port.map(f64::to_bits) == b.port.map(f64::to_bits)
        && complex(&a.port_dft, &b.port_dft)
        && complex(&a.observer_dft, &b.observer_dft)
        && complex(&a.surface_dft, &b.surface_dft)
        && a.copper
            .iter()
            .map(|x| x.to_bits())
            .eq(b.copper.iter().map(|x| x.to_bits()))
        && a.history.iter().flatten().map(|x| x.to_bits()).eq(b
            .history
            .iter()
            .flatten()
            .map(|x| x.to_bits()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).map_or(Ok(40), |v| v.parse())?;
    let steps: usize = args.get(2).map_or(Ok(8), |v| v.parse())?;
    if n > 96 || steps > 32 {
        return Err("bounded diagnostic requires n<=96,steps<=32".into());
    }
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    if n < 40 {
        return Err("at least 40 cells per axis".into());
    }
    // Every coordinate is an exact grid node, centred inside the CPML.
    let at = |i: usize| i as f64 * 0.001;
    let m = n / 2;
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [
            at(m - 6),
            at(m - 2),
            at(m - 6),
            at(m - 2),
            at(m - 6),
            at(m - 2),
        ],
    }];
    let b = m + 1;
    let started = Instant::now();
    let prepared = PreparedPhysical::compile(PhysicalInput {
        axes: core::array::from_fn(|_| (0..=n).map(|i| i as f64 * 0.001).collect()),
        materials: &materials,
        dielectrics: &[],
        conductors: &copper,
        dt: 0.5e-12,
        steps: steps + 2,
        source: GaussianSource {
            amplitude: 20.,
            phase: 0.,
            frequency_hz: 60e9,
            width_hz: 20e9,
        },
        frequencies: &[50e9, 60e9, 70e9],
        layers: [[8, 8]; 3],
        cpml: CpmlSettings {
            reflection: 1e-8,
            kappa: 5.,
            alpha_rate: 0.05,
            grading_order: 3.,
        },
        poles: &[1e10, 1e11],
        residues: &[1e12, 1e13],
        fit_band_hz: [40e9, 80e9],
        conductor_sigma_s_m: 58e6,
        port_bounds: [at(b), at(b + 2), at(b - 1), at(b + 1), at(b), at(b)],
        port_line: [[at(b), at(b), at(b)], [at(b + 2), at(b), at(b)]],
        single_trace: false,
        field_points: &[
            [at(m + 8) + 5e-4, at(m + 8) + 5e-4, at(m + 8) + 5e-4],
            [at(m + 6) + 5e-4, at(m + 5) + 5e-4, at(m + 7) + 5e-4],
        ],
        field_components: &[0, 1, 2, 3, 4, 5],
        flux_boxes: &[[
            at(m - 10),
            at(m + 10),
            at(m - 10),
            at(m + 10),
            at(m - 10),
            at(m + 10),
        ]],
    })
    .map_err(|e| format!("{e:?}"))?;
    let _preparation_s = started.elapsed().as_secs_f64();
    let config = prepared.config_with(false, ModalReduction::Cuda256);

    let mut reference: Option<State> = None;
    for (name, extent) in [
        ("monolithic", None),
        ("tiled16", Some([16; 3])),
        ("tiled32", Some([32; 3])),
    ] {
        let started = Instant::now();
        let mut run = match extent {
            None => Direct::with_threads(config, Threads::exact(1).unwrap()),
            Some(e) => Direct::with_tiles(config, e, 16 << 20),
        }
        .map_err(|e| format!("{e:?}"))?;
        let setup_s = started.elapsed().as_secs_f64();
        run.advance(2).map_err(|e| format!("{e:?}"))?;
        let timer = Instant::now();
        run.advance(steps).map_err(|e| format!("{e:?}"))?;
        let seconds = timer.elapsed().as_secs_f64();
        let scratch = run.tile_halo_bytes().unwrap_or(0);
        let state = run.into_state();
        let equal = reference.as_ref().is_none_or(|r| same(r, &state));
        println!(
            "{{\"mode\":\"{name}\",\"n\":{n},\"steps\":{steps},\"setup_seconds\":{setup_s},\"advance_seconds\":{seconds},\"ms_per_step\":{},\"halo_bytes\":{scratch},\"bitwise\":{equal}}}",
            1000. * seconds / steps as f64
        );
        if !equal {
            return Err("tiled trajectory differs".into());
        }
        if reference.is_none() {
            reference = Some(state);
        }
    }
    Ok(())
}
