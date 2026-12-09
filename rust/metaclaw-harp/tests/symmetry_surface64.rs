//! Bounded native controls only; not a full-array or power qualification.
use metaclaw_harp::{
    Error,
    copper_edit::C64,
    incident_field::Dipole,
    physical::{
        CpmlSettings, EPS0, HeightField, MU0, Material, boundary64::exterior_cpml,
        sampler64::PhysicalSampler64,
    },
    source_transport64::{DipoleTfsf64, SourceBudget64},
    symmetry_sampled::RawSampledSymmetryRun,
    symmetry_storage64::{SymmetryInput, SymmetryPlan64},
    symmetry_surface64::ExperimentalSurfaceView64,
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};

#[test]
fn six_physical_faces_match_independent_full_domain_native_steps() {
    let n = 24usize;
    let dx = 5. * 2f64.powi(-13);
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=n).map(|i| (i as f64 - 12.) * dx).collect());
    let dt = 0.7 * dx / (299792458. * 3f64.sqrt());
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2; 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let materials = [Material {
        id: "assumed PLA control only".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: std::f64::consts::TAU * 60e9 * EPS0 * 2.57 * 0.015,
    }];
    let heights = [HeightField {
        id: "small mirrored dielectric".into(),
        material: 0,
        origin_m: [-dx, -dx, 0.],
        pitch_m: [dx / 2.; 2],
        shape: [4; 2],
        heights_m: (0..16)
            .map(|i| {
                let x = (i % 4usize).min(3 - i % 4);
                let y = (i / 4usize).min(3 - i / 4);
                dx * [0.25, 0.5, 0.75, 1.][2 * y + x]
            })
            .collect(),
    }];
    let bounds = core::array::from_fn(|a| [axes[a][5], axes[a][19]]);
    let plan = SymmetryPlan64::new_exact_node_source(SymmetryInput {
        axes: &axes,
        profiles: &profiles,
        material: &materials[0],
        height: &heights[0],
        source_position_m: [0., 0., -5.],
        moment_x_re_im: [1e-15, 0.3e-15],
        frequency_hz: 60e9,
        mask_bounds: bounds,
    })
    .unwrap();
    let mut quotient = RawSampledSymmetryRun::new(&plan, dt, 4, 64 << 20).unwrap();
    assert!(matches!(
        ExperimentalSurfaceView64::new(&quotient, [[7, 17]; 3], 100_000),
        Err(Error::InvalidClock)
    ));
    let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
    let dipole = Dipole::new(
        [0., 0., -5.],
        60e9,
        [C64::new(1e-15, 0.3e-15), C64::new(0., 0.), C64::new(0., 0.)],
        "bounded full-domain observer control",
    )
    .unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &profiles,
        dt,
        dipole,
        bounds,
        SourceBudget64 {
            max_candidates: 100_000,
            max_bytes: 16 << 20,
            max_steps: 4,
        },
    )
    .unwrap();
    let mut full = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [8; 3],
        1024,
        16 << 20,
        100_000,
    )
    .unwrap();
    source.initialize(&mut full).unwrap();
    for step in 1..=4 {
        quotient.advance(1).unwrap();
        source.advance(&mut full).unwrap();
        assert!(ExperimentalSurfaceView64::new(&quotient, [[7, 17]; 3], 1).is_err());
        assert!(
            ExperimentalSurfaceView64::new(&quotient, [[12, 17], [7, 17], [7, 17]], 100_000)
                .is_err()
        );
        assert!(ExperimentalSurfaceView64::new(&quotient, [[6, 18]; 3], 100_000).is_err());
        let view = ExperimentalSurfaceView64::new(&quotient, [[7, 17]; 3], 100_000).unwrap();
        assert!(view.inline_bytes() < 4096);
        let mut count = 0;
        let mut faces = [0; 6];
        let mut error = [0f64; 2];
        let mut scale = [0f64; 2];
        let mut reflected = [false; 2];
        view.visit(|s| {
            assert_eq!(s.trace_index, count);
            count += 1;
            let face = s.block_index / 4;
            faces[face] += 1;
            let normal_axis = face / 2;
            let sign = if face % 2 == 0 { -1. } else { 1. };
            assert_eq!(
                s.face_normal,
                core::array::from_fn(|a| if a == normal_axis { sign } else { 0. })
            );
            assert_ne!(s.component, normal_axis);
            let magnetic = s.field == Field::Magnetic;
            assert_eq!(
                s.time_s,
                (step as f64 - if magnetic { 0.5 } else { 0. }) * dt
            );
            for a in 0..3 {
                let half = if magnetic {
                    a != s.component
                } else {
                    a == s.component
                };
                assert_eq!(
                    s.position_m[a],
                    (s.point[a] as f64 - 12. + if half { 0.5 } else { 0. }) * dx
                );
            }
            if s.position_m[0] < 0. {
                reflected[0] = true;
            }
            if s.position_m[1] < 0. {
                reflected[1] = true;
            }
            // H lies on the two physical normal-adjacent planes. Those are
            // traces of the same face, not new mirror-plane quadrature faces.
            let face_position = if sign < 0. { -5. * dx } else { 5. * dx };
            let distance = (s.position_m[normal_axis] - face_position).abs();
            assert_eq!(distance, if magnetic { dx / 2. } else { 0. });
            let index = plan.grid().index(s.field, s.component, s.point).unwrap();
            let norm = if magnetic {
                MU0 * full.sampler().magnetic(s.component, s.point).unwrap()
            } else {
                full.sampler()
                    .electric(s.component, s.point)
                    .unwrap()
                    .mass
                    .sqrt()
            };
            let expected = full.transport.field(s.field).get(index).unwrap() / norm;
            let f = usize::from(magnetic);
            error[f] = error[f].max((expected - s.value_si).abs());
            scale[f] = scale[f].max(expected.abs());
            Ok(())
        })
        .unwrap();
        assert_eq!(count, view.plan().traces());
        assert!(faces.iter().all(|&n| n > 0));
        assert_eq!(reflected, [true; 2]);
        for f in 0..2 {
            assert!(
                error[f] <= 1e-11 * scale[f].max(1e-300),
                "step {step} field {f}: error={} scale={}",
                error[f],
                scale[f]
            );
        }
        let mut callbacks = 0;
        assert!(
            view.visit(|_| {
                callbacks += 1;
                Err(Error::Shape)
            })
            .is_err()
        );
        assert_eq!(callbacks, 1);
        println!(
            "step {step}: {count} physical-face traces; E/H relative maximum errors {:?}",
            [error[0] / scale[0], error[1] / scale[1]]
        );
    }
}
