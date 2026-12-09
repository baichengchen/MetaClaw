use metaclaw_harp::{
    copper_edit::{C64, sparse::norm2},
    physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh,
        boundary64::exterior_cpml,
        cpml_profiles,
        global_harmonic64::{ComplexField64, GlobalHarmonic64},
        open_harmonic::OpenHarmonic,
        sampler64::PhysicalSampler64,
    },
    tiled_grid::{Field, TilePlan64},
};
#[test]
fn global_u64_radius_two_frequency_stencil_matches_native_csr_cpml() {
    for nonuniform in [false, true] {
        let dims = [5, 6, 7];
        let axes = core::array::from_fn(|a| {
            (0..=dims[a])
                .map(|i| {
                    i as f64 * 0.0006
                        + if nonuniform {
                            i as f64 * i as f64 * (a + 1) as f64 * 0.000002
                        } else {
                            0.
                        }
                })
                .collect::<Vec<_>>()
        });
        let m = [Material {
            id: "PLA".into(),
            epsilon_r: [2.57, 2.6, 2.7],
            mu_r: [1.; 3],
            sigma_s_m: 0.1287,
        }];
        let h = [HeightField {
            id: "steps".into(),
            material: 0,
            origin_m: [0.0008; 3],
            pitch_m: [0.0007, 0.0011],
            shape: [2, 2],
            heights_m: vec![0.000713, 0.001117, 0.001319, 0.001711],
        }];
        let mesh =
            PhysicalMesh::compile_with_height_fields(axes.clone(), &m, &[], &[], &h, true).unwrap();
        let dt = 0.5 * mesh.cfl_limit();
        let settings = CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 1e9,
            grading_order: 3.,
        };
        let profiles = cpml_profiles(&mesh, dt, [[1; 2]; 3], settings).unwrap();
        let axis_profiles = exterior_cpml(&axes, dt, [[1; 2]; 3], settings).unwrap();
        let native = OpenHarmonic::new(&mesh, dt, 60e9, &profiles, 1000, 64 << 20, 40, 10).unwrap();
        let sampler = PhysicalSampler64::new(&axes, &m, &[], &h, true).unwrap();
        let grid = sampler.layout();
        let ne = grid.count(Field::Electric);
        let global = GlobalHarmonic64::new(sampler, &axis_profiles, dt, 60e9, 1 << 20).unwrap();
        let mut input = ComplexField64::zeroed(ne, 13, 1 << 20).unwrap();
        let mut output = ComplexField64::zeroed(ne, 17, 1 << 20).unwrap();
        let x: Vec<_> = (0..ne)
            .map(|i| C64::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
            .collect();
        for (i, v) in x.iter().enumerate() {
            input.set(i as u64, *v).unwrap();
        }
        let expected = native.apply(&x);
        for extent in [[2, 3, 2], [5, 6, 7]] {
            let tiles = TilePlan64::new(grid, extent).unwrap();
            global
                .apply(&tiles, &input, &mut output, 2 << 20, ne)
                .unwrap();
            let actual: Vec<_> = (0..ne).map(|i| output.get(i).unwrap()).collect();
            let difference: Vec<_> = actual.iter().zip(&expected).map(|(a, b)| a - b).collect();
            let error = norm2(&difference) / norm2(&expected);
            println!(
                "nonuniform={nonuniform} tile={extent:?} relative_error={error} complex_input_bytes={} complex_output_bytes={}",
                input.allocated_bytes(),
                output.allocated_bytes()
            );
            assert!(error < 2e-12);
            assert!(
                global
                    .apply(&tiles, &input, &mut output, 2 << 20, ne - 1)
                    .is_err()
            );
            assert!(global.apply(&tiles, &input, &mut output, 1, ne).is_err());
        }
        // Independent native sparse curl checks the explicit staggered source RHS.
        let fe = [(0u64, C64::new(0.2, -0.7)), (ne - 1, C64::new(-0.3, 0.1))];
        let fh = [(1u64, C64::new(0.1, 0.8))];
        let mut fe_dense = vec![C64::new(0., 0.); ne as usize];
        let mut fh_dense = vec![C64::new(0., 0.); grid.count(Field::Magnetic) as usize];
        for &(i, v) in &fe {
            fe_dense[i as usize] = v;
        }
        for &(i, v) in &fh {
            fh_dense[i as usize] = v;
        }
        let mut reference = native.ce.matvec_c(&fh_dense);
        let scale = 1. / (std::f64::consts::TAU * 60e9).powi(2);
        for (i, v) in reference.iter_mut().enumerate() {
            *v = (*v + C64::new(0., native.wd) * fe_dense[i]) * scale;
        }
        global
            .rhs_from_sparse(&fe, &fh, &mut output, 2 << 20, ne)
            .unwrap();
        let difference: Vec<_> = (0..ne)
            .map(|i| output.get(i).unwrap() - reference[i as usize])
            .collect();
        let rhs_error = norm2(&difference) / norm2(&reference);
        println!("sparse staggered RHS relative error={rhs_error}");
        assert!(rhs_error < 2e-12);
        let curl = native.ch.matvec_c(&x);
        let mut error: f64 = 0.;
        let mut denominator: f64 = 0.;
        for i in 0..grid.count(Field::Magnetic) {
            let forcing = fh_dense[i as usize];
            let reference = (forcing - curl[i as usize]) / C64::new(0., native.wd);
            let actual = global.magnetic_phasor(&input, i, forcing).unwrap();
            let d = actual - reference;
            error = error.hypot(d.re).hypot(d.im);
            denominator = denominator.hypot(reference.re).hypot(reference.im);
        }
        println!(
            "magnetic reconstruction relative error={}",
            error / denominator
        );
        assert!(error / denominator < 2e-12);
        let y: Vec<_> = (0..ne)
            .map(|i| C64::new((i as f64 * 0.17).cos(), (i as f64 * 0.23).sin()))
            .collect();
        for (i, v) in y.iter().enumerate() {
            input.set(i as u64, *v).unwrap();
        }
        let tiles = TilePlan64::new(grid, [2, 3, 2]).unwrap();
        global
            .apply(&tiles, &input, &mut output, 2 << 20, ne)
            .unwrap();
        let (mut lhs, mut rhs) = (C64::new(0., 0.), C64::new(0., 0.));
        for i in 0..ne {
            let (c, q) = grid.decode(Field::Electric, i).unwrap();
            let w = global.row_scale(c, q).unwrap();
            lhs += x[i as usize] * w * output.get(i).unwrap();
            rhs += y[i as usize] * w * expected[i as usize];
        }
        let symmetry = (lhs - rhs).norm() / lhs.norm().max(rhs.norm());
        println!("CPML bilinear transpose symmetry relative={symmetry}");
        assert!(symmetry < 2e-12);
        let w: Vec<_> = (0..ne)
            .map(|i| {
                let (c, q) = grid.decode(Field::Electric, i).unwrap();
                global.row_scale(c, q).unwrap()
            })
            .collect();
        let rhs: Vec<_> = (0..ne)
            .map(|i| C64::new((i as f64 * 0.31).cos(), (i as f64 * 0.41).sin()))
            .collect();
        let transformed: Vec<_> = rhs
            .iter()
            .zip(&w)
            .map(|(r, w)| metaclaw_harp::physical::reciprocal_adjoint::passive_rhs(*r, *w).unwrap())
            .collect();
        let (u, _) = metaclaw_harp::copper_edit::harmonic::gmres(
            &|v| native.apply(v),
            &transformed,
            None,
            1e-13,
            0.,
            ne as usize,
            4,
            &|v| v.to_vec(),
            &mut |_| {},
        );
        let lambda: Vec<_> = u
            .iter()
            .zip(&w)
            .map(|(u, w)| {
                metaclaw_harp::physical::reciprocal_adjoint::recover_lambda(*u, *w).unwrap()
            })
            .collect();
        let adjoint_residual = norm2(
            &native
                .apply_adjoint(&lambda)
                .iter()
                .zip(&rhs)
                .map(|(a, b)| a - b)
                .collect::<Vec<_>>(),
        ) / norm2(&rhs);
        println!("reciprocal forward reuse true adjoint residual={adjoint_residual}");
        assert!(adjoint_residual < 2e-10);
    }
}
