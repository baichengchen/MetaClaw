use metaclaw_harp::{
    physical::{HeightField, Material},
    symmetry_storage64::{SymmetryInput, SymmetryPlan64, SymmetryStorage64},
    tiled_grid::Field,
    yee_transport64::AxisCpml64,
};
fn inputs(n: usize, pixels: usize) -> ([Vec<f64>; 3], AxisCpml64, HeightField, Material) {
    let axes = core::array::from_fn(|a| {
        (0..=if a == 2 { 10 } else { n })
            .map(|i| i as f64 - if a == 2 { 5. } else { n as f64 / 2. })
            .collect::<Vec<_>>()
    });
    let p = AxisCpml64 {
        electric: axes.each_ref().map(|a| vec![[1., 0., 1.]; a.len()]),
        magnetic: axes.each_ref().map(|a| vec![[1., 0., 1.]; a.len() - 1]),
    };
    let height = HeightField {
        id: "mirror payload".into(),
        material: 0,
        origin_m: [-(pixels as f64) / 2., -(pixels as f64) / 2., 0.],
        pitch_m: [1.; 2],
        shape: [pixels; 2],
        heights_m: (0..pixels * pixels)
            .map(|i| {
                let x = (i % pixels).min(pixels - 1 - i % pixels);
                let y = (i / pixels).min(pixels - 1 - i / pixels);
                0.01 + ((y * (pixels / 2) + x) % 128) as f64 * 0.001
            })
            .collect(),
    };
    let material = Material {
        id: "isotropic PLA control".into(),
        epsilon_r: [2.57; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.15,
    };
    (axes, p, height, material)
}
fn input<'a>(
    a: &'a [Vec<f64>; 3],
    p: &'a AxisCpml64,
    h: &'a HeightField,
    m: &'a Material,
) -> SymmetryInput<'a> {
    SymmetryInput {
        axes: a,
        profiles: p,
        height: h,
        material: m,
        source_position_m: [0., 0., -50.],
        moment_x_re_im: [1e-15, 0.],
        frequency_hz: 60e9,
        mask_bounds: [
            [
                -(a[0].len() as f64) / 2. + 2.25,
                (a[0].len() as f64) / 2. - 2.25,
            ],
            [
                -(a[1].len() as f64) / 2. + 2.25,
                (a[1].len() as f64) / 2. - 2.25,
            ],
            [-3.25, 3.25],
        ],
    }
}
#[test]
fn million_pixel_preflight_does_not_allocate_field_state() {
    for (label, nx, nz, layers) in [
        (20, 4332usize, 145usize, 10usize),
        (30, 6500, 220, 15),
        (40, 8664, 290, 20),
    ] {
        let (_, _, mut h, mut m) = inputs(12, 1024);
        let pitch = 299792458. / 60e9 / 8.;
        h.pitch_m = [pitch; 2];
        h.origin_m = [-512. * pitch, -512. * pitch, 0.];
        for v in &mut h.heights_m {
            *v = 0.001 + (*v - 0.01) / 0.127 * 0.007785;
        }
        m.epsilon_r = [2.75; 3];
        // Matching envelope/count ladder, but 30 uses uniform axes here, not
        // the separate frozen nonuniform anchored-source qualification mesh.
        let a = core::array::from_fn(|axis| {
            let n = if axis == 2 { nz } else { nx };
            let length = if axis == 2 { 0.02184425 } else { 0.6526158 };
            (0..=n)
                .map(|i| {
                    (i as f64 - n as f64 / 2.) * (length / n as f64)
                        + if axis == 2 { 0.0043925 } else { 0. }
                })
                .collect::<Vec<_>>()
        });
        let dx = (a[0][1] - a[0][0]).min(a[2][1] - a[2][0]);
        let p = metaclaw_harp::physical::boundary64::exterior_cpml(
            &a,
            0.7 * dx / (299792458. * 3f64.sqrt()),
            [[layers; 2]; 3],
            metaclaw_harp::physical::CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let mut i = input(&a, &p, &h, &m);
        i.source_position_m = [0., 0., -5.];
        i.mask_bounds = core::array::from_fn(|axis| {
            let n = a[axis].len() - 1;
            let margin = layers + 3;
            [
                0.75 * a[axis][margin] + 0.25 * a[axis][margin + 1],
                0.75 * a[axis][n - margin] + 0.25 * a[axis][n - margin - 1],
            ]
        });
        let plan = SymmetryPlan64::new(i).unwrap();
        assert_eq!(h.heights_m.len(), 1_048_576);
        let bytes = plan.bytes(1 << 20, 2).unwrap();
        println!(
            "envelope label {label}, grid {:?}, E {}, H {}, active histories E {} H {}, bytes {:?}; storage-only, execution unadmitted",
            plan.grid().cells(),
            plan.count(Field::Electric),
            plan.count(Field::Magnetic),
            plan.history_count(Field::Electric),
            plan.history_count(Field::Magnetic),
            bytes
        );
        assert!(bytes.planned_total > 1 << 30);
        assert!(SymmetryStorage64::zeroed(&plan, 1 << 20, 1 << 20).is_err());
        assert!(SymmetryStorage64::zeroed(&plan, 1 << 20, u64::MAX).is_err());
        assert!(plan.bytes(1 << 20, u64::MAX).is_err());
    }
}
#[test]
fn rejects_asymmetric_geometry_source_profiles_and_boundary_coincidences() {
    let (a, p, mut h, m) = inputs(12, 4);
    assert!(SymmetryPlan64::new(input(&a, &p, &h, &m)).is_ok());
    h.heights_m[0] += 0.01;
    assert!(SymmetryPlan64::new(input(&a, &p, &h, &m)).is_err());
    h.heights_m[0] -= 0.01;
    let mut s = input(&a, &p, &h, &m);
    s.source_position_m[0] = 0.1;
    assert!(SymmetryPlan64::new(s).is_err());
    let mut s = input(&a, &p, &h, &m);
    s.mask_bounds[0] = [-4., 4.];
    assert!(SymmetryPlan64::new(s).is_err());
    let mut p = p;
    p.electric[0][1][1] = -1e-45;
    assert!(SymmetryPlan64::new(input(&a, &p, &h, &m)).is_err());
    p.electric[0][1][1] = 0.;
    p.electric[0][0] = [1., -0.1, 0.8];
    assert!(SymmetryPlan64::new(input(&a, &p, &h, &m)).is_err());
}
#[test]
fn checked_storage_odd_planes_and_signed_reads() {
    let (a, p, h, m) = inputs(12, 4);
    let plan = SymmetryPlan64::new(input(&a, &p, &h, &m)).unwrap();
    let mut s = SymmetryStorage64::zeroed(&plan, 31, 1 << 20).unwrap();
    let bytes = plan.bytes(31, 1).unwrap();
    assert_eq!(
        s.owned_heap_bytes().unwrap(),
        bytes.fields + bytes.histories
    );

    for f in [Field::Electric, Field::Magnetic] {
        for i in 0..plan.count(f) {
            let (c, q) = plan.decode(f, i).unwrap();
            let r = plan.representative(f, c, q).unwrap().unwrap();
            assert_eq!(r.index, i);
            assert_eq!(r.sign, 1.);
        }
    }

    assert!(s.set(Field::Electric, 1, [6, 7, 4], 1.).is_err());
    s.set(Field::Electric, 0, [7, 6, 4], 2.).unwrap();
    assert_eq!(s.get(Field::Electric, 0, [4, 6, 4]).unwrap(), 2.);
    s.set(Field::Electric, 2, [7, 7, 4], 3.).unwrap();
    assert_eq!(s.get(Field::Electric, 2, [5, 7, 4]).unwrap(), -3.);
    assert!(s.set_history(Field::Electric, 0, 1, [7, 6, 4], 1.).is_err());
    assert!(s.set(Field::Electric, 0, [7, 6, 4], f64::NAN).is_err());
}
