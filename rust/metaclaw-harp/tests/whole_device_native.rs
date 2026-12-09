use metaclaw_harp::{
    direct::Copper,
    physical::{CpmlSettings, Material, PhysicalMesh, Solid, cpml_profiles},
    scene::{PreparedScene, ScenePlan},
    whole_device::{
        native::{Descriptor, Limits, NativeError},
        offline::{Projection, ProjectionError},
        preparation::Limits as ReducedLimits,
        width::WidthFamily,
    },
};
use serde_json::Value;
fn fixture() -> (PreparedScene, Vec<f64>) {
    let v: Value =
        serde_json::from_str(include_str!("fixtures/whole-device-native-request.json")).unwrap();
    let p = ScenePlan::from_request(&v["scene"], v.get("candidate"), &v["settings"])
        .unwrap()
        .prepare_forward(0)
        .unwrap();
    let profiles = cpml_profiles(
        &p.mesh,
        p.dt,
        [[1, 1]; 3],
        CpmlSettings {
            reflection: 1e-6,
            kappa: 1.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    (p, profiles)
}
fn descriptor<'a>(p: &'a PreparedScene, profiles: &[f64]) -> Descriptor<'a> {
    Descriptor::prepare(
        p.config(),
        &p.mesh,
        profiles,
        &p.g_geometry,
        Limits::default(),
        || false,
    )
    .unwrap()
}
fn bases(d: &Descriptor<'_>) -> (Vec<f64>, Vec<f64>) {
    let mut e = vec![0.; d.electric_indices().len() * 2];
    let mut h = vec![0.; d.magnetic_indices().len() * 2];
    let q = 0.5f64.sqrt();
    e[..4].copy_from_slice(&[q, q, q, -q]);
    h[..4].copy_from_slice(&[q, q, q, -q]);
    (e, h)
}
#[test]
fn original_closed_component_indices_and_skew_energy() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    assert_eq!(
        (
            d.electric_indices().len(),
            d.magnetic_indices().len(),
            d.curl_values().len()
        ),
        (1906, 2199, 7624)
    );
    let x: Vec<_> = (0..d.dimension())
        .map(|i| (i as f64 * 0.17).sin())
        .collect();
    let mut y = vec![0.; x.len()];
    d.j_action(&x, &mut y).unwrap();
    let work = x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>();
    let scale =
        x.iter().map(|a| a * a).sum::<f64>().sqrt() * y.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!(work.abs() < 1e-14 * scale);
    assert!(d.electric_indices().iter().all(|&i| p.mesh.pec[i] == 0));
}
#[test]
fn descriptor_refuses_changed_geometry_copper_cpml_budget_and_cancel() {
    let (p, mut profiles) = fixture();
    assert!(matches!(
        Descriptor::prepare(
            p.config(),
            &p.mesh,
            &profiles,
            &p.g_geometry,
            Limits {
                maximum_full_states: 1,
                ..Limits::default()
            },
            || false
        ),
        Err(NativeError::Budget)
    ));
    assert!(matches!(
        Descriptor::prepare(
            p.config(),
            &p.mesh,
            &profiles,
            &p.g_geometry,
            Limits::default(),
            || true
        ),
        Err(NativeError::Cancelled)
    ));
    let mut c = p.config();
    c.copper = Some(Copper {
        indices: &[],
        alpha: &[],
        beta: &[],
        coupling: &[],
    });
    assert!(matches!(
        Descriptor::prepare(
            c,
            &p.mesh,
            &profiles,
            &p.g_geometry,
            Limits::default(),
            || false
        ),
        Err(NativeError::Copper)
    ));
    let mut metric = p.mesh.clone();
    metric.widths[0] *= 1.001;
    assert!(matches!(
        Descriptor::prepare(
            p.config(),
            &metric,
            &profiles,
            &p.g_geometry,
            Limits::default(),
            || false
        ),
        Err(NativeError::Geometry)
    ));
    let d = descriptor(&p, &profiles);
    let e = d.electric_indices()[0];
    let (component, q) = p.mesh.layout.decode(e, true);
    let axis = (component + 1) % 3;
    let row = 3 * p.mesh.layout.profile_row(axis, q[axis] + 1, true);
    profiles[row + 1] = -0.1;
    let fp: Vec<_> = profiles.iter().map(|v| *v as f32).collect();
    c = p.config();
    c.coefficients.profiles = &fp;
    assert!(matches!(
        Descriptor::prepare(
            c,
            &p.mesh,
            &profiles,
            &p.g_geometry,
            Limits::default(),
            || false
        ),
        Err(NativeError::Cpml)
    ));
    let mut changed = p.mesh.clone();
    changed.copper_loss[0] = 1.;
    assert_eq!(
        d.coefficients(&changed, &p.indices, &p.g_geometry).err(),
        Some(NativeError::Copper)
    );
}
#[test]
fn congruence_retains_off_diagonals_and_never_stamps_terminal_twice() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let (e, h) = bases(&d);
    let projection = Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || false).unwrap();
    let mut mass = vec![1.; d.dimension()];
    let mut loss = vec![0.; d.dimension()];
    mass[0] = 2.;
    loss[0] = 6.;
    let mut m = vec![0.; 16];
    let mut r = m.clone();
    projection
        .endpoint_into(&mass, &loss, &mut m, &mut r, || false)
        .unwrap();
    assert!((m[1] - 0.5).abs() < 1e-15);
    assert!((r[1] - 3.).abs() < 1e-15);
    assert_eq!(r[10], 0.);
    assert_eq!(m[2], 0.);
    let model = projection
        .admit_exact_piecewise_affine(
            &[9.5, 12.5],
            &[m.clone(), m].concat(),
            &[r.clone(), r.clone()].concat(),
            "test-original-cavity",
            [4e9, 8e9],
            ReducedLimits::default(),
        )
        .unwrap();
    assert_eq!(model.endpoint_intrinsic_loss(0), Some(r.as_slice()));
    assert_eq!((model.rank(), model.full_dimension()), (4, 4105));
}
#[test]
fn projection_rejects_bad_basis_nonfinite_budget_and_cancel() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let (mut e, h) = bases(&d);
    assert!(matches!(
        Projection::prepare(&d, &e, 2, &h, 2, 1, || false),
        Err(ProjectionError::Budget)
    ));
    assert!(matches!(
        Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || true),
        Err(ProjectionError::Cancelled)
    ));
    e[0] *= 2.;
    assert!(matches!(
        Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || false),
        Err(ProjectionError::Basis)
    ));
    e[0] = f64::NAN;
    assert!(matches!(
        Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || false),
        Err(ProjectionError::NonFinite)
    ));
}
#[test]
fn native_coefficients_require_same_port_voltage_and_pec_map() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let mut g = p.g_geometry.clone();
    g[0] *= 1.001;
    assert_eq!(
        d.coefficients(&p.mesh, &p.indices, &g).err(),
        Some(NativeError::Port)
    );
    let mut mesh = p.mesh.clone();
    mesh.pec[0] ^= 1;
    assert_eq!(
        d.coefficients(&mesh, &p.indices, &p.g_geometry).err(),
        Some(NativeError::Geometry)
    );
    let z: Vec<_> = (0..d.dimension())
        .map(|i| (i as f64 * 0.17).sin())
        .collect();
    let mut e = vec![0.; p.mesh.mass.len()];
    let mut h = vec![0.; p.mesh.sh.len()];
    let mut out = vec![0.; d.dimension()];
    d.fixed_to_native(&z, &p.mesh, &p.indices, &p.g_geometry, &mut e, &mut h)
        .unwrap();
    d.native_to_fixed(&e, &h, &p.mesh, &p.indices, &p.g_geometry, &mut out)
        .unwrap();
    assert_eq!(out, z);
}
#[test]
fn width_breakpoints_affine_midpoints_and_strict_background_binding() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let mut background = PhysicalMesh::compile(p.mesh.axes.clone(), &[], &[], &[]).unwrap();
    background.pec.clone_from(&p.mesh.pec);
    let g: Vec<_> = p
        .indices
        .iter()
        .zip(&p.g_geometry)
        .map(|(&i, &v)| v * p.mesh.mass[i].sqrt() / background.mass[i].sqrt())
        .collect();
    let material = Material {
        id: "insert-material".into(),
        epsilon_r: [6.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.005,
    };
    let solid = Solid {
        id: "insert".into(),
        material: 0,
        bounds: [-0.005, 0.005, -0.004, 0.004, 0., 0.004],
    };
    let family = WidthFamily::prepare(
        &d,
        &background,
        &g,
        &p.indices,
        &solid,
        &material,
        [9.5, 12.5],
    )
    .unwrap();
    assert_eq!(
        family.knots(),
        [
            9.5, 9.75, 10., 10.25, 10.5, 10.75, 11., 11.5, 12., 12.25, 12.5
        ]
    );
    let mut am = vec![0.; d.dimension()];
    let mut ar = am.clone();
    let mut bm = am.clone();
    let mut br = am.clone();
    let mut mm = am.clone();
    let mut mr = am.clone();
    for pair in family.knots().windows(2) {
        family.coefficients_into(pair[0], &mut am, &mut ar).unwrap();
        family.coefficients_into(pair[1], &mut bm, &mut br).unwrap();
        family
            .coefficients_into((pair[0] + pair[1]) * 0.5, &mut mm, &mut mr)
            .unwrap();
        for ((a, b), m) in am.iter().zip(&bm).zip(&mm) {
            assert!((m - (a + b) * 0.5).abs() < 3e-14);
        }
        // Original oracle uses operator-scaled loss tolerance: endpoint ties
        // can produce tiny nonzero rates in a nominally empty cell.
        let scale = ar.iter().chain(&br).fold(1f64, |a, b| a.max(b.abs()));
        for ((a, b), m) in ar.iter().zip(&br).zip(&mr) {
            assert!((m - (a + b) * 0.5).abs() < 3e-14 * scale);
        }
    }
    assert_eq!(
        family.coefficients_into(9.49, &mut mm, &mut mr),
        Err(NativeError::Geometry)
    );
    assert_eq!(
        family.coefficients_into(f64::NAN, &mut mm, &mut mr),
        Err(NativeError::Geometry)
    );
    assert!(matches!(
        WidthFamily::prepare(
            &d,
            &p.mesh,
            &p.g_geometry,
            &p.indices,
            &solid,
            &material,
            [9.5, 12.5]
        ),
        Err(NativeError::Geometry)
    ));
}

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct Counted;
thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}
fn count() {
    if TRACK.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCATIONS.try_with(|v| v.set(v.get() + 1));
    }
}
// SAFETY: Every operation delegates unchanged pointers/layouts to System.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: GlobalAlloc caller supplies the required valid layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Pointer/layout are forwarded unchanged to their allocator.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count();
        // SAFETY: GlobalAlloc caller owns this live allocation and valid size.
        unsafe { System.realloc(ptr, layout, size) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: Valid layout is forwarded to System.
        unsafe { System.alloc_zeroed(layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counted = Counted;

#[test]
fn streamed_native_residual_complete_rows_exact_model_binding_and_refusals() {
    use metaclaw_harp::whole_device::residual::{
        Limits as ResidualLimits, ResidualError, ResidualFactor,
    };
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let (e, h) = bases(&d);
    let projection = Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || false).unwrap();
    let mut background = PhysicalMesh::compile(p.mesh.axes.clone(), &[], &[], &[]).unwrap();
    background.pec.clone_from(&p.mesh.pec);
    let g: Vec<_> = p
        .indices
        .iter()
        .zip(&p.g_geometry)
        .map(|(&i, &v)| v * p.mesh.mass[i].sqrt() / background.mass[i].sqrt())
        .collect();
    let material = Material {
        id: "insert-material".into(),
        epsilon_r: [6.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 0.005,
    };
    let solid = Solid {
        id: "insert".into(),
        material: 0,
        bounds: [-0.005, 0.005, -0.004, 0.004, 0., 0.004],
    };
    let family = WidthFamily::prepare(
        &d,
        &background,
        &g,
        &p.indices,
        &solid,
        &material,
        [9.5, 12.5],
    )
    .unwrap();
    let limits = ResidualLimits {
        row_chunk: 128,
        ..ResidualLimits::default()
    };
    let factor = ResidualFactor::prepare(&projection, &family, 0, limits, || false).unwrap();
    assert_eq!(
        (
            factor.report().full_dimension,
            factor.report().columns,
            factor.report().rows,
            factor.report().blocks
        ),
        (4105, 21, 21, 33)
    );
    let mut masses = vec![];
    let mut losses = vec![];
    for &width in &family.knots()[..2] {
        let mut m = vec![0.; d.dimension()];
        let mut r = m.clone();
        family.coefficients_into(width, &mut m, &mut r).unwrap();
        let mut mr = vec![0.; 16];
        let mut rr = mr.clone();
        projection
            .endpoint_into(&m, &r, &mut mr, &mut rr, || false)
            .unwrap();
        masses.extend(mr);
        losses.extend(rr);
    }
    let model = projection
        .admit_exact_piecewise_affine(
            &family.knots()[..2],
            &masses,
            &losses,
            "operator-a",
            [4e9, 8e9],
            ReducedLimits::default(),
        )
        .unwrap();
    assert_eq!(factor.input_for(&model).unwrap().rows, 21);
    masses[0] += 0.001;
    let changed = projection
        .admit_exact_piecewise_affine(
            &family.knots()[..2],
            &masses,
            &losses,
            "operator-a",
            [4e9, 8e9],
            ReducedLimits::default(),
        )
        .unwrap();
    assert_eq!(factor.input_for(&changed).err(), Some(ResidualError::Owner));
    assert!(matches!(
        ResidualFactor::prepare(&projection, &family, 100, limits, || false),
        Err(ResidualError::Interval)
    ));
    assert!(matches!(
        ResidualFactor::prepare(
            &projection,
            &family,
            0,
            ResidualLimits {
                maximum_factor_bytes: 1,
                ..limits
            },
            || false
        ),
        Err(ResidualError::Budget)
    ));
    let mut checks = 0;
    assert!(matches!(
        ResidualFactor::prepare(&projection, &family, 0, limits, || {
            checks += 1;
            checks == 6
        }),
        Err(ResidualError::Cancelled)
    ));
    let other = descriptor(&p, &profiles);
    let other_projection = Projection::prepare(&other, &e, 2, &h, 2, 1 << 20, || false).unwrap();
    assert!(matches!(
        ResidualFactor::prepare(&other_projection, &family, 0, limits, || false),
        Err(ResidualError::Owner)
    ));
}

#[test]
fn repeated_offline_projection_reuses_buffers_without_allocating() {
    let (p, profiles) = fixture();
    let d = descriptor(&p, &profiles);
    let (e, h) = bases(&d);
    let projection = Projection::prepare(&d, &e, 2, &h, 2, 1 << 20, || false).unwrap();
    let mut mass = vec![1.; d.dimension()];
    let mut loss = vec![0.; d.dimension()];
    let mut mr = vec![0.; 16];
    let mut rr = mr.clone();
    let mut output = vec![0.; d.dimension()];
    ALLOCATIONS.with(|v| v.set(0));
    TRACK.with(|v| v.set(true));
    for i in 0..64 {
        mass[0] = 1. + i as f64 * 0.01;
        loss[0] = i as f64 * 0.02;
        projection
            .endpoint_into(&mass, &loss, &mut mr, &mut rr, || false)
            .unwrap();
        d.j_action(&mass, &mut output).unwrap();
    }
    assert_eq!(
        projection.endpoint_into(&mass, &loss, &mut mr, &mut rr, || true),
        Err(ProjectionError::Cancelled)
    );
    TRACK.with(|v| v.set(false));
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
}
