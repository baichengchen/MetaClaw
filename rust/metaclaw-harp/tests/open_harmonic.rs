use metaclaw_harp::{
    copper_edit::{C64, sparse::norm2},
    incident_direct::{Budget, PlaneSource, TfsfDirect},
    physical::{PhysicalMesh, open_harmonic::OpenHarmonic},
};
#[test]
fn harmonic_cpml_matches_actual_staggered_tfsf_vacuum_runner() {
    let n = 12;
    let dx = 0.0005;
    let mesh = PhysicalMesh::compile(
        core::array::from_fn(|_| (0..=n).map(|i| i as f64 * dx).collect()),
        &[],
        &[],
        &[],
    )
    .unwrap();
    let dt = 0.8 * mesh.cfl_limit();
    let frequency = 60e9;
    let mut run = TfsfDirect::new(
        &mesh,
        dt,
        1,
        PlaneSource {
            frequency_hz: frequency,
            electric_peak_v_m: 1.,
            phase_origin_z_m: 0.,
            bounds: [[3. * dx, 9. * dx]; 3],
        },
        Budget {
            max_cells: n * n * n,
            max_steps: 100,
            max_bytes: 64 << 20,
        },
    )
    .unwrap();
    let mut fe = vec![C64::new(0., 0.); mesh.ie.len()];
    let mut fh = vec![C64::new(0., 0.); mesh.sh.len()];
    for &(i, z) in run.electric_source_corrections() {
        assert_eq!(mesh.loss[i], 0.);
        fe[i] = z.conj() / dt;
    }
    for &(i, z) in run.magnetic_source_corrections() {
        fh[i] = z.conj() / dt;
    }
    let operator = OpenHarmonic::new(
        &mesh,
        dt,
        frequency,
        run.physical_coefficients().profiles,
        5000,
        64 << 20,
        80,
        100,
    )
    .unwrap();
    let solution = operator.solve(&fe, &fh, 1e-9).unwrap();
    run.advance(37).unwrap();
    let omega = std::f64::consts::TAU * frequency;
    let ep = C64::from_polar(1., omega * 37. * dt);
    let hp = C64::from_polar(1., omega * 36.5 * dt);
    let eerror = solution
        .electric
        .iter()
        .zip(run.electric())
        .map(|(p, v)| C64::new((p * ep).re - v, 0.))
        .collect::<Vec<_>>();
    let herror = solution
        .magnetic
        .iter()
        .zip(run.magnetic())
        .map(|(p, v)| C64::new((p * hp).re - v, 0.))
        .collect::<Vec<_>>();
    let e = norm2(&eerror) / norm2(&solution.electric);
    let h = norm2(&herror) / norm2(&solution.magnetic);
    println!(
        "open harmonic residual={} electric parity={e} magnetic parity={h}",
        solution.relative_residual
    );
    assert!(e < 2e-8 && h < 2e-8);
}
