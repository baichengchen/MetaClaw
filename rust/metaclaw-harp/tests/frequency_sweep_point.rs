//! Arithmetic-only comparison to the small CPU FP64 Direct fixture.
use metaclaw_harp::{
    copper_edit::{
        C64,
        harmonic::{HarmonicExecutor, Preconditioner, SolveOptions},
    },
    frequency_sweep::point::PreparedPoint,
    scene::ScenePlan,
};
use serde_json::{Value, json};

fn input() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"physical-test","revision":0,"name":"PEC compiler regression","units":"m","provenance":{"scope":"unqualified small algebra fixture"},
        "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.,"loss":{"kind":"conductivity","sigma_s_m":0.01}}],
        "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.005,0.002,0.005,0.002,0.004]}],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]},
            {"id":"safe","kind":"sheet","role":"design","bounds_m":[0.005,0.006,0.004,0.005,0.004,0.004]},
            {"id":"short","kind":"sheet","role":"design","bounds_m":[0.002,0.003,0.003,0.004,0.004,0.004]}],
        "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
        "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}

#[test]
fn point_polish_refuses_multiport_and_wave_port_scenes() {
    let baseline = input();
    let settings = json!({"duration_ns":20.0});
    let prepared = ScenePlan::from_request(&baseline, None, &settings)
        .unwrap()
        .prepare_forward_f64(0)
        .unwrap();
    let mut multi = baseline.clone();
    let mut second = multi["ports"][0].clone();
    second["id"] = json!("P2");
    multi["ports"].as_array_mut().unwrap().push(second);
    let mut wave = baseline;
    wave["ports"][0]["type"] = json!("wave");
    for scene in [multi, wave] {
        let case = json!({"scene": scene, "settings": settings});
        assert_eq!(
            PreparedPoint::scene_context(&case, &prepared).err().unwrap().message,
            "Frequency sweep supports exactly one lumped resistive port."
        );
    }
}

#[test]
fn point_polish_refuses_boundary_operators_outside_the_harmonic_pencil() {
    let baseline = input();
    let settings = json!({"duration_ns":20.0});
    let prepared = ScenePlan::from_request(&baseline, None, &settings)
        .unwrap()
        .prepare_forward_f64(0)
        .unwrap();
    let mut symmetry = baseline.clone();
    symmetry["symmetry"] = json!({"plane":"x_low","kind":"electric"});
    let mut pmc = baseline;
    pmc["boundary"] = json!({"type":"faces","faces":{"x_low":"pmc"}});
    for scene in [symmetry, pmc] {
        let case = json!({"scene": scene, "settings": settings});
        assert_eq!(
            PreparedPoint::scene_context(&case, &prepared).err().unwrap().message,
            "Frequency polish does not support symmetry planes or magnetic walls."
        );
    }
}

#[test]
fn port_identity_and_transient_dft_match_harmonic_pencil() {
    // The original small substrate-only scene leaves a narrow late field.
    // Use a homogeneous conductivity control for the zero-endpoint identity.
    let mut scene = input();
    scene["materials"][0]["epsilon_r"] = json!(1.0);
    scene["materials"][0]["loss"]["sigma_s_m"] = json!(0.1);
    let settings = json!({"duration_ns":20.0});
    let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
    let mut prepared = plan.prepare_forward_f64(0).unwrap();
    // Install the same homogeneous background loss in both arithmetic
    // owners. The scene compiler reserves the outer cells for CPML and
    // refuses a geometry box covering them.
    let loss = 0.1 / metaclaw_harp::physical::EPS0;
    prepared.mesh.loss.fill(loss);
    let half = 0.5 * prepared.dt * loss;
    prepared.ca.fill((1.0 - half) / (1.0 + half));
    prepared.cb.fill(prepared.dt / (1.0 + half));
    let case = json!({"scene":scene,"settings":settings});
    let ctx = PreparedPoint::scene_context(&case, &prepared).unwrap();
    let native = HarmonicExecutor::from_context(&ctx).unwrap();
    let frequencies = [1e9, 2e9, 3e9];
    let mut stepper = prepared.direct(256 << 20).unwrap();
    let mut accum: Vec<_> = frequencies
        .iter()
        .map(|_| vec![C64::default(); prepared.mesh.layout.count(true)])
        .collect();
    let mut source = [C64::default(); 3];
    let mut peak_e = 0.0_f64;
    let mut port_identity = 0.0_f64;
    let mut peak_source = 0.0_f64;
    for (i, &drive) in prepared.pulse.iter().enumerate() {
        stepper.advance(1, || false).unwrap();
        let state = stepper.state();
        peak_e = state.e.iter().fold(peak_e, |a, b| a.max(b.abs()));
        let [v, current, s] = state.history[i];
        port_identity = port_identity.max((v + 50.0 * current - s).abs());
        peak_source = peak_source.max(s.abs());
        for (k, &f) in frequencies.iter().enumerate() {
            let angle = -std::f64::consts::TAU * f * prepared.dt;
            let phase = C64::from_polar(1.0, angle * (i + 1) as f64);
            source[k] += drive * C64::from_polar(1.0, angle * (i as f64 + 0.5));
            for (sum, &value) in accum[k].iter_mut().zip(&state.e) {
                *sum += value * phase;
            }
        }
    }
    assert!(
        port_identity <= 1e-14 * peak_source,
        "port identity {port_identity:e}"
    );
    let final_e = stepper
        .state()
        .e
        .iter()
        .map(|x| x.abs())
        .fold(0.0, f64::max);
    eprintln!("Relative final E: {}", final_e / peak_e);
    assert!(final_e <= 1e-12 * peak_e);
    for (i, &f) in frequencies.iter().enumerate() {
        let point = PreparedPoint::from_context(&ctx, f, 10000).unwrap();
        let x0 = point.reduced_from_native(&accum[i], source[i]).unwrap();
        let residual = point.relative_residual(&point.rhs, &x0).unwrap();
        let wrong: Vec<_> = x0
            .iter()
            .map(|&z| z * C64::from_polar(1.0, point.omega * prepared.dt))
            .collect();
        let wrong_residual = point.relative_residual(&point.rhs, &wrong).unwrap();
        let (wd, c) = native.symbols(point.omega).unwrap();
        for (local, &free) in point.local.iter().zip(&point.free) {
            assert!((*local - C64::new(-1.0, (c / wd) * prepared.mesh.loss[free])).norm() <= 1e-15);
        }
        let controls = SolveOptions {
            rtol: 1e-12,
            max_dimension: 10000,
            max_cycles: 100,
            restart: 120,
            ..SolveOptions::default()
        };
        let solved = native
            .solve(
                point.omega,
                &point.rhs,
                Preconditioner::Jacobi,
                &controls,
                Some(&x0),
            )
            .unwrap();
        let point_s = point
            .s11(&solved.solution.expect("tiny harmonic solve"))
            .unwrap();
        let dft = &stepper.state().port_dft[i * 3..i * 3 + 3];
        let v = C64::new(dft[0].re, dft[0].im);
        let ri = 50.0 * C64::new(dft[1].re, dft[1].im);
        let time_s = (v - ri) / (v + ri);
        eprintln!(
            "f={f:e} true={residual:e} wrong={wrong_residual:e} S error={:e}",
            (point_s - time_s).norm()
        );
        assert!(residual <= 1e-9);
        assert!(wrong_residual >= 1e-3);
        assert!((point_s - time_s).norm() <= 1e-8);
    }
}
