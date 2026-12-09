//! Dispersive duration and thin-Hodge synthetic checks; no physical qualification.
use metaclaw_harp::{
    Layout, YeeCoefficients,
    direct::{Config, Direct, Port, Threads},
    dispersive::DebyePole,
    dispersive_scene::PreparedDispersion,
    scene::ScenePlan,
};
use serde_json::{Value, json};

fn scene() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"ds-thin","revision":0,"name":"thin dispersion arithmetic","units":"m","provenance":{"scope":"synthetic arithmetic fixture"},
    "materials":[{"id":"substrate","epsilon_r":3.2,"mu_r":1.0,"loss":{"kind":"debye","poles":[{"delta_epsilon":0.5,"tau_seconds":1e-10}]}}],
    "dielectrics":[{"id":"board","material_id":"substrate","bounds_m":[0.002,0.008,0.002,0.008,0.002,0.004]}],
    "conductors":[{"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.008,0.002,0.003,0.004,0.004]},
    {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.008,0.004,0.008,0.004,0.004]}],
    "initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,
    "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
    "sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],
    "integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],
    "frequencies_hz":[1e9,2e9,3e9],"targets":[{"id":"band","start_hz":1e9,"stop_hz":3e9,"max_s11_db":-10,"weight":1}],
    "mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}

#[test]
fn copper_edit_uses_the_direct_polarization_current_on_interface_and_bulk_edges() {
    use metaclaw_harp::copper_edit::{
        C64, harmonic::HarmonicExecutor, operator::assemble_operator, toggle,
    };
    use metaclaw_harp::dispersive::{AdePole, advance_polarization64};

    let mut scene = scene();
    scene["materials"][0]["loss"]["poles"] = json!([
        {"delta_epsilon":0.4,"tau_seconds":1e-12},
        {"delta_epsilon":0.8,"tau_seconds":3e-11}
    ]);
    let case = json!({"scene":scene, "settings":{"duration_ns":0.02}});
    let direct = ScenePlan::from_request(&case["scene"], None, &case["settings"])
        .unwrap().prepare_forward_f64(0).unwrap();
    let poles = direct.dispersive.as_ref().unwrap();
    // Select edges by their compiled overlap weight, including a partial cell.
    let rows = 0..poles.indices.len();
    let weight = |r: &usize| poles.b[poles.offsets[*r]];
    let order = |x: &usize, y: &usize| weight(x).total_cmp(&weight(y));
    let interface = rows.clone().min_by(order).unwrap();
    let bulk = rows.max_by(order).unwrap();
    assert!(weight(&interface) < weight(&bulk));

    for frequency in [1e9, 3e9] {
        let context = toggle::operator_context(&case, frequency).unwrap();
        let operator = assemble_operator(&context).unwrap();
        let angle = std::f64::consts::TAU * frequency * direct.dt;
        let z = C64::new(angle.cos(), angle.sin());
        for row in [interface, bulk] {
            let indices = poles.offsets[row]..poles.offsets[row + 1];
            let coeff: Vec<_> = indices.map(|k| AdePole { a: poles.a[k], b: poles.b[k] }).collect();
            let mut real = vec![0.; coeff.len()];
            let mut imag = real.clone();
            let mut e = C64::new(1., 0.);
            // Drive both quadratures through the time-domain recurrence to
            // steady state. Read the last difference of P on the midpoint clock.
            for _ in 0..(40. * 3e-11 / direct.dt).ceil() as usize {
                let next = z * e;
                advance_polarization64(e.re, next.re, &coeff, &mut real);
                advance_polarization64(e.im, next.im, &coeff, &mut imag);
                e = next;
            }
            let old_p = C64::new(real.iter().sum(), imag.iter().sum());
            let next = z * e;
            advance_polarization64(e.re, next.re, &coeff, &mut real);
            advance_polarization64(e.im, next.im, &coeff, &mut imag);
            let new_p = C64::new(real.iter().sum(), imag.iter().sum());
            let current = (new_p - old_p) / (direct.dt * 0.5 * (e + next));
            let edge = poles.indices[row];
            let observed = operator.loss[edge] - direct.mesh.loss[edge];
            assert!((observed - current).norm() <= 1e-10 * current.norm());
        }
        // Both harmonic entry points must apply the same constitutive term.
        let pencil = HarmonicExecutor::from_context_bounded(&context, 20_000).unwrap();
        let vector: Vec<_> = (0..operator.n()).map(|k| C64::new((k % 7) as f64, -0.5)).collect();
        let explicit = operator.matrix.matvec_c(&vector);
        let composed = pencil.apply(std::f64::consts::TAU * frequency, &vector).unwrap();
        for (q, p) in explicit.iter().zip(composed) {
            assert!((q - p).norm() <= 1e-8 * (1. + q.norm()));
        }
    }
}

#[test]
fn thin_hodge_preserves_dimensionless_poles_in_both_precisions() {
    let s = scene();
    let plain = json!({"duration_ns":0.02,"dt_scale":0.1});
    let thin = json!({"duration_ns":0.02,"dt_scale":0.1,
        "thin_conductor_edges":{"method":"singular_hodge_v1","radius_m":0.0015}});
    let a = ScenePlan::from_request(&s, None, &plain)
        .unwrap()
        .prepare_forward(0)
        .unwrap();
    let plan = ScenePlan::from_request(&s, None, &thin).unwrap();
    let b = plan.prepare_forward(0).unwrap();
    let c = plan.prepare_forward_f64(0).unwrap();
    assert!(a.mesh.mass.iter().zip(&b.mesh.mass).any(|(x, y)| x != y));
    assert_eq!(a.dispersive, b.dispersive);
    assert_eq!(b.dispersive, c.dispersive);
    let mut e = b.direct(Threads::exact(1).unwrap()).unwrap();
    e.advance(4).unwrap();
    assert!(e.is_finite());
}

#[test]
fn automatic_duration_accepts_poles_and_prepares_one_forward() {
    let plan = ScenePlan::from_request(&scene(),None,&json!({
        "duration_ns":0.1, "automatic_duration":{"min_ns":0.01,"initial_ns":0.02,"max_ns":0.1,"check_window_ns":0.01,"minimum_cycles":0.01}
    })).unwrap();
    assert_eq!(plan.forward_count(), 1);
    assert!(plan.automatic_duration().is_some());
    assert!(plan.prepare_forward(0).unwrap().dispersive.is_some());
}

#[test]
fn stored_pole_energy_matches_independent_scalar_debye_recurrence() {
    let l = Layout::new([2, 2, 2]).unwrap();
    let (ne, nh) = (l.count(true), l.count(false));
    let dt = 0.02;
    let pole = DebyePole {
        delta_epsilon: 0.7,
        tau_seconds: 0.13,
    }
    .coefficients(dt)
    .unwrap();
    let inv = 1.0 / (1.0 + pole.b);
    let d = PreparedDispersion {
        indices: vec![0],
        offsets: vec![0, 1],
        a: vec![pole.a],
        b: vec![pole.b],
        inverse_denominator: vec![inv],
    };
    let widths = vec![1.; 6];
    let sh = vec![0.; nh];
    let ie = vec![1.; ne];
    let mut ca = vec![1f32; ne];
    let mut cb = vec![dt as f32; ne];
    ca[0] = ((1. - pole.b) * inv) as f32;
    cb[0] = (dt * inv) as f32;
    let profiles: Vec<f32> = (0..l.profile_rows()).flat_map(|_| [1., 0., 1.]).collect();
    let pec = vec![0; ne];
    let pulse = [0.3, 0.7, -0.2, 0.0, 0.1, 0.0, 0.0, 0.0];
    let f = [1.];
    let config = Config {
        layout: l,
        coefficients: YeeCoefficients {
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
        },
        dt,
        pulse: &pulse,
        frequencies: &f,
        resistance: 1.5,
        port: Port::RankOne {
            indices: &[0],
            g: &[1.],
        },
        copper: None,
        observer: None,
        surface: None,
        packed_cpml: false,
        lumped_elements: &[],
    };
    let mut solver = Direct::with_dispersion(config, &d, Threads::exact(1).unwrap()).unwrap();
    let (mut e, mut p) = (0., 0.);
    for source in pulse {
        let next = ((1. - pole.b - dt / 3.) * e + (1. - pole.a) * p + dt * source / 1.5)
            / (1. + pole.b + dt / 3.);
        p = pole.a * p + pole.b * (next + e);
        e = next;
        solver.advance(1).unwrap();
        let expected = 0.5 * p * p / 0.7;
        assert!((solver.polarization_energy() - expected).abs() <= 2e-6 * expected.max(1e-30));
    }
    solver.reset();
    assert_eq!(solver.polarization_energy(), 0.);
}

#[test]
fn thin_edge_loss_tangent_uses_legacy_forwards_with_one_note() {
    let mut s = scene();
    s["materials"][0]["loss"] = json!({"kind":"loss_tangent","tan_delta":0.02});
    let mut settings = json!({"duration_ns":0.02,"dt_scale":0.1});
    let default = ScenePlan::from_request(&s, None, &settings).unwrap();
    assert_eq!(default.forward_count(), 1);
    assert_eq!(default.resource()["material_models"][0]["used_model"], "djordjevic_sarkar");
    assert!(default.resource().get("notes").is_none());
    assert!(default.prepare_forward(0).unwrap().dispersive.is_some());

    settings["thin_conductor_edges"] = json!({"method":"singular_hodge_v1","radius_m":0.0015});
    let thin = ScenePlan::from_request(&s, None, &settings).unwrap();
    assert_eq!(thin.forward_count(), default.frequencies().len());
    assert_eq!(thin.resource()["material_models"][0]["requested_model"], "default");
    assert_eq!(thin.resource()["material_models"][0]["used_model"], "per_frequency");
    assert_eq!(thin.resource()["notes"],
        json!(["Thin-edge correction uses one solve per frequency for loss-tangent materials."]));

    s["materials"][0]["loss"]["model"] = json!("per_frequency");
    let legacy = ScenePlan::from_request(&s, None, &settings).unwrap();
    for f in 0..thin.forward_count() {
        let forward = thin.prepare_forward(f).unwrap();
        let legacy_forward = legacy.prepare_forward(f).unwrap();
        assert!(forward.dispersive.is_none());
        assert_eq!(forward.frequencies, legacy_forward.frequencies);
        assert_eq!(forward.material_conductivities, legacy_forward.material_conductivities);
        assert_eq!(forward.ca, legacy_forward.ca);
        assert_eq!(forward.cb, legacy_forward.cb);
    }
}
