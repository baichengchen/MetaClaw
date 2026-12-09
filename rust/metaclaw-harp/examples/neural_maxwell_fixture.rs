//! Test-only FP64 coefficients/operator exporter. No propagation or GPU dispatch.
use metaclaw_harp::{
    copper_edit::{
        C64,
        operator::{CompiledMesh, OperatorContext, PortMode, assemble_operator},
        sparse::Csr,
    },
    port_models::{self, PortMesh, mode::compile_mode},
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs::OpenOptions, io::Write, path::Path};

const SOURCE: &str = include_str!("../tests/fixtures/rust_pec_modal_coupon.json");
fn complex(v: &[C64]) -> Value {
    json!(v.iter().map(|z| [z.re, z.im]).collect::<Vec<_>>())
}
fn csr(m: &Csr<C64>) -> Value {
    json!({"shape":[m.nrows,m.ncols],"indptr":m.indptr,"indices":m.indices,"data":complex(&m.data),"dtype":"complex128"})
}
fn coefficient_settings(source: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    if *source != serde_json::from_str::<Value>(SOURCE)? {
        return Err("exact frozen fixture source required".into());
    }
    let mut settings = source["request"]["settings"].clone();
    if settings["power_outputs"] != true {
        return Err("expected retained unused power-output request".into());
    }
    settings["power_outputs"] = json!(false);
    Ok(settings)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("neural_maxwell_fixture FROZEN_INPUT NEW_OUTPUT_DIR".into());
    }
    if std::fs::metadata(&args[1])?.len() > 64 << 10 {
        return Err("fixture input byte admission".into());
    }
    let source: Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    if source != serde_json::from_str::<Value>(SOURCE)? {
        return Err("exact frozen fixture source required".into());
    }
    let request = &source["request"];
    // Original prepared() compiled equation coefficients, never power monitors.
    // Keep the complete original source in the artifact; this one output-only
    // projection does not relax the public forward's flux-clearance gate.
    let preparation_settings = coefficient_settings(&source)?;
    // The public scene contract is not extended. Compose its existing legacy
    // preparation with the existing standalone exact single-trace compiler.
    let mut preparation_scene = request["scene"].clone();
    preparation_scene["ports"][0]["representation"] = json!(port_models::LEGACY);
    let plan = ScenePlan::from_request(
        &preparation_scene,
        request.get("candidate").filter(|value| !value.is_null()),
        &preparation_settings,
    )
    .map_err(|error| format!("scene source admission: {error}"))?;
    let p = plan
        .prepare_forward_f64(0)
        .map_err(|error| format!("FP64 coefficient preparation: {error}"))?;
    if p.dt.to_bits()
        != source["expected_dt"]
            .as_f64()
            .ok_or("missing frozen clock")?
            .to_bits()
        || p.mesh.axes.iter().map(Vec::len).collect::<Vec<_>>() != vec![15, 13, 11]
        || p.copper.is_some()
        || p.distributed.is_some()
        || p.mesh.mass.len() > 8192
    {
        return Err("frozen clock/geometry/physics admission differs".into());
    }
    let mode = compile_mode::<f64>(
        &request["scene"]["ports"][0],
        &PortMesh::from_physical(&p.mesh, &p.indices),
        &p.cb,
        &p.g,
        &p.ca,
        p.dt,
        &[],
        &[],
    )?
    .ok_or("missing exact modal trace")?;
    let context = OperatorContext {
        case: request.clone(),
        mesh: CompiledMesh::from_physical(&p.mesh, p.indices.clone(), p.g.clone()),
        dt: p.dt,
        frequency: 2.45e9,
        profiles: p.profiles.clone(),
        g: p.g.clone(),
        port_mode: Some(PortMode {
            u: mode.u.clone(),
            zero_indices: mode.zero_indices.clone(),
        }),
        copper_surface: None,
        distributed_port: None,
        cpml: json!({"pml_cells":2}),
        source: "frozen original diagnostic coupon".into(),
        material_law: json!({"kind":"declared_nondispersive_conductivity"}),
        surface: None,
        field_plan: None,
        timings: Default::default(),
    };
    let op = assemble_operator(&context)?;
    let lift = op.lift.to_complex();
    let pc = op.ch.matmul(&lift);
    let pe = lift.transpose().matmul(&op.ce);
    let g = op.projected_g.as_ref().ok_or("missing rank-one source")?;
    let factor = C64::new(0., op.cosine / op.omega);
    // Squared orthonormal lift weights, in original full-edge row order.
    let mut projected_loss = vec![C64::new(0., 0.); op.n()];
    for (row, loss) in op.loss.iter().enumerate() {
        for k in op.lift.indptr[row]..op.lift.indptr[row + 1] {
            projected_loss[op.lift.indices[k]] += loss * (op.lift.data[k] * op.lift.data[k]);
        }
    }
    let local: Vec<C64> = projected_loss
        .iter()
        .map(|loss| C64::new(-1., 0.) + factor * loss)
        .collect();
    let port_factor = C64::new(0., op.cosine / (op.omega * 50.));
    let diagonal = op.matrix.diagonal();
    let floor = diagonal.iter().map(|z| z.norm()).fold(0., f64::max) * f64::EPSILON;
    let scale: Vec<f64> = diagonal
        .iter()
        .map(|z| 1. / z.norm().max(floor.max(f64::MIN_POSITIVE)).sqrt())
        .collect();
    let mut cpml = vec![false; context.mesh.ne()];
    for (&col, z) in op.hh.indices.iter().zip(&op.hh.data) {
        if *z != C64::new(0., 0.) {
            cpml[col] = true;
        }
    }
    for row in 0..op.he.nrows {
        if op.he.data[op.he.indptr[row]..op.he.indptr[row + 1]]
            .iter()
            .any(|z| *z != C64::new(0., 0.))
        {
            cpml[row % context.mesh.ne()] = true;
        }
    }
    let mut protected = vec![false; op.n()];
    for (row, &active) in cpml.iter().enumerate() {
        if active {
            for k in op.lift.indptr[row]..op.lift.indptr[row + 1] {
                if op.lift.data[k] != 0. {
                    protected[op.lift.indices[k]] = true;
                }
            }
        }
    }
    let protected_indices: Vec<usize> = (0..op.n())
        .filter(|&i| protected[i] || g[i] != 0.)
        .collect();
    // Finite algebra control, not an independent physics comparison.
    let x: Vec<C64> = (0..op.n())
        .map(|i| C64::new((i as f64 * 0.13).sin(), (i as f64 * 0.17).cos()))
        .collect();
    let assembled = op.matrix.matvec_c(&x);
    let curl = pe.matvec_c(&pc.matvec_c(&x));
    let dot: C64 = g.iter().zip(&x).map(|(a, b)| *b * *a).sum();
    let mut maximum_ratio = 0f64;
    for i in 0..op.n() {
        let actual = curl[i] / op.omega.powi(2) + local[i] * x[i] + port_factor * g[i] * dot;
        let bound = 2e-11 + 2e-13 * assembled[i].norm();
        let ratio = (actual - assembled[i]).norm() / bound;
        maximum_ratio = maximum_ratio.max(ratio);
    }
    let matrices: BTreeMap<&str, Value> = [
        ("ch", csr(&op.ch)),
        ("ce", csr(&op.ce)),
        ("hh", csr(&op.hh)),
        ("he", csr(&op.he)),
        ("lift", csr(&lift)),
        ("projected_ch", csr(&pc)),
        ("projected_ce", csr(&pe)),
        ("matrix", csr(&op.matrix)),
    ]
    .into();
    if matrices
        .values()
        .any(|v| v["data"].as_array().is_none_or(|a| a.len() > 1_000_000))
    {
        return Err("fixture nnz admission".into());
    }
    let result = json!({"schema":"metaclaw.neural-maxwell-rust-fixture/1","source":source,"precision":"float64","native_dispatches":0,"physical_qualified":false,
        "compiler":"Rust ScenePlan::prepare_forward_f64 + compile_mode<f64> + assemble_operator; original APIs",
        "coefficient_preparation_settings":preparation_settings,
        "output_projection":{"changed_settings":["power_outputs"],"original_power_outputs":true,"prepared_power_outputs":false,"propagation":false,"power_output_claim":false},
        "dt":p.dt,"frequency":op.frequency,"theta":op.theta,"omega":op.omega,"cosine":op.cosine,"port_factor":[port_factor.re,port_factor.im],
        "ne":context.mesh.ne(),"nh":context.mesh.nh(),"dimension":op.n(),"scene":request["scene"],"matrices":matrices,
        "geometry":{"axes":p.mesh.axes,"layout":p.mesh.layout.v,"ie":p.mesh.ie,"sh":p.mesh.sh,"pec":p.mesh.pec,"mass":p.mesh.mass,"widths":p.mesh.widths,"copper_loss":p.mesh.copper_loss,"dielectric_loss":p.mesh.dielectric_loss},
        "ca":p.ca,"cb":p.cb,"cpml_profiles":p.profiles,"port_indices":p.indices,"port_mode":{"u":mode.u,"zero_indices":mode.zero_indices},
        "loss":complex(&op.loss),"g":g,"rhs":complex(&op.rhs),"local":complex(&local),"diagonal":complex(&diagonal),"scale":scale,
        "cpml_mask":cpml,"skin_mask":vec![false;context.mesh.ne()],"protected_indices":protected_indices,
        "skin_tables":{"indices":[],"poles_per_s":[],"coupling":[],"coupling_shape":[0,0],"compiler_copper_surface_present":false},
        "algebra_control":{"rtol":2e-13,"atol":2e-11,"maximum_bound_ratio":maximum_ratio,"passed":maximum_ratio<=1.}});
    let bytes = serde_json::to_vec(&result)?;
    if bytes.len() > 64 << 20 {
        return Err("fixture byte admission".into());
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir(out)?;
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(out.join("FIXTURE.json"))?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    println!(
        "{}",
        json!({"status":if maximum_ratio<=1. {"exported_only"}else{"exported_refused"},"bytes":bytes.len(),"native_dispatches":0,"algebra_control":result["algebra_control"]})
    );
    if maximum_ratio > 1. {
        return Err(
            "original factored/assembled gate failed; complete raw fixture retained".into(),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_output_only_projection_preserves_all_other_source_fields() {
        let source: Value = serde_json::from_str(SOURCE).unwrap();
        let projected = coefficient_settings(&source).unwrap();
        let mut expected = source["request"]["settings"].clone();
        expected["power_outputs"] = json!(false);
        assert_eq!(projected, expected);
        assert_eq!(source, serde_json::from_str::<Value>(SOURCE).unwrap());
    }
    #[test]
    fn changed_physics_or_unrelated_settings_cannot_enter_projection() {
        for (path, value) in [
            ("dt_scale", json!(0.5)),
            ("use_graph", json!(false)),
            ("unrecognized", json!(true)),
        ] {
            let mut source: Value = serde_json::from_str(SOURCE).unwrap();
            source["request"]["settings"][path] = value;
            assert!(coefficient_settings(&source).is_err());
        }
        let mut source: Value = serde_json::from_str(SOURCE).unwrap();
        source["request"]["scene"]["materials"][0]["epsilon_r"] = json!(2.58);
        assert!(coefficient_settings(&source).is_err());
    }
}
