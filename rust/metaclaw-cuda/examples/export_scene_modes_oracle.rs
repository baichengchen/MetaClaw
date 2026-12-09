//! CPU-only export for independent original-native local-mode comparison.
//! Reads the future general scene mode contract, without CUDA context/dispatch.
use metaclaw_cuda::artifact::write_json;
use metaclaw_harp::{
    direct::{Direct, Port, State},
    local_coupling::hybrid::Hybrid,
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn state(s: &State) -> Value {
    let complex = |v: &[metaclaw_harp::observe::Complex64]| {
        v.iter().map(|x| [x.re, x.im]).collect::<Vec<_>>()
    };
    json!({"e":s.e,"h":s.h,"he":s.he,"hh":s.hh,
        "port":s.port,"dft":complex(&s.port_dft),"history":s.history,
        "skin_state":s.copper,"obs_dft":complex(&s.observer_dft),
        "obs_samples":s.observer_samples,"mon_dft":complex(&s.surface_dft)})
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: export_scene_modes_oracle REQUEST FORWARD_INDEX NEW_OUTPUT".into());
    }
    let out = Path::new(&args[3]);
    std::fs::create_dir(out)?;
    let started = Instant::now();
    let request: Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let (scene, policy) = metaclaw_harp::scene::ScenePlan::from_mode_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let index: usize = args[2].parse()?;
    let prepared = scene.prepare_forward(index)?;
    let local_prepared =
        metaclaw_harp::scene::modes::PreparedModes::prepare(&prepared, &policy, None)?;
    let plan = local_prepared.plan_with_storage(false)?;
    let maps = plan
        .project(local_prepared.basis(), local_prepared.rank())
        .map_err(|e| format!("{e:?}"))?;
    let c = plan.config();
    let Port::RankOne { indices, g } = c.port else {
        return Err("rank-one required".into());
    };
    let mesh = &prepared.mesh;
    let obs = c.observer;
    let empty: &[f64] = &[];
    let empty_ids: &[usize] = &[];
    let empty_bool: &[bool] = &[];
    let local_g: Vec<_> = local_prepared
        .source_geometry()
        .iter()
        .map(|&x| x as f32)
        .collect();
    let arrays = json!({"layout":c.layout.v,"widths":c.coefficients.widths,"sh":c.coefficients.sh,"ie":c.coefficients.ie,
        "ca":c.coefficients.ca,"cb":c.coefficients.cb,"profiles":c.coefficients.profiles,"pec":c.coefficients.pec,
        "indices":indices,"g":g,"pulse":c.pulse,"direct_pulse":prepared.config().pulse,"frequencies":c.frequencies,
        "skin_indices":empty_ids,"skin_alpha":empty,"skin_beta":empty,"skin_coupling":empty,
        "obs_offsets":obs.map_or(empty_ids,|o|o.offsets),"obs_indices":obs.map_or(empty_ids,|o|o.indices),
        "obs_coefficients":obs.map_or(empty,|o|o.coefficients),"obs_magnetic":obs.map_or(empty_bool,|o|o.magnetic),
        "obs_frequencies":obs.map_or(empty,|o|o.frequencies),
        "mon_indices":empty_ids,"mon_magnetic":empty_bool,"mon_scales":empty,"local_g":local_g});
    let local = json!({"local_indices":plan.electric_indices(),"local_h":plan.magnetic_indices(),"local_c":plan.curl(),
        "inverse":plan.operator().inverse(),"old_action":plan.operator().old_action(),"schur_matrix":plan.operator().schur()});
    let maps_value = json!({"basis":maps.basis(),"old_map":maps.old_map(),"h_map":maps.magnetic_map(),"source_map":maps.source_map()});
    let mut direct = Direct::new({
        let mut c = prepared.config();
        c.packed_cpml = false;
        c
    })
    .map_err(|e| format!("{e:?}"))?;
    direct
        .advance(scene.steps_per_forward())
        .map_err(|e| format!("{e:?}"))?;
    let mut hybrid = Hybrid::new(&plan, None).map_err(|e| format!("{e:?}"))?;
    hybrid
        .advance(scene.steps_per_forward())
        .map_err(|e| format!("{e:?}"))?;
    let mut reduced = Hybrid::new(&plan, Some(&maps)).map_err(|e| format!("{e:?}"))?;
    reduced
        .advance(scene.steps_per_forward())
        .map_err(|e| format!("{e:?}"))?;
    let result = json!({"schema":"metaclaw.scene-local-native-oracle-input/1","dt":c.dt,"steps":scene.steps_per_forward(),"ne":c.layout.count(true),"nh":c.layout.count(false),
        "local_states":plan.electric_indices().len(),"rank":maps.rank(),"node_stars":policy.nodes(),"arrays":arrays,"local":local,"maps":maps_value,
        "metrics":{"axes":mesh.axes,"widths":mesh.widths,"sh":mesh.sh,"ie":mesh.ie,"loss":mesh.loss,"source":local_prepared.source_geometry()},
        "rust":{"direct":state(direct.state()),"hybrid":state(hybrid.state()),"reduced":state(reduced.state()),"reduced_state":reduced.reduced_state()},
        "elapsed_s":started.elapsed().as_secs_f64(),"request":request,"forward_index":index,"scope":"general scene compiler/local mode caller; CPU arithmetic only; no physical/installed/GPU claim"});
    write_json(&out.join("fixture.json"), &result)?;
    println!(
        "{}",
        json!({"output":out,"local_states":plan.electric_indices().len(),"rank":maps.rank(),"cpu_steps":3*scene.steps_per_forward(),"gpu_dispatches":0})
    );
    Ok(())
}
