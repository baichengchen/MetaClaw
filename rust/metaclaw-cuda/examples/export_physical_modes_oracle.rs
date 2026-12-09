//! CPU-only export for independent original-native local-mode comparison.
//! Reuses the retained 16^3 physical fixture, without CUDA context/dispatch.
use metaclaw_cuda::artifact::write_json;
use metaclaw_harp::{
    direct::{Direct, Port, State},
    local_coupling::hybrid::Hybrid,
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};
#[path = "support/rank_one_fixture.rs"]
mod fixture;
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
    if args.len() != 2 {
        return Err("usage: export_physical_modes_oracle NEW_OUTPUT".into());
    }
    let out = Path::new(&args[1]);
    std::fs::create_dir(out)?;
    let started = Instant::now();
    let prepared = fixture::physical(0.5e-12, 256, Some(&[[8, 8, 8]]))?;
    let plan = prepared.plan().map_err(|e| format!("{e:?}"))?;
    let choice = plan
        .operator()
        .select_basis(true)
        .map_err(|e| format!("{e:?}"))?;
    if plan.electric_indices().len() != 8 || choice.rank() != 7 {
        return Err("retained physical dimension changed".into());
    }
    let maps = choice.maps().map_err(|e| format!("{e:?}"))?;
    let c = plan.config();
    let Port::RankOne { indices, g } = c.port else {
        return Err("rank-one required".into());
    };
    let cu = c.copper.ok_or("copper required")?;
    let obs = c.observer.ok_or("observer required")?;
    let mon = c.surface.ok_or("power required")?;
    let mesh = &prepared.physical().mesh;
    let local_g: Vec<_> = prepared
        .partition()
        .source_geometry()
        .iter()
        .map(|&x| x as f32)
        .collect();
    let arrays = json!({"layout":c.layout.v,"widths":c.coefficients.widths,"sh":c.coefficients.sh,"ie":c.coefficients.ie,
        "ca":c.coefficients.ca,"cb":c.coefficients.cb,"profiles":c.coefficients.profiles,"pec":c.coefficients.pec,
        "indices":indices,"g":g,"pulse":c.pulse,"direct_pulse":prepared.direct_config().pulse,"frequencies":c.frequencies,
        "skin_indices":cu.indices,"skin_alpha":cu.alpha,"skin_beta":cu.beta,"skin_coupling":cu.coupling,
        "obs_offsets":obs.offsets,"obs_indices":obs.indices,"obs_coefficients":obs.coefficients,"obs_magnetic":obs.magnetic,"obs_frequencies":obs.frequencies,
        "mon_indices":mon.indices,"mon_magnetic":mon.magnetic,"mon_scales":mon.scales,"local_g":local_g});
    let local = json!({"local_indices":plan.electric_indices(),"local_h":plan.magnetic_indices(),"local_c":plan.curl(),
        "inverse":plan.operator().inverse(),"old_action":plan.operator().old_action(),"schur_matrix":plan.operator().schur()});
    let maps_value = json!({"basis":maps.basis(),"old_map":maps.old_map(),"h_map":maps.magnetic_map(),"source_map":maps.source_map()});
    let mut direct = Direct::new(prepared.direct_config()).map_err(|e| format!("{e:?}"))?;
    direct.advance(256).map_err(|e| format!("{e:?}"))?;
    let mut hybrid = Hybrid::new(&plan, None).map_err(|e| format!("{e:?}"))?;
    hybrid.advance(256).map_err(|e| format!("{e:?}"))?;
    let mut reduced = Hybrid::new(&plan, Some(&maps)).map_err(|e| format!("{e:?}"))?;
    reduced.advance(256).map_err(|e| format!("{e:?}"))?;
    let result = json!({"schema":"metaclaw.physical-local-native-oracle-input/1","dt":c.dt,"steps":256,"ne":c.layout.count(true),"nh":c.layout.count(false),
        "local_states":8,"rank":7,"node_stars":[[8,8,8]],"arrays":arrays,"local":local,"maps":maps_value,
        "metrics":{"axes":mesh.axes,"widths":mesh.widths,"sh":mesh.sh,"ie":mesh.ie,"loss":mesh.loss,"source":prepared.partition().source_geometry()},
        "rust":{"direct":state(direct.state()),"hybrid":state(hybrid.state()),"reduced":state(reduced.state()),"reduced_state":reduced.reduced_state()},
        "elapsed_s":started.elapsed().as_secs_f64(),"scope":"same retained unqualified physical fixture; CPU only; no new physics/installed/GPU claim"});
    write_json(&out.join("fixture.json"), &result)?;
    println!(
        "{}",
        json!({"output":out,"local_states":8,"rank":7,"cpu_steps":768,"gpu_dispatches":0})
    );
    Ok(())
}
