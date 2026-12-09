//! Reuse real saved native training bases; no new propagation or GPU work.
use metaclaw_harp::whole_device::{
    artifact::{self, Binding, Limits as ArtifactLimits},
    evaluator::{PreparedOnline, QUERY_SCHEMA},
    offline::Projection,
    preparation::Limits as ModelLimits,
    reconstruction::{FieldKind, Limits as FieldLimits, ProjectedFamily},
    response::{Complex64, Limits as ResponseLimits},
    window::{Limits as WindowLimits, NativeWindowSession},
};
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf, time::Instant};
#[path = "../tools/reconstruction_replay.rs"]
#[allow(dead_code)]
mod helper;
fn pairs(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|z| [z.re, z.im]).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let original_path = args.get(1).ok_or("original trajectory required")?;
    let trained_path = args.get(2).ok_or("trained Rust output required")?;
    let out = PathBuf::from(args.get(3).ok_or("new output root required")?);
    fs::create_dir(&out)?;
    let original: Value = serde_json::from_slice(&fs::read(original_path)?)?;
    let trained: Value = serde_json::from_slice(&fs::read(trained_path)?)?;
    if trained["summary"]["accepted"] != true || trained["summary"]["native_steps"] != 1835 {
        return Err("actual native training receipt is not admitted".into());
    }
    let started = Instant::now();
    let request = &original["request"];
    let mut p = helper::prepared::prepared(request, None);
    p.pulse.truncate(367);
    let d = helper::prepared::descriptor(&p);
    let width = helper::width(&d, &p);
    let e = helper::prepared::values(&trained["electric_basis"]);
    let h = helper::prepared::values(&trained["magnetic_basis"]);
    let projection = Projection::prepare(&d, &e, 8, &h, 8, 256 << 20, || false)
        .map_err(|e| format!("projection {e:?}"))?;
    let family = ProjectedFamily::prepare(
        &projection,
        &width,
        "native-trained-cavity",
        [4e9, 8e9],
        256 << 20,
        ModelLimits::default(),
        || false,
    )
    .map_err(|e| format!("family {e:?}"))?;
    let online_contract = json!({"frequencies_hz":p.frequencies,"geometry":{"kind":"original coarse closed cavity","scene":request["scene"],"parameter_name":"width_mm","width_bounds_mm":[9.5,12.5]}});
    let provenance = json!({"actual_native_training_original":original_path,"actual_native_training_rust":trained_path,"training_widths_mm":[9.5,10.,11.,12.5],"held_out_widths_mm":[10.5,12.],"steps_per_width":367,"rank_budget":16,"qualification":"short diagnostic; unqualified"});
    let binding = Binding {
        artifact_id: "actual-native-training-rank16-source01",
        family_id: "native-trained-cavity",
        frequency_band_hz: [4e9, 8e9],
        online_contract: &online_contract,
        physical_input: request,
        provenance: &provenance,
    };
    let path = out.join("family");
    let tick = Instant::now();
    let manifest = artifact::save(&path, &family, &binding, ArtifactLimits::default(), || {
        false
    })
    .map_err(|e| format!("save {e:?}"))?;
    let save_s = tick.elapsed().as_secs_f64();
    let loaded = artifact::load(&path, &binding, &width, ArtifactLimits::default(), || false)
        .map_err(|e| format!("load {e:?}"))?;
    let load_s = loaded.admission_s;
    let reconstructed_projection = loaded
        .projection(256 << 20, || false)
        .map_err(|e| format!("projection reload {e:?}"))?;
    let reconstructed = ProjectedFamily::prepare(
        &reconstructed_projection,
        &width,
        binding.family_id,
        [4e9, 8e9],
        256 << 20,
        ModelLimits::default(),
        || false,
    )
    .map_err(|e| format!("reconstruction owner {e:?}"))?;
    let mut fields = vec![];
    for w in [9.5, 10.375, 12.5] {
        let mut ef = vec![];
        let mut hf = vec![];
        let r = reconstructed
            .evaluate_fields(
                w,
                &[4.1e9, 5.9e9, 7.2e9],
                FieldLimits {
                    row_chunk: 128,
                    ..FieldLimits::default()
                },
                ResponseLimits::default(),
                |b| {
                    match b.kind {
                        FieldKind::Electric => ef.extend_from_slice(b.values),
                        FieldKind::Magnetic => hf.extend_from_slice(b.values),
                    }
                    Ok(())
                },
                || false,
            )
            .map_err(|e| format!("fields {e:?}"))?;
        fields.push(json!({"width_mm":w,"frequencies_hz":[4.1e9,5.9e9,7.2e9],"electric":pairs(&ef),"magnetic":pairs(&hf),"s11":pairs(&r.spectrum.s11),"blocks":r.field_blocks,"complete_s":r.complete_s}));
    }
    drop(reconstructed);
    drop(reconstructed_projection);
    let mut window =
        NativeWindowSession::prepare(loaded.model(), 8, p.dt, &p.pulse, WindowLimits::default())
            .map_err(|e| format!("window preparation {e:?}"))?;
    let window_result = match window.evaluate(9.5, &p.frequencies, binding.family_id, || false) {
        Ok(r) => {
            json!({"status":"accepted_numerical_window","s11":pairs(&r.s11),"voltage":pairs(&r.voltage),"current":pairs(&r.current),"source_voltage":pairs(&r.source_voltage),"sample_count":r.samples,"fresh_solve_count":r.fresh_solve_count,"condition":r.diagnostics.eigenvector_condition,"maximum_roundoff":r.diagnostics.maximum_s11_roundoff,"total_s":r.timings.total_s,"qualification":"unqualified short-window training width"})
        }
        Err(e) => {
            json!({"status":"refused","error":format!("{e:?}"),"fresh_solve_count":window.fresh_solve_count()})
        }
    };
    window.close();
    drop(window);
    let online = PreparedOnline::from_loaded(loaded).map_err(|e| format!("online {e:?}"))?;
    let mut evaluator = online
        .evaluator(ResponseLimits::default())
        .map_err(|e| format!("evaluator {e:?}"))?;
    let mut results = vec![];
    for w in [9.5, 9.5, 10.375, 12.5] {
        let q = json!({"schema":QUERY_SCHEMA,"family_id":binding.family_id,"width_mm":w,"frequencies_hz":p.frequencies,"accuracy_policy":"diagnostic"});
        evaluator
            .set_query(&q, "cpu", "float64")
            .map_err(|e| format!("query {e:?}"))?;
        let r = evaluator
            .evaluate(|| false)
            .map_err(|e| format!("query evaluation {e:?}"))?;
        results.push(r.result);
    }
    evaluator.close();
    let bytes = fs::read_dir(&path)?.try_fold(0u64, |sum, f| {
        Ok::<_, std::io::Error>(sum + f?.metadata()?.len())
    })?;
    let result = json!({"schema":"metaclaw.trained-family-artifact-replay/1","request":request,"native_training_input":trained_path,"manifest":manifest,"electric_basis":e,"magnetic_basis":h,"electric_indices":d.electric_indices(),"magnetic_indices":d.magnetic_indices(),
        "artifact_root":path,"artifact_bytes":bytes,"save_and_durable_readback_s":save_s,"load_reprojection_admission_s":load_s,
        "fields":fields,"online_results":results,"native_window":window_result,"complete_before_final_output_s":started.elapsed().as_secs_f64(),"new_native_steps":0,"gpu_calls":0,"online_session_closed":true});
    let mut file = fs::File::create_new(out.join("RESULT.json"))?;
    serde_json::to_writer(&mut file, &result)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!(
        "{}",
        json!({"artifact":path,"bytes":bytes,"rf_queries":4,"field_queries":3,"window_status":result["native_window"]["status"],"new_native_steps":0,"gpu_calls":0,"complete_before_final_output_s":result["complete_before_final_output_s"]})
    );
    Ok(())
}
