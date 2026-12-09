//! Frozen rank16 held-out indicator; no new field propagation or basis change.
use metaclaw_harp::{
    scene::ScenePlan,
    whole_device::{
        artifact::{self, Binding},
        native::Limits as NativeLimits,
        response::{AccuracyPolicy, Complex64, Limits as ResponseLimits, OnlineSession},
        window::{Limits as WindowLimits, NativeWindowSession},
    },
};
use serde_json::{Value, json};
use std::{fs, io::Write, path::PathBuf, time::Instant};
fn pairs(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|z| [z.re, z.im]).collect()
}
fn compare(actual: &[Complex64], reference: &[Complex64], f: &[f64]) -> Value {
    let differences: Vec<_> = actual
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).norm())
        .collect();
    let index = (0..differences.len())
        .max_by(|&a, &b| differences[a].total_cmp(&differences[b]))
        .unwrap();
    json!({"maximum_complex_s11_difference":differences[index],"maximum_error_frequency_hz":f[index],"rms_complex_s11_difference":(differences.iter().map(|d|d*d).sum::<f64>()/differences.len() as f64).sqrt(),"mean_absolute_magnitude_db_difference":actual.iter().zip(reference).map(|(a,b)|(20.*a.norm().log10()-20.*b.norm().log10()).abs()).sum::<f64>()/actual.len() as f64,"original_internal_indicator":0.0025,"observed_indicator_met":differences[index]<=0.0025,"physical_reference_qualified":false,"empirical_domain_admitted":false})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let config: Value =
        serde_json::from_slice(&fs::read(args.get(1).ok_or("deployment config")?)?)?;
    let native: Value =
        serde_json::from_slice(&fs::read(args.get(2).ok_or("held-out native result")?)?)?;
    let out = PathBuf::from(args.get(3).ok_or("new result file")?);
    if native["new_native_steps"] != 734 || native["plan"]["rank_frozen"] != 16 {
        return Err("held-out native contract".into());
    }
    let started = Instant::now();
    let b = &config["artifact_binding"];
    let binding = Binding {
        artifact_id: b["artifact_id"].as_str().ok_or("artifact id")?,
        family_id: b["family_id"].as_str().ok_or("family id")?,
        frequency_band_hz: [4e9, 8e9],
        online_contract: &b["online_contract"],
        physical_input: &b["physical_input"],
        provenance: &b["provenance"],
    };
    if native["plan"]["request"] != *binding.physical_input {
        return Err("native physical request changed".into());
    }
    let request = binding.physical_input;
    let plan = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    let domain = plan.prepare_width_domain("insert", [9.5, 12.5], 64 << 20)?;
    let p = domain.reference();
    let frequencies = p.frequencies.clone();
    let mut pulse = p.pulse.clone();
    pulse.truncate(367);
    let rows=domain.with_family(NativeLimits::default(),||false,|width,_|{
        let family=artifact::load(&PathBuf::from(config["artifact_directory"].as_str().ok_or("artifact path")?),&binding,width,artifact::Limits::default(),||false).map_err(|e|format!("{e:?}"))?;
        if family.manifest()["electric_rank"]!=8 || family.manifest()["magnetic_rank"]!=8{return Err("frozen rank changed".into());}
        let mut window=NativeWindowSession::prepare(family.model(),8,p.dt,&pulse,WindowLimits::default()).map_err(|e|format!("{e:?}"))?;
        let mut harmonic=OnlineSession::new(family.model(),ResponseLimits::default()).map_err(|e|format!("{e:?}"))?;
        let mut results=vec![];
        for (index,w) in [10.5,12.].into_iter().enumerate(){
            let reference=&native["rows"][index];if reference["width_mm"]!=w || reference["completed_steps"]!=367{return Err("native width order/clock".into());}
            let dft:Vec<_>=reference["port_dft"].as_array().ok_or("port DFT")?.iter().map(|z|Ok(Complex64::new(z[0].as_f64().ok_or("real")?,z[1].as_f64().ok_or("imag")?))).collect::<Result<_,String>>()?;
            if dft.len()!=frequencies.len()*3{return Err("native frequency shape".into());}
            let s11:Vec<_>=dft.as_chunks::<3>().0.iter().map(|z|2.*z[0]/z[2]-1.).collect();
            let response=window.evaluate(w,&frequencies,binding.family_id,||false);
            let wr=match response{Ok(r)=>json!({"status":"completed","s11":pairs(&r.s11),"source_voltage":pairs(&r.source_voltage),"voltage":pairs(&r.voltage),"current":pairs(&r.current),"fresh_solve_count":r.fresh_solve_count,"samples":r.samples,"comparison":compare(&r.s11,&s11,&frequencies),"timings_s":{"factorization":r.timings.factorization_s,"endpoint":r.timings.endpoint_s,"spectrum":r.timings.spectrum_s,"total":r.timings.total_s}}),Err(e)=>json!({"status":"refused","error":format!("{e:?}")})};
            let hr=harmonic.evaluate(binding.family_id,w,&frequencies,AccuracyPolicy::Diagnostic,false,||false).map_err(|e|format!("{e:?}"))?;
            results.push(json!({"width_mm":w,"native_s11":pairs(&s11),"finite_window":wr,"harmonic":{"s11":pairs(&hr.s11),"comparison":compare(&hr.s11,&s11,&frequencies),"fresh_solve_count":hr.fresh_solve_count,"total_s":hr.timings.total_s},"reference_qualified":false}));
        }
        window.close();harmonic.close();Ok(results)
    })?;
    let value = json!({"schema":"metaclaw.whole-device-heldout-comparison/1","frozen_model_id":binding.artifact_id,"frequencies_hz":frequencies,"rows":rows,"complete_before_serialization_s":started.elapsed().as_secs_f64(),"new_rust_fdtd_steps":0,"gpu_calls":0,"explicit_sessions_closed":true,"qualification":"Short held-out indicator only. No new empirical interval or independently converged physical reference. No retraining/rank selection.","comparison_scopes":{"finite_window":"same clock, pulse and367-step window; difference includes spatial projection and mixed precision","harmonic":"continuous semidiscrete harmonic response versus short leapfrog DFT; difference also includes time discretization and finite-window effects"}});
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&out)?;
    serde_json::to_writer_pretty(&mut file, &value)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!(
        "{}",
        json!({"output":out,"rows":value["rows"].as_array().unwrap().iter().map(|r|json!({"width_mm":r["width_mm"],"finite_window":r["finite_window"]["comparison"],"harmonic":r["harmonic"]["comparison"]})).collect::<Vec<_>>() })
    );
    Ok(())
}
