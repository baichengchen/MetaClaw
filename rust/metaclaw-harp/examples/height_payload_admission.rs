//! Explicit local transport/admission harness. Never launches field propagation.
use metaclaw_harp::{physical::height_field::IndexedHeightPayload, scene::ScenePlan};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Read},
    path::Path,
};
fn read_bounded(path: &Path, cap: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut f = fs::File::open(path)?;
    if !f.metadata()?.is_file() || f.metadata()?.len() > cap {
        return Err("input exceeds explicit bound".into());
    }
    let len = usize::try_from(f.metadata()?.len())?;
    let mut bytes = vec![0; len];
    f.read_exact(&mut bytes)?;
    if f.read(&mut [0u8; 1])? != 0 {
        return Err("input grew beyond admitted size".into());
    }
    Ok(bytes)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() == 2 && args[0] == "--write-test-fixture" {
        let dir = Path::new(&args[1]);
        fs::create_dir_all(dir)?;
        let mut s = scene();
        let axis: Vec<f64> = (0..=20).map(|i| (i as f64 - 4.) * 0.001).collect();
        s["mesh"]["axes_m"] = json!({"x":axis,"y":axis,"z":axis});
        let h = &mut s["height_fields"][0];
        h.as_object_mut().unwrap().remove("heights_m");
        h["shape"] = json!([1024, 1024]);
        h["pitch_m"] = json!([0.001 / 1024., 0.001 / 1024.]);
        h["payload_id"] = json!("height-bytes");
        h["height_levels_m"] = json!(
            (0..256)
                .map(|i| 0.001 + i as f64 * 0.000001)
                .collect::<Vec<_>>()
        );
        fs::write(dir.join("scene.json"), serde_json::to_vec_pretty(&s)?)?;
        fs::write(
            dir.join("heights.u8"),
            (0..1048576)
                .map(|i| ((i * 73 + (i / 1024) * 151) % 256) as u8)
                .collect::<Vec<_>>(),
        )?;
        return Ok(());
    }
    if args.len() != 4 {
        return Err("usage: height_payload_admission SCENE_JSON PAYLOAD_U8 PAYLOAD_ID RAW_PLUS_DECODED_BUDGET_BYTES; or --write-test-fixture DIR".into());
    }
    let started = std::time::Instant::now();
    let metadata = read_bounded(Path::new(&args[0]), 1048576)?;
    let bytes = read_bounded(Path::new(&args[1]), 1048576)?;
    let scene: Value = serde_json::from_slice(&metadata)?;
    let payload = [IndexedHeightPayload {
        id: &args[2],
        indices: &bytes,
    }];
    let budget: usize = args[3].parse()?;
    let plan = ScenePlan::from_request_with_height_payloads(
        &scene,
        None,
        &json!({"duration_ns":0.1}),
        &payload,
        budget,
        true,
    )
    .map_err(io::Error::other)?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"schema":"metaclaw.height-payload-admission/1","scope":"transport and geometry admission only; no propagation; fixture mesh does not resolve million pixels","raw_payload_len_bytes":bytes.len(),"raw_payload_capacity_bytes":bytes.capacity(),"metadata_len_bytes":metadata.len(),"elapsed_seconds":started.elapsed().as_secs_f64(),"resource":plan.resource(),"field_solve_executed":false})
        )?
    );
    Ok(())
}
fn scene() -> Value {
    let a: Vec<_> = (0..=12).map(|i| i as f64 * 0.001).collect();
    json!({"schema":"metaclaw.antenna-scene/1","id":"heightmap-native-test","revision":0,"name":"Stepped PLA native parity","units":"m","provenance":{"scope":"unqualified small coupled Direct regression"},"materials":[{"id":"PLA","epsilon_r":2.57,"mu_r":1.,"loss":{"kind":"loss_tangent","tan_delta":0.015}}],"dielectrics":[],"height_fields":[{"id":"steps","material_id":"PLA","origin_m":[0.002,0.002,0.002],"pitch_m":[0.001,0.001],"shape":[3,3],"heights_m":[0.001,0.002,0.001,0.002,0.001,0.002,0.001,0.002,0.001]}],"conductors":[{"id":"negative","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.002,0.003,0.004,0.004]},{"id":"positive","kind":"sheet","role":"fixed","bounds_m":[0.002,0.005,0.004,0.005,0.004,0.004]},{"id":"safe","kind":"sheet","role":"design","bounds_m":[0.005,0.006,0.004,0.005,0.004,0.004]}],"initial_conductor_ids":[],"ports":[{"id":"P1","type":"lumped","reference_ohm":50,"positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],"sheet_bounds_m":[0.004,0.005,0.003,0.004,0.004,0.004],"integration_line_m":[[0.0045,0.004,0.004],[0.0045,0.003,0.004]],"deembed_m":0}],"frequencies_hz":[60e9],"targets":[{"id":"band","start_hz":60e9,"stop_hz":60e9,"max_s11_db":-10,"weight":1}],"mesh":{"axes_m":{"x":a,"y":a,"z":a},"pml_cells":1},"boundary":{"type":"open","padding_m":0.001}})
}
