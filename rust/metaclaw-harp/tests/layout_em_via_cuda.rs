//! Explicitly opt-in GPU execution smoke test, not a physical qualification.
//! The caller owns the shared GPU lock and must set the evidence directory.
#![cfg(feature = "canonical-cuda")]

use metaclaw_harp::{layout_em, two_port};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

#[path = "../src/two_port/cuda_owner.rs"]
mod cuda_owner;

#[test]
#[ignore = "Caller must hold the programme GPU lock and set METACLAW_VIA_CUDA_EVIDENCE_DIR"]
fn opt_in_via_executes_on_cuda_with_closed_contexts() {
    let directory = PathBuf::from(
        std::env::var_os("METACLAW_VIA_CUDA_EVIDENCE_DIR")
            .expect("Set METACLAW_VIA_CUDA_EVIDENCE_DIR inside the VIA runs directory"),
    );
    std::fs::create_dir_all(&directory).unwrap();
    cuda_owner::register().expect("Register the existing FP64 CUDA executor");
    let input_path = std::env::var_os("METACLAW_VIA_CUDA_FIXTURE")
        .map_or_else(|| directory.join("../gates/smoke.json"), PathBuf::from);
    let fixture = std::fs::read_to_string(&input_path).expect("Generate the GPU smoke input");
    let request: Value = serde_json::from_str(&fixture).unwrap();
    let source = &request["input"];
    let f: Vec<_> = source["frequencies_hz"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let compiled = layout_em::compile(source, 1., &f).expect("Compile the GPU smoke input");
    let name = input_path.file_stem().unwrap().to_string_lossy();
    let ports = source["ports"].as_array().unwrap().len();
    let cells = compiled.mesh["cells"].as_u64().unwrap();
    assert!(
        cells <= 500_000,
        "GPU smoke fixture must stay bounded: {cells}"
    );
    let start = Instant::now();
    let result = two_port::run(&compiled.native, two_port::Control::default())
        .unwrap_or_else(|error| panic!("{name} GPU execution refused: {error}"));
    let wall_seconds = start.elapsed().as_secs_f64();
    assert_eq!(result.threads_used, 0);
    assert_eq!(result.excitations.len(), ports);
    assert!(result.excitations.iter().all(|excitation| {
        !excitation.history.is_empty()
            && excitation
                .history
                .iter()
                .flatten()
                .flatten()
                .all(|x| x.is_finite())
            && excitation.electric_energy_j.is_finite()
            && excitation.magnetic_energy_j.is_finite()
            && excitation.electric_energy_j >= 0.
            && excitation.magnetic_energy_j >= 0.
    }));
    let scattering = result
        .scattering
        .as_ref()
        .expect("Full finite S matrix returned");
    assert!(
        scattering
            .s
            .iter()
            .flatten()
            .flatten()
            .all(|value| value.re.is_finite() && value.im.is_finite())
    );
    assert_eq!(result.native_preparation.len(), ports);
    for preparation in &result.native_preparation {
        let cuda = &preparation["cuda"];
        assert_eq!(cuda["field_precision"], "float64");
        assert_eq!(cuda["completion_fence"], true);
        assert_eq!(cuda["context_closed"], true);
        assert_eq!(cuda["wait_receipt"], "completed");
        assert_eq!(cuda["close_receipt"], "closed");
        assert_eq!(cuda["completed_steps"].as_u64(), Some(result.steps as u64));
        assert!(cuda["device_payload_bytes"].as_u64().unwrap() > 0);
    }
    let s: Vec<_> = scattering
        .s
        .iter()
        .map(|matrix| {
            matrix
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|value| json!({"re":value.re,"im":value.im}))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let report = json!({"name":name,"input":source,"mesh":compiled.mesh,
            "wall_seconds":wall_seconds,"steps":result.steps,"dt_seconds":result.dt,
            "frequencies_hz":result.frequencies,"s":s,"owned_bytes":result.owned_bytes,
            "native_preparation":result.native_preparation,"physical_qualified":false});
    std::fs::write(
        directory.join("via-cuda-smoke.json"),
        serde_json::to_vec_pretty(&json!({"schema":"metaclaw.via-cuda-smoke/1",
                "evidence_layer":"GPU execution only; no convergence or physical agreement",
                "runs":[report]}))
        .unwrap(),
    )
    .unwrap();
}
