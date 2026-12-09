//! Prepared native failure controls only. Compilation is not permission to run.
use metaclaw_cuda_driver::{driver::resource_probe, fixed_image::CanonicalArchitecture};
use metaclaw_harp::{
    incident_field::Dipole,
    persistent_resident64::{PersistentFault64, set_persistent_fault64},
    physical::{CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64},
    resident_warmup64::ResidentBudget64,
    source_transport64::{DipoleTfsf64, SourceBudget64},
    tiled_grid::Field,
    yee_transport64::DielectricYee64,
};
const SNAPSHOT_VALUES: usize = 243864;
const EXTERNAL_BYTES: u64 = 16 * 1024 * 1024;
const EXTERNAL_FIXED_RESERVE: u64 = 8 * 1024 * 1024;
const PROFILE: &str = "fixed512_two_window_diagnostic_not_settled";
#[derive(Clone, Copy)]
enum Mode {
    Seam,
    Readback,
    LateFit,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Seam => "seam",
            Self::Readback => "readback",
            Self::LateFit => "latefit",
        }
    }
    fn fault(self) -> PersistentFault64 {
        match self {
            Self::Seam => PersistentFault64::AtSecondWindow,
            Self::Readback => PersistentFault64::AfterFirstSumReadback,
            Self::LateFit => PersistentFault64::LateFit,
        }
    }
}
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        set_persistent_fault64(None);
    }
}
fn snapshot(run: &DielectricYee64<'_>) -> Vec<u64> {
    let n = [Field::Electric, Field::Magnetic]
        .into_iter()
        .map(|f| run.sampler().layout().count(f) * 3)
        .sum::<u64>() as usize;
    assert_eq!(
        n, SNAPSHOT_VALUES,
        "fixed24 complete E/H/history snapshot shape"
    );
    let mut out = Vec::new();
    out.try_reserve_exact(n).unwrap();
    assert!(out.capacity() <= n);
    for f in [Field::Electric, Field::Magnetic] {
        let n = run.sampler().layout().count(f);
        for i in 0..n {
            out.push(run.transport.field(f).get(i).unwrap().to_bits());
        }
        for i in 0..2 * n {
            out.push(run.history(f).get(i).unwrap().to_bits());
        }
    }
    assert_eq!(out.len(), n);
    out
}
fn control(mode: Mode, uuid: &str) -> serde_json::Value {
    let axes: [Vec<f64>; 3] =
        core::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.00025).collect());
    let dt = 0.25e-12;
    let profiles = exterior_cpml(
        &axes,
        dt,
        [[2, 2]; 3],
        CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        },
    )
    .unwrap();
    let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
    let dipole = Dipole::new(
        [0.003, 0.003, -5.],
        60e9,
        [1e-12.into(), 0.0.into(), 0.0.into()],
        "bounded fixed512 vacuum failure control",
    )
    .unwrap();
    let mut source = DipoleTfsf64::prepare(
        &axes,
        &sampler,
        &profiles,
        dt,
        dipole,
        [[0.00125, 0.00475]; 3],
        SourceBudget64 {
            max_candidates: 1_000_000,
            max_bytes: 10_000_000,
            max_steps: 1100,
        },
    )
    .unwrap();
    let mut run = DielectricYee64::new(
        sampler,
        &axes,
        &profiles,
        dt,
        [12; 3],
        101,
        64 * 1024 * 1024,
        4 * 1024 * 1024,
    )
    .unwrap();
    source.initialize(&mut run).unwrap();
    source.advance(&mut run).unwrap();
    let axes_capacity_bytes = axes.iter().map(|v| (v.capacity() * 8) as u64).sum::<u64>();
    // Both snapshots coexist during comparison. Fixed reserve covers external
    // fixture metadata, small geometry/source-description temporaries and JSON.
    // Live solver/source preparation is separately charged by the HARP receipt.
    let snapshot_capacity_bound = (SNAPSHOT_VALUES * 8 * 2) as u64;
    let external_capacity_bound =
        snapshot_capacity_bound + axes_capacity_bytes + EXTERNAL_FIXED_RESERVE;
    assert!(external_capacity_bound <= EXTERNAL_BYTES);
    let before = snapshot(&run);
    let source_before = source.persistent_test_steps();
    let run_before = run.transport.completed_steps();
    assert_eq!(source_before, 1);
    assert_eq!(run_before, 1);
    let counts = source.correction_counts();
    let source_count = counts.iter().sum::<usize>() as u64;
    let _reset = Reset;
    set_persistent_fault64(Some(mode.fault()));
    let outcome = source.advance_resident_persistent(
        &mut run,
        [[8, 16]; 3],
        ResidentBudget64 {
            total_bytes: 256 * 1024 * 1024,
            packet_bytes: 64 * 1024 * 1024,
            external_bytes: EXTERNAL_BYTES,
        },
        0,
        CanonicalArchitecture::Sm89,
    );
    let error = match outcome {
        Err(e) => e,
        Ok(_) => panic!("fault unexpectedly published a persistent result"),
    };
    // Preserve the observed failure before testing frozen predicates. A different
    // failure or failed cleanup must remain diagnosable, never look like a pass.
    println!(
        "{}",
        serde_json::json!({"kind":"resident_persistent_failure24_observed",
        "mode":mode.name(),"profile":PROFILE,"device_uuid":uuid,
        "operation":error.operation,"cleanup":error.cleanup,
        "validation":error.validation.as_ref().map(|e|format!("{e:?}")),
        "receipt":error.receipt.as_ref().map(|r|r.to_json())})
    );
    let r = error
        .receipt
        .as_ref()
        .expect("complete native failure receipt");
    let (launches, batches, downloaded) = match mode {
        Mode::Seam => (1280, 33, 0),
        Mode::Readback => (2560, 64, 3_964_032),
        Mode::LateFit => (2560, 64, 5_977_152),
    };
    assert_eq!(r.launches, launches);
    assert!(r.explicit_close_ok);
    assert!(error.cleanup.is_none());
    assert_eq!(r.start_step, 1);
    assert_eq!(r.end_step, 513);
    assert_eq!(r.actual_output_bytes, 0);
    assert_eq!(r.measurements.downloaded_bytes, downloaded);
    let expected_uploaded = r.device_payload_bytes + batches * (64 * source_count + 384);
    assert_eq!(r.measurements.uploaded_bytes, expected_uploaded);
    let persistent = r
        .persistent_measurements
        .as_ref()
        .expect("complete persistent phase measurements");
    assert_eq!(persistent.uploaded_bytes, expected_uploaded);
    assert_eq!(persistent.downloaded_bytes, downloaded);
    assert_eq!(
        persistent.retained_allocation_peak_bytes as u64,
        r.device_payload_bytes
    );

    assert_eq!(
        r.measurements.retained_allocation_peak_bytes as u64,
        r.device_payload_bytes
    );
    assert!(r.device_payload_bytes <= 128 * 1024 * 1024);
    assert!(r.admitted_peak_bytes <= 256 * 1024 * 1024);
    let operation = error
        .operation
        .as_deref()
        .expect("specific injected failure stage");
    match mode {
        Mode::Seam | Mode::Readback => {
            assert!(operation.contains("injected persistent stage failure"))
        }
        Mode::LateFit => {
            assert!(operation.contains("persistent post-close fit/endpoint import refused"))
        }
    }
    if matches!(mode, Mode::Seam) {
        assert!(r.measurements.gpu_event_interval_seconds.is_none());
    } else {
        assert!(
            r.measurements
                .gpu_event_interval_seconds
                .is_some_and(|t| t.is_finite() && t >= 0.)
        );
    }
    let after = snapshot(&run);
    let actual_snapshot_capacity_bytes = ((before.capacity() + after.capacity()) * 8) as u64;
    assert!(actual_snapshot_capacity_bytes <= snapshot_capacity_bound);
    assert!(
        actual_snapshot_capacity_bytes + axes_capacity_bytes + EXTERNAL_FIXED_RESERVE
            <= EXTERNAL_BYTES
    );
    assert_eq!(after, before);
    let source_after = source.persistent_test_steps();
    let run_after = run.transport.completed_steps();
    assert_eq!(source_after, source_before);
    assert_eq!(run_after, run_before);
    assert!(run.transport.is_poisoned());
    assert!(source.advance(&mut run).is_err());
    assert_eq!(source.persistent_test_steps(), source_before);
    assert_eq!(run.transport.completed_steps(), run_before);
    let image = r.image.expect("actual selected fixed image provenance");
    assert_eq!(image.artifact, "harp_resident_observation_fp64_sm89.ptx");
    assert_eq!(image.kernel_family, "raw_resident_observation_fp64");
    serde_json::json!({"kind":"resident_persistent_failure24","passed":true,"mode":mode.name(),"profile":PROFILE,
        "device_uuid":uuid,"device_index":0,"architecture":"Sm89","image":image,"fixture":"vacuum24",
        "planned_steps":512,"planned_batches":64,"samples_per_window":256,"inclusive_windows":[[2,257],[258,513]],
        "planned_launch_cap":2560,"expected_launches":launches,"actual_launches":r.launches,
        "expected_refill_batches":batches,"source_correction_counts":counts,"expected_uploaded_bytes":expected_uploaded,
        "expected_downloaded_bytes":downloaded,"measurements":r.measurements,
        "persistent_measurements":r.persistent_measurements,"receipt":r.to_json(),
        "device_payload_bytes":r.device_payload_bytes,"admitted_peak_bytes":r.admitted_peak_bytes,
        "limits":{"host_payload_bytes":256*1024*1024,"device_payload_bytes":128*1024*1024,"device_free_reserve_bytes":1024*1024*1024,"cooperative_deadline_seconds":25,"required_external_process_bytes":512*1024*1024},
        "source_steps_before":source_before,"source_steps_after":source_after,"run_steps_before":run_before,"run_steps_after":run_after,
        "all_field_history_bits_preserved":true,"state_values":before.len(),
        "external_capacity":{"budget_bytes":EXTERNAL_BYTES,"snapshot_bound_bytes":snapshot_capacity_bound,"actual_snapshot_capacity_bytes":actual_snapshot_capacity_bytes,"axes_capacity_bytes":axes_capacity_bytes,"fixed_metadata_geometry_json_reserve_bytes":EXTERNAL_FIXED_RESERVE,"simultaneous_bound_bytes":external_capacity_bound},"poisoned":true,"continuation_refused":true,
        "no_endpoint_or_fit_published":true,"explicit_close_ok":true,"operation":operation,
        "gpu_event_interval_includes_refill_and_host_gaps":true,"native_numerical_parity_claim":false,"physical_convergence_claim":false})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mode = match args.as_slice() {
        [m] if m == "seam" => Mode::Seam,
        [m] if m == "readback" => Mode::Readback,
        [m] if m == "latefit" => Mode::LateFit,
        _ => return Err("exactly one mode required: seam | readback | latefit".into()),
    };
    if !cfg!(windows)
        || std::env::var("METACLAW_STREAMED_TILE_LOCAL_5090")
            .ok()
            .as_deref()
            != Some("1")
    {
        return Err("explicit Windows local5090 opt-in required".into());
    }
    let expected = std::env::var("METACLAW_PERSISTENT_FAILURE24_DEVICE_UUID")?;
    if expected.is_empty() {
        return Err("frozen expected device UUID required".into());
    }
    let resource = resource_probe(0)?;
    if resource.device_name != "NVIDIA GeForce RTX 5090" || resource.device_uuid != expected {
        return Err("frozen device identity mismatch".into());
    }
    resource.admit_allocation(128 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024 * 1024)?;
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        control(mode, &resource.device_uuid)
    })) {
        Ok(receipt) => {
            println!("{receipt}");
            Ok(())
        }
        Err(_) => {
            println!(
                "{}",
                serde_json::json!({"kind":"resident_persistent_failure24","passed":false,"mode":mode.name(),"profile":PROFILE,"device_uuid":resource.device_uuid})
            );
            Err("persistent failure-control assertion failed".into())
        }
    }
}
