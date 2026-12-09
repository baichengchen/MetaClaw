use super::*;
use crate::artifact::Npz;
use metaclaw_harp::{
    compiled::{GaussianSource, PhysicalInput},
    direct::Direct,
    physical::{CpmlSettings, Material, Solid},
};
use std::{fs, path::PathBuf};

fn physical() -> PreparedRankOne {
    let materials = [Material {
        id: "Cu".into(),
        epsilon_r: [1.; 3],
        mu_r: [1.; 3],
        sigma_s_m: 58e6,
    }];
    let copper = [Solid {
        id: "copper".into(),
        material: 0,
        bounds: [0.005, 0.006, 0.005, 0.006, 0.005, 0.006],
    }];
    PreparedRankOne::compile(
        PhysicalInput {
            axes: core::array::from_fn(|_| (0..=16).map(|i| i as f64 * 0.001).collect()),
            materials: &materials,
            dielectrics: &[],
            conductors: &copper,
            dt: 1e-12,
            steps: 128,
            source: GaussianSource {
                amplitude: 20.,
                phase: 0.,
                frequency_hz: 60e9,
                width_hz: 20e9,
            },
            frequencies: &[60e9],
            layers: [[1, 1]; 3],
            cpml: CpmlSettings {
                reflection: 1e-8,
                kappa: 5.,
                alpha_rate: 0.05,
                grading_order: 3.,
            },
            poles: &[1e10, 1e11],
            residues: &[1e12, 1e13],
            fit_band_hz: [40e9, 80e9],
            conductor_sigma_s_m: 58e6,
            port_bounds: [0.007, 0.008, 0.007, 0.008, 0.007, 0.007],
            port_line: [[0.007, 0.0075, 0.007], [0.008, 0.0075, 0.007]],
            single_trace: false,
            field_points: &[[0.0105, 0.0105, 0.0105]],
            field_components: &[0, 1, 2, 3, 4, 5],
            flux_boxes: &[[0.003, 0.012, 0.003, 0.012, 0.003, 0.012]],
        },
        None,
    )
    .unwrap()
}
struct Cpu<'a> {
    direct: Direct<'a>,
    count: u64,
    invalid: bool,
    cancel: &'a AtomicBool,
    cancel_at: Option<usize>,
    stale: bool,
}
impl Engine for Cpu<'_> {
    fn mode(&self) -> Mode {
        Mode::Direct
    }
    fn started_solves(&self) -> u64 {
        self.count
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        // CPU Direct exposes a fresh-state constructor. Production uses the
        // existing GPU owner's in-place fenced reset; this seam tests caller
        // behavior and makes no CPU/GPU allocation-reuse measurement.
        self.direct = Direct::new(*self.direct.config()).unwrap();
        self.invalid = false;
        Ok(())
    }
    fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        if self.direct.state().completed_steps == 0 {
            self.count += 1;
        }
        self.direct
            .advance(count)
            .map_err(|e| invalid(format!("CPU {e:?}")))?;
        if self
            .cancel_at
            .is_some_and(|n| self.direct.state().completed_steps >= n)
        {
            self.cancel.store(true, Ordering::Release);
        }
        Ok(())
    }
    fn collect(&mut self) -> Result<Outputs, ApiError> {
        let s = self.direct.state();
        let c = self.direct.config();
        Ok(Outputs {
            port: s.port,
            port_dft: s.port_dft.clone(),
            history: s.history.clone(),
            observer_dft: s.observer_dft.clone(),
            observer_samples: s.observer_samples.clone(),
            surface_dft: s.surface_dft.clone(),
            lumped_dft: s.lumped.dft.clone(),
            copper_state: s.copper.clone(),
            copper_electric_endpoint: c
                .copper
                .unwrap()
                .indices
                .iter()
                .map(|&i| f64::from(s.e[i]))
                .collect(),
            port_electric_endpoint: vec![],
            zero_electric_endpoint: vec![],
            completed_steps: s.completed_steps,
            solve_counter: if self.stale {
                self.count - 1
            } else {
                self.count
            },
            propagation_wall_s: 0.,
            propagation_gpu_s: 0.,
        })
    }
    fn invalidate(&mut self) {
        self.invalid = true;
    }
}
struct Sink {
    root: PathBuf,
    calls: usize,
    fail: bool,
    receipt_rows: Vec<(u64, Purpose)>,
}
impl DurableOutput for Sink {
    type Receipt = PathBuf;
    fn write_and_verify(&mut self, frame: OutputFrame<'_>) -> Result<Delivery<PathBuf>, ApiError> {
        if self.fail {
            return Err(invalid("injected durable output failure"));
        }
        assert_eq!(frame.raw.completed_steps, 128);
        assert_eq!(frame.frequencies.len(), 1);
        let f = &frame.frequencies[0];
        assert_eq!(f.fields_incident_1w.len(), 6);
        assert_eq!(f.powers.len(), 1);
        assert!(f.powers[0].closure.is_finite());
        let path = self.root.join(format!("output-{}.npz", self.calls));
        let mut archive = Npz::create(&path).map_err(|e| invalid(e.to_string()))?;
        archive.complex("s11", &[1], &[f.rf.s11]).unwrap();
        archive
            .complex("fields_incident_1w", &[6], &f.fields_incident_1w)
            .unwrap();
        archive
            .complex("fields_source_1w", &[6], &f.fields_source_1w)
            .unwrap();
        archive
            .complex(
                "raw_power",
                &[frame.raw.surface_dft.len()],
                &frame.raw.surface_dft,
            )
            .unwrap();
        archive
            .f64(
                "copper_state",
                &[frame.raw.copper_state.len()],
                &frame.raw.copper_state,
            )
            .unwrap();
        archive.finish().unwrap();
        // Exercise real durable I/O and bounded readback in the source caller
        // test. This five-array test sink is not the runtime artifact contract.
        let input = fs::File::open(&path).unwrap();
        let bytes = input.metadata().unwrap().len();
        let mut reader = zip::ZipArchive::new(input).unwrap();
        assert_eq!(reader.len(), 5);
        for n in 0..reader.len() {
            let mut item = reader.by_index(n).unwrap();
            std::io::copy(&mut item, &mut std::io::sink()).unwrap();
        }
        self.calls += 1;
        self.receipt_rows
            .push((frame.raw.solve_counter, frame.purpose));
        Ok(Delivery {
            receipt: path,
            durable_bytes: bytes,
            artifact_count: 1,
        })
    }
}

#[test]
fn complete_caller_fresh_reset_cancel_stale_and_delivery_failure() {
    let model = physical();
    let cancel = AtomicBool::new(false);
    let mut engine = Cpu {
        direct: Direct::new(model.direct_config()).unwrap(),
        count: 0,
        invalid: false,
        cancel: &cancel,
        cancel_at: None,
        stale: false,
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp/mode-evaluation-tests")
        .join(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(root.parent().unwrap()).unwrap();
    fs::create_dir(&root).unwrap();
    let mut sink = Sink {
        root: root.clone(),
        calls: 0,
        fail: false,
        receipt_rows: vec![],
    };
    let floors = SourceFloors {
        absolute_v_s: 1e-30,
        relative: 1e-8,
    };
    let chunk = NonZeroUsize::new(16).unwrap();
    let first = evaluate(
        &mut engine,
        &model,
        floors,
        chunk,
        &cancel,
        &mut sink,
        Purpose::Qualification,
    )
    .unwrap();
    let Evaluation::Complete(first) = first else {
        panic!("completed CPU caller required")
    };
    let second = evaluate(
        &mut engine,
        &model,
        floors,
        chunk,
        &cancel,
        &mut sink,
        Purpose::Evaluation,
    )
    .unwrap();
    let Evaluation::Complete(second) = second else {
        panic!("completed replay required")
    };
    assert_eq!((first.solve_counter, second.solve_counter), (1, 2));
    assert_eq!(
        fs::read(&first.delivery.receipt).unwrap(),
        fs::read(&second.delivery.receipt).unwrap()
    );
    let p = second.phases;
    assert!(
        p.complete_evaluation_s
            >= p.reset_s
                + p.propagation_s
                + p.finite_readback_s
                + p.extraction_s
                + p.durable_output_s
    );
    assert!(p.durable_output_s > 0.);
    assert_eq!(
        sink.receipt_rows,
        vec![(1, Purpose::Qualification), (2, Purpose::Evaluation)]
    );
    engine.cancel_at = Some(16);
    let cancelled = evaluate(
        &mut engine,
        &model,
        floors,
        chunk,
        &cancel,
        &mut sink,
        Purpose::Evaluation,
    )
    .unwrap();
    assert!(matches!(
        cancelled,
        Evaluation::Cancelled {
            completed_steps_before_reset: 16,
            started_solves: 3,
            ..
        }
    ));
    assert_eq!(engine.direct.state().completed_steps, 0);
    assert_eq!(sink.calls, 2);
    cancel.store(false, Ordering::Release);
    engine.cancel_at = None;
    engine.stale = true;
    assert!(
        evaluate(
            &mut engine,
            &model,
            floors,
            chunk,
            &cancel,
            &mut sink,
            Purpose::Evaluation
        )
        .is_err()
    );
    assert!(engine.invalid);
    assert_eq!(sink.calls, 2);
    engine.stale = false;
    sink.fail = true;
    assert!(
        evaluate(
            &mut engine,
            &model,
            floors,
            chunk,
            &cancel,
            &mut sink,
            Purpose::Evaluation
        )
        .is_err()
    );
    assert!(engine.invalid);
    assert_eq!(sink.calls, 2);
    // Retain a failed test tree; successful fixtures remove only their own files.
    fs::remove_file(first.delivery.receipt).unwrap();
    fs::remove_file(second.delivery.receipt).unwrap();
    fs::remove_dir(root).unwrap();
}
