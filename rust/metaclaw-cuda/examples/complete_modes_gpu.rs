//! Resource-admitted source caller proof, separate from installed profiles.
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_cuda::{
    artifact::{Npz, write_json},
    harp::{
        evaluation::{
            Delivery, DurableOutput, Evaluation, OutputFrame, PreparedEvaluation, Request,
        },
        modes::{Ptx, Resources},
    },
};
use metaclaw_harp::local_coupling::qualification::SourceFloors;
use serde_json::{Value, json};
use std::{
    fs,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::Instant,
};
#[path = "support/rank_one_fixture.rs"]
mod fixture;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn error(e: impl ToString) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, e.to_string())
}
struct Sink {
    root: PathBuf,
    next: usize,
}
impl DurableOutput for Sink {
    type Receipt = PathBuf;
    fn write_and_verify(
        &mut self,
        f: OutputFrame<'_>,
    ) -> std::result::Result<Delivery<PathBuf>, ApiError> {
        let out = self
            .root
            .join(format!("{:02}-{:?}-{:?}", self.next, f.purpose, f.mode));
        fs::create_dir(&out).map_err(error)?;
        let raw_path = out.join("raw.npz");
        let output_path = out.join("output.npz");
        let mut raw = Npz::create(&raw_path).map_err(error)?;
        raw.f64("port", &[5], &f.raw.port).map_err(error)?;
        raw.complex("port_dft", &[f.raw.port_dft.len()], &f.raw.port_dft)
            .map_err(error)?;
        raw.f64(
            "history",
            &[f.raw.history.len(), 3],
            f.raw.history.as_flattened(),
        )
        .map_err(error)?;
        raw.complex(
            "observer_dft",
            &[f.raw.observer_dft.len()],
            &f.raw.observer_dft,
        )
        .map_err(error)?;
        raw.ids(
            "observer_samples",
            &[f.raw.observer_samples.len()],
            &f.raw
                .observer_samples
                .iter()
                .map(|&v| usize::try_from(v).map_err(error))
                .collect::<std::result::Result<Vec<_>, _>>()?,
        )
        .map_err(error)?;
        raw.complex("power_dft", &[f.raw.surface_dft.len()], &f.raw.surface_dft)
            .map_err(error)?;
        raw.f64(
            "copper_state",
            &[f.raw.copper_state.len()],
            &f.raw.copper_state,
        )
        .map_err(error)?;
        raw.f64(
            "copper_endpoint",
            &[f.raw.copper_electric_endpoint.len()],
            &f.raw.copper_electric_endpoint,
        )
        .map_err(error)?;
        raw.f64(
            "port_endpoint",
            &[f.raw.port_electric_endpoint.len()],
            &f.raw.port_electric_endpoint,
        )
        .map_err(error)?;
        raw.f64(
            "zero_endpoint",
            &[f.raw.zero_electric_endpoint.len()],
            &f.raw.zero_electric_endpoint,
        )
        .map_err(error)?;
        raw.finish().map_err(error)?;
        let mut output = Npz::create(&output_path).map_err(error)?;
        let nf = f.frequencies.len();
        output
            .f64(
                "frequencies_hz",
                &[nf],
                &f.frequencies
                    .iter()
                    .map(|x| x.frequency_hz)
                    .collect::<Vec<_>>(),
            )
            .map_err(error)?;
        for (name, values) in [
            (
                "s11",
                f.frequencies.iter().map(|x| x.rf.s11).collect::<Vec<_>>(),
            ),
            ("zin", f.frequencies.iter().map(|x| x.rf.zin).collect()),
            (
                "incident_spectrum",
                f.frequencies
                    .iter()
                    .map(|x| x.rf.incident_spectrum)
                    .collect(),
            ),
        ] {
            output.complex(name, &[nf], &values).map_err(error)?;
        }
        let ni = f.frequencies[0].fields_incident_1w.len();
        let nb = f.frequencies[0].powers.len();
        output
            .complex(
                "fields_incident_1w",
                &[nf, ni],
                &f.frequencies
                    .iter()
                    .flat_map(|x| x.fields_incident_1w.iter().copied())
                    .collect::<Vec<_>>(),
            )
            .map_err(error)?;
        output
            .complex(
                "fields_source_1w",
                &[nf, ni],
                &f.frequencies
                    .iter()
                    .flat_map(|x| x.fields_source_1w.iter().copied())
                    .collect::<Vec<_>>(),
            )
            .map_err(error)?;
        output
            .f64(
                "powers",
                &[nf, nb, 6],
                &f.frequencies
                    .iter()
                    .flat_map(|f| {
                        f.powers.iter().flat_map(|p| {
                            [
                                p.incident,
                                p.accepted,
                                p.radiation,
                                p.copper,
                                p.dielectric,
                                p.closure,
                            ]
                        })
                    })
                    .collect::<Vec<_>>(),
            )
            .map_err(error)?;
        output.finish().map_err(error)?;
        let mut bytes = 0;
        for (path, count) in [(&raw_path, 10), (&output_path, 7)] {
            let file = fs::File::open(path).map_err(error)?;
            bytes += file.metadata().map_err(error)?.len();
            let mut archive = zip::ZipArchive::new(file).map_err(error)?;
            if archive.len() != count {
                return Err(error("wrong readback array count"));
            }
            for index in 0..archive.len() {
                std::io::copy(
                    &mut archive.by_index(index).map_err(error)?,
                    &mut std::io::sink(),
                )
                .map_err(error)?;
            }
        }
        write_json(&out.join("DELIVERY.json"),&json!({"mode":format!("{:?}",f.mode),"purpose":format!("{:?}",f.purpose),"steps":f.raw.completed_steps,"solve_counter":f.raw.solve_counter,"raw_arrays":10,"output_arrays":7,"readback":"allZIPentriesread","durable_bytes":bytes,"closure":f.frequencies.iter().map(|x|x.powers.iter().map(|p|p.closure).collect::<Vec<_>>()).collect::<Vec<_>>() })).map_err(error)?;
        bytes += fs::metadata(out.join("DELIVERY.json"))
            .map_err(error)?
            .len();
        self.next += 1;
        Ok(Delivery {
            receipt: out,
            durable_bytes: bytes,
            artifact_count: 3,
        })
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let request: Value =
        serde_json::from_slice(&fs::read(args.get(1).ok_or("request required")?)?)?;
    let model = fixture::physical(0.5e-12, 256, Some(&[[8, 8, 8]]))?;
    let plan = model.plan().map_err(|e| format!("plan {e:?}"))?;
    let basis = plan
        .operator()
        .select_basis(true)
        .map_err(|e| format!("basis {e:?}"))?;
    let rank = json!({"local_states":plan.electric_indices().len(),"rank":basis.rank(),"is_reduction":basis.is_reduction(),"node_stars":[[8,8,8]]});
    if request["plan_only"].as_bool() == Some(true) {
        println!("{}", rank);
        return Ok(());
    }
    if !basis.is_reduction() {
        return Err("fixture must exercise an actual reduced candidate".into());
    }
    drop(basis);
    drop(plan);
    let out = Path::new(request["out"].as_str().ok_or("out")?);
    fs::create_dir(out)?;
    let fields = fs::read_to_string(request["fields_ptx"].as_str().ok_or("fields PTX")?)?;
    let local = fs::read_to_string(request["local_ptx"].as_str().ok_or("local PTX")?)?;
    let hybrid = fs::read_to_string(request["hybrid_ptx"].as_str().ok_or("hybrid PTX")?)?;
    let cancel = AtomicBool::new(false);
    let started = Instant::now();
    let mut selected = PreparedEvaluation::prepare(
        &model,
        Request::Adaptive,
        SourceFloors {
            absolute_v_s: 1e-30,
            relative: 1e-8,
        },
        Ptx {
            fields: &fields,
            local: &local,
            hybrid: &hybrid,
        },
        Resources {
            device: 0,
            maximum_allocation_bytes: 64 * 1024 * 1024,
            packed_cpml: true,
        },
        NonZeroUsize::new(32).unwrap(),
        &cancel,
        Sink {
            root: out.into(),
            next: 0,
        },
    )?;
    let trials:Vec<_>=selected.trials().iter().map(|x|json!({"mode":format!("{:?}",x.mode),"admitted":x.admitted,"complete_evaluation_s":x.measured_evaluation_s,"vs_direct_s":x.versus_direct.complex_s11_max,"vs_hybrid_s":x.versus_hybrid.complex_s11_max,"vs_direct_field":x.versus_direct.field_group_relative_max,"vs_hybrid_field":x.versus_hybrid.field_group_relative_max})).collect();
    let reference_records:Vec<_>=selected.references().iter().map(|x|json!({"mode":format!("{:?}",x.mode),"counter":x.solve_counter,"path":x.delivery.receipt,"phases":format!("{:?}",x.phases)})).collect();
    let qualification_steps = selected.qualification_steps();
    let preparation_s = selected.preparation_wall_s();
    let selected_mode = selected.selected();
    let mut resident = selected.resident()?;
    let bytes = resident.allocation_bytes();
    let construction_s = resident.construction_wall_s();
    let body = (|| -> Result<Value> {
        let cancelled = resident.evaluate(&AtomicBool::new(true))?;
        if !matches!(
            cancelled,
            Evaluation::Cancelled {
                completed_steps_before_reset: 0,
                started_solves: 0,
                ..
            }
        ) {
            return Err("pre-cancel mismatch".into());
        }
        let Evaluation::Complete(first) = resident.evaluate(&cancel)? else {
            return Err("first cancelled".into());
        };
        let Evaluation::Complete(second) = resident.evaluate(&cancel)? else {
            return Err("second cancelled".into());
        };
        let mut equality = Vec::new();
        for name in ["raw.npz", "output.npz"] {
            let same = fs::read(first.delivery.receipt.join(name))?
                == fs::read(second.delivery.receipt.join(name))?;
            equality.push(json!({"file":name,"bitwise_equal":same}));
            if !same {
                return Err("reset replay changed output bytes".into());
            }
        }
        if (first.solve_counter, second.solve_counter) != (1, 2) {
            return Err("fresh counters".into());
        }
        Ok(
            json!({"pre_cancel_no_output":true,"counters":[first.solve_counter,second.solve_counter],"equality":equality,"first":first.delivery.receipt,"second":second.delivery.receipt,
            "first_phases":format!("{:?}",first.phases),"second_phases":format!("{:?}",second.phases)}),
        )
    })();
    let close = resident.close();
    let close_s = close?;
    let actual = body?;
    let result = json!({"schema":"metaclaw.complete-mode-caller-native/1","status":"PASS","rank":rank,"selected":format!("{selected_mode:?}"),"trials":trials,"reference_records":reference_records,
        "qualification_steps":qualification_steps,"resident_steps":512,"explicit_closes":reference_records.len()+1,"allocation_bytes":bytes,"preparation_s":preparation_s,"selected_construction_s":construction_s,"selected_close_s":close_s,"wall_s":started.elapsed().as_secs_f64(),"actual":actual,
        "scope":"Source correctness with contended desktop; diagnostic durable artifact callback. No installed mode, physical accuracy or speed ranking.","whole_device_reduced_frequency_solver":false});
    write_json(&out.join("RESULT.json"), &result)?;
    println!(
        "{}",
        json!({"result":out.join("RESULT.json"),"selected":format!("{selected_mode:?}")})
    );
    Ok(())
}
