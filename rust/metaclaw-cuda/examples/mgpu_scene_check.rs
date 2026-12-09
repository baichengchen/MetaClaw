//! Compare the existing Direct owner with the split Direct graphs on CUDA.
use metaclaw_cuda::{
    float64::{CudaNative, Mode},
    harp::CudaDirect,
    multi_gpu::{
        Scalar,
        scene::{PlanOptions, SlabDirect32, SlabDirect64},
    },
};
use metaclaw_harp::{observe::Complex64, scene::ScenePlan};
use serde_json::{Value, json};
use std::{error::Error, fs, io::Write, path::Path};

fn mismatch<T: Scalar>(a: &[T], b: &[T]) -> usize {
    a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|&(x, y)| !x.bit_equal(*y)).count()
}
fn complex(a: &[Complex64], b: &[Complex64]) -> usize {
    2 * a.len().abs_diff(b.len())
        + a.iter()
            .zip(b)
            .map(|(x, y)| {
                usize::from(x.re.to_bits() != y.re.to_bits())
                    + usize::from(x.im.to_bits() != y.im.to_bits())
            })
            .sum::<usize>()
}
fn history(a: &[[f64; 3]], b: &[[f64; 3]]) -> usize {
    3 * a.len().abs_diff(b.len()) + a.iter().zip(b).map(|(x, y)| mismatch(x, y)).sum::<usize>()
}
fn save(dir: &Path, name: &str, value: &Value) -> Result<(), Box<dyn Error>> {
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dir.join(name))?;
    serde_json::to_writer_pretty(&mut f, value)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
macro_rules! compared {
    ($original:ident,$new:ident,$steps:ident,$advance:expr) => {{
        let original=(||{
            $advance?;
            Ok::<_,metaclaw_contracts::ApiError>(($original.outputs()?,$original.diagnostic_state()?))
        })();
        $original.close()?;
        let (original,fields)=original?;
        let result=(||{
            $new.advance($steps)?;
            let (o,f)=($new.outputs()?,$new.diagnostic_state()?);
            let differences=json!({
                "e":mismatch(&fields.e,&f.e),"h":mismatch(&fields.h,&f.h),
                "port":mismatch(&original.port,&o.port),"port_dft":complex(&original.port_dft,&o.port_dft),
                "history":history(&original.history,&o.history),"observer_dft":complex(&original.observer_dft,&o.observer_dft),
                "observer_samples":original.observer_samples.len().abs_diff(o.observer_samples.len())+
                    original.observer_samples.iter().zip(&o.observer_samples).filter(|(a,b)|a!=b).count()
            });
            Ok::<_,metaclaw_contracts::ApiError>(json!({
                "passed":differences.as_object().unwrap().values().all(|x|x.as_u64()==Some(0)),
                "differences":differences,"steps":$steps,"legacy_wall_s":original.propagation_wall_s,
                "slabs":$new.report(),"legacy_observation_samples":original.observer_samples,
                "nonzero_port_bins":original.port_dft.iter().filter(|z|z.re!=0.||z.im!=0.).count(),
            }))
        })();
        $new.close()?;
        result?
    }};
}
fn run(
    ptx: &str,
    request: &Value,
    devices: &[usize],
    precision: &str,
    limit: Option<usize>,
) -> Result<Value, Box<dyn Error>> {
    let p = ScenePlan::from_request(
        &request["scene"],
        request.get("candidate"),
        &request["settings"],
    )?;
    if p.symmetry().is_some() || p.boundary_walls().pmc.contains(&true) {
        return Err(metaclaw_harp::scene::multi_device::WALL_REFUSAL.into());
    }
    let steps = limit
        .unwrap_or(p.steps_per_forward())
        .min(p.steps_per_forward());
    if steps == 0 || p.forward_count() != 1 {
        return Err("Comparison requires a positive step count and one broadband forward.".into());
    }
    let cap = 24usize << 30;
    let gpu = i32::try_from(*devices.first().ok_or("Missing device.")?)?;
    match precision {
        "float32" | "float32-dense" => {
            let prepared = p.prepare_forward(0)?;
            if prepared.dispersive.is_some() {
                return Err(metaclaw_harp::multi_gpu::scene_slab::PHYSICS_REFUSAL.into());
            }
            let mut c = prepared.config();
            if !c.lumped_elements.is_empty() {
                return Err(metaclaw_harp::scene::multi_device::LUMPED_REFUSAL.into());
            }
            if precision == "float32-dense" {
                c.packed_cpml = false;
            }
            let mut original = CudaDirect::new_with_allocation_cap(c, ptx, gpu, Some(cap))?;
            let mut new = match SlabDirect32::new(c, PlanOptions::default(), ptx, devices, cap) {
                Ok(new) => new,
                Err(e) => {
                    original.close()?;
                    return Err(e.into());
                }
            };
            Ok(compared!(original, new, steps, original.advance(steps)))
        }
        "float64" => {
            let prepared = p.prepare_forward_f64(0)?;
            let c = prepared.rank_one_config()?;
            let mut original = CudaNative::new(Mode::Direct(&c), ptx, gpu, cap)?;
            let mut new = match SlabDirect64::new(c, PlanOptions::default(), ptx, devices, cap) {
                Ok(new) => new,
                Err(e) => {
                    original.close()?;
                    return Err(e.into());
                }
            };
            Ok(compared!(
                original,
                new,
                steps,
                original.advance(steps, || false)
            ))
        }
        _ => Err("Precision must be float32, float32-dense or float64.".into()),
    }
}
fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if !(5..=6).contains(&args.len()) {
        return Err(
            "Usage: mgpu_scene_check PTX NEW_OUT_DIR REQUEST_JSON DEVICES PRECISION [STEPS]".into(),
        );
    }
    let ptx = fs::read_to_string(&args[0])?;
    let dir = Path::new(&args[1]);
    let request: Value = serde_json::from_slice(&fs::read(&args[2])?)?;
    let devices = args[3]
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let limit = args.get(5).map(|s| s.parse()).transpose()?;
    fs::create_dir(dir)?;
    save(dir, "request.json", &request)?;
    let result = run(&ptx, &request, &devices, &args[4], limit);
    match result {
        Ok(v) => {
            save(dir, "result.json", &v)?;
            if v["passed"] != true {
                return Err("GPU bit comparison failed.".into());
            }
        }
        Err(e) => {
            save(dir, "error.json", &json!({"error":e.to_string()}))?;
            return Err(e);
        }
    }
    Ok(())
}
