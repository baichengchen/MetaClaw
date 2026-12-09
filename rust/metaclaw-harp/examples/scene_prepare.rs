//! CPU-only general scene compiler readback. It never propagates or opens CUDA.
use metaclaw_harp::{direct::Direct, scene::ScenePlan};
use serde_json::{Value, json};
use std::{io::Write, path::Path, time::Instant};
fn save<T: Copy>(
    out: &Path,
    name: &str,
    items: &[T],
    encode: impl Fn(T) -> Vec<u8>,
) -> std::io::Result<()> {
    let mut file = std::io::BufWriter::new(std::fs::File::create(out.join(format!("{name}.bin")))?);
    for &v in items {
        file.write_all(&encode(v))?;
    }
    file.flush()?;
    file.get_ref().sync_all()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let unaligned = args.len() == 4 && args[3] == "--unaligned";
    if args.len() != 3 && !unaligned {
        return Err("usage: scene_prepare REQUEST_JSON NEW_OUTPUT [--unaligned]".into());
    }
    let out = Path::new(&args[2]);
    std::fs::create_dir(out)?;
    let started = Instant::now();
    let request: Value = serde_json::from_slice(&std::fs::read(&args[1])?)?;
    let plan = if unaligned {
        ScenePlan::from_request_unaligned(
            &request["scene"],
            request.get("candidate"),
            &request["settings"],
        )?
    } else {
        ScenePlan::from_request(
            &request["scene"],
            request.get("candidate"),
            &request["settings"],
        )?
    };
    let admitted = started.elapsed().as_secs_f64();
    let p = plan.prepare_forward(0)?;
    if p.dispersive.is_some() {
        return Err("this preparation export does not include dispersive pole arrays".into());
    }
    let prepared = started.elapsed().as_secs_f64() - admitted;
    let c = p.config();
    let direct = Direct::new(c).map_err(|e| format!("{e:?}"))?;
    drop(direct);
    let f64s = [
        ("mass", p.mesh.mass.as_slice()),
        ("loss", &p.mesh.loss),
        ("sh64", &p.mesh.sh),
        ("ie64", &p.mesh.ie),
        ("pulse", &p.pulse),
    ];
    let f32s = [
        ("widths", p.widths.as_slice()),
        ("sh", &p.sh),
        ("ie", &p.ie),
        ("ca", &p.ca),
        ("cb", &p.cb),
        ("profiles", &p.profiles),
        ("g", &p.g),
    ];
    let mut arrays = serde_json::Map::new();
    if request["write_arrays"] == true {
        for (name, a) in f64s {
            save(out, name, a, |v| v.to_le_bytes().to_vec())?;
            arrays.insert(name.into(), json!({"dtype":"<f8","length":a.len()}));
        }
        for (name, a) in f32s {
            save(out, name, a, |v| v.to_le_bytes().to_vec())?;
            arrays.insert(name.into(), json!({"dtype":"<f4","length":a.len()}));
        }
        save(out, "pec", &p.mesh.pec, |v| vec![v])?;
        arrays.insert(
            "pec".into(),
            json!({"dtype":"u1","length":p.mesh.pec.len()}),
        );
    }
    let observer = p.observer.as_ref().map(|o| json!({
        "offsets":o.offsets,"indices":o.indices,"coefficients":o.coefficients,
        "magnetic":o.magnetic,"frequencies_hz":p.observer_frequencies,
        "request":plan.field_request(),"scope":"native interpolation support; not volume quadrature"
    }));
    let report = json!({"status":"prepared_only","native_dispatches":0,"resource":plan.resource(),"admission_s":admitted,"physical_preparation_s":prepared,
        "host_inclusive_s":started.elapsed().as_secs_f64(),"port_indices":p.indices,"port_g":p.g,"pec_count":p.mesh.pec.iter().filter(|&&v|v!=0).count(),"ne":p.mesh.mass.len(),"nh":p.mesh.sh.len(),
        "dt":p.dt,"steps":p.pulse.len(),"frequencies":p.frequencies,"material_conductivities":p.material_conductivities,"arrays":arrays,"observer":observer});
    std::fs::write(out.join("RESULT.json"), serde_json::to_vec_pretty(&report)?)?;
    println!(
        "{}",
        json!({"status":"prepared_only","output":out,"resource":plan.resource()})
    );
    Ok(())
}
