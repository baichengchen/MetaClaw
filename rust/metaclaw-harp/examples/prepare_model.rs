//! Export genuinely Rust-prepared native buffers from an explicit physical model.
//! This executable never reads a prepared oracle or imports Python.
use metaclaw_harp::{compiled::PreparedPhysical, prepare::PackedCpml};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

fn array<const N: usize>(
    root: &Path,
    manifest: &mut serde_json::Map<String, Value>,
    name: &str,
    dtype: &str,
    shape: Vec<usize>,
    data: impl Iterator<Item = [u8; N]>,
) {
    let file_name = format!("{name}.bin");
    let mut output = BufWriter::with_capacity(
        1024 * 1024,
        File::create_new(root.join(&file_name)).unwrap(),
    );
    let mut count = 0usize;
    for bytes in data {
        output.write_all(&bytes).unwrap();
        count += 1;
    }
    output.flush().unwrap();
    assert_eq!(count, shape.iter().product::<usize>());
    manifest.insert(
        name.into(),
        json!({"path":file_name,"dtype":dtype,"shape":shape,"bytes":N*count}),
    );
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3, "model.json new-output-directory");
    let input = Path::new(&args[1]);
    let out = Path::new(&args[2]);
    fs::create_dir(out).expect("exclusive new output directory");
    let v: Value = serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let started = Instant::now();
    let p =
        PreparedPhysical::from_model_json(&v).expect("Rust physical model admission/preparation");
    let preparation_s = started.elapsed().as_secs_f64();
    let packed = PackedCpml::new(&p.mesh.layout, &p.profiles).unwrap();
    let mut arrays = serde_json::Map::new();
    for (name, data) in [
        ("widths", &p.widths),
        ("sh", &p.sh),
        ("ie", &p.ie),
        ("ca", &p.ca),
        ("cb", &p.cb),
        ("profiles", &p.profiles),
        ("g", &p.port.g),
    ] {
        array(
            out,
            &mut arrays,
            name,
            "<f4",
            vec![data.len()],
            data.iter().map(|x| x.to_le_bytes()),
        );
    }
    for (name, data) in [
        ("pulse", &p.pulse),
        ("frequencies", &p.frequencies),
        ("skin_alpha", &p.copper.alpha),
        ("skin_beta", &p.copper.beta),
        ("skin_coupling", &p.copper.coupling),
        ("port_mode_u", &p.port.u),
        ("obs_coefficients", &p.observer.coefficients),
        ("obs_frequencies", &p.frequencies),
        ("mon_scales", &p.power.scales),
        ("mesh_mass", &p.mesh.mass),
        ("mesh_loss", &p.mesh.loss),
        ("mesh_dielectric_loss", &p.mesh.dielectric_loss),
        ("mesh_copper_loss", &p.mesh.copper_loss),
        ("skin_areas", &p.surface.areas),
        ("skin_area_over_mass", &p.surface.area_over_mass),
    ] {
        array(
            out,
            &mut arrays,
            name,
            "<f8",
            vec![data.len()],
            data.iter().map(|x| x.to_le_bytes()),
        );
    }
    for (name, data) in [
        ("indices", &p.port.indices),
        ("skin_indices", &p.surface.indices),
        ("port_zero_indices", &p.port.zero_indices),
        ("obs_offsets", &p.observer.offsets),
        ("obs_indices", &p.observer.indices),
        ("mon_indices", &p.power.indices),
        ("mon_loss_indices", &p.power.loss_indices),
    ] {
        array(
            out,
            &mut arrays,
            name,
            "<i8",
            vec![data.len()],
            data.iter()
                .map(|&x| i64::try_from(x).unwrap().to_le_bytes()),
        );
    }
    array(
        out,
        &mut arrays,
        "layout",
        "<i4",
        vec![31],
        p.mesh.layout.v.iter().map(|x| x.to_le_bytes()),
    );
    array(
        out,
        &mut arrays,
        "cpml_rank",
        "<i4",
        vec![packed.rank.len()],
        packed.rank.iter().map(|x| x.to_le_bytes()),
    );
    array(
        out,
        &mut arrays,
        "cpml_descriptors",
        "<i4",
        vec![12, 2],
        packed
            .descriptors
            .iter()
            .flatten()
            .map(|&x| i32::try_from(x).unwrap().to_le_bytes()),
    );
    array(
        out,
        &mut arrays,
        "pec",
        "|u1",
        vec![p.mesh.pec.len()],
        p.mesh.pec.iter().map(|&x| [x]),
    );
    array(
        out,
        &mut arrays,
        "obs_magnetic",
        "|u1",
        vec![p.observer.magnetic.len()],
        p.observer.magnetic.iter().map(|&x| [u8::from(x)]),
    );
    array(
        out,
        &mut arrays,
        "mon_magnetic",
        "|u1",
        vec![p.power.magnetic.len()],
        p.power.magnetic.iter().map(|&x| [u8::from(x)]),
    );
    array(
        out,
        &mut arrays,
        "mon_terms",
        "<f8",
        vec![p.power.boxes[0].terms.len(), 6],
        p.power.boxes[0]
            .terms
            .iter()
            .flatten()
            .map(|x| x.to_le_bytes()),
    );
    let monitors:Vec<_>=p.power.boxes.iter().enumerate().map(|(i,b)|json!({"ordinal":i,"bounds_m":b.bounds,"selection":{"plane_indices":b.planes,"bounds_m":b.bounds},"terms":b.terms})).collect();
    let surface = json!({"bounds_m":p.power.boxes[0].bounds,"selection":{"plane_indices":p.power.boxes[0].planes,"bounds_m":p.power.boxes[0].bounds},"monitors":monitors,
        "loss_start":p.power.loss_start,"skin_start":p.power.skin_start,"mode_start":p.power.mode_start,"zero_start":p.power.zero_start});
    let request = &v["field_request"];
    let metadata = json!({"schema":"metaclaw.harp.rust-prepared/1","scope":"Native Rust physical preparation; no propagation and no continuum admission","physical_model":input,"arrays":arrays,
        "ne":p.mesh.layout.count(true),"nh":p.mesh.layout.count(false),"dt":p.dt,"steps":p.pulse.len(),"resistance":50.,"port_metric":p.port.metric,"packed_cpml":true,"packed_electric_length":packed.electric_len,"packed_magnetic_length":packed.magnetic_len,
        "field_points":request["points"].as_array().unwrap().len(),"field_components":request["components"],"field_point_ids":request["points"].as_array().unwrap().iter().map(|x|x["id"].clone()).collect::<Vec<_>>(),
        "field_normalization":{"available_power_w":request["available_power_w"],"source_floor_abs_v_s":request["source_floor_abs_v_s"],"source_floor_relative":request["source_floor_relative"]},
        "surface":surface,"constitutive_input":v["constitutive"],"preparation_s":preparation_s,"total_s_including_output_io":started.elapsed().as_secs_f64(),"complete":true});
    fs::write(
        out.join("model.json"),
        serde_json::to_string_pretty(&v).unwrap() + "\n",
    )
    .unwrap();
    fs::write(
        out.join("prepared.json"),
        serde_json::to_string_pretty(&metadata).unwrap() + "\n",
    )
    .unwrap();
    println!(
        "{}",
        json!({"manifest":out.join("prepared.json"),"preparation_s":preparation_s,"total_s":started.elapsed().as_secs_f64()})
    );
}
