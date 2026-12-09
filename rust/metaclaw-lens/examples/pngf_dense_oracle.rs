//! Bounded JSON-lines differential over the actual Rust dielectric PNGF API.
use metaclaw_contracts::ApiError;
use metaclaw_lens::{pngf_dense as dense, pngf_voxel as voxel};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

fn real(values: &[f64], shape: &[usize]) -> Value {
    json!({"shape":shape,"dtype":"float64","data":values})
}
fn complex(values: &[Complex64], shape: &[usize]) -> Value {
    json!({"shape":shape,"dtype":"complex128","data":values.iter().map(|z|[z.re,z.im]).collect::<Vec<_>>()})
}
fn parse<T: serde::de::DeserializeOwned>(v: &Value) -> Result<T, ApiError> {
    serde_json::from_value(v.clone()).map_err(|e| ApiError::invalid(e.to_string()))
}
fn numbers(v: &Value) -> Result<Vec<Complex64>, ApiError> {
    let data: Vec<[f64; 2]> = parse(&v["data"])?;
    Ok(data.into_iter().map(|[re, im]| Complex64::new(re, im)).collect())
}
fn fields(v: &Value) -> Result<dense::FieldColumns, ApiError> {
    let shape: Vec<usize> = parse(&v["shape"])?;
    if shape.len() != 3 || shape[1] != 3 {
        return Err(ApiError::invalid("Expected [points,3,columns]"));
    }
    dense::FieldColumns::new(shape[0], shape[2], numbers(v)?)
}
fn encoded_fields(v: &dense::FieldColumns) -> Value {
    complex(v.values(), &[v.points(), 3, v.columns()])
}
fn run(input: &Value) -> Result<Value, ApiError> {
    if input.get("mask").is_some() {
        return run_fft(input);
    }
    if input["operation"] == "voxel" {
        let geometry = voxel::voxelize_candidate(&input["scene"], &input["candidate"])?;
        let admission = voxel::dense_preflight(&input["scene"], &input["candidate"], Some(3));
        return Ok(json!({
            "positions":real(&geometry.positions_m.iter().flatten().copied().collect::<Vec<_>>(), &[geometry.positions_m.len(),3]),
            "volumes":real(&geometry.volumes_m3, &[geometry.volumes_m3.len()]),
            "eps":complex(&geometry.permittivity,&[geometry.permittivity.len()]),
            "geometry":geometry.evidence,"admission":admission.evidence
        }));
    }
    let pos: Vec<[f64; 3]> = parse(&input["positions"])?;
    let volume: Vec<f64> = parse(&input["volumes"])?;
    let frequency: f64 = parse(&input["frequency"])?;
    let bank = dense::DielectricBank::prepare("differential", &pos, &volume, frequency, 256<<20, &|| false)?;
    let eps = numbers(&input["eps"])?;
    let incident = fields(&input["incident"])?;
    let background = fields(&input["background"])?;
    let probes: Vec<[f64; 3]> = parse(&input["probes"])?;
    let request = dense::VolumeRequest {
        permittivity: &eps, incident: &incident, observation_points_m: &probes,
        background: &background, candidate_id: input["id"].as_str().ok_or_else(||ApiError::invalid("Missing case ID"))?,
        fresh_solution_requested: true,
    };
    let result = dense::solve_volume(&bank, &request, &||false)?;
    Ok(json!({"total_fields":encoded_fields(&result.total_fields),
        "background_fields":encoded_fields(&result.background_fields),
        "scattered_fields":encoded_fields(&result.scattered_fields),
        "reduced_dipoles":encoded_fields(&result.reduced_dipoles),
        "green":complex(bank.green(), &[pos.len()*3,pos.len()*3]),
        "evidence":result.evidence}))
}
fn run_fft(input: &Value) -> Result<Value, ApiError> {
    use metaclaw_lens::{pngf_fft as fft, pngf_lattice::{Permittivity, lattice_from_mask}};
    let eps: [f64; 2] = parse(&input["eps"])?;
    let eps = Permittivity::Uniform(Complex64::new(eps[0], eps[1]));
    let mask: Vec<bool> = parse(&input["mask"])?;
    let lattice = lattice_from_mask("differential-lattice", &mask, parse(&input["shape"])?,
        parse(&input["pitch"])?, parse(&input["origin"])?, &eps, Some(parse(&input["rotation"])?))?;
    let frequency: f64 = parse(&input["frequency"])?;
    let spectrum = fft::GreenSpectrum::prepare(&lattice, frequency, fft::SpectrumPrecision::Complex128,
        "differential-spectrum", 256<<20, &|| false)?;
    let mut work = fft::GreenWorkspace::new(&spectrum, 256<<20)?;
    let incident = fields(&input["incident"])?;
    let background = fields(&input["background"])?;
    let probes: Vec<[f64; 3]> = parse(&input["probes"])?;
    let request = fft::UniformRequest {
        permittivity:&eps, incident:&incident, observation_points_m:&probes, background:&background,
        candidate_id:input["id"].as_str().ok_or_else(||ApiError::invalid("Case ID absent"))?,
        frequency_hz:Some(frequency), residual_tolerance:fft::RESIDUAL_TOLERANCE,
    };
    let solved = fft::solve_uniform(&lattice, &spectrum, &mut work, &request, 256<<20, &||false)?;
    let v = numbers(&input["vector"])?;
    let mut out = vec![Complex64::new(0.,0.); v.len()];
    spectrum.apply(&v, &mut out, &mut work, &||false)?;
    Ok(json!({"total_fields":encoded_fields(&solved.total_fields),
        "background_fields":encoded_fields(&solved.background_fields),
        "scattered_fields":encoded_fields(&solved.scattered_fields),
        "reduced_dipoles":encoded_fields(&solved.reduced_dipoles),
        "operator":complex(&out,&[lattice.count(),3]), "evidence":solved.evidence}))
}
fn main() {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut bytes = Vec::new();
        let n = (&mut input).take(16*1024*1024+1).read_until(b'\n', &mut bytes).expect("read");
        if n == 0 {break;}
        if n > 16*1024*1024 {std::process::exit(2);}
        let v:Value=serde_json::from_slice(&bytes).expect("bounded input JSON");
        let row = match run(&v) {
            Ok(value)=>json!({"ok":true,"id":v["id"],"value":value}),
            Err(error)=>json!({"ok":false,"id":v["id"],"error":error.to_string()}),
        };
        serde_json::to_writer(&mut output, &row).expect("output JSON");
        writeln!(output).expect("newline");
    }
}
