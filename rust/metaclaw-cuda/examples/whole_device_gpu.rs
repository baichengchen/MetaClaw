//! Bounded reduced-equation native proof, zero full-grid or antenna solves.
use metaclaw_cuda::{
    artifact::write_json,
    whole_device::{Limits, Mode, OnlineSession},
};
use metaclaw_harp::whole_device::{
    accuracy::{EmpiricalInput, FrozenEvidence, ResidualInput},
    preparation::{AffineCoefficients, CoefficientsInput, Limits as PreparationLimits},
    response::{AccuracyPolicy, Complex64},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
fn pairs(v: &[Complex64]) -> Vec<[f64; 2]> {
    v.iter().map(|z| [z.re, z.im]).collect()
}
fn model(v: &Value) -> AffineCoefficients {
    let p = if v.get("preparation").is_some() {
        &v["preparation"]
    } else {
        v
    };
    let c = p.get("coefficients").unwrap_or(p);
    AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &values(&c["knots"]),
            masses: &values(&c["masses"]),
            intrinsic_losses: &values(&c["losses"]),
            skew: &values(&c["J"]),
            terminal: &values(&c["b"]),
            z0: p.get("z0").and_then(Value::as_f64).unwrap_or(50.),
            family_id: p["family_id"].as_str().unwrap(),
            frequency_band_hz: [0.01, 5.],
            full_dimension: 17,
            accuracy_scope: "unqualified synthetic algebra",
        },
        PreparationLimits::default(),
    )
    .unwrap()
}
fn run(v: &Value, label: &str, mode: Mode, library: &Path, out: &Path) -> Result<Value> {
    let model = model(v);
    let mut factor_arrays = Vec::new();
    let mut inputs = Vec::new();
    if let Some(factors) = v.get("residual_factors") {
        for f in factors.as_array().unwrap() {
            factor_arrays.push(values(&f["values"]));
        }
        for (i, f) in factors.as_array().unwrap().iter().enumerate() {
            inputs.push(ResidualInput {
                interval: [
                    f["interval"][0].as_f64().unwrap(),
                    f["interval"][1].as_f64().unwrap(),
                ],
                rows: f["rows"].as_u64().unwrap() as usize,
                values: &factor_arrays[i],
            });
        }
    }
    let frequencies = if inputs.is_empty() {
        Vec::new()
    } else {
        values(&v["empirical"]["frequencies_hz"])
    };
    let proof = if inputs.is_empty() {
        None
    } else {
        Some(
            FrozenEvidence::bind_offline_evidence(
                &model,
                &inputs,
                Some(EmpiricalInput {
                    parameter_domain: [0.2, 1.8],
                    frequencies_hz: &frequencies,
                    residual_norm_limit: 10.,
                    evidence_reference: "synthetic algebra policy fixture; not physical validation",
                }),
                64 * 1024 * 1024,
            )
            .map_err(|e| format!("{e:?}"))?,
        )
    };
    let begin = Instant::now();
    let mut session = OnlineSession::new(
        &model,
        proof.as_ref(),
        mode,
        Limits {
            batch_size: 3,
            maximum_device_bytes: 64 * 1024 * 1024,
            maximum_host_bytes: 64 * 1024 * 1024,
        },
        library,
        0,
    )?;
    let preparation_s = begin.elapsed().as_secs_f64();
    let directory = out.join(label);
    fs::create_dir(&directory)?;
    let body = (|| -> Result<Value> {
        let cases = v["cases"].as_array().unwrap();
        let mut rows = Vec::new();
        let mut worst = 0f64;
        let mut previous = None;
        let mut dense = 0usize;
        for (index, case) in cases.iter().enumerate() {
            let width = case["width"].as_f64().unwrap();
            let f = values(&case["frequencies_hz"]);
            let result = session.evaluate(
                model.family_id(),
                width,
                &f,
                AccuracyPolicy::Diagnostic,
                true,
                proof.is_some(),
                || false,
            )?;
            let r = &result.response;
            let raw = json!({"state":pairs(r.reduced_states.as_ref().unwrap()),"voltage":pairs(&r.voltage),"current":pairs(&r.current),"s11":pairs(&r.s11),"impedance":r.impedance.iter().map(|v|v.map(|z|[z.re,z.im])).collect::<Vec<_>>(),"residual_norm":r.residual_norm,"counter":r.fresh_solve_count,"factor_dimension":result.factor_dimension,"cublas_version":result.cublas_version,"owned_device_bytes":result.owned_device_bytes,"timings":{"admission_assembly_s":r.timings.preparation_s,"host_batch_assembly_s":result.host_batch_assembly_s,"library_transfer_factor_solve_and_pivot_validation_s":r.timings.shifted_solves_s,"host_state_recovery_and_voltage_s":result.host_state_recovery_and_voltage_s,"host_residual_s":r.timings.residual_s,"host_output_s":r.timings.output_s,"total_evaluate_s":r.timings.total_s},"scope":result.numerical_scope});
            write_json(&directory.join(format!("query-{index:02}.json")), &raw)?;
            for name in ["state", "voltage", "current", "s11", "impedance"] {
                if let Some(expected) = case.get(name) {
                    for (actual, expected) in raw[name]
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(expected.as_array().unwrap())
                    {
                        let delta = (Complex64::new(
                            actual[0].as_f64().unwrap(),
                            actual[1].as_f64().unwrap(),
                        ) - Complex64::new(
                            expected[0].as_f64().unwrap(),
                            expected[1].as_f64().unwrap(),
                        ))
                        .norm();
                        worst = worst.max(delta);
                        if delta > 2e-13 {
                            return Err(format!("{label}/{index}/{name}: {delta}").into());
                        }
                    }
                }
            }
            if let Some(expected) = case.get("residual_norm") {
                for (&a, b) in r
                    .residual_norm
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(values(expected))
                {
                    let delta = (a - b).abs();
                    worst = worst.max(delta);
                    if delta > 2e-13 {
                        return Err("residual parity".into());
                    }
                }
            }
            if r.fresh_solve_count != index as u64 + 1 {
                return Err("fresh counter".into());
            }
            dense += result.dense_solves;
            previous = Some(raw);
            rows.push(json!({"query":index,"counter":r.fresh_solve_count,"dense_solves":result.dense_solves,"factor_dimension":result.factor_dimension}));
        }
        let last = cases.last().unwrap();
        let f = values(&last["frequencies_hz"]);
        let width = last["width"].as_f64().unwrap();
        let counter = session.fresh_solve_count();
        let mut polls = 0;
        let cancelled = session.evaluate(
            model.family_id(),
            width,
            &f,
            AccuracyPolicy::Diagnostic,
            true,
            proof.is_some(),
            || {
                polls += 1;
                polls == 3
            },
        );
        if !cancelled
            .as_ref()
            .err()
            .is_some_and(|e| e.to_string().contains("cancelled after completed batch"))
            || session.fresh_solve_count() != counter
        {
            return Err("cancel publication/counter".into());
        }
        let result = session.evaluate(
            model.family_id(),
            width,
            &f,
            AccuracyPolicy::Diagnostic,
            true,
            proof.is_some(),
            || false,
        )?;
        let previous = previous.unwrap();
        for (name, actual) in [
            (
                "state",
                pairs(result.response.reduced_states.as_ref().unwrap()),
            ),
            ("voltage", pairs(&result.response.voltage)),
            ("current", pairs(&result.response.current)),
            ("s11", pairs(&result.response.s11)),
        ] {
            if serde_json::to_value(actual)? != previous[name] {
                return Err(format!("fresh repeat bitwise {name}").into());
            }
        }
        dense += result.dense_solves;
        Ok(
            json!({"rows":rows,"max_absolute_error":worst,"completed_dense_solves":dense,"cancelled_fenced_dense_solves":3,"cancel_no_result":true,"fresh_repeat_exact":true,"fresh_counter":result.response.fresh_solve_count,"cublas_version":result.cublas_version,"owned_device_bytes":result.owned_device_bytes}),
        )
    })();
    let close_start = Instant::now();
    let closed = session.close();
    let close_s = close_start.elapsed().as_secs_f64();
    write_json(
        &directory.join("CLOSE.json"),
        &json!({"explicit_close":closed.is_ok(),"close_s":close_s,"error":closed.as_ref().err().map(ToString::to_string)}),
    )?;
    closed?;
    let result = body?;
    Ok(
        json!({"label":label,"creation_s":preparation_s,"close_s":close_s,"result":result,"explicit_close":true}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: whole_device_gpu OUT CUBLAS_ABSOLUTE PREFLIGHT".into());
    }
    let out = PathBuf::from(&args[1]);
    fs::create_dir(&out)?;
    let pre: Value = serde_json::from_slice(&fs::read(&args[3])?)?;
    if pre["admitted"] != true || pre["allocation_cap_bytes"] != 64 * 1024 * 1024 {
        return Err("resource admission required".into());
    }
    let library = Path::new(&args[2]);
    let mut rows = Vec::new();
    let started = Instant::now();
    for (text, name, mode) in [
        (
            include_str!(
                "../../metaclaw-harp/tests/fixtures/whole-device-response-original-01.json"
            ),
            "general",
            Mode::Full,
        ),
        (
            include_str!(
                "../../metaclaw-harp/tests/fixtures/whole-device-electric-original-01.json"
            ),
            "electric",
            Mode::Electric { electric_rank: 2 },
        ),
        (
            include_str!(
                "../../metaclaw-harp/tests/fixtures/whole-device-accuracy-original-01.json"
            ),
            "residual",
            Mode::Full,
        ),
    ] {
        rows.push(run(
            &serde_json::from_str(text)?,
            name,
            mode,
            library,
            &out,
        )?);
    }
    let result = json!({"schema":"metaclaw.whole-device-cuda-native/1","status":"PASS","rows":rows,"explicit_closes":3,"wall_s":started.elapsed().as_secs_f64(),"native_antenna_solves":0,"scope":"Synthetic reduced complex128 equations; original CPU dense/quadratic/QR oracles. Host assembly/readback/output remains. No physical/installed/performance qualification."});
    write_json(&out.join("RESULT.json"), &result)?;
    println!("{}", json!({"result":out.join("RESULT.json")}));
    Ok(())
}
