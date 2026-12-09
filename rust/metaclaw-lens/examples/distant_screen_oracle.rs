//! Bounded numerical differential harness, not a production job endpoint.
use metaclaw_contracts::ApiError;
use metaclaw_lens::distant_screen as screen;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};
fn run(v: Value) -> Result<Value, ApiError> {
    let err = |e| ApiError::invalid(format!("Invalid oracle value: {e}"));
    if v["operation"] == "export_distant" {
        use metaclaw_lens::distant_result::{Arrays, Complete, Values};
        let mut arrays = Arrays::default();
        for a in v["arrays"]
            .as_array()
            .ok_or_else(|| ApiError::invalid("Array list required"))?
        {
            let name = a["name"]
                .as_str()
                .ok_or_else(|| ApiError::invalid("Array name absent"))?;
            let shape = serde_json::from_value(a["shape"].clone()).map_err(err)?;
            let values = if a["dtype"] == "float64" {
                Values::Real(serde_json::from_value(a["values"].clone()).map_err(err)?)
            } else if a["dtype"] == "complex128" {
                let pairs: Vec<[f64; 2]> =
                    serde_json::from_value(a["values"].clone()).map_err(err)?;
                Values::Complex(pairs.into_iter().map(|v| C::new(v[0], v[1])).collect())
            } else {
                return Err(ApiError::invalid("Unknown array dtype"));
            };
            arrays.insert(name, shape, values)?;
        }
        let directory = std::path::Path::new(
            v["directory"]
                .as_str()
                .ok_or_else(|| ApiError::invalid("Directory absent"))?,
        );
        let mut complete = Complete {
            result: v["result"].clone(),
            arrays,
        };
        metaclaw_lens::distant_outputs::save(directory, &mut complete)?;
        let reopened = metaclaw_lens::planar_outputs::verify(directory)?;
        if reopened != complete.result {
            return Err(ApiError::invalid("Reopened result differs"));
        }
        return Ok(reopened);
    }
    if v["operation"] == "verify_distant" {
        return metaclaw_lens::planar_outputs::verify(std::path::Path::new(
            v["directory"]
                .as_str()
                .ok_or_else(|| ApiError::invalid("Directory absent"))?,
        ));
    }
    if v["operation"] == "collimation" {
        let mut progress = Vec::new();
        let output = metaclaw_lens::distant_collimation::run(
            &v["scene"],
            metaclaw_lens::planar_result::EvaluationIdentity {
                run_id: "migration-oracle",
                new_candidate_id: "migration-oracle",
                created_at: "2026-10-13T00:00:00.000Z",
            },
            512 << 20,
            &mut || Ok(()),
            &mut |v| {
                progress.push(v);
                Ok(())
            },
        )?;
        return Ok(
            json!({"result":output.result,"arrays":output.arrays.oracle(),"progress":progress}),
        );
    }
    if v["operation"] == "finite_focus" {
        let mut progress = Vec::new();
        let output = metaclaw_lens::distant_focus::run(
            &v["scene"],
            metaclaw_lens::planar_result::EvaluationIdentity {
                run_id: "migration-oracle",
                new_candidate_id: "migration-oracle",
                created_at: "2026-10-13T00:00:00.000Z",
            },
            512 << 20,
            &mut || Ok(()),
            &mut |v| {
                progress.push(v);
                Ok(())
            },
        )?;
        return Ok(
            json!({"result":output.result,"arrays":output.arrays.oracle(),"progress":progress}),
        );
    }
    if v["operation"] == "half_power" {
        return metaclaw_lens::distant_measurement::half_power(
            &serde_json::from_value::<Vec<f64>>(v["coordinate"].clone()).map_err(err)?,
            &serde_json::from_value::<Vec<f64>>(v["power"].clone()).map_err(err)?,
        );
    }
    if v["operation"] == "minimize" {
        let kind = v["kind"].as_str().unwrap();
        let mut trace = Vec::new();
        let result = metaclaw_lens::distant_measurement::minimize(
            v["lower"].as_f64().unwrap(),
            v["upper"].as_f64().unwrap(),
            v["tolerance"].as_f64().unwrap(),
            &mut |x| {
                let y = match kind {
                    "quadratic" => (x - 0.371).powi(2),
                    "quartic" => (x - 0.271).powi(4) + 0.07 * x,
                    "boundary" => x,
                    "flat" => 1.,
                    "wave" => (5. * x).sin() + 0.3 * x * x,
                    _ => return Err(ApiError::invalid("Unknown objective")),
                };
                trace.push([x, y]);
                Ok(y)
            },
        )?;
        return Ok(
            json!({"x":result.x,"value":result.value,"evaluations":result.evaluations,"converged":result.converged,"trace":trace}),
        );
    }
    if v["operation"] == "model" || v["operation"] == "measure" {
        let scene = metaclaw_lens::planar_contract::validate_scene(&v["scene"])?;
        let candidate = metaclaw_lens::distant_model::synthesize(
            &scene,
            "migration-oracle",
            v["collimation"] == true,
            &mut || Ok(()),
        )?;
        let f = scene["reference_frequency_Hz"].as_f64().unwrap();
        let weights = metaclaw_lens::planar_weights::excitation_weights(
            &scene["tx"],
            &scene["beams"][0]["tx"],
            f,
            Some(f),
            false,
        )?;
        let ideal = if v["ideal"] == true {
            Some(
                serde_json::from_value(scene["distant_focus"]["phase_design_target_m"].clone())
                    .map_err(err)?,
            )
        } else {
            None
        };
        let current = metaclaw_lens::distant_model::Screen::new(
            &scene["tx"],
            &weights,
            &candidate["lenses"][0],
            f,
            v["count"].as_u64().unwrap() as usize,
            ideal,
            v["bare"] == true,
            32 << 20,
            &mut || Ok(()),
        )?;
        if v["operation"] == "measure" {
            let measured = metaclaw_lens::distant_measurement::measured_case(
                &current,
                serde_json::from_value(v["target"].clone()).map_err(err)?,
                &serde_json::from_value::<Vec<f64>>(v["axial"].clone()).map_err(err)?,
                v["extent"].as_f64().unwrap(),
                v["step"].as_f64().unwrap(),
                v["keep_dense"] == true,
                &mut || Ok(()),
            )?;
            let mut arrays = serde_json::Map::new();
            for (name, fields) in measured.fields {
                arrays.insert(
                    name,
                    json!(
                        fields
                            .into_iter()
                            .map(|p| p.map(|c| [c.re, c.im]))
                            .collect::<Vec<_>>()
                    ),
                );
            }
            return Ok(
                json!({"data":measured.data,"fields":arrays,"coordinates":measured.coordinates,"dense_shape":measured.dense_shape}),
            );
        }
        let points = serde_json::from_value::<Vec<[f64; 3]>>(v["points"].clone()).map_err(err)?;
        let fields = current.field(&points, &mut || Ok(()))?;
        let target: [f64; 3] = serde_json::from_value(v["target"].clone()).map_err(err)?;
        let (matched, transfer) = current.matched_weights(
            &weights.iter().map(|v| v.norm()).collect::<Vec<_>>(),
            target,
            &mut || Ok(()),
        )?;
        let plane = current.plane(
            target[2],
            [target[0], target[1]],
            0.005,
            0.005,
            1.,
            screen::Precision::Complex128,
            &mut || Ok(()),
        )?;
        let fields_encode = |f: Vec<[C; 3]>| {
            json!(
                f.into_iter()
                    .map(|p| p.map(|c| [c.re, c.im]))
                    .collect::<Vec<_>>()
            )
        };
        let array_encode =
            |f: Vec<C>| json!(f.into_iter().map(|c| [c.re, c.im]).collect::<Vec<_>>());
        return Ok(
            json!({"candidate":candidate,"surface":current.surface,"incident":fields_encode(current.incident),"transmission":array_encode(current.transmission),"correction":fields_encode(current.correction),"fields":fields_encode(fields),"matched":array_encode(matched),"transfer":array_encode(transfer),"x":plane.x,"y":plane.y,"plane":fields_encode(plane.fields),"padded":plane.padded}),
        );
    }
    if v["operation"] == "sizes" {
        let values: Vec<usize> = serde_json::from_value(v["values"].clone()).map_err(err)?;
        return Ok(json!(
            values
                .into_iter()
                .map(screen::next_fast_len)
                .collect::<Result<Vec<_>, _>>()?
        ));
    }
    let surface = screen::Surface {
        size: serde_json::from_value(v["size"].clone()).map_err(err)?,
        origin: serde_json::from_value(v["origin"].clone()).map_err(err)?,
        cells: serde_json::from_value(v["cells"].clone()).map_err(err)?,
    };
    let count = v["count"]
        .as_u64()
        .ok_or_else(|| ApiError::invalid("Count absent"))? as usize;
    let raw: Vec<[[f64; 2]; 3]> = serde_json::from_value(v["correction"].clone()).map_err(err)?;
    let correction = raw
        .into_iter()
        .map(|p| p.map(|c| C::new(c[0], c[1])))
        .collect::<Vec<_>>();
    let (points, cells, area) = surface.grid(count)?;
    let plane = screen::plane(
        &correction,
        surface,
        count,
        v["z"].as_f64().unwrap(),
        v["frequency"].as_f64().unwrap(),
        serde_json::from_value(v["center"].clone()).map_err(err)?,
        v["padding"].as_f64().unwrap(),
        if v["precision"] == "complex64" {
            screen::Precision::Complex64
        } else {
            screen::Precision::Complex128
        },
        32 << 20,
        &mut || Ok(()),
    )?;
    let z = v["z"].as_f64().unwrap();
    let output_points = plane
        .y
        .iter()
        .flat_map(|y| plane.x.iter().map(move |x| [*x, *y, z]))
        .collect::<Vec<_>>();
    let direct = screen::direct(
        &output_points,
        &points,
        &correction,
        area,
        v["frequency"].as_f64().unwrap(),
        &mut || Ok(()),
    )?;
    let probes: Vec<[f64; 2]> = serde_json::from_value(v["probes"].clone()).map_err(err)?;
    let sampled = screen::sample(&plane, &probes)?;
    let encode = |f: Vec<[C; 3]>| {
        json!(
            f.into_iter()
                .map(|p| p.map(|c| [c.re, c.im]))
                .collect::<Vec<_>>()
        )
    };
    Ok(
        json!({"surface":points,"cells":cells,"area":area,"x":plane.x,"y":plane.y,"padded":plane.padded,"fields":encode(plane.fields),"direct":encode(direct),"sampled":encode(sampled)}),
    )
}
fn main() -> io::Result<()> {
    // Full retained215-array finite-focus export is about42MiB as JSON.
    // This example-only input bound does not change the production job API.
    const INPUT_BYTES: usize = 64 << 20;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut raw = Vec::new();
        input
            .by_ref()
            .take((INPUT_BYTES + 1) as u64)
            .read_until(b'\n', &mut raw)?;
        if raw.is_empty() {
            break;
        }
        if raw.len() > INPUT_BYTES || !raw.ends_with(b"\n") {
            return Err(io::Error::other("Bounded complete line required"));
        }
        let result = serde_json::from_slice(&raw)
            .map_err(|e| ApiError::invalid(e.to_string()))
            .and_then(run);
        let value = match result {
            Ok(v) => json!({"ok":true,"value":v}),
            Err(e) => json!({"ok":false,"error":e.message}),
        };
        writeln!(output, "{value}")?;
        output.flush()?;
    }
    Ok(())
}
