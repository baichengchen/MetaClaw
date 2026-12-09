//! Saved spectral artifact admission. This validates ownership and algebra,
//! never runs a solver or upgrades the numerical evidence to qualification.
use super::{Result, owned_file};
use metaclaw_harp::{
    physical::{EPS0, MU0},
    scene::ScenePlan,
    scene_radiation,
};
use serde_json::{Value, json};
use std::{f64::consts::PI, io::Read, path::Path};

fn require(ok: bool, reason: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(reason.into()) }
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("Finite spectral value required.".into())
}
fn close(a: f64, b: f64) -> Result<()> {
    require(
        a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-10 * a.abs().max(b.abs()).max(1e-280),
        "Spectral algebra differs from the retained vectors.",
    )
}
fn read_bytes(root: &Path, name: &str, cap: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    owned_file(root, name, cap)?
        .take(cap.saturating_add(1))
        .read_to_end(&mut bytes)?;
    require(
        bytes.len() as u64 <= cap,
        "Spectral artifact exceeds its byte cap.",
    )?;
    Ok(bytes)
}
fn header(root: &Path, name: &str, cap: u64) -> Result<(Value, usize)> {
    let bytes = read_bytes(root, name, cap)?;
    require(
        bytes.last() == Some(&b'\n'),
        "Spectral header newline is missing.",
    )?;
    Ok((serde_json::from_slice(&bytes)?, bytes.len()))
}
fn binary(root: &Path, name: &str, scalars: usize) -> Result<Vec<f64>> {
    let size = scalars
        .checked_mul(8)
        .ok_or("Spectral binary size overflow.")?;
    let bytes = read_bytes(root, name, size as u64)?;
    require(bytes.len() == size, "Spectral binary length differs.")?;
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| {
            let x = f64::from_le_bytes(*b);
            require(x.is_finite(), "Spectral binary contains a nonfinite value.")?;
            Ok(x)
        })
        .collect()
}
fn pair(v: &Value) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("Spectral complex pair required.")?;
    Ok([number(&a[0])?, number(&a[1])?])
}
fn normalize(value: [f64; 2], source: [f64; 2]) -> Result<[f64; 2]> {
    let m = source[0].hypot(source[1]);
    require(m.is_finite() && m > 0., "Invalid spectral source power.")?;
    let (re, im) = (source[0] / m, source[1] / m);
    Ok([
        (value[0] * re + value[1] * im) / m,
        (value[1] * re - value[0] * im) / m,
    ])
}

pub(super) fn verify(root: &Path, job: &Value, result: &Value, plan: &ScenePlan) -> Result<()> {
    let Some(request) = plan.spectral_request() else {
        return require(
            result.get("spectral_products").is_none(),
            "Unrequested spectral products.",
        );
    };
    let support = plan
        .spectral_support()
        .ok_or("Missing recompiled spectral support.")?;
    let record = &result["spectral_products"];
    let nf = plan.frequencies().len();
    require(
        record["schema"] == "metaclaw.antenna-spectral-products/1"
            && record["accuracy_qualified"] == false
            && record["per_step_host_readback"] == false
            && record["time_domain_surface_dump"] == false
            && record["accumulator_bytes"] == support.accumulator_bytes
            && record["incremental_device_bytes_bound"] == support.incremental_device_bytes
            && record["incremental_host_bytes_bound"] == support.incremental_host_bytes
            && record["interpolation_terms"] == support.observer.indices.len(),
        "Spectral product contract differs.",
    )?;
    require(
        number(&record["postprocess_wall_s"])? >= 0.,
        "Invalid spectral timing.",
    )?;
    let mut runs = vec![String::new(); nf];
    let mut samples = vec![0usize; nf];
    let mut voltage = vec![[0.; 2]; nf];
    let mut current = vec![[0.; 2]; nf];
    for forward in result["native_forwards"]
        .as_array()
        .ok_or("Missing native spectral forwards.")?
    {
        let frequencies = forward["frequencies_hz"]
            .as_array()
            .ok_or("Missing native frequencies.")?;
        for (q, f) in frequencies.iter().enumerate() {
            let k = plan
                .frequencies()
                .iter()
                .position(|x| f.as_f64() == Some(*x))
                .ok_or("Foreign spectral frequency.")?;
            require(runs[k].is_empty(), "Duplicate spectral frequency.")?;
            runs[k] = forward["native_run_id"]
                .as_str()
                .ok_or("Missing spectral run owner.")?
                .to_owned();
            samples[k] = usize::try_from(
                forward["completed_steps"]
                    .as_u64()
                    .ok_or("Missing spectral sample count.")?,
            )?;
            voltage[k] = pair(&forward["port_voltage_dft"][q])?;
            current[k] = pair(&forward["port_current_dft"][q])?;
        }
    }
    require(
        runs.iter().all(|s| !s.is_empty()) && samples.iter().all(|n| *n > 0),
        "Incomplete spectral coverage.",
    )?;
    let incident: Vec<[f64; 2]> = voltage
        .iter()
        .zip(&current)
        .map(|(v, i)| [(v[0] + 50. * i[0]) / 20., (v[1] + 50. * i[1]) / 20.])
        .collect();
    let reference = incident.iter().map(|v| v[0].hypot(v[1])).fold(0., f64::max);
    require(
        incident.iter().all(|v| {
            let m = v[0].hypot(v[1]);
            m.is_finite() && m > 0. && reference / m <= 1e10
        }),
        "Spectral source is zero, nonfinite, or ill-conditioned.",
    )?;
    let normalization = json!({"incident_power_w":1.,"reference_ohm":50.,
        "rule":"complex raw DFT divided by same-run incident wave a=(V+50I)/20; a=+1 sqrt(W)",
        "incident_wave_raw_dft":incident});
    require(
        record["normalization"] == normalization,
        "Spectral incident normalization differs.",
    )?;
    let scene_ref = json!({"id":job["scene"]["id"],"revision":job["scene"]["revision"]});
    if let Some(rad) = &request.radiation {
        let prepared = &support
            .radiation
            .as_ref()
            .ok_or("Missing radiation support.")?
            .1;
        let rows = record["radiation"]["frequencies"]
            .as_array()
            .ok_or("Missing radiation frequencies.")?;
        require(
            rows.len() == rad.frequencies.len(),
            "Incomplete radiation frequency roster.",
        )?;
        let grid = scene_radiation::angular_grid(rad.step_degrees)?;
        let [nt, np] = grid.shape();
        let mut accounted = 4096usize;
        for (ordinal, summary) in rows.iter().enumerate() {
            let frequency = rad.frequencies[ordinal];
            let f = plan
                .frequencies()
                .iter()
                .position(|x| *x == frequency)
                .ok_or("Foreign radiation frequency.")?;
            let json_name = format!("radiation-{ordinal:04}.json");
            let bin_name = format!("radiation-{ordinal:04}.bin");
            require(
                summary["header_file"] == json_name && summary["binary_file"] == bin_name,
                "Radiation artifact name differs.",
            )?;
            let (h, header_size) = header(root, &json_name, rad.max_output_bytes)?;
            let data = binary(
                root,
                &bin_name,
                grid.len()
                    .checked_mul(14)
                    .ok_or("Radiation shape overflow.")?,
            )?;
            require(
                h["schema"] == scene_radiation::SCHEMA
                    && h["frequency_hz"] == frequency
                    && h["scene_frequency_index"] == f
                    && h["binary_file"] == bin_name
                    && h["native_run_id"] == runs[f]
                    && h["sample_count"] == samples[f]
                    && h["scene_ref"] == scene_ref
                    && h["candidate"] == job["requested_candidate"]
                    && h["phase_origin_m"] == json!([0., 0., 0.])
                    && h["convergence_qualified"] == false
                    && h["surface"] == prepared.metadata(nf)
                    && h["incident_normalization"] == normalization,
                "Radiation artifact owner or surface differs.",
            )?;
            require(
                h.get("power_normalization").is_none()
                    || h["power_normalization"] == "sphere_integrated_far_field",
                "Unsupported radiation power normalization.",
            )?;
            require(
                summary.get("power_normalization") == h.get("power_normalization"),
                "Radiation summary normalization differs from its header.",
            )?;
            require(
                h["normalization"]
                    == (if h["power_normalization"] == "sphere_integrated_far_field" {
                        "peak SI phasors; radiated power from the far-field sphere; independent closed-box flux; no clipping"
                    } else {
                        "peak SI phasors; radiated power from the same closed box; no clipping"
                    })
                    && h["phasor_convention"] == "exp(+j omega t); F = lim r E exp(+jkr), in volts"
                    && h["polarization"]
                        == json!({"basis":"theta/phi","co_cross":"Ludwig-3",
                    "reference_phi_deg":rad.reference_phi_degrees,
                    "co":"Etheta*cos(phi-reference)-Ephi*sin(phi-reference)",
                    "cross":"Etheta*sin(phi-reference)+Ephi*cos(phi-reference)"})
                    && h["grid"]
                        == json!({"shape":[nt,np],"step_deg":rad.step_degrees,"ordering":"theta-major; phi [0,360)"})
                    && h["binary"]
                        == json!({"dtype":"f64","endianness":"little","record_bytes":112,"records":grid.len(),
                    "columns":["theta_deg","phi_deg","F_theta_re_V","F_theta_im_V","F_phi_re_V","F_phi_im_V",
                    "F_co_re_V","F_co_im_V","F_cross_re_V","F_cross_im_V","directivity","gain","realized_gain","intensity_W_sr"]}),
                "Radiation basis, grid or binary contract differs.",
            )?;
            let ep = (rad.reference_phi_degrees / rad.step_degrees).round() as usize % np;
            let hp = ((rad.reference_phi_degrees + 90.) / rad.step_degrees).round() as usize % np;
            let az = (90. / rad.step_degrees).round() as usize;
            require(
                h["cuts"]
                    == json!({"E-plane":{"phi_deg":ep as f64*rad.step_degrees,"indices":(0..nt).map(|i|i*np+ep).collect::<Vec<_>>()},
                "H-plane":{"phi_deg":hp as f64*rad.step_degrees,"indices":(0..nt).map(|i|i*np+hp).collect::<Vec<_>>()},
                "azimuth":{"theta_deg":az as f64*rad.step_degrees,"indices":(0..np).map(|i|az*np+i).collect::<Vec<_>>()}}),
                "Radiation named cuts differ from the requested grid.",
            )?;
            let prad = number(&h["radiated_power_w"])?;
            let accepted = number(&h["accepted_power_w"])?;
            let pin = number(&h["incident_power_w"])?;
            require(
                prad > 0. && accepted > 0. && accepted <= pin * (1. + 1e-10),
                "Invalid radiation powers.",
            )?;
            let v = normalize(voltage[f], incident[f])?;
            let i = normalize(current[f], incident[f])?;
            close(accepted, 0.5 * (v[0] * i[0] + v[1] * i[1]))?;
            close(
                pin,
                ((v[0] + 50. * i[0]).powi(2) + (v[1] + 50. * i[1]).powi(2)) / 400.,
            )?;
            close(pin, 1.)?;
            close(number(&h["radiation_efficiency"])?, prad / accepted)?;
            close(number(&h["total_efficiency"])?, prad / pin)?;
            let mut peak = 0usize;
            let mut far_power = 0.;
            for (k, row) in data.as_chunks::<14>().0.iter().enumerate() {
                close(row[0], grid.theta()[k].to_degrees())?;
                close(row[1], grid.phi()[k].to_degrees())?;
                let (s, c) = (grid.phi()[k] - rad.reference_phi_degrees.to_radians()).sin_cos();
                for (actual, expected) in [
                    (row[6], row[2] * c - row[4] * s),
                    (row[7], row[3] * c - row[5] * s),
                    (row[8], row[2] * s + row[4] * c),
                    (row[9], row[3] * s + row[5] * c),
                ] {
                    close(actual, expected)?;
                }
                let intensity = (row[2].hypot(row[3]).powi(2) + row[4].hypot(row[5]).powi(2))
                    / (2. * (MU0 / EPS0).sqrt());
                close(row[13], intensity)?;
                require(row[13] >= 0., "Negative radiation intensity.")?;
                for (actual, expected) in [
                    (row[10], 4. * PI * intensity / prad),
                    (row[11], 4. * PI * intensity / accepted),
                    (row[12], 4. * PI * intensity / pin),
                ] {
                    close(actual, expected)?;
                }
                if row[13] >= data[14 * peak + 13] {
                    peak = k;
                }
                far_power += row[13] * grid.weights_sr()[k];
            }
            close(number(&h["far_sphere_power_w"])?, far_power)?;
            let sphere_normalized = h["power_normalization"] == "sphere_integrated_far_field";
            if sphere_normalized {
                close(prad, far_power)?;
                let box_power = number(&h["box_power_w"])?;
                require(box_power > 0., "Invalid radiation box power.")?;
                close(number(&h["box_flux_efficiency"])?, box_power / accepted)?;
                require(
                    h.get("power_consistency").is_some(),
                    "Missing radiation power consistency diagnostic.",
                )?;
            }
            // Historical /1 files predate this diagnostic. New files must carry
            // the complete, algebraically checked diagnostic in both locations.
            if [
                "power_consistency",
                "pattern_trustworthy",
                "pattern_warning",
            ]
            .iter()
            .any(|key| h.get(*key).is_some() || summary.get(*key).is_some())
            {
                let consistency = &h["power_consistency"];
                let box_power = if sphere_normalized {
                    number(&h["box_power_w"])?
                } else {
                    prad
                };
                let relative = far_power / box_power - 1.;
                let trusted = relative.abs() <= scene_radiation::POWER_CONSISTENCY_LIMIT;
                close(number(&consistency["box_power_w"])?, box_power)?;
                close(number(&consistency["sphere_power_w"])?, far_power)?;
                require(
                    (number(&consistency["relative_difference"])? - relative).abs() <= 1e-10,
                    "Radiation relative power difference disagrees.",
                )?;
                require(
                    consistency["absolute_relative_limit"]
                        == scene_radiation::POWER_CONSISTENCY_LIMIT
                        && consistency["relative_difference_definition"] == "P_sphere/P_box - 1"
                        && consistency["passed"] == trusted
                        && h["pattern_trustworthy"] == trusted
                        && if trusted {
                            h["pattern_warning"].is_null()
                        } else {
                            h["pattern_warning"]
                                == "The radiation pattern is not trustworthy because sphere power and box flux differ by more than 2%."
                        },
                    "Radiation power consistency diagnostic differs.",
                )?;
                for key in [
                    "far_sphere_power_w",
                    "power_consistency",
                    "pattern_trustworthy",
                    "pattern_warning",
                ] {
                    require(
                        summary[key] == h[key],
                        "Radiation summary diagnostic differs from its header.",
                    )?;
                }
                if sphere_normalized {
                    for key in ["box_power_w", "box_flux_efficiency", "power_normalization"] {
                        require(
                            summary[key] == h[key],
                            "Radiation summary normalization differs from its header.",
                        )?;
                    }
                }
            }
            let p = &data[peak * 14..peak * 14 + 14];
            require(p[13] > 0., "Zero radiation pattern.")?;
            for (key, value) in [
                ("theta_deg", p[0]),
                ("phi_deg", p[1]),
                ("directivity", p[10]),
                ("gain", p[11]),
                ("realized_gain", p[12]),
                ("directivity_dbi", 10. * p[10].log10()),
                ("gain_dbi", 10. * p[11].log10()),
                ("realized_gain_dbi", 10. * p[12].log10()),
            ] {
                close(number(&h["peak"][key])?, value)?;
            }
            for key in [
                "frequency_hz",
                "radiated_power_w",
                "accepted_power_w",
                "incident_power_w",
                "radiation_efficiency",
                "total_efficiency",
                "peak",
            ] {
                require(
                    summary[key] == h[key],
                    "Radiation summary differs from its header.",
                )?;
            }
            accounted = accounted
                .checked_add(data.len() * 8 + header_size + serde_json::to_vec(summary)?.len())
                .ok_or("Radiation accounting overflow.")?;
        }
        require(
            accounted as u64 <= rad.max_output_bytes
                && record["radiation"]["artifact_bytes"] == accounted,
            "Radiation artifact accounting differs.",
        )?;
    } else {
        require(
            record.get("radiation").is_none(),
            "Unrequested radiation product.",
        )?;
    }
    if request.exports.is_some() {
        let export = &support.exports.as_ref().ok_or("Missing export support.")?.1;
        let summary = &record["fields_and_currents"];
        let (h, size) = header(
            root,
            "spectral-fields.json",
            export.estimated_output_bytes as u64,
        )?;
        let scalar_values = export
            .scalar_count
            .checked_mul(nf)
            .and_then(|n| n.checked_mul(2))
            .ok_or("Export size overflow.")?;
        let data = binary(root, "spectral-fields.bin", scalar_values)?;
        let mut expected = export.header.clone();
        expected["binary_file"] = json!("spectral-fields.bin");
        expected["normalization"] = normalization;
        expected["field_dft"] = json!(
            "complex peak response at the actual E/H sample clocks, normalized by the same-run incident wave"
        );
        expected["units"] = json!({"field_E":"V/m","field_H":"A/m","sheet_J":"A/m"});
        expected["value_kind"] = json!(
            "peak SI phasors at 1 W incident power; electric V/m, magnetic A/m, sheet current A/m"
        );
        expected["raw_dft"] = json!(false);
        expected["native_run_ids"] = json!(runs);
        expected["sample_counts"] = json!(samples);
        expected["scene_ref"] = scene_ref;
        expected["candidate"] = job["requested_candidate"].clone();
        require(
            h == expected,
            "Field/current header differs from recompiled sampling support.",
        )?;
        let bytes = data.len() * 8 + size;
        require(
            bytes <= export.estimated_output_bytes
                && summary
                    == &json!({"header_file":"spectral-fields.json",
            "binary_file":"spectral-fields.bin","scalar_count":export.scalar_count,"frequencies_hz":export.frequencies,"artifact_bytes":bytes}),
            "Field/current artifact accounting differs.",
        )?;
    } else {
        require(
            record.get("fields_and_currents").is_none(),
            "Unrequested field/current product.",
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Read-only replay of explicitly supplied GPU artifacts. This is an
    /// admission check, not a solver run or independent physical validation.
    #[test]
    #[ignore = "requires METACLAW_FAR_REPLAY_CASES with retained GPU request/result paths"]
    fn replay_retained_gpu_spectral_artifacts() {
        let manifest = std::env::var_os("METACLAW_FAR_REPLAY_CASES")
            .expect("METACLAW_FAR_REPLAY_CASES must name a replay manifest");
        let cases: Value =
            serde_json::from_slice(&std::fs::read(&manifest).expect("read FAR replay manifest"))
                .expect("parse FAR replay manifest");
        let cases = cases
            .as_array()
            .filter(|cases| !cases.is_empty())
            .expect("FAR replay manifest must be a nonempty array");
        for (index, case) in cases.iter().enumerate() {
            let request_path = Path::new(case["request"].as_str().expect("replay request path"));
            let result_path = Path::new(case["result"].as_str().expect("replay result path"));
            assert!(request_path.is_absolute() && result_path.is_absolute());
            let request: Value = serde_json::from_slice(
                &std::fs::read(request_path).expect("read retained FAR request"),
            )
            .expect("parse retained FAR request");
            let result: Value = serde_json::from_slice(
                &std::fs::read(result_path).expect("read retained FAR result"),
            )
            .expect("parse retained FAR result");
            let model = &request["model"];
            let plan = ScenePlan::from_request(
                &model["scene"],
                model.get("candidate"),
                &model["settings"],
            )
            .expect("recompile retained FAR scene");
            assert!(
                plan.spectral_request().is_some(),
                "case {index} has no spectral request"
            );
            // Match the ordinary worker's compact preparation without starting
            // a CUDA context. Surface-conductivity models retain its fallback.
            if plan
                .prepare_device_forward(0)
                .expect("prepare retained FAR device metadata")
                .is_none()
            {
                plan.prepare_forward(0)
                    .expect("prepare retained FAR host metadata");
            }
            let job = json!({"scene":model["scene"],"requested_candidate":plan.candidate});
            let root = result_path.parent().expect("retained FAR result directory");
            verify(root, &job, &result, &plan)
                .unwrap_or_else(|error| panic!("FAR replay case {index} failed: {error}"));

            let mut wrong_run = result.clone();
            wrong_run["native_forwards"][0]["native_run_id"] = json!("foreign-forward");
            assert!(
                verify(root, &job, &wrong_run, &plan).is_err(),
                "case {index} accepted a foreign native forward owner"
            );
            let mut wrong_normalization = result.clone();
            wrong_normalization["spectral_products"]["normalization"]["incident_power_w"] =
                json!(2.);
            assert!(
                verify(root, &job, &wrong_normalization, &plan).is_err(),
                "case {index} accepted changed incident normalization"
            );
            let mut wrong_storage = result.clone();
            wrong_storage["spectral_products"]["accumulator_bytes"] = json!(0);
            assert!(
                verify(root, &job, &wrong_storage, &plan).is_err(),
                "case {index} accepted changed prepared storage"
            );
            for (key, value) in [
                ("pattern_warning", json!("forged warning")),
                ("power_normalization", json!("foreign convention")),
                ("power_consistency", json!({"passed":true})),
            ] {
                if plan.spectral_request().unwrap().radiation.is_none() {
                    // Field/current-only historical cases have no radiation
                    // frequency records to mutate; their three general
                    // ownership/normalization/storage refusals still run.
                    continue;
                }
                let mut wrong_diagnostic = result.clone();
                wrong_diagnostic["spectral_products"]["radiation"]["frequencies"][0][key] = value;
                assert!(
                    verify(root, &job, &wrong_diagnostic, &plan).is_err(),
                    "case {index} accepted a summary-only forged {key}"
                );
            }
            eprintln!(
                "FAR spectral replay {index}: valid artifacts admitted; foreign owner, normalization and storage refused"
            );
        }
    }
}
