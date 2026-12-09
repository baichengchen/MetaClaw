//! Compact radiation and field/current artifacts from the resident observer.
use crate::{artifact::write_json, harp::Outputs};
use metaclaw_harp::{observe::Complex64 as C, scene::ScenePlan};
use serde_json::{Value, json};
use std::{io::Write, path::Path};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Default)]
pub(crate) struct SpectralOutputs {
    fields: Vec<C>,
    seen: Vec<bool>,
    rows: usize,
    runs: Vec<String>,
    samples: Vec<usize>,
}

impl SpectralOutputs {
    pub(crate) fn collect(
        &mut self,
        plan: &ScenePlan,
        frequencies: &[f64],
        raw: &Outputs,
        run: &str,
    ) -> Result<()> {
        let Some(support) = plan.spectral_support() else {
            return Ok(());
        };
        let rows = support.observer.magnetic.len() - support.legacy_scalars;
        let nf = plan.frequencies().len();
        if self.seen.is_empty() {
            self.rows = rows;
            self.fields =
                vec![C::default(); rows.checked_mul(nf).ok_or("spectral output overflow")?];
            self.seen = vec![false; nf];
            self.runs = vec![String::new(); nf];
            self.samples = vec![0; nf];
        }
        if rows != self.rows
            || raw.observer_dft.len() != support.observer.magnetic.len() * frequencies.len()
        {
            return Err("Spectral output support changed between forwards.".into());
        }
        for (f, value) in frequencies.iter().enumerate() {
            let k = plan
                .frequencies()
                .iter()
                .position(|v| v == value)
                .ok_or("foreign spectral frequency")?;
            if self.seen[k] {
                return Err("duplicate spectral frequency".into());
            }
            for row in 0..rows {
                self.fields[row * nf + k] =
                    raw.observer_dft[(support.legacy_scalars + row) * frequencies.len() + f];
            }
            self.seen[k] = true;
            self.runs[k] = run.into();
            self.samples[k] = raw.completed_steps;
        }
        Ok(())
    }

    pub(crate) fn write(
        &self,
        plan: &ScenePlan,
        ports: &[[C; 3]],
        directory: &Path,
    ) -> Result<Option<Value>> {
        let Some(request) = plan.spectral_request() else {
            return Ok(None);
        };
        let started = std::time::Instant::now();
        let support = plan
            .spectral_support()
            .ok_or("missing prepared spectral support")?;
        if self.seen.len() != ports.len() || self.seen.iter().any(|v| !v) {
            return Err("Incomplete spectral frequency coverage.".into());
        }
        let nf = ports.len();
        let incident_waves: Vec<C> = ports
            .iter()
            .map(|v| C {
                re: (v[0].re + 50. * v[1].re) / 20.,
                im: (v[0].im + 50. * v[1].im) / 20.,
            })
            .collect();
        let reference = incident_waves
            .iter()
            .map(|v| v.re.hypot(v.im))
            .fold(0., f64::max);
        let normalized = |row: usize, f: usize| -> Result<C> {
            let source = incident_waves[f];
            let magnitude = source.re.hypot(source.im);
            if !magnitude.is_finite() || magnitude == 0. || reference / magnitude > 1e10 {
                return Err("Spectral source is zero, nonfinite, or ill-conditioned.".into());
            }
            // Complex incident wave a=(V+50I)/20; set a=+1 sqrt(W).
            let field = self.fields[(row - support.legacy_scalars) * nf + f];
            let den = source.re / magnitude * source.re / magnitude
                + source.im / magnitude * source.im / magnitude;
            let scale = 1. / magnitude / den;
            let value = C {
                re: (field.re * (source.re / magnitude) + field.im * (source.im / magnitude))
                    * scale,
                im: (field.im * (source.re / magnitude) - field.re * (source.im / magnitude))
                    * scale,
            };
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err("Nonfinite normalized spectral field.".into());
            }
            Ok(value)
        };
        let mut record = json!({"schema":"metaclaw.antenna-spectral-products/1",
            "normalization":{"incident_power_w":1.,"reference_ohm":50.,
                "rule":"complex raw DFT divided by same-run incident wave a=(V+50I)/20; a=+1 sqrt(W)",
                "incident_wave_raw_dft":incident_waves.iter().map(|v| [v.re,v.im]).collect::<Vec<_>>()},
            "accumulator_bytes":support.accumulator_bytes,
            "incremental_device_bytes_bound":support.incremental_device_bytes,
            "incremental_host_bytes_bound":support.incremental_host_bytes,
            "interpolation_terms":support.observer.indices.len(),
            "per_step_host_readback":false,"time_domain_surface_dump":false,"accuracy_qualified":false});
        if let (Some(rad_request), Some((range, radiation))) =
            (&request.radiation, &support.radiation)
        {
            let mut results = Vec::new();
            let mut total_bytes = 4096usize;
            for (ordinal, frequency) in rad_request.frequencies.iter().enumerate() {
                let f = plan
                    .frequencies()
                    .iter()
                    .position(|v| v == frequency)
                    .ok_or("radiation frequency")?;
                let values = range
                    .clone()
                    .map(|row| normalized(row, f))
                    .collect::<Result<Vec<_>>>()?;
                let voltage = divide_scale(ports[f][0], incident_waves[f], 1.)?;
                let current = divide_scale(ports[f][1], incident_waves[f], 1.)?;
                let accepted = 0.5 * (voltage.re * current.re + voltage.im * current.im);
                let incident = ((voltage.re + 50. * current.re).powi(2)
                    + (voltage.im + 50. * current.im).powi(2))
                    / 400.;
                let result =
                    radiation.summarize(rad_request, *frequency, &values, accepted, incident)?;
                let filename = format!("radiation-{ordinal:04}.bin");
                let mut header = result.header;
                header["incident_normalization"] = record["normalization"].clone();
                header["scene_frequency_index"] = json!(f);
                header["native_run_id"] = json!(self.runs[f]);
                header["sample_count"] = json!(self.samples[f]);
                header["scene_ref"] =
                    json!({"id":plan.scene["id"],"revision":plan.scene["revision"]});
                header["candidate"] = plan.candidate.clone();
                header["phase_origin_m"] = json!([0., 0., 0.]);
                header["binary_file"] = json!(filename);
                header["surface"] = radiation.metadata(nf);
                let header_bytes = serde_json::to_vec_pretty(&header)?.len() + 1;
                total_bytes = total_bytes
                    .checked_add(result.binary.len())
                    .and_then(|n| n.checked_add(header_bytes))
                    .ok_or("radiation output overflow")?;
                if total_bytes as u64 > rad_request.max_output_bytes {
                    return Err("Radiation artifacts exceed max_output_bytes.".into());
                }
                write_binary(&directory.join(&filename), &result.binary)?;
                write_json(
                    &directory.join(format!("radiation-{ordinal:04}.json")),
                    &header,
                )?;
                let summary = json!({"frequency_hz":frequency,
                    "header_file":format!("radiation-{ordinal:04}.json"),"binary_file":filename,
                    "radiated_power_w":header["radiated_power_w"],
                    "far_sphere_power_w":header["far_sphere_power_w"],
                    "box_power_w":header["box_power_w"],
                    "box_flux_efficiency":header["box_flux_efficiency"],
                    "power_normalization":header["power_normalization"],
                    "power_consistency":header["power_consistency"],
                    "pattern_trustworthy":header["pattern_trustworthy"],
                    "pattern_warning":header["pattern_warning"],
                    "accepted_power_w":header["accepted_power_w"],
                    "incident_power_w":header["incident_power_w"],
                    "radiation_efficiency":header["radiation_efficiency"],
                    "total_efficiency":header["total_efficiency"],"peak":header["peak"]});
                total_bytes += serde_json::to_vec(&summary)?.len();
                if total_bytes as u64 > rad_request.max_output_bytes {
                    return Err("Radiation artifacts exceed max_output_bytes.".into());
                }
                results.push(summary);
            }
            record["radiation"] = json!({"frequencies":results,"artifact_bytes":total_bytes});
        }
        if let Some((range, export)) = &support.exports {
            let mut bytes = Vec::with_capacity(range.len() * nf * 16);
            for row in range.clone() {
                for f in 0..nf {
                    let value = normalized(row, f)?;
                    bytes.extend_from_slice(&value.re.to_le_bytes());
                    bytes.extend_from_slice(&value.im.to_le_bytes());
                }
            }
            let mut header = export.header.clone();
            header["binary_file"] = json!("spectral-fields.bin");
            header["normalization"] = record["normalization"].clone();
            header["field_dft"] = json!(
                "complex peak response at the actual E/H sample clocks, normalized by the same-run incident wave"
            );
            header["units"] = json!({"field_E":"V/m","field_H":"A/m","sheet_J":"A/m"});
            header["value_kind"] = json!(
                "peak SI phasors at 1 W incident power; electric V/m, magnetic A/m, sheet current A/m"
            );
            header["raw_dft"] = json!(false);
            header["native_run_ids"] = json!(self.runs);
            header["sample_counts"] = json!(self.samples);
            header["scene_ref"] = json!({"id":plan.scene["id"],"revision":plan.scene["revision"]});
            header["candidate"] = plan.candidate.clone();
            let header_bytes = serde_json::to_vec_pretty(&header)?.len() + 1;
            if bytes.len() + header_bytes > export.estimated_output_bytes {
                return Err("Spectral artifacts exceed the admitted export byte cap.".into());
            }
            write_binary(&directory.join("spectral-fields.bin"), &bytes)?;
            write_json(&directory.join("spectral-fields.json"), &header)?;
            record["fields_and_currents"] = json!({"header_file":"spectral-fields.json",
                "binary_file":"spectral-fields.bin","scalar_count":export.scalar_count,
                "frequencies_hz":export.frequencies,"artifact_bytes":bytes.len()+header_bytes});
        }
        record["postprocess_wall_s"] = json!(started.elapsed().as_secs_f64());
        Ok(Some(record))
    }
}

fn divide_scale(value: C, source: C, scale: f64) -> Result<C> {
    let m = source.re.hypot(source.im);
    if !m.is_finite() || m == 0. {
        return Err("invalid spectral source".into());
    }
    let re = source.re / m;
    let im = source.im / m;
    let result = C {
        re: (value.re * re + value.im * im) / m * scale,
        im: (value.im * re - value.re * im) / m * scale,
    };
    if !result.re.is_finite() || !result.im.is_finite() {
        return Err("invalid normalized port power".into());
    }
    Ok(result)
}

fn write_binary(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_incident_normalization_retains_relative_phase() {
        let result = divide_scale(C { re: -6., im: 4. }, C { re: 0., im: 2. }, 1.).unwrap();
        assert_eq!(result.re, 2.);
        assert_eq!(result.im, 3.);
        assert!(divide_scale(C::default(), C::default(), 1.).is_err());
    }

    #[test]
    fn synthetic_export_writes_bounded_unit_incident_phasors() {
        let scene: Value = serde_json::from_str(include_str!(
            "../../metaclaw-harp/tests/fixtures/scene_spectral/dipole.json"
        ))
        .unwrap();
        let settings = json!({"duration_ns":0.02,"harp_mode":"direct",
            "field_export":{"frequencies_hz":[0.9e9,1e9,1.1e9],"max_bytes":1048576,
                "bounds_m":[-0.006,-0.004,-0.008,-0.006,0.008,0.008],"components":["Ex","Hy"]}});
        let plan = ScenePlan::from_request(&scene, None, &settings).unwrap();
        let prepared = plan.prepare_forward(0).unwrap();
        let rows = plan.spectral_support().unwrap().observer.magnetic.len();
        let waves = [
            C { re: 1e-12, im: 0. },
            C { re: 0., im: 1e-12 },
            C { re: -1e-12, im: 0. },
        ];
        let mut fields = Vec::new();
        for row in 0..rows {
            fields.extend(waves.iter().map(|a| C {
                re: a.re * (row + 1) as f64,
                im: a.im * (row + 1) as f64,
            }));
        }
        let raw = Outputs {
            port: [0.; 5],
            port_dft: vec![],
            history: vec![],
            observer_dft: fields,
            observer_samples: vec![10; rows],
            surface_dft: vec![],
            lumped_dft: vec![],
            copper_state: vec![],
            copper_electric_endpoint: vec![],
            port_electric_endpoint: vec![],
            zero_electric_endpoint: vec![],
            completed_steps: 10,
            solve_counter: 1,
            propagation_wall_s: 0.,
            propagation_gpu_s: 0.,
        };
        let ports: Vec<[C; 3]> = waves
            .iter()
            .map(|a| {
                [
                    C {
                        re: a.re * 10.,
                        im: a.im * 10.,
                    },
                    C {
                        re: a.re * 0.2,
                        im: a.im * 0.2,
                    },
                    C {
                        re: a.re * 20.,
                        im: a.im * 20.,
                    },
                ]
            })
            .collect();
        let mut output = SpectralOutputs::default();
        output
            .collect(&plan, &prepared.frequencies, &raw, "synthetic")
            .unwrap();
        let directory = std::env::temp_dir().join(format!(
            "harp-far-export-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&directory).unwrap();
        let result = output.write(&plan, &ports, &directory).unwrap().unwrap();
        assert_eq!(result["normalization"]["incident_power_w"], 1.);
        let bytes = std::fs::read(directory.join("spectral-fields.bin")).unwrap();
        assert_eq!(bytes.len(), rows * 3 * 16);
        for (index, value) in bytes.chunks_exact(16).enumerate() {
            let re = f64::from_le_bytes(value[..8].try_into().unwrap());
            let im = f64::from_le_bytes(value[8..].try_into().unwrap());
            assert!((re - (index / 3 + 1) as f64).abs() < 1e-12);
            assert!(im.abs() < 1e-12);
        }
        let header: Value =
            serde_json::from_slice(&std::fs::read(directory.join("spectral-fields.json")).unwrap())
                .unwrap();
        assert_eq!(header["raw_dft"], false);
        assert_eq!(header["sample_counts"], json!([10, 10, 10]));
        assert_eq!(header["units"]["field_E"], "V/m");
        std::fs::remove_dir_all(directory).unwrap();
    }
}
