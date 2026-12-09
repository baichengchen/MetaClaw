//! Read-only antenna re-sweep. The original job and its native artifacts remain
//! authoritative; this route neither starts a worker nor writes a new result.
use super::Result;
use crate::field_view::{no_links, owned_file};
use metaclaw_harp::port_record::PortRecord;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Read, path::Path};

const HEADER_LIMIT: u64 = 1024 * 1024;
const RECORD_LIMIT: u64 = 256 * 1024 * 1024;
const MAX_FREQUENCIES: usize = 4096;
const MAX_TRANSFORM_TERMS: usize = 500_000_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    frequencies_hz: Vec<f64>,
    #[serde(default)]
    forward_index: usize,
}

fn request(value: &Value) -> Result<Request> {
    let request: Request = serde_json::from_value(value.clone())?;
    if request.frequencies_hz.is_empty()
        || request.frequencies_hz.len() > MAX_FREQUENCIES
        || request
            .frequencies_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.)
    {
        return Err("Re-sweep requires 1 to 4096 finite positive frequencies.".into());
    }
    Ok(request)
}

fn bytes(root: &Path, name: &str, limit: u64) -> Result<Vec<u8>> {
    // Only a basename is accepted even when the name originated in a saved
    // receipt. owned_file also refuses links/reparse points and parent escape.
    if name.is_empty() || name.contains(['/', '\\', ':']) || name == "." || name == ".." {
        return Err("Port record filename must be a sibling artifact.".into());
    }
    let mut bytes = Vec::new();
    owned_file(root, name, limit)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("Port record exceeds the runtime read limit.".into());
    }
    Ok(bytes)
}

pub(super) fn resweep(output: &Path, job: &Value, value: &Value) -> Result<Value> {
    let request = request(value)?;
    if job["status"] != "succeeded" {
        return Err("Re-sweep requires a completed owned antenna job.".into());
    }
    no_links(output)?;
    let root = fs::canonicalize(output)?;
    let event: Value = serde_json::from_slice(&bytes(&root, "DELIVERY.json", 8 * HEADER_LIMIT)?)?;
    let result = if event.get("mode_plan").is_some() {
        crate::scene_results::verify_modes(&root, job, &event)?
    } else {
        crate::scene_results::verify(&root, job, &event)?
    };
    resample_record(&root, job, &result, request)
}

fn resample_record(root: &Path, job: &Value, result: &Value, request: Request) -> Result<Value> {
    let forward = result["native_forwards"]
        .as_array()
        .and_then(|rows| rows.get(request.forward_index))
        .ok_or("Requested port-record forward is absent.")?;
    let record_entry = result["port_records"]
        .as_array()
        .and_then(|rows| {
            rows.iter()
                .find(|row| row["forward_index"] == request.forward_index)
        })
        .ok_or(
            "This job has no retained port record; request settings.port_record for a new solve.",
        )?;
    let header_file = record_entry["header_file"]
        .as_str()
        .ok_or("Port record header filename is absent.")?;
    let header: Value = serde_json::from_slice(&bytes(root, header_file, HEADER_LIMIT)?)?;
    let voltage_phase = if job["scene"]["ports"][0]["representation"]
        == metaclaw_harp::port_models::DISTRIBUTED_EDGES
    {
        "distributed_integer_step"
    } else {
        "half_step"
    };
    if header["native_run_id"] != forward["native_run_id"]
        || header["forward_index"] != request.forward_index
        || header["scene_ref"] != result["scene_ref"]
        || header["candidate"] != result["candidate"]
        || header["dt_seconds"] != forward["dt_seconds"]
        || header["completed_steps"] != forward["completed_steps"]
        || header["numerical_settings"] != result["numerical_settings"]
        || header["resolved_settings"] != result["resolved_settings"]
        || header["reference_ohm"] != result["reference_ohm"]
        || header["original_frequencies_hz"] != forward["frequencies_hz"]
        || header["material_scope"] != result["resources"]["material_scope"]
        || header["material_conductivities_s_m"] != forward["material_conductivities_s_m"]
        || header["automatic_duration"] != forward["automatic_duration"]
        || header["voltage_phase"] != voltage_phase
    {
        return Err("Port record identity differs from the completed antenna forward.".into());
    }
    let data_file = header["data_file"]
        .as_str()
        .ok_or("Port record data filename is absent.")?;
    let data = bytes(root, data_file, RECORD_LIMIT)?;
    let record = PortRecord::from_bytes(header, &data)?;
    drop(data);
    if record
        .samples
        .len()
        .checked_mul(request.frequencies_hz.len())
        .is_none_or(|terms| terms > MAX_TRANSFORM_TERMS)
    {
        return Err(
            "Re-sweep exceeds the runtime transform limit; request a smaller frequency batch."
                .into(),
        );
    }
    let mut response = record.resample(&request.frequencies_hz)?;
    response["job_id"] = job["id"].clone();
    response["scene_ref"] = result["scene_ref"].clone();
    response["candidate"] = result["candidate"].clone();
    response["forward_index"] = json!(request.forward_index);
    response["fresh_solve_performed"] = json!(false);
    response["record_header_file"] = json!(header_file);
    Ok(response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_is_bounded_and_accepts_arbitrary_frequency_order() {
        let parsed =
            request(&json!({"frequencies_hz":[7e9, 2.45e9, 5e9],"forward_index":2})).unwrap();
        assert_eq!(parsed.frequencies_hz, vec![7e9, 2.45e9, 5e9]);
        assert_eq!(parsed.forward_index, 2);
        for bad in [
            json!({"frequencies_hz":[]}),
            json!({"frequencies_hz":[0.]}),
            json!({"frequencies_hz":[-1.]}),
            json!({"frequencies_hz":[1.],"path":"elsewhere"}),
            json!({"frequencies_hz":vec![1.;MAX_FREQUENCIES+1]}),
        ] {
            assert!(request(&bad).is_err());
        }
    }

    #[test]
    fn untrusted_record_names_cannot_escape_output() {
        for name in [
            "../record",
            "sub/record",
            "sub\\record",
            "C:record",
            ".",
            "..",
            "",
        ] {
            assert!(
                bytes(Path::new("absent"), name, HEADER_LIMIT)
                    .unwrap_err()
                    .to_string()
                    .contains("sibling artifact")
            );
        }
    }

    #[test]
    fn incomplete_job_is_refused_before_artifact_access() {
        assert!(
            resweep(
                Path::new("absent"),
                &json!({"status":"running"}),
                &json!({"frequencies_hz":[1.]})
            )
            .unwrap_err()
            .to_string()
            .contains("completed owned antenna job")
        );
    }

    #[test]
    fn saved_record_resweeps_without_worker_and_rejects_changed_identity() {
        let folder = std::env::current_dir().unwrap().join("tmp").join(format!(
            "port-resweep-{}",
            crate::studio_service::id().unwrap()
        ));
        fs::create_dir_all(&folder).unwrap();
        let folder = fs::canonicalize(folder).unwrap();
        let samples: Vec<_> = (0..128)
            .map(|i| {
                let t = i as f64 * 0.001;
                let v = (-5. * t).exp() * (std::f64::consts::TAU * 13. * t).cos();
                [75. * v, v, 125. * v]
            })
            .collect();
        let mut header = json!({"schema":"metaclaw.port-record/1","completed_steps":128,
            "decimation":1,"dt_seconds":0.001,"reference_ohm":50.,
            "voltage_phase":"half_step","forward_index":0,"native_run_id":"job-f0000",
            "scene_ref":{"id":"synthetic","revision":1},"candidate":{"id":"initial"},
            "mesh":{"maximum_frequency_hz":1000.},"original_frequencies_hz":[13.],
            "material_scope":"nondispersive conductivity",
            "numerical_settings":{"port_record":true},"resolved_settings":{}});
        let result = json!({"scene_ref":header["scene_ref"],"candidate":header["candidate"],
            "numerical_settings":header["numerical_settings"],"resolved_settings":{},
            "reference_ohm":50.,"resources":{"material_scope":"nondispersive conductivity"},
            "native_forwards":[{"native_run_id":"job-f0000","dt_seconds":0.001,"completed_steps":128,"frequencies_hz":[13.]}],
            "port_records":[{"forward_index":0,"header_file":"port-record-f0000.json"}]});
        let job = json!({"id":"job"});
        let file = folder.join("port-record-f0000.json");
        header = PortRecord::new(header, samples)
            .unwrap()
            .save(&file)
            .unwrap();
        let response = resample_record(
            &folder,
            &job,
            &result,
            request(&json!({"frequencies_hz":[13.,200.]})).unwrap(),
        )
        .unwrap();
        assert_eq!(response["fresh_solve_performed"], false);
        assert_eq!(response["job_id"], "job");
        assert_eq!(response["samples"][0]["status"], "accepted");
        assert!((response["s11"][0][0].as_f64().unwrap() - 0.2).abs() < 1e-12);
        assert_eq!(response["samples"][1]["status"], "refused");
        assert!(response["s11"][1].is_null());
        for key in [
            "native_run_id",
            "original_frequencies_hz",
            "material_scope",
            "material_conductivities_s_m",
            "automatic_duration",
            "voltage_phase",
            "reference_ohm",
        ] {
            let mut changed = header.clone();
            changed[key] = json!("foreign");
            fs::write(&file, serde_json::to_vec(&changed).unwrap()).unwrap();
            let error = resample_record(
                &folder,
                &job,
                &result,
                request(&json!({"frequencies_hz":[13.]})).unwrap(),
            )
            .unwrap_err();
            assert!(error.to_string().contains("identity differs"), "{key}");
        }
        fs::remove_dir_all(folder).unwrap();
    }
}
