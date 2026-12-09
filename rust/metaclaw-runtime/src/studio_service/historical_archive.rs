use crate::field_view::{no_links, owned_file};
use metaclaw_contracts::hemisphere::same_json;
use serde_json::Value;
use std::{fs, io::Read, path::Path};

pub(super) const PREFIX: &str = "/api/antenna/archive/v1/";
const MAX_METADATA: u64 = 2 * 1024 * 1024;
const MAX_ARTIFACT: u64 = 8 * 1024 * 1024;

pub(super) struct Archive {
    environment_id: String,
    job_id: String,
    manifest_name: String,
    result_name: String,
    environment_bytes: Vec<u8>,
    job_bytes: Vec<u8>,
    manifest_bytes: Vec<u8>,
    result_bytes: Vec<u8>,
}

fn bytes(root: &Path, name: &str, max: u64) -> Result<Vec<u8>, String> {
    let file = owned_file(root, name, max).map_err(|_| "Invalid archive file path or size")?;
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "Archive file read failed")?;
    if bytes.len() as u64 > max {
        return Err("Archive file exceeds its bound".into());
    }
    Ok(bytes)
}

fn document(data: &[u8]) -> Result<Value, String> {
    // Use the shared structured decoder, which rejects duplicate map keys.
    let text = std::str::from_utf8(data).map_err(|_| "Invalid archive encoding")?;
    metaclaw_studio::document::decode(text, MAX_ARTIFACT as usize, 1_000_000)
        .map_err(|_| "Invalid structured archive evidence".into())
}

fn hex(value: &Value, length: usize) -> Result<&str, String> {
    value
        .as_str()
        .filter(|s| {
            s.len() == length
                && s.bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
        .ok_or_else(|| "Invalid archive identity".into())
}

impl Archive {
    pub(super) fn open(root: &Path) -> Result<Self, String> {
        if !root.is_absolute() || no_links(root).is_err() {
            return Err("Invalid archive root".into());
        }
        let root = fs::canonicalize(root).map_err(|_| "Archive root is unavailable")?;
        let environment_bytes = bytes(&root, "environment.json", MAX_METADATA)?;
        let environment = document(&environment_bytes)?;
        let job_bytes = bytes(&root, "job.json", MAX_METADATA)?;
        let job = document(&job_bytes)?;
        let environment_id = hex(&environment["environmentId"], 64)?.to_owned();
        let job_id = hex(&job["jobId"], 32)?.to_owned();

        if environment["schema"] != "metaclaw.antenna.environment-request.v2"
            || environment["status"] != "ready"
            || environment["definitionSha256"] != environment_id
            || environment["inputBindingSha256"] != job["inputBindingSha256"]
            || !same_json(&environment["inputs"], &job["inputs"])
            || job["inputs"]["definitionSha256"] != environment_id
            || job["status"] != "complete"
            || job["bankManifestSha256"] != environment["bankProvenance"]["manifestSha256"]
        {
            return Err("Archive environment and terminal job differ".into());
        }
        hex(&job["inputBindingSha256"], 64)?;
        hex(&job["bankManifestSha256"], 64)?;
        hex(&job["candidate"]["manifestSha256"], 64)?;
        let artifact_prefix = format!("/jobs/{job_id}/artifacts/");
        let locator = job["candidate"]["manifestUrl"]
            .as_str()
            .ok_or("Archive job has no manifest locator")?;
        let manifest_name = locator
            .strip_prefix(&artifact_prefix)
            .ok_or("Archive manifest has a different job owner")?;
        let candidate = manifest_name
            .strip_suffix(".manifest.json")
            .ok_or("Bad manifest name")?;
        if candidate.len() != 7
            || !candidate.starts_with('c')
            || !candidate.as_bytes()[1..].iter().all(|b| b.is_ascii_digit())
        {
            return Err("Bad archive candidate id".into());
        }
        let manifest_bytes = bytes(&root, manifest_name, MAX_METADATA)?;
        let manifest = document(&manifest_bytes)?;
        let artifacts = manifest["artifacts"]
            .as_array()
            .filter(|rows| rows.len() == 1)
            .ok_or("Archive manifest must name exactly one result")?;
        let artifact = &artifacts[0];
        let result_name = format!("{candidate}.result.json");
        let revision = manifest["revision"]
            .as_u64()
            .ok_or("Archive candidate revision missing")?;
        if manifest["schema"] != "metaclaw.antenna.live-candidate-manifest.v2"
            || manifest["jobId"] != job_id
            || manifest["candidateId"] != candidate
            || manifest["inputBindingSha256"] != job["inputBindingSha256"]
            || manifest["bankManifestSha256"] != job["bankManifestSha256"]
            || job["revision"].as_u64().is_none_or(|r| revision > r)
            || job["candidate"]["byteLength"].as_u64() != Some(manifest_bytes.len() as u64)
            || artifact["path"] != format!("{artifact_prefix}{result_name}")
        {
            return Err("Archive manifest and terminal job differ".into());
        }
        hex(&artifact["sha256"], 64)?;
        let result_bytes = bytes(&root, &result_name, MAX_ARTIFACT)?;
        let result = document(&result_bytes)?;
        if artifact["byteLength"].as_u64() != Some(result_bytes.len() as u64)
            || result["schema"] != "metaclaw.antenna.live-candidate.v2"
            || result["candidateId"] != candidate
            || result["definitionSha256"] != environment_id
            || result["inputBindingSha256"] != job["inputBindingSha256"]
            || !same_json(&result["inputs"], &job["inputs"])
        {
            return Err("Archive native result and manifest differ".into());
        }
        // The existing browser validator checks immutable byte pins and all
        // physical result constraints before either result panel receives data.
        Ok(Self {
            environment_id,
            job_id,
            manifest_name: manifest_name.to_owned(),
            result_name,
            environment_bytes,
            job_bytes,
            manifest_bytes,
            result_bytes,
        })
    }

    pub(super) fn read(&self, tail: &str) -> Option<(&'static str, Vec<u8>)> {
        let fields = tail.split('/').collect::<Vec<_>>();
        match fields.as_slice() {
            ["environments", id] if *id == self.environment_id => {
                Some(("application/json", self.environment_bytes.clone()))
            }
            ["jobs", id] if *id == self.job_id => {
                Some(("application/json", self.job_bytes.clone()))
            }
            ["jobs", id, "artifacts", filename]
                if *id == self.job_id && *filename == self.manifest_name =>
            {
                Some(("application/json", self.manifest_bytes.clone()))
            }
            ["jobs", id, "artifacts", filename]
                if *id == self.job_id && *filename == self.result_name =>
            {
                Some(("application/json", self.result_bytes.clone()))
            }
            _ => None,
        }
    }
}
