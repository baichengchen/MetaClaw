//! Trusted local CUDA deployment. Browser requests cannot select these inputs.
use super::{Result, checked};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Deployment {
    pub worker: PathBuf,
    pub ptx_path: PathBuf,
    pub device_ordinal: u32,
    pub allocation_cap_bytes: usize,
    pub reserve_device_bytes: usize,
}

impl Deployment {
    pub(super) fn validate(&self) -> Result<()> {
        for path in [&self.worker, &self.ptx_path] {
            checked(path)?;
            if !path.is_absolute() || !path.is_file() {
                return Err("absolute regular CUDA worker/PTX required".into());
            }
        }
        let bytes = self.ptx_path.metadata().map_err(|e| e.to_string())?.len();
        if bytes == 0
            || bytes > 64 << 20
            || self.device_ordinal > i32::MAX as u32
            || !(1 << 20..=2usize << 30).contains(&self.allocation_cap_bytes)
            || !(64 << 20..=16usize << 30).contains(&self.reserve_device_bytes)
        {
            return Err("CUDA deployment resource bounds".into());
        }
        Ok(())
    }
    pub(super) fn launch(&self, config: &Path) -> Result<Value> {
        self.validate()?;
        checked(config)?;
        Ok(json!({"schema":"metaclaw.finite-window-cuda-launch/1",
            "family_config_path":config.canonicalize().map_err(|e|e.to_string())?,
            "ptx_path":self.ptx_path.canonicalize().map_err(|e|e.to_string())?,
            "device_ordinal":self.device_ordinal,"allocation_cap_bytes":self.allocation_cap_bytes,
            "reserve_device_bytes":self.reserve_device_bytes}))
    }
    pub(super) fn verify_identity(&self, identity: &Value) -> Result<()> {
        self.validate()?;
        let path = Path::new(identity["ptx_path"].as_str().ok_or("CUDA PTX identity")?);
        checked(path)?;
        if path.canonicalize().map_err(|e| e.to_string())?
            != self.ptx_path.canonicalize().map_err(|e| e.to_string())?
            || identity["ptx_bytes"].as_u64()
                != Some(self.ptx_path.metadata().map_err(|e| e.to_string())?.len())
            || identity["device_ordinal"].as_u64() != Some(self.device_ordinal as u64)
            || identity["explicit_allocation_cap_bytes"].as_u64()
                != Some(self.allocation_cap_bytes as u64)
            || identity["reserve_device_bytes"].as_u64() != Some(self.reserve_device_bytes as u64)
            || identity["device_name"].as_str().is_none_or(str::is_empty)
            || identity["device_uuid"].as_str().is_none_or(str::is_empty)
        {
            return Err("CUDA ready differs from trusted deployment".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identity_binds_owned_paths_device_and_memory_without_loading_cuda() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!("family-cuda-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let worker = root.join("worker.exe");
        let ptx = root.join("kernel.ptx");
        std::fs::write(&worker, b"inert").unwrap();
        std::fs::write(&ptx, b"fixture").unwrap();
        let d = Deployment {
            worker: worker.clone(),
            ptx_path: ptx.clone(),
            device_ordinal: 0,
            allocation_cap_bytes: 64 << 20,
            reserve_device_bytes: 256 << 20,
        };
        let identity = json!({"ptx_path":ptx,"ptx_bytes":7,"device_ordinal":0,
            "device_name":"fixture","device_uuid":"fixture-id",
            "explicit_allocation_cap_bytes":64<<20,"reserve_device_bytes":256<<20});
        d.verify_identity(&identity).unwrap();
        for (key, value) in [
            ("ptx_path", json!(worker)),
            ("device_ordinal", json!(1)),
            ("ptx_bytes", json!(8)),
            ("explicit_allocation_cap_bytes", json!(65 << 20)),
            ("reserve_device_bytes", json!(0)),
            ("device_uuid", json!("")),
        ] {
            let mut bad = identity.clone();
            bad[key] = value;
            assert!(d.verify_identity(&bad).is_err(), "{key}");
        }
        let launch = d.launch(&worker).unwrap();
        assert_eq!(launch["schema"], "metaclaw.finite-window-cuda-launch/1");
        for p in [&worker, &ptx] {
            std::fs::remove_file(p).unwrap();
        }
        std::fs::remove_dir(root).unwrap();
    }
}
