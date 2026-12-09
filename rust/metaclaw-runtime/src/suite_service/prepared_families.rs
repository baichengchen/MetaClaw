//! Explicit local prepared-family setup. Browser input chooses a deployment
//! document, never a worker. Saving starts no process and applies after restart.
use super::{
    Result,
    models::{safe, write_atomic},
};
use crate::whole_device_service::{self, CudaFamilyDeployment};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Read,
    path::PathBuf,
};
const SCHEMA: &str = "metaclaw.suite-prepared-family-settings/1";
const LIMIT: u64 = 32768;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub worker: PathBuf,
    #[serde(default)]
    pub finite_window_worker: Option<PathBuf>,
    #[serde(default)]
    pub finite_window_native_worker: Option<PathBuf>,
    #[serde(default)]
    pub finite_window_family_worker: Option<PathBuf>,
    #[serde(default)]
    pub finite_window_family_cuda: Option<CudaFamilyDeployment>,
}
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    revision: u64,
    families: BTreeMap<String, PathBuf>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    schema: String,
    revision: u64,
    families: BTreeMap<String, PathBuf>,
}
pub struct Resolution {
    pub profile: Option<whole_device_service::Config>,
    pub error: Option<String>,
}
pub struct PreparedFamilies {
    config: Config,
    applied_revision: Option<u64>,
}
impl PreparedFamilies {
    pub fn open(config: Config) -> Result<Self> {
        if !config.root.is_absolute() {
            return Err("Absolute setup root required".into());
        }
        safe(&config.root)?;
        let mut owner = Self {
            config,
            applied_revision: None,
        };
        owner.applied_revision = owner.read().ok().map(|s| s.revision);
        Ok(owner)
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    fn path(&self) -> PathBuf {
        self.config.root.join("settings.yaml")
    }
    fn read(&self) -> Result<Settings> {
        let path = self.path();
        safe(&path)?;
        if !path.exists() {
            return Ok(Settings {
                revision: 0,
                families: BTreeMap::new(),
            });
        }
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|_| "Saved family settings unavailable")?
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Saved family settings unreadable")?;
        if bytes.len() as u64 > LIMIT {
            return Err("Saved family settings exceed bound".into());
        }
        let saved: Saved = serde_yaml_ng::from_slice(&bytes)
            .map_err(|_| "Malformed saved family settings; retained unchanged")?;
        if saved.schema != SCHEMA {
            return Err("Saved family schema differs".into());
        }
        let s = Settings {
            revision: saved.revision,
            families: saved.families,
        };
        Self::check(&s)?;
        Ok(s)
    }
    fn check(s: &Settings) -> Result<()> {
        if s.families.len() > 8 {
            return Err("At most eight explicit families are supported".into());
        }
        for (id, path) in &s.families {
            if !whole_device_service::valid_family_id(id)
                || !path.is_absolute()
                || path.as_os_str().len() > 4096
            {
                return Err("Safe family ID and absolute deployment path required".into());
            }
            safe(path)?;
        }
        Ok(())
    }
    fn request(value: &Value) -> Result<Settings> {
        if value.as_object().is_none_or(|o| {
            o.len() != 2 || !o.contains_key("revision") || !o.contains_key("families")
        }) || serde_json::to_vec(value)
            .map_err(|_| "Invalid request")?
            .len() as u64
            > LIMIT
        {
            return Err("Exactly bounded revision and families required".into());
        }
        let s: Settings =
            serde_json::from_value(value.clone()).map_err(|_| "Invalid family setup request")?;
        Self::check(&s)?;
        Ok(s)
    }
    fn package_present(&self) -> bool {
        let mut paths = vec![&self.config.worker];
        paths.extend(self.config.finite_window_worker.iter());
        paths.extend(self.config.finite_window_native_worker.iter());
        paths.extend(self.config.finite_window_family_worker.iter());
        if let Some(c) = &self.config.finite_window_family_cuda {
            paths.extend([&c.worker, &c.ptx_path]);
        }
        paths
            .iter()
            .all(|p| p.is_absolute() && safe(p).is_ok() && p.is_file())
    }
    fn profile(&self, s: &Settings) -> whole_device_service::Config {
        whole_device_service::Config {
            root: self.config.root.join("service"),
            worker: self.config.worker.clone(),
            finite_window_worker: self
                .config
                .finite_window_worker
                .clone()
                .or_else(|| self.config.finite_window_native_worker.clone()),
            finite_window_family_worker: self.config.finite_window_family_worker.clone(),
            finite_window_family_cuda: self.config.finite_window_family_cuda.clone(),
            families: s.families.clone(),
            browser_origin: None,
        }
    }
    fn checked_profile(
        &self,
        s: &Settings,
    ) -> Result<(Option<whole_device_service::Config>, Value)> {
        if s.families.is_empty() {
            return Ok((None, json!([])));
        }
        if !self.package_present() {
            return Err("Required packaged family workers or PTX are unavailable".into());
        }
        let profile = self.profile(s);
        let rows = whole_device_service::validate_configuration(&profile)?;
        Ok((Some(profile), rows))
    }
    pub fn resolve(&self) -> Resolution {
        match self.read().and_then(|s| self.checked_profile(&s)) {
            Ok((profile, _)) => Resolution {
                profile,
                error: None,
            },
            Err(error) => Resolution {
                profile: None,
                error: Some(error),
            },
        }
    }
    fn view(&self, s: &Settings) -> Value {
        let result = self.checked_profile(s);
        let (valid, rows, error) = match result {
            Ok((_, v)) => (true, v, None),
            Err(e) => (false, json!([]), Some(e)),
        };
        json!({"schema":"metaclaw.suite-prepared-families/1","revision":s.revision,"settings":{"families":s.families},
            "package_present":self.package_present(),"configured":!s.families.is_empty(),"valid":valid,"admitted":false,
            "restart_required":self.applied_revision!=Some(s.revision),"execution_started":false,"families":rows,"settings_error":error,
            "scope":"Explicit original families only. Save validates retained inputs without solving. Restart applies selection; live worker/operator admission and per-query qualification are separate. No general antenna or inherited accuracy claim."})
    }
    pub fn payload(&self) -> Result<Value> {
        Ok(match self.read() {
            Ok(s) => self.view(&s),
            Err(e) => json!({"schema":"metaclaw.suite-prepared-families/1","revision":null,
            "settings":{"families":{}},"package_present":self.package_present(),"configured":false,"valid":false,"admitted":false,
            "restart_required":false,"execution_started":false,"families":[],"settings_error":e}),
        })
    }
    pub fn validate(&self, value: &Value) -> Result<Value> {
        Ok(self.view(&Self::request(value)?))
    }
    pub fn save(&self, value: &Value) -> Result<Value> {
        let mut s = Self::request(value)?;
        safe(&self.config.root)?;
        fs::create_dir_all(&self.config.root).map_err(|e| e.to_string())?;
        let p = self.config.root.join("settings.lock");
        safe(&p)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(p)
            .map_err(|e| e.to_string())?;
        lock.try_lock()
            .map_err(|_| "Family settings are being changed by another runtime")?;
        if self.read()?.revision != s.revision {
            return Err("Family settings changed; reload before saving".into());
        }
        self.checked_profile(&s)?;
        s.revision = s
            .revision
            .checked_add(1)
            .ok_or("Settings revision exhausted")?;
        write_atomic(
            &self.path(),
            &serde_json::to_value(Saved {
                schema: SCHEMA.into(),
                revision: s.revision,
                families: s.families.clone(),
            })
            .map_err(|e| e.to_string())?,
        )?;
        Ok(self.view(&s))
    }
}

#[cfg(test)]
mod tests;
