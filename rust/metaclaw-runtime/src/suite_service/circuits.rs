//! Optional local circuit dependencies. Saving is structural configuration only;
//! the existing service owns later version, model, qualification and run gates.
use super::{
    Result,
    models::{safe, write_atomic},
};
use crate::{amplifier_service, t1_service};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::Read,
    path::PathBuf,
};

const SCHEMA: &str = "metaclaw.suite-circuit-settings/1";
const LIMIT: u64 = 32768;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root: PathBuf,
    pub t1_worker: PathBuf,
    pub t1_source_root: PathBuf,
    pub t1_source_files: Vec<String>,
    pub amplifier_worker: PathBuf,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct T1Settings {
    pub ngspice_executable: PathBuf,
    pub expected_version: String,
    pub model_root: PathBuf,
    pub model_endpoint: String,
    pub default_model: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AmplifierSettings {
    pub ngspice_executable: PathBuf,
    pub model_root: PathBuf,
    pub qualification_root: PathBuf,
    pub allocation_plan: PathBuf,
    pub allocation_ledger: PathBuf,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub revision: u64,
    pub t1: Option<T1Settings>,
    pub amplifier: Option<AmplifierSettings>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    schema: String,
    revision: u64,
    t1: Option<T1Settings>,
    amplifier: Option<AmplifierSettings>,
}
pub struct Resolution {
    pub t1: Option<t1_service::application::Config>,
    pub amplifier: Option<amplifier_service::Config>,
    pub errors: BTreeMap<String, String>,
}
pub struct Circuits {
    config: Config,
    applied_revision: Option<u64>,
}
impl Circuits {
    pub fn open(config: Config) -> Result<Self> {
        for path in [
            &config.root,
            &config.t1_worker,
            &config.t1_source_root,
            &config.amplifier_worker,
        ] {
            if !path.is_absolute() {
                return Err("Explicit installed circuit paths required".into());
            }
            safe(path)?;
        }
        // The installer independently verifies all three immutable inputs.
        // Missing visitor dependencies are handled separately in resolve().
        let mut owner = Self {
            config,
            applied_revision: None,
        };
        owner.applied_revision = owner.read().ok().map(|v| v.revision);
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
                t1: None,
                amplifier: None,
            });
        }
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(|_| "Circuit settings unavailable")?
            .take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Circuit settings unreadable")?;
        if bytes.len() as u64 > LIMIT {
            return Err("Circuit settings exceed bound".into());
        }
        let value: Value = serde_yaml_ng::from_slice(&bytes)
            .map_err(|_| "Malformed circuit settings; retained without repair")?;
        if value.as_object().is_none_or(|v| {
            v.len() != 4
                || ["schema", "revision", "t1", "amplifier"]
                    .iter()
                    .any(|k| !v.contains_key(*k))
        }) {
            return Err("Circuit settings fields differ; retained without repair".into());
        }
        let saved: Saved = serde_json::from_value(value)
            .map_err(|_| "Malformed circuit settings; retained without repair")?;
        if saved.schema != SCHEMA {
            return Err("Circuit settings schema differs".into());
        }
        Ok(Settings {
            revision: saved.revision,
            t1: saved.t1,
            amplifier: saved.amplifier,
        })
    }
    fn t1(&self, s: &T1Settings) -> Result<t1_service::application::Config> {
        let c = t1_service::application::Config {
            root: self.config.root.join("t1"),
            native: t1_service::native::Config {
                worker_executable: self.config.t1_worker.clone(),
                ngspice_executable: s.ngspice_executable.clone(),
                expected_version: s.expected_version.clone(),
            },
            source_root: self.config.t1_source_root.clone(),
            source_files: self.config.t1_source_files.clone(),
            model_root: s.model_root.clone(),
            model_endpoint: s.model_endpoint.clone(),
            default_model: s.default_model.clone(),
        };
        t1_service::application::validate(&c)?;
        Ok(c)
    }
    fn amplifier(&self, s: &AmplifierSettings) -> Result<amplifier_service::Config> {
        let c = amplifier_service::Config {
            root: self.config.root.join("amplifier"),
            archive_root: None,
            worker_executable: self.config.amplifier_worker.clone(),
            ngspice_executable: s.ngspice_executable.clone(),
            model_root: s.model_root.clone(),
            qualification_root: s.qualification_root.clone(),
            allocation_plan: s.allocation_plan.clone(),
            allocation_ledger: s.allocation_ledger.clone(),
        };
        amplifier_service::validate_configuration(&c)?;
        Ok(c)
    }
    fn resolve_settings(&self, s: &Settings) -> Resolution {
        let mut out = Resolution {
            t1: None,
            amplifier: None,
            errors: BTreeMap::new(),
        };
        if let Some(value) = &s.t1 {
            match self.t1(value) {
                Ok(value) => out.t1 = Some(value),
                Err(error) => {
                    out.errors.insert("t1".into(), error);
                }
            }
        }
        if let Some(value) = &s.amplifier {
            match self.amplifier(value) {
                Ok(value) => out.amplifier = Some(value),
                Err(error) => {
                    out.errors.insert("amplifier".into(), error);
                }
            }
        }
        out
    }
    /// Invalid optional settings never remove the other valid service or stop
    /// the dashboard. This function does not open either service or a process.
    pub fn resolve(&self) -> Resolution {
        match self.read() {
            Ok(value) => self.resolve_settings(&value),
            Err(error) => Resolution {
                t1: None,
                amplifier: None,
                errors: [("settings".into(), error)].into_iter().collect(),
            },
        }
    }
    fn view(&self, settings: &Settings) -> Value {
        let r = self.resolve_settings(settings);
        let service = |name: &str, configured: bool, valid: bool| {
            json!({
                "configured":configured,"structurally_valid":valid,"error":r.errors.get(name),"ready":false
            })
        };
        json!({"schema":"metaclaw.suite-circuits/1","revision":settings.revision,
            "settings":{"t1":settings.t1,"amplifier":settings.amplifier},
            "services":{"t1":service("t1",settings.t1.is_some(),r.t1.is_some()),
                        "amplifier":service("amplifier",settings.amplifier.is_some(),r.amplifier.is_some())},
            "valid":r.errors.is_empty(),"settings_error":null,
            "restart_required":self.applied_revision != Some(settings.revision),
            "execution_started":false,
            "scope":"Structural configuration only. Restart applies the saved paths; native identity, installed model, qualification and charged run admission remain separate existing service checks."})
    }
    pub fn payload(&self) -> Result<Value> {
        Ok(match self.read() {
            Ok(settings) => self.view(&settings),
            Err(error) => json!({"schema":"metaclaw.suite-circuits/1","revision":null,
                "settings":{"t1":null,"amplifier":null},"services":{},"valid":false,
                "settings_error":error,"restart_required":false,"execution_started":false,
                "scope":"Saved configuration is retained unchanged. Neither optional service is admitted."}),
        })
    }
    fn request(value: &Value) -> Result<Settings> {
        if value.as_object().is_none_or(|v| {
            v.len() != 3
                || ["revision", "t1", "amplifier"]
                    .iter()
                    .any(|k| !v.contains_key(*k))
        }) {
            return Err("Explicit revision and both circuit settings are required".into());
        }
        if serde_json::to_vec(value)
            .map_err(|_| "Invalid circuit request")?
            .len() as u64
            > LIMIT
        {
            return Err("Circuit request exceeds bound".into());
        }
        serde_json::from_value(value.clone()).map_err(|_| "Invalid circuit settings fields".into())
    }
    pub fn validate(&self, value: &Value) -> Result<Value> {
        let settings = Self::request(value)?;
        Ok(self.view(&settings))
    }
    pub fn save(&self, value: &Value) -> Result<Value> {
        let mut settings = Self::request(value)?;
        safe(&self.config.root)?;
        fs::create_dir_all(&self.config.root)
            .map_err(|_| "Circuit settings directory unavailable")?;
        let lock_path = self.config.root.join("settings.lock");
        safe(&lock_path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|_| "Circuit settings lock unavailable")?;
        lock.try_lock()
            .map_err(|_| "Circuit settings are being changed by another runtime")?;
        if self.read()?.revision != settings.revision {
            return Err("Circuit settings changed; reload before saving".into());
        }
        let resolved = self.resolve_settings(&settings);
        if !resolved.errors.is_empty() {
            return Err(
                "Circuit dependency validation refused; validate to see per-service reasons".into(),
            );
        }
        settings.revision = settings
            .revision
            .checked_add(1)
            .ok_or("Circuit settings revision exhausted")?;
        let saved = serde_json::to_value(Saved {
            schema: SCHEMA.into(),
            revision: settings.revision,
            t1: settings.t1,
            amplifier: settings.amplifier,
        })
        .map_err(|_| "Circuit settings serialization failed")?;
        write_atomic(&self.path(), &saved)?;
        self.payload()
    }
}

#[cfg(test)]
mod tests;
