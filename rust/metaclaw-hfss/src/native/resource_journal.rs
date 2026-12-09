//! Host-global HPC transaction journal. No Analyze or registry application.
//!
//! Every state transition requires the real shared Windows mutex. Begin/recovery
//! require an empty vendor inventory; arm permits only the verified newly
//! created child under consumed pre-launch authority. It cannot be constructed
//! from JSON booleans. Original Python journals remain read-only and block this
//! new format; migration never replaces or silently clears their evidence.
use super::{resource_config as config, resources};
use serde::{Deserialize, Serialize};
use serde_json::Value;
#[cfg(test)]
use serde_json::json;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

mod windows;
pub use windows::HostLease;
pub const SCHEMA: &str = "metaclaw.hfss-host-resource-journal/1";
pub use metaclaw_runtime::hfss_resource_owner::SHARED_MUTEX;
const MAX_TRANSACTIONS: usize = 1024;
static BLOCK_SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
type Result<T> = std::result::Result<T, String>;

trait Authority {
    fn empty_inventory(&self) -> Result<Value>;
    fn abandoned(&self) -> bool;
}
impl Authority for HostLease {
    fn empty_inventory(&self) -> Result<Value> {
        self.observe_empty()
    }
    fn abandoned(&self) -> bool {
        self.abandoned()
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub transaction_id: String,
    pub attempt_root: PathBuf,
    pub user_config: PathBuf,
    pub selected_config: String,
    /// Actual source request/worker binding, retained as data, never executed.
    pub source_binding: Value,
    pub acf_file: PathBuf,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Intent {
    schema: String,
    input: Input,
    previous_config: String,
    preimage_identity: [u64; 4],
    recorded_unix_ms: u64,
    authority: Value,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Armed {
    schema: String,
    input: Input,
    lease_file: PathBuf,
    lease_bytes: Vec<u8>,
    license_file: PathBuf,
    license_bytes: Vec<u8>,
    command: Value,
    recorded_unix_ms: u64,
    authority: Value,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Terminal {
    schema: String,
    transaction_id: String,
    status: String,
    config_file: String,
    recorded_unix_ms: u64,
    authority: Value,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Decision {
    pub status: String,
    pub accepted_host_state: bool,
    pub launch_permitted: bool,
    /// None means publication may have occurred before a later failure.
    pub mutated: Option<bool>,
    pub transaction_id: Option<String>,
    pub reason: Option<String>,
}
pub struct Journal {
    root: PathBuf,
}
/// Only created after a durable arm and verified pre-resume child inventory.
/// Holds the original mutex borrow through registry use and cleanup.
pub struct ResourceAdmission<'a> {
    _child: metaclaw_runtime::hfss_resource_owner::ChildObservation<'a>,
    pub(crate) previous: String,
    pub(crate) selected: String,
    pub(crate) acf_file: PathBuf,
    pub(crate) acf_bytes: Vec<u8>,
    pub(crate) transaction_root: PathBuf,
}
impl Journal {
    /// Existing unknown/legacy layout refuses at inspection; never deleted.
    pub fn open(root: &Path) -> Result<Self> {
        if !root.is_absolute() {
            return Err("Absolute journal root required".into());
        }
        super::reject_links(root)?;
        fs::create_dir_all(root).map_err(err)?;
        let root = fs::canonicalize(root).map_err(err)?;
        for name in ["transactions", "blocks"] {
            let p = root.join(name);
            super::reject_links(&p)?;
            fs::create_dir_all(&p).map_err(err)?;
        }
        let this = Self { root };
        this.entries(&this.root, &["transactions", "blocks"])?;
        Ok(this)
    }
    pub fn begin(&self, lease: &HostLease, input: Input) -> Result<PathBuf> {
        self.begin_inner(lease, input)
    }
    pub fn arm(
        &self,
        lease: &HostLease,
        id: &str,
        owned_process_lease: &Path,
        license_report: &Path,
        command: Value,
    ) -> Result<()> {
        self.arm_inner(lease, id, owned_process_lease, license_report, command)
    }
    pub fn reconcile(&self, lease: &HostLease, user_config: &Path) -> Result<Decision> {
        self.reconcile_inner(lease, user_config)
    }
    /// Call only inside Owner::spawn_with_admission while its primary thread
    /// remains suspended. The consumed authority was captured before CreateProcess.
    pub fn arm_owned_child<'a>(
        &self,
        child: metaclaw_runtime::hfss_resource_owner::ChildObservation<'a>,
        id: &str,
        owned_process_lease: &Path,
        license_report: &Path,
        command: Value,
    ) -> Result<ResourceAdmission<'a>> {
        let process: Value = decode(owned_process_lease)?;
        let license: Value = decode(license_report)?;
        if process["identity"] != child.evidence()["owned_child"]
            || process["created_suspended"] != true
            || process["job_assigned_before_resume"] != true
            || process["resumed"] != false
            || license["success"] != true
        {
            return Err(
                "Durable process/license evidence does not match the verified unresumed child"
                    .into(),
            );
        }
        self.arm_observed(
            id,
            owned_process_lease,
            license_report,
            command,
            child.evidence().clone(),
        )?;
        let (path, intent) = self.load(id)?;
        Ok(ResourceAdmission {
            _child: child,
            previous: intent.previous_config,
            selected: intent.input.selected_config,
            acf_bytes: read(&path.join("selected.acf"))?,
            acf_file: intent.input.acf_file,
            transaction_root: path,
        })
    }

    fn begin_inner(&self, authority: &impl Authority, mut input: Input) -> Result<PathBuf> {
        let observed = authority.empty_inventory()?;
        if authority.abandoned() {
            return Err(
                "Abandoned shared mutex requires reconciliation and a fresh invocation".into(),
            );
        }
        safe_id(&input.transaction_id)?;
        if !input.selected_config.starts_with("p0sweep_")
            || input.selected_config.len() > 96
            || !input
                .selected_config
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || !input.source_binding.is_object()
            || input
                .source_binding
                .as_object()
                .is_none_or(|o| o.is_empty())
        {
            return Err("Reserved unique configuration and exact source binding required".into());
        }
        let unresolved = self.unresolved()?;
        if !unresolved.is_empty() {
            return Err("Unresolved host-global resource transaction blocks new intent".into());
        }
        input.attempt_root = directory(&input.attempt_root)?;
        input.user_config = regular(&input.user_config)?;
        input.acf_file = regular(&input.acf_file)?;
        if !input.acf_file.starts_with(&input.attempt_root) || input.acf_file == input.user_config {
            return Err("ACF must be owned by exact attempt".into());
        }
        let (raw, preimage_identity) = snapshot(&input.user_config)?;
        let c = config::parse(&raw, &input.selected_config)?;
        if c.active.starts_with("p0sweep_") || c.named.contains_key(&input.selected_config) {
            return Err("Unjournaled reserved active or reused selected configuration".into());
        }
        let acf = read(&input.acf_file)?;
        resources::assess_manual_acf(&acf, &input.selected_config)?;
        let path = self.root.join("transactions").join(&input.transaction_id);
        super::reject_links(&path)?;
        fs::create_dir(&path).map_err(err)?;
        // Failure after directory creation leaves a visible blocking partial;
        // no process may start until both durable files and intent exist.
        write_new(&path.join("before.XML"), &raw)?;
        write_new(&path.join("selected.acf"), &acf)?;
        let intent = Intent {
            schema: SCHEMA.into(),
            previous_config: c.active,
            input,
            preimage_identity,
            recorded_unix_ms: now()?,
            authority: observed,
        };
        json_new(&path.join("INTENT.json"), &intent)?;
        Ok(path)
    }
    fn arm_inner(
        &self,
        authority: &impl Authority,
        id: &str,
        lease_file: &Path,
        license_file: &Path,
        command: Value,
    ) -> Result<()> {
        let observed = authority.empty_inventory()?;
        if authority.abandoned() {
            return Err("Cannot arm with abandoned mutex".into());
        }
        self.arm_observed(id, lease_file, license_file, command, observed)
    }
    fn arm_observed(
        &self,
        id: &str,
        lease_file: &Path,
        license_file: &Path,
        command: Value,
        observed: Value,
    ) -> Result<()> {
        let (path, intent) = self.load(id)?;
        if path.join("ARMED.json").exists() || path.join("TERMINAL.json").exists() {
            return Err("Transaction already armed or terminal".into());
        }
        let (config_bytes, identity) = snapshot(&intent.input.user_config)?;
        if config_bytes != read(&path.join("before.XML"))?
            || identity != intent.preimage_identity
            || read(&intent.input.acf_file)? != read(&path.join("selected.acf"))?
        {
            return Err("Configuration, identity or ACF changed before arm".into());
        }
        let lease_file = regular(lease_file)?;
        let license_file = regular(license_file)?;
        if !lease_file.starts_with(&intent.input.attempt_root)
            || !license_file.starts_with(&intent.input.attempt_root)
            || lease_file == license_file
            || !command.is_object()
            || command.as_object().is_none_or(|o| o.is_empty())
        {
            return Err(
                "Distinct process/license evidence inside owned attempt and exact command required"
                    .into(),
            );
        }
        let lease_bytes = read(&lease_file)?;
        let license_bytes = read(&license_file)?;
        // This does not invent PID ownership. The caller supplies its actual
        // durable process/license lease; its bytes are part of recovery binding.
        if lease_bytes.is_empty()
            || lease_bytes.len() > 1024 * 1024
            || license_bytes.is_empty()
            || license_bytes.len() > 1024 * 1024
        {
            return Err("Bounded nonempty process and license evidence required".into());
        }
        json_new(
            &path.join("ARMED.json"),
            &Armed {
                schema: SCHEMA.into(),
                input: intent.input,
                lease_file,
                lease_bytes,
                license_file,
                license_bytes,
                command,
                recorded_unix_ms: now()?,
                authority: observed,
            },
        )
    }
    fn entries(&self, path: &Path, allowed: &[&str]) -> Result<()> {
        for e in bounded_entries(path)? {
            let n = e.file_name().and_then(|v| v.to_str());
            if !allowed.iter().any(|a| n == Some(*a)) {
                return Err(format!("Unknown journal entry: {}", e.display()));
            }
        }
        Ok(())
    }
    fn load(&self, id: &str) -> Result<(PathBuf, Intent)> {
        safe_id(id)?;
        let path = directory(&self.root.join("transactions").join(id))?;
        self.entries(
            &path,
            &[
                "INTENT.json",
                "before.XML",
                "selected.acf",
                "ARMED.json",
                "TERMINAL.json",
                "terminal.XML",
                "recovery",
                "RESOURCE_CONTROL.json",
            ],
        )?;
        let intent: Intent = decode(&path.join("INTENT.json"))?;
        if intent.schema != SCHEMA
            || intent.input.transaction_id != id
            || regular(&intent.input.user_config)? != intent.input.user_config
            || directory(&intent.input.attempt_root)? != intent.input.attempt_root
            || regular(&intent.input.acf_file)? != intent.input.acf_file
        {
            return Err("Transaction identity or bound paths changed".into());
        }
        let before = config::parse(
            &read(&path.join("before.XML"))?,
            &intent.input.selected_config,
        )?;
        if before.active != intent.previous_config
            || before.active.starts_with("p0sweep_")
            || before.named.contains_key(&intent.input.selected_config)
            || !intent.input.selected_config.starts_with("p0sweep_")
        {
            return Err("Intent/preimage binding differs".into());
        }
        let acf = read(&path.join("selected.acf"))?;
        if acf != read(&intent.input.acf_file)? {
            return Err("Attempt ACF differs from durable selection".into());
        }
        resources::assess_manual_acf(&acf, &intent.input.selected_config)?;
        if path.join("ARMED.json").exists() {
            let arm: Armed = decode(&path.join("ARMED.json"))?;
            if arm.schema != SCHEMA
                || arm.input != intent.input
                || !regular(&arm.lease_file)?.starts_with(&intent.input.attempt_root)
                || read(&arm.lease_file)? != arm.lease_bytes
                || !regular(&arm.license_file)?.starts_with(&intent.input.attempt_root)
                || read(&arm.license_file)? != arm.license_bytes
                || arm.lease_file == arm.license_file
                || !arm.command.is_object()
                || arm.command.as_object().is_none_or(|o| o.is_empty())
            {
                return Err("Durable process lease or armed identity differs".into());
            }
        }
        Ok((path, intent))
    }
    fn unresolved(&self) -> Result<Vec<String>> {
        let mut pending = vec![];
        for p in bounded_entries(&self.root.join("transactions"))? {
            let id = p
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or("Transaction name invalid")?;
            let (path, intent) = self.load(id)?;
            if path.join("TERMINAL.json").exists() {
                let t: Terminal = decode(&path.join("TERMINAL.json"))?;
                if t.schema != SCHEMA
                    || t.transaction_id != id
                    || !matches!(t.status.as_str(), "already_restored" | "recovered")
                {
                    return Err("Terminal identity/status invalid".into());
                }
                if t.config_file != "terminal.XML" {
                    return Err("Terminal configuration filename differs".into());
                }
                let terminal_bytes = read(&path.join("terminal.XML"))?;
                self.validate_current(&path, &intent, &terminal_bytes)?;
                if config::parse(&terminal_bytes, &intent.input.selected_config)?.active
                    != intent.previous_config
                {
                    return Err("Terminal config is not restored".into());
                }
            } else {
                pending.push(id.into());
            }
        }
        Ok(pending)
    }
    fn validate_current(
        &self,
        path: &Path,
        intent: &Intent,
        raw: &[u8],
    ) -> Result<config::Configuration> {
        let original = config::parse(
            &read(&path.join("before.XML"))?,
            &intent.input.selected_config,
        )?;
        let current = config::parse(raw, &intent.input.selected_config)?;
        let mut named = current.named.clone();
        if let Some(body) = named.remove(&intent.input.selected_config) {
            if body.as_bytes() != read(&path.join("selected.acf"))? {
                return Err("Selected named configuration body differs from exact ACF".into());
            }
            resources::assess_manual_acf(body.as_bytes(), &intent.input.selected_config)?;
        }
        if current.unrelated != original.unrelated || named != original.named {
            return Err("Unrelated or previous named configuration changed".into());
        }
        Ok(current)
    }
    fn reconcile_inner(&self, authority: &impl Authority, user_config: &Path) -> Result<Decision> {
        // An unsafe authority does not even observe the host configuration.
        authority.empty_inventory()?;
        let result = self.reconcile_checked(authority, user_config);
        match result {
            Ok(v) => Ok(v),
            Err(reason) => {
                let value = Decision {
                    status: "blocked".into(),
                    accepted_host_state: false,
                    launch_permitted: false,
                    mutated: None,
                    transaction_id: None,
                    reason: Some(reason),
                };
                let p = self.root.join("blocks").join(format!(
                    "{}-{}-{}.json",
                    now()?,
                    std::process::id(),
                    BLOCK_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                ));
                json_new(&p, &value)?;
                Ok(value)
            }
        }
    }
    fn reconcile_checked(
        &self,
        authority: &impl Authority,
        user_config: &Path,
    ) -> Result<Decision> {
        let file = regular(user_config)?;
        let pending = self.unresolved()?;
        if pending.len() > 1 {
            return Err("Multiple unresolved transactions".into());
        }
        if pending.is_empty() {
            let c = config::parse(&read(&file)?, "p0sweep_probe")?;
            if c.active.starts_with("p0sweep_") {
                return Err("Unjournaled reserved active configuration".into());
            }
            return Ok(Decision {
                status: if authority.abandoned() {
                    "abandoned_mutex_reconciled_no_launch"
                } else {
                    "clean"
                }
                .into(),
                accepted_host_state: true,
                launch_permitted: !authority.abandoned(),
                mutated: Some(false),
                transaction_id: None,
                reason: None,
            });
        }
        let id = &pending[0];
        let (path, intent) = self.load(id)?;
        if file != intent.input.user_config {
            return Err("Journal user configuration path differs".into());
        }
        let (current_raw, current_identity) = snapshot(&file)?;
        let current = self.validate_current(&path, &intent, &current_raw)?;
        let recovered = path.join("recovery");
        let (mutated, status, after) = if current.active == intent.previous_config {
            if recovered.exists() {
                self.validate_recovery(&recovered, &intent, &current_raw)?;
            }
            (false, "already_restored", current_raw)
        } else {
            if current.active != intent.input.selected_config {
                return Err("Active configuration is neither previous nor selected".into());
            }
            if !path.join("ARMED.json").exists() {
                return Err("Selected configuration active without durable arm".into());
            }
            if recovered.exists() {
                return Err(
                    "Partial recovery remains active; manual reconciliation required".into(),
                );
            }
            let candidate = config::restore(
                &current_raw,
                &intent.input.selected_config,
                &intent.previous_config,
            )?;
            fs::create_dir(&recovered).map_err(err)?;
            fs::hard_link(&file, recovered.join("before.XML")).map_err(err)?;
            if snapshot(&recovered.join("before.XML"))? != (current_raw.clone(), current_identity) {
                return Err("Retained hard-linked preimage changed".into());
            }
            write_new(&recovered.join("after.XML"), &candidate)?;
            // Compare exact bytes again immediately before replacement. The
            // shared mutex and empty inventory exclude cooperating vendor work;
            // this is not an OS-wide guarantee against a foreign file editor.
            authority.empty_inventory()?;
            if snapshot(&file)? != (current_raw.clone(), current_identity) {
                return Err("User configuration changed at recovery publication".into());
            }
            windows::replace(
                &file,
                &recovered.join("after.XML"),
                id,
                &current_raw,
                current_identity,
            )?;
            let after = read(&file)?;
            if after != candidate {
                return Err("Published recovery differs from retained candidate".into());
            }
            self.validate_recovery(&recovered, &intent, &after)?;
            (true, "recovered", after)
        };
        let observed = authority.empty_inventory()?;
        let terminal_file = path.join("terminal.XML");
        if terminal_file.exists() {
            if read(&terminal_file)? != after {
                return Err("Interrupted terminal bytes differ".into());
            }
        } else {
            write_new(&terminal_file, &after)?;
        }
        json_new(
            &path.join("TERMINAL.json"),
            &Terminal {
                schema: SCHEMA.into(),
                transaction_id: id.clone(),
                status: status.into(),
                config_file: "terminal.XML".into(),
                recorded_unix_ms: now()?,
                authority: observed,
            },
        )?;
        Ok(Decision {
            status: status.into(),
            accepted_host_state: true,
            launch_permitted: false,
            mutated: Some(mutated),
            transaction_id: Some(id.clone()),
            reason: None,
        })
    }
    fn validate_recovery(&self, recovery: &Path, intent: &Intent, current: &[u8]) -> Result<()> {
        directory(recovery)?;
        self.entries(recovery, &["before.XML", "after.XML"])?;
        let before = read(&recovery.join("before.XML"))?;
        let after = read(&recovery.join("after.XML"))?;
        if config::restore(
            &before,
            &intent.input.selected_config,
            &intent.previous_config,
        )? != after
            || after != current
        {
            return Err("Interrupted recovery pre/postimage evidence differs".into());
        }
        Ok(())
    }
}
fn now() -> Result<u64> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(err)?
        .as_millis()
        .try_into()
        .map_err(err)
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn safe_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > 96
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    {
        Err("Safe bounded transaction ID required".into())
    } else {
        Ok(())
    }
}
fn regular(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err("Absolute regular file required".into());
    }
    super::reject_links(path)?;
    let p = fs::canonicalize(path).map_err(err)?;
    if !p.is_file() {
        return Err("Regular file required".into());
    }
    Ok(p)
}
fn directory(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err("Absolute directory required".into());
    }
    super::reject_links(path)?;
    let p = fs::canonicalize(path).map_err(err)?;
    if !p.is_dir() {
        return Err("Directory required".into());
    }
    Ok(p)
}
fn snapshot(path: &Path) -> Result<(Vec<u8>, [u64; 4])> {
    let p = regular(path)?;
    let mut data = vec![];
    let mut file = fs::File::open(&p).map_err(err)?;
    let before = windows::identity(&file)?;
    (&mut file)
        .take(config::MAX_BYTES as u64 + 1)
        .read_to_end(&mut data)
        .map_err(err)?;
    if data.len() > config::MAX_BYTES {
        return Err("Journal file exceeds bound".into());
    }
    let after = windows::identity(&file)?;
    let reopened = fs::File::open(&p).map_err(err)?;
    if before != after || after != windows::identity(&reopened)? {
        return Err("Journal file changed while reading".into());
    }
    Ok((data, after))
}
fn read(path: &Path) -> Result<Vec<u8>> {
    snapshot(path).map(|(data, _)| data)
}
fn decode<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_slice(&read(path)?).map_err(err)
}
fn json_new(path: &Path, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value).map_err(err)?;
    if bytes.len() > config::MAX_BYTES {
        return Err("Journal metadata exceeds bound".into());
    }
    write_new(path, &bytes)
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    super::reject_links(path)?;
    crate::client::write_new(path, bytes).map_err(err)
}
fn bounded_entries(path: &Path) -> Result<Vec<PathBuf>> {
    directory(path)?;
    let mut out = vec![];
    for e in fs::read_dir(path).map_err(err)? {
        let p = e.map_err(err)?.path();
        super::reject_links(&p)?;
        out.push(p);
        if out.len() > MAX_TRANSACTIONS {
            return Err("Journal inventory exceeds bound".into());
        }
    }
    out.sort();
    Ok(out)
}

#[cfg(test)]
mod tests;
