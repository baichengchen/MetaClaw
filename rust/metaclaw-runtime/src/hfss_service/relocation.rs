//! A copied or upgraded installation may reopen an unused service namespace.
//! Existing jobs/sessions remain immutable; matching version labels alone never rebind it.
use super::{Result, executable, invalid, now, read, reject_links};
use crate::atomic_json_new;
use serde_json::{Value, json};
use std::{fs, io::Read, path::Path};

const MAX_WORKER_BYTES: u64 = 512 * 1024 * 1024;
const MAX_RELOCATIONS: usize = 64;

/// A losing contender must remove only its own temporary file, never leave a
/// shared .partial file that prevents the legitimate owner's later restart.
pub(super) fn claim_lease(root: &Path, lease: &Value) -> Result<()> {
    use std::io::Write;
    let nonce = lease["nonce"]
        .as_str()
        .filter(|v| super::valid_id(v))
        .ok_or_else(|| invalid("HFSS lease identity missing"))?;
    let pending = root.join(format!("LEASE-{nonce}.pending"));
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pending)?;
    let result = (|| -> Result<()> {
        serde_json::to_writer_pretty(&mut file, lease)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        fs::hard_link(&pending, root.join("SERVICE_LEASE.json"))?;
        Ok(())
    })();
    drop(file);
    if let Err(cleanup) = fs::remove_file(&pending) {
        return Err(invalid(format!(
            "HFSS lease temporary cleanup failed: {cleanup}; admission: {result:?}"
        )));
    }
    result
}

fn pinned(path: &Path) -> Result<fs::File> {
    reject_links(path)?;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    // Keep both comparison inputs immutable through the manifest transaction.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1); // FILE_SHARE_READ, without WRITE or DELETE.
    }
    Ok(options.open(path)?)
}

fn empty_namespace(root: &Path) -> Result<()> {
    for row in fs::read_dir(root)? {
        let row = row?;
        reject_links(&row.path())?;
        if !matches!(
            row.file_name().to_str(),
            Some("SERVICE.json" | "SERVICE_LEASE.json" | "jobs" | "sessions" | "relocations")
        ) {
            return Err(invalid(
                "HFSS relocation refuses undeclared namespace contents",
            ));
        }
    }
    for name in ["jobs", "sessions"] {
        let path = root.join(name);
        reject_links(&path)?;
        if path.exists() && (!path.is_dir() || fs::read_dir(path)?.next().is_some()) {
            return Err(invalid(
                "HFSS service with retained jobs/sessions cannot relocate; original ownership is preserved",
            ));
        }
    }
    Ok(())
}

pub(super) fn empty_installed_copy(
    root: &Path,
    previous: &Value,
    target: &Value,
    lease: &Value,
) -> Result<()> {
    let source = &target["source_binding"];
    if previous["schema"] != "metaclaw.hfss-service/1"
        || target["schema"] != previous["schema"]
        || previous["root"] != target["root"]
        || previous["root"] != json!(root)
        || previous["source_binding"] != *source
        || source["schema"] != "metaclaw.hfss.installed-source/1"
        || source["python_fallback"] != false
        || ["package_id", "source_id"].iter().any(|key| {
            source[*key]
                .as_str()
                .is_none_or(|v| v.is_empty() || v.len() > 128)
        })
        || previous.as_object().is_none_or(|v| v.len() != 4)
        || target.as_object().is_none_or(|v| v.len() != 4)
    {
        return Err(invalid(
            "HFSS service root belongs to another source/worker",
        ));
    }
    let old = Path::new(
        previous["worker"]["path"]
            .as_str()
            .ok_or_else(|| invalid("Previous HFSS worker path missing"))?,
    );
    let new = Path::new(
        target["worker"]["path"]
            .as_str()
            .ok_or_else(|| invalid("Installed HFSS worker path missing"))?,
    );
    if [old, new]
        .iter()
        .any(|p| p.file_name().and_then(|n| n.to_str()) != Some("metaclaw-hfss-native.exe"))
    {
        return Err(invalid(
            "HFSS relocation requires installed worker paths",
        ));
    }
    if old == new {
        return replaced_in_place(root, previous, target, lease, new);
    }
    empty_namespace(root)?;
    let mut old_file = pinned(old)?;
    let mut new_file = pinned(new)?;
    if executable(old)? != previous["worker"]
        || executable(new)? != target["worker"]
        || old_file.metadata()?.len() != new_file.metadata()?.len()
        || new_file.metadata()?.len() > MAX_WORKER_BYTES
    {
        return Err(invalid("HFSS relocation worker identity/size differs"));
    }
    let mut left = [0u8; 65536];
    let mut right = [0u8; 65536];
    let mut remaining = new_file.metadata()?.len();
    while remaining != 0 {
        let size = remaining.min(left.len() as u64) as usize;
        old_file.read_exact(&mut left[..size])?;
        new_file.read_exact(&mut right[..size])?;
        if left[..size] != right[..size] {
            return Err(invalid(
                "HFSS relocated worker bytes differ from the retained original",
            ));
        }
        remaining -= size as u64;
    }
    // Recheck both the empty namespace and exact lease immediately before commit.
    // An unresolved prior owner fails SERVICE_LEASE create_new before this code.
    empty_namespace(root)?;
    if read(&root.join("SERVICE_LEASE.json"))? != *lease
        || read(&root.join("SERVICE.json"))? != *previous
        || executable(old)? != previous["worker"]
        || executable(new)? != target["worker"]
    {
        return Err(invalid(
            "HFSS relocation ownership changed during admission",
        ));
    }
    let history = root.join("relocations");
    reject_links(&history)?;
    fs::create_dir_all(&history)?;
    if fs::read_dir(&history)?.take(MAX_RELOCATIONS).count() >= MAX_RELOCATIONS {
        return Err(invalid("HFSS relocation history limit reached"));
    }
    let nonce = lease["nonce"]
        .as_str()
        .filter(|v| super::valid_id(v))
        .ok_or_else(|| invalid("HFSS relocation lease identity missing"))?;
    // Preserve the complete prior binding before replacing only SERVICE.json.
    // The journal records admission, not a fictitious native/project migration.
    atomic_json_new(
        &history.join(format!("{nonce}.json")),
        &json!({
            "schema":"metaclaw.hfss-empty-relocation/1", "admitted_unix_ms":now()?,
            "previous":previous, "target":target, "lease_nonce":nonce,
            "byte_equal":true, "comparison_bytes":new_file.metadata()?.len(),
            "empty_jobs_and_sessions":true,"native_dispatches":0,
            "commit_observation":"SERVICE.json equal to target establishes applied state"
        }),
    )?;
    let pending = root.join(format!("SERVICE-{nonce}.json"));
    atomic_json_new(&pending, target)?;
    fs::rename(&pending, root.join("SERVICE.json"))?;
    if read(&root.join("SERVICE.json"))? != *target {
        return Err(invalid("HFSS relocation manifest readback differs"));
    }
    Ok(())
}

/// An upgrade installs a new worker at the recorded path, so the earlier bytes
/// no longer exist to compare. A namespace without jobs or sessions has nothing
/// bound to that earlier worker; it is rebound and the prior record is journaled.
/// Retained jobs or sessions keep their original owner and refuse, as for a copy.
fn replaced_in_place(
    root: &Path,
    previous: &Value,
    target: &Value,
    lease: &Value,
    worker: &Path,
) -> Result<()> {
    empty_namespace(root)?;
    let file = pinned(worker)?;
    let bytes = file.metadata()?.len();
    if executable(worker)? != target["worker"] || bytes > MAX_WORKER_BYTES {
        return Err(invalid("HFSS upgraded worker identity/size differs"));
    }
    empty_namespace(root)?;
    if read(&root.join("SERVICE_LEASE.json"))? != *lease
        || read(&root.join("SERVICE.json"))? != *previous
    {
        return Err(invalid("HFSS upgrade ownership changed during admission"));
    }
    let history = root.join("relocations");
    reject_links(&history)?;
    fs::create_dir_all(&history)?;
    if fs::read_dir(&history)?.take(MAX_RELOCATIONS).count() >= MAX_RELOCATIONS {
        return Err(invalid("HFSS relocation history limit reached"));
    }
    let nonce = lease["nonce"]
        .as_str()
        .filter(|v| super::valid_id(v))
        .ok_or_else(|| invalid("HFSS upgrade lease identity missing"))?;
    atomic_json_new(
        &history.join(format!("{nonce}.json")),
        &json!({
            "schema":"metaclaw.hfss-empty-upgrade/1", "admitted_unix_ms":now()?,
            "previous":previous, "target":target, "lease_nonce":nonce,
            "byte_equal":Value::Null, "worker_bytes":bytes,
            "empty_jobs_and_sessions":true,"native_dispatches":0,
            "commit_observation":"SERVICE.json equal to target establishes applied state"
        }),
    )?;
    let pending = root.join(format!("SERVICE-{nonce}.json"));
    atomic_json_new(&pending, target)?;
    fs::rename(&pending, root.join("SERVICE.json"))?;
    if read(&root.join("SERVICE.json"))? != *target {
        return Err(invalid("HFSS upgrade manifest readback differs"));
    }
    drop(file);
    Ok(())
}

#[cfg(test)]
mod tests {
    //! REL-032 same-path upgrade. No worker or vendor process is launched.
    use super::super::{Config, Service};
    use serde_json::{Value, json};
    use std::{
        fs,
        path::PathBuf,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    struct Slot {
        scratch: PathBuf,
        worker: PathBuf,
        root: PathBuf,
    }
    impl Slot {
        fn new(tag: &str) -> Self {
            let scratch = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp/hfss-relocation-unit-tests")
                .join(format!(
                    "{tag}-{}-{}",
                    std::process::id(),
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
            let worker = scratch.join("slot/bin/metaclaw-hfss-native.exe");
            fs::create_dir_all(worker.parent().unwrap()).unwrap();
            fs::write(&worker, vec![42u8; 4096]).unwrap();
            let root = scratch.join("data/hfss/suite-fixture");
            Self {
                scratch,
                worker,
                root,
            }
        }
        fn config(&self) -> Config {
            Config {
                worker: self.worker.clone(),
                root: self.root.clone(),
                archive_roots: vec![],
                source_binding: json!({"schema":"metaclaw.hfss.installed-source/1","package_id":"suite-fixture","source_id":"source1","python_fallback":false}),
                allow_native_prepare: false,
                allow_native_analyze: false,
                manual_resource_policy: None,
                unit_cell_sources: None,
                unit_cell_retained_root: None,
            }
        }
        fn start_and_close(&self) -> Value {
            let mut service = Service::new(self.config()).unwrap();
            assert_eq!(service.close().unwrap()["cleanup_verified"], true);
            self.record()
        }
        fn record(&self) -> Value {
            serde_json::from_slice(&fs::read(self.root.join("SERVICE.json")).unwrap()).unwrap()
        }
        /// An in-place upgrade rewrites the worker at the recorded slot path.
        fn upgrade(&self, body: Vec<u8>) {
            fs::write(&self.worker, body).unwrap();
            let file = fs::OpenOptions::new()
                .write(true)
                .open(&self.worker)
                .unwrap();
            file.set_modified(UNIX_EPOCH + Duration::from_secs(2_000_000_000))
                .unwrap();
        }
        fn refused_unchanged(&self, original: &Value) {
            let error = Service::new(self.config()).err().expect("upgrade must refuse");
            assert!(
                error.to_string().contains("jobs/sessions"),
                "unexpected refusal: {error}"
            );
            assert_eq!(&self.record(), original);
            assert!(!self.root.join("SERVICE_LEASE.json").exists());
            assert!(!self.root.join("relocations").exists());
        }
    }
    impl Drop for Slot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.scratch);
        }
    }

    #[test]
    fn same_path_upgrade_on_empty_namespace_rebinds_worker_size_and_mtime() {
        // Same size (mtime-only change) and a different size are both upgrades.
        for body in [vec![7u8; 4096], vec![7u8; 5000]] {
            let slot = Slot::new("empty");
            let original = slot.start_and_close();
            slot.upgrade(body.clone());
            let mut service = Service::new(slot.config()).unwrap();
            assert_eq!(service.close().unwrap()["cleanup_verified"], true);
            let record = slot.record();
            assert_ne!(record, original);
            assert_eq!(record["worker"]["path"], original["worker"]["path"]);
            assert_eq!(record["worker"]["bytes"], body.len() as u64);
            assert_eq!(
                record["worker"]["modified_ns"],
                json!(2_000_000_000u128 * 1_000_000_000)
            );
            assert_eq!(record["source_binding"], original["source_binding"]);
            let rows = fs::read_dir(slot.root.join("relocations"))
                .unwrap()
                .collect::<std::io::Result<Vec<_>>>()
                .unwrap();
            assert_eq!(rows.len(), 1);
            let journal: Value =
                serde_json::from_slice(&fs::read(rows[0].path()).unwrap()).unwrap();
            assert_eq!(journal["schema"], "metaclaw.hfss-empty-upgrade/1");
            assert_eq!(journal["previous"], original);
            assert_eq!(journal["target"], record);
            assert_eq!(journal["empty_jobs_and_sessions"], true);
            assert!(fs::read_dir(&slot.root).unwrap().all(|row| {
                let name = row.unwrap().file_name();
                !name.to_string_lossy().starts_with("SERVICE-")
            }));
        }
    }

    #[test]
    fn same_path_upgrade_with_a_job_folder_is_refused() {
        let slot = Slot::new("job");
        let original = slot.start_and_close();
        fs::create_dir(slot.root.join("jobs/job-0123456789abcdef")).unwrap();
        slot.upgrade(vec![7u8; 4096]);
        slot.refused_unchanged(&original);
        assert!(slot.root.join("jobs/job-0123456789abcdef").is_dir());
    }

    #[test]
    fn same_path_upgrade_with_a_session_folder_is_refused() {
        let slot = Slot::new("session");
        let original = slot.start_and_close();
        fs::create_dir(slot.root.join("sessions/session-0123456789abcdef")).unwrap();
        slot.upgrade(vec![7u8; 5000]);
        slot.refused_unchanged(&original);
        assert!(slot.root.join("sessions/session-0123456789abcdef").is_dir());
    }
}
