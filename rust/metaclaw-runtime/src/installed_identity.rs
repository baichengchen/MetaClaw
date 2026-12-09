//! Installed-package identity for a private Rust candidate.
//!
//! `rust/tools/install_private_studio.ps1` copies the payload into a candidate slot
//! and writes `INSTALL.json` (`metaclaw.private-rust-install/1`) beside it. This
//! module establishes, from that receipt and the exact paths the host actually
//! loaded, that the running process is that installed candidate. Installation
//! identity is separate from worker liveness, numerical scope and physical
//! qualification: [`InstalledIdentity::health`] never claims a connected worker,
//! solve readiness, numerical qualification or delivery status. Running from a
//! source tree is an explicit caller decision outside this module; `load` answers
//! "installed" or returns an error, never a fallback.
//!
//! Only the receipt is read, bounded to 64 KiB. Payload paths are checked for
//! existence, type and containment without following links or reparse points.
//! Sizes and hashes are not content authentication and are not used as such. The
//! receipt's historical `sources` entries are provenance only and are never opened.

use crate::studio_service::{PROFILE, SCENE_MODES_PROFILE, SCENE_PROFILE};
mod finite_window;
pub mod suite;
use serde_json::{Map, Value, json};
use std::{
    error::Error,
    ffi::OsStr,
    fs::{self, File},
    io::Read,
    path::{Component, Path, PathBuf},
};

/// Receipt schema written by `rust/tools/install_private_studio.ps1`.
pub const RECEIPT_SCHEMA: &str = "metaclaw.private-rust-install/1";
/// Resource bound on the receipt read. This is not content authentication.
pub const MAX_RECEIPT_BYTES: usize = 64 * 1024;
const MAX_CANDIDATE_BYTES: usize = 128;
const RECEIPT_NAME: &str = "INSTALL.json";
const HOST_EXECUTABLE: [&str; 2] = ["bin", "metaclaw-studio-runtime.exe"];
const WORKER_EXECUTABLE: [&str; 2] = ["bin", "metaclaw-remote.exe"];
const STATIC_ROOT: [&str; 1] = ["web"];
const KERNEL: [&str; 2] = ["kernels", "metaclaw_harp_device.ptx"];
const LENS_WORKER: [&str; 2] = ["bin", "metaclaw-lens-worker.exe"];
const LENS_BINDING: [&str; 2] = ["bindings", "lens.json"];
const HFSS_WORKER: [&str; 2] = ["bin", "metaclaw-hfss.exe"];
const HFSS_BINDING: [&str; 2] = ["bindings", "hfss.json"];
/// The previous healthy default listens here; the installer refuses this port.
const PREVIOUS_DEFAULT_PORT: i64 = 8505;

type Failure = Box<dyn Error + Send + Sync>;
type Result<T> = std::result::Result<T, Failure>;

/// Validated installed identity of one private Rust candidate slot.
#[derive(Debug, Clone)]
pub struct InstalledIdentity {
    candidate: String,
    installed_at_utc: String,
    slot: PathBuf,
    declared_slot: String,
    profile: &'static str,
    antenna_profile: &'static str,
    antenna_profile_explicit: bool,
    enabled: bool,
    default_changed: bool,
    production_python_dependency: bool,
    lens_declared: bool,
    hfss_declared: bool,
    finite_window: Option<finite_window::Declaration>,
}

impl InstalledIdentity {
    /// Establish installed identity from the receipt at `slot/INSTALL.json` and the
    /// exact paths this process loaded: its own executable, the configured worker,
    /// static root and kernel. Each must be the corresponding installed payload
    /// inside the receipt's slot. Any missing, mistyped, aliased or linked input is
    /// an error; there is no partial or fallback identity.
    pub fn load(
        manifest_path: &Path,
        loaded_host: &Path,
        configured_worker: &Path,
        configured_static_root: &Path,
        configured_kernel: &Path,
    ) -> Result<Self> {
        Self::establish(
            manifest_path,
            loaded_host,
            configured_worker,
            configured_static_root,
            configured_kernel,
        )
        .map_err(|e| format!("installed identity not established: {e}").into())
    }

    fn establish(
        manifest_path: &Path,
        loaded_host: &Path,
        configured_worker: &Path,
        configured_static_root: &Path,
        configured_kernel: &Path,
    ) -> Result<Self> {
        if manifest_path.file_name() != Some(OsStr::new(RECEIPT_NAME)) {
            return Err(format!("receipt path must name {RECEIPT_NAME}").into());
        }
        let receipt = verified(manifest_path, Kind::File, "receipt")?;
        let slot = receipt
            .parent()
            .filter(|parent| parent.file_name().is_some())
            .ok_or("receipt has no slot directory")?
            .to_path_buf();
        let bytes = read_bounded(&receipt)?;
        // Windows PowerShell 5.1 `Set-Content -Encoding utf8` writes a UTF-8 BOM.
        let text = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
        let value: Value =
            serde_json::from_slice(text).map_err(|e| format!("receipt is not valid JSON: {e}"))?;
        let object = value.as_object().ok_or("receipt is not a JSON object")?;

        if string(object, "schema")? != RECEIPT_SCHEMA {
            return Err(format!("receipt schema differs from {RECEIPT_SCHEMA}").into());
        }
        let candidate = string(object, "candidate")?;
        if !safe_candidate(candidate) {
            return Err("receipt candidate is not a safe harp-rust- identifier".into());
        }
        if slot.file_name() != Some(OsStr::new(candidate)) {
            return Err("receipt candidate does not name the slot directory".into());
        }
        let declared_slot = string(object, "slot")?;
        if verified(Path::new(declared_slot), Kind::Directory, "declared slot")? != slot {
            return Err("declared slot does not resolve to the receipt directory".into());
        }
        let installed_at_utc = string(object, "installed_at_utc")?;
        if !explicit_utc_timestamp(installed_at_utc) {
            return Err("receipt installed_at_utc is not an explicit UTC timestamp".into());
        }
        let (antenna_profile, antenna_profile_explicit) = match object.get("antenna_profile") {
            // Receipts written before the field existed describe frozen copper.
            None => ("frozen_copper", false),
            Some(Value::String(name)) if name == "frozen_copper" => ("frozen_copper", true),
            Some(Value::String(name)) if name == "general_pec_direct" => {
                ("general_pec_direct", true)
            }
            Some(Value::String(name)) if name == "general_pec_modes" => ("general_pec_modes", true),
            Some(_) => return Err("receipt antenna_profile is unknown".into()),
        };
        let profile = match antenna_profile {
            "frozen_copper" => PROFILE,
            "general_pec_modes" => SCENE_MODES_PROFILE,
            _ => SCENE_PROFILE,
        };
        if string(object, "profile")? != profile {
            return Err(format!(
                "receipt profile does not correspond to antenna_profile {antenna_profile}"
            )
            .into());
        }
        let enabled = boolean(object, "enabled")?;
        let default_changed = boolean(object, "default_changed")?;
        let production_python_dependency = boolean(object, "production_python_dependency")?;
        let port = integer(object, "port")?;
        if !(1024..=65535).contains(&port) || port == PREVIOUS_DEFAULT_PORT {
            return Err(
                "receipt port is outside the isolated range or is the previous default port".into(),
            );
        }
        let preset_id = string(object, "preset_id")?;
        if preset_id.len() != 32
            || !preset_id
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err("receipt preset_id is not a 32-digit lowercase hex identifier".into());
        }
        let remote_slot = string(object, "remote_slot")?;
        if remote_slot.len() > 512
            || !remote_slot.starts_with('/')
            || !remote_slot.bytes().all(|b| b.is_ascii_graphic())
        {
            return Err("receipt remote_slot is not an absolute remote path".into());
        }
        string(object, "acceptance")?;
        // Provenance only: entries are typed, never resolved, opened or required to exist.
        let sources = field(object, "sources")?
            .as_object()
            .ok_or("receipt field sources must be an object")?;
        if sources.values().any(|entry| !entry.is_string()) {
            return Err("receipt sources entries must be path strings".into());
        }
        if object
            .get("previous_default")
            .is_some_and(|v| !v.is_string())
        {
            return Err("receipt field previous_default must be a string".into());
        }
        if object
            .get("previous_default_port")
            .is_some_and(|v| !v.is_i64())
        {
            return Err("receipt field previous_default_port must be an integer".into());
        }
        let lens_declared = match object.get("lens") {
            None => false,
            Some(lens) => {
                let lens = lens
                    .as_object()
                    .ok_or("receipt field lens must be an object")?;
                if string(lens, "worker")? != LENS_WORKER.join("/")
                    || string(lens, "binding")? != LENS_BINDING.join("/")
                {
                    return Err("receipt lens paths differ from the installed layout".into());
                }
                boolean(lens, "full_wave_qualified")?;
                // Declared payload must exist as plain files; their content is not read here.
                exact(
                    &under(&slot, &LENS_WORKER),
                    Kind::File,
                    "lens worker",
                    &slot,
                    &LENS_WORKER,
                )?;
                exact(
                    &under(&slot, &LENS_BINDING),
                    Kind::File,
                    "lens binding",
                    &slot,
                    &LENS_BINDING,
                )?;
                true
            }
        };

        let hfss_declared = match object.get("hfss") {
            None => false,
            Some(value) => {
                let hfss = value
                    .as_object()
                    .ok_or("receipt field hfss must be an object")?;
                if string(hfss, "worker")? != HFSS_WORKER.join("/")
                    || string(hfss, "binding")? != HFSS_BINDING.join("/")
                    || boolean(hfss, "analyze_authorized")?
                {
                    return Err("receipt HFSS paths or no-Analyze scope differ".into());
                }
                boolean(hfss, "allow_native_prepare")?;
                exact(
                    &under(&slot, &HFSS_WORKER),
                    Kind::File,
                    "HFSS worker",
                    &slot,
                    &HFSS_WORKER,
                )?;
                exact(
                    &under(&slot, &HFSS_BINDING),
                    Kind::File,
                    "HFSS binding",
                    &slot,
                    &HFSS_BINDING,
                )?;
                true
            }
        };
        let finite_window = finite_window::Declaration::read(&slot, object)?;
        exact(
            loaded_host,
            Kind::File,
            "host executable",
            &slot,
            &HOST_EXECUTABLE,
        )?;
        exact(
            configured_worker,
            Kind::File,
            "worker executable",
            &slot,
            &WORKER_EXECUTABLE,
        )?;
        exact(
            configured_static_root,
            Kind::Directory,
            "static root",
            &slot,
            &STATIC_ROOT,
        )?;
        exact(configured_kernel, Kind::File, "kernel", &slot, &KERNEL)?;

        Ok(Self {
            candidate: candidate.to_string(),
            installed_at_utc: installed_at_utc.to_string(),
            slot,
            declared_slot: declared_slot.to_string(),
            profile,
            antenna_profile,
            antenna_profile_explicit,
            enabled,
            default_changed,
            production_python_dependency,
            lens_declared,
            hfss_declared,
            finite_window,
        })
    }

    /// Installation facts only. Worker liveness, solve readiness, numerical
    /// qualification and delivery status are deliberately absent; a receipt cannot
    /// establish them.
    pub fn health(&self) -> Value {
        let antenna_profile_source = if self.antenna_profile_explicit {
            "explicit"
        } else {
            "legacy_default"
        };
        let activation = if self.enabled {
            "enabled"
        } else {
            "inactive_acceptance_testing_only"
        };
        json!({
            "installation_status": "installed",
            "receipt_schema": RECEIPT_SCHEMA,
            "candidate": self.candidate,
            "installed_at_utc": self.installed_at_utc,
            "slot": self.declared_slot,
            "profile": self.profile,
            "antenna_profile": self.antenna_profile,
            "antenna_profile_source": antenna_profile_source,
            "enabled": self.enabled,
            "activation": activation,
            "default_changed": self.default_changed,
            "production_python_dependency": self.production_python_dependency,
            "lens_declared": self.lens_declared,
            "hfss_declared": self.hfss_declared,
            "finite_window_declared": self.finite_window.is_some(),
            "scientific_qualification": "not_established_by_installation",
            "identity_scope": "installed receipt and exact loaded paths only; worker liveness, solve readiness, numerical scope and delivery status are separate evidence",
        })
    }

    pub fn candidate(&self) -> &str {
        &self.candidate
    }

    /// Canonical slot directory that contains the validated receipt and payload.
    pub fn slot(&self) -> &Path {
        &self.slot
    }

    pub fn profile(&self) -> &'static str {
        self.profile
    }

    pub fn antenna_profile(&self) -> &'static str {
        self.antenna_profile
    }

    /// False is legitimate: an inactive candidate may still undergo acceptance testing.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Additional explicit GPU modules used only by the local-mode worker.
    pub fn verify_mode_kernels(&self, local: &Path, hybrid: &Path) -> Result<()> {
        if self.antenna_profile != "general_pec_modes" {
            return Err("local kernels require the modes profile".into());
        }
        exact(
            local,
            Kind::File,
            "local kernel",
            &self.slot,
            &["kernels", "metaclaw_harp_local.ptx"],
        )?;
        exact(
            hybrid,
            Kind::File,
            "hybrid kernel",
            &self.slot,
            &["kernels", "metaclaw_harp_hybrid.ptx"],
        )
    }
    pub fn verify_hfss_worker(&self, worker: Option<&Path>) -> Result<()> {
        match (self.hfss_declared, worker) {
            (false, None) => Ok(()),
            (true, Some(path)) => exact(path, Kind::File, "HFSS worker", &self.slot, &HFSS_WORKER),
            _ => Err("installed HFSS declaration and actual configured worker differ".into()),
        }
    }
    pub fn verify_whole_device_profile(
        &self,
        config: Option<&crate::whole_device_service::Config>,
    ) -> Result<()> {
        match (&self.finite_window, config) {
            (None, None) => Ok(()),
            (Some(declaration), Some(config)) => declaration.verify(&self.slot, config),
            _ => Err("installed finite-window declaration and loaded profile differ".into()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Directory,
}

fn under(slot: &Path, relative: &[&str]) -> PathBuf {
    relative
        .iter()
        .fold(slot.to_path_buf(), |path, segment| path.join(segment))
}

/// `path` must be exactly the installed payload at `slot/relative`: an absolute
/// alias-free path whose canonical form equals the expected location.
fn exact(path: &Path, kind: Kind, role: &str, slot: &Path, relative: &[&str]) -> Result<()> {
    if verified(path, kind, role)? != under(slot, relative) {
        return Err(format!(
            "{role} is not the installed {}: {}",
            relative.join("/"),
            path.display()
        )
        .into());
    }
    Ok(())
}

/// Canonical form of an existing absolute path after checking the leaf and every
/// ancestor without following links: no symlink or reparse point anywhere, every
/// ancestor a directory, and the leaf of the expected kind.
fn verified(path: &Path, kind: Kind, role: &str) -> Result<PathBuf> {
    if !path.is_absolute()
        || path.file_name().is_none()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(format!(
            "{role} must be an absolute path without . or .. segments: {}",
            path.display()
        )
        .into());
    }
    for ancestor in path.ancestors() {
        let metadata = fs::symlink_metadata(ancestor).map_err(|e| {
            format!(
                "{role} is absent or unreadable at {}: {e}",
                ancestor.display()
            )
        })?;
        if reparse_point(&metadata) {
            return Err(format!(
                "{role} contains a link or reparse point at {}",
                ancestor.display()
            )
            .into());
        }
        let directory_expected = ancestor != path || kind == Kind::Directory;
        if directory_expected && !metadata.is_dir() {
            return Err(format!(
                "{role} component is not a directory: {}",
                ancestor.display()
            )
            .into());
        }
        if !directory_expected && !metadata.is_file() {
            return Err(format!("{role} is not a regular file: {}", ancestor.display()).into());
        }
    }
    fs::canonicalize(path)
        .map_err(|e| format!("{role} could not be resolved at {}: {e}", path.display()).into())
}

fn reparse_point(metadata: &fs::Metadata) -> bool {
    // Junctions and mount points are reparse points even when not reported as symlinks.
    #[cfg(windows)]
    let reparse = {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    };
    #[cfg(not(windows))]
    let reparse = false;
    reparse || metadata.file_type().is_symlink()
}

fn read_bounded(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_RECEIPT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_RECEIPT_BYTES {
        return Err(format!("receipt exceeds {MAX_RECEIPT_BYTES} bytes").into());
    }
    Ok(bytes)
}

fn field<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    object
        .get(key)
        .ok_or_else(|| format!("receipt field {key} is missing").into())
}

fn string<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a str> {
    field(object, key)?
        .as_str()
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("receipt field {key} must be a nonempty string").into())
}

fn boolean(object: &Map<String, Value>, key: &str) -> Result<bool> {
    field(object, key)?
        .as_bool()
        .ok_or_else(|| format!("receipt field {key} must be a boolean").into())
}

fn integer(object: &Map<String, Value>, key: &str) -> Result<i64> {
    field(object, key)?
        .as_i64()
        .ok_or_else(|| format!("receipt field {key} must be an integer").into())
}

/// The installer's rule: `harp-rust-` followed by ASCII letters, digits or hyphens.
fn safe_candidate(name: &str) -> bool {
    name.len() <= MAX_CANDIDATE_BYTES
        && name.strip_prefix("harp-rust-").is_some_and(|id| {
            !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

/// `YYYY-MM-DDTHH:MM:SS[.fffffff]Z` as .NET writes a UTC `DateTime` with format `o`.
/// Offsets, local times and bare timestamps are not explicit UTC.
fn explicit_utc_timestamp(value: &str) -> bool {
    if !value.is_ascii() || value.len() < 20 || value.len() > 30 {
        return false;
    }
    let Some(body) = value.strip_suffix('Z') else {
        return false;
    };
    let (clock, fraction) = match body.split_once('.') {
        Some((clock, fraction)) => (clock, Some(fraction)),
        None => (body, None),
    };
    if fraction
        .is_some_and(|f| f.is_empty() || f.len() > 9 || !f.bytes().all(|b| b.is_ascii_digit()))
    {
        return false;
    }
    let bytes = clock.as_bytes();
    if bytes.len() != 19
        || !bytes.iter().enumerate().all(|(i, b)| match i {
            4 | 7 => *b == b'-',
            10 => *b == b'T',
            13 | 16 => *b == b':',
            _ => b.is_ascii_digit(),
        })
    {
        return false;
    }
    let number = |range: std::ops::Range<usize>| clock[range].parse::<u32>().unwrap_or(u32::MAX);
    (1..=12).contains(&number(5..7))
        && (1..=31).contains(&number(8..10))
        && number(11..13) < 24
        && number(14..16) < 60
        && number(17..19) < 60
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_identifiers_follow_the_installer_rule() {
        assert!(safe_candidate("harp-rust-20261013-a"));
        let long = format!("harp-rust-{}", "a".repeat(200));
        for bad in [
            "harp-rust-",
            "harp-rust",
            "harp-rust-a b",
            "harp-rust-a/b",
            "harp-rust-a.b",
            "harp-rust-ä",
            "HARP-rust-a",
            "metaclaw-a",
            long.as_str(),
        ] {
            assert!(!safe_candidate(bad), "{bad}");
        }
    }

    #[test]
    fn timestamps_must_be_explicit_utc() {
        assert!(explicit_utc_timestamp("2026-10-12T19:04:11.1234567Z"));
        assert!(explicit_utc_timestamp("2026-10-12T19:04:11Z"));
        for bad in [
            "",
            "Z",
            "2026-10-12T19:04:11",
            "2026-10-12T19:04:11+00:00",
            "2026-10-12 19:04:11Z",
            "2026-10-12T19:04:11.Z",
            "2026-10-12T19:04:11.1234567890Z",
            "2026-10-12T24:00:00Z",
            "2026-00-12T19:04:11Z",
            "2026-10-32T19:04:11Z",
            "2026-10-12T19:60:11Z",
        ] {
            assert!(!explicit_utc_timestamp(bad), "{bad}");
        }
    }

    #[test]
    fn health_reports_installation_only() {
        let identity = InstalledIdentity {
            candidate: "harp-rust-fixture".into(),
            installed_at_utc: "2026-10-12T19:04:11Z".into(),
            slot: PathBuf::from("fixture"),
            declared_slot: "fixture".into(),
            profile: PROFILE,
            antenna_profile: "frozen_copper",
            antenna_profile_explicit: false,
            enabled: false,
            default_changed: false,
            production_python_dependency: false,
            lens_declared: false,
            hfss_declared: false,
            finite_window: None,
        };
        let health = identity.health();
        assert_eq!(health["installation_status"], "installed");
        assert_eq!(health["activation"], "inactive_acceptance_testing_only");
        assert_eq!(health["antenna_profile_source"], "legacy_default");
        assert_eq!(
            health["scientific_qualification"],
            "not_established_by_installation"
        );
        for key in [
            "worker_status",
            "ready_for_execution",
            "scientific_ready",
            "profile_accepting_requests",
            "service_status",
            "available",
            "sources",
            "preset_id",
            "remote_slot",
            "port",
        ] {
            assert!(
                health.get(key).is_none(),
                "{key} cannot come from a receipt"
            );
        }
    }
}
