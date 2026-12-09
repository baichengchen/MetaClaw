//! Installed identity from the installer's receipt and the exact configured paths.
//! Fixtures are disposable slots laid out like `install_private_studio.ps1` under
//! the repository `tmp/`; payload files are inert placeholders and nothing is
//! executed. Successful trees are removed; failed trees are preserved as evidence.
use metaclaw_runtime::installed_identity::{InstalledIdentity, MAX_RECEIPT_BYTES, RECEIPT_SCHEMA};
use metaclaw_runtime::studio_service::{PROFILE, SCENE_MODES_PROFILE, SCENE_PROFILE};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
/// Windows PowerShell 5.1 `Set-Content -Encoding utf8` prefixes the receipt with this.
const BOM: &[u8] = b"\xEF\xBB\xBF";

fn base() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/installed-identity-fixtures")
}

/// Plain absolute form as the installer writes it, without a verbatim prefix.
fn plain(path: &Path) -> String {
    let text = path.to_str().expect("fixture paths are Unicode");
    match text.strip_prefix(r"\\?\") {
        Some(stripped) if Path::new(stripped).is_absolute() => stripped.to_string(),
        _ => text.to_string(),
    }
}

struct Fixture {
    root: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let base = base();
        fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self {
            root: root.canonicalize().unwrap(),
        }
    }

    fn install(&self, candidate: &str, antenna_profile: Option<&str>) -> Slot {
        self.install_in(&self.root, candidate, antenna_profile)
    }

    /// Lay out a slot exactly as the installer does, with inert payload files.
    fn install_in(&self, parent: &Path, candidate: &str, antenna_profile: Option<&str>) -> Slot {
        let dir = parent.join(candidate);
        for sub in ["bin", "sessions", "kernels", "web", "profiles"] {
            fs::create_dir_all(dir.join(sub)).unwrap();
        }
        fs::write(
            dir.join("bin").join("metaclaw-studio-runtime.exe"),
            b"inert fixture host; never executed",
        )
        .unwrap();
        fs::write(
            dir.join("bin").join("metaclaw-remote.exe"),
            b"inert fixture transport; never executed",
        )
        .unwrap();
        fs::write(dir.join("web").join("index.html"), b"<!doctype html>").unwrap();
        fs::write(
            dir.join("kernels").join("metaclaw_harp_device.ptx"),
            b"// inert fixture kernel text",
        )
        .unwrap();
        fs::write(dir.join("profiles").join("README.txt"), b"fixture").unwrap();
        let slot = Slot {
            dir: PathBuf::from(plain(&dir)),
        };
        slot.write(&self.receipt(candidate, &slot, antenna_profile), false);
        slot
    }

    /// The installer's receipt shape. Historical sources point into a directory
    /// that is never created: they are provenance, not runtime inputs.
    fn receipt(&self, candidate: &str, slot: &Slot, antenna_profile: Option<&str>) -> Value {
        let profile = if antenna_profile == Some("general_pec_modes") {
            SCENE_MODES_PROFILE
        } else if antenna_profile == Some("general_pec_direct") {
            SCENE_PROFILE
        } else {
            PROFILE
        };
        let historical = self.root.join("historical-sources");
        let source = |name: &str| plain(&historical.join(name));
        let mut receipt = json!({
            "schema": RECEIPT_SCHEMA,
            "candidate": candidate,
            "installed_at_utc": "2026-10-12T19:04:11.1234567Z",
            "slot": slot.dir.to_str().unwrap(),
            "remote_slot": format!("/home/fixture/metaclaw_private_runtimes/{candidate}"),
            "preset_id": "0123456789abcdef0123456789abcdef",
            "port": 8518,
            "enabled": false,
            "default_changed": false,
            "profile": profile,
            "production_python_dependency": false,
            "acceptance": "pending native installed application gates",
            "sources": {
                "host": source("metaclaw-studio-runtime.exe"),
                "transport": source("metaclaw-remote.exe"),
                "web": source("web"),
                "profiles": source("profiles"),
                "kernel": source("metaclaw_harp_device.ptx"),
            },
            "previous_default": "C:/Fixture/MetaClaw/metaclaw.exe",
            "previous_default_port": 8505,
        });
        if let Some(name) = antenna_profile {
            receipt["antenna_profile"] = json!(name);
        }
        receipt
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let base = base().canonicalize().unwrap();
            assert!(self.root.canonicalize().unwrap().starts_with(base));
            fs::remove_dir_all(&self.root).unwrap();
        }
    }
}

struct Slot {
    dir: PathBuf,
}

impl Slot {
    fn manifest(&self) -> PathBuf {
        self.dir.join("INSTALL.json")
    }
    fn host(&self) -> PathBuf {
        self.dir.join("bin").join("metaclaw-studio-runtime.exe")
    }
    fn worker(&self) -> PathBuf {
        self.dir.join("bin").join("metaclaw-remote.exe")
    }
    fn web(&self) -> PathBuf {
        self.dir.join("web")
    }
    fn kernel(&self) -> PathBuf {
        self.dir.join("kernels").join("metaclaw_harp_device.ptx")
    }
    fn write(&self, receipt: &Value, bom: bool) {
        let mut bytes = if bom { BOM.to_vec() } else { Vec::new() };
        bytes.extend(serde_json::to_vec_pretty(receipt).unwrap());
        bytes.extend(b"\r\n");
        fs::write(self.manifest(), bytes).unwrap();
    }
    fn read(&self) -> Value {
        let bytes = fs::read(self.manifest()).unwrap();
        serde_json::from_slice(bytes.strip_prefix(BOM).unwrap_or(&bytes)).unwrap()
    }
    fn edit(&self, change: impl FnOnce(&mut Value)) {
        let mut receipt = self.read();
        change(&mut receipt);
        self.write(&receipt, false);
    }
    fn load(&self) -> Result<InstalledIdentity, String> {
        self.load_with(&self.host(), &self.worker(), &self.web(), &self.kernel())
    }
    fn load_with(
        &self,
        host: &Path,
        worker: &Path,
        web: &Path,
        kernel: &Path,
    ) -> Result<InstalledIdentity, String> {
        InstalledIdentity::load(&self.manifest(), host, worker, web, kernel)
            .map_err(|e| e.to_string())
    }
}

fn refused(result: Result<InstalledIdentity, String>, needle: &str) {
    match result {
        Ok(identity) => panic!(
            "expected refusal mentioning {needle:?}, got installed identity {}",
            identity.health()
        ),
        Err(message) => assert!(
            message.contains(needle),
            "refusal {message:?} should mention {needle:?}"
        ),
    }
}

fn refuse_edit(slot: &Slot, good: &Value, needle: &str, change: impl FnOnce(&mut Value)) {
    let mut receipt = good.clone();
    change(&mut receipt);
    slot.write(&receipt, false);
    refused(slot.load(), needle);
}

#[test]
fn legacy_frozen_copper_receipt_is_installed_without_worker_or_qualification_claims() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-legacy-20261012", None);
    let receipt = slot.read();
    slot.write(&receipt, true);
    let identity = slot.load().unwrap();
    let health = identity.health();
    assert_eq!(health["installation_status"], "installed");
    assert_eq!(health["receipt_schema"], RECEIPT_SCHEMA);
    assert_eq!(health["candidate"], "harp-rust-legacy-20261012");
    assert_eq!(health["installed_at_utc"], "2026-10-12T19:04:11.1234567Z");
    assert_eq!(health["slot"], slot.dir.to_str().unwrap());
    assert_eq!(health["profile"], PROFILE);
    assert_eq!(health["antenna_profile"], "frozen_copper");
    assert_eq!(health["antenna_profile_source"], "legacy_default");
    assert_eq!(health["enabled"], false);
    assert_eq!(health["activation"], "inactive_acceptance_testing_only");
    assert_eq!(health["default_changed"], false);
    assert_eq!(health["production_python_dependency"], false);
    assert_eq!(health["lens_declared"], false);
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
            "{key} cannot be claimed from a receipt"
        );
    }
    assert_eq!(identity.candidate(), "harp-rust-legacy-20261012");
    assert_eq!(identity.profile(), PROFILE);
    assert_eq!(identity.antenna_profile(), "frozen_copper");
    assert!(!identity.enabled());
    assert_eq!(identity.slot(), slot.dir.canonicalize().unwrap().as_path());
}

#[test]
fn general_pec_direct_receipt_corresponds_and_exposes_enabled_state() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-general-v1", Some("general_pec_direct"));
    slot.edit(|r| r["enabled"] = json!(true));
    let health = slot.load().unwrap().health();
    assert_eq!(health["installation_status"], "installed");
    assert_eq!(health["profile"], SCENE_PROFILE);
    assert_eq!(health["antenna_profile"], "general_pec_direct");
    assert_eq!(health["antenna_profile_source"], "explicit");
    assert_eq!(health["enabled"], true);
    assert_eq!(health["activation"], "enabled");
    assert_eq!(
        health["scientific_qualification"],
        "not_established_by_installation"
    );
}

#[test]
fn inactive_candidate_is_installed_and_reported_inactive() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-inactive", Some("frozen_copper"));
    let health = slot.load().unwrap().health();
    assert_eq!(health["installation_status"], "installed");
    assert_eq!(health["enabled"], false);
    assert_eq!(health["activation"], "inactive_acceptance_testing_only");
    assert_eq!(health["antenna_profile"], "frozen_copper");
    assert_eq!(health["antenna_profile_source"], "explicit");
    assert_eq!(health["profile"], PROFILE);
}

#[test]
fn wrong_executable_or_slot_is_refused() {
    let f = Fixture::new();
    let a = f.install("harp-rust-a", None);
    let b = f.install("harp-rust-b", None);
    assert!(a.load().is_ok());
    assert!(b.load().is_ok());
    refused(
        a.load_with(&a.worker(), &a.worker(), &a.web(), &a.kernel()),
        "host executable",
    );
    refused(
        a.load_with(&a.host(), &a.host(), &a.web(), &a.kernel()),
        "worker executable",
    );
    refused(
        a.load_with(&b.host(), &a.worker(), &a.web(), &a.kernel()),
        "host executable",
    );
    refused(
        a.load_with(&a.host(), &b.worker(), &a.web(), &a.kernel()),
        "worker executable",
    );
    refused(
        a.load_with(&a.host(), &a.worker(), &b.web(), &a.kernel()),
        "static root",
    );
    refused(
        a.load_with(&a.host(), &a.worker(), &a.web(), &b.kernel()),
        "kernel",
    );
    let other = a.dir.join("bin").join("other.exe");
    fs::copy(a.host(), &other).unwrap();
    refused(
        a.load_with(&other, &a.worker(), &a.web(), &a.kernel()),
        "host executable",
    );
    refused(
        a.load_with(&a.host(), &a.worker(), &a.dir, &a.kernel()),
        "static root",
    );
    refused(
        a.load_with(
            &a.host(),
            &a.worker(),
            &a.web().join("index.html"),
            &a.kernel(),
        ),
        "static root",
    );
    let dotted = a
        .web()
        .join("..")
        .join("bin")
        .join("metaclaw-studio-runtime.exe");
    refused(
        a.load_with(&dotted, &a.worker(), &a.web(), &a.kernel()),
        "..",
    );
    refused(
        InstalledIdentity::load(
            Path::new("INSTALL.json"),
            &a.host(),
            &a.worker(),
            &a.web(),
            &a.kernel(),
        )
        .map_err(|e| e.to_string()),
        "absolute",
    );
    fs::copy(a.manifest(), a.dir.join("RECEIPT.json")).unwrap();
    refused(
        InstalledIdentity::load(
            &a.dir.join("RECEIPT.json"),
            &a.host(),
            &a.worker(),
            &a.web(),
            &a.kernel(),
        )
        .map_err(|e| e.to_string()),
        "INSTALL.json",
    );
    let good = a.read();
    refuse_edit(&a, &good, "slot", |r| {
        r["slot"] = json!(b.dir.to_str().unwrap())
    });
    refuse_edit(&a, &good, "candidate", |r| {
        r["candidate"] = json!("harp-rust-b")
    });
    for bad in [
        "harp-rust-",
        "harp-rust-a b",
        "harp-rust-a/b",
        "harp_rust-a",
        "metaclaw-a",
        "harp-rust-ä",
        "HARP-RUST-a",
    ] {
        refuse_edit(&a, &good, "candidate", |r| r["candidate"] = json!(bad));
    }
    a.write(&good, false);
    assert!(a.load().is_ok());
    // A renamed slot directory with its stale receipt is not that candidate.
    let renamed = Slot {
        dir: PathBuf::from(plain(&f.root.join("harp-rust-renamed"))),
    };
    fs::rename(&a.dir, &renamed.dir).unwrap();
    refused(renamed.load(), "candidate");
    renamed.edit(|r| r["candidate"] = json!("harp-rust-renamed"));
    refused(renamed.load(), "declared slot");
}

#[test]
fn profile_and_antenna_profile_must_correspond() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-profiles", None);
    let good = slot.read();
    refuse_edit(&slot, &good, "profile", |r| {
        r["profile"] = json!(SCENE_PROFILE)
    });
    refuse_edit(&slot, &good, "profile", |r| {
        r["antenna_profile"] = json!("general_pec_direct");
    });
    refuse_edit(&slot, &good, "profile", |r| {
        r["antenna_profile"] = json!("frozen_copper");
        r["profile"] = json!("harp-rust-pec-scene-direct-v2");
    });
    refuse_edit(&slot, &good, "profile", |r| {
        r["profile"] = json!("harp-direct-surface-copper-60ghz-rust-private-v1");
    });
    refuse_edit(&slot, &good, "antenna_profile", |r| {
        r["antenna_profile"] = json!("free_space");
    });
    refuse_edit(&slot, &good, "antenna_profile", |r| {
        r["antenna_profile"] = json!(null)
    });
    refuse_edit(&slot, &good, "antenna_profile", |r| {
        r["antenna_profile"] = json!(1)
    });
    slot.edit(|r| {
        r["antenna_profile"] = json!("general_pec_direct");
        r["profile"] = json!(SCENE_PROFILE);
    });
    assert_eq!(
        slot.load().unwrap().health()["antenna_profile"],
        "general_pec_direct"
    );
    slot.edit(|r| {
        r.as_object_mut().unwrap().remove("antenna_profile");
        r["profile"] = json!(PROFILE);
    });
    assert_eq!(
        slot.load().unwrap().health()["antenna_profile"],
        "frozen_copper"
    );
}

#[test]
fn missing_payload_is_an_error_not_a_fallback() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-payload", None);
    assert!(slot.load().is_ok());

    fs::remove_file(slot.kernel()).unwrap();
    refused(slot.load(), "kernel");
    fs::write(slot.kernel(), b"// restored inert kernel text").unwrap();

    fs::remove_dir_all(slot.web()).unwrap();
    refused(slot.load(), "static root");
    fs::write(slot.web(), b"a file where the web directory belongs").unwrap();
    refused(slot.load(), "static root");
    fs::remove_file(slot.web()).unwrap();
    fs::create_dir(slot.web()).unwrap();

    fs::remove_file(slot.host()).unwrap();
    refused(slot.load(), "host executable");
    fs::create_dir(slot.host()).unwrap();
    refused(slot.load(), "host executable");
    fs::remove_dir(slot.host()).unwrap();
    fs::write(slot.host(), b"inert fixture host; never executed").unwrap();

    fs::remove_file(slot.worker()).unwrap();
    refused(slot.load(), "worker executable");
    fs::write(slot.worker(), b"inert fixture transport; never executed").unwrap();
    assert!(slot.load().is_ok());

    // A declared optional lens payload must also be present; its content is not read.
    slot.edit(|r| {
        r["lens"] = json!({
            "worker": "bin/metaclaw-lens-worker.exe",
            "binding": "bindings/lens.json",
            "family": "hemisphere_radome",
            "fidelity": "scalar_kirchhoff_slab",
            "full_wave_qualified": false,
            "acceptance": "pending installed application gates",
        });
    });
    refused(slot.load(), "lens worker");
    fs::write(
        slot.dir.join("bin").join("metaclaw-lens-worker.exe"),
        b"inert fixture lens worker; never executed",
    )
    .unwrap();
    refused(slot.load(), "lens binding");
    fs::create_dir(slot.dir.join("bindings")).unwrap();
    fs::write(
        slot.dir.join("bindings").join("lens.json"),
        b"not json: installed identity does not read the binding",
    )
    .unwrap();
    assert_eq!(slot.load().unwrap().health()["lens_declared"], true);
    let good = slot.read();
    refuse_edit(&slot, &good, "lens", |r| {
        r["lens"]["worker"] = json!("bin/other.exe")
    });
    refuse_edit(&slot, &good, "lens", |r| {
        r["lens"]["binding"] = json!("lens.json")
    });
    refuse_edit(&slot, &good, "full_wave_qualified", |r| {
        r["lens"]["full_wave_qualified"] = json!("false");
    });
    refuse_edit(&slot, &good, "lens", |r| {
        r["lens"] = json!("bin/metaclaw-lens-worker.exe")
    });

    fs::remove_file(slot.manifest()).unwrap();
    refused(slot.load(), "receipt");
}

#[test]
fn invalid_types_wrong_schema_and_oversize_receipts_are_refused() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-types", Some("frozen_copper"));
    let good = slot.read();
    refuse_edit(&slot, &good, "schema", |r| {
        r["schema"] = json!("metaclaw.private-rust-install/2");
    });
    refuse_edit(&slot, &good, "schema", |r| r["schema"] = json!(1));
    refuse_edit(&slot, &good, "schema", |r| {
        r.as_object_mut().unwrap().remove("schema");
    });
    refuse_edit(&slot, &good, "enabled", |r| r["enabled"] = json!("false"));
    refuse_edit(&slot, &good, "enabled", |r| r["enabled"] = json!(0));
    refuse_edit(&slot, &good, "default_changed", |r| {
        r.as_object_mut().unwrap().remove("default_changed");
    });
    refuse_edit(&slot, &good, "production_python_dependency", |r| {
        r["production_python_dependency"] = json!(0);
    });
    refuse_edit(&slot, &good, "port", |r| r["port"] = json!("8518"));
    refuse_edit(&slot, &good, "port", |r| r["port"] = json!(8505));
    refuse_edit(&slot, &good, "port", |r| r["port"] = json!(80));
    refuse_edit(&slot, &good, "port", |r| r["port"] = json!(65536));
    refuse_edit(&slot, &good, "port", |r| r["port"] = json!(8518.5));
    refuse_edit(&slot, &good, "installed_at_utc", |r| {
        r["installed_at_utc"] = json!("")
    });
    refuse_edit(&slot, &good, "installed_at_utc", |r| {
        r["installed_at_utc"] = json!("2026-10-12T19:04:11.1234567+00:00");
    });
    refuse_edit(&slot, &good, "installed_at_utc", |r| {
        r["installed_at_utc"] = json!("2026-10-12T19:04:11.1234567");
    });
    refuse_edit(&slot, &good, "installed_at_utc", |r| {
        r["installed_at_utc"] = json!("2026-13-12T19:04:11Z");
    });
    refuse_edit(&slot, &good, "installed_at_utc", |r| {
        r["installed_at_utc"] = json!(20261012);
    });
    refuse_edit(&slot, &good, "preset_id", |r| {
        r["preset_id"] = json!("ABCDEF0123456789ABCDEF0123456789");
    });
    refuse_edit(&slot, &good, "preset_id", |r| r["preset_id"] = json!("abc"));
    refuse_edit(&slot, &good, "remote_slot", |r| {
        r["remote_slot"] = json!("")
    });
    refuse_edit(&slot, &good, "remote_slot", |r| {
        r["remote_slot"] = json!("relative/slot")
    });
    refuse_edit(&slot, &good, "remote_slot", |r| {
        r["remote_slot"] = json!("/with space")
    });
    refuse_edit(&slot, &good, "acceptance", |r| {
        r["acceptance"] = json!(false)
    });
    refuse_edit(&slot, &good, "sources", |r| {
        r["sources"] = json!("C:/one/path")
    });
    refuse_edit(&slot, &good, "sources", |r| {
        r["sources"]["host"] = json!(["C:/a"])
    });
    refuse_edit(&slot, &good, "sources", |r| {
        r.as_object_mut().unwrap().remove("sources");
    });
    refuse_edit(&slot, &good, "slot", |r| r["slot"] = json!(42));
    refuse_edit(&slot, &good, "slot", |r| r["slot"] = json!("relative-slot"));
    refuse_edit(&slot, &good, "candidate", |r| {
        r["candidate"] = json!(["harp-rust-a"])
    });
    refuse_edit(&slot, &good, "previous_default", |r| {
        r["previous_default"] = json!(1)
    });
    refuse_edit(&slot, &good, "previous_default_port", |r| {
        r["previous_default_port"] = json!("8505");
    });

    fs::write(slot.manifest(), b"[]").unwrap();
    refused(slot.load(), "object");
    fs::write(slot.manifest(), b"{not json").unwrap();
    refused(slot.load(), "JSON");
    fs::write(slot.manifest(), b"").unwrap();
    refused(slot.load(), "JSON");

    // Unknown fields are tolerated; the read is bounded at exactly 64 KiB.
    let mut padded = good.clone();
    padded["padding"] = json!("");
    let unpadded_len = serde_json::to_vec(&padded).unwrap().len();
    padded["padding"] = json!("x".repeat(MAX_RECEIPT_BYTES - unpadded_len));
    let bytes = serde_json::to_vec(&padded).unwrap();
    assert_eq!(bytes.len(), MAX_RECEIPT_BYTES);
    fs::write(slot.manifest(), &bytes).unwrap();
    assert!(slot.load().is_ok());
    padded["padding"] = json!("x".repeat(MAX_RECEIPT_BYTES - unpadded_len + 1));
    fs::write(slot.manifest(), serde_json::to_vec(&padded).unwrap()).unwrap();
    refused(slot.load(), &MAX_RECEIPT_BYTES.to_string());

    slot.write(&good, false);
    assert!(slot.load().is_ok());
}

#[test]
fn historical_source_paths_are_provenance_only() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-provenance", None);
    assert!(!f.root.join("historical-sources").exists());
    assert!(slot.load().is_ok());
    // Entries naming a non-JSON file, a directory, or an absent drive change nothing.
    let decoy = f.root.join("decoy");
    fs::create_dir(&decoy).unwrap();
    fs::write(decoy.join("host.exe"), b"\xFF\xFE not json, never opened").unwrap();
    slot.edit(|r| {
        r["sources"]["host"] = json!(plain(&decoy.join("host.exe")));
        r["sources"]["web"] = json!(plain(&decoy));
        r["sources"]["kernel"] = json!("Z:/absent/metaclaw_harp_device.ptx");
        r["sources"]["lens_worker"] = json!("Z:/absent/metaclaw-lens-worker.exe");
    });
    let health = slot.load().unwrap().health();
    assert!(health.get("sources").is_none());
    assert_eq!(health["installation_status"], "installed");
    slot.edit(|r| r["sources"] = json!({}));
    assert!(slot.load().is_ok());
}

#[cfg(windows)]
fn junction(link: &Path, target: &Path) {
    let creation = std::process::Command::new("cmd.exe")
        .args(["/c", "mklink", "/J"])
        .arg(plain(link))
        .arg(plain(target))
        .output()
        .unwrap();
    assert!(
        creation.status.success(),
        "junction fixture creation failed: {creation:?}"
    );
}

#[cfg(windows)]
#[test]
fn windows_junctions_are_refused_as_receipt_payload_or_ancestor_without_following() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-junction", None);
    assert!(slot.load().is_ok());

    // An aliased slot resolves to the same directory but passes through a junction.
    let alias = f.root.join("alias");
    junction(&alias, &slot.dir);
    let aliased = Slot {
        dir: PathBuf::from(plain(&alias)),
    };
    refused(aliased.load(), "reparse");
    refused(
        slot.load_with(&aliased.host(), &slot.worker(), &slot.web(), &slot.kernel()),
        "reparse",
    );
    refused(
        slot.load_with(&slot.host(), &aliased.worker(), &slot.web(), &slot.kernel()),
        "reparse",
    );
    refused(
        slot.load_with(&slot.host(), &slot.worker(), &aliased.web(), &slot.kernel()),
        "reparse",
    );
    refused(
        slot.load_with(&slot.host(), &slot.worker(), &slot.web(), &aliased.kernel()),
        "reparse",
    );

    // A junction two levels above the receipt is still an ancestor.
    let nest = f.root.join("nest");
    fs::create_dir(&nest).unwrap();
    let nested = f.install_in(&nest, "harp-rust-nested", None);
    assert!(nested.load().is_ok());
    let parent_alias = f.root.join("parent-alias");
    junction(&parent_alias, &nest);
    let via_parent = Slot {
        dir: PathBuf::from(plain(&parent_alias.join("harp-rust-nested"))),
    };
    refused(via_parent.load(), "reparse");

    // Payload replaced by a junction to an outside copy is refused and left untouched.
    let outside = f.root.join("outside-web");
    fs::rename(slot.web(), &outside).unwrap();
    junction(&slot.web(), &outside);
    refused(slot.load(), "reparse");
    fs::remove_dir(slot.web()).unwrap();
    assert!(
        outside.join("index.html").is_file(),
        "junction target must be untouched"
    );
    fs::rename(&outside, slot.web()).unwrap();

    // Provenance entries are never resolved, so a junction path there is irrelevant.
    slot.edit(|r| r["sources"]["web"] = json!(plain(&alias.join("web"))));
    assert!(slot.load().is_ok());

    fs::remove_dir(&alias).unwrap();
    fs::remove_dir(&parent_alias).unwrap();
    assert!(slot.load().is_ok());
    assert!(nested.load().is_ok());
}

#[test]
fn modes_and_hfss_require_exact_installed_dependencies() {
    let f = Fixture::new();
    let slot = f.install("harp-rust-modes-test", Some("general_pec_modes"));
    let local = slot.dir.join("kernels/metaclaw_harp_local.ptx");
    let hybrid = slot.dir.join("kernels/metaclaw_harp_hybrid.ptx");
    let identity = slot.load().unwrap();
    assert_eq!(identity.profile(), SCENE_MODES_PROFILE);
    assert!(identity.verify_mode_kernels(&local, &hybrid).is_err());
    fs::write(&local, b"local").unwrap();
    fs::write(&hybrid, b"hybrid").unwrap();
    identity.verify_mode_kernels(&local, &hybrid).unwrap();
    assert!(identity.verify_mode_kernels(&hybrid, &local).is_err());
    let worker = slot.dir.join("bin/metaclaw-hfss.exe");
    assert!(identity.verify_hfss_worker(Some(&worker)).is_err());
    let mut receipt = slot.read();
    receipt["hfss"] = json!({"worker":"bin/metaclaw-hfss.exe","binding":"bindings/hfss.json","allow_native_prepare":false,"analyze_authorized":false});
    slot.write(&receipt, false);
    assert!(slot.load().is_err());
    fs::write(&worker, b"inert").unwrap();
    fs::create_dir(slot.dir.join("bindings")).unwrap();
    fs::write(slot.dir.join("bindings/hfss.json"), b"{}").unwrap();
    let identity = slot.load().unwrap();
    identity.verify_hfss_worker(Some(&worker)).unwrap();
    assert!(identity.verify_hfss_worker(None).is_err());
    receipt["hfss"]["analyze_authorized"] = json!(true);
    slot.write(&receipt, false);
    assert!(slot.load().is_err());
}
