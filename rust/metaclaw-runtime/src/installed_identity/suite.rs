//! Additive suite installation contract; historical private receipts are unchanged.
use super::{Kind, Result, exact, explicit_utc_timestamp, verified};
use crate::suite_service::profiles::{Config, Profile, Profiles};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

pub const SCHEMA: &str = "metaclaw.suite-install/1";
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub schema: String,
    pub product: String,
    pub version: String,
    pub installed_at_utc: String,
    pub slot: PathBuf,
    pub enabled: bool,
    pub profiles: Vec<Profile>,
    pub allow_local: bool,
    pub allow_remote: bool,
    /// Exact package-relative files. No source paths or credentials are accepted.
    pub payload: Vec<String>,
}
pub struct SuiteIdentity {
    manifest: Manifest,
    slot: PathBuf,
}
impl SuiteIdentity {
    pub fn load(manifest_path: &Path, host: &Path, static_root: &Path) -> Result<Self> {
        if manifest_path.file_name().and_then(|s| s.to_str()) != Some("SUITE_INSTALL.json") {
            return Err("Suite receipt filename differs".into());
        }
        let path = verified(manifest_path, Kind::File, "suite receipt")?;
        let slot = path.parent().ok_or("Suite slot absent")?.to_path_buf();
        let mut bytes = Vec::new();
        File::open(path)?.take(65537).read_to_end(&mut bytes)?;
        if bytes.len() > 65536 {
            return Err("Suite receipt exceeds bound".into());
        }
        let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
        let manifest: Manifest = serde_json::from_slice(bytes)?;
        if manifest.schema != SCHEMA
            || manifest.product != "MetaClaw"
            || !label(&manifest.version, 80)
            || !explicit_utc_timestamp(&manifest.installed_at_utc)
            || verified(&manifest.slot, Kind::Directory, "declared suite slot")? != slot
            || manifest.payload.len() > 4096
            || manifest.profiles.len() > 3
            || manifest.profiles.iter().collect::<BTreeSet<_>>().len() != manifest.profiles.len()
        {
            return Err("Suite installation declaration differs".into());
        }
        let mut files = BTreeSet::new();
        for file in &manifest.payload {
            if !relative(file) || !files.insert(file.as_str()) {
                return Err("Invalid or repeated suite payload path".into());
            }
            verified(&slot.join(file), Kind::File, "declared suite payload")?;
        }
        let original_export = files.contains("web/STATIC_EXPORT.json");
        let required: &[&str] = if original_export {
            &[
                "bin/metaclaw-studio-runtime.exe",
                "web/index.html",
                "web/STATIC_EXPORT.json",
            ]
        } else {
            &[
                "bin/metaclaw-studio-runtime.exe",
                "web/index.html",
                "web/bootstrap.js",
                "web/studio.css",
                "web/pkg/metaclaw_studio.js",
                "web/pkg/metaclaw_studio_bg.wasm",
            ]
        };
        for file in required {
            if !files.contains(file) {
                return Err(format!("Required suite payload missing: {file}").into());
            }
        }
        // The packaged Python adapter invokes its Rust solver as a sibling
        // worker. It has no separate executable setting in the service config.
        if files.contains("bindings/suite-services.json") {
            let mut bindings = Vec::new();
            File::open(slot.join("bindings/suite-services.json"))?
                .take(65537)
                .read_to_end(&mut bindings)?;
            if bindings.len() > 65536 {
                return Err("Suite service bindings exceed bound".into());
            }
            let bindings = bindings.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bindings);
            let bindings: Value = serde_json::from_slice(bindings)?;
            if bindings
                .pointer("/designer_profile/filter_designer")
                .is_some_and(|config| !config.is_null())
                && !files.contains("bin/metaclaw-two-port-worker.exe")
            {
                return Err("Filter Designer Rust worker payload undeclared".into());
            }
            // A bound unit-cell solver needs its worker and kernel in the payload.
            if bindings
                .get("unit_cell_harp_profile")
                .is_some_and(|config| !config.is_null())
            {
                for file in [
                    crate::unit_cell_harp::WORKER_FILE,
                    crate::unit_cell_harp::KERNEL_FILE,
                ] {
                    if !files.contains(file) {
                        return Err(format!("Unit-cell worker payload undeclared: {file}").into());
                    }
                }
            }
        }
        // Historical packages may omit this page. A package that declares it
        // must also declare its complete local closure; no source-tree fallback.
        if files.contains("web/3d.html") {
            for asset in crate::studio_service::original_unit_cell::assets() {
                if !files.contains(format!("web/{asset}").as_str()) {
                    return Err(format!("Unit Cell payload undeclared: web/{asset}").into());
                }
            }
        }
        exact(
            host,
            Kind::File,
            "suite host",
            &slot,
            &["bin", "metaclaw-studio-runtime.exe"],
        )?;
        exact(
            static_root,
            Kind::Directory,
            "suite frontend",
            &slot,
            &["web"],
        )?;
        if original_export {
            let export = crate::studio_service::static_export::Export::load(static_root)?
                .ok_or("Declared static export is absent")?;
            let actual: BTreeSet<_> = export.files().map(|name| format!("web/{name}")).collect();
            let declared: BTreeSet<_> = files
                .iter()
                .filter(|name| name.starts_with("web/") && **name != "web/STATIC_EXPORT.json")
                .map(|name| (*name).to_owned())
                .collect();
            if actual != declared {
                return Err("Static export and installed web roster differ".into());
            }
        }
        // Validate all declared numerical files without loading CUDA or a worker.
        for profile in &manifest.profiles {
            let mut expected = vec!["kernels/metaclaw_harp_device.ptx"];
            if manifest.allow_remote {
                expected.push("bin/metaclaw-remote.exe");
            }
            if manifest.allow_local {
                expected.push(if *profile == Profile::FrozenCopper {
                    "bin/metaclaw-harp-worker.exe"
                } else {
                    "bin/metaclaw-scene-worker.exe"
                });
                if *profile != Profile::FrozenCopper {
                    expected.push("bin/metaclaw-harp-generic-worker.exe");
                }
            }
            if *profile == Profile::GeneralPecModes {
                expected.extend([
                    "kernels/metaclaw_harp_local.ptx",
                    "kernels/metaclaw_harp_hybrid.ptx",
                ]);
            }
            for file in expected {
                if !files.contains(file) {
                    return Err(format!("Numerical profile payload undeclared: {file}").into());
                }
            }
            if *profile == Profile::FrozenCopper {
                for id in ["D0", "C01", "C07", "C03", "C12", "C18"] {
                    if !files.contains(format!("profiles/{id}.json").as_str()) {
                        return Err("Frozen model payload undeclared".into());
                    }
                }
            }
        }
        Ok(Self { manifest, slot })
    }
    pub fn verify_profiles(&self, config: &Config) -> Result<()> {
        if verified(&config.payload_root, Kind::Directory, "profile payload")? != self.slot
            || config.profiles != self.manifest.profiles
            || config.allow_local != self.manifest.allow_local
            || config.allow_remote != self.manifest.allow_remote
        {
            return Err("Loaded profile policy differs from installed suite".into());
        }
        Profiles::open(config.clone())
            .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
        Ok(())
    }
    /// Optional service workers are admitted only when both payload and actual
    /// configured executable point to the same declared file under this slot.
    pub fn verify_file(&self, configured: &Path, relative_path: &str) -> Result<()> {
        if !relative(relative_path) || !self.manifest.payload.iter().any(|v| v == relative_path) {
            return Err("Service file is not declared installed payload".into());
        }
        exact(
            configured,
            Kind::File,
            "suite service file",
            &self.slot,
            &relative_path.split('/').collect::<Vec<_>>(),
        )
    }
    pub fn verify_learning(
        &self,
        config: &crate::suite_service::learning_tools::Config,
    ) -> Result<()> {
        self.verify_file(
            &config.resource_root.join("catalog.json"),
            "learning/catalog.json",
        )
    }
    pub fn verify_amplifier(&self, config: &crate::amplifier_service::Config) -> Result<()> {
        self.verify_file(
            &config.worker_executable,
            "bin/metaclaw-amplifier-worker.exe",
        )
    }
    pub fn verify_flexible(&self, config: &crate::flexible_service::Config) -> Result<()> {
        if config.source_binding["schema"] != "metaclaw.flexible.installed-source/1"
            || config.source_binding["package_id"] != self.manifest.version
            || config.source_binding["python_fallback"] != false
        {
            return Err("Flexible source binding differs from installed suite identity".into());
        }
        self.verify_file(
            &config.worker_executable,
            "bin/metaclaw-flexible-worker.exe",
        )
    }
    /// Bind executable and immutable family entry files. The existing family
    /// reader separately validates numerical data, intrinsic provenance and caps.
    pub fn verify_whole_device(&self, config: &crate::whole_device_service::Config) -> Result<()> {
        self.verify_file(&config.worker, "bin/metaclaw-whole-device-worker.exe")?;
        if let Some(path) = &config.finite_window_worker {
            let name = path
                .file_name()
                .and_then(|v| v.to_str())
                .ok_or("Finite-window worker filename")?;
            if ![
                "metaclaw-finite-window-worker.exe",
                "metaclaw-finite-window-native-worker.exe",
            ]
            .contains(&name)
            {
                return Err("Unknown installed finite-window worker".into());
            }
            self.verify_file(path, &format!("bin/{name}"))?;
        }
        if let Some(path) = &config.finite_window_family_worker {
            self.verify_file(path, "bin/metaclaw-finite-window-family-worker.exe")?;
        }
        if let Some(cuda) = &config.finite_window_family_cuda {
            self.verify_file(&cuda.worker, "bin/metaclaw-finite-window-cuda-worker.exe")?;
            self.verify_owned_resource(&cuda.ptx_path, "whole-device")?;
        }
        for path in config.families.values() {
            self.verify_owned_resource(path, "whole-device")?;
            let value = metaclaw_harp::whole_device::worker::read_configuration(path)?;
            for key in ["model_path", "bundle_path"] {
                if let Some(value) = value.get(key) {
                    let path = Path::new(
                        value
                            .as_str()
                            .ok_or("Family resource path must be a string")?,
                    );
                    self.verify_owned_resource(path, "whole-device")?;
                }
            }
        }
        Ok(())
    }
    /// Saved local family data are explicitly selected by the user and validated
    /// by the original readers. Only executable/PTX inputs come from the package.
    pub fn verify_prepared_families(
        &self,
        config: &crate::suite_service::prepared_families::Config,
    ) -> Result<()> {
        self.verify_file(&config.worker, "bin/metaclaw-whole-device-worker.exe")?;
        for (path, relative) in [
            (
                &config.finite_window_worker,
                "bin/metaclaw-finite-window-worker.exe",
            ),
            (
                &config.finite_window_native_worker,
                "bin/metaclaw-finite-window-native-worker.exe",
            ),
            (
                &config.finite_window_family_worker,
                "bin/metaclaw-finite-window-family-worker.exe",
            ),
        ] {
            if let Some(path) = path {
                self.verify_file(path, relative)?;
            }
        }
        if let Some(cuda) = &config.finite_window_family_cuda {
            self.verify_file(&cuda.worker, "bin/metaclaw-finite-window-cuda-worker.exe")?;
            self.verify_owned_resource(&cuda.ptx_path, "whole-device")?;
        }
        Ok(())
    }
    fn verify_owned_resource(&self, path: &Path, root: &str) -> Result<()> {
        let actual = verified(path, Kind::File, "suite family resource")?;
        let relative = actual
            .strip_prefix(&self.slot)
            .map_err(|_| "Family resource is outside suite")?;
        let name = relative
            .components()
            .map(|c| {
                c.as_os_str()
                    .to_str()
                    .ok_or("Family resource path encoding")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?
            .join("/");
        if !name.starts_with(&format!("{root}/")) {
            return Err("Family resource has another package owner".into());
        }
        self.verify_file(path, &name)
    }
    pub fn health(&self) -> Value {
        json!({"installation_status":"installed","receipt_schema":SCHEMA,"product":"MetaClaw","candidate":self.manifest.version,"version":self.manifest.version,"installed_at_utc":self.manifest.installed_at_utc,"enabled":self.manifest.enabled,"activation":if self.manifest.enabled{"enabled"}else{"inactive_acceptance_testing_only"},"profiles":self.manifest.profiles,"identity_scope":"Exact loaded host/frontend paths and declared installed payload. Availability and numerical qualification require their separate evidence."})
    }
}
fn label(s: &str, n: usize) -> bool {
    !s.is_empty() && s.len() <= n && s.trim() == s && !s.chars().any(char::is_control)
}
fn relative(s: &str) -> bool {
    s.len() <= 512
        && !s.starts_with('/')
        && s.split('/').all(|v| {
            !v.is_empty()
                && v != "."
                && v != ".."
                && v.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn original_static_export_installation_requires_its_exact_roster() {
        let mut f = Fixture::new();
        f.manifest
            .payload
            .retain(|name| !name.starts_with("web/") || name == "web/index.html");
        f.manifest.payload.push("web/STATIC_EXPORT.json".into());
        let manifest = serde_json::json!({"schema":"metaclaw.static-export/1","files":["index.html"],"routes":{"/":"index.html"}});
        fs::write(
            f.slot.join("web/STATIC_EXPORT.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        assert!(f.load().is_ok());
        f.manifest.payload.push("web/3d.html".into());
        fs::write(
            f.slot.join("web/3d.html"),
            "<html>original Unit Cell</html>",
        )
        .unwrap();
        assert!(f.load().is_err());
        f.manifest.payload.pop();
        let bad = serde_json::json!({"schema":"metaclaw.static-export/1","files":["index.html","private.json"],"routes":{"/":"index.html"}});
        fs::write(
            f.slot.join("web/STATIC_EXPORT.json"),
            serde_json::to_vec(&bad).unwrap(),
        )
        .unwrap();
        assert!(f.load().is_err());
    }
    struct Fixture {
        root: PathBuf,
        slot: PathBuf,
        manifest: Manifest,
    }
    impl Fixture {
        fn new() -> Self {
            let base = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp")
                .join(format!(
                    "suite-install-{}",
                    metaclaw_remote::preset::store::identifier().unwrap()
                ));
            std::fs::create_dir_all(base.join("slot")).unwrap();
            let root = std::fs::canonicalize(base).unwrap();
            let slot = root.join("slot");
            let payload = [
                "bin/metaclaw-studio-runtime.exe",
                "web/index.html",
                "web/bootstrap.js",
                "web/studio.css",
                "web/pkg/metaclaw_studio.js",
                "web/pkg/metaclaw_studio_bg.wasm",
            ]
            .map(str::to_owned)
            .to_vec();
            for p in &payload {
                let path = slot.join(p);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"inert fixture").unwrap();
            }
            let manifest = Manifest {
                schema: SCHEMA.into(),
                product: "MetaClaw".into(),
                version: "fixture-01".into(),
                installed_at_utc: "2026-10-14T00:00:00.000Z".into(),
                slot: slot.clone(),
                enabled: false,
                profiles: vec![],
                allow_local: false,
                allow_remote: false,
                payload,
            };
            Self {
                root,
                slot,
                manifest,
            }
        }
        fn load(&self) -> Result<SuiteIdentity> {
            std::fs::write(
                self.slot.join("SUITE_INSTALL.json"),
                serde_json::to_vec(&self.manifest).unwrap(),
            )
            .unwrap();
            SuiteIdentity::load(
                &self.slot.join("SUITE_INSTALL.json"),
                &self.slot.join("bin/metaclaw-studio-runtime.exe"),
                &self.slot.join("web"),
            )
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.root).unwrap();
        }
    }
    #[test]
    fn local_general_profiles_require_the_generic_rust_worker() {
        let mut f = Fixture::new();
        f.manifest.profiles.push(Profile::GeneralPecDirect);
        f.manifest.allow_local = true;
        for name in [
            "kernels/metaclaw_harp_device.ptx",
            "bin/metaclaw-scene-worker.exe",
        ] {
            let path = f.slot.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"inert fixture").unwrap();
            f.manifest.payload.push(name.into());
        }
        assert!(
            f.load()
                .err()
                .unwrap()
                .to_string()
                .contains("metaclaw-harp-generic-worker.exe")
        );
        let name = "bin/metaclaw-harp-generic-worker.exe";
        fs::write(f.slot.join(name), b"inert fixture").unwrap();
        // A file on disk alone is insufficient: it must be declared payload.
        assert!(f.load().is_err());
        f.manifest.payload.push(name.into());
        f.load().unwrap();
        fs::remove_file(f.slot.join(name)).unwrap();
        assert!(f.load().is_err());
    }
    #[test]
    fn filter_designer_requires_its_declared_two_port_rust_worker() {
        let mut f = Fixture::new();
        let bindings = "bindings/suite-services.json";
        fs::create_dir(f.slot.join("bindings")).unwrap();
        fs::write(
            f.slot.join(bindings),
            serde_json::to_vec(&json!({"designer_profile":{"filter_designer":{}}})).unwrap(),
        )
        .unwrap();
        f.manifest.payload.push(bindings.into());
        assert!(
            f.load()
                .err()
                .unwrap()
                .to_string()
                .contains("Filter Designer Rust worker payload undeclared")
        );
        let worker = "bin/metaclaw-two-port-worker.exe";
        fs::write(f.slot.join(worker), b"inert fixture").unwrap();
        assert!(f.load().is_err());
        f.manifest.payload.push(worker.into());
        f.load().unwrap();
        let mut bom_bindings = b"\xef\xbb\xbf".to_vec();
        bom_bindings.extend(
            serde_json::to_vec(&json!({"designer_profile":{"filter_designer":{}}})).unwrap(),
        );
        fs::write(f.slot.join(bindings), bom_bindings).unwrap();
        f.load().unwrap();
        f.manifest.payload.retain(|name| name != worker);
        fs::write(
            f.slot.join(bindings),
            serde_json::to_vec(&json!({"designer_profile":{"filter_designer":null}})).unwrap(),
        )
        .unwrap();
        f.load().unwrap();
        fs::write(f.slot.join(bindings), vec![b' '; 65537]).unwrap();
        assert!(
            f.load()
                .err()
                .unwrap()
                .to_string()
                .contains("bindings exceed bound")
        );
    }
    #[test]
    fn dashboard_only_package_needs_no_gpu_worker_and_does_not_claim_one() {
        let f = Fixture::new();
        let i = f.load().unwrap();
        let h = i.health();
        assert_eq!(h["installation_status"], "installed");
        assert!(h.get("worker_started").is_none());
        assert!(
            i.verify_file(
                &f.root.join("foreign.exe"),
                "bin/metaclaw-studio-runtime.exe"
            )
            .is_err()
        );
    }
    #[test]
    fn flexible_installed_worker_and_source_identity_are_exact() {
        let mut f = Fixture::new();
        let name = "bin/metaclaw-flexible-worker.exe";
        std::fs::write(f.slot.join(name), b"inert fixture; never executed").unwrap();
        f.manifest.payload.push(name.into());
        let i = f.load().unwrap();
        let mut c = crate::flexible_service::Config {
            root: f.root.join("data"),
            worker_executable: f.slot.join(name),
            source_binding: json!({"schema":"metaclaw.flexible.installed-source/1","package_id":"fixture-01","python_fallback":false}),
            browser_origin: None,
            memory_limit_bytes: 512 << 20,
            printed_memory_limit_bytes: None,
            max_seconds: 600,
        };
        i.verify_flexible(&c).unwrap();
        c.source_binding["package_id"] = json!("foreign");
        assert!(i.verify_flexible(&c).is_err());
        c.source_binding["package_id"] = json!("fixture-01");
        c.worker_executable = f.root.join("foreign.exe");
        std::fs::write(&c.worker_executable, b"inert").unwrap();
        assert!(i.verify_flexible(&c).is_err());
    }
    #[test]
    fn paths_and_profile_roster_fail_closed() {
        let mut f = Fixture::new();
        f.manifest.profiles.push(Profile::GeneralPecModes);
        assert!(f.load().is_err());
        f.manifest.profiles.clear();
        f.manifest.payload.push("../escape".into());
        assert!(f.load().is_err());
        f.manifest.payload.pop();
        f.manifest.payload.push("web/index.html".into());
        assert!(f.load().is_err());
    }
    #[test]
    fn wrong_loaded_host_and_missing_frontend_refuse() {
        let f = Fixture::new();
        f.load().unwrap();
        std::fs::write(f.root.join("foreign.exe"), b"inert").unwrap();
        assert!(
            SuiteIdentity::load(
                &f.slot.join("SUITE_INSTALL.json"),
                &f.root.join("foreign.exe"),
                &f.slot.join("web")
            )
            .is_err()
        );
        std::fs::remove_file(f.slot.join("web/pkg/metaclaw_studio_bg.wasm")).unwrap();
        assert!(f.load().is_err());
    }
    #[test]
    fn learning_resource_is_bound_to_its_declared_installed_file() {
        let mut f = Fixture::new();
        std::fs::create_dir(f.slot.join("learning")).unwrap();
        std::fs::write(f.slot.join("learning/catalog.json"), b"{}").unwrap();
        f.manifest.payload.push("learning/catalog.json".into());
        let identity = f.load().unwrap();
        let mut config = crate::suite_service::learning_tools::Config {
            resource_root: f.slot.join("learning"),
            paper_root: None,
        };
        identity.verify_learning(&config).unwrap();
        config.resource_root = f.root.clone();
        assert!(identity.verify_learning(&config).is_err());
    }
    #[test]
    fn optional_numerical_workers_and_resources_cannot_escape_package_owner() {
        let mut f = Fixture::new();
        for name in [
            "bin/metaclaw-whole-device-worker.exe",
            "whole-device/config.json",
            "whole-device/model.npz",
            "whole-device/bundle.json",
        ] {
            std::fs::create_dir_all(f.slot.join(name).parent().unwrap()).unwrap();
            std::fs::write(f.slot.join(name), b"inert").unwrap();
            f.manifest.payload.push(name.into());
        }
        let config_path = f.slot.join("whole-device/config.json");
        let mut input = json!({"model_path":f.slot.join("whole-device/model.npz"),"bundle_path":f.slot.join("whole-device/bundle.json")});
        std::fs::write(&config_path, serde_json::to_vec(&input).unwrap()).unwrap();
        let mut config = crate::whole_device_service::Config {
            root: f.root.join("journal"),
            worker: f.slot.join("bin/metaclaw-whole-device-worker.exe"),
            finite_window_worker: None,
            finite_window_family_worker: None,
            finite_window_family_cuda: None,
            families: std::collections::BTreeMap::from([("fixture".into(), config_path.clone())]),
            browser_origin: None,
        };
        let identity = f.load().unwrap();
        identity.verify_whole_device(&config).unwrap();
        std::fs::write(f.root.join("model.npz"), b"foreign").unwrap();
        input["model_path"] = json!(f.root.join("model.npz"));
        std::fs::write(&config_path, serde_json::to_vec(&input).unwrap()).unwrap();
        assert!(identity.verify_whole_device(&config).is_err());
        config.families.clear();
        config.worker = f.slot.join("web/index.html");
        assert!(identity.verify_whole_device(&config).is_err());
    }
    #[test]
    fn bound_unit_cell_solver_requires_its_worker_and_kernel_and_verifies_them() {
        let mut f = Fixture::new();
        let bindings = "bindings/suite-services.json";
        fs::create_dir(f.slot.join("bindings")).unwrap();
        fs::write(f.slot.join(bindings), br#"{"unit_cell_harp_profile":{}}"#).unwrap();
        f.manifest.payload.push(bindings.into());
        assert!(f.load().err().unwrap().to_string().contains("Unit-cell worker payload undeclared"));
        for name in [crate::unit_cell_harp::WORKER_FILE, crate::unit_cell_harp::KERNEL_FILE] {
            let path = f.slot.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"inert fixture").unwrap();
            f.manifest.payload.push(name.into());
        }
        let identity = f.load().unwrap();
        identity
            .verify_file(&f.slot.join(crate::unit_cell_harp::WORKER_FILE), crate::unit_cell_harp::WORKER_FILE)
            .unwrap();
        identity
            .verify_file(&f.slot.join(crate::unit_cell_harp::KERNEL_FILE), crate::unit_cell_harp::KERNEL_FILE)
            .unwrap();
        fs::write(f.root.join("foreign.exe"), b"inert").unwrap();
        assert!(identity.verify_file(&f.root.join("foreign.exe"), crate::unit_cell_harp::WORKER_FILE).is_err());
        // An older package without the binding or the worker still loads.
        fs::write(f.slot.join(bindings), b"{}").unwrap();
        f.manifest.payload.retain(|name| name != crate::unit_cell_harp::WORKER_FILE);
        f.load().unwrap();
    }
}
