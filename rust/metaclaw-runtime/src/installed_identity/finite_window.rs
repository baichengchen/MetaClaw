//! The optional local FP64 family must load entirely from its installed slot.
use super::{Kind, Result, exact, integer, string, under, verified};
use crate::whole_device_service::Config;
use serde_json::{Map, Value};
use std::path::{Component, Path};

const WORKER: &[&str] = &["bin", "metaclaw-finite-window-cuda-worker.exe"];
const PTX: &[&str] = &["kernels", "metaclaw_harp_f64.ptx"];
const CONFIG: &[&str] = &["families", "finite-window", "CONFIG.json"];
const MODEL: &[&str] = &["families", "finite-window", "model.npz"];
const BUNDLE: &[&str] = &["families", "finite-window", "bundle.json"];
const BINDING: &[&str] = &["bindings", "finite-window.json"];
const JOURNAL: &[&str] = &["reduced", "finite-window"];

#[derive(Debug, Clone)]
pub(super) struct Declaration {
    ordinal: u32,
    cap: usize,
    reserve: usize,
}
impl Declaration {
    pub(super) fn read(slot: &Path, object: &Map<String, Value>) -> Result<Option<Self>> {
        let Some(value) = object.get("finite_window") else {
            return Ok(None);
        };
        let v = value
            .as_object()
            .ok_or("finite-window declaration object")?;
        for (key, relative) in [
            ("worker", WORKER),
            ("ptx", PTX),
            ("config", CONFIG),
            ("binding", BINDING),
            ("root", JOURNAL),
        ] {
            if string(v, key)? != relative.join("/") {
                return Err("installed finite-window path declaration".into());
            }
        }
        if string(v, "worker_profile")? != "finite_window_family_cuda" {
            return Err("installed finite-window profile".into());
        }
        let ordinal = integer(v, "device_ordinal")?;
        let cap = integer(v, "allocation_cap_bytes")?;
        let reserve = integer(v, "reserve_device_bytes")?;
        if !(0..=i32::MAX as i64).contains(&ordinal)
            || !(1 << 20..=2i64 << 30).contains(&cap)
            || !(64 << 20..=16i64 << 30).contains(&reserve)
        {
            return Err("installed finite-window resource caps".into());
        }
        for (role, relative) in [
            ("finite-window worker", WORKER),
            ("finite-window PTX", PTX),
            ("finite-window config", CONFIG),
            ("finite-window model", MODEL),
            ("finite-window bundle", BUNDLE),
            ("finite-window binding", BINDING),
        ] {
            exact(&under(slot, relative), Kind::File, role, slot, relative)?;
        }
        Ok(Some(Self {
            ordinal: ordinal as u32,
            cap: cap as usize,
            reserve: reserve as usize,
        }))
    }
    pub(super) fn verify(&self, slot: &Path, config: &Config) -> Result<()> {
        if config.finite_window_worker.is_some()
            || config.finite_window_family_worker.is_some()
            || config.families.len() != 1
        {
            return Err(
                "installed finite-window profile contains undeclared workers/families".into(),
            );
        }
        let cuda = config
            .finite_window_family_cuda
            .as_ref()
            .ok_or("installed finite-window CUDA deployment absent")?;
        exact(&config.worker, Kind::File, "family worker", slot, WORKER)?;
        exact(&cuda.worker, Kind::File, "CUDA family worker", slot, WORKER)?;
        exact(&cuda.ptx_path, Kind::File, "FP64 PTX", slot, PTX)?;
        if cuda.device_ordinal != self.ordinal
            || cuda.allocation_cap_bytes != self.cap
            || cuda.reserve_device_bytes != self.reserve
        {
            return Err("installed finite-window resources differ".into());
        }
        future(&config.root, slot)?;
        let (family, path) = config
            .families
            .iter()
            .next()
            .ok_or("installed family absent")?;
        exact(path, Kind::File, "family config", slot, CONFIG)?;
        let c = metaclaw_harp::whole_device::worker::read_configuration(path)?;
        if c["schema"] != "metaclaw.finite-window-family-worker-config/1"
            || c["family_id"] != *family
            || c["device"] != "cuda"
            || c["precision"] != "float64"
            || !c["saved_plan"].is_null()
        {
            return Err("installed family configuration binding".into());
        }
        for (key, relative) in [("model_path", MODEL), ("bundle_path", BUNDLE)] {
            exact(
                Path::new(c[key].as_str().ok_or("family input path")?),
                Kind::File,
                key,
                slot,
                relative,
            )?;
        }
        Ok(())
    }
}
fn future(path: &Path, slot: &Path) -> Result<()> {
    if !path.is_absolute()
        || path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err("absolute plain family journal path required".into());
    }
    let mut parent = path;
    let mut missing = Vec::new();
    while !parent.exists() {
        missing.push(parent.file_name().ok_or("family journal parent")?);
        parent = parent.parent().ok_or("family journal ancestor")?;
    }
    let mut resolved = verified(parent, Kind::Directory, "family journal ancestor")?;
    for part in missing.iter().rev() {
        resolved.push(part)
    }
    if resolved != under(slot, JOURNAL) {
        return Err("family journal is outside its installed owner".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whole_device_service::CudaFamilyDeployment;
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };
    static NEXT: AtomicU64 = AtomicU64::new(0);
    #[test]
    fn component_binds_every_loaded_path_resource_and_future_journal() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap()
            .join(format!(
                "finite-installed-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir(&root).unwrap();
        for relative in [WORKER, PTX, MODEL, BUNDLE, BINDING] {
            let p = under(&root, relative);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"inert").unwrap();
        }
        let c = json!({"schema":"metaclaw.finite-window-family-worker-config/1","family_id":"fixture",
            "device":"cuda","precision":"float64","saved_plan":null,"model_path":under(&root,MODEL),"bundle_path":under(&root,BUNDLE)});
        fs::write(under(&root, CONFIG), serde_json::to_vec(&c).unwrap()).unwrap();
        let manifest = json!({"finite_window":{"worker":WORKER.join("/"),"ptx":PTX.join("/"),"config":CONFIG.join("/"),"binding":BINDING.join("/"),"root":JOURNAL.join("/"),"worker_profile":"finite_window_family_cuda","device_ordinal":0,"allocation_cap_bytes":64<<20,"reserve_device_bytes":256<<20}});
        let d = Declaration::read(&root, manifest.as_object().unwrap())
            .unwrap()
            .unwrap();
        let cfg = Config {
            root: under(&root, JOURNAL),
            worker: under(&root, WORKER),
            finite_window_worker: None,
            finite_window_family_worker: None,
            finite_window_family_cuda: Some(CudaFamilyDeployment {
                worker: under(&root, WORKER),
                ptx_path: under(&root, PTX),
                device_ordinal: 0,
                allocation_cap_bytes: 64 << 20,
                reserve_device_bytes: 256 << 20,
            }),
            families: BTreeMap::from([("fixture".into(), under(&root, CONFIG))]),
            browser_origin: None,
        };
        d.verify(&root, &cfg).unwrap();
        assert!(!cfg.root.exists());
        let mut bad = cfg.clone();
        bad.root = root.join("foreign");
        assert!(d.verify(&root, &bad).is_err());
        bad = cfg.clone();
        bad.finite_window_family_cuda.as_mut().unwrap().ptx_path = under(&root, MODEL);
        assert!(d.verify(&root, &bad).is_err());
        bad = cfg.clone();
        bad.finite_window_family_cuda
            .as_mut()
            .unwrap()
            .allocation_cap_bytes += 1;
        assert!(d.verify(&root, &bad).is_err());
        bad = cfg.clone();
        bad.finite_window_worker = Some(under(&root, WORKER));
        assert!(d.verify(&root, &bad).is_err());
        let mut changed = c;
        changed["saved_plan"] = json!("foreign-source-plan");
        fs::write(under(&root, CONFIG), serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(d.verify(&root, &cfg).is_err());
        fs::remove_file(under(&root, PTX)).unwrap();
        assert!(Declaration::read(&root, manifest.as_object().unwrap()).is_err());
        // Exactly this exclusively created fixture, never a shared tmp root.
        assert_eq!(
            root.parent().unwrap(),
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tmp")
                .canonicalize()
                .unwrap()
        );
        fs::remove_dir_all(root).unwrap();
    }
}
