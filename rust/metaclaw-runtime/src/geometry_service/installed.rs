//! Bind an installed Geometry worker to its suite files and the separate managed CAD runtime.
use super::Config;
use crate::installed_identity::suite::SuiteIdentity;
use serde::Deserialize;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const WORKER_FILES: &str =
    include_str!("../../../../src/installer/online/geometry-worker-files.json");
const PYTHON: &str = "geometry-runtime/python.exe";
const NOT_PROVISIONED: &str = "Geometry CAD runtime is unavailable; rerun online MetaClaw Setup";
const CATALOGUE: &str = "metaclaw_core/materials/catalogue.json";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

pub(crate) fn verify_worker(
    identity: &SuiteIdentity,
    config: &Config,
    board: Option<&Config>,
) -> Result<()> {
    let files: Vec<&str> = serde_json::from_str(WORKER_FILES)?;
    for file in files {
        identity.verify_file(
            &config.python_package_root.join(file),
            &format!("geometry/python/{file}"),
        )?;
    }
    let matches_catalogue = |path: &Path| -> Result<bool> {
        let expected = metaclaw_contracts::materials::DOCUMENT.as_bytes();
        let mut actual = Vec::with_capacity(expected.len());
        fs::File::open(path)?
            .take(expected.len() as u64 + 1)
            .read_to_end(&mut actual)?;
        Ok(actual == expected)
    };
    if !matches_catalogue(&config.python_package_root.join(CATALOGUE))? {
        return Err(
            "Packaged Geometry material catalogue differs from the runtime catalogue".into(),
        );
    }
    if let Some(board) = board {
        let path = board.python_package_root.join(CATALOGUE);
        identity.verify_file(&path, &format!("board/python/{CATALOGUE}"))?;
        if !matches_catalogue(&path)? {
            return Err(
                "Packaged Board material catalogue differs from the Geometry catalogue".into(),
            );
        }
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Registration {
    verified: bool,
    python_version: String,
    relative_executable: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Installation {
    managed_geometry: Option<Registration>,
}

/// The optional sidecar lives at one installation-owned path. The worker
/// must never use the Board/PyAEDT interpreter or discover a developer environment.
pub(crate) fn python(executable: &Path) -> std::result::Result<PathBuf, String> {
    let unavailable = || NOT_PROVISIONED.to_string();
    let install = crate::filter_designer_service::registered_installation(executable)
        .map_err(|_| unavailable())?;
    let manifest = install.join("version.yaml");
    let info = fs::symlink_metadata(&manifest).map_err(|_| unavailable())?;
    if !info.is_file() || info.len() > 1 << 20 {
        return Err(unavailable());
    }
    let path = fs::canonicalize(&manifest).map_err(|_| unavailable())?;
    if path != manifest {
        return Err(unavailable());
    }
    let installation: Installation =
        serde_yaml_ng::from_slice(&fs::read(path).map_err(|_| unavailable())?)
            .map_err(|_| unavailable())?;
    let binding = installation.managed_geometry.ok_or_else(unavailable)?;
    let supported = binding
        .python_version
        .strip_prefix("3.12.")
        .is_some_and(|patch| !patch.is_empty() && patch.bytes().all(|byte| byte.is_ascii_digit()));
    if !binding.verified || !supported || binding.relative_executable != PYTHON {
        return Err(unavailable());
    }
    let path = install.join(PYTHON);
    let python = fs::canonicalize(&path).map_err(|_| unavailable())?;
    if python != path || !python.is_file() {
        return Err(unavailable());
    }
    Ok(python)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_only_the_registered_fixed_geometry_sidecar() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tmp");
        fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "geometry-install-{}",
            metaclaw_remote::preset::store::identifier().unwrap()
        ));
        let host = root.join("metaclaw-suite/bin/metaclaw-studio-runtime.exe");
        let cad = root.join(PYTHON);
        fs::create_dir_all(host.parent().unwrap()).unwrap();
        fs::create_dir_all(cad.parent().unwrap()).unwrap();
        fs::write(&cad, b"inert fixture").unwrap();
        let registration = root.join("version.yaml");
        assert_eq!(python(&host).unwrap_err(), NOT_PROVISIONED);

        for (verified, python_version, relative) in [
            (false, "3.12.14", PYTHON),
            (true, "3.11.7", PYTHON),
            (true, "3.12.14", "python-runtime/python.exe"),
            (true, "3.12.14", "../geometry-runtime/python.exe"),
        ] {
            fs::write(&registration, format!("managedGeometry:\n  verified: {verified}\n  pythonVersion: '{python_version}'\n  relativeExecutable: {relative}\n")).unwrap();
            assert_eq!(python(&host).unwrap_err(), NOT_PROVISIONED);
        }
        fs::write(&registration, format!("managedGeometry:\n  verified: true\n  pythonVersion: '3.12.14'\n  relativeExecutable: {PYTHON}\n")).unwrap();
        assert_eq!(python(&host).unwrap(), fs::canonicalize(&cad).unwrap());
        fs::remove_file(&cad).unwrap();
        assert_eq!(python(&host).unwrap_err(), NOT_PROVISIONED);
        fs::remove_dir_all(&root).unwrap();
    }
}
