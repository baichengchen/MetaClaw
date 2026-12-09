//! Offline Rust family artifact, with complete physical/operator readback.
//! This is a new private format, not an alternate reader for Python artifacts.
//! Loading reprojects the saved bases against the caller's admitted immutable
//! native family and compares every map/coefficient word. Online handoff keeps
//! only reduced matrices; no basis/full-grid arrays enter the online owner.
use super::{
    native::Descriptor,
    offline::Projection,
    preparation::{AffineCoefficients, Limits as ModelLimits},
    reconstruction::ProjectedFamily,
    width::WidthFamily,
};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Component, Path, PathBuf},
    time::Instant,
};
pub const SCHEMA: &str = "metaclaw.rust-whole-device-offline-family/1";
pub const NUMERICAL_REVISION: &str = "native-width-separate-pod-projection-20261013-v1";
const FILES: [&str; 6] = [
    "manifest.json",
    "electric.f64",
    "magnetic.f64",
    "native.u64",
    "reduced.f64",
    "complete.json",
];
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format,
    Binding,
    Budget,
    Path,
    Cancelled,
    Numerical(String),
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(_: serde_json::Error) -> Self {
        Self::Format
    }
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub maximum_file_bytes: usize,
    pub maximum_total_bytes: usize,
    pub maximum_manifest_bytes: usize,
    pub maximum_workspace_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_file_bytes: 2 << 30,
            maximum_total_bytes: 4 << 30,
            maximum_manifest_bytes: 1 << 20,
            maximum_workspace_bytes: 2 << 30,
        }
    }
}
/// Expected physical request, source, material width law and caller provenance.
/// Values are compared structurally to the caller's expected record. No saved
/// declaration is promoted to empirical/physical accuracy by this loader.
pub struct Binding<'a> {
    pub artifact_id: &'a str,
    pub family_id: &'a str,
    pub frequency_band_hz: [f64; 2],
    pub online_contract: &'a Value,
    pub physical_input: &'a Value,
    pub provenance: &'a Value,
}
pub struct LoadedFamily<'a, 'm> {
    descriptor: &'a Descriptor<'m>,
    electric: Vec<f64>,
    magnetic: Vec<f64>,
    re: usize,
    rh: usize,
    model: AffineCoefficients,
    manifest: Value,
    pub admission_s: f64,
}
impl<'a, 'm> LoadedFamily<'a, 'm> {
    pub fn model(&self) -> &AffineCoefficients {
        &self.model
    }
    pub fn manifest(&self) -> &Value {
        &self.manifest
    }
    /// Prepare once for requested offline field reconstruction. The basis and
    /// native owner remain borrowed and immutable for the projection lifetime.
    pub fn projection(
        &self,
        maximum_workspace_bytes: usize,
        cancel: impl FnMut() -> bool,
    ) -> Result<Projection<'_, 'm>, Error> {
        Projection::prepare(
            self.descriptor,
            &self.electric,
            self.re,
            &self.magnetic,
            self.rh,
            maximum_workspace_bytes,
            cancel,
        )
        .map_err(|e| Error::Numerical(format!("{e:?}")))
    }
    /// Explicit reduced-only handoff drops both reconstruction bases and the
    /// full native descriptor borrow. Each online session computes fresh output.
    pub fn into_online(self) -> AffineCoefficients {
        self.model
    }
}
fn check(cancel: &mut impl FnMut() -> bool) -> Result<(), Error> {
    if cancel() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}
fn safe_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}
fn linked(m: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        m.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        m.file_type().is_symlink()
    }
}
pub(super) fn no_links(path: &Path) -> Result<(), Error> {
    if !path.is_absolute() {
        return Err(Error::Path);
    }
    let mut current = PathBuf::new();
    for part in path.components() {
        if matches!(part, Component::ParentDir | Component::CurDir) {
            return Err(Error::Path);
        }
        current.push(part.as_os_str());
        if matches!(part, Component::Prefix(_) | Component::RootDir) {
            continue;
        }
        if linked(&fs::symlink_metadata(&current)?) {
            return Err(Error::Path);
        }
    }
    Ok(())
}
fn root(path: &Path) -> Result<PathBuf, Error> {
    no_links(path)?;
    if !path.is_dir() {
        return Err(Error::Path);
    }
    Ok(path.canonicalize()?)
}
fn file(path: &Path, expected_root: &Path, size: usize, cap: usize) -> Result<File, Error> {
    if size > cap {
        return Err(Error::Budget);
    }
    no_links(path)?;
    if path.parent().ok_or(Error::Path)?.canonicalize()? != expected_root {
        return Err(Error::Path);
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000);
    }
    let f = options.open(path)?;
    let meta = f.metadata()?;
    if linked(&meta) || !meta.is_file() || meta.len() != size as u64 {
        return Err(Error::Format);
    }
    if path.canonicalize()?.parent() != Some(expected_root) {
        return Err(Error::Path);
    }
    Ok(f)
}
fn small_json(path: &Path, owner: &Path, cap: usize) -> Result<Value, Error> {
    no_links(path)?;
    let n = usize::try_from(fs::symlink_metadata(path)?.len()).map_err(|_| Error::Budget)?;
    let f = file(path, owner, n, cap)?;
    Ok(serde_json::from_reader(f)?)
}
fn binding_value(binding: &Binding<'_>) -> Result<Value, Error> {
    if !safe_name(binding.artifact_id)
        || !binding
            .family_id
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        || binding.family_id.len() > 128
        || !binding
            .family_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        || binding
            .frequency_band_hz
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.)
        || binding.frequency_band_hz[0] >= binding.frequency_band_hz[1]
        || !binding.physical_input.is_object()
        || !binding.provenance.is_object()
    {
        return Err(Error::Binding);
    }
    let frequencies = super::evaluator::roster(&binding.online_contract["frequencies_hz"])
        .map_err(|_| Error::Binding)?;
    if !binding.online_contract["geometry"].is_object()
        || frequencies[0] < binding.frequency_band_hz[0]
        || *frequencies.last().unwrap() > binding.frequency_band_hz[1]
    {
        return Err(Error::Binding);
    }
    Ok(
        json!({"artifact_id":binding.artifact_id,"family_id":binding.family_id,"frequency_band_hz":binding.frequency_band_hz,"online_contract":binding.online_contract,"physical_input":binding.physical_input,"provenance":binding.provenance}),
    )
}
fn native_words(d: &Descriptor<'_>) -> Vec<u64> {
    let mesh = d.reference_mesh();
    let mut words = Vec::new();
    words.extend(mesh.layout.v.iter().map(|x| *x as u64));
    for a in &mesh.axes {
        words.push(a.len() as u64);
        words.extend(a.iter().map(|v| v.to_bits()));
    }
    for a in [
        d.electric_indices(),
        d.magnetic_indices(),
        d.curl_offsets(),
        d.curl_columns(),
    ] {
        words.push(a.len() as u64);
        words.extend(a.iter().map(|v| *v as u64));
    }
    for a in [
        d.curl_values(),
        d.terminal(),
        d.baseline_loss(),
        &mesh.mass,
        &mesh.sh,
        &mesh.loss,
        &mesh.ie,
        &mesh.widths,
    ] {
        words.push(a.len() as u64);
        words.extend(a.iter().map(|v| v.to_bits()));
    }
    words.push(mesh.pec.len() as u64);
    words.extend(mesh.pec.iter().map(|v| *v as u64));
    words
}
fn model_words(m: &AffineCoefficients) -> Vec<u64> {
    let mut words = vec![m.z0().to_bits()];
    words.extend(m.frequency_band_hz().iter().map(|v| v.to_bits()));
    for a in [m.knots(), m.skew(), m.terminal()] {
        words.extend(a.iter().map(|v| v.to_bits()));
    }
    for i in 0..m.knots().len() {
        for a in [
            m.endpoint_mass(i).unwrap(),
            m.endpoint_intrinsic_loss(i).unwrap(),
        ] {
            words.extend(a.iter().map(|v| v.to_bits()));
        }
    }
    words
}
fn write_words(
    path: &Path,
    words: impl Iterator<Item = u64>,
    cancel: &mut impl FnMut() -> bool,
) -> Result<(), Error> {
    let mut f = BufWriter::new(File::create_new(path)?);
    for (i, x) in words.enumerate() {
        if i % 8192 == 0 {
            check(cancel)?;
        }
        f.write_all(&x.to_le_bytes())?;
    }
    f.flush()?;
    f.get_ref().sync_all()?;
    Ok(())
}
fn compare_words(
    path: &Path,
    owner: &Path,
    expected: &[u64],
    limits: Limits,
    cancel: &mut impl FnMut() -> bool,
) -> Result<(), Error> {
    let size = expected.len().checked_mul(8).ok_or(Error::Budget)?;
    let mut f = BufReader::new(file(path, owner, size, limits.maximum_file_bytes)?);
    let mut raw = [0; 8];
    for (i, x) in expected.iter().enumerate() {
        if i % 8192 == 0 {
            check(cancel)?;
        }
        f.read_exact(&mut raw)?;
        if u64::from_le_bytes(raw) != *x {
            return Err(Error::Binding);
        }
    }
    Ok(())
}
fn dimensions(
    d: &Descriptor<'_>,
    re: usize,
    rh: usize,
    knots: usize,
    limits: Limits,
) -> Result<(usize, usize, usize), Error> {
    if re == 0
        || rh == 0
        || re > 4096
        || rh > 4096
        || re + rh > 4096
        || re > d.electric_indices().len()
        || rh > d.magnetic_indices().len()
        || knots < 2
    {
        return Err(Error::Format);
    }
    let e = d
        .electric_indices()
        .len()
        .checked_mul(re)
        .ok_or(Error::Budget)?;
    let h = d
        .magnetic_indices()
        .len()
        .checked_mul(rh)
        .ok_or(Error::Budget)?;
    let rank = re + rh;
    let arrays = e
        .checked_add(h)
        .and_then(|n| {
            rank.checked_mul(rank)
                .and_then(|q| q.checked_mul(knots * 2 + 1))
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(Error::Budget)?;
    // Includes duplicated map/projection/operator buffers and conservative
    // bounded dense decomposition workspace, in addition to the caller mesh.
    let work = arrays
        .checked_mul(32)
        .and_then(|n| {
            rank.checked_mul(rank)
                .and_then(|q| q.checked_mul(512))
                .and_then(|m| n.checked_add(m))
        })
        .and_then(|n| {
            d.reference_mesh()
                .mass
                .len()
                .checked_add(d.reference_mesh().sh.len())
                .and_then(|m| m.checked_mul(128))
                .and_then(|m| n.checked_add(m))
        })
        .ok_or(Error::Budget)?;
    if work > limits.maximum_workspace_bytes
        || e.checked_mul(8)
            .is_none_or(|n| n > limits.maximum_file_bytes)
        || h.checked_mul(8)
            .is_none_or(|n| n > limits.maximum_file_bytes)
    {
        return Err(Error::Budget);
    }
    Ok((e, h, work))
}
fn manifest(
    family: &ProjectedFamily<'_, '_, '_>,
    binding: &Binding<'_>,
    native_bytes: usize,
    reduced_bytes: usize,
) -> Result<Value, Error> {
    if family.model().family_id() != binding.family_id
        || family.model().frequency_band_hz() != binding.frequency_band_hz
    {
        return Err(Error::Binding);
    }
    Ok(
        json!({"schema":SCHEMA,"numerical_revision":NUMERICAL_REVISION,"binding":binding_value(binding)?,
        "accuracy":"native_projection_unqualified","electric_rank":family.electric_rank(),"magnetic_rank":family.magnetic_rank(),
        "frequency_band_hz":family.model().frequency_band_hz(),"knots_mm":family.model().knots(),
        "bytes":{"electric.f64":family.projection().electric_basis().0.len()*8,"magnetic.f64":family.projection().magnetic_basis().0.len()*8,"native.u64":native_bytes,"reduced.f64":reduced_bytes}}),
    )
}
/// New exclusive directory only. Partial failures stay without complete.json;
/// the marker is atomically renamed last after every payload's durable readback.
pub fn save(
    path: &Path,
    family: &ProjectedFamily<'_, '_, '_>,
    binding: &Binding<'_>,
    limits: Limits,
    mut cancel: impl FnMut() -> bool,
) -> Result<Value, Error> {
    check(&mut cancel)?;
    let parent = path.parent().ok_or(Error::Path)?;
    let parent_id = root(parent)?;
    if path.exists()
        || !path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(safe_name)
    {
        return Err(Error::Path);
    }
    dimensions(
        family.projection().descriptor(),
        family.electric_rank(),
        family.magnetic_rank(),
        family.model().knots().len(),
        limits,
    )?;
    let native = native_words(family.projection().descriptor());
    let reduced = model_words(family.model());
    let value = manifest(family, binding, native.len() * 8, reduced.len() * 8)?;
    let bytes = serde_json::to_vec(&value)?;
    let total = value["bytes"].as_object().unwrap().values().try_fold(
        bytes.len().checked_mul(2).ok_or(Error::Budget)?,
        |n, v| {
            n.checked_add(v.as_u64().unwrap() as usize)
                .ok_or(Error::Budget)
        },
    )?;
    if bytes.len() > limits.maximum_manifest_bytes
        || total > limits.maximum_total_bytes
        || native.len() * 8 > limits.maximum_file_bytes
        || reduced.len() * 8 > limits.maximum_file_bytes
    {
        return Err(Error::Budget);
    }
    if parent.canonicalize()? != parent_id {
        return Err(Error::Path);
    }
    fs::create_dir(path)?;
    let owner = root(path)?;
    let mut f = File::create_new(path.join("manifest.json"))?;
    f.write_all(&bytes)?;
    f.sync_all()?;
    for (name, values) in [
        ("electric.f64", family.projection().electric_basis().0),
        ("magnetic.f64", family.projection().magnetic_basis().0),
    ] {
        write_words(
            &path.join(name),
            values.iter().map(|x| x.to_bits()),
            &mut cancel,
        )?;
        // No second tall basis allocation for readback.
        let mut r = BufReader::new(file(
            &path.join(name),
            &owner,
            values.len() * 8,
            limits.maximum_file_bytes,
        )?);
        let mut raw = [0; 8];
        for (i, x) in values.iter().enumerate() {
            if i % 8192 == 0 {
                check(&mut cancel)?;
            }
            r.read_exact(&mut raw)?;
            if u64::from_le_bytes(raw) != x.to_bits() {
                return Err(Error::Binding);
            }
        }
    }
    for (name, words) in [("native.u64", &native), ("reduced.f64", &reduced)] {
        write_words(&path.join(name), words.iter().copied(), &mut cancel)?;
        compare_words(&path.join(name), &owner, words, limits, &mut cancel)?;
    }
    if small_json(
        &path.join("manifest.json"),
        &owner,
        limits.maximum_manifest_bytes,
    )? != value
        || root(path)? != owner
    {
        return Err(Error::Binding);
    }
    check(&mut cancel)?;
    let mut marker = File::create_new(path.join("complete.pending"))?;
    marker.write_all(&bytes)?;
    marker.sync_all()?;
    drop(marker);
    check(&mut cancel)?;
    fs::rename(path.join("complete.pending"), path.join("complete.json"))?;
    Ok(value)
}
/// Offline admission replays all physical/map/operator bindings before issuing
/// the reduced owner. No shape-only saved-basis/model pairing is accepted.
pub fn load<'a, 'm>(
    path: &Path,
    binding: &Binding<'_>,
    width: &WidthFamily<'a, 'm>,
    limits: Limits,
    mut cancel: impl FnMut() -> bool,
) -> Result<LoadedFamily<'a, 'm>, Error> {
    let started = Instant::now();
    check(&mut cancel)?;
    let owner = root(path)?;
    let mut names = fs::read_dir(path)?
        .map(|e| e.map(|x| x.file_name().to_string_lossy().into_owned()))
        .collect::<std::io::Result<Vec<_>>>()?;
    names.sort();
    let mut expected = FILES.map(str::to_string);
    expected.sort();
    if names != expected {
        return Err(Error::Format);
    }
    let value = small_json(
        &path.join("manifest.json"),
        &owner,
        limits.maximum_manifest_bytes,
    )?;
    if small_json(
        &path.join("complete.json"),
        &owner,
        limits.maximum_manifest_bytes,
    )? != value
        || value["schema"] != SCHEMA
        || value["numerical_revision"] != NUMERICAL_REVISION
        || value["binding"] != binding_value(binding)?
        || value["accuracy"] != "native_projection_unqualified"
    {
        return Err(Error::Binding);
    }
    let number = |key: &str| -> Result<usize, Error> {
        usize::try_from(value[key].as_u64().ok_or(Error::Format)?).map_err(|_| Error::Budget)
    };
    let re = number("electric_rank")?;
    let rh = number("magnetic_rank")?;
    let d = width.descriptor();
    let (ne, nh, _) = dimensions(d, re, rh, width.knots().len(), limits)?;
    let total = FILES.iter().try_fold(0u64, |n, name| -> Result<_, Error> {
        let p = path.join(name);
        no_links(&p)?;
        n.checked_add(fs::symlink_metadata(p)?.len())
            .ok_or(Error::Budget)
    })?;
    if total > limits.maximum_total_bytes as u64 {
        return Err(Error::Budget);
    }
    let native = native_words(d);
    compare_words(
        &path.join("native.u64"),
        &owner,
        &native,
        limits,
        &mut cancel,
    )?;
    let mut basis = |name: &str, count: usize| -> Result<Vec<f64>, Error> {
        let mut f = BufReader::new(file(
            &path.join(name),
            &owner,
            count.checked_mul(8).ok_or(Error::Budget)?,
            limits.maximum_file_bytes,
        )?);
        let mut result = Vec::with_capacity(count);
        let mut raw = [0; 8];
        for i in 0..count {
            if i % 8192 == 0 {
                check(&mut cancel)?;
            }
            f.read_exact(&mut raw)?;
            let x = f64::from_bits(u64::from_le_bytes(raw));
            if !x.is_finite() {
                return Err(Error::Format);
            }
            result.push(x);
        }
        Ok(result)
    };
    let electric = basis("electric.f64", ne)?;
    let magnetic = basis("magnetic.f64", nh)?;
    let projection = Projection::prepare(
        d,
        &electric,
        re,
        &magnetic,
        rh,
        limits.maximum_workspace_bytes,
        &mut cancel,
    )
    .map_err(|e| Error::Numerical(format!("{e:?}")))?;
    let band: [f64; 2] = value["frequency_band_hz"]
        .as_array()
        .filter(|v| v.len() == 2)
        .ok_or(Error::Format)?
        .iter()
        .map(|v| v.as_f64().ok_or(Error::Format))
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| Error::Format)?;
    let projected = ProjectedFamily::prepare(
        &projection,
        width,
        binding.family_id,
        band,
        limits.maximum_workspace_bytes,
        ModelLimits::default(),
        &mut cancel,
    )
    .map_err(|e| Error::Numerical(format!("{e:?}")))?;
    let reduced = model_words(projected.model());
    if value != manifest(&projected, binding, native.len() * 8, reduced.len() * 8)? {
        return Err(Error::Binding);
    }
    compare_words(
        &path.join("reduced.f64"),
        &owner,
        &reduced,
        limits,
        &mut cancel,
    )?;
    if root(path)? != owner
        || small_json(
            &path.join("manifest.json"),
            &owner,
            limits.maximum_manifest_bytes,
        )? != value
        || small_json(
            &path.join("complete.json"),
            &owner,
            limits.maximum_manifest_bytes,
        )? != value
    {
        return Err(Error::Binding);
    }
    check(&mut cancel)?;
    let model = projected.into_model();
    Ok(LoadedFamily {
        descriptor: d,
        electric,
        magnetic,
        re,
        rh,
        model,
        manifest: value,
        admission_s: started.elapsed().as_secs_f64(),
    })
}
