//! Windows-owned exact scaled rows for a bounded uncompressed residual action.
//! There is deliberately no reopen API. Numerical rows are never recompressed.
use super::{C, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    os::windows::{
        ffi::OsStrExt,
        fs::{MetadataExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    path::{Path, PathBuf},
};
fn io(e: std::io::Error) -> Error {
    Error::numerical(format!("Exact row spool: {e}"))
}
#[repr(C)]
#[derive(Default, PartialEq, Eq, Debug, Clone)]
struct FileInfo {
    attributes: u32,
    created: [u32; 2],
    accessed: [u32; 2],
    written: [u32; 2],
    volume: u32,
    size_high: u32,
    size_low: u32,
    links: u32,
    index_high: u32,
    index_low: u32,
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetFileInformationByHandle(handle: *mut std::ffi::c_void, information: *mut FileInfo)
    -> i32;
    fn GetDiskFreeSpaceExW(
        directory: *const u16,
        available: *mut u64,
        total: *mut u64,
        free: *mut u64,
    ) -> i32;
}
pub(crate) fn identity(f: &File) -> Result<[u64; 4]> {
    let mut info = FileInfo::default();
    // SAFETY: the borrowed File owns a live handle; FileInfo follows the Win32 ABI.
    if unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut info) } == 0 {
        return Err(io(std::io::Error::last_os_error()));
    }
    if info.attributes & 0x400 != 0 || info.links != 1 {
        return Err(Error::domain("Exact row payload is linked or reparsed"));
    }
    Ok([
        info.volume as u64,
        ((info.index_high as u64) << 32) | info.index_low as u64,
        ((info.size_high as u64) << 32) | info.size_low as u64,
        ((info.written[1] as u64) << 32) | info.written[0] as u64,
    ])
}
pub(crate) fn safe(p: &Path) -> Result<()> {
    for parent in p.ancestors() {
        let m = fs::symlink_metadata(parent).map_err(io)?;
        if m.file_attributes() & 0x400 != 0 {
            return Err(Error::domain(
                "Exact row spool path contains a reparse point",
            ));
        }
    }
    Ok(())
}
fn check(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Exact surface row spool cancelled".into(),
        })
    } else {
        Ok(())
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Block {
    pub offset: u64,
    pub rows: Vec<usize>,
    pub bytes: usize,
}
#[derive(Clone, Debug, Serialize)]
pub struct Diagnostics {
    pub method: &'static str,
    pub directory: PathBuf,
    pub expected_bytes: usize,
    pub max_bytes: usize,
    pub safety_reserve_bytes: u64,
    pub bytes_written: usize,
    pub bytes_read: usize,
    pub peak_read_buffer_bytes: usize,
    pub completed_rows: usize,
    pub block_count: usize,
    pub complete: bool,
    pub closed: bool,
    pub write_failed: bool,
}
pub struct RawRowSpool {
    n: usize,
    path: PathBuf,
    root: PathBuf,
    max_buffer: usize,
    expected: usize,
    seen: Vec<bool>,
    blocks: Vec<Block>,
    stream: Option<File>,
    manifest_file: Option<File>,
    owner_file: Option<File>,
    directory_lease: Option<File>,
    owner: Value,
    manifest: Option<Vec<u8>>,
    file_identity: Option<[u64; 4]>,
    finished: bool,
    closed: bool,
    write_failed: bool,
    diagnostics: Diagnostics,
}
impl RawRowSpool {
    /// The caller passes its existing owned parent and a fresh safe child name.
    /// Descendants are removed individually after exact inventory validation.
    // Physical extent, filesystem ownership and independent RAM/disk limits
    // remain explicit at this resource boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        n: usize,
        root: &Path,
        child: &str,
        owner: Value,
        max_bytes: usize,
        max_buffer: usize,
        free_reserve: u64,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        check(cancel)?;
        let expected = n
            .checked_mul(n)
            .and_then(|v| v.checked_mul(16))
            .ok_or_else(|| Error::domain("Exact row spool dimensions overflow"))?;
        if n == 0
            || expected > max_bytes
            || max_buffer < 16 * n
            || max_buffer > 32 * 1024 * 1024
            || child.is_empty()
            || child.len() > 100
            || !child
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
            || !root.is_absolute()
            || owner["pid"].as_u64() != Some(std::process::id() as u64)
            || owner["token"]
                .as_str()
                .is_none_or(|s| s.len() != 32 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(Error::domain(
                "Invalid exact-row size, owner or bounded allocation",
            ));
        }
        safe(root)?;
        let root = root.canonicalize().map_err(io)?;
        let wide: Vec<u16> = root.as_os_str().encode_wide().chain(Some(0)).collect();
        let mut free = 0u64;
        // SAFETY: NUL-terminated immutable path and valid output pointer; unused outputs are nullable.
        if unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        } == 0
        {
            return Err(io(std::io::Error::last_os_error()));
        }
        if (expected as u64)
            .checked_add(free_reserve)
            .is_none_or(|n| n > free)
        {
            return Err(Error::domain(
                "Insufficient exact-row disk space plus safety reserve",
            ));
        }
        let path = root.join(child);
        fs::create_dir(&path).map_err(io)?;
        let opened = (|| -> Result<(File, File, File)> {
            safe(&path)?;
            // Deny directory deletion while this live owner holds the handle.
            let directory = OpenOptions::new()
                .read(true)
                .share_mode(3)
                .custom_flags(0x02000000)
                .open(&path)
                .map_err(io)?;
            let mut record = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .share_mode(0)
                .open(path.join("owner.json"))
                .map_err(io)?;
            record
                .write_all(&serde_json::to_vec(&owner).map_err(|e| Error::domain(e.to_string()))?)
                .map_err(io)?;
            record.sync_all().map_err(io)?;
            let rows = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .share_mode(0)
                .open(path.join("rows.bin"))
                .map_err(io)?;
            Ok((directory, record, rows))
        })();
        let (directory, record, rows) = match opened {
            Ok(v) => v,
            Err(e) => {
                // Only names this constructor may have created; no recursive delete.
                let _ = fs::remove_file(path.join("rows.bin"));
                let _ = fs::remove_file(path.join("owner.json"));
                let _ = fs::remove_dir(&path);
                return Err(e);
            }
        };
        let diagnostics = Diagnostics {
            method: "spooled_uncompressed",
            directory: path.clone(),
            expected_bytes: expected,
            max_bytes,
            safety_reserve_bytes: free_reserve,
            bytes_written: 0,
            bytes_read: 0,
            peak_read_buffer_bytes: 0,
            completed_rows: 0,
            block_count: 0,
            complete: false,
            closed: false,
            write_failed: false,
        };
        Ok(Self {
            n,
            path,
            root,
            max_buffer,
            expected,
            seen: vec![false; n],
            blocks: vec![],
            stream: Some(rows),
            manifest_file: None,
            owner_file: Some(record),
            directory_lease: Some(directory),
            owner,
            manifest: None,
            file_identity: None,
            finished: false,
            closed: false,
            write_failed: false,
            diagnostics,
        })
    }
    pub fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }
    pub fn max_buffer_bytes(&self) -> usize {
        self.max_buffer
    }
    fn live(&self, cancel: &dyn Fn() -> bool) -> Result<()> {
        check(cancel)?;
        if self.closed || self.path.parent() != Some(&self.root) {
            return Err(Error::domain(
                "Exact row spool is closed or owner path changed",
            ));
        }
        safe(&self.path)?;
        Ok(())
    }
    pub fn append(
        &mut self,
        rows: &[usize],
        values: &[C],
        cancel: &dyn Fn() -> bool,
    ) -> Result<()> {
        self.live(cancel)?;
        let bytes = values
            .len()
            .checked_mul(16)
            .ok_or_else(|| Error::domain("Row byte count overflow"))?;
        let unique: std::collections::BTreeSet<usize> = rows.iter().copied().collect();
        if self.finished
            || self.write_failed
            || rows.is_empty()
            || rows.len() != unique.len()
            || rows.iter().any(|&r| r >= self.n || self.seen[r])
            || rows.len().checked_mul(self.n) != Some(values.len())
            || bytes > self.max_buffer
            || values.iter().any(|v| !v.finite())
        {
            return Err(Error::domain(
                "Invalid, duplicate, nonfinite or oversized exact rows",
            ));
        }
        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::domain("Closed exact row stream"))?;
        let offset = stream.stream_position().map_err(io)?;
        // A partial write is never resumable. Cleanup remains available, but a
        // caller cannot silently append after a cancelled or failed chunk.
        self.write_failed = true;
        self.diagnostics.write_failed = true;
        // Small fixed conversion buffer avoids an additional full matrix copy.
        for chunk in values.chunks(4096) {
            check(cancel)?;
            let mut buffer = [0u8; 65536];
            for (i, c) in chunk.iter().enumerate() {
                buffer[i * 16..i * 16 + 8].copy_from_slice(&c.0.to_le_bytes());
                buffer[i * 16 + 8..i * 16 + 16].copy_from_slice(&c.1.to_le_bytes());
            }
            stream.write_all(&buffer[..chunk.len() * 16]).map_err(io)?;
            self.diagnostics.bytes_written += chunk.len() * 16;
        }
        for &r in rows {
            self.seen[r] = true;
        }
        self.blocks.push(Block {
            offset,
            rows: rows.to_vec(),
            bytes,
        });
        self.diagnostics.completed_rows += rows.len();
        self.diagnostics.block_count += 1;
        self.write_failed = false;
        self.diagnostics.write_failed = false;
        Ok(())
    }
    pub fn finish(&mut self, cancel: &dyn Fn() -> bool) -> Result<()> {
        self.live(cancel)?;
        let stream = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::domain("Exact rows closed"))?;
        if self.finished
            || self.write_failed
            || !self.seen.iter().all(|x| *x)
            || stream.stream_position().map_err(io)? != self.expected as u64
        {
            return Err(Error::domain(
                "Incomplete exact row coverage cannot finalize",
            ));
        }
        stream.flush().map_err(io)?;
        stream.sync_all().map_err(io)?;
        self.write_failed = true;
        self.diagnostics.write_failed = true;
        let bytes=serde_json::to_vec(&json!({"schema":"metaclaw.surface-exact-row-spool/1","n":self.n,"expected_bytes":self.expected,"owner":self.owner,"blocks":self.blocks})).map_err(|e|Error::domain(e.to_string()))?;
        let mut manifest = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(self.path.join("manifest.json"))
            .map_err(io)?;
        manifest.write_all(&bytes).map_err(io)?;
        manifest.sync_all().map_err(io)?;
        self.file_identity = Some(identity(stream)?);
        self.manifest = Some(bytes);
        self.manifest_file = Some(manifest);
        self.finished = true;
        self.diagnostics.complete = true;
        self.write_failed = false;
        self.diagnostics.write_failed = false;
        Ok(())
    }
    fn verified(&mut self, cancel: &dyn Fn() -> bool) -> Result<()> {
        self.live(cancel)?;
        if !self.finished
            || self.write_failed
            || Some(identity(
                self.stream
                    .as_ref()
                    .ok_or_else(|| Error::domain("Closed exact rows"))?,
            )?) != self.file_identity
        {
            return Err(Error::domain("Exact row payload incomplete or modified"));
        }
        let expected = self
            .manifest
            .as_ref()
            .ok_or_else(|| Error::domain("Exact manifest missing"))?;
        let f = self
            .manifest_file
            .as_mut()
            .ok_or_else(|| Error::domain("Exact manifest closed"))?;
        if identity(f)?[2] != expected.len() as u64 {
            return Err(Error::domain("Exact manifest length changed"));
        }
        f.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut raw = vec![0; expected.len()];
        f.read_exact(&mut raw).map_err(io)?;
        if &raw != expected {
            return Err(Error::domain("Exact manifest changed"));
        }
        Ok(())
    }
    pub fn matvec(&mut self, x: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        self.verified(cancel)?;
        if x.len() != self.n || x.iter().any(|v| !v.finite()) {
            return Err(Error::domain("Invalid exact row action vector"));
        }
        let mut out = vec![C::ZERO; self.n];
        let max = self.blocks.iter().map(|b| b.bytes).max().unwrap_or(0);
        let mut buffer = vec![0u8; max];
        self.diagnostics.peak_read_buffer_bytes = self.diagnostics.peak_read_buffer_bytes.max(max);
        let f = self
            .stream
            .as_mut()
            .ok_or_else(|| Error::domain("Exact rows closed"))?;
        for block in &self.blocks {
            check(cancel)?;
            f.seek(SeekFrom::Start(block.offset)).map_err(io)?;
            f.read_exact(&mut buffer[..block.bytes]).map_err(io)?;
            self.diagnostics.bytes_read += block.bytes;
            for (i, &row) in block.rows.iter().enumerate() {
                let mut value = C::ZERO;
                for (j, &x) in x.iter().enumerate() {
                    let o = (i * self.n + j) * 16;
                    let c = C(
                        f64::from_le_bytes(buffer[o..o + 8].try_into().unwrap()),
                        f64::from_le_bytes(buffer[o + 8..o + 16].try_into().unwrap()),
                    );
                    if !c.finite() {
                        return Err(Error::numerical("Nonfinite exact row payload"));
                    }
                    value = value + c * x;
                }
                if !value.finite() {
                    return Err(Error::numerical("Nonfinite exact row product"));
                }
                out[row] = value;
            }
        }
        self.verified(cancel)?;
        Ok(out)
    }
    /// Returns only after these exact known files and their empty owned directory
    /// are removed. An unexpected entry refuses cleanup and retains the evidence.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        self.live(&|| false)?;
        let names = fs::read_dir(&self.path)
            .map_err(io)?
            .map(|e| e.map(|e| e.file_name()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(io)?;
        if names.iter().any(|v| {
            !matches!(
                v.to_str(),
                Some("owner.json" | "rows.bin" | "manifest.json")
            )
        }) {
            return Err(Error::domain(
                "Unexpected exact spool entry; cleanup remains unverified",
            ));
        }
        self.stream.take();
        self.manifest_file.take();
        self.owner_file.take();
        for name in names {
            let file = self.path.join(name);
            safe(&file)?;
            fs::remove_file(file).map_err(io)?;
        }
        self.directory_lease.take();
        fs::remove_dir(&self.path).map_err(io)?;
        self.closed = true;
        self.diagnostics.closed = true;
        Ok(())
    }
}
