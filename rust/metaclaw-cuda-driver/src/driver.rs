//! Narrow CUDA Driver API diagnostic. No HARP numerical kernels are changed here.
//! All FFI is confined to this module; no unsafe Send/Sync implementations exist.

use crate::{CompletionFence, InFlight};
use libloading::Library;
use metaclaw_contracts::{ApiError, ErrorCode};
use serde::Serialize;
use std::{ffi::c_void, rc::Rc, time::Instant};
#[path = "driver_pool.rs"]
mod reuse_pool;
pub use reuse_pool::ReusePoolSnapshot;
use reuse_pool::best_fit;

#[path = "driver/multi_gpu.rs"]
mod multi_gpu;

// Release workers may embed architecture-specific SASS plus PTX fallback. The
// exact original PTX remains the public API and the installed package identity.
mod ahead_of_time {
    include!(concat!(env!("OUT_DIR"), "/harp_aot.rs"));
}

fn aot_image_for<'a>(ptx: &str, modules: &[(&str, &'a [u8])]) -> Option<&'a [u8]> {
    modules
        .iter()
        .find_map(|(source, image)| (*source == ptx).then_some(*image))
}

// The callback owns the native output handle and only publishes it on success.
// Retrying uses the original external PTX, even if the fatbinary contains PTX.
fn load_with_fallback(
    has_aot: bool,
    mut load: impl FnMut(bool) -> Status,
) -> Result<(&'static str, Option<Status>), ApiError> {
    let aot_failure = if has_aot {
        let status = load(true);
        if status == 0 {
            return Ok(("embedded_fatbinary", None));
        }
        Some(status)
    } else {
        None
    };
    let status = load(false);
    if status != 0 {
        return Err(ApiError::new(
            ErrorCode::NativeFailure,
            format!(
                "cuModuleLoadData PTX: CUDA driver status {status}; embedded fatbinary failure: {aot_failure:?}"
            ),
        ));
    }
    Ok((
        if aot_failure.is_some() {
            "ptx_jit_fallback"
        } else {
            "ptx_jit"
        },
        aot_failure,
    ))
}

/// Successful module route; a rejected image never becomes an owned module.
#[derive(Clone, Debug, Serialize)]
pub struct KernelLoad {
    pub module_index: usize,
    pub route: &'static str,
    pub aot_failure_status: Option<i32>,
    pub aot_failure_forced: bool,
}

/// Cumulative synchronous host clocks for this arena, in seconds. Context
/// creation includes driver initialization, stream and events; allocation
/// includes immutable uploads. Resolution excludes launches and graph capture.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct InitializationTiming {
    pub context_creation_s: f64,
    pub module_load_s: f64,
    pub allocation_s: f64,
    pub kernel_resolution_s: f64,
}

/// Diagnostic split clocks for pageable tile uploads, completed reads and suffix retirement.
/// These are native-call wall clocks, not bandwidth or kernel timing.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct StagingIoTiming {
    pub device_allocate_seconds: f64,
    pub device_free_seconds: f64,
    pub host_to_device_seconds: f64,
    pub device_to_host_seconds: f64,
    pub readback_host_allocation_seconds: f64,
    pub device_allocations: u64,
    pub device_frees: u64,
}
type Handle = *mut c_void;
type Status = i32;
type DevicePtr = u64;
type Init = unsafe extern "system" fn(u32) -> Status;
type GetDevice = unsafe extern "system" fn(*mut i32, i32) -> Status;
type ContextCreate = unsafe extern "system" fn(*mut Handle, u32, i32) -> Status;
type ContextDestroy = unsafe extern "system" fn(Handle) -> Status;
type ContextSync = unsafe extern "system" fn() -> Status;
type Allocate = unsafe extern "system" fn(*mut DevicePtr, usize) -> Status;
type Free = unsafe extern "system" fn(DevicePtr) -> Status;
type StreamCreate = unsafe extern "system" fn(*mut Handle, u32) -> Status;
type StreamDestroy = unsafe extern "system" fn(Handle) -> Status;
type StreamWaitEvent = unsafe extern "system" fn(Handle, Handle, u32) -> Status;
type EventCreate = unsafe extern "system" fn(*mut Handle, u32) -> Status;
type EventRecord = unsafe extern "system" fn(Handle, Handle) -> Status;
type EventSync = unsafe extern "system" fn(Handle) -> Status;
type EventDestroy = unsafe extern "system" fn(Handle) -> Status;
type Memset = unsafe extern "system" fn(DevicePtr, u8, usize, Handle) -> Status;
type CopyToHost = unsafe extern "system" fn(*mut c_void, DevicePtr, usize) -> Status;
type HostAllocate = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> Status;
type HostFree = unsafe extern "system" fn(*mut c_void) -> Status;
type CopyFromPinned = unsafe extern "system" fn(DevicePtr, *const c_void, usize, Handle) -> Status;

fn image_error(message: &str) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, format!("CUDA image: {message}"))
}

/// Checked file-offset reader. Binary module loading has no length parameter,
/// so every container/table range must be contained before calling the driver.
struct ImageReader<'a>(&'a [u8]);
impl<'a> ImageReader<'a> {
    fn range(&self, offset: u64, size: u64) -> Result<&'a [u8], ApiError> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| image_error("range overflow"))?;
        let start = usize::try_from(offset).map_err(|_| image_error("offset exceeds host size"))?;
        let end = usize::try_from(end).map_err(|_| image_error("range exceeds host size"))?;
        self.0
            .get(start..end)
            .ok_or_else(|| image_error("range outside file"))
    }
    fn u16(&self, offset: u64) -> Result<u16, ApiError> {
        Ok(u16::from_le_bytes(
            self.range(offset, 2)?.try_into().expect("checked u16"),
        ))
    }
    fn u32(&self, offset: u64) -> Result<u32, ApiError> {
        Ok(u32::from_le_bytes(
            self.range(offset, 4)?.try_into().expect("checked u32"),
        ))
    }
    fn u64(&self, offset: u64) -> Result<u64, ApiError> {
        Ok(u64::from_le_bytes(
            self.range(offset, 8)?.try_into().expect("checked u64"),
        ))
    }
    fn table(&self, offset: u64, count: u16, size: u16, expected: u16) -> Result<(), ApiError> {
        if count == 0 {
            if offset != 0 || (size != 0 && size != expected) {
                return Err(image_error("unsupported empty or extended ELF table"));
            }
        } else if offset < 64 || size != expected {
            return Err(image_error("unsupported ELF table layout"));
        }
        self.range(offset, u64::from(count) * u64::from(size))?;
        Ok(())
    }
}

/// ELF64 little-endian v1 bounds from the System V gABI header, section and
/// program-header contracts. Extended numbering is deliberately unsupported.
/// CUDA retains responsibility for instruction and section-specific semantics.
fn validate_elf_image(image: &[u8]) -> Result<(), ApiError> {
    let r = ImageReader(image);
    let header = r.range(0, 64)?;
    if &header[..4] != b"\x7fELF"
        || header[4..7] != [2, 1, 1]
        || !matches!(r.u16(16)?, 1..=3)
        || r.u16(18)? != 190
        || r.u32(20)? != 1
        || r.u16(52)? != 64
    {
        return Err(image_error("requires CUDA ELF64 little-endian version 1"));
    }
    let phoff = r.u64(32)?;
    let shoff = r.u64(40)?;
    let phnum = r.u16(56)?;
    let shnum = r.u16(60)?;
    let shstr = r.u16(62)?;
    if phnum == u16::MAX || shnum >= 0xff00 || shstr == u16::MAX {
        return Err(image_error("extended ELF numbering is unsupported"));
    }
    r.table(phoff, phnum, r.u16(54)?, 56)?;
    r.table(shoff, shnum, r.u16(58)?, 64)?;
    if (shnum == 0 && shstr != 0) || (shnum != 0 && shstr >= shnum) {
        return Err(image_error("ELF section-name table index outside table"));
    }
    for p in 0..u64::from(phnum) {
        let p = phoff + p * 56;
        let kind = r.u32(p)?;
        // PT_NULL has no defined file payload.
        if kind != 0 {
            let size = r.u64(p + 32)?;
            r.range(r.u64(p + 8)?, size)?;
            if kind == 1 && size > r.u64(p + 40)? {
                return Err(image_error("ELF load segment exceeds memory extent"));
            }
        }
    }
    for s in 0..u64::from(shnum) {
        let s = shoff + s * 64;
        let kind = r.u32(s + 4)?;
        let offset = r.u64(s + 24)?;
        let size = r.u64(s + 32)?;
        if kind == 8 {
            // SHT_NOBITS contributes memory, not bytes in the input image.
            r.range(offset, 0)?;
        } else {
            r.range(offset, size)?;
        }
        if r.u32(s + 40)? >= u32::from(shnum) {
            return Err(image_error("ELF section link outside section table"));
        }
        if matches!(kind, 2 | 11) {
            if r.u64(s + 56)? != 24 || !size.is_multiple_of(24) {
                return Err(image_error("unsupported ELF64 symbol table layout"));
            }
            let linked = shoff + u64::from(r.u32(s + 40)?) * 64;
            if r.u32(linked + 4)? != 3 {
                return Err(image_error("ELF symbols lack a string table"));
            }
            let strings = r.range(r.u64(linked + 24)?, r.u64(linked + 32)?)?;
            if strings.first() != Some(&0) || strings.last() != Some(&0) {
                return Err(image_error("ELF symbol strings are not bounded by NUL"));
            }
            for symbol in 0..size / 24 {
                if u64::from(r.u32(offset + symbol * 24)?) >= strings.len() as u64 {
                    return Err(image_error("ELF symbol name outside string table"));
                }
            }
        }
    }
    let strings = if shstr == 0 {
        &[][..]
    } else {
        let s = shoff + u64::from(shstr) * 64;
        if r.u32(s + 4)? != 3 {
            return Err(image_error("ELF section names lack a string table"));
        }
        let strings = r.range(r.u64(s + 24)?, r.u64(s + 32)?)?;
        if strings.first() != Some(&0) || strings.last() != Some(&0) {
            return Err(image_error("ELF section names are not bounded by NUL"));
        }
        strings
    };
    for s in 0..u64::from(shnum) {
        let name = r.u32(shoff + s * 64)? as usize;
        if (shstr == 0 && name != 0) || (shstr != 0 && name >= strings.len()) {
            return Err(image_error("ELF section name outside string table"));
        }
    }
    Ok(())
}

/// CUDA fatbin v1: the LLVM CUDA writer documents the common 16-byte outer
/// header and 0x0101 entry prefix; CUDA 13 also emits longer entry headers.
/// Lengths bound those extensions and compressed payloads without decoding.
fn validate_fatbin_image(image: &[u8]) -> Result<(), ApiError> {
    let r = ImageReader(image);
    if r.u16(4)? != 1 || r.u16(6)? != 16 {
        return Err(image_error("unsupported fatbin header version or size"));
    }
    let size = r.u64(8)?;
    if size == 0 || r.range(16, size)?.len() != image.len() - 16 {
        return Err(image_error("fatbin container extent differs from file"));
    }
    let mut offset = 16u64;
    while offset < image.len() as u64 {
        let kind = r.u16(offset)?;
        let version = r.u16(offset + 2)?;
        let header_size = u64::from(r.u32(offset + 4)?);
        let data_size = r.u64(offset + 8)?;
        if !matches!(kind, 1 | 2)
            || version != 0x0101
            || header_size < 64
            || !header_size.is_multiple_of(8)
            || data_size == 0
        {
            return Err(image_error(
                "unsupported fatbin entry kind, version or size",
            ));
        }
        let entry = ImageReader(r.range(offset, header_size)?);
        let data_offset = offset
            .checked_add(header_size)
            .ok_or_else(|| image_error("fatbin header overflow"))?;
        let data = r.range(data_offset, data_size)?;
        let compressed = u64::from(entry.u32(16)?);
        let name_offset = u64::from(entry.u32(32)?);
        let name_size = u64::from(entry.u32(36)?);
        if (name_offset != 0 || name_size != 0)
            && (name_offset < 64
                || name_size == 0
                || !entry.range(name_offset, name_size)?.contains(&0))
        {
            return Err(image_error("fatbin object name outside entry header"));
        }
        let flags = entry.u64(40)?;
        let decoded = entry.u64(56)?;
        if compressed != 0 {
            if compressed > data_size || decoded == 0 || decoded > isize::MAX as u64 {
                return Err(image_error("fatbin compressed payload extent invalid"));
            }
        } else {
            if decoded != 0 || flags & (0x200 | 0x8000) != 0 {
                return Err(image_error(
                    "fatbin compression metadata lacks encoded data",
                ));
            }
            if kind == 2 {
                validate_elf_image(data)?;
            } else if !data.contains(&0) {
                return Err(image_error("fatbin PTX lacks bounded NUL termination"));
            }
        }
        offset = data_offset
            .checked_add(data_size)
            .ok_or_else(|| image_error("fatbin entry overflow"))?;
    }
    Ok(())
}

/// Return true for a structurally bounded binary image, false for the existing
/// PTX text route. Text validation/NUL termination stays in load_image.
fn validate_image(image: &[u8]) -> Result<bool, ApiError> {
    if image.starts_with(b"\x7fELF") {
        validate_elf_image(image)?;
        Ok(true)
    } else if image.starts_with(&[0x50, 0xed, 0x55, 0xba]) {
        validate_fatbin_image(image)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Borrow the first uncompressed PTX entry from a validated fatbin.
fn fatbin_ptx(image: &[u8]) -> Result<Option<&str>, ApiError> {
    if !image.starts_with(&[0x50, 0xed, 0x55, 0xba]) {
        return Ok(None);
    }
    validate_fatbin_image(image)?;
    let r = ImageReader(image);
    let mut offset = 16u64;
    while offset < image.len() as u64 {
        let header = u64::from(r.u32(offset + 4)?);
        let size = r.u64(offset + 8)?;
        let start = offset + header;
        if r.u16(offset)? == 1 && r.u32(offset + 16)? == 0 {
            let data = r.range(start, size)?;
            let end = data
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| image_error("fatbin PTX lacks NUL"))?;
            return std::str::from_utf8(&data[..end])
                .map(Some)
                .map_err(|_| image_error("fatbin PTX is not UTF-8"));
        }
        offset = start + size;
    }
    Ok(None)
}

fn unknown_transfer() -> ApiError {
    ApiError::new(
        ErrorCode::UnknownCompletion,
        "host transfer ordering failed; resource quarantine required",
    )
}

/// Pageable HtoD can return after host staging rather than completed device
/// DMA. Record its default-stream completion and make the nonblocking compute
/// stream wait before any later launch consumes the copied allocation.
fn order_pageable_copy(
    fence_failed: &std::cell::Cell<bool>,
    transfer_failed: &std::cell::Cell<bool>,
    copy: impl FnOnce() -> Status,
    record: impl FnOnce() -> Status,
    wait: impl FnOnce() -> Status,
) -> Result<(), ApiError> {
    if transfer_failed.get() {
        return Err(unknown_transfer());
    }
    let checked = |status, operation| {
        if status == 0 {
            Ok(())
        } else {
            fence_failed.set(true);
            transfer_failed.set(true);
            Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                format!(
                    "{operation} failed with CUDA status {status}; host transfer completion unconfirmed"
                ),
            ))
        }
    };
    checked(copy(), "cuMemcpyHtoD")?;
    checked(record(), "cuEventRecord HtoD transfer")?;
    checked(wait(), "cuStreamWaitEvent HtoD transfer")
}

struct Driver {
    _library: Library,
    context_create: ContextCreate,
    context_destroy: ContextDestroy,
    context_sync: ContextSync,
    allocate: Allocate,
    free: Free,
    stream_create: StreamCreate,
    stream_destroy: StreamDestroy,
    stream_wait_event: StreamWaitEvent,
    event_create: EventCreate,
    event_record: EventRecord,
    event_sync: EventSync,
    event_destroy: EventDestroy,
    memset: Memset,
    copy_to_host: CopyToHost,
    host_allocate: HostAllocate,
    host_free: HostFree,
    copy_from_pinned: CopyFromPinned,
}

/// One thread-confined stream and its complete kernel allocation set. All native
/// handles stay owned until explicit completion; failed fences quarantine them.
pub struct KernelArena {
    context: Rc<Context>,
    allocations: Vec<Allocation>,
    /// Enabled only after a Direct owner has fenced and retired its graphs.
    reuse_pool: Vec<Allocation>,
    reuse_pool_cap: Option<usize>,
    reuse_pool_receipt: ReusePoolSnapshot,
    modules: Vec<Handle>,
    kernel_loads: Vec<KernelLoad>,
    initialization_timing: std::cell::Cell<InitializationTiming>,
    staging_io: std::cell::Cell<StagingIoTiming>,
    graphs: Vec<Handle>,
    executables: Vec<Handle>,
    stream: Handle,
    captured: bool,
    closed: bool,
    completion: Handle,
    transfer: Handle,
    timing: [Handle; 2],
    fence_failed: std::cell::Cell<bool>,
    /// Missing copy-to-stream ordering cannot be repaired by fencing only the
    /// nonblocking arena stream. This poison is never cleared by synchronize.
    transfer_order_failed: std::cell::Cell<bool>,
}

/// One reusable, initialized, page-locked upload buffer. Every async upload
/// fences before returning; failed DMA retains this allocation and context.
/// Rc keeps it thread-confined, like the arena, while scoped fills may borrow
/// disjoint byte ranges across CPU threads.
#[doc(hidden)]
pub struct PinnedUploadBuffer {
    context: Rc<Context>,
    pointer: *mut u8,
    bytes: usize,
    poisoned: std::cell::Cell<bool>,
}
impl PinnedUploadBuffer {
    #[doc(hidden)]
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
    #[doc(hidden)]
    pub fn bytes_mut(&mut self) -> Result<&mut [u8], ApiError> {
        if self.poisoned.get() {
            return Err(unknown_transfer());
        }
        // SAFETY: CUDA allocated and this owner initialized exactly bytes
        // writable host bytes. Unique borrowing excludes concurrent fill/DMA;
        // write_pinned fences before releasing its immutable borrow.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.pointer, self.bytes) })
    }
    fn release(&mut self) -> Result<(), ApiError> {
        if self.pointer.is_null() {
            return Ok(());
        }
        if self.poisoned.get() {
            return Err(unknown_transfer());
        }
        // SAFETY: Every upload from this buffer completed explicitly before
        // returning, or poisoned the buffer. This is its unique CUDA host pin.
        let status = unsafe { (self.context.driver.host_free)(self.pointer.cast()) };
        if status != 0 {
            self.poisoned.set(true);
            return check(status, "cuMemFreeHost phase buffer");
        }
        self.pointer = std::ptr::null_mut();
        Ok(())
    }
    #[doc(hidden)]
    pub fn close(mut self) -> Result<(), ApiError> {
        self.release()
    }
}
impl Drop for PinnedUploadBuffer {
    fn drop(&mut self) {
        if self.release().is_err() {
            // A failed DMA fence or pin release never authorizes unpinning.
            // Retain the library/context along with this raw pinned allocation.
            std::mem::forget(Rc::clone(&self.context));
            super::QUARANTINED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// Instantaneous Driver API observation, not a reservation against foreign
/// processes. Caller-selected headroom and the allocation owner's hard cap are
/// both required. WDDM process-memory accounting is not inferred from this.
#[derive(Clone, Debug, Serialize)]
pub struct DeviceResources {
    pub device_ordinal: i32,
    pub device_name: String,
    pub device_uuid: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub kernel_loads: Vec<KernelLoad>,
}
impl DeviceResources {
    pub fn admit_allocation(
        &self,
        required_bytes: usize,
        requested_cap: usize,
        reserve_bytes: usize,
    ) -> Result<usize, ApiError> {
        let cap = self
            .free_bytes
            .saturating_sub(reserve_bytes)
            .min(requested_cap);
        if self.total_bytes == 0
            || self.free_bytes > self.total_bytes
            || required_bytes == 0
            || required_bytes > cap
        {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "insufficient current device memory or invalid allocation budget",
            ));
        }
        Ok(cap)
    }
}

/// Creates and explicitly closes a private context. This remains a native
/// readiness action requiring the caller's device ownership admission.
pub fn resource_probe(device: i32) -> Result<DeviceResources, ApiError> {
    let arena = KernelArena::create(device)?;
    let result = arena.resource_snapshot();
    let cleanup = arena.close();
    match (result, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(error), Ok(())) => Err(error),
        (result, Err(error)) => Err(ApiError::new(
            ErrorCode::CleanupFailed,
            format!("resource probe cleanup failed: {error:?}; query={result:?}"),
        )),
    }
}

/// Physical RAM available now, independently of a caller's process budget.
/// This is an observation, not a memory reservation or a process peak estimate.
pub fn host_available_memory() -> Result<u64, ApiError> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatus {
            length: u32,
            load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page: u64,
            avail_page: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended: u64,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        }
        let mut value = MemoryStatus {
            length: core::mem::size_of::<MemoryStatus>() as u32,
            load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page: 0,
            avail_page: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended: 0,
        };
        // SAFETY: Windows MEMORYSTATUSEX exact C layout with initialized length;
        // writable local output survives the synchronous kernel32 call.
        if unsafe { GlobalMemoryStatusEx(&mut value) } == 0
            || value.total_phys == 0
            || value.avail_phys > value.total_phys
        {
            return Err(ApiError::new(
                ErrorCode::NativeFailure,
                "GlobalMemoryStatusEx failed or returned invalid memory",
            ));
        }
        Ok(value.avail_phys)
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo")
            .map_err(|e| ApiError::new(ErrorCode::NativeFailure, e.to_string()))?;
        let value = text.lines().find_map(|line| {
            let mut words = line.split_whitespace();
            if words.next()? != "MemAvailable:" {
                return None;
            }
            let kib = words.next()?.parse::<u64>().ok()?;
            if words.next()? != "kB" || words.next().is_some() {
                return None;
            }
            kib.checked_mul(1024)
        });
        value.filter(|&v| v > 0).ok_or_else(|| {
            ApiError::new(
                ErrorCode::NativeFailure,
                "MemAvailable missing or malformed",
            )
        })
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Err(ApiError::new(
            ErrorCode::Unsupported,
            "host memory observation unavailable on this platform",
        ))
    }
}

#[cfg(test)]
mod resource_tests {
    use super::DeviceResources;
    #[test]
    fn resource_admission_never_exceeds_live_headroom_or_user_cap() {
        let mut r = DeviceResources {
            device_ordinal: 0,
            device_name: "fixture".into(),
            device_uuid: "fixture".into(),
            free_bytes: 1000,
            total_bytes: 2000,
            kernel_loads: Vec::new(),
        };
        assert_eq!(r.admit_allocation(400, 700, 200).unwrap(), 700);
        assert_eq!(r.admit_allocation(400, 1500, 200).unwrap(), 800);
        for (n, cap, reserve) in [
            (0, 700, 200),
            (801, 1500, 200),
            (1, 100, 1001),
            (101, 100, 0),
        ] {
            assert!(r.admit_allocation(n, cap, reserve).is_err());
        }
        r.free_bytes = 2001;
        assert!(r.admit_allocation(1, 100, 0).is_err());
    }
}

#[cfg(test)]
mod image_bounds_tests {
    use super::{fatbin_ptx, validate_elf_image, validate_image};

    fn put16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn put32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn minimal_elf() -> Vec<u8> {
        let mut bytes = vec![0; 64];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put16(&mut bytes, 16, 2);
        put16(&mut bytes, 18, 190);
        put32(&mut bytes, 20, 1);
        put16(&mut bytes, 52, 64);
        bytes
    }
    fn minimal_fatbin() -> Vec<u8> {
        let mut bytes = vec![0; 80];
        bytes[..4].copy_from_slice(&[0x50, 0xed, 0x55, 0xba]);
        put16(&mut bytes, 4, 1);
        put16(&mut bytes, 6, 16);
        put64(&mut bytes, 8, 128);
        put16(&mut bytes, 16, 2);
        put16(&mut bytes, 18, 0x0101);
        put32(&mut bytes, 20, 64);
        put64(&mut bytes, 24, 64);
        bytes.extend(minimal_elf());
        bytes
    }

    #[test]
    fn bounded_images_leave_ptx_on_its_existing_text_path() {
        assert!(!validate_image(b".version 7.0\n.target sm_89\n").unwrap());
        assert!(validate_image(&minimal_elf()).unwrap());
        let mut bytes = minimal_fatbin();
        assert!(validate_image(&bytes).unwrap());
        let second = bytes[16..].to_vec();
        bytes.extend(second);
        let size = (bytes.len() - 16) as u64;
        put64(&mut bytes, 8, size);
        assert!(validate_image(&bytes).unwrap());
    }

    #[test]
    fn native_companion_retains_only_bounded_uncompressed_ptx_for_retry() {
        const PTX: &[u8] = b".version 7.8\n.target sm_89\n\0";
        let mut bytes = minimal_fatbin();
        let offset = bytes.len();
        bytes.resize(offset + 64, 0);
        put16(&mut bytes, offset, 1);
        put16(&mut bytes, offset + 2, 0x0101);
        put32(&mut bytes, offset + 4, 64);
        put64(&mut bytes, offset + 8, PTX.len() as u64);
        bytes.extend(PTX);
        let size = (bytes.len() - 16) as u64;
        put64(&mut bytes, 8, size);
        assert_eq!(
            fatbin_ptx(&bytes).unwrap(),
            Some(".version 7.8\n.target sm_89\n")
        );
        assert_eq!(fatbin_ptx(&minimal_elf()).unwrap(), None);
        assert_eq!(fatbin_ptx(&minimal_fatbin()).unwrap(), None);
        let last = bytes.len() - 1;
        bytes[last] = b'x';
        assert!(fatbin_ptx(&bytes).is_err());
        bytes[last] = 0;
        bytes[offset + 64] = 0xff;
        assert!(fatbin_ptx(&bytes).is_err());
    }

    #[test]
    fn elf_rejects_truncation_unknown_versions_and_table_overflow() {
        let valid = minimal_elf();
        for length in 0..64 {
            assert!(validate_elf_image(&valid[..length]).is_err());
        }
        for (offset, value) in [(4, 1), (5, 2), (6, 2), (20, 2), (52, 63)] {
            let mut bytes = valid.clone();
            bytes[offset] = value;
            assert!(validate_elf_image(&bytes).is_err());
        }
        let mut bytes = valid.clone();
        put64(&mut bytes, 32, u64::MAX);
        put16(&mut bytes, 54, 56);
        put16(&mut bytes, 56, 1);
        assert!(validate_elf_image(&bytes).is_err());
        let mut bytes = valid;
        put64(&mut bytes, 40, 64);
        put16(&mut bytes, 58, 64);
        put16(&mut bytes, 60, 0);
        assert!(validate_elf_image(&bytes).is_err());
    }

    #[test]
    fn elf_bounds_program_and_file_sections_and_exempts_nobits_payload() {
        let mut bytes = minimal_elf();
        bytes.resize(128, 0);
        put64(&mut bytes, 32, 64);
        put16(&mut bytes, 54, 56);
        put16(&mut bytes, 56, 1);
        put32(&mut bytes, 64, 1);
        put64(&mut bytes, 72, 120);
        put64(&mut bytes, 96, 8);
        put64(&mut bytes, 104, 8);
        assert!(validate_elf_image(&bytes).is_ok());
        put64(&mut bytes, 72, u64::MAX);
        assert!(validate_elf_image(&bytes).is_err());
        let mut bytes = minimal_elf();
        bytes.resize(208, 0);
        put64(&mut bytes, 40, 64);
        put16(&mut bytes, 58, 64);
        put16(&mut bytes, 60, 2);
        put32(&mut bytes, 132, 1);
        put64(&mut bytes, 152, 192);
        put64(&mut bytes, 160, 16);
        assert!(validate_elf_image(&bytes).is_ok());
        put64(&mut bytes, 160, 17);
        assert!(validate_elf_image(&bytes).is_err());
        put32(&mut bytes, 132, 8);
        put64(&mut bytes, 160, 4096);
        assert!(validate_elf_image(&bytes).is_ok());
        put32(&mut bytes, 168, 2);
        assert!(validate_elf_image(&bytes).is_err());
    }

    #[test]
    fn fatbin_rejects_truncation_bad_versions_names_and_payload_extents() {
        let valid = minimal_fatbin();
        for length in 4..valid.len() {
            assert!(validate_image(&valid[..length]).is_err());
        }
        for (offset, value) in [(4, 2), (6, 15), (18, 2), (20, 63)] {
            let mut bytes = valid.clone();
            bytes[offset] = value;
            assert!(validate_image(&bytes).is_err());
        }
        for offset in [8, 24] {
            let mut bytes = valid.clone();
            put64(&mut bytes, offset, u64::MAX);
            assert!(validate_image(&bytes).is_err());
        }
        let mut bytes = valid.clone();
        put32(&mut bytes, 48, u32::MAX);
        put32(&mut bytes, 52, 4);
        assert!(validate_image(&bytes).is_err());
        let mut bytes = valid.clone();
        put32(&mut bytes, 32, 65);
        put64(&mut bytes, 72, 128);
        assert!(validate_image(&bytes).is_err());
        let mut bytes = valid;
        put64(&mut bytes, 56, 0x8000);
        assert!(validate_image(&bytes).is_err());
    }
}

#[cfg(test)]
mod transfer_order_tests {
    use super::order_pageable_copy;
    use std::cell::{Cell, RefCell};

    #[test]
    fn pageable_copy_is_recorded_then_waited_before_compute_can_consume_it() {
        let fence = Cell::new(false);
        let transfer = Cell::new(false);
        let calls = RefCell::new(Vec::new());
        order_pageable_copy(
            &fence,
            &transfer,
            || {
                calls.borrow_mut().push("copy");
                0
            },
            || {
                calls.borrow_mut().push("record_default");
                0
            },
            || {
                calls.borrow_mut().push("wait_owned");
                0
            },
        )
        .unwrap();
        assert_eq!(
            calls.borrow().as_slice(),
            ["copy", "record_default", "wait_owned"]
        );
        assert!(!fence.get());
        assert!(!transfer.get());
    }

    #[test]
    fn missing_copy_ordering_edge_poison_is_sticky_after_any_failed_call() {
        for fail in 0..3 {
            let fence = Cell::new(false);
            let transfer = Cell::new(false);
            let calls = RefCell::new(Vec::new());
            let result = order_pageable_copy(
                &fence,
                &transfer,
                || {
                    calls.borrow_mut().push(0);
                    i32::from(fail == 0)
                },
                || {
                    calls.borrow_mut().push(1);
                    i32::from(fail == 1)
                },
                || {
                    calls.borrow_mut().push(2);
                    i32::from(fail == 2)
                },
            );
            assert!(result.is_err());
            assert_eq!(calls.borrow().as_slice(), &(0..=fail).collect::<Vec<_>>());
            assert!(fence.get());
            assert!(transfer.get());
            // Even an ordinary successful compute fence cannot prove an
            // unrecorded/unwaited default-stream DMA complete.
            fence.set(false);
            calls.borrow_mut().clear();
            assert!(
                order_pageable_copy(
                    &fence,
                    &transfer,
                    || {
                        calls.borrow_mut().push(0);
                        0
                    },
                    || {
                        calls.borrow_mut().push(1);
                        0
                    },
                    || {
                        calls.borrow_mut().push(2);
                        0
                    },
                )
                .is_err()
            );
            assert!(calls.borrow().is_empty());
            assert!(transfer.get());
        }
    }
}

impl KernelArena {
    pub fn create(device: i32) -> Result<Self, ApiError> {
        let started = Instant::now();
        let context = Context::create(device)?;
        let mut stream = std::ptr::null_mut();
        // SAFETY: Initialized current context and valid output; flag1 is nonblocking.
        check(
            // SAFETY: Current context, valid output pointer, nonblocking flag.
            unsafe { (context.driver.stream_create)(&mut stream, 1) },
            "cuStreamCreate",
        )?;
        let mut owned = Self {
            context,
            allocations: Vec::new(),
            reuse_pool: Vec::new(),
            reuse_pool_cap: None,
            reuse_pool_receipt: ReusePoolSnapshot::default(),
            modules: Vec::new(),
            kernel_loads: Vec::new(),
            initialization_timing: std::cell::Cell::new(InitializationTiming::default()),
            staging_io: std::cell::Cell::new(StagingIoTiming::default()),
            graphs: Vec::new(),
            executables: Vec::new(),
            stream,
            captured: false,
            closed: false,
            completion: std::ptr::null_mut(),
            transfer: std::ptr::null_mut(),
            timing: [std::ptr::null_mut(); 2],
            fence_failed: std::cell::Cell::new(false),
            transfer_order_failed: std::cell::Cell::new(false),
        };
        // SAFETY: Owned arena already exists, so any event creation error has an
        // explicit cleanup owner. All four events belong to this private context.
        unsafe {
            check(
                (owned.context.driver.event_create)(&mut owned.completion, 2),
                "cuEventCreate fence",
            )?;
            check(
                (owned.context.driver.event_create)(&mut owned.transfer, 2),
                "cuEventCreate HtoD transfer",
            )?;
            for event in &mut owned.timing {
                check(
                    (owned.context.driver.event_create)(event, 0),
                    "cuEventCreate timing",
                )?;
            }
        }
        owned.initialization_timing.set(InitializationTiming {
            context_creation_s: started.elapsed().as_secs_f64(),
            ..InitializationTiming::default()
        });
        Ok(owned)
    }

    pub fn staging_io_timing(&self) -> StagingIoTiming {
        self.staging_io.get()
    }

    pub fn initialization_timing(&self) -> InitializationTiming {
        self.initialization_timing.get()
    }

    pub fn kernel_loads(&self) -> &[KernelLoad] {
        &self.kernel_loads
    }

    pub fn module_load_route(&self, module: usize) -> Result<&'static str, ApiError> {
        self.kernel_loads
            .get(module)
            .map(|load| load.route)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "module index"))
    }

    fn current_device(&self) -> Result<i32, ApiError> {
        if self.closed || self.captured {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "resource query requires an uncaptured live arena",
            ));
        }
        type Current = unsafe extern "system" fn(*mut Handle) -> Status;
        type Device = unsafe extern "system" fn(*mut i32) -> Status;
        let mut current = std::ptr::null_mut();
        let mut device = 0;
        // SAFETY: Both functions write one scalar of the declared CUDA ABI type.
        unsafe {
            let get_current: Current = self.symbol(b"cuCtxGetCurrent\0")?;
            check(get_current(&mut current), "cuCtxGetCurrent resource query")?;
            if current != self.context.raw {
                return Err(ApiError::new(
                    ErrorCode::NativeFailure,
                    "current CUDA context differs from owned arena",
                ));
            }
            let get_device: Device = self.symbol(b"cuCtxGetDevice\0")?;
            check(get_device(&mut device), "cuCtxGetDevice")?;
        }
        Ok(device)
    }

    /// L2 capacity in bytes on this arena's current device (zero if it has no L2).
    pub fn l2_cache_bytes(&self) -> Result<usize, ApiError> {
        const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: i32 = 38;
        type Attribute = unsafe extern "system" fn(*mut i32, i32, i32) -> Status;
        let device = self.current_device()?;
        let mut bytes = 0;
        // SAFETY: cuDeviceGetAttribute writes one int for the live CUdevice.
        unsafe {
            let attribute: Attribute = self.symbol(b"cuDeviceGetAttribute\0")?;
            check(
                attribute(&mut bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device),
                "cuDeviceGetAttribute L2_CACHE_SIZE",
            )?;
        }
        usize::try_from(bytes)
            .map_err(|_| ApiError::new(ErrorCode::NativeFailure, "negative CUDA L2 cache size"))
    }

    /// Read only from this live arena's current context. No allocation, launch,
    /// synchronization of foreign contexts, or device selection is performed.
    pub fn resource_snapshot(&self) -> Result<DeviceResources, ApiError> {
        type Name = unsafe extern "system" fn(*mut std::ffi::c_char, i32, i32) -> Status;
        type Uuid = unsafe extern "system" fn(*mut [u8; 16], i32) -> Status;
        type Memory = unsafe extern "system" fn(*mut usize, *mut usize) -> Status;
        let device = self.current_device()?;
        let mut name = [0u8; 256];
        let mut uuid = [0u8; 16];
        let (mut free, mut total) = (0, 0);
        // SAFETY: Exact documented CUDA Driver C ABI, scalar output storage and
        // bounded name/UUID buffers. Library and private context stay owned.
        unsafe {
            let get_name: Name = self.symbol(b"cuDeviceGetName\0")?;
            let get_uuid: Uuid = self.symbol(b"cuDeviceGetUuid_v2\0")?;
            let memory: Memory = self.symbol(b"cuMemGetInfo_v2\0")?;
            check(
                get_name(name.as_mut_ptr().cast(), name.len() as i32, device),
                "cuDeviceGetName",
            )?;
            check(get_uuid(&mut uuid, device), "cuDeviceGetUuid_v2")?;
            check(memory(&mut free, &mut total), "cuMemGetInfo_v2")?;
        }
        let end = name.iter().position(|&c| c == 0).ok_or_else(|| {
            ApiError::new(ErrorCode::NativeFailure, "unterminated CUDA device name")
        })?;
        if total == 0 || free > total {
            return Err(ApiError::new(
                ErrorCode::NativeFailure,
                "invalid CUDA memory observation",
            ));
        }
        let mut identity = String::from("GPU-");
        use std::fmt::Write;
        for (i, byte) in uuid.iter().enumerate() {
            if [4, 6, 8, 10].contains(&i) {
                identity.push('-');
            }
            write!(identity, "{byte:02x}").expect("String formatting");
        }
        Ok(DeviceResources {
            device_ordinal: device,
            device_name: String::from_utf8_lossy(&name[..end]).into_owned(),
            device_uuid: identity,
            free_bytes: free,
            total_bytes: total,
            kernel_loads: self.kernel_loads.clone(),
        })
    }

    unsafe fn symbol<T: Copy>(&self, name: &[u8]) -> Result<T, ApiError> {
        // SAFETY: Every caller supplies the documented Driver API function ABI.
        unsafe {
            self.context
                .driver
                ._library
                .get::<T>(name)
                .map(|s| *s)
                .map_err(|e| ApiError::new(ErrorCode::Unsupported, e.to_string()))
        }
    }

    #[doc(hidden)]
    pub fn pinned_upload_buffer(&self, bytes: usize) -> Result<PinnedUploadBuffer, ApiError> {
        let started = Instant::now();
        if self.closed || self.captured || bytes == 0 || bytes > isize::MAX as usize {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "invalid pinned upload buffer",
            ));
        }
        self.synchronize()?;
        let mut pointer = std::ptr::null_mut();
        // SAFETY: The current owned context receives a writable pointer output
        // for exactly bytes page-locked host bytes. Flags0 uses cached memory.
        let status = unsafe { (self.context.driver.host_allocate)(&mut pointer, bytes, 0) };
        if status != 0 {
            if !pointer.is_null() {
                self.fence_failed.set(true);
                self.transfer_order_failed.set(true);
                std::mem::forget(Rc::clone(&self.context));
                super::QUARANTINED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                return Err(unknown_transfer());
            }
            check(status, "cuMemHostAlloc phase buffer")?;
        }
        if pointer.is_null() {
            return Err(ApiError::new(
                ErrorCode::NativeFailure,
                "CUDA returned a null host allocation",
            ));
        }
        // SAFETY: CUDA returned exactly bytes writable host memory. Initialize
        // it before exposing any safe Rust byte slice; no DMA exists yet.
        unsafe { std::ptr::write_bytes(pointer.cast::<u8>(), 0, bytes) };
        let mut timing = self.initialization_timing.get();
        timing.allocation_s += started.elapsed().as_secs_f64();
        self.initialization_timing.set(timing);
        Ok(PinnedUploadBuffer {
            context: Rc::clone(&self.context),
            pointer: pointer.cast(),
            bytes,
            poisoned: std::cell::Cell::new(false),
        })
    }

    /// Complete an async transfer before permitting the pinned host buffer to
    /// be filled again or released. A failure retains both source and target.
    #[doc(hidden)]
    pub fn write_pinned(
        &self,
        index: usize,
        offset: usize,
        buffer: &PinnedUploadBuffer,
        used: usize,
    ) -> Result<(), ApiError> {
        let started = Instant::now();
        if self.transfer_order_failed.get() || buffer.poisoned.get() {
            return Err(unknown_transfer());
        }
        if self.closed
            || self.captured
            || !Rc::ptr_eq(&self.context, &buffer.context)
            || buffer.pointer.is_null()
        {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "pinned upload owner mismatch",
            ));
        }
        let target = self.allocations.get(index).ok_or_else(|| {
            ApiError::new(ErrorCode::InvalidInput, "pinned upload allocation index")
        })?;
        let end = offset.checked_add(used).ok_or_else(|| {
            ApiError::new(ErrorCode::InvalidInput, "pinned upload range overflow")
        })?;
        if end > target.bytes || used > buffer.bytes {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "pinned upload range outside allocation",
            ));
        }
        if used == 0 {
            return Ok(());
        }
        let pointer = target.ptr.checked_add(offset as u64).ok_or_else(|| {
            ApiError::new(ErrorCode::InvalidInput, "pinned device pointer overflow")
        })?;
        // SAFETY: Source is initialized page-locked host memory. Both exact
        // extents and the ordered stream remain owned through the fence below.
        let status = unsafe {
            (self.context.driver.copy_from_pinned)(
                pointer,
                buffer.pointer.cast(),
                used,
                self.stream,
            )
        };
        if status != 0 {
            buffer.poisoned.set(true);
            self.transfer_order_failed.set(true);
            self.fence_failed.set(true);
            return Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                format!(
                    "cuMemcpyHtoDAsync pinned upload failed with CUDA status {status}; allocations retained"
                ),
            ));
        }
        if let Err(error) = self.synchronize() {
            buffer.poisoned.set(true);
            self.transfer_order_failed.set(true);
            self.fence_failed.set(true);
            return Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                format!("pinned upload completion unconfirmed: {error}"),
            ));
        }
        let mut timing = self.initialization_timing.get();
        timing.allocation_s += started.elapsed().as_secs_f64();
        self.initialization_timing.set(timing);
        Ok(())
    }

    /// Stage host input and order its device completion before later work on
    /// the nonblocking arena stream. This does not allocate device storage.
    fn copy_from_host_ordered(&self, pointer: DevicePtr, bytes: &[u8]) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        if self.transfer.is_null() {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "missing HtoD transfer event",
            ));
        }
        type Copy = unsafe extern "system" fn(DevicePtr, *const c_void, usize) -> Status;
        // SAFETY: This is the documented CUDA Driver ABI; the library remains
        // owned by the live current context throughout all three ordered calls.
        let copy: Copy = unsafe { self.symbol(b"cuMemcpyHtoD_v2\0")? };
        order_pageable_copy(
            &self.fence_failed,
            &self.transfer_order_failed,
            || {
                // SAFETY: The caller admitted this owned allocation's exact
                // extent. Pageable input remains live until CUDA stages it.
                let clock = Instant::now();
                // SAFETY: Exact admitted allocation extent and live pageable source as above.
                let status = unsafe { copy(pointer, bytes.as_ptr().cast(), bytes.len()) };
                let mut io = self.staging_io.get();
                io.host_to_device_seconds += clock.elapsed().as_secs_f64();
                self.staging_io.set(io);
                status
            },
            || {
                // SAFETY: The owned event is recorded after the preceding copy
                // on the same legacy default stream used by cuMemcpyHtoD_v2.
                unsafe { (self.context.driver.event_record)(self.transfer, std::ptr::null_mut()) }
            },
            || {
                // SAFETY: This live nonblocking stream waits for that event's
                // latest record. Later event records cannot change this wait.
                unsafe { (self.context.driver.stream_wait_event)(self.stream, self.transfer, 0) }
            },
        )
    }

    /// Allocate an input array and order its upload on this owned context.
    /// Empty logical arrays retain one nonnull sentinel byte.
    pub fn upload(&mut self, bytes: &[u8]) -> Result<usize, ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured || self.closed {
            return Err(ApiError::new(ErrorCode::InvalidInput, "arena not mutable"));
        }
        let started = Instant::now();
        let allocation = self.acquire_allocation(bytes.len(), "cuMemAlloc")?;
        let ptr = allocation.ptr;
        let index = self.allocations.len();
        self.allocations.push(allocation);
        self.copy_from_host_ordered(ptr, bytes)?;
        let mut timing = self.initialization_timing.get();
        timing.allocation_s += started.elapsed().as_secs_f64();
        self.initialization_timing.set(timing);
        Ok(index)
    }

    /// Allocate resident storage and zero it on the arena's ordered stream.
    /// No equally sized host staging buffer is allocated or transferred.
    pub fn allocate_zeroed(&mut self, bytes: usize) -> Result<usize, ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured || self.closed {
            return Err(ApiError::new(ErrorCode::InvalidInput, "arena not mutable"));
        }
        let started = Instant::now();
        let allocation = self.acquire_allocation(bytes, "cuMemAlloc zeroed")?;
        let index = self.allocations.len();
        self.allocations.push(allocation);
        self.zero(index)?;
        let mut timing = self.initialization_timing.get();
        timing.allocation_s += started.elapsed().as_secs_f64();
        self.initialization_timing.set(timing);
        Ok(index)
    }

    /// Reuse the best-fitting pooled buffer when the pool is enabled; otherwise
    /// allocate. Only a real `cuMemAlloc` counts as a device allocation.
    fn acquire_allocation(&mut self, bytes: usize, what: &str) -> Result<Allocation, ApiError> {
        let capacity = bytes.max(1);
        if let Some(cap) = self.reuse_pool_cap {
            if let Some(index) = best_fit(self.reuse_pool.iter().map(|v| v.capacity), capacity) {
                let mut allocation = self.reuse_pool.swap_remove(index);
                allocation.bytes = bytes;
                self.reuse_pool_receipt.reused_allocations += 1;
                return Ok(allocation);
            }
            self.trim_reuse_pool(cap.saturating_sub(capacity))?;
            if self.allocated_capacity_bytes().saturating_add(capacity) > cap {
                return Err(ApiError::new(
                    ErrorCode::InvalidInput,
                    "resident allocation capacity exceeds device cap",
                ));
            }
        }
        let started = Instant::now();
        let mut ptr = 0;
        // SAFETY: The current owned context has a writable pointer output and
        // capacity is nonzero. No retired graph references this new allocation.
        check(unsafe { (self.context.driver.allocate)(&mut ptr, capacity) }, what)?;
        let mut io = self.staging_io.get();
        io.device_allocate_seconds += started.elapsed().as_secs_f64();
        io.device_allocations += 1;
        self.staging_io.set(io);
        if self.reuse_pool_cap.is_some() {
            self.reuse_pool_receipt.allocated_growth_bytes += capacity;
        }
        Ok(Allocation {
            context: Rc::clone(&self.context),
            ptr,
            bytes,
            capacity,
        })
    }

    /// Device capacity held by live allocations plus the reuse pool.
    pub fn allocated_capacity_bytes(&self) -> usize {
        self.allocations
            .iter()
            .chain(&self.reuse_pool)
            .fold(0usize, |n, allocation| n.saturating_add(allocation.capacity))
    }

    /// Change the cap only when consuming an already fenced Direct owner.
    /// Unused buffers are explicitly freed if a smaller cap requires it.
    #[doc(hidden)]
    pub fn configure_reuse_pool(&mut self, cap: usize) -> Result<(), ApiError> {
        self.reuse_pool_cap = Some(cap);
        self.trim_reuse_pool(cap)?;
        if self.allocated_capacity_bytes() > cap {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "live resident capacity exceeds device cap",
            ));
        }
        Ok(())
    }

    fn trim_reuse_pool(&mut self, cap: usize) -> Result<(), ApiError> {
        while self.allocated_capacity_bytes() > cap && !self.reuse_pool.is_empty() {
            let index = self
                .reuse_pool
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| v.capacity)
                .map(|(i, _)| i)
                .expect("nonempty pool");
            let capacity = self.reuse_pool[index].capacity;
            self.reuse_pool[index].release()?;
            self.reuse_pool.swap_remove(index);
            self.reuse_pool_receipt.evicted_bytes += capacity;
            self.reuse_pool_receipt.memory_pressure_evictions += 1;
        }
        Ok(())
    }

    /// Receipt of the reuse pool; `None` until `configure_reuse_pool` enables it.
    #[doc(hidden)]
    pub fn reuse_pool_snapshot(&self) -> Option<ReusePoolSnapshot> {
        self.reuse_pool_cap.map(|_| ReusePoolSnapshot {
            capacity_bytes: self.allocated_capacity_bytes(),
            pooled_bytes: self.reuse_pool.iter().map(|v| v.capacity).sum(),
            ..self.reuse_pool_receipt
        })
    }

    /// Retire setup-only scratch without destroying the propagation graphs.
    ///
    /// # Safety
    /// No retained graph, descriptor or future launch may reference the suffix.
    /// All prior uses are fenced here before any allocation is released.
    #[doc(hidden)]
    pub unsafe fn release_setup_transient(&mut self, keep: usize) -> Result<(), ApiError> {
        if self.closed || self.captured || keep > self.allocations.len() {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "invalid setup retirement",
            ));
        }
        if self.fence_failed.get() {
            return Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                "previous fence failed; resource quarantine required",
            ));
        }
        self.synchronize()?;
        while self.allocations.len() > keep {
            if self.reuse_pool_cap.is_some() {
                self.reuse_pool
                    .push(self.allocations.pop().expect("validated setup suffix"));
                continue;
            }
            let allocation = self.allocations.last_mut().expect("validated setup suffix");
            // SAFETY: The successful fence completed every suffix allocation use;
            // the caller guarantees retained graphs never reference this suffix.
            check(
                // SAFETY: Prior uses are fenced and retained graphs omit this suffix.
                unsafe { (self.context.driver.free)(allocation.ptr) },
                "cuMemFree setup retirement",
            )?;
            allocation.ptr = 0;
            self.allocations.pop();
        }
        Ok(())
    }

    pub fn pointer(&self, index: usize) -> Result<u64, ApiError> {
        self.allocations
            .get(index)
            .map(|a| a.ptr)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))
    }
    /// Internal library calls must bind to this arena's ordered stream. The
    /// caller retains the arena and fences before releasing library resources.
    #[doc(hidden)]
    pub fn library_stream(&self) -> Result<*mut c_void, ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured || self.closed {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "arena not available to external library",
            ));
        }
        Ok(self.stream)
    }

    pub fn bytes(&self, index: usize) -> Result<usize, ApiError> {
        self.allocations
            .get(index)
            .map(|a| a.bytes)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))
    }

    pub fn write(&self, index: usize, bytes: &[u8]) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        self.synchronize()?;
        let a = self
            .allocations
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))?;
        if bytes.len() != a.bytes {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "write length differs",
            ));
        }
        self.copy_from_host_ordered(a.ptr, bytes)
    }

    /// Update an admitted logical prefix of owned storage.
    pub fn write_prefix(&self, index: usize, bytes: &[u8]) -> Result<(), ApiError> {
        if self.closed || self.captured || self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        let a = self
            .allocations
            .get(index)
            .ok_or_else(|| image_error("prefix allocation index"))?;
        checked_prefix(a.bytes, bytes.len())?;
        self.synchronize()?;
        self.copy_from_host_ordered(a.ptr, bytes)
    }
    /// Read an admitted logical prefix after the stream completes.
    pub fn read_prefix(&self, index: usize, used: usize) -> Result<Vec<u8>, ApiError> {
        if self.closed || self.captured || self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        let a = self
            .allocations
            .get(index)
            .ok_or_else(|| image_error("prefix allocation index"))?;
        checked_prefix(a.bytes, used)?;
        self.synchronize()?;
        a.copy_prefix_completed(used, Some(&self.staging_io))
    }

    pub fn zero(&self, index: usize) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        let a = self
            .allocations
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))?;
        if a.bytes == 0 {
            return Ok(());
        }
        // SAFETY: All previous and following work uses this ordered owned stream.
        check(
            unsafe { (self.context.driver.memset)(a.ptr, 0, a.bytes, self.stream) },
            "cuMemsetD8Async reset",
        )
    }

    pub fn read(&self, index: usize) -> Result<Vec<u8>, ApiError> {
        self.synchronize()?;
        self.allocations
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))?
            .copy_completed(Some(&self.staging_io))
    }

    /// Read an allocation after a caller-owned completion fence.
    ///
    /// # Safety
    /// The caller must have successfully fenced this arena's stream after all
    /// launches and transfers, and must submit no writes until this read returns.
    pub unsafe fn read_completed(&self, index: usize) -> Result<Vec<u8>, ApiError> {
        if self.closed || self.captured || self.fence_failed.get()
            || self.transfer_order_failed.get()
        {
            return Err(unknown_transfer());
        }
        self.allocations
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "allocation index"))?
            .copy_completed(Some(&self.staging_io))
    }

    /// Canonical FP64 readback into one aligned, fallibly allocated output.
    /// Kept crate-private: callers retain their existing admission and finite-value checks.
    pub(crate) fn read_f64(&self, index: usize) -> Result<Vec<f64>, ApiError> {
        self.synchronize()?;
        let allocation = self
            .allocations
            .get(index)
            .ok_or_else(|| image_error("allocation index"))?;
        let host_clock = Instant::now();
        let mut result = allocate_f64_readback(allocation.bytes)?;
        let mut io = self.staging_io.get();
        io.readback_host_allocation_seconds += host_clock.elapsed().as_secs_f64();
        self.staging_io.set(io);
        if allocation.bytes != 0 {
            let copy_clock = Instant::now();
            // SAFETY: synchronize completed this arena's stream. The live allocation
            // has exactly allocation.bytes bytes; result is initialized, aligned f64
            // storage of exactly that byte length. Every f64 bit pattern is valid.
            check(
                // SAFETY: See the completed, exact-length aligned output contract above.
                unsafe {
                    (allocation.context.driver.copy_to_host)(
                        result.as_mut_ptr().cast(),
                        allocation.ptr,
                        allocation.bytes,
                    )
                },
                "cuMemcpyDtoH f64",
            )?;
            let mut io = self.staging_io.get();
            io.device_to_host_seconds += copy_clock.elapsed().as_secs_f64();
            self.staging_io.set(io);
        }
        Ok(result)
    }

    /// Preserve the historical deadline for every existing arena caller.
    pub fn synchronize(&self) -> Result<(), ApiError> {
        self.synchronize_with_timeout(std::time::Duration::from_secs(60))
    }

    /// Fence this owned stream with an explicit, finite work-derived deadline.
    /// Failure retains the same unknown-completion and quarantine semantics.
    pub fn synchronize_with_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<(), ApiError> {
        if timeout.is_zero() {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "zero CUDA fence timeout",
            ));
        }
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "capture must end before fencing",
            ));
        }
        if self.completion.is_null() {
            return Ok(());
        }
        type Query = unsafe extern "system" fn(Handle) -> Status;
        // SAFETY: Record after every preceding operation on the only owned stream.
        // Polling avoids an unbounded blocking driver wait. A failed fence keeps
        // resources quarantined; it never authorizes freeing live allocations.
        unsafe {
            let query: Query = self.symbol(b"cuEventQuery\0")?;
            let result = (self.context.driver.event_record)(self.completion, self.stream);
            if result != 0 {
                self.fence_failed.set(true);
                return check(result, "cuEventRecord fence");
            }
            let start = std::time::Instant::now();
            loop {
                let status = query(self.completion);
                if status == 0 {
                    self.fence_failed.set(false);
                    return Ok(());
                }
                if status != 600 {
                    self.fence_failed.set(true);
                    return check(status, "cuEventQuery fence");
                }
                let elapsed = start.elapsed();
                if elapsed > timeout {
                    self.fence_failed.set(true);
                    return Err(ApiError::new(
                        ErrorCode::UnknownCompletion,
                        "CUDA fence deadline exceeded; resources retained",
                    ));
                }
                // Short graph tails normally finish within this bounded
                // window. Avoid adding a scheduler sleep to their completion
                // latency, then retain the existing low-CPU wait for long work.
                if elapsed < std::time::Duration::from_millis(8) {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(100));
                }
            }
        }
    }

    pub fn begin_timing(&self) -> Result<(), ApiError> {
        self.synchronize()?;
        // SAFETY: Timing event0 precedes the measured kernels on this same stream.
        check(
            unsafe { (self.context.driver.event_record)(self.timing[0], self.stream) },
            "cuEventRecord start",
        )
    }

    pub fn finish_timing(&self) -> Result<f64, ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        type Elapsed = unsafe extern "system" fn(*mut f32, Handle, Handle) -> Status;
        // SAFETY: End event is ordered after kernels; successful explicit fence
        // proves both events completed before elapsed-time readback.
        unsafe {
            check(
                (self.context.driver.event_record)(self.timing[1], self.stream),
                "cuEventRecord end",
            )?;
            self.synchronize()?;
            let elapsed: Elapsed = self.symbol(b"cuEventElapsedTime\0")?;
            let mut ms = 0.;
            check(
                elapsed(&mut ms, self.timing[0], self.timing[1]),
                "cuEventElapsedTime",
            )?;
            Ok(f64::from(ms) / 1000.)
        }
    }

    // Only the canonical sibling may invoke this route. Never consult AOT mappings.
    pub(crate) fn load_fixed_ptx(&mut self, ptx: &'static str) -> Result<usize, ApiError> {
        self.load_selected(None, Some(ptx), "ptx_jit", Instant::now())
    }

    pub fn load_ptx(&mut self, ptx: &str) -> Result<usize, ApiError> {
        let started = Instant::now();
        // Exact text identity gates embedded selection for every module,
        // including the independent scene setup module.
        self.load_selected(
            aot_image_for(ptx, ahead_of_time::MODULES),
            Some(ptx),
            "embedded_fatbinary",
            started,
        )
    }

    /// Load a bounded native companion first, retaining its PTX retry source.
    /// An exact embedded pair preserves the original PTX bytes; otherwise an
    /// uncompressed fatbin supplies its own bounded PTX entry. A bare cubin
    /// cannot promise a PTX retry when no source pair is available.
    pub fn load_image(&mut self, image: &[u8]) -> Result<usize, ApiError> {
        self.load_image_with_ptx_fallback(image, None)
    }

    /// A native cubin may retain its explicit companion source for retry.
    pub fn load_image_with_ptx_fallback(
        &mut self,
        image: &[u8],
        fallback: Option<&str>,
    ) -> Result<usize, ApiError> {
        let started = Instant::now();
        if !validate_image(image)? {
            let ptx =
                std::str::from_utf8(image).map_err(|_| image_error("unrecognized CUDA image"))?;
            return self.load_selected(
                aot_image_for(ptx, ahead_of_time::MODULES),
                Some(ptx),
                "embedded_fatbinary",
                started,
            );
        }
        let source = ahead_of_time::MODULES
            .iter()
            .find_map(|(source, embedded)| (*embedded == image).then_some(*source));
        if let Some(source) = source {
            return self.load_selected(
                aot_image_for(source, ahead_of_time::MODULES),
                Some(source),
                "embedded_fatbinary",
                started,
            );
        }
        self.load_selected(
            Some(image),
            fatbin_ptx(image)?.or(fallback),
            "native_image",
            started,
        )
    }

    fn load_selected(
        &mut self,
        image: Option<&[u8]>,
        ptx: Option<&str>,
        native_route: &'static str,
        started: Instant,
    ) -> Result<usize, ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured || self.closed {
            return Err(ApiError::new(ErrorCode::InvalidInput, "arena not mutable"));
        }
        let text = ptx
            .map(std::ffi::CString::new)
            .transpose()
            .map_err(|_| ApiError::new(ErrorCode::InvalidInput, "PTX contains NUL"))?;
        type Load = unsafe extern "system" fn(*mut Handle, *const c_void) -> Status;
        let mut module = std::ptr::null_mut();
        let forced = image.is_some()
            && std::env::var_os("METACLAW_CUDA_FORCE_AOT_LOAD_FAILURE")
                .is_some_and(|value| value == "1");
        // SAFETY: Each image was structurally bounded or embedded at build
        // time; PTX is NUL terminated. Inputs remain live through synchronous
        // loading. Only a successful candidate becomes an owned module.
        let (route, aot_failure_status) = unsafe {
            let load: Load = self.symbol(b"cuModuleLoadData\0")?;
            let mut attempt = |native| {
                if native && forced {
                    return 200;
                }
                let data = if native {
                    image.expect("selected native image").as_ptr().cast()
                } else {
                    text.as_ref().expect("retained PTX source").as_ptr().cast()
                };
                let mut candidate = std::ptr::null_mut();
                let status = load(&mut candidate, data);
                if status == 0 {
                    module = candidate;
                }
                status
            };
            if text.is_some() {
                let (route, failure) = load_with_fallback(image.is_some(), &mut attempt)?;
                (
                    if route == "embedded_fatbinary" {
                        native_route
                    } else {
                        route
                    },
                    failure,
                )
            } else {
                let status = attempt(true);
                if status != 0 {
                    return Err(ApiError::new(
                        ErrorCode::NativeFailure,
                        format!(
                            "cuModuleLoadData native image: CUDA driver status {status}; no retained PTX source for retry"
                        ),
                    ));
                }
                (native_route, None)
            }
        };
        self.kernel_loads.push(KernelLoad {
            module_index: self.modules.len(),
            route,
            aot_failure_status,
            aot_failure_forced: forced,
        });
        self.modules.push(module);
        let mut timing = self.initialization_timing.get();
        timing.module_load_s += started.elapsed().as_secs_f64();
        self.initialization_timing.set(timing);
        Ok(self.modules.len() - 1)
    }

    /// # Safety
    /// PTX entry must take exactly one device-pointer argument. Descriptor data
    /// must name only this arena's live allocations with validated lengths,
    /// nonaliasing write sets and indices. Dimensions must cover that kernel.
    pub unsafe fn launch_descriptor(
        &self,
        module: usize,
        name: &str,
        descriptor: usize,
        count: usize,
    ) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if count == 0 || count > u32::MAX as usize {
            return Err(ApiError::new(ErrorCode::InvalidInput, "kernel count"));
        }
        let module = *self
            .modules
            .get(module)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "module index"))?;
        let name = std::ffi::CString::new(name)
            .map_err(|_| ApiError::new(ErrorCode::InvalidInput, "kernel name"))?;
        let mut descriptor = self.pointer(descriptor)?;
        let mut parameters = [(&mut descriptor as *mut u64).cast::<c_void>()];
        let mut function = std::ptr::null_mut();
        type Get = unsafe extern "system" fn(*mut Handle, Handle, *const i8) -> Status;
        type Launch = unsafe extern "system" fn(
            Handle,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            Handle,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> Status;
        // SAFETY: Reviewed caller supplies exact kernel ABI and owned descriptor.
        // CUDA copies the parameter value before this synchronous API returns.
        unsafe {
            let get: Get = self.symbol(b"cuModuleGetFunction\0")?;
            let launch: Launch = self.symbol(b"cuLaunchKernel\0")?;
            let started = Instant::now();
            check(
                get(&mut function, module, name.as_ptr()),
                "cuModuleGetFunction",
            )?;
            let mut timing = self.initialization_timing.get();
            timing.kernel_resolution_s += started.elapsed().as_secs_f64();
            self.initialization_timing.set(timing);
            check(
                launch(
                    function,
                    count.div_ceil(256) as u32,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    /// Launch with by-value parameters. `image` is the kernel's complete
    /// parameter buffer: every parameter is bound at the offset and size the
    /// driver reports (`cuFuncGetParamInfo`), which must exactly tile `image`.
    ///
    /// # Safety
    /// `image` must be the exact parameter ABI of the PTX entry, naming only this
    /// arena's live allocations with validated lengths, nonaliasing write sets
    /// and indices. `block` threads per block; the grid covers `count` threads.
    pub unsafe fn launch_value(
        &self,
        module: usize,
        name: &str,
        image: &[u64],
        count: usize,
        block: u32,
    ) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if count == 0 || count > u32::MAX as usize || block == 0 || block > 1024 || image.is_empty()
        {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "kernel launch shape",
            ));
        }
        let module = *self
            .modules
            .get(module)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "module index"))?;
        let name = std::ffi::CString::new(name)
            .map_err(|_| ApiError::new(ErrorCode::InvalidInput, "kernel name"))?;
        let mut function = std::ptr::null_mut();
        type Get = unsafe extern "system" fn(*mut Handle, Handle, *const i8) -> Status;
        type Info = unsafe extern "system" fn(Handle, usize, *mut usize, *mut usize) -> Status;
        type Launch = unsafe extern "system" fn(
            Handle,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            u32,
            Handle,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> Status;
        let bytes = std::mem::size_of_val(image);
        let base = image.as_ptr().cast::<u8>();
        // SAFETY: Reviewed caller supplies the exact kernel ABI. Every bound
        // parameter lies inside `image`, which outlives this synchronous call;
        // CUDA copies parameter values before cuLaunchKernel returns.
        unsafe {
            let get: Get = self.symbol(b"cuModuleGetFunction\0")?;
            let info: Info = self.symbol(b"cuFuncGetParamInfo\0")?;
            let launch: Launch = self.symbol(b"cuLaunchKernel\0")?;
            let started = Instant::now();
            check(
                get(&mut function, module, name.as_ptr()),
                "cuModuleGetFunction",
            )?;
            let mut parameters = Vec::new();
            let mut covered = 0;
            loop {
                let (mut offset, mut size) = (0usize, 0usize);
                let status = info(function, parameters.len(), &mut offset, &mut size);
                // CUDA_ERROR_INVALID_VALUE: the index is past the last parameter.
                if status == 1 && !parameters.is_empty() {
                    break;
                }
                check(status, "cuFuncGetParamInfo")?;
                if offset != covered || size == 0 || offset + size > bytes || parameters.len() >= 64
                {
                    return Err(ApiError::new(
                        ErrorCode::InvalidInput,
                        "kernel parameter image ABI",
                    ));
                }
                covered = offset + size;
                parameters.push(base.add(offset).cast_mut().cast::<c_void>());
            }
            if covered != bytes {
                return Err(ApiError::new(
                    ErrorCode::InvalidInput,
                    "kernel parameter image size",
                ));
            }
            let mut timing = self.initialization_timing.get();
            timing.kernel_resolution_s += started.elapsed().as_secs_f64();
            self.initialization_timing.set(timing);
            check(
                launch(
                    function,
                    count.div_ceil(block as usize) as u32,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    self.stream,
                    parameters.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    pub fn begin_capture(&mut self) -> Result<(), ApiError> {
        self.synchronize()?;
        type Begin = unsafe extern "system" fn(Handle, u32) -> Status;
        // SAFETY: No work pending; thread-local capture mode1 on our own stream.
        unsafe {
            let begin: Begin = self.symbol(b"cuStreamBeginCapture_v2\0")?;
            check(begin(self.stream, 1), "cuStreamBeginCapture")?;
        }
        self.captured = true;
        Ok(())
    }

    pub fn end_capture(&mut self) -> Result<usize, ApiError> {
        if !self.captured {
            return Err(ApiError::new(ErrorCode::InvalidInput, "no capture"));
        }
        type End = unsafe extern "system" fn(Handle, *mut Handle) -> Status;
        type Instantiate = unsafe extern "system" fn(*mut Handle, Handle, u64) -> Status;
        let mut graph = std::ptr::null_mut();
        let mut executable = std::ptr::null_mut();
        // SAFETY: Matching own-stream capture; handles remain owned until explicit close.
        unsafe {
            let end: End = self.symbol(b"cuStreamEndCapture\0")?;
            let status = end(self.stream, &mut graph);
            self.captured = false;
            check(status, "cuStreamEndCapture")?;
            self.graphs.push(graph);
            let instantiate: Instantiate = self.symbol(b"cuGraphInstantiateWithFlags\0")?;
            check(
                instantiate(&mut executable, graph, 0),
                "cuGraphInstantiateWithFlags",
            )?;
        }
        self.executables.push(executable);
        Ok(self.executables.len() - 1)
    }

    pub fn replay(&self, index: usize) -> Result<(), ApiError> {
        if self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        let graph = *self
            .executables
            .get(index)
            .ok_or_else(|| ApiError::new(ErrorCode::InvalidInput, "graph index"))?;
        type Launch = unsafe extern "system" fn(Handle, Handle) -> Status;
        // SAFETY: The graph was captured using only this arena's live resources.
        unsafe {
            let launch: Launch = self.symbol(b"cuGraphLaunch\0")?;
            check(launch(graph, self.stream), "cuGraphLaunch")
        }
    }

    /// Number of owned allocations; an internal resident owner can retain its
    /// immutable/common prefix when replacing a mode's graph and scratch.
    #[doc(hidden)]
    pub fn allocation_count(&self) -> usize {
        self.allocations.len()
    }

    /// Fence and retire graphs and the allocation suffix, retaining this exact
    /// context, loaded modules, stream and events for the next request forward.
    /// A failed fence keeps all resources owned and forbids reuse.
    #[doc(hidden)]
    pub fn release_transient(&mut self, keep: usize) -> Result<(), ApiError> {
        if self.closed || self.captured || keep > self.allocations.len() {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "invalid resident retirement",
            ));
        }
        if self.fence_failed.get() {
            return Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                "previous fence failed; resource quarantine required",
            ));
        }
        self.synchronize()?;
        type Destroy = unsafe extern "system" fn(Handle) -> Status;
        // SAFETY: The successful fence ended every graph/allocation use. The
        // exact owned handles remain retained until each destroy succeeds.
        unsafe {
            let destroy_exec: Destroy = self.symbol(b"cuGraphExecDestroy\0")?;
            let destroy_graph: Destroy = self.symbol(b"cuGraphDestroy\0")?;
            while let Some(&v) = self.executables.last() {
                check(destroy_exec(v), "cuGraphExecDestroy resident retirement")?;
                self.executables.pop();
            }
            while let Some(&v) = self.graphs.last() {
                check(destroy_graph(v), "cuGraphDestroy resident retirement")?;
                self.graphs.pop();
            }
        }
        while self.allocations.len() > keep {
            if self.reuse_pool_cap.is_some() {
                self.reuse_pool
                    .push(self.allocations.pop().expect("validated allocation suffix"));
                continue;
            }
            let allocation = self
                .allocations
                .last_mut()
                .expect("validated allocation suffix");
            let free_clock = Instant::now();
            // SAFETY: All work using this uniquely owned allocation is fenced.
            check(
                // SAFETY: The successful fence ended this owned allocation's uses.
                unsafe { (self.context.driver.free)(allocation.ptr) },
                "cuMemFree resident retirement",
            )?;
            let mut io = self.staging_io.get();
            io.device_free_seconds += free_clock.elapsed().as_secs_f64();
            io.device_frees += 1;
            self.staging_io.set(io);
            allocation.ptr = 0;
            self.allocations.pop();
        }
        if self.reuse_pool_cap.is_some() {
            self.reuse_pool_receipt.retirement_fence_verified = true;
        }
        Ok(())
    }

    fn close_inner(&mut self) -> Result<(), ApiError> {
        if self.closed {
            return Ok(());
        }
        if self.fence_failed.get() {
            return Err(ApiError::new(
                ErrorCode::UnknownCompletion,
                "previous fence failed; resource quarantine required",
            ));
        }
        if self.captured {
            self.end_capture()?;
        }
        self.synchronize()?;
        type Destroy = unsafe extern "system" fn(Handle) -> Status;
        // SAFETY: Explicit fence succeeded. Destroy dependent graphs/modules and
        // allocations before stream/context; no host pointer aliases escape.
        unsafe {
            let destroy_exec: Destroy = self.symbol(b"cuGraphExecDestroy\0")?;
            let destroy_graph: Destroy = self.symbol(b"cuGraphDestroy\0")?;
            let unload: Destroy = self.symbol(b"cuModuleUnload\0")?;
            while let Some(&v) = self.executables.last() {
                check(destroy_exec(v), "cuGraphExecDestroy")?;
                self.executables.pop();
            }
            while let Some(&v) = self.graphs.last() {
                check(destroy_graph(v), "cuGraphDestroy")?;
                self.graphs.pop();
            }
            while let Some(&v) = self.modules.last() {
                check(unload(v), "cuModuleUnload")?;
                self.modules.pop();
            }
        }
        while let Some(v) = self.allocations.pop() {
            v.close()?;
        }
        while let Some(v) = self.reuse_pool.pop() {
            v.close()?;
        }
        // SAFETY: Fence already succeeded; events no longer guard live work.
        for event in self
            .timing
            .iter_mut()
            .chain(std::iter::once(&mut self.completion))
            .chain(std::iter::once(&mut self.transfer))
        {
            if !event.is_null() {
                check(
                    // SAFETY: The successful fence ended all uses of this owned event.
                    unsafe { (self.context.driver.event_destroy)(*event) },
                    "cuEventDestroy kernel arena",
                )?;
                *event = std::ptr::null_mut();
            }
        }
        // SAFETY: All submitted work fenced and dependent resources released.
        check(
            // SAFETY: Stream work was fenced and all dependent resources released.
            unsafe { (self.context.driver.stream_destroy)(self.stream) },
            "cuStreamDestroy",
        )?;
        self.stream = std::ptr::null_mut();
        let context = Rc::get_mut(&mut self.context)
            .ok_or_else(|| ApiError::new(ErrorCode::NativeFailure, "context still borrowed"))?;
        // SAFETY: All dependents were explicitly released and exclusive ownership
        // is now proven. Nulling the handle prevents destructor re-destruction.
        check(
            // SAFETY: Exclusive context ownership; every dependent was released.
            unsafe { (context.driver.context_destroy)(context.raw) },
            "cuCtxDestroy kernel arena",
        )?;
        context.raw = std::ptr::null_mut();
        self.closed = true;
        Ok(())
    }

    pub fn close(mut self) -> Result<(), ApiError> {
        self.close_inner()
    }

    /// Explicitly fence and destroy this arena's complete private context.
    /// Existing `close` callers retain per-resource retirement. This opt-in
    /// path is valid only when no dependent owner escaped the arena. CUDA
    /// context destruction releases its modules, streams, events and cuMemAlloc
    /// storage; graphs are retired explicitly because they can span contexts.
    pub fn close_owned_context(mut self) -> Result<(), ApiError> {
        if self.closed {
            return Ok(());
        }
        if self.fence_failed.get() || self.transfer_order_failed.get() {
            return Err(unknown_transfer());
        }
        if self.captured
            || Rc::weak_count(&self.context) != 0
            || Rc::strong_count(&self.context) != self.allocations.len() + 1
            || self.allocations.iter().any(|a| !Rc::ptr_eq(&a.context, &self.context))
        {
            return Err(ApiError::new(
                ErrorCode::InvalidInput,
                "context retirement requires an uncaptured, exclusively owned arena",
            ));
        }
        self.synchronize()?;
        type Destroy = unsafe extern "system" fn(Handle) -> Status;
        // SAFETY: The explicit fence ended all graph executions. Retain every
        // handle until its successful destroy, as in the existing close path.
        unsafe {
            let destroy_exec: Destroy = self.symbol(b"cuGraphExecDestroy\0")?;
            let destroy_graph: Destroy = self.symbol(b"cuGraphDestroy\0")?;
            while let Some(&v) = self.executables.last() {
                check(destroy_exec(v), "cuGraphExecDestroy context retirement")?;
                self.executables.pop();
            }
            while let Some(&v) = self.graphs.last() {
                check(destroy_graph(v), "cuGraphDestroy context retirement")?;
                self.graphs.pop();
            }
        }
        // SAFETY: Rc ownership above accounts for every reference and no weak
        // alias exists. All allocations use cuMemAlloc (not async/pool memory).
        // Successful cuCtxDestroy retires them and every context-owned handle.
        let status = unsafe { (self.context.driver.context_destroy)(self.context.raw) };
        if status != 0 {
            // A failed context destroy has unknown cleanup state. Prevent Drop
            // from attempting individual frees through possibly stale handles.
            self.fence_failed.set(true);
            return check(status, "cuCtxDestroy owned arena");
        }
        for allocation in &mut self.allocations {
            allocation.ptr = 0;
        }
        self.allocations.clear();
        Rc::get_mut(&mut self.context)
            .expect("exclusive context retirement was checked")
            .raw = std::ptr::null_mut();
        self.modules.clear();
        self.stream = std::ptr::null_mut();
        self.completion = std::ptr::null_mut();
        self.transfer = std::ptr::null_mut();
        self.timing.fill(std::ptr::null_mut());
        self.closed = true;
        Ok(())
    }
}

impl Drop for KernelArena {
    fn drop(&mut self) {
        if self.close_inner().is_err() {
            // Preserve the actual library/context/allocation ownership if fencing
            // or release fails. No successful cleanup is reported for this path.
            for allocation in self.allocations.drain(..) {
                std::mem::forget(allocation);
            }
            for allocation in self.reuse_pool.drain(..) {
                std::mem::forget(allocation);
            }
            std::mem::forget(Rc::clone(&self.context));
            super::QUARANTINED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

fn check(status: Status, operation: &str) -> Result<(), ApiError> {
    if status == 0 {
        Ok(())
    } else {
        Err(ApiError::new(
            ErrorCode::NativeFailure,
            format!("{operation}: CUDA driver status {status}"),
        ))
    }
}

impl Driver {
    fn load(device_index: i32) -> Result<(Self, i32), ApiError> {
        #[cfg(windows)]
        let path = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| ApiError::new(ErrorCode::ResourceUnavailable, "SystemRoot unavailable"))?
            .join("System32/nvcuda.dll");
        #[cfg(not(windows))]
        let path = std::path::PathBuf::from("libcuda.so.1");
        // SAFETY: Loading only the OS-installed NVIDIA driver (absolute System32 on Windows).
        // Every copied symbol has the documented CUDA Driver API ABI and Library stays owned.
        unsafe {
            let library = Library::new(path)
                .map_err(|e| ApiError::new(ErrorCode::ResourceUnavailable, e.to_string()))?;
            macro_rules! symbol {
                ($name:literal,$ty:ty) => {
                    *library
                        .get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| ApiError::new(ErrorCode::Unsupported, e.to_string()))?
                };
            }
            let init = symbol!("cuInit", Init);
            let get = symbol!("cuDeviceGet", GetDevice);
            check(init(0), "cuInit")?;
            let mut device = 0;
            check(get(&mut device, device_index), "cuDeviceGet")?;
            let driver = Self {
                context_create: symbol!("cuCtxCreate_v2", ContextCreate),
                context_destroy: symbol!("cuCtxDestroy_v2", ContextDestroy),
                context_sync: symbol!("cuCtxSynchronize", ContextSync),
                allocate: symbol!("cuMemAlloc_v2", Allocate),
                free: symbol!("cuMemFree_v2", Free),
                stream_create: symbol!("cuStreamCreate", StreamCreate),
                stream_destroy: symbol!("cuStreamDestroy_v2", StreamDestroy),
                stream_wait_event: symbol!("cuStreamWaitEvent", StreamWaitEvent),
                event_create: symbol!("cuEventCreate", EventCreate),
                event_record: symbol!("cuEventRecord", EventRecord),
                event_sync: symbol!("cuEventSynchronize", EventSync),
                event_destroy: symbol!("cuEventDestroy_v2", EventDestroy),
                memset: symbol!("cuMemsetD8Async", Memset),
                copy_to_host: symbol!("cuMemcpyDtoH_v2", CopyToHost),
                host_allocate: symbol!("cuMemHostAlloc", HostAllocate),
                host_free: symbol!("cuMemFreeHost", HostFree),
                copy_from_pinned: symbol!("cuMemcpyHtoDAsync_v2", CopyFromPinned),
                _library: library,
            };
            Ok((driver, device))
        }
    }
}

struct Context {
    driver: Driver,
    raw: Handle,
}
impl Context {
    fn create(device: i32) -> Result<Rc<Self>, ApiError> {
        let (driver, device) = Driver::load(device)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: driver is initialized, device was obtained by cuDeviceGet, output is writable.
        check(
            // SAFETY: See the initialized device/output contract immediately above.
            unsafe { (driver.context_create)(&mut raw, 0, device) },
            "cuCtxCreate",
        )?;
        Ok(Rc::new(Self { driver, raw }))
    }

    fn close(mut self) -> Result<(), ApiError> {
        // SAFETY: Rc::try_unwrap at the call site proved there are no live
        // dependent streams, fences or allocations. Context remains current here.
        unsafe {
            check(
                (self.driver.context_sync)(),
                "cuCtxSynchronize before close",
            )?;
            check((self.driver.context_destroy)(self.raw), "cuCtxDestroy")?;
        }
        self.raw = std::ptr::null_mut();
        Ok(())
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        // SAFETY: Rc confines the private context and resources to its creating thread.
        // Pending tokens retain this context; synchronization precedes context destruction.
        unsafe {
            if (self.driver.context_sync)() == 0 {
                (self.driver.context_destroy)(self.raw);
            }
        }
    }
}

fn allocate_f64_readback(bytes: usize) -> Result<Vec<f64>, ApiError> {
    if !cfg!(target_endian = "little") || !bytes.is_multiple_of(8) {
        return Err(image_error(
            "FP64 readback requires little-endian aligned byte length",
        ));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(bytes / 8)
        .map_err(|_| image_error("FP64 readback host allocation refused"))?;
    output.resize(bytes / 8, 0.0);
    Ok(output)
}

#[cfg(test)]
mod typed_readback_tests {
    use super::allocate_f64_readback;
    #[test]
    fn rejects_shape_and_overflow_and_allocates_aligned_initialized_output() {
        assert!(allocate_f64_readback(7).is_err());
        assert!(allocate_f64_readback(usize::MAX - 7).is_err());
        assert!(allocate_f64_readback(0).unwrap().is_empty());
        let values = allocate_f64_readback(136).unwrap();
        assert_eq!(values.len(), 17);
        assert_eq!((values.as_ptr() as usize) % core::mem::align_of::<f64>(), 0);
        assert!(values.iter().all(|v| v.to_bits() == 0));
    }
}

fn checked_prefix(capacity: usize, used: usize) -> Result<(), ApiError> {
    if used > capacity {
        Err(image_error("logical prefix exceeds allocation"))
    } else {
        Ok(())
    }
}
struct Allocation {
    context: Rc<Context>,
    ptr: DevicePtr,
    bytes: usize,
    capacity: usize,
}
impl Allocation {
    fn copy_completed(
        &self,
        timing: Option<&std::cell::Cell<StagingIoTiming>>,
    ) -> Result<Vec<u8>, ApiError> {
        self.copy_prefix_completed(self.bytes, timing)
    }
    fn copy_prefix_completed(
        &self,
        used: usize,
        timing: Option<&std::cell::Cell<StagingIoTiming>>,
    ) -> Result<Vec<u8>, ApiError> {
        checked_prefix(self.bytes, used)?;
        if used == 0 {
            return Ok(Vec::new());
        }
        let host_clock = Instant::now();
        let mut result = Vec::new();
        result.try_reserve_exact(used).map_err(|_| {
            ApiError::new(
                ErrorCode::NativeFailure,
                "CUDA readback host allocation refused",
            )
        })?;
        result.resize(used, 0);
        if let Some(timing) = timing {
            let mut io = timing.get();
            io.readback_host_allocation_seconds += host_clock.elapsed().as_secs_f64();
            timing.set(io);
        }
        let copy_clock = Instant::now();
        // SAFETY: Called only after the event covering this allocation completes. The
        // output has exactly bytes writable u8s, ptr is this context's live allocation.
        check(
            // SAFETY: See the completed allocation and bounded writable output above.
            unsafe {
                (self.context.driver.copy_to_host)(result.as_mut_ptr().cast(), self.ptr, used)
            },
            "cuMemcpyDtoH",
        )?;
        if let Some(timing) = timing {
            let mut io = timing.get();
            io.device_to_host_seconds += copy_clock.elapsed().as_secs_f64();
            timing.set(io);
        }
        Ok(result)
    }
    fn release(&mut self) -> Result<(), ApiError> {
        // SAFETY: Completion has been established and this unique allocation is not exposed.
        check(unsafe { (self.context.driver.free)(self.ptr) }, "cuMemFree")?;
        self.ptr = 0;
        Ok(())
    }
    fn close(mut self) -> Result<(), ApiError> {
        self.release()
    }
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Allocation ownership is retained by InFlight until completion, or
            // leaked on failed completion. This fallback sees only completed resources.
            unsafe {
                (self.context.driver.free)(self.ptr);
            }
        }
    }
}

struct DriverFence {
    context: Rc<Context>,
    stream: Handle,
    event: Handle,
}
impl CompletionFence for DriverFence {
    fn wait(&mut self) -> Result<(), ApiError> {
        // SAFETY: event was recorded after the only async operation on this private
        // stream. Context, stream, event and allocation all remain retained.
        check(
            unsafe { (self.context.driver.event_sync)(self.event) },
            "cuEventSynchronize",
        )
    }
}
impl Drop for DriverFence {
    fn drop(&mut self) {
        // SAFETY: The owning InFlight has waited successfully before releasing this
        // fence. Failed fences quarantine the entire token instead of reaching Drop.
        unsafe {
            (self.context.driver.event_destroy)(self.event);
            (self.context.driver.stream_destroy)(self.stream);
        }
    }
}

#[derive(Debug, Serialize)]
pub struct DiagnosticReceipt {
    pub schema: &'static str,
    pub device_index: i32,
    pub bytes: usize,
    pub operation: &'static str,
    pub explicit_completion_verified: bool,
    pub host_copy_verified: bool,
    pub allocation_explicitly_freed: bool,
    pub context_explicitly_closed: bool,
    pub wall_s: f64,
    pub numerical_solver_run: bool,
}

/// Native explicit-fence diagnostic, selected separately from scientific execution.
/// Creates a private context; must be scheduled under the device owner's admission.
pub fn fence_diagnostic(device: i32, bytes: usize) -> Result<DiagnosticReceipt, ApiError> {
    if bytes == 0 || bytes > 16 * 1024 * 1024 {
        return Err(ApiError::invalid("diagnostic allocation must be 1..16 MiB"));
    }
    let start = Instant::now();
    let context = Context::create(device)?;
    let mut ptr = 0;
    let mut stream = std::ptr::null_mut();
    let mut event = std::ptr::null_mut();
    // SAFETY: Outputs are initialized distinct writable variables, all functions
    // act on the current private thread-confined context with checked byte counts.
    unsafe {
        check((context.driver.allocate)(&mut ptr, bytes), "cuMemAlloc")?;
        let allocation = Allocation {
            context: context.clone(),
            ptr,
            bytes,
            capacity: bytes,
        };
        check(
            (context.driver.stream_create)(&mut stream, 1),
            "cuStreamCreate",
        )?;
        if let Err(error) = check(
            (context.driver.event_create)(&mut event, 2),
            "cuEventCreate",
        ) {
            (context.driver.stream_destroy)(stream);
            return Err(error);
        }
        let fence = DriverFence {
            context: context.clone(),
            stream,
            event,
        };
        if let Err(error) = check(
            (context.driver.memset)(ptr, 0xA5, bytes, stream),
            "cuMemsetD8Async",
        ) {
            // Submission failure can still leave driver work: drain before any free.
            if (context.driver.context_sync)() != 0 {
                std::mem::forget(allocation);
                std::mem::forget(fence);
            }
            return Err(error);
        }
        if let Err(error) = check(
            (context.driver.event_record)(event, stream),
            "cuEventRecord",
        ) {
            if (context.driver.context_sync)() != 0 {
                std::mem::forget(allocation);
                std::mem::forget(fence);
            }
            return Err(error);
        }
        // Transfer all async resource ownership together; finish propagates native errors.
        let completed = InFlight::new(allocation, fence)
            .finish()
            .map_err(|failure| failure.error)?;
        let allocation = completed.into_resources();
        let values = allocation.copy_completed(None)?;
        if values.iter().any(|v| *v != 0xA5) {
            return Err(ApiError::new(
                ErrorCode::NativeFailure,
                "CUDA diagnostic copy differs",
            ));
        }
        allocation.close()?;
    }
    Rc::try_unwrap(context)
        .map_err(|_| {
            ApiError::new(
                ErrorCode::CleanupFailed,
                "CUDA diagnostic retained a dependent resource",
            )
        })?
        .close()?;
    Ok(DiagnosticReceipt {
        schema: "metaclaw.cuda.fence-diagnostic/1",
        device_index: device,
        bytes,
        operation: "native async memset + event fence + host copy",
        explicit_completion_verified: true,
        host_copy_verified: true,
        allocation_explicitly_freed: true,
        context_explicitly_closed: true,
        wall_s: start.elapsed().as_secs_f64(),
        numerical_solver_run: false,
    })
}

#[cfg(test)]
mod aot_tests {
    use super::{ahead_of_time, aot_image_for, load_with_fallback};

    #[test]
    fn rejected_fatbinary_retries_ptx_and_preserves_both_failures() {
        let mut attempts = Vec::new();
        let result = load_with_fallback(true, |embedded| {
            attempts.push(embedded);
            if embedded { 200 } else { 0 }
        });
        assert_eq!(result.unwrap(), ("ptx_jit_fallback", Some(200)));
        assert_eq!(attempts, [true, false]);
        let error =
            load_with_fallback(true, |embedded| if embedded { 200 } else { 218 }).unwrap_err();
        assert!(error.message.contains("218"));
        assert!(error.message.contains("200"));
    }

    #[test]
    fn successful_aot_and_plain_ptx_each_load_once() {
        for has_aot in [true, false] {
            let mut attempts = Vec::new();
            let result = load_with_fallback(has_aot, |embedded| {
                attempts.push(embedded);
                0
            })
            .unwrap();
            assert_eq!(attempts, [has_aot]);
            assert_eq!(
                result,
                (
                    if has_aot {
                        "embedded_fatbinary"
                    } else {
                        "ptx_jit"
                    },
                    None
                )
            );
        }
    }

    #[test]
    fn aot_selection_requires_every_original_ptx_byte() {
        const SOURCE: &str = ".version 7.8\n.target sm_89\n";
        const IMAGE: &[u8] = &[1, 2, 3];
        let modules = [(SOURCE, IMAGE)];
        assert_eq!(aot_image_for(SOURCE, &modules), Some(IMAGE));
        assert_eq!(
            aot_image_for(&SOURCE.replace("sm_89", "sm_90"), &modules),
            None
        );
        assert_eq!(aot_image_for(&SOURCE.replace('\n', "\r\n"), &modules), None);
        assert_eq!(
            aot_image_for(&(SOURCE.to_owned() + "// changed"), &modules),
            None
        );
        assert_eq!(aot_image_for("", &modules), None);
        assert_eq!(aot_image_for(SOURCE, &[]), None);
    }

    #[test]
    fn embedded_module_images_have_natural_header_alignment() {
        for (_, image) in ahead_of_time::MODULES {
            assert_eq!(image.as_ptr() as usize % 8, 0);
            assert!(!image.is_empty());
        }
    }
}

#[cfg(test)]
mod prefix_tests {
    #[test]
    fn exact_and_partial_prefixes_are_checked_before_allocation() {
        for (capacity, used, ok) in [
            (0, 0, true),
            (8, 0, true),
            (8, 7, true),
            (8, 8, true),
            (8, 9, false),
            (0, usize::MAX, false),
            (usize::MAX, usize::MAX, true),
        ] {
            assert_eq!(super::checked_prefix(capacity, used).is_ok(), ok);
        }
    }
}
