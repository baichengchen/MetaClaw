//! Narrow cuBLAS128-bit complex LU ABI. All FFI stays here, with the owning
//! arena's stream, nonoverlapping column-major batches and explicit completion.
//! ABI: NVIDIA cuBLAS12.8.1, sections2.4 and2.8.3/2.8.4. getrf info is DEVICE;
//! getrs info is HOST. Pivoting remains enabled and no matrix inverse is formed.
use crate::driver::KernelArena;
use libloading::Library;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::whole_device::response::Complex64;
use std::{ffi::c_void, path::Path, ptr};
type Handle = *mut c_void;
type Status = i32;
type Create = unsafe extern "system" fn(*mut Handle) -> Status;
type Destroy = unsafe extern "system" fn(Handle) -> Status;
type SetStream = unsafe extern "system" fn(Handle, Handle) -> Status;
type SetWorkspace = unsafe extern "system" fn(Handle, *mut c_void, usize) -> Status;
type GetVersion = unsafe extern "system" fn(Handle, *mut i32) -> Status;
type Getrf = unsafe extern "system" fn(
    Handle,
    i32,
    *const *mut c_void,
    i32,
    *mut i32,
    *mut i32,
    i32,
) -> Status;
type Getrs = unsafe extern "system" fn(
    Handle,
    i32,
    i32,
    i32,
    *const *const c_void,
    i32,
    *const i32,
    *const *mut c_void,
    i32,
    *mut i32,
    i32,
) -> Status;
const LIBRARY_WORKSPACE: usize = 4 * 1024 * 1024;
fn error(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn check(status: Status, name: &str) -> Result<(), ApiError> {
    if status == 0 {
        Ok(())
    } else {
        Err(ApiError::new(
            ErrorCode::NativeFailure,
            format!("{name}: cuBLAS status {status}"),
        ))
    }
}
struct Blas {
    _library: Library,
    handle: Handle,
    destroy: Destroy,
    set_stream: SetStream,
    set_workspace: SetWorkspace,
    get_version: GetVersion,
    getrf: Getrf,
    getrs: Getrs,
}
impl Blas {
    fn load(path: &Path) -> Result<Self, ApiError> {
        if !path.is_absolute() || !path.is_file() {
            return Err(error("explicit installed cuBLAS library path required"));
        }
        // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR requires a native fully qualified
        // Windows path. A slash-separated path can load the root DLL but fail
        // dependency resolution; retain the resolved installed identity.
        let path = path.canonicalize().map_err(|e| error(e.to_string()))?;
        // SAFETY: Caller-selected absolute installed library, no PATH search for
        // its own identity. Windows resolves dependencies from that same folder
        // and the standard system locations, excluding the working directory.
        let library = unsafe {
            #[cfg(windows)]
            {
                Library::from(
                    libloading::os::windows::Library::load_with_flags(
                        &path,
                        0x00000100 | 0x00001000,
                    )
                    .map_err(|e| error(format!("{e:?}")))?,
                )
            }
            #[cfg(not(windows))]
            {
                Library::new(&path).map_err(|e| error(format!("{e:?}")))?
            }
        };
        // SAFETY: Each type is the documented NVIDIA C ABI; Library stays owned.
        unsafe {
            let create: Create = *library
                .get(b"cublasCreate_v2\0")
                .map_err(|e| error(e.to_string()))?;
            let mut result = Self {
                handle: ptr::null_mut(),
                destroy: *library
                    .get(b"cublasDestroy_v2\0")
                    .map_err(|e| error(e.to_string()))?,
                set_stream: *library
                    .get(b"cublasSetStream_v2\0")
                    .map_err(|e| error(e.to_string()))?,
                set_workspace: *library
                    .get(b"cublasSetWorkspace_v2\0")
                    .or_else(|_| library.get(b"cublasSetWorkspace\0"))
                    .map_err(|e| error(e.to_string()))?,
                get_version: *library
                    .get(b"cublasGetVersion_v2\0")
                    .map_err(|e| error(e.to_string()))?,
                getrf: *library
                    .get(b"cublasZgetrfBatched\0")
                    .map_err(|e| error(e.to_string()))?,
                getrs: *library
                    .get(b"cublasZgetrsBatched\0")
                    .map_err(|e| error(e.to_string()))?,
                _library: library,
            };
            check(create(&mut result.handle), "cublasCreate")?;
            Ok(result)
        }
    }
}
pub(super) fn required_bytes(n: usize, batch: usize) -> Result<usize, ApiError> {
    if n == 0 || n > 4096 || batch == 0 || batch > 16384 {
        return Err(error("invalid reduced LU rank/batch"));
    }
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| v.checked_add(20 * n + 20))
        .and_then(|v| v.checked_mul(batch))
        .and_then(|v| v.checked_add(LIBRARY_WORKSPACE))
        .ok_or_else(|| error("LU allocation overflow"))
}
fn complex_bytes(values: &[Complex64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.re.to_le_bytes().into_iter().chain(v.im.to_le_bytes()))
        .collect()
}
fn decode(values: &[u8]) -> Result<Vec<Complex64>, ApiError> {
    if !values.len().is_multiple_of(16) {
        return Err(error("invalid complex device output length"));
    }
    let mut result = Vec::with_capacity(values.len() / 16);
    for b in values.as_chunks::<16>().0 {
        let z = Complex64::new(
            f64::from_le_bytes(b[..8].try_into().expect("eight bytes")),
            f64::from_le_bytes(b[8..].try_into().expect("eight bytes")),
        );
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(error("nonfinite complex LU output"));
        }
        result.push(z);
    }
    Ok(result)
}
/// One thread-confined complete resource owner. A failed fence or library close
/// quarantines the handle/library/arena together; Drop never reports success.
pub(super) struct LuBatch {
    arena: Option<KernelArena>,
    blas: Option<Blas>,
    n: usize,
    capacity: usize,
    matrix: usize,
    rhs: usize,
    a_pointers: usize,
    b_pointers: usize,
    pivots: usize,
    info: usize,
    version: i32,
    bytes: usize,
    poisoned: bool,
}
impl LuBatch {
    pub(super) fn new(
        path: &Path,
        device: i32,
        n: usize,
        capacity: usize,
        cap: usize,
    ) -> Result<Self, ApiError> {
        let bytes = required_bytes(n, capacity)?;
        if bytes > cap {
            return Err(error("reduced LU allocation admission failed"));
        }
        let arena = KernelArena::create(device)?;
        let mut owned = Self {
            arena: Some(arena),
            blas: None,
            n,
            capacity,
            matrix: 0,
            rhs: 0,
            a_pointers: 0,
            b_pointers: 0,
            pivots: 0,
            info: 0,
            version: 0,
            bytes,
            poisoned: false,
        };
        owned.blas = Some(Blas::load(path)?);
        let arena = owned.arena.as_mut().expect("owned arena");
        let blas = owned.blas.as_ref().expect("owned library");
        let stream = arena.library_stream()?;
        // SAFETY: Handle and stream share the current owned context/thread.
        check(
            // SAFETY: The adjacent documented ABI uses the validated owned handle, buffers and stream.
            unsafe { (blas.set_stream)(blas.handle, stream) },
            "cublasSetStream",
        )?;
        let workspace = arena.upload(&vec![0; LIBRARY_WORKSPACE])?;
        // SAFETY: Aligned device allocation belongs to this arena, length fixed.
        check(
            // SAFETY: The adjacent documented ABI uses the validated owned handle, buffers and stream.
            unsafe {
                (blas.set_workspace)(
                    blas.handle,
                    arena.pointer(workspace)? as *mut c_void,
                    LIBRARY_WORKSPACE,
                )
            },
            "cublasSetWorkspace",
        )?;
        // SAFETY: Live handle and writable scalar output.
        check(
            // SAFETY: The adjacent documented ABI uses the validated owned handle, buffers and stream.
            unsafe { (blas.get_version)(blas.handle, &mut owned.version) },
            "cublasGetVersion",
        )?;
        owned.matrix = arena.upload(&vec![0; n * n * capacity * 16])?;
        owned.rhs = arena.upload(&vec![0; n * capacity * 16])?;
        let a = arena.pointer(owned.matrix)?;
        let b = arena.pointer(owned.rhs)?;
        let ap: Vec<u8> = (0..capacity)
            .flat_map(|i| (a + (i * n * n * 16) as u64).to_le_bytes())
            .collect();
        let bp: Vec<u8> = (0..capacity)
            .flat_map(|i| (b + (i * n * 16) as u64).to_le_bytes())
            .collect();
        owned.a_pointers = arena.upload(&ap)?;
        owned.b_pointers = arena.upload(&bp)?;
        owned.pivots = arena.upload(&vec![0; n * capacity * 4])?;
        owned.info = arena.upload(&vec![0; capacity * 4])?;
        arena.synchronize()?;
        Ok(owned)
    }
    pub(super) fn version(&self) -> i32 {
        self.version
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        self.bytes
    }
    /// Column-major matrices; contiguous RHS vectors. The original CUDA
    /// unresolved-pivot check uses8eps*infinity_norm of each unfactored matrix.
    pub(super) fn solve(
        &mut self,
        matrices: &[Complex64],
        rhs: &[Complex64],
        batch: usize,
    ) -> Result<Vec<Complex64>, ApiError> {
        if self.poisoned || self.arena.is_none() {
            return Err(error("reduced LU owner is closed or poisoned"));
        }
        if batch == 0
            || batch > self.capacity
            || matrices.len() != self.n * self.n * batch
            || rhs.len() != self.n * batch
            || matrices
                .iter()
                .chain(rhs)
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(error("invalid reduced LU input"));
        }
        self.poisoned = true;
        let result = self.solve_inner(matrices, rhs, batch);
        if result.is_ok() {
            self.poisoned = false;
        }
        result
    }
    fn solve_inner(
        &self,
        matrices: &[Complex64],
        rhs: &[Complex64],
        batch: usize,
    ) -> Result<Vec<Complex64>, ApiError> {
        let arena = self.arena.as_ref().expect("live arena");
        let blas = self.blas.as_ref().expect("live handle");
        let mut a = complex_bytes(matrices);
        a.resize(self.n * self.n * self.capacity * 16, 0);
        let mut b = complex_bytes(rhs);
        b.resize(self.n * self.capacity * 16, 0);
        arena.write(self.matrix, &a)?;
        arena.write(self.rhs, &b)?;
        // SAFETY: Device pointer arrays cover distinct n*n column-major matrices;
        // pivot/info arrays cover n*batch and batch signed32-bit elements.
        check(
            // SAFETY: The adjacent documented ABI uses the validated owned handle, buffers and stream.
            unsafe {
                (blas.getrf)(
                    blas.handle,
                    self.n as i32,
                    arena.pointer(self.a_pointers)? as *const *mut c_void,
                    self.n as i32,
                    arena.pointer(self.pivots)? as *mut i32,
                    arena.pointer(self.info)? as *mut i32,
                    batch as i32,
                )
            },
            "cublasZgetrfBatched",
        )?;
        let info = arena.read(self.info)?;
        if info[..batch * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| i32::from_le_bytes(*b) != 0)
        {
            return Err(error("singular CUDA reduced factorization"));
        }
        let lu = decode(&arena.read(self.matrix)?)?;
        for k in 0..batch {
            let matrix = &matrices[k * self.n * self.n..(k + 1) * self.n * self.n];
            let norm = (0..self.n)
                .map(|i| {
                    (0..self.n)
                        .map(|j| matrix[i + j * self.n].norm())
                        .sum::<f64>()
                })
                .fold(0f64, f64::max);
            if !norm.is_finite() {
                return Err(error("nonfinite CUDA shifted norm"));
            }
            if (0..self.n).any(|i| {
                lu[k * self.n * self.n + i + i * self.n].norm() <= 8. * f64::EPSILON * norm
            }) {
                return Err(error("numerically unresolved CUDA reduced response"));
            }
        }
        let mut info = 0i32;
        // SAFETY: Same owned LU/pivots and distinct n*1 RHS matrices. CUBLAS_OP_N
        // is0, info is a HOST scalar as required by getrs (unlike getrf).
        check(
            // SAFETY: The adjacent documented ABI uses the validated owned handle, buffers and stream.
            unsafe {
                (blas.getrs)(
                    blas.handle,
                    0,
                    self.n as i32,
                    1,
                    arena.pointer(self.a_pointers)? as *const *const c_void,
                    self.n as i32,
                    arena.pointer(self.pivots)? as *const i32,
                    arena.pointer(self.b_pointers)? as *const *mut c_void,
                    self.n as i32,
                    &mut info,
                    batch as i32,
                )
            },
            "cublasZgetrsBatched",
        )?;
        if info != 0 {
            return Err(error("invalid CUDA reduced solve parameter"));
        }
        let mut result = decode(&arena.read(self.rhs)?)?;
        result.truncate(batch * self.n);
        Ok(result)
    }
    fn close_inner(&mut self) -> Result<(), ApiError> {
        if let Some(arena) = &self.arena {
            arena.synchronize()?;
        }
        if let Some(blas) = self.blas.as_mut() {
            // SAFETY: Explicit successful arena fence ended every library call.
            check(unsafe { (blas.destroy)(blas.handle) }, "cublasDestroy")?;
            blas.handle = ptr::null_mut();
            self.blas = None;
        }
        if let Some(arena) = self.arena.take() {
            arena.close()?;
        }
        Ok(())
    }
    pub(super) fn close(mut self) -> Result<(), ApiError> {
        self.close_inner()
    }
}
impl Drop for LuBatch {
    fn drop(&mut self) {
        if self.close_inner().is_err() {
            if let Some(v) = self.blas.take() {
                std::mem::forget(v);
            }
            if let Some(v) = self.arena.take() {
                std::mem::forget(v);
            }
            crate::QUARANTINED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_and_complex_layout_are_explicit_without_native_loading() {
        assert!(required_bytes(0, 1).is_err());
        assert!(required_bytes(4097, 1).is_err());
        assert!(required_bytes(4, 0).is_err());
        assert_eq!(
            required_bytes(4, 3).unwrap(),
            LIBRARY_WORKSPACE + 3 * (16 * 16 + 80 + 20)
        );
        let v = [Complex64::new(1.25, -0.3), Complex64::new(-2., 4.)];
        assert_eq!(decode(&complex_bytes(&v)).unwrap(), v);
        assert!(decode(&[0; 15]).is_err());
        assert!(decode(&complex_bytes(&[Complex64::new(f64::NAN, 0.)])).is_err());
        assert!(Blas::load(Path::new("relative.dll")).is_err());
        assert!(LuBatch::new(Path::new("unused"), 0, 4, 3, 0).is_err());
    }
}
