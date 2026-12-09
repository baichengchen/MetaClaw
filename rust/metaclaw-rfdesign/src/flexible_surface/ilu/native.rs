//! Audited static native boundary. No opaque pointer escapes this module.
//! Factors are thread confined and all vendor entrypoints are serialized.
use super::{C, CscMatrix, Error, Result, cancelled};
use serde::Serialize;
use std::{
    ffi::{CStr, c_char, c_void},
    marker::PhantomData,
    ptr::NonNull,
    rc::Rc,
    sync::Mutex,
};
static NATIVE: Mutex<()> = Mutex::new(());
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct AllocationReport {
    pub allocated_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub allocation_count: u64,
    pub used_nnz: u64,
    pub released_bytes: u64,
    pub remaining_allocations: u64,
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CloseReport {
    pub closed: bool,
    pub already_closed: bool,
    pub allocations: AllocationReport,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Complex {
    re: f64,
    im: f64,
}
unsafe extern "C" {
    fn metaclaw_superlu_factor(
        n: i32,
        nnz: i32,
        values: *mut Complex,
        rows: *mut i32,
        columns: *mut i32,
        fill: f64,
        pivot: f64,
        limit: u64,
        output: *mut *mut c_void,
        report: *mut AllocationReport,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn metaclaw_superlu_solve(
        handle: *mut c_void,
        rhs: *mut Complex,
        n: i32,
        report: *mut AllocationReport,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
    fn metaclaw_superlu_permutations(
        handle: *mut c_void,
        rows: *mut i32,
        columns: *mut i32,
        n: i32,
    ) -> i32;
    fn metaclaw_superlu_close(handle: *mut c_void, report: *mut AllocationReport) -> i32;
    fn metaclaw_superlu_abi() -> u32;
    fn metaclaw_superlu_live_owners() -> u64;
}
pub struct Factor {
    handle: Option<NonNull<c_void>>,
    n: usize,
    report: AllocationReport,
    _thread: PhantomData<Rc<()>>,
}
fn error_message(error: &[c_char; 256]) -> String {
    // SAFETY: Every C entry initializes and bounds this fixed output buffer,
    // and its final element is initially zero and never written nonzero.
    unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
pub fn live_owners() -> u64 {
    let _guard = NATIVE.lock().unwrap_or_else(|v| v.into_inner());
    // SAFETY: Read of vendor counter under the only native entrypoint lock.
    unsafe { metaclaw_superlu_live_owners() }
}
impl Factor {
    pub fn build(
        matrix: &CscMatrix,
        fill: usize,
        pivot: f64,
        limit: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Self> {
        cancelled(cancel)?;
        matrix.validate()?;
        if ![1, 2, 4, 8].contains(&fill) || ![0.1, 1.].contains(&pivot) {
            return Err(Error::domain("Unsupported original ILU native options"));
        }
        let mut values: Vec<Complex> = matrix
            .values
            .iter()
            .map(|v| Complex { re: v.0, im: v.1 })
            .collect();
        let mut rows: Vec<i32> = matrix.rows.iter().map(|v| *v as i32).collect();
        let mut columns: Vec<i32> = matrix.column_offsets.iter().map(|v| *v as i32).collect();
        let mut report = AllocationReport::default();
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; 256];
        let guard = NATIVE
            .lock()
            .map_err(|_| Error::numerical("SuperLU owner lock poisoned"))?;
        // SAFETY: ABI is a constant-returning function in the statically linked
        // source; no input or process-global external loader is involved.
        if unsafe { metaclaw_superlu_abi() } != 0x00060101 {
            return Err(Error::numerical("SuperLU static ABI identity mismatch"));
        }
        // SAFETY: Validated finite sorted CSC with i32-admitted lengths. Arrays
        // remain owned/alive for the entire synchronous call; C retains only
        // its own arena allocations. Longjmp stays inside the C call frame.
        let status = unsafe {
            metaclaw_superlu_factor(
                matrix.n as i32,
                values.len() as i32,
                values.as_mut_ptr(),
                rows.as_mut_ptr(),
                columns.as_mut_ptr(),
                fill as f64,
                pivot,
                limit as u64,
                &mut handle,
                &mut report,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        drop(guard);
        if status != 0 {
            return Err(Error::numerical(format!(
                "SuperLU factor status={status}: {}; allocated={}, remaining={}",
                error_message(&error),
                report.allocated_bytes,
                report.remaining_allocations
            )));
        }
        let handle = NonNull::new(handle)
            .ok_or_else(|| Error::numerical("Native factor success missing owner"))?;
        let mut result = Self {
            handle: Some(handle),
            n: matrix.n,
            report,
            _thread: PhantomData,
        };
        if cancel() {
            let receipt = result.close()?;
            return Err(Error {
                code: "cancelled",
                message: format!("ILU cancelled after native factor; explicit cleanup={receipt:?}"),
            });
        }
        Ok(result)
    }
    pub fn report(&self) -> AllocationReport {
        self.report
    }
    pub fn solve(&mut self, vector: &[C], cancel: &dyn Fn() -> bool) -> Result<Vec<C>> {
        cancelled(cancel)?;
        let handle = self
            .handle
            .ok_or_else(|| Error::domain("ILU factor is closed"))?;
        if vector.len() != self.n || vector.iter().any(|v| !v.finite()) {
            return Err(Error::domain("Invalid native ILU RHS"));
        }
        let mut rhs: Vec<Complex> = vector
            .iter()
            .map(|v| Complex { re: v.0, im: v.1 })
            .collect();
        let mut error = [0 as c_char; 256];
        let guard = NATIVE
            .lock()
            .map_err(|_| Error::numerical("SuperLU owner lock poisoned"))?;
        // SAFETY: Live unique owner, exact n-row mutable ABI buffer. C performs
        // a synchronous solve, retains no Rust memory, and bounds error output.
        let status = unsafe {
            metaclaw_superlu_solve(
                handle.as_ptr(),
                rhs.as_mut_ptr(),
                self.n as i32,
                &mut self.report,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        drop(guard);
        if status != 0 {
            let message = error_message(&error);
            let cleanup = self.close();
            return Err(Error::numerical(format!(
                "SuperLU solve status={status}: {message}; cleanup={cleanup:?}"
            )));
        }
        let values: Vec<C> = rhs.into_iter().map(|v| C(v.re, v.im)).collect();
        if values.iter().any(|v| !v.finite()) {
            let cleanup = self.close();
            return Err(Error::numerical(format!(
                "Nonfinite SuperLU inverse; cleanup={cleanup:?}"
            )));
        }
        cancelled(cancel)?;
        Ok(values)
    }
    pub fn permutations(&self) -> Result<(Vec<i32>, Vec<i32>)> {
        let handle = self
            .handle
            .ok_or_else(|| Error::domain("ILU factor is closed"))?;
        let mut row = vec![0; self.n];
        let mut column = vec![0; self.n];
        let _guard = NATIVE
            .lock()
            .map_err(|_| Error::numerical("SuperLU owner lock poisoned"))?;
        // SAFETY: Each output owns exactly n writable i32 entries; handle is
        // live and immutable under this lock. C copies no more than n entries.
        let status = unsafe {
            metaclaw_superlu_permutations(
                handle.as_ptr(),
                row.as_mut_ptr(),
                column.as_mut_ptr(),
                self.n as i32,
            )
        };
        if status != 0 {
            return Err(Error::numerical("SuperLU permutation readback failed"));
        }
        Ok((row, column))
    }
    pub fn close(&mut self) -> Result<CloseReport> {
        let Some(handle) = self.handle else {
            return Ok(CloseReport {
                closed: true,
                already_closed: true,
                allocations: self.report,
            });
        };
        let _guard = NATIVE.lock().unwrap_or_else(|v| v.into_inner());
        // SAFETY: This is the sole live owner and close is serialized. C frees
        // its tracked arena exactly once and never accesses Rust allocations.
        let status = unsafe { metaclaw_superlu_close(handle.as_ptr(), &mut self.report) };
        if status != 0 {
            return Err(Error::numerical(format!(
                "SuperLU close failed status={status}; owner retained"
            )));
        }
        self.handle = None;
        if self.report.allocated_bytes != 0 || self.report.remaining_allocations != 0 {
            return Err(Error::numerical(
                "SuperLU cleanup did not release all owned native allocations",
            ));
        }
        Ok(CloseReport {
            closed: true,
            already_closed: false,
            allocations: self.report,
        })
    }
}
impl Drop for Factor {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn allocation_abort_releases_partial_owner() {
        let matrix = CscMatrix {
            n: 2,
            column_offsets: vec![0, 2, 4],
            rows: vec![0, 1, 0, 1],
            values: vec![C(2., 0.), C(1., 0.), C(1., 0.), C(3., 0.)],
        };
        let before = live_owners();
        for limit in [1, 1000] {
            let failure = Factor::build(&matrix, 8, 1., limit, &|| false)
                .err()
                .unwrap();
            assert!(failure.message.contains("allocation limit exceeded"));
            assert!(failure.message.contains("allocated=0, remaining=0"));
            assert_eq!(live_owners(), before);
        }
    }
}
