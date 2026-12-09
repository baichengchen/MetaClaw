//! Windows-only native worker binary boundary. No arbitrary-process attachment.
//! CreateProcessW starts suspended; Job assignment precedes ResumeThread.
//! Handles stay owned, and explicit wait/Job-empty checks produce cleanup proof.
use serde::Serialize;
use std::{
    ffi::c_void,
    mem::{size_of, zeroed},
    path::Path,
    ptr::null_mut,
    time::{Duration, Instant},
};
type Handle = *mut c_void;
#[link(name = "iphlpapi")]
unsafe extern "system" {
    fn GetExtendedTcpTable(
        table: *mut c_void,
        size: *mut u32,
        order: i32,
        family: u32,
        class: u32,
        reserved: u32,
    ) -> u32;
}
#[repr(C)]
#[derive(Default)]
struct FileTime {
    low: u32,
    high: u32,
}
#[repr(C)]
struct Startup {
    cb: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    xsize: u32,
    ysize: u32,
    xchars: u32,
    ychars: u32,
    fill: u32,
    flags: u32,
    show: u16,
    reserved2_size: u16,
    reserved2: *mut u8,
    input: Handle,
    output: Handle,
    error: Handle,
}
#[repr(C)]
struct ProcessInfo {
    process: Handle,
    thread: Handle,
    pid: u32,
    tid: u32,
}
#[repr(C)]
struct BasicLimits {
    process_time: i64,
    job_time: i64,
    flags: u32,
    min_working: usize,
    max_working: usize,
    active: u32,
    affinity: usize,
    priority: u32,
    scheduling: u32,
}
#[repr(C)]
struct IoCounters {
    read_ops: u64,
    write_ops: u64,
    other_ops: u64,
    read_bytes: u64,
    write_bytes: u64,
    other_bytes: u64,
}
#[repr(C)]
struct ExtendedLimits {
    basic: BasicLimits,
    io: IoCounters,
    process_memory: usize,
    job_memory: usize,
    peak_process: usize,
    peak_job: usize,
}
#[repr(C)]
struct Accounting {
    user: i64,
    kernel: i64,
    period_user: i64,
    period_kernel: i64,
    faults: u32,
    total: u32,
    active: u32,
    terminated: u32,
}
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateJobObjectW(attributes: *mut c_void, name: *const u16) -> Handle;
    fn SetInformationJobObject(job: Handle, class: u32, data: *const c_void, size: u32) -> i32;
    fn QueryInformationJobObject(
        job: Handle,
        class: u32,
        data: *mut c_void,
        size: u32,
        returned: *mut u32,
    ) -> i32;
    fn CreateProcessW(
        application: *const u16,
        command: *mut u16,
        pa: *mut c_void,
        ta: *mut c_void,
        inherit: i32,
        flags: u32,
        environment: *mut c_void,
        cwd: *const u16,
        startup: *mut Startup,
        info: *mut ProcessInfo,
    ) -> i32;
    fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
    fn ResumeThread(thread: Handle) -> u32;
    fn GetProcessTimes(
        process: Handle,
        creation: *mut FileTime,
        exit: *mut FileTime,
        kernel: *mut FileTime,
        user: *mut FileTime,
    ) -> i32;
    fn QueryFullProcessImageNameW(
        process: Handle,
        flags: u32,
        path: *mut u16,
        size: *mut u32,
    ) -> i32;
    fn GetExitCodeProcess(process: Handle, code: *mut u32) -> i32;
    fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
    fn TerminateProcess(process: Handle, code: u32) -> i32;
    fn TerminateJobObject(job: Handle, code: u32) -> i32;
    fn CloseHandle(handle: Handle) -> i32;
    fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
    fn GetDiskFreeSpaceExW(
        directory: *const u16,
        available: *mut u64,
        total: *mut u64,
        free: *mut u64,
    ) -> i32;
}
fn error(label: &str) -> String {
    format!("{label}: {}", std::io::Error::last_os_error())
}
fn wide(value: &str) -> Result<Vec<u16>, String> {
    if value.contains('\0') {
        return Err("NUL in native path".into());
    }
    Ok(value.encode_utf16().chain(Some(0)).collect())
}
struct OwnedHandle(Handle);
impl Drop for OwnedHandle {
    fn drop(&mut self) {
        // SAFETY: This type is constructed only from a unique successful Win32 handle.
        unsafe {
            CloseHandle(self.0);
        }
    }
}
fn identity(handle: Handle, pid: u32) -> Result<Identity, String> {
    let (mut creation, mut exit, mut kernel, mut user) = (
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
        FileTime::default(),
    );
    // SAFETY: Caller retains a live owned/read-only process handle; outputs are distinct initialized structs.
    if unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        return Err(error("GetProcessTimes"));
    }
    let mut path = vec![0u16; 32768];
    let mut len = path.len() as u32;
    // SAFETY: Buffer is writable for len UTF-16 units; process handle remains live.
    if unsafe { QueryFullProcessImageNameW(handle, 0, path.as_mut_ptr(), &mut len) } == 0 {
        return Err(error("QueryFullProcessImageNameW"));
    }
    path.truncate(len as usize);
    Ok(Identity {
        pid,
        creation_filetime_ticks: (u64::from(creation.high) << 32) | u64::from(creation.low),
        executable: String::from_utf16(&path).map_err(|e| e.to_string())?,
    })
}
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Identity {
    pub pid: u32,
    pub creation_filetime_ticks: u64,
    pub executable: String,
}
#[cfg(test)]
pub fn protected_identity(pid: u32) -> Result<Identity, String> {
    // SAFETY: Read-only query access, no mutation/signal rights, known protected PID.
    let handle = unsafe { OpenProcess(0x1000, 0, pid) };
    if handle.is_null() {
        return Err(error("Protected process read-only open"));
    }
    let handle = OwnedHandle(handle);
    identity(handle.0, pid)
}
/// Preserve an existing protected process without making a historical PID a
/// prerequisite on another machine. Access/identity errors remain failures;
/// only documented ERROR_INVALID_PARAMETER for an absent PID yields None.
pub fn protected_identity_if_present(pid: u32) -> Result<Option<Identity>, String> {
    if pid == 0 {
        return Err("Zero protected PID refused".into());
    }
    // SAFETY: limited read-only identity query, no control or signal rights.
    let handle = unsafe { OpenProcess(0x1000, 0, pid) };
    if handle.is_null() {
        let e = std::io::Error::last_os_error();
        return if e.raw_os_error() == Some(87) {
            Ok(None)
        } else {
            Err(format!("Protected process read-only open: {e}"))
        };
    }
    let handle = OwnedHandle(handle);
    identity(handle.0, pid).map(Some)
}
pub fn available_disk_bytes(path: &Path) -> Result<u64, String> {
    let path = wide(path.to_str().ok_or("Invalid output directory")?)?;
    let (mut available, mut total, mut free) = (0, 0, 0);
    // SAFETY: Existing directory, terminated string and distinct writable u64 outputs.
    if unsafe { GetDiskFreeSpaceExW(path.as_ptr(), &mut available, &mut total, &mut free) } == 0 {
        return Err(error("GetDiskFreeSpaceExW"));
    }
    Ok(available)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn windows_x64_abi_layouts() {
        assert_eq!(size_of::<Startup>(), 104);
        assert_eq!(size_of::<ProcessInfo>(), 24);
        assert_eq!(size_of::<BasicLimits>(), 64);
        assert_eq!(size_of::<ExtendedLimits>(), 144);
        assert_eq!(size_of::<Accounting>(), 48);
        assert_eq!(size_of::<FileTime>(), 8);
    }
    #[test]
    fn admission_failure_fences_new_suspended_inert_process() {
        let executable = std::env::current_exe().unwrap();
        let mut observed = None;
        let result = Owner::spawn_with_admission(
            &executable,
            49191,
            executable.parent().unwrap(),
            |identity| {
                observed = Some(identity.clone());
                Err("inert fixture durable arm refused".into())
            },
        );
        let error = match result {
            Err(e) => e,
            Ok(owner) => {
                owner.close_wait(Duration::from_secs(1)).unwrap();
                panic!("Refused admission resumed child")
            }
        };
        let raw = error.split_once("explicit_startup_cleanup=").unwrap().1;
        let receipt: serde_json::Value = serde_json::from_str(raw).unwrap();
        assert_eq!(receipt["cleanup_verified"], true);
        assert_eq!(receipt["vendor_resumed"], false);
        assert_eq!(receipt["active_job_processes"], 0);
        assert!(protected_identity(observed.unwrap().pid).is_err());
    }
    #[test]
    fn admission_panic_is_fenced_before_resuming_inert_process() {
        let executable = std::env::current_exe().unwrap();
        let mut pid = 0;
        let result = Owner::spawn_with_admission(
            &executable,
            49192,
            executable.parent().unwrap(),
            |identity| {
                pid = identity.pid;
                panic!("inert before-resume fault")
            },
        );
        let error = match result {
            Err(e) => e,
            Ok(owner) => {
                owner.close_wait(Duration::from_secs(1)).unwrap();
                panic!("Panicking admission resumed child")
            }
        };
        assert!(error.contains("callback panicked"));
        assert!(error.contains("\"cleanup_verified\":true"));
        assert!(protected_identity(pid).is_err());
    }
}
#[derive(Debug, Serialize)]
pub struct Closure {
    pub child_exited: bool,
    pub active_job_processes: u32,
    pub forced_owned_job_termination: bool,
    pub exit_code: Option<u32>,
}
pub struct Owner {
    process: OwnedHandle,
    job: OwnedHandle,
    pub identity: Identity,
}
impl Owner {
    pub fn owns_listener(&self, port: u16) -> Result<bool, String> {
        let mut size = 65536u32;
        let mut data = vec![0u32; size as usize / 4];
        // SAFETY: Writable aligned buffer with exact byte capacity; IPv4 owner-PID listener table.
        let mut code =
            unsafe { GetExtendedTcpTable(data.as_mut_ptr().cast(), &mut size, 0, 2, 3, 0) };
        if code == 122 {
            if size > 8 * 1024 * 1024 {
                return Err("Oversized TCP ownership table".into());
            }
            data = vec![0u32; (size as usize).div_ceil(4)];
            // SAFETY: Resized aligned buffer, same read-only table query.
            code = unsafe { GetExtendedTcpTable(data.as_mut_ptr().cast(), &mut size, 0, 2, 3, 0) };
        }
        if code != 0 {
            return Err(format!("TCP ownership query failed: {code}"));
        }
        let count = data[0] as usize;
        if 1 + count * 6 > data.len() {
            return Err("Truncated TCP owner table".into());
        }
        let owners: Vec<_> = data[1..1 + count * 6]
            .as_chunks::<6>()
            .0
            .iter()
            .filter(|r| u16::from_be(r[2] as u16) == port)
            .map(|r| r[5])
            .collect();
        Ok(owners == [self.identity.pid] && self.still_same_owner()?)
    }
    pub fn spawn(executable: &Path, port: u16, cwd: &Path) -> Result<Self, String> {
        Self::spawn_with_admission(executable, port, cwd, |_| Ok(()))
    }
    /// Called only after exact suspended-child identity and private Job
    /// assignment are verified. The caller can durably arm its resource journal
    /// before any vendor instruction executes. A refusal is explicitly fenced.
    pub fn spawn_with_admission(
        executable: &Path,
        port: u16,
        cwd: &Path,
        before_resume: impl FnOnce(&Identity) -> Result<(), String>,
    ) -> Result<Self, String> {
        let executable = executable
            .to_str()
            .ok_or("Non UTF-16-compatible executable")?;
        if executable.contains('"') {
            return Err("Quoted executable refused".into());
        }
        let app = wide(executable)?;
        let work = wide(cwd.to_str().ok_or("Invalid working directory")?)?;
        let mut cmd = wide(&format!("\"{executable}\" -ng -grpcsrv {port}"))?;
        // SAFETY: Null security/name selects a private unnamed Job.
        let job = unsafe { CreateJobObjectW(null_mut(), std::ptr::null()) };
        if job.is_null() {
            return Err(error("CreateJobObjectW"));
        }
        let job = OwnedHandle(job);
        // SAFETY: C-layout plain integer/pointer structs admit all-zero initialization.
        let (mut limits, mut startup, mut info): (ExtendedLimits, Startup, ProcessInfo) =
            unsafe { (zeroed(), zeroed(), zeroed()) };
        limits.basic.flags = 0x2000; // KILL_ON_JOB_CLOSE is fallback, never proof of graceful vendor close.
        // SAFETY: Correct class, initialized structure and exact layout size; private Job handle.
        if unsafe {
            SetInformationJobObject(
                job.0,
                9,
                (&limits as *const ExtendedLimits).cast(),
                size_of::<ExtendedLimits>() as u32,
            )
        } == 0
        {
            return Err(error("SetInformationJobObject"));
        }
        startup.cb = size_of::<Startup>() as u32;
        // SAFETY: Valid NUL-terminated buffers retained through call; all output structs writable. No handles inherited.
        if unsafe {
            CreateProcessW(
                app.as_ptr(),
                cmd.as_mut_ptr(),
                null_mut(),
                null_mut(),
                0,
                0x08000004,
                null_mut(),
                work.as_ptr(),
                &mut startup,
                &mut info,
            )
        } == 0
        {
            return Err(error("CreateProcessW"));
        }
        let process = OwnedHandle(info.process);
        let thread = OwnedHandle(info.thread);
        // SAFETY: Both handles belong to this exact newly created suspended child and private Job.
        if unsafe { AssignProcessToJobObject(job.0, process.0) } == 0 {
            let why = error("AssignProcessToJobObject");
            return Err(fence_failed_start(&process, &job, false, why));
        }
        let admitted = (|| {
            let observed = identity(process.0, info.pid)?;
            if observed.executable.replace('\\', "/").to_lowercase()
                != executable.replace('\\', "/").to_lowercase()
            {
                return Err("Spawned executable identity differs".into());
            }
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| before_resume(&observed)))
                .map_err(
                |_| "Before-resume admission callback panicked; journal state may be partial",
            )??;
            // SAFETY: Primary thread belongs to this Job-assigned new child.
            // The exact identity and durable caller admission precede resume.
            if unsafe { ResumeThread(thread.0) } == u32::MAX {
                return Err(error("ResumeThread"));
            }
            Ok(observed)
        })();
        let observed = match admitted {
            Ok(v) => v,
            Err(why) => return Err(fence_failed_start(&process, &job, true, why)),
        };
        Ok(Self {
            process,
            job,
            identity: observed,
        })
    }
    pub fn still_same_owner(&self) -> Result<bool, String> {
        Ok(identity(self.process.0, self.identity.pid)? == self.identity)
    }
    pub fn active(&self) -> Result<u32, String> {
        // SAFETY: Plain C integer struct admits zero initialization.
        let mut info: Accounting = unsafe { zeroed() };
        // SAFETY: Private Job and correctly sized writable accounting struct.
        if unsafe {
            QueryInformationJobObject(
                self.job.0,
                1,
                (&mut info as *mut Accounting).cast(),
                size_of::<Accounting>() as u32,
                null_mut(),
            )
        } == 0
        {
            return Err(error("QueryInformationJobObject"));
        }
        Ok(info.active)
    }
    pub fn close_wait(&self, timeout: Duration) -> Result<Closure, String> {
        let start = Instant::now();
        let mut forced = false;
        loop {
            // SAFETY: Retained owned child handle; zero timeout queries status without blocking.
            let exited = unsafe { WaitForSingleObject(self.process.0, 0) } == 0;
            let active = self.active()?;
            if exited && active == 0 {
                let mut code = 0;
                // SAFETY: Retained owned process handle and writable scalar output.
                let exit_code = if unsafe { GetExitCodeProcess(self.process.0, &mut code) } != 0 {
                    Some(code)
                } else {
                    None
                };
                return Ok(Closure {
                    child_exited: true,
                    active_job_processes: 0,
                    forced_owned_job_termination: forced,
                    exit_code,
                });
            }
            if start.elapsed() > timeout && !forced {
                if !self.still_same_owner()? {
                    return Err("Owned process creation identity changed".into());
                }
                // SAFETY: This private Job was assigned before this child resumed; no foreign member is adopted.
                if unsafe { TerminateJobObject(self.job.0, 1) } == 0 {
                    return Err(error("TerminateJobObject"));
                }
                forced = true;
            }
            if forced && start.elapsed() > timeout + Duration::from_secs(5) {
                return Err("Owned Job failed to drain".into());
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Explicit startup failure cleanup before handles drop. Every handle here was
/// created by this call; it never discovers/adopts or kills a foreign process.
fn fence_failed_start(
    process: &OwnedHandle,
    job: &OwnedHandle,
    assigned: bool,
    why: String,
) -> String {
    // SAFETY: exact new suspended child/private Job handles remain live.
    let stopped = unsafe {
        if assigned {
            TerminateJobObject(job.0, 1)
        } else {
            TerminateProcess(process.0, 1)
        }
    };
    let stop_error = if stopped == 0 {
        Some(error("Owned startup termination"))
    } else {
        None
    };
    // SAFETY: wait only on the newly created owned process handle.
    let wait = unsafe { WaitForSingleObject(process.0, 5000) };
    // SAFETY: documented C structure consists only of integer fields.
    let mut accounting: Accounting = unsafe { zeroed() };
    // SAFETY: private Job handle, writable documented structure/class/size.
    let queried = unsafe {
        QueryInformationJobObject(
            job.0,
            1,
            (&mut accounting as *mut Accounting).cast(),
            size_of::<Accounting>() as u32,
            null_mut(),
        )
    };
    let query_error = if queried == 0 {
        Some(error("Owned startup Job accounting"))
    } else {
        None
    };
    let receipt = serde_json::json!({"child_exited":wait==0,"wait_result":wait,"active_job_processes":if queried!=0{Some(accounting.active)}else{None},"cleanup_verified":wait==0&&queried!=0&&accounting.active==0,"termination_error":stop_error,"accounting_error":query_error,"vendor_resumed":false,"drop_only":false});
    format!("{why}; explicit_startup_cleanup={receipt}")
}
