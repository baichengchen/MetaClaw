//! Narrow Windows ownership/atomic publication boundary. No vendor control.
use serde_json::json;
use std::io::Read;
type Result<T> = std::result::Result<T, String>;
pub const SHARED_MUTEX: &str = "Global\\MetaMaxwell-HFSS-v242-native-batchsolve-campaign-v1";
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
fn now() -> Result<u64> {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(err)?
        .as_millis()
        .try_into()
        .map_err(err)
}

use serde_json::Value;
use std::{fs, path::Path};

/// Consumed once inside the owned worker's suspended-child admission hook.
/// Its borrow keeps the same host mutex alive through prelaunch and arm.
pub struct Prelaunch<'a> {
    lease: &'a HostLease,
    observed: Value,
    captured_filetime_ticks: u64,
}
pub struct ChildObservation<'a> {
    _lease: &'a HostLease,
    evidence: Value,
}
impl ChildObservation<'_> {
    pub fn evidence(&self) -> &Value {
        &self.evidence
    }
}
impl<'a> Prelaunch<'a> {
    pub fn confirm_child(
        self,
        pid: u32,
        creation_filetime_ticks: u64,
        executable: &Path,
    ) -> Result<ChildObservation<'a>> {
        let evidence = self.lease.observe_child(
            pid,
            creation_filetime_ticks,
            executable,
            self.captured_filetime_ticks,
            self.observed,
        )?;
        Ok(ChildObservation {
            _lease: self.lease,
            evidence,
        })
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::{
        ffi::c_void,
        marker::PhantomData,
        os::windows::{ffi::OsStrExt, io::AsRawHandle},
        rc::Rc,
    };
    type Handle = *mut c_void;
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[repr(C)]
    struct ProcessEntry {
        size: u32,
        usage: u32,
        pid: u32,
        heap: usize,
        module: u32,
        threads: u32,
        parent: u32,
        priority: i32,
        flags: u32,
        name: [u16; 260],
    }
    #[repr(C)]
    #[derive(Default)]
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
        fn CreateMutexW(attributes: *const c_void, initial: i32, name: *const u16) -> Handle;
        fn WaitForSingleObject(handle: Handle, timeout: u32) -> u32;
        fn ReleaseMutex(handle: Handle) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> Handle;
        fn Process32FirstW(handle: Handle, entry: *mut ProcessEntry) -> i32;
        fn Process32NextW(handle: Handle, entry: *mut ProcessEntry) -> i32;
        fn GetLastError() -> u32;
        fn GetSystemTimePreciseAsFileTime(value: *mut FileTime);
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn GetProcessTimes(
            process: Handle,
            created: *mut FileTime,
            exited: *mut FileTime,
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
        fn GetFileInformationByHandle(handle: Handle, information: *mut FileInfo) -> i32;
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    fn failure(role: &str) -> String {
        format!("{role}: {}", std::io::Error::last_os_error())
    }
    fn wide(s: &std::ffi::OsStr) -> Result<Vec<u16>> {
        let mut v = s.encode_wide().collect::<Vec<_>>();
        if v.contains(&0) {
            return Err("NUL path/name refused".into());
        }
        v.push(0);
        Ok(v)
    }

    /// Windows mutex ownership belongs to the calling thread. Rc marker makes
    /// this owner neither Send nor Sync; a JSON request cannot fabricate one.
    pub struct HostLease {
        handle: Handle,
        abandoned: bool,
        _thread: PhantomData<Rc<()>>,
    }
    impl HostLease {
        pub fn acquire() -> Result<Self> {
            Self::named(super::SHARED_MUTEX)
        }
        fn named(name: &str) -> Result<Self> {
            let name = wide(std::ffi::OsStr::new(name))?;
            // SAFETY: valid NUL-terminated UTF-16; no security pointer retained.
            let h = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
            if h.is_null() {
                return Err(failure("CreateMutexW"));
            }
            // SAFETY: freshly created valid mutex handle, nonblocking wait.
            let state = unsafe { WaitForSingleObject(h, 0) };
            if state != 0 && state != 0x80 {
                let detail = if state == 258 {
                    "Shared host-global campaign mutex is owned".into()
                } else {
                    failure("Mutex wait")
                };
                // SAFETY: this handle was opened here and ownership not acquired.
                if unsafe { CloseHandle(h) } == 0 {
                    return Err(format!("{detail}; {}", failure("CloseHandle")));
                }
                return Err(detail);
            }
            Ok(Self {
                handle: h,
                abandoned: state == 0x80,
                _thread: PhantomData,
            })
        }
        pub fn abandoned(&self) -> bool {
            self.abandoned
        }
        pub fn observe_empty(&self) -> Result<Value> {
            if self.handle.is_null() {
                return Err("Shared mutex already released".into());
            }
            let rows = inventory()?;
            if !rows.is_empty() {
                return Err(format!(
                    "AEDT-family inventory is not empty ({} processes); configuration untouched",
                    rows.len()
                ));
            }
            Ok(
                json!({"mutex":super::SHARED_MUTEX,"owned":true,"abandoned":self.abandoned,"observed_unix_ms":now()?,"aedt_family":rows}),
            )
        }
        pub fn prelaunch(&self) -> Result<Prelaunch<'_>> {
            if self.abandoned {
                return Err("Abandoned mutex cannot admit new child".into());
            }
            let mut ticks = FileTime::default();
            // SAFETY: writable FILETIME-compatible pair, no retained pointer.
            unsafe {
                GetSystemTimePreciseAsFileTime(&mut ticks);
            }
            let observed = self.observe_empty()?;
            Ok(Prelaunch {
                lease: self,
                observed,
                captured_filetime_ticks: ((ticks.high as u64) << 32) | ticks.low as u64,
            })
        }
        pub(super) fn observe_child(
            &self,
            pid: u32,
            creation: u64,
            executable: &Path,
            captured: u64,
            before: Value,
        ) -> Result<Value> {
            if self.handle.is_null() || self.abandoned {
                return Err("Valid nonabandoned host lease required".into());
            }
            let rows = inventory()?;
            validate_new_child_inventory(&rows, pid, creation, captured)?;
            let actual = process_identity(pid)?;
            if actual.0 != creation
                || fs::canonicalize(&actual.1).map_err(err)?
                    != fs::canonicalize(executable).map_err(err)?
            {
                return Err("Pre-resume child identity differs from owned process handle".into());
            }
            Ok(
                json!({"mutex":super::SHARED_MUTEX,"owned":true,"abandoned":false,"prelaunch":before,"aedt_family":rows,"owned_child":{"pid":pid,"creation_filetime_ticks":creation,"executable":actual.1},"observed_unix_ms":now()?,"suspension_contract":"caller holds unresumed primary thread in assigned private Job"}),
            )
        }
        pub fn close(&mut self) -> Result<Value> {
            if self.handle.is_null() {
                return Ok(json!({"released":true,"already_closed":true}));
            }
            // SAFETY: non-Send owner holds this mutex on its acquiring thread.
            if unsafe { ReleaseMutex(self.handle) } == 0 {
                return Err(failure("ReleaseMutex"));
            }
            let h = self.handle;
            self.handle = std::ptr::null_mut();
            // SAFETY: released handle is still owned by this object.
            if unsafe { CloseHandle(h) } == 0 {
                return Err(failure("CloseHandle after release"));
            }
            Ok(json!({"released":true,"already_closed":false}))
        }
        #[cfg(test)]
        pub(super) fn fixture(name: &str) -> Result<Self> {
            Self::named(name)
        }
    }
    impl Drop for HostLease {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }
    fn inventory() -> Result<Vec<Value>> {
        // SAFETY: no pointer parameters; snapshot is privately owned.
        let h = unsafe { CreateToolhelp32Snapshot(2, 0) };
        if h as isize == -1 {
            return Err(failure("Process snapshot"));
        }
        let outcome = (|| {
            let mut e = ProcessEntry {
                size: std::mem::size_of::<ProcessEntry>() as u32,
                usage: 0,
                pid: 0,
                heap: 0,
                module: 0,
                threads: 0,
                parent: 0,
                priority: 0,
                flags: 0,
                name: [0; 260],
            };
            // SAFETY: initialized correctly sized structure and valid snapshot.
            let mut ok = unsafe { Process32FirstW(h, &mut e) };
            let mut result = vec![];
            let mut count = 0;
            while ok != 0 {
                count += 1;
                if count > 100_000 {
                    return Err("Process inventory exceeds bound".into());
                }
                let end = e
                    .name
                    .iter()
                    .position(|c| *c == 0)
                    .ok_or("Unterminated process name")?;
                let name = String::from_utf16(&e.name[..end]).map_err(err)?;
                if super::is_vendor(&name) {
                    result.push(json!({"pid":e.pid,"name":name}));
                }
                // SAFETY: same live snapshot and correctly sized structure.
                ok = unsafe { Process32NextW(h, &mut e) };
            }
            // SAFETY: capture error immediately after terminal enumeration call.
            if unsafe { GetLastError() } != 18 {
                return Err(failure("Process enumeration incomplete"));
            }
            Ok(result)
        })();
        // SAFETY: snapshot was acquired here; close even on inventory errors.
        let closed = unsafe { CloseHandle(h) };
        if closed == 0 {
            return Err(format!(
                "Inventory outcome {outcome:?}; {}",
                failure("Close process snapshot")
            ));
        }
        outcome
    }
    fn process_identity(pid: u32) -> Result<(u64, std::path::PathBuf)> {
        // SAFETY: limited read-only query rights; never attach, signal or close a process.
        let h = unsafe { OpenProcess(0x1000, 0, pid) };
        if h.is_null() {
            return Err(failure("Open owned child for identity"));
        }
        let result = (|| {
            let (mut created, mut exited, mut kernel, mut user) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            // SAFETY: live handle and four separate writable FILETIME structures.
            if unsafe { GetProcessTimes(h, &mut created, &mut exited, &mut kernel, &mut user) } == 0
            {
                return Err(failure("Child creation identity"));
            }
            let mut code = 0;
            // SAFETY: live query handle and initialized output.
            if unsafe { GetExitCodeProcess(h, &mut code) } == 0 || code != 259 {
                return Err("Owned child no longer active".into());
            }
            let mut path = vec![0u16; 32768];
            let mut len = path.len() as u32;
            // SAFETY: writable UTF-16 buffer and valid query handle.
            if unsafe { QueryFullProcessImageNameW(h, 0, path.as_mut_ptr(), &mut len) } == 0 {
                return Err(failure("Child executable identity"));
            }
            path.truncate(len as usize);
            Ok((
                ((created.high as u64) << 32) | created.low as u64,
                std::path::PathBuf::from(String::from_utf16(&path).map_err(err)?),
            ))
        })();
        // SAFETY: one close of this read-only handle on every result path.
        if unsafe { CloseHandle(h) } == 0 {
            return Err(format!(
                "Child identity outcome {result:?}; {}",
                failure("Close child query")
            ));
        }
        result
    }
    pub fn identity(file: &fs::File) -> Result<[u64; 4]> {
        let mut info = FileInfo::default();
        // SAFETY: borrowed File owns live handle; output has documented layout.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
            return Err(failure("File identity"));
        }
        if info.attributes & 0x400 != 0 {
            return Err("Reparse file refused".into());
        }
        Ok([
            info.volume as u64,
            ((info.index_high as u64) << 32) | info.index_low as u64,
            ((info.written[1] as u64) << 32) | info.written[0] as u64,
            ((info.size_high as u64) << 32) | info.size_low as u64,
        ])
    }
    pub(super) fn publish(alias: &Path, file: &Path) -> Result<()> {
        let a = wide(alias.as_os_str())?;
        let b = wide(file.as_os_str())?;
        // SAFETY: both NUL-terminated paths remain alive; replace same-volume
        // owned hard-link alias with WRITE_THROUGH, never recursive operations.
        if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), 1 | 8) } == 0 {
            return Err(failure("Atomic resource restore"));
        }
        Ok(())
    }
    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn real_mutex_excludes_another_thread_and_explicitly_releases() {
            let name = format!(
                "Local\\MetaClawHfssFixture{}{}",
                std::process::id(),
                now().unwrap()
            );
            let mut first = HostLease::fixture(&name).unwrap();
            let other = name.clone();
            assert!(
                std::thread::spawn(move || HostLease::fixture(&other).is_err())
                    .join()
                    .unwrap()
            );
            assert_eq!(first.close().unwrap()["released"], true);
            assert_eq!(first.close().unwrap()["already_closed"], true);
            let mut second = HostLease::fixture(&name).unwrap();
            second.close().unwrap();
        }
        #[test]
        fn terminated_owner_thread_is_reported_abandoned_and_handles_are_closed() {
            let name = format!(
                "Local\\MetaClawHfssAbandon{}{}",
                std::process::id(),
                now().unwrap()
            );
            let other = name.clone();
            let retained = std::thread::spawn(move || {
                let owner = HostLease::fixture(&other).unwrap();
                let handle = owner.handle as usize;
                // Deliberately simulate an interrupted owner; the test retains
                // the handle for explicit cleanup after the owning thread exits.
                std::mem::forget(owner);
                handle
            })
            .join()
            .unwrap();
            let mut next = HostLease::fixture(&name).unwrap();
            assert!(next.abandoned());
            next.close().unwrap();
            // SAFETY: handle belongs solely to this fixture, its owning thread
            // exited, and this is its one explicit close.
            assert_ne!(unsafe { CloseHandle(retained as Handle) }, 0);
        }
    }
}
#[cfg(windows)]
pub use platform::HostLease;
#[cfg(not(windows))]
pub struct HostLease;
#[cfg(not(windows))]
impl HostLease {
    pub fn acquire() -> Result<Self> {
        Err("Original host-global HFSS resource policy requires Windows".into())
    }
    pub fn abandoned(&self) -> bool {
        false
    }
    pub fn observe_empty(&self) -> Result<Value> {
        Err("Windows resource authority unavailable".into())
    }
    pub fn prelaunch(&self) -> Result<Prelaunch<'_>> {
        Err("Windows resource authority unavailable".into())
    }
    fn observe_child(
        &self,
        _pid: u32,
        _creation: u64,
        _executable: &Path,
        _captured: u64,
        _before: Value,
    ) -> Result<Value> {
        Err("Windows resource authority unavailable".into())
    }
    pub fn close(&mut self) -> Result<Value> {
        Err("Windows resource authority unavailable".into())
    }
}
fn validate_new_child_inventory(
    rows: &[Value],
    pid: u32,
    creation: u64,
    captured: u64,
) -> Result<()> {
    if pid == 0
        || creation <= captured
        || rows.len() != 1
        || rows[0]["pid"] != pid
        || !rows[0]["name"]
            .as_str()
            .is_some_and(|v| v.eq_ignore_ascii_case("ansysedt.exe"))
    {
        return Err(
            "Pre-resume inventory must contain only the exact newly created owned AEDT child"
                .into(),
        );
    }
    Ok(())
}
pub fn is_vendor(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "ansysedt.exe" | "ansysedtsv.exe" | "hf3d.exe" | "hfsscomengine.exe"
    )
}
pub fn identity(file: &fs::File) -> Result<[u64; 4]> {
    #[cfg(windows)]
    {
        platform::identity(file)
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let m = file.metadata().map_err(err)?;
        Ok([m.dev(), m.ino(), m.mtime_nsec() as u64, m.len()])
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = file;
        Err("File identity unsupported".into())
    }
}
pub fn replace(
    file: &Path,
    candidate: &Path,
    id: &str,
    expected: &[u8],
    identity: [u64; 4],
) -> Result<()> {
    if id.is_empty()
        || id.len() > 96
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    {
        return Err("Invalid publication owner ID".into());
    }
    let alias = file
        .parent()
        .ok_or("Config parent absent")?
        .join(format!(".metaclaw-{id}-unpublished"));
    reject_links(&alias)?;
    reject_links(file)?;
    reject_links(candidate)?;
    fs::hard_link(candidate, &alias).map_err(err)?;
    let result = (|| {
        if snapshot(file)? != (expected.to_vec(), identity) {
            return Err("Configuration changed at final atomic replacement boundary".into());
        }
        #[cfg(windows)]
        {
            platform::publish(&alias, file)
        }
        #[cfg(not(windows))]
        {
            fs::rename(&alias, file).map_err(err)
        }
    })();
    if alias.exists()
        && let Err(e) = fs::remove_file(&alias)
    {
        return Err(format!(
            "Publication outcome {result:?}; cannot remove owned alias: {e}"
        ));
    }
    result
}

fn reject_links(path: &Path) -> Result<()> {
    if !path.is_absolute() {
        return Err("Absolute owned file path required".into());
    }
    for p in path.ancestors() {
        match fs::symlink_metadata(p) {
            Ok(m) => {
                if m.file_type().is_symlink() {
                    return Err("Linked resource path refused".into());
                }
                #[cfg(windows)]
                {
                    use std::os::windows::fs::MetadataExt;
                    if m.file_attributes() & 0x400 != 0 {
                        return Err("Reparse resource path refused".into());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(())
}
fn snapshot(path: &Path) -> Result<(Vec<u8>, [u64; 4])> {
    reject_links(path)?;
    let mut file = fs::File::open(path).map_err(err)?;
    if !file.metadata().map_err(err)?.is_file() {
        return Err("Regular resource file required".into());
    }
    let before = identity(&file)?;
    let mut bytes = vec![];
    (&mut file)
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .map_err(err)?;
    if bytes.len() > 16 * 1024 * 1024
        || before != identity(&file)?
        || before != identity(&fs::File::open(path).map_err(err)?)?
    {
        return Err("Resource file changed or exceeds bound".into());
    }
    Ok((bytes, before))
}

#[cfg(test)]
mod child_admission_tests {
    use super::*;
    #[test]
    fn prelaunch_authority_never_admits_old_foreign_or_multiple_vendor_processes() {
        let row = json!({"pid":42,"name":"ansysedt.exe"});
        assert!(validate_new_child_inventory(std::slice::from_ref(&row), 42, 101, 100).is_ok());
        for rows in [
            vec![],
            vec![row.clone(), json!({"pid":80000,"name":"ansysedt.exe"})],
            vec![json!({"pid":41,"name":"ansysedt.exe"})],
            vec![json!({"pid":42,"name":"hf3d.exe"})],
        ] {
            assert!(validate_new_child_inventory(&rows, 42, 101, 100).is_err());
        }
        assert!(validate_new_child_inventory(std::slice::from_ref(&row), 42, 100, 100).is_err());
        assert!(validate_new_child_inventory(&[row], 42, 99, 100).is_err());
    }
}
