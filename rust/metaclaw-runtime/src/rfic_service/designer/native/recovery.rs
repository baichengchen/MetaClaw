//! Conservative reconciliation after loss of the Rust worker receipt.
//!
//! The caller holds the exclusive designer lease and has no live native thread.
//! A recovered operation is always failed, never native-verified. Missing or
//! ambiguous ownership evidence leaves the reservation unresolved.
use super::*;
use crate::ProcessIdentity;

const SCHEMA: &str = "metaclaw.designer-native-recovery/1";

fn no_links_existing(path: &Path) -> Result<()> {
    for ancestor in path.ancestors() {
        match fs::symlink_metadata(ancestor) {
            Ok(_) => {
                return crate::field_view::no_links(ancestor).map_err(|e| e.to_string());
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.to_string()),
        }
    }
    Err("Recovery path has no existing ancestor".into())
}

fn final_report_bound(reservation: &Reservation, report: &Value) -> bool {
    report["schema"] == REPORT_SCHEMA
        && report["request"] == reservation.adapter_request
        && report["analyze_called"] == false
        && matches!(report["status"].as_str(), Some("verified" | "failed"))
        && report["original_preserved"] == true
        && report["cleanup"]["verified"] == true
        && report["cleanup"]["foreign_processes_preserved"] == true
        && report["supervision"]["helper_exit_code"].is_i64()
        && report["supervision"]["foreign_processes_preserved"] == true
}

fn identity_bound(reservation: &Reservation, identity: &ProcessIdentity) -> bool {
    identity.pid != 0
        && identity.parent_pid != 0
        && identity.spawn_unix_ms != 0
        && native_path_spelling(identity.executable.clone())
            == native_path_spelling(reservation.worker_spec.executable.clone())
        && identity.os_creation_time_100ns.is_some_and(|v| v != 0)
}

pub(super) fn observe(reservation: &Reservation, report: &Value) -> Result<Option<Value>> {
    no_links_existing(&reservation.run_directory)?;
    no_links_existing(&reservation.report_path)?;
    let stage;
    let mut process = Value::Null;
    let mut observation = Value::Null;
    if !reservation.run_directory.exists() {
        // OwnedWorker creates this directory exclusively before spawning Python.
        // The fixed import probe cannot construct AEDT or invoke the adapter.
        let native_output = PathBuf::from(
            reservation.adapter_request["output_directory"]
                .as_str()
                .ok_or("Native recovery output binding missing")?,
        );
        if !report.is_null() || reservation.report_path.exists() || native_output.exists() {
            return Ok(None);
        }
        stage = "before_worker_spawn";
    } else {
        if !final_report_bound(reservation, report) {
            return Ok(None);
        }
        for name in ["request.json", "process-started.json"] {
            no_links_existing(&reservation.run_directory.join(name))?;
        }
        let expected = serde_json::to_value(&reservation.worker_spec).map_err(|e| e.to_string())?;
        if read_json(&reservation.run_directory.join("request.json")).ok() != Some(expected) {
            return Ok(None);
        }
        let Some(identity) = read_json(&reservation.run_directory.join("process-started.json"))
            .ok()
            .and_then(|v| serde_json::from_value::<ProcessIdentity>(v).ok())
            .filter(|identity| identity_bound(reservation, identity))
        else {
            return Ok(None);
        };
        let Some(reason) = original_worker_exited(&identity)? else {
            return Ok(None);
        };
        stage = "final_native_cleanup_worker_exited";
        process = serde_json::to_value(identity).map_err(|e| e.to_string())?;
        observation = json!(reason);
    }
    Ok(Some(json!({
        "schema":SCHEMA,"operation_id":reservation.operation_id,
        "worker_spec":reservation.worker_spec,"stage":stage,"process":process,
        "worker_observation":observation,"native_dispatches":0,
        "native_verification_claimed":false,"worker_receipt_missing":true
    })))
}

/// Replay checks retained evidence, not the current process inventory. The OS
/// observation was made while holding the lease and is preserved in the journal.
pub(super) fn failed_outcome(reservation: &Reservation, settlement: &Settlement) -> bool {
    let Some(proof) = settlement.recovery.as_ref() else {
        return false;
    };
    if proof["schema"] != SCHEMA
        || proof["operation_id"] != reservation.operation_id
        || proof["worker_spec"] != serde_json::to_value(&reservation.worker_spec).unwrap()
        || proof["native_dispatches"] != 0
        || proof["native_verification_claimed"] != false
        || proof["worker_receipt_missing"] != true
        || !settlement.worker_receipt.is_null()
    {
        return false;
    }
    match proof["stage"].as_str() {
        Some("before_worker_spawn") => {
            settlement.report.is_null()
                && proof["process"].is_null()
                && proof["worker_observation"].is_null()
        }
        Some("final_native_cleanup_worker_exited") => {
            final_report_bound(reservation, &settlement.report)
                && serde_json::from_value::<ProcessIdentity>(proof["process"].clone())
                    .is_ok_and(|identity| identity_bound(reservation, &identity))
                && matches!(
                    proof["worker_observation"].as_str(),
                    Some("process_absent" | "original_process_exited" | "pid_reused")
                )
        }
        _ => false,
    }
}

#[cfg(not(windows))]
fn original_worker_exited(_: &ProcessIdentity) -> Result<Option<&'static str>> {
    Ok(None)
}

#[cfg(windows)]
fn original_worker_exited(identity: &ProcessIdentity) -> Result<Option<&'static str>> {
    windows::observe(identity)
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            created: *mut FileTime,
            exited: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }
    pub(super) fn observe(identity: &ProcessIdentity) -> Result<Option<&'static str>> {
        // SAFETY: query/synchronize rights only, never terminate rights. The
        // non-inherited handle is closed on every successful OpenProcess path.
        // FILETIME buffers have the ABI size/layout required by kernel32.
        unsafe {
            let handle = OpenProcess(0x0010_0000 | 0x1000, 0, identity.pid);
            if handle.is_null() {
                return if GetLastError() == 87 {
                    Ok(Some("process_absent"))
                } else {
                    Ok(None)
                };
            }
            let (mut created, mut exited, mut kernel, mut user) = (
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
                FileTime::default(),
            );
            let queried =
                GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user);
            let signaled = WaitForSingleObject(handle, 0);
            let closed = CloseHandle(handle);
            if queried == 0 || closed == 0 {
                return Ok(None);
            }
            let creation = (u64::from(created.high) << 32) | u64::from(created.low);
            if Some(creation) != identity.os_creation_time_100ns {
                Ok(Some("pid_reused"))
            } else if signaled == 0 {
                Ok(Some("original_process_exited"))
            } else {
                Ok(None)
            }
        }
    }
}
