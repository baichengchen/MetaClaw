//! Standalone owned resource fixture: no test-harness console initialization.
use std::{fs, thread, time::Duration};
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(
        address: *mut std::ffi::c_void,
        size: usize,
        allocation_type: u32,
        protect: u32,
    ) -> *mut std::ffi::c_void;
    fn VirtualFree(address: *mut std::ffi::c_void, size: usize, free_type: u32) -> i32;
    fn GetLastError() -> u32;
}
fn main() {
    let root = std::env::current_dir().unwrap();
    if fs::read_to_string(root.join("fixture-mode.txt")).unwrap() == "memory" {
        let mut held = Vec::<u8>::new();
        held.try_reserve_exact(8 * 1024 * 1024).unwrap();
        held.resize(8 * 1024 * 1024, 1);
        // SAFETY: Reserve+commit a private region; no fixed address and no
        // pointer dereference. This measures committed bytes, not heap reserve.
        let excess = unsafe { VirtualAlloc(std::ptr::null_mut(), 512 * 1024 * 1024, 0x3000, 4) };
        let denied = excess.is_null();
        // SAFETY: Thread-local error query immediately after this allocation.
        let allocation_error = unsafe { GetLastError() };
        if !denied {
            // SAFETY: Exactly the region returned above; MEM_RELEASE takes size0.
            unsafe {
                VirtualFree(excess, 0, 0x8000);
            }
        }
        fs::write(root.join("result.json"),format!("{{\"small_allocation_bytes\":{},\"first_byte\":{},\"last_byte\":{},\"requested_excess_bytes\":536870912,\"allocation_denied\":{denied},\"allocation_last_error\":{allocation_error}}}",held.len(),held[0],held[held.len()-1])).unwrap();
        if !denied {
            std::process::exit(1);
        }
    } else {
        fs::write(root.join("running"), b"ready").unwrap();
        while !root.join("cancel").exists() {
            thread::sleep(Duration::from_millis(5));
        }
    }
}
