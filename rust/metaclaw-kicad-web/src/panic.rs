//! Panics never cross the boundary as panics. The hook records the message of the last panic; `guard` (in
//! `workspace.rs`) catches the unwind where the build unwinds, and the site reads the recorded message after a
//! WebAssembly trap where it does not.

use std::sync::{Mutex, Once};

static LAST_PANIC: Mutex<Option<String>> = Mutex::new(None);
static INSTALL: Once = Once::new();

/// Install the recording hook once; the previous hook still runs after it (so native builds keep printing
/// panics to stderr).
pub fn install_panic_hook() {
    INSTALL.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let text = info.to_string();
            if let Ok(mut slot) = LAST_PANIC.lock() {
                *slot = Some(text);
            }
            previous(info);
        }));
    });
}

/// The message of the last panic since the last call, if any.
pub fn take_last_panic() -> Option<String> {
    match LAST_PANIC.lock() {
        Ok(mut slot) => slot.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    }
}

/// The text of a panic payload when it is a string.
pub(crate) fn payload_text(payload: &(dyn std::any::Any + Send)) -> Option<String> {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
}
