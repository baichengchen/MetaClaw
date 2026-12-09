//! Separate original FP64 native endpoint; existing reduced worker unchanged.
use metaclaw_harp::whole_device::{protocol::emit, window_native_worker};
use serde_json::json;
use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex},
};
fn main() {
    let out = Arc::new(Mutex::new(io::stdout()));
    let args = std::env::args_os().collect::<Vec<_>>();
    let result = if args.len() != 3 {
        Err(
            "usage: metaclaw-finite-window-native-worker CONFIG.json NEW_SESSION_DIRECTORY"
                .to_owned(),
        )
    } else {
        window_native_worker::run(
            &PathBuf::from(&args[1]),
            &PathBuf::from(&args[2]),
            out.clone(),
        )
    };
    if let Err(error) = result {
        let _ = emit(
            &out,
            &json!({"event":"fatal","error":error,"physical_convergence":"not_established"}),
        );
        std::process::exit(1);
    }
}
