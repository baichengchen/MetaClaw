//! Inert test executable for the actual Rust worker's native process boundary.
//! Replays saved raw files in isolated tests; does not calculate a circuit.
use serde_json::Value;
use std::{fs, time::Duration};
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["-v"] {
        println!("ngspice-fixture : inert software only");
        return;
    }
    if args == ["--descendant"] {
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    assert_eq!(args, ["-n", "-b", "-o", "native.log", "circuit.cir"]);
    let r: Value = serde_json::from_slice(&fs::read("request.json").unwrap()).unwrap();
    let bias = r["project"]["parameters"]["base_bias_supply_V"]
        .as_f64()
        .unwrap();
    if bias == 1.05 {
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    if bias == 1.06 {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        c.arg("--descendant");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x08000000);
        }
        // This fixture deliberately leaves a descendant to prove that the
        // production parent's Windows Job detects and reaps it. No production
        // process owner uses this behavior.
        #[allow(clippy::zombie_processes)]
        let _child = c.spawn().unwrap();
    }
    let root =
        std::path::Path::new(r["config"]["model_root"].as_str().unwrap()).join("fixture-raw");
    for name in ["op.raw", "ac1.raw", "ac2.raw"] {
        fs::copy(root.join(name), name).unwrap();
    }
    fs::write(
        "native.log",
        b"Inert software fixture: saved raw replay, zero circuit calculations.\n",
    )
    .unwrap();
}
