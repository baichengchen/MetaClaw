//! Inert process-boundary fixture. Copies retained raw data, no circuit solver.
use serde_json::Value;
use std::{fs, path::Path, time::Duration};
fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["-v"] {
        println!("ngspice-fixture : inert T1 software only");
        return;
    }
    if args == ["--descendant"] {
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    assert_eq!(args, ["-n", "-b", "-o", "native.log", "circuit.cir"]);
    let request: Value = serde_json::from_slice(&fs::read("worker-request.json").unwrap()).unwrap();
    let models = Path::new(request["model_snapshot"].as_str().unwrap());
    let mode = fs::read_to_string(models.join("fixture-mode.txt")).unwrap();
    fs::write("fixture-started.txt", b"No native circuit calculation\n").unwrap();
    if mode == "hang"
        || mode == "controller-cancel" && request["trial"]["purpose"] == "search"
        || mode == "pilot-cancel" && request["trial"]["candidate_id"] == "t1smk_s03"
        || mode == "verification-cancel"
            && request["invocation"]["definition"]["kind"] == "terminal"
    {
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    if mode == "oversize" {
        fs::File::create("oversize.bin")
            .unwrap()
            .set_len(33 << 20)
            .unwrap();
        std::thread::sleep(Duration::from_secs(20));
        return;
    }
    if mode == "descendant" {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        c.arg("--descendant");
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x08000000);
        }
        #[allow(clippy::zombie_processes)]
        let _child = c.spawn().unwrap();
    }
    if mode == "nonconvergence" {
        fs::write("native.log", b"gmin stepping failed\n").unwrap();
        std::process::exit(1);
    }
    let fixture = if ["verification", "verification-cancel"].contains(&mode.as_str()) {
        models
            .join("fixture-raw")
            .join(request["invocation"]["run_directory"].as_str().unwrap())
    } else if ["controller-cancel", "pilot", "pilot-cancel"].contains(&mode.as_str()) {
        models
            .join("fixture-raw")
            .join(request["trial"]["id"].as_str().unwrap())
    } else {
        models.join("fixture-raw")
    };
    fs::copy(fixture.join("op.raw"), "op.raw").unwrap();
    let (count, cols, prefix) = match request["invocation"]["definition"]["kind"].as_str() {
        Some("terminal") => (3, 4, "terminal"),
        Some("reference") => (3, 2, "reference"),
        _ => (14, 2, "reference"),
    };
    for i in 0..count {
        for col in 0..cols {
            let name = format!("{prefix}_{i}_{col}.raw");
            fs::copy(fixture.join(&name), name).unwrap();
        }
    }
    if mode == "corrupt" {
        fs::write("reference_13_1.raw", b"truncated raw\n").unwrap();
    }
    if mode == "changed_model" {
        fs::write(
            "models/sg13g2_hbt_mod.lib",
            b"changed fixture consumed input\n",
        )
        .unwrap();
    }
    fs::write(
        "native.log",
        b"Inert software fixture: retained raw replay, zero circuit calculations.\n",
    )
    .unwrap();
}
