//! Inert lifecycle fixture: never loads a model, launches ngspice or emits a
//! numerical result. The fake version is valid only in isolated test receipts.
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};
fn main() {
    let arg = std::env::args().nth(1).expect("fixture request");
    let path = Path::new(&arg);
    let dir = path.parent().unwrap();
    let request: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    if request["command"] == "probe" {
        fs::write(dir.join("probe.json"),serde_json::to_vec(&json!({"solver":{"engine":"ngspice","version":"ngspice-fixture : inert software only"}})).unwrap()).unwrap();
        return;
    }
    fs::write(
        dir.join("fixture-started.json"),
        b"{\"numerical_executions\":0}",
    )
    .unwrap();
    if request["project"]["source"]["enabled"] == false {
        fs::write(
            dir.join("error.json"),
            b"{\"error\":\"inert test worker failure\"}",
        )
        .unwrap();
        std::process::exit(1);
    }
    let start = Instant::now();
    while !dir.join("cancel.requested").exists() && start.elapsed() < Duration::from_secs(20) {
        std::thread::sleep(Duration::from_millis(10));
    }
    std::process::exit(1);
}
