fn main() {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if let Err(error) = metaclaw_runtime::flexible_service::worker::main(&args) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
