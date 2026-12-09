fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let result = if args.len() == 3 && args[1] == "--request" {
        metaclaw_runtime::t1_service::native::worker_run(std::path::Path::new(&args[2]))
    } else if args.len() == 3 && args[1] == "--probe" {
        metaclaw_runtime::t1_service::native::probe_worker(std::path::Path::new(&args[2]))
    } else if args.len() == 3 && args[1] == "--verification" {
        metaclaw_runtime::t1_service::qualification::worker_run(std::path::Path::new(&args[2]))
    } else {
        Err("Usage: metaclaw-t1-worker --request ABSOLUTE_OWNED_REQUEST".into())
    };
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
