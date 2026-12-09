fn main() {
    if let Err(error) =
        metaclaw_harp::floquet::worker::main_entry(std::env::args().skip(1).collect())
    {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
