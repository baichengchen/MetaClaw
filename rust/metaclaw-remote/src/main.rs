use metaclaw_remote::{
    Error,
    proxy::{self, Config},
};
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let result = (|| -> Result<(), Error> {
        if args.len() != 3 {
            return Err(Error::InvalidRequest);
        }
        let config = Config::load(std::path::Path::new(&args[2]))?;
        match args[1].to_str() {
            Some("preset-status") => {
                println!("{}", proxy::preset_status(&config)?);
                Ok(())
            }
            Some("check") => {
                println!("{}", proxy::check(&config)?);
                Ok(())
            }
            Some("proxy") => proxy::run(&config),
            _ => Err(Error::InvalidRequest),
        }
    })();
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
