//! Development original-builder differential entrypoint; no vendor operations.
use std::{
    io::{self, Read},
    process::ExitCode,
};
fn main() -> ExitCode {
    let mut input = String::new();
    let result = (|| -> Result<serde_json::Value, String> {
        io::stdin()
            .read_to_string(&mut input)
            .map_err(|e| e.to_string())?;
        let request = serde_json::from_str(&input).map_err(|e| e.to_string())?;
        let result = metaclaw_hfss::native::design_builder::build(&request)?;
        Ok(
            serde_json::json!({"result":result,"canonical_yaml":metaclaw_hfss::native::design_yaml::encode(&result)?}),
        )
    })();
    match result {
        Ok(v) => {
            println!("{v}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
