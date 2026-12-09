#[path = "../tools/reconstruction_replay.rs"]
mod replay;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("original field fixture required")?;
    let fixture = serde_json::from_slice(&std::fs::read(path)?)?;
    println!("{}", replay::replay(&fixture)?);
    Ok(())
}
