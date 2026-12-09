#[path = "../tools/window_replay.rs"]
mod replay;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args()
        .nth(1)
        .ok_or("original window fixture required")?;
    let fixture = serde_json::from_slice(&std::fs::read(input)?)?;
    println!("{}", replay::replay(&fixture)?);
    Ok(())
}
