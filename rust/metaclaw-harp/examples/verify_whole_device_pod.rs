#[path = "../tools/pod_replay.rs"]
mod replay;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::env::args()
        .nth(1)
        .ok_or("original POD fixture JSON required")?;
    let fixture = serde_json::from_slice(&std::fs::read(input)?)?;
    println!("{}", replay::replay(&fixture)?);
    Ok(())
}
