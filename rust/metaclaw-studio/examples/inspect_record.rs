//! Read-only admission of a retained record. No runtime connection or native dispatch.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Expected a retained job document path")?;
    let text = std::fs::read_to_string(path)?;
    let job = metaclaw_studio::model::decode(&text)?;
    metaclaw_studio::model::validate_job(&job, None, None)?;
    println!(
        "{}",
        serde_json::json!({"admitted":true,"job_id":job["id"],"status":job["status"],"solver":job["solver"],"candidate_count":job["candidates"].as_array().map(Vec::len),"native_dispatch":false,"scientific_qualification":false})
    );
    Ok(())
}
