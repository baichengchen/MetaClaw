fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: metaclaw-studio-runtime CONFIG.json")?;
    // One-shot copper-edit bank preparation child, spawned by this host itself.
    if path == metaclaw_runtime::studio_service::COPPER_BANK_PREPARE_COMMAND {
        let request = std::env::args()
            .nth(2)
            .ok_or("usage: metaclaw-studio-runtime copper-bank-prepare BANK.json")?;
        return metaclaw_runtime::studio_service::copper_bank_prepare_child(std::path::Path::new(
            &request,
        ));
    }
    let config = serde_json::from_slice(&std::fs::read(path)?)?;
    metaclaw_runtime::studio_service::serve(config)
}
