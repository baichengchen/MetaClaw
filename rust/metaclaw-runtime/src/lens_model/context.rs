//! Lens requires a verified exact-refusal server because the chat template is unbound.
use super::{ApiError, Result, Value, json};
use crate::ado_service::provider::terminal_token_count;

pub(super) const LENS_CONTEXT_TOKENS: u32 = 8192;
const REFUSAL_VERIFIED_FROM: (u32, u32, u32) = (0, 40, 7);

pub(super) fn limit(reason: &str) -> ApiError {
    ApiError::invalid(format!("MODEL_CONTEXT_LIMIT: {reason}"))
}

fn refusal_verified(version: &str) -> bool {
    let version = version.trim();
    let mut parts = version.strip_prefix('v').unwrap_or(version).split('.');
    let mut number = || {
        parts
            .next()
            .filter(|s| !s.is_empty() && s.len() <= 6 && s.bytes().all(|b| b.is_ascii_digit()))?
            .parse::<u32>()
            .ok()
    };
    match (number(), number(), number()) {
        (Some(major), Some(minor), Some(patch)) if parts.next().is_none() => {
            (major, minor, patch) >= REFUSAL_VERIFIED_FROM
        }
        _ => false,
    }
}

pub(super) fn model_ceiling(installed: &Value) -> Result<Option<u32>> {
    let ceiling = installed["details"]["context_length"]
        .as_u64()
        .filter(|value| (1..=1 << 24).contains(value))
        .map(|value| value as u32);
    if let Some(ceiling) = ceiling.filter(|&value| value < LENS_CONTEXT_TOKENS) {
        return Err(limit(&format!(
            "requested context {LENS_CONTEXT_TOKENS} exceeds model ceiling {ceiling}"
        )));
    }
    Ok(ceiling)
}

pub(super) fn admit(version: Option<&str>, output: u32, ceiling: Option<u32>) -> Result<Value> {
    if !version.is_some_and(refusal_verified) {
        return Err(limit(
            "Lens requires a verified exact-refusal Ollama server (0.40.7 or later). No exact rendered-token proof is bound to this request. Nothing was sent to the model.",
        ));
    }
    Ok(
        json!({"basis":"server_exact_refusal", "num_ctx":LENS_CONTEXT_TOKENS,
            "num_predict":output,"num_ctx_ceiling":ceiling,"server_version":version,
            "server_refusal_verified":true}),
    )
}

pub(super) fn readback(response: &Value, output_allowance: u32) -> Result<(u32, u32)> {
    let count = |key| terminal_token_count(response, key).map_err(|reason| limit(&reason));
    let prompt = count("prompt_eval_count")?;
    let output = count("eval_count")?;
    if output > output_allowance || prompt.saturating_add(output) > LENS_CONTEXT_TOKENS {
        return Err(limit(
            "reported prompt and output counts exceed the admitted bounds",
        ));
    }
    Ok((prompt, output))
}
