//! Shared paired, bounded lens transport. No numerical work or automatic retry.
use super::*;
pub(super) enum Payload {
    Data(Value),
    Artifact(web_sys::Blob),
}
pub(super) async fn request(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
    artifact: bool,
) -> std::result::Result<Payload, Failure> {
    current(c)?;
    let init = RequestInit::new();
    init.set_method(if body.is_some() { "POST" } else { "GET" });
    init.set_mode(web_sys::RequestMode::Cors);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_cache(web_sys::RequestCache::NoStore);
    if let Some(body) = body {
        let raw = serde_json::to_string(body).map_err(|_| "Cannot serialize lens request")?;
        if raw.len() > 2 * 1024 * 1024 {
            return Err("Lens request exceeds 2 MiB".into());
        }
        init.set_body(&JsValue::from_str(&raw));
    }
    let controller = web_sys::AbortController::new().map_err(|_| "Abort controller unavailable")?;
    init.set_signal(Some(&controller.signal()));
    let request = Request::new_with_str_and_init(&format!("{}{path}", c.base), &init)
        .map_err(|_| "Cannot create lens request")?;
    request
        .headers()
        .set(
            "Accept",
            if artifact {
                "application/octet-stream"
            } else {
                "application/yaml"
            },
        )
        .map_err(|_| "Header refused")?;
    request
        .headers()
        .set("X-MetaClaw-Control-Token", &c.token)
        .map_err(|_| "Header refused")?;
    if body.is_some() {
        request
            .headers()
            .set("Content-Type", "application/yaml")
            .map_err(|_| "Header refused")?;
    }
    let abort = Closure::<dyn FnMut()>::new(move || controller.abort());
    let timer = window()
        .set_timeout_with_callback_and_timeout_and_arguments_0(
            abort.as_ref().unchecked_ref(),
            20_000,
        )
        .map_err(|_| "Cannot set request deadline")?;
    let result=async {
        let response=JsFuture::from(window().fetch_with_request(&request)).await.map_err(|_|Failure::uncertain("Lens request interrupted or timed out. Submission may have been accepted; recover its exact job before resubmitting."))?.dyn_into::<Response>().map_err(|_|Failure::uncertain("Invalid lens response"))?;
        current(c).map_err(Failure::uncertain)?;
        if !response.ok() {return Err(Failure {message:format!("Lens runtime refused the request (HTTP {}). Prior input and results retained.",response.status()),definitive:(400..500).contains(&response.status())});}
        if artifact {
            let blob=JsFuture::from(response.blob().map_err(|_|Failure::uncertain("Artifact response absent"))?).await.map_err(|_|Failure::uncertain("Artifact response interrupted"))?.dyn_into::<web_sys::Blob>().map_err(|_|Failure::uncertain("Artifact response is not binary"))?;
            current(c).map_err(Failure::uncertain)?;
            if blob.size()>64.*1024.*1024. {return Err(Failure::uncertain("Runtime artifact exceeds 64 MiB"));}
            return Ok(Payload::Artifact(blob));
        }
        let media=response.headers().get("Content-Type").map_err(|_|Failure::uncertain("Response content type unavailable"))?.unwrap_or_default();
        if !media.starts_with("application/yaml") {return Err(Failure::uncertain("Lens runtime did not return the canonical YAML transport"));}
        let raw=JsFuture::from(response.text().map_err(|_|Failure::uncertain("Lens response absent"))?).await.map_err(|_|Failure::uncertain("Lens response interrupted"))?.as_string().ok_or_else(||Failure::uncertain("Non-text lens response"))?;
        current(c).map_err(Failure::uncertain)?;
        crate::document::decode(&raw,48*1024*1024,4_500_000).map(Payload::Data).map_err(Failure::uncertain)
    }.await;
    window().clear_timeout_with_handle(timer);
    result
}
pub(super) async fn data(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
) -> std::result::Result<Value, Failure> {
    match request(c, path, body, false).await? {
        Payload::Data(value) => Ok(value),
        _ => unreachable!(),
    }
}
pub(super) async fn identity(c: &Connection) -> std::result::Result<(), Failure> {
    let hello = data(c, "/api/hello", None).await?;
    let cfg = &hello["configurator"];
    if hello["success"] != true
        || hello["product"] != "metaclaw"
        || hello["protocol"] != "metaclaw.configurator/1"
        || hello["contract"] != "metaclaw.webui-runtime/1"
        || cfg["paired"] != true
        || cfg["pairing_required"] != false
        || cfg["origin_allowed"] != true
        || cfg["multi_principal"] != false
    {
        return Err("Runtime identity or pairing refused".into());
    }
    Ok(())
}
pub(super) async fn pair_local() -> std::result::Result<(), Failure> {
    let origin = window()
        .location()
        .origin()
        .map_err(|_| "Local origin unavailable")?;
    let address = web_sys::Url::new(&origin).map_err(|_| "Invalid local origin")?;
    if !["http:", "https:"].contains(&address.protocol().as_str())
        || !["localhost", "127.0.0.1", "[::1]"].contains(&address.hostname().as_str())
    {
        return Err("Pair this tab with its loopback runtime".into());
    }
    if connection().is_ok_and(|c| c.base != origin) {
        return Ok(());
    }
    let init = RequestInit::new();
    init.set_method("POST");
    init.set_body(&JsValue::from_str("{}"));
    init.set_redirect(web_sys::RequestRedirect::Error);
    init.set_credentials(web_sys::RequestCredentials::Omit);
    let request = Request::new_with_str_and_init(&format!("{origin}/api/pair"), &init)
        .map_err(|_| "Pair request unavailable")?;
    request
        .headers()
        .set("Content-Type", "application/yaml")
        .map_err(|_| "Pair header refused")?;
    let response = JsFuture::from(window().fetch_with_request(&request))
        .await
        .map_err(|_| "Private runtime unavailable")?
        .dyn_into::<Response>()
        .map_err(|_| "Pair response invalid")?;
    if !response.ok() {
        return Err("Local runtime pairing refused".into());
    }
    let raw = JsFuture::from(response.text().map_err(|_| "Pair response absent")?)
        .await
        .map_err(|_| "Pair response interrupted")?
        .as_string()
        .ok_or("Pair response invalid")?;
    let value = crate::document::decode(&raw, 64 * 1024, 1000)?;
    let token = value["token"]
        .as_str()
        .filter(|token| {
            token.len() >= 64
                && token.len() <= 256
                && token.bytes().all(|c| c.is_ascii_alphanumeric())
        })
        .ok_or("Pair token invalid")?;
    if value["origin"] != origin {
        return Err("Pair origin differs".into());
    }
    let storage = window()
        .session_storage()
        .map_err(|_| "Pair storage unavailable")?
        .ok_or("Pair storage unavailable")?;
    storage
        .set_item("metaclaw.configurator.active-base", &origin)
        .map_err(|_| "Pair storage failed")?;
    storage
        .set_item(&format!("metaclaw.configurator.token:{origin}"), token)
        .map_err(|_| "Pair storage failed")?;
    Ok(())
}
