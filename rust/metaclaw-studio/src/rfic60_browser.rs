//! Exact packaged study downloads. No runtime or model requests.
use super::*;
pub(super) fn handle(app: Shared, action: &str) -> Result<()> {
    crate::rfic60::admit(crate::rfic60::STUDY)?;
    let (bytes, name, media) = match action {
        "rfic60-study" => (
            crate::rfic60::STUDY.as_bytes(),
            "rfic60-study.json",
            "application/json",
        ),
        "rfic60-evidence" => (
            crate::rfic60::EVIDENCE,
            "rfic60-evidence.zip",
            "application/zip",
        ),
        _ => return Err("Unknown retained circuit-study action".into()),
    };
    let bytes_js: JsValue = bytes.to_vec().into();
    let parts: JsValue = vec![bytes_js].into();
    let blob = web_sys::Blob::new_with_u8_array_sequence(&parts)
        .and_then(|b| b.slice_with_f64_and_f64_and_content_type(0., bytes.len() as f64, media))
        .map_err(|_| "Retained artifact allocation failed; study is unchanged")?;
    let url = web_sys::Url::create_object_url_with_blob(&blob)
        .map_err(|_| "Retained artifact URL unavailable; study is unchanged")?;
    let mut a = app.borrow_mut();
    if let Some(previous) = a.lens_export_url.replace(url) {
        let _ = web_sys::Url::revoke_object_url(&previous);
    }
    a.lens_export_page = a.page.clone();
    a.lens_export_name = name.into();
    a.message =
        "Original retained artifact download prepared. No model or numerical work requested."
            .into();
    a.error = false;
    a.render();
    Ok(())
}
