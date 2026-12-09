//! Imported-HFSS desktop routes share the Studio pairing and browser owner.
use super::{Result, State};
use serde_json::{Value, json};

#[cfg(test)]
mod tests;

pub(super) fn open(
    profile: Option<crate::designer_http::Config>,
    origin: &str,
    host_root: &std::path::Path,
) -> (Option<crate::designer_http::Bridge>, Option<String>) {
    let Some(profile) = profile else {
        return (None, None);
    };
    match crate::designer_http::Bridge::open(profile, origin) {
        Ok(owner) => (Some(owner), None),
        Err(error) => {
            // This optional owner must not take down unrelated Studio reads.
            // Its uncertain state still participates in compute admission.
            let _ = super::write(
                &host_root.join("DESIGNER_OPEN_FAILURE.json"),
                &json!({"schema":"metaclaw.designer-open-failure/1","error":error.to_string(),
                    "designer_available":false,"native_dispatches":0,
                    "ownership_unknown":true,"automatic_recovery":false}),
            );
            (None, Some(error.to_string()))
        }
    }
}

impl State {
    pub(super) fn designer_api(
        &mut self,
        path: &str,
        post: bool,
        request: Value,
    ) -> Result<crate::designer_http::Reply> {
        if let Some(error) = &self.designer_error {
            return Err(crate::designer_http::Error {
                status: 503,
                message: format!(
                    "Designer owner requires reconciliation: {}",
                    crate::designer_http::public_error(error)
                ),
                code: Some("designer_owner_unavailable"),
            }
            .into());
        }
        if !post && path == "/api/designer/capabilities" && self.designer.is_none() {
            return Ok(crate::designer_http::Reply {
                status: 200,
                value: json!({"available":false,
                "native_import":false,"reason":"Imported-HFSS designer is not configured in this runtime"}),
            });
        }
        let dispatches = post
            && (path == "/api/designer/import-upload"
                || path.ends_with("/native-sync")
                || path.ends_with("/model/propose"));
        if dispatches && self.external_compute_busy("designer") {
            return Err(crate::designer_http::Error {
                status: 409,
                message: "Another compute owner is active or unresolved".into(),
                code: None,
            }
            .into());
        }
        let selection_result = self
            .suite_models
            .as_ref()
            .map(|models| models.selection(Some("antenna")))
            .transpose();
        // Provider configuration cannot prevent source/task recovery or native
        // import. A model proposal still reports the actual selection failure.
        let selection = match selection_result {
            Ok(value) => value.flatten(),
            Err(error) if post && path.ends_with("/model/propose") => return Err(error.into()),
            Err(_) => None,
        };
        let service = self
            .designer
            .as_mut()
            .ok_or("Imported-HFSS designer is not configured")?;
        service
            .dispatch(path, post, request, selection)
            .map_err(Into::into)
    }
}
