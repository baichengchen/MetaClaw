//! Filter routes retain the original service owner, request identities and exports.
use super::{Result, State};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) fn principal(origin: &str) -> Result<String> {
    let (scheme, host) = origin
        .split_once("://")
        .ok_or("Invalid authenticated origin")?;
    if !["http", "https"].contains(&scheme)
        || host.is_empty()
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".:-".contains(&b))
    {
        return Err("Unsupported authenticated origin for filter ownership".into());
    }
    Ok(format!("{scheme}:{host}"))
}
pub(super) enum Reply {
    Json(Value),
    Artifact {
        bytes: Vec<u8>,
        media: &'static str,
        name: String,
    },
}
impl State {
    pub(super) fn filter_api(
        &mut self,
        path: &str,
        post: bool,
        input: Value,
        origin: &str,
    ) -> Result<Reply> {
        let owner = principal(origin)?;
        let (route, query) = path.split_once('?').unwrap_or((path, ""));
        let tail = route
            .strip_prefix("/api/filter/studio/")
            .ok_or("Filter prefix missing")?;
        let mut args = BTreeMap::new();
        if query.len() > 512 {
            return Err("Filter query exceeds bound".into());
        }
        for part in query.split('&').filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once('=').ok_or("Malformed filter query")?;
            if !["candidate", "format", "after"].contains(&key) || args.insert(key, value).is_some()
            {
                return Err("Unknown or repeated filter query parameter".into());
            }
        }
        if !post && tail == "capabilities" && self.filter.is_none() {
            return Ok(Reply::Json(
                json!({"schema":"metaclaw.filter-studio.capabilities/1","available":false,"reason":"Filter service is not installed"}),
            ));
        }
        if post && ["jobs", "evaluate"].contains(&tail) && self.external_compute_busy("filter") {
            return Err("Another compute owner is active or unfenced".into());
        }
        let s = self
            .filter
            .as_mut()
            .ok_or("Filter service is not configured")?;
        let v = match (post, tail) {
            (false, "capabilities") => s.capabilities(),
            (false, "presets") => s.presets()?,
            (false, "jobs") => s.list_jobs(&owner)?,
            (true, "jobs") => s.start(&input, &owner)?,
            (true, "evaluate") => s.evaluate(&input)?,
            _ => {
                let parts: Vec<_> = tail.split('/').collect();
                match parts.as_slice() {
                    ["requests", key] if !post => s.request(key, &owner)?,
                    ["jobs", id] if !post => s.status(id, &owner)?,
                    ["jobs", id, "input"] if !post => s.input(id, &owner)?,
                    ["jobs", id, "result"] if !post => s.result(id, &owner)?,
                    ["jobs", id, "events"] if !post => s.events(
                        id,
                        &owner,
                        args.get("after")
                            .map(|s| s.parse())
                            .transpose()?
                            .unwrap_or(0),
                    )?,
                    ["jobs", id, "stop"]
                        if post && input.as_object().is_some_and(|v| v.is_empty()) =>
                    {
                        s.stop(id, &owner)?
                    }
                    ["jobs", id, "export"] if !post => {
                        let fmt = args.get("format").copied().unwrap_or("yaml");
                        let (bytes, _, name) =
                            s.export(id, args.get("candidate").copied(), fmt, &owner)?;
                        let media = match fmt {
                            "svg" => "image/svg+xml",
                            "dxf" => "application/dxf",
                            "s2p" => "text/plain",
                            "yaml" => "application/yaml",
                            _ => return Err("Unknown export format".into()),
                        };
                        return Ok(Reply::Artifact { bytes, media, name });
                    }
                    _ => return Err("Unknown filter route or method".into()),
                }
            }
        };
        Ok(Reply::Json(v))
    }
}
