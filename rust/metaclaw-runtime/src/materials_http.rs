//! Read-only material catalogue routes (`metaclaw_contracts::materials`):
//! `GET /api/materials/catalogue` answers the embedded catalogue document as
//! committed, and `POST /api/materials/resolve` maps free-text names to
//! catalogue ids. Both run in the host; no worker, solver or model is used.
use crate::filter_designer_service::Reply;
use metaclaw_contracts::materials;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, io::Read};

pub const PREFIX: &str = "/api/materials/";
pub const RESOLUTION_SCHEMA: &str = "metaclaw.material-resolution/1";
/// Names in one resolve request.
pub const MAX_NAMES: usize = 256;
/// Bytes of one name.
pub const MAX_NAME_BYTES: usize = 200;
/// Request body bound: 256 names of 200 bytes, JSON-escaped, fit in it.
pub const MAX_REQUEST_BYTES: usize = 256 << 10;

fn reply(status: u16, body: Vec<u8>) -> Reply {
    Reply {
        status,
        content_type: "application/json; charset=utf-8".into(),
        headers: BTreeMap::from([("Cache-Control".into(), "no-store".into())]),
        body,
    }
}
fn refuse(status: u16, message: &str) -> Reply {
    reply(
        status,
        serde_json::to_vec(&json!({"error":message,"kind":"MaterialsError"})).expect("error JSON"),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resolve {
    names: Vec<Value>,
}

/// Answers one materials route from its method, path (query ignored) and body.
pub fn request(method: &str, url: &str, body: &[u8]) -> Reply {
    let path = url.split('?').next().unwrap_or(url);
    let catalogue = match materials::catalogue() {
        Ok(c) => c,
        Err(e) => {
            return refuse(
                500,
                &format!("The embedded material catalogue is not valid: {e}"),
            );
        }
    };
    match (method, path) {
        ("GET", "/api/materials/catalogue") => reply(200, materials::DOCUMENT.as_bytes().to_vec()),
        ("POST", "/api/materials/resolve") => {
            if body.len() > MAX_REQUEST_BYTES {
                return refuse(413, "Request body is too large");
            }
            let Ok(input) = serde_json::from_slice::<Resolve>(body) else {
                return refuse(400, "The body must be {\"names\": [text, ...]}");
            };
            if input.names.len() > MAX_NAMES {
                return refuse(400, &format!("At most {MAX_NAMES} names per request"));
            }
            let mut results = Vec::with_capacity(input.names.len());
            for name in &input.names {
                let Some(name) = name.as_str() else {
                    return refuse(400, "Every name must be a text string");
                };
                if name.len() > MAX_NAME_BYTES {
                    return refuse(
                        400,
                        &format!("A name may have at most {MAX_NAME_BYTES} bytes"),
                    );
                }
                let id = materials::resolve(name);
                let record = id.and_then(|id| materials::record(id).ok());
                results.push(json!({"name":name,"id":id,"record":record}));
            }
            let allowed: Vec<&str> = catalogue.materials.iter().map(|m| m.id.as_str()).collect();
            reply(
                200,
                serde_json::to_vec(
                    &json!({"schema":RESOLUTION_SCHEMA,"results":results,"allowed":allowed}),
                )
                .expect("resolution JSON"),
            )
        }
        (_, "/api/materials/catalogue" | "/api/materials/resolve") => refuse(405, "method refused"),
        _ => refuse(404, "Unknown materials route"),
    }
}

/// `request` for a live HTTP request: reads at most `MAX_REQUEST_BYTES` + 1
/// body bytes.
pub fn http(request: &mut tiny_http::Request) -> Reply {
    if request.body_length().is_some_and(|n| n > MAX_REQUEST_BYTES) {
        return refuse(413, "Request body is too large");
    }
    let mut body = Vec::new();
    if request
        .as_reader()
        .take(MAX_REQUEST_BYTES as u64 + 1)
        .read_to_end(&mut body)
        .is_err()
    {
        return refuse(400, "Cannot read request body");
    }
    let method = request.method().as_str().to_owned();
    let url = request.url().to_owned();
    self::request(&method, &url, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(reply: &Reply) -> Value {
        serde_json::from_slice(&reply.body).unwrap()
    }

    #[test]
    fn catalogue_route_answers_the_committed_document() {
        let reply = request("GET", "/api/materials/catalogue?x=1", b"");
        assert_eq!(reply.status, 200);
        assert_eq!(reply.content_type, "application/json; charset=utf-8");
        assert_eq!(reply.headers["Cache-Control"], "no-store");
        assert_eq!(reply.body, materials::DOCUMENT.as_bytes());
        let document = value(&reply);
        assert_eq!(document["schema"], materials::SCHEMA);
        assert_eq!(document["materials"].as_array().unwrap().len(), 16);
    }

    #[test]
    fn resolve_route_maps_names_and_lists_the_allowed_ids() {
        let body = br#"{"names":["Rogers RO4350B","FR-4","Cu","unobtainium"]}"#;
        let reply = request("POST", "/api/materials/resolve", body);
        assert_eq!(
            reply.status,
            200,
            "{}",
            String::from_utf8_lossy(&reply.body)
        );
        let v = value(&reply);
        assert_eq!(v["schema"], RESOLUTION_SCHEMA);
        let ids: Vec<&Value> = v["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| &r["id"])
            .collect();
        assert_eq!(
            ids,
            [
                &json!("ro4350"),
                &json!("fr4_epoxy"),
                &json!("copper"),
                &Value::Null
            ]
        );
        assert_eq!(v["results"][0]["name"], "Rogers RO4350B");
        assert_eq!(v["results"][0]["record"]["epsilon_r"], 3.66);
        assert_eq!(
            v["results"][2]["record"]["loss"],
            json!({"kind":"conductivity","sigma_s_m":58000000.0})
        );
        assert_eq!(v["results"][3]["record"], Value::Null);
        assert_eq!(v["allowed"].as_array().unwrap().len(), 16);
        assert_eq!(v["allowed"][0], "vacuum");
    }

    #[test]
    fn resolve_route_bounds_and_refusals() {
        let many = json!({"names": vec!["a"; MAX_NAMES + 1]});
        assert_eq!(
            request(
                "POST",
                "/api/materials/resolve",
                &serde_json::to_vec(&many).unwrap()
            )
            .status,
            400
        );
        let ok = json!({"names": vec!["a"; MAX_NAMES]});
        assert_eq!(
            request(
                "POST",
                "/api/materials/resolve",
                &serde_json::to_vec(&ok).unwrap()
            )
            .status,
            200
        );
        let long = json!({"names": ["x".repeat(MAX_NAME_BYTES + 1)]});
        assert_eq!(
            request(
                "POST",
                "/api/materials/resolve",
                &serde_json::to_vec(&long).unwrap()
            )
            .status,
            400
        );
        assert_eq!(
            request("POST", "/api/materials/resolve", br#"{"names":[1]}"#).status,
            400
        );
        assert_eq!(
            request(
                "POST",
                "/api/materials/resolve",
                br#"{"names":[],"extra":1}"#
            )
            .status,
            400
        );
        assert_eq!(
            request("POST", "/api/materials/resolve", b"not json").status,
            400
        );
        assert_eq!(
            request(
                "POST",
                "/api/materials/resolve",
                &vec![b' '; MAX_REQUEST_BYTES + 1]
            )
            .status,
            413
        );
        assert_eq!(request("GET", "/api/materials/resolve", b"").status, 405);
        assert_eq!(request("POST", "/api/materials/catalogue", b"").status, 405);
        let unknown = request("GET", "/api/materials/other", b"");
        assert_eq!(unknown.status, 404);
        assert_eq!(value(&unknown)["kind"], "MaterialsError");
    }
}
