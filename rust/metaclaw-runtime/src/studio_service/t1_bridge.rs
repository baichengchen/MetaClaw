//! Path-free original T1 API. Authentication, the single browser origin and
//! shared compute ownership are enforced by the enclosing HTTP service.
use crate::t1_service::{
    Result,
    application::{Reply, Service},
};
use serde_json::{Value, json};

pub(super) fn dispatch(
    service: Option<&mut Service>,
    external_busy: bool,
    path: &str,
    post: bool,
    body: Option<&Value>,
) -> Result<Reply> {
    let tail = path
        .strip_prefix("/api/rfic/circuit-t1/")
        .filter(|s| !s.is_empty() && !s.starts_with('/') && !s.ends_with('/'))
        .ok_or("Unsupported T1 route")?;
    if tail
        .split('/')
        .any(|p| p.is_empty() || p == "." || p == "..")
    {
        return Err("Invalid T1 route component".into());
    }
    let Some(service) = service else {
        if !post && ["capabilities", "readiness"].contains(&tail) {
            return Ok(Reply::Json(json!({
                "schema":if tail == "readiness" {"metahz.rfic-circuit-t1-runtime-readiness/1"} else {"metaclaw.rfic-t1-capabilities/1"},
                "available":false,"ready":false,"checked_at":crate::amplifier_service::storage::now()?,"capability":"rfic.circuit_t1",
                "reason":"No circuit T1 service is configured", "operations":[],
                "worker":{"available":false,"detail":"Circuit T1 service is not configured"},
                "native":{"ready":false,"version":null,"detail":"No executable has been admitted"},
                "model":{"ready":false,"default":null,"installed":[],"detail":"No model provider has been admitted"},
                "study":metaclaw_amplifier::t1::reports::catalog()?,
                "blockers":["No circuit T1 service is configured"],"native_dispatches":0
            })));
        }
        return Err("Circuit T1 service is not configured".into());
    };
    if external_busy && post && ["campaigns", "jobs", "readiness"].contains(&tail) {
        // A repeated durable submission only reads its recorded owner. It must
        // remain recoverable even while a different compute owner is active.
        if ["campaigns", "jobs"].contains(&tail)
            && let Some(prior) =
                service.repeated_submission(body.unwrap_or(&Value::Null), tail == "campaigns")?
        {
            return Ok(Reply::Json(prior));
        }
        return Err("Another compute owner is active or has unknown completion".into());
    }
    service.dispatch(tail, post, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absent_service_reports_no_execution_and_rejects_mutation() {
        let Reply::Json(v) =
            dispatch(None, false, "/api/rfic/circuit-t1/readiness", false, None).unwrap()
        else {
            panic!("Expected JSON")
        };
        assert_eq!(v["ready"], false);
        assert_eq!(v["native_dispatches"], 0);
        assert_eq!(v["study"]["budget"]["native_attempts"], 38);
        assert!(
            dispatch(
                None,
                false,
                "/api/rfic/circuit-t1/jobs",
                true,
                Some(&json!({}))
            )
            .is_err()
        );
        for path in [
            "/api/rfic/amplifier/readiness",
            "/api/rfic/circuit-t1//readiness",
            "/api/rfic/circuit-t1/../readiness",
            "/api/rfic/circuit-t1/readiness/",
        ] {
            assert!(dispatch(None, false, path, false, None).is_err());
        }
    }
}
