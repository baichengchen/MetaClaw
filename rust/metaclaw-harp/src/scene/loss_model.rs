//! Resolve loss-tangent semantics once, before planning or physical preparation.
//! The original scene is retained; the selected law and reason travel in resources.
use crate::dispersive::{
    DebyeMaterial, DsSpec, fit_djordjevic_sarkar, fit_djordjevic_sarkar_compact,
};
use serde_json::{Value, json};

pub(super) struct Selection {
    pub material: Option<DebyeMaterial>,
    pub record: Value,
}

pub(super) fn select(
    id: &str,
    loss: &Value,
    epsilon_r: f64,
    tangent: f64,
    band: [f64; 2],
    blocker: Option<&str>,
) -> Result<Selection, String> {
    let requested = match loss.get("model") {
        None => "default",
        Some(Value::String(value)) if value == "per_frequency" || value == "djordjevic_sarkar" => {
            value
        }
        Some(_) => return Err("unsupported loss tangent model".into()),
    };
    let mut record = json!({"id":id,"requested_model":requested});
    if requested == "per_frequency" {
        if ["at_hz", "f_low_hz", "f_high_hz"]
            .iter()
            .any(|k| loss.get(k).is_some())
        {
            return Err(
                "per_frequency loss tangent does not accept dispersive frequency metadata".into(),
            );
        }
        record["used_model"] = json!("per_frequency");
        record["reason"] = json!("Per-frequency conductivity was explicitly requested.");
        return Ok(Selection {
            material: None,
            record,
        });
    }
    if requested == "djordjevic_sarkar" {
        for key in ["at_hz", "f_low_hz", "f_high_hz"] {
            if loss.get(key).is_none() {
                return Err(format!("Dispersive material requires finite {key}."));
            }
        }
    }
    let frequency = |key: &str, default: f64| -> Result<f64, String> {
        match loss.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(|| format!("Dispersive material requires finite positive {key}.")),
        }
    };
    // Geometric centre, evaluated without multiplying potentially large endpoints.
    let spec = DsSpec {
        eps_r: epsilon_r,
        tan_delta: tangent,
        at_hz: frequency("at_hz", band[0].sqrt() * band[1].sqrt())?,
        f_low_hz: frequency("f_low_hz", band[0])?,
        f_high_hz: frequency("f_high_hz", band[1])?,
    };
    if spec.f_low_hz > band[0] || spec.f_high_hz < band[1] || spec.f_low_hz > spec.f_high_hz {
        return Err("Requested frequencies lie outside the Djordjevic-Sarkar fitted band.".into());
    }
    // Invalid frequency metadata must never become a successful legacy fallback,
    // including when another requested feature blocks the dispersive route.
    if !(spec.f_high_hz * 1000.).is_finite() || spec.f_low_hz / 1000. == 0. {
        return Err("Djordjevic-Sarkar requires representable relaxation corners.".into());
    }
    record["at_hz"] = json!(spec.at_hz);
    record["f_low_hz"] = json!(spec.f_low_hz);
    record["f_high_hz"] = json!(spec.f_high_hz);
    record["band_rule"] =
        json!("Requested sweep limits; the analytic relaxation corners provide the margin.");
    if let Some(reason) = blocker {
        record["used_model"] = json!("per_frequency");
        record["reason"] = json!(format!(
            "Per-frequency conductivity is used because {reason}."
        ));
        return Ok(Selection {
            material: None,
            record,
        });
    }
    // Existing explicit fits retain their exact candidate order and arithmetic.
    let fitted = if requested == "default" {
        fit_djordjevic_sarkar_compact(spec)
    } else {
        fit_djordjevic_sarkar(spec)
    };
    match fitted {
        Ok(material) => {
            record["used_model"] = json!("djordjevic_sarkar");
            record["reason"] = json!(if requested == "default" {
                "Loss tangent defaults to causal Djordjevic-Sarkar broadband propagation."
            } else {
                "Causal Djordjevic-Sarkar propagation was explicitly requested."
            });
            record["epsilon_inf"] = json!(material.epsilon_inf);
            record["pole_count"] = json!(material.poles.len());
            record["fit"] = material.fit.as_ref().map_or(Value::Null, |f| f.to_json());
            Ok(Selection {
                material: Some(material),
                record,
            })
        }
        Err(reason) if requested == "default" => {
            record["used_model"] = json!("per_frequency");
            record["reason"] = json!(format!(
                "Per-frequency conductivity is used because the passive Djordjevic-Sarkar fit was refused: {reason}"
            ));
            Ok(Selection {
                material: None,
                record,
            })
        }
        Err(reason) => Err(reason),
    }
}
