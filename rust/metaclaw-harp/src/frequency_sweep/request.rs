//! Strict opt-in request parsing for library and diagnostic callers.
use super::{
    point::PointControls,
    rational::{FitError, FitOptions, FitResult},
    time_record::EarlyStopPolicy,
};
use serde_json::{Map, Value};

pub const SCHEMA: &str = "metaclaw.harp-frequency-sweep/1";
pub const RESULT_SCHEMA: &str = "metaclaw.harp-frequency-sweep-result/1";

#[derive(Clone, Debug)]
pub struct SweepRequest {
    pub rational: Option<RationalRequest>,
    pub point_polish: Option<PolishRequest>,
}

#[derive(Clone, Debug)]
pub struct RationalRequest {
    pub policy: EarlyStopPolicy,
    pub maximum_steps: usize,
}

impl RationalRequest {
    pub fn validate_horizon(&self, pulse_steps: usize) -> FitResult<()> {
        if self.maximum_steps > pulse_steps {
            return fail("Rational maximum steps exceed the prepared source horizon.");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialGuess {
    TransientDft,
    Zero,
}

#[derive(Clone, Debug)]
pub struct PolishRequest {
    pub frequencies_hz: Vec<f64>,
    pub controls: PointControls,
    pub initial_guess: InitialGuess,
    pub recycle: bool,
    pub max_recycled: usize,
}

fn fail<T>(message: &str) -> FitResult<T> {
    Err(FitError(message.into()))
}
fn object<'a>(value: &'a Value, keys: &[&str]) -> FitResult<&'a Map<String, Value>> {
    let map = value
        .as_object()
        .ok_or_else(|| FitError("Frequency sweep settings must be objects.".into()))?;
    if let Some(key) = map.keys().find(|k| !keys.contains(&k.as_str())) {
        return Err(FitError(format!(
            "Frequency sweep request has an unknown key: {key}."
        )));
    }
    Ok(map)
}

fn number(map: &Map<String, Value>, key: &str, default: f64) -> f64 {
    map.get(key)
        .map_or(default, |v| v.as_f64().unwrap_or(f64::NAN))
}
fn integer(map: &Map<String, Value>, key: &str, default: usize) -> Option<usize> {
    map.get(key).map_or(Some(default), |v| {
        v.as_u64().and_then(|n| usize::try_from(n).ok())
    })
}
fn frequencies(value: Option<&Value>) -> Option<Vec<f64>> {
    value?.as_array()?.iter().map(Value::as_f64).collect()
}

/// Parse the top-level optional frequency_sweep key. The prepared pulse
/// horizon is admitted separately by RationalRequest::validate_horizon.
pub fn parse(request: &Value, dt_s: f64) -> FitResult<Option<SweepRequest>> {
    let Some(value) = request.get("frequency_sweep") else {
        return Ok(None);
    };
    let map = object(value, &["schema", "rational", "point_polish"])?;
    if map.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
        return fail("Frequency sweep schema must be metaclaw.harp-frequency-sweep/1.");
    }
    let nyquist = if dt_s.is_finite() && dt_s > 0.0 {
        0.5 / dt_s
    } else {
        0.0
    };
    let rational = map
        .get("rational")
        .map(|v| parse_rational(v, nyquist))
        .transpose()?;
    let point_polish = map
        .get("point_polish")
        .map(|v| parse_point(v, nyquist))
        .transpose()?;
    if rational.is_none() && point_polish.is_none() {
        return fail("Frequency sweep request needs rational or point_polish.");
    }
    Ok(Some(SweepRequest {
        rational,
        point_polish,
    }))
}

fn parse_rational(v: &Value, nyquist: f64) -> FitResult<RationalRequest> {
    let map = object(
        v,
        &[
            "band_hz",
            "orders",
            "target_complex_error",
            "holdout_fraction",
            "consecutive_agreements",
            "minimum_checkpoint_spacing_steps",
            "checkpoint_growth",
            "passivity_points",
            "maximum_steps",
        ],
    )?;
    let band = frequencies(map.get("band_hz"))
        .and_then(|v| <[f64; 2]>::try_from(v).ok())
        .filter(|[lo, hi]| 0.0 < *lo && lo < hi && *hi < nyquist)
        .ok_or_else(|| FitError("Rational band must satisfy 0 < lo < hi < 1/(2 dt).".into()))?;
    let mut orders = map
        .get("orders")
        .map_or(Some(vec![2, 4, 6]), |v| {
            v.as_array()?
                .iter()
                .map(|n| n.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect()
        })
        .filter(|v| !v.is_empty() && v.iter().all(|n| (2..=16).contains(n) && n % 2 == 0))
        .ok_or_else(|| FitError("Rational orders must be even integers from 2 to 16.".into()))?;
    orders.sort_unstable();
    if orders.windows(2).any(|w| w[0] == w[1]) {
        return fail("Rational orders must be even integers from 2 to 16.");
    }
    let target = number(map, "target_complex_error", 0.005);
    if !(1e-8..=0.1).contains(&target) {
        return fail("Rational target error must lie in [1e-8, 0.1].");
    }
    let holdout = number(map, "holdout_fraction", 0.25);
    if !(0.1..=0.5).contains(&holdout) {
        return fail("Holdout fraction must lie in [0.1, 0.5].");
    }
    let agreements = integer(map, "consecutive_agreements", 2)
        .filter(|n| (2..=16).contains(n))
        .ok_or_else(|| FitError("Consecutive agreements must lie in [2, 16].".into()))?;
    let growth = number(map, "checkpoint_growth", 1.1);
    let spacing = integer(map, "minimum_checkpoint_spacing_steps", 5000)
        .filter(|&n| n >= 100 && (1.0..=2.0).contains(&growth))
        .ok_or_else(|| FitError("Checkpoint schedule is outside its supported bounds.".into()))?;
    let mut fit = FitOptions::for_band(band, orders[0]);
    fit.passivity_points = integer(map, "passivity_points", 8193)
        .filter(|n| (4097..=1000001).contains(n))
        .ok_or_else(|| FitError("Passivity grid needs 4097 to 1000001 points.".into()))?;
    let maximum_steps = integer(map, "maximum_steps", 0)
        .filter(|&n| n > 0)
        .ok_or_else(|| FitError("Rational maximum steps must be a positive integer.".into()))?;
    let policy = EarlyStopPolicy {
        fit,
        orders,
        minimum_samples: 5001,
        checkpoint_every_samples: spacing,
        checkpoint_growth: growth,
        pulse_end_samples: 0,
        consecutive_agreements: agreements,
        target_complex_error: target,
        holdout_fraction: holdout,
        minimum_incident_spectrum_fraction: 1e-4,
        residual_frequency_points: 257,
    };
    policy.validate()?;
    Ok(RationalRequest {
        policy,
        maximum_steps,
    })
}

fn parse_point(v: &Value, nyquist: f64) -> FitResult<PolishRequest> {
    let map = object(
        v,
        &[
            "frequencies_hz",
            "relative_tolerance",
            "max_iterations",
            "batch_iterations",
            "initial_guess",
            "recycle",
            "max_recycled",
        ],
    )?;
    let frequencies_hz = frequencies(map.get("frequencies_hz")).filter(|f| {
        (1..=8).contains(&f.len()) && f.iter().all(|&v| 0.0 < v && v < nyquist)
            && f.windows(2).all(|w| w[0] < w[1])
    }).ok_or_else(|| FitError("Polish frequencies must be 1 to 8 increasing values below the discrete Nyquist limit.".into()))?;
    let relative_tolerance = number(map, "relative_tolerance", 1e-8);
    if !(1e-14..=1e-2).contains(&relative_tolerance) {
        return fail("Polish tolerance must lie in [1e-14, 1e-2].");
    }
    let max_iterations = integer(map, "max_iterations", 50000).filter(|n| (1..=100000).contains(n));
    let batch_iterations = integer(map, "batch_iterations", 16).filter(|n| (1..=128).contains(n));
    let (Some(max_iterations), Some(batch_iterations)) = (max_iterations, batch_iterations) else {
        return fail("Polish iteration controls are outside their bounds.");
    };
    let initial_guess = match map
        .get("initial_guess")
        .map_or(Some("transient_dft"), Value::as_str)
    {
        Some("transient_dft") => InitialGuess::TransientDft,
        Some("zero") => InitialGuess::Zero,
        _ => return fail("Polish initial guess must be transient_dft or zero."),
    };
    let recycle = map
        .get("recycle")
        .map_or(Some(true), Value::as_bool)
        .ok_or_else(|| FitError("Polish recycle must be a boolean.".into()))?;
    let max_recycled = integer(map, "max_recycled", 4)
        .filter(|&n| n <= 4)
        .ok_or_else(|| FitError("At most four recycled solutions are supported.".into()))?;
    Ok(PolishRequest {
        frequencies_hz,
        controls: PointControls {
            relative_tolerance,
            max_iterations,
            batch_iterations,
        },
        initial_guess,
        recycle,
        max_recycled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_schema_refusals() {
        let dt = 1e-11;
        assert!(parse(&json!({}), dt).unwrap().is_none());
        let request = json!({"frequency_sweep":{
            "schema":SCHEMA,
            "rational":{"band_hz":[1e9,2e9],"maximum_steps":12345},
            "point_polish":{"frequencies_hz":[1e9,2e9,3e9]}
        }});
        let parsed = parse(&request, dt).unwrap().unwrap();
        let r = parsed.rational.unwrap();
        assert_eq!(r.policy.orders, [2, 4, 6]);
        assert!(r.validate_horizon(12345).is_ok());
        assert_eq!(
            r.validate_horizon(12344).unwrap_err().0,
            "Rational maximum steps exceed the prepared source horizon."
        );
        assert_eq!(parsed.point_polish.unwrap().frequencies_hz, [1e9, 2e9, 3e9]);
        let changes = [
            (
                "",
                "unknown",
                json!(false),
                "Frequency sweep request has an unknown key: unknown.",
            ),
            (
                "",
                "schema",
                json!("wrong"),
                "Frequency sweep schema must be metaclaw.harp-frequency-sweep/1.",
            ),
            (
                "rational",
                "band_hz",
                json!([1e9, 51e9]),
                "Rational band must satisfy 0 < lo < hi < 1/(2 dt).",
            ),
            (
                "rational",
                "orders",
                json!([3]),
                "Rational orders must be even integers from 2 to 16.",
            ),
            (
                "rational",
                "target_complex_error",
                json!(0),
                "Rational target error must lie in [1e-8, 0.1].",
            ),
            (
                "rational",
                "holdout_fraction",
                json!(0),
                "Holdout fraction must lie in [0.1, 0.5].",
            ),
            (
                "rational",
                "consecutive_agreements",
                json!(1),
                "Consecutive agreements must lie in [2, 16].",
            ),
            (
                "rational",
                "checkpoint_growth",
                json!(0),
                "Checkpoint schedule is outside its supported bounds.",
            ),
            (
                "rational",
                "passivity_points",
                json!(4096),
                "Passivity grid needs 4097 to 1000001 points.",
            ),
            (
                "point_polish",
                "frequencies_hz",
                json!([3e9, 2e9]),
                "Polish frequencies must be 1 to 8 increasing values below the discrete Nyquist limit.",
            ),
            (
                "point_polish",
                "relative_tolerance",
                json!(0),
                "Polish tolerance must lie in [1e-14, 1e-2].",
            ),
            (
                "point_polish",
                "batch_iterations",
                json!(0),
                "Polish iteration controls are outside their bounds.",
            ),
            (
                "point_polish",
                "initial_guess",
                json!("unknown"),
                "Polish initial guess must be transient_dft or zero.",
            ),
            (
                "point_polish",
                "max_recycled",
                json!(5),
                "At most four recycled solutions are supported.",
            ),
        ];
        for (part, key, value, expected) in changes {
            let mut bad = request.clone();
            let sweep = &mut bad["frequency_sweep"];
            if part.is_empty() {
                sweep[key] = value;
            } else {
                sweep[part][key] = value;
            }
            assert_eq!(parse(&bad, dt).unwrap_err().0, expected);
        }
        let empty = json!({"frequency_sweep":{"schema":SCHEMA}});
        assert_eq!(
            parse(&empty, dt).unwrap_err().0,
            "Frequency sweep request needs rational or point_polish."
        );
    }
}
