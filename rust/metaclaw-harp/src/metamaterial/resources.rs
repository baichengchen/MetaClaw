//! Declared host/device memory ceilings for native attempts: validation,
//! admission and measurement.
//!
//! Port of `resources.py`. Host ceiling: handed to the worker's process group
//! by the native owner and compared after the attempt. Device ceiling at
//! admission: the route estimate must not exceed the ceiling and, for a new
//! allocation, the fresh free memory of the configured CUDA device; an
//! unavailable read refuses the attempt. Device ceiling at measurement: the
//! measured pool peak must not exceed the ceiling. CUDA context, NVRTC module,
//! driver and other processes' allocations are not measured and no OS device
//! cap exists. Timestamps are UTC (`+00:00`) with milliseconds; the Python
//! receipts used the host's local offset.
use super::{Result, py_repr};
use serde_json::{Value, json};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const RESOURCE_LIMIT_FIELDS: [&str; 2] =
    ["host_memory_limit_bytes", "device_memory_limit_bytes"];
pub const RECEIPT_VERSION: &str = "metaclaw.harp-metamaterial-resource-receipt/1";
pub const CAVEAT: &str = "device ceiling = route estimate at admission + fresh free-memory read + measured Torch pool peak (reserved bytes) of the worker; CUDA context, NVRTC module, driver and other processes' allocations are not measured and no OS device cap exists; host ceiling is an OS-enforced committed-memory limit of the owned worker process group on Windows only";
pub const QUERY_TIMEOUT_SECONDS: f64 = 20.;

/// Resource read or admission failure.
#[derive(Clone, Debug, PartialEq)]
pub enum ResourceError {
    /// A required resource read could not be made.
    Unavailable(String),
    /// Admission refused; carries the receipt.
    Refused { message: String, receipt: Value },
    /// Invalid input (bad ceilings, estimate or query result type).
    Invalid(String),
}
impl core::fmt::Display for ResourceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ResourceError::Unavailable(m) | ResourceError::Invalid(m) => f.write_str(m),
            ResourceError::Refused { message, .. } => f.write_str(message),
        }
    }
}

/// Current UTC time, ISO 8601 with milliseconds and an explicit offset.
pub fn now_iso() -> String {
    let elapsed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let millis = elapsed.as_millis() as i64;
    let (days, ms) = (millis.div_euclid(86_400_000), millis.rem_euclid(86_400_000));
    // Civil date from days since 1970-01-01 (proleptic Gregorian).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:03}+00:00",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

/// A JSON integer (bool and float rejected).
fn integer(value: &Value) -> Option<i128> {
    match value {
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from)),
        _ => None,
    }
}

/// Both ceilings as positive integers (bool and float rejected); returns the canonical mapping.
pub fn validate_limits(
    host_memory_limit_bytes: &Value,
    device_memory_limit_bytes: &Value,
) -> Result<Value> {
    for (name, value) in RESOURCE_LIMIT_FIELDS
        .iter()
        .zip([host_memory_limit_bytes, device_memory_limit_bytes])
    {
        if !integer(value).is_some_and(|v| v > 0) {
            return Err(format!(
                "{name}: a positive integer number of bytes is required; got {}",
                py_repr(value)
            ));
        }
    }
    Ok(
        json!({"host_memory_limit_bytes":host_memory_limit_bytes,"device_memory_limit_bytes":device_memory_limit_bytes}),
    )
}

/// Exactly the two declared ceilings, nothing else.
pub fn limits_from_mapping(value: &Value, location: &str) -> Result<Value> {
    let object = value
        .as_object()
        .filter(|o| o.len() == 2 && RESOURCE_LIMIT_FIELDS.iter().all(|k| o.contains_key(*k)));
    let Some(object) = object else {
        return Err(format!(
            "{location}: exactly {} are required",
            RESOURCE_LIMIT_FIELDS.join(" and ")
        ));
    };
    validate_limits(
        &object["host_memory_limit_bytes"],
        &object["device_memory_limit_bytes"],
    )
}

/// Logical CUDA index of `cuda` / `cuda:N` (ASCII digits); None for every other device.
pub fn device_index(device: &str) -> Option<u64> {
    let rest = device.strip_prefix("cuda")?;
    if rest.is_empty() {
        return Some(0);
    }
    let digits = rest.strip_prefix(':')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(digits.parse::<u64>().unwrap_or(u64::MAX))
}

fn py_repr_str(text: &str) -> String {
    py_repr(&Value::String(text.to_owned()))
}

fn digits(text: &str) -> Option<u64> {
    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse().unwrap_or(u64::MAX))
}

/// Interpret one `nvidia-smi --query-gpu=index,uuid,memory.free,memory.total
/// --format=csv,noheader,nounits` answer for `device`. The read is admitted only
/// when the mapping is unambiguous: exactly one physical GPU, logical index 0
/// and `CUDA_VISIBLE_DEVICES` unset or naming that GPU.
pub fn interpret_nvidia_smi(
    device: &str,
    code: i32,
    output: &str,
    cuda_visible_devices: Option<&str>,
) -> core::result::Result<Value, ResourceError> {
    let index = device_index(device).ok_or_else(|| {
        ResourceError::Unavailable(format!("{} is not a CUDA device", py_repr_str(device)))
    })?;
    let separators = [
        '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
    ];
    let rows: Vec<Vec<&str>> = output
        .split(separators)
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.split(',').map(str::trim).collect())
        .collect();
    if code != 0 || rows.is_empty() || rows.iter().any(|r| r.len() != 4) {
        return Err(ResourceError::Unavailable(format!(
            "nvidia-smi returned code {code} and no parsable device rows"
        )));
    }
    if rows.len() != 1 {
        return Err(ResourceError::Unavailable(format!(
            "{} physical GPUs are present; logical-to-physical device ordering is not resolved by this guard (unsupported: multi-device hosts)",
            rows.len()
        )));
    }
    let (physical, uuid, free, total) = (rows[0][0], rows[0][1], rows[0][2], rows[0][3]);
    if let Some(visible) = cuda_visible_devices
        && visible.trim() != physical
        && visible.trim() != uuid
    {
        return Err(ResourceError::Unavailable(format!(
            "CUDA_VISIBLE_DEVICES={} remaps or hides devices; the configured device cannot be bound to a physical GPU (unsupported: remapped device lists)",
            py_repr_str(visible)
        )));
    }
    if index != 0 {
        return Err(ResourceError::Unavailable(format!(
            "logical device index {index} does not exist on a single-GPU host"
        )));
    }
    let (Some(free_mib), Some(total_mib)) = (digits(free), digits(total)) else {
        return Err(invalid_memory(free, total));
    };
    if total_mib == 0 || free_mib > total_mib {
        return Err(invalid_memory(free, total));
    }
    let bytes = |mib: u64| {
        mib.checked_mul(1 << 20)
            .ok_or_else(|| ResourceError::Unavailable("nvidia-smi memory value overflows".into()))
    };
    Ok(
        json!({"free_bytes":bytes(free_mib)?,"total_bytes":bytes(total_mib)?,
        "source":"nvidia-smi index,uuid,memory.free,memory.total (MiB)","device_index":index,
        "physical_index":digits(physical).map_or_else(|| json!(physical), |p| json!(p)),"device_uuid":uuid,
        "cuda_visible_devices":cuda_visible_devices,"binding":"single physical GPU; logical cuda:0 is that GPU",
        "read_at":now_iso()}),
    )
}
fn invalid_memory(free: &str, total: &str) -> ResourceError {
    ResourceError::Unavailable(format!(
        "nvidia-smi memory values are not a valid free <= total pair of MiB integers: free={}, total={}",
        py_repr_str(free),
        py_repr_str(total)
    ))
}

/// Run `nvidia-smi` with a bounded wait (the smaller of the fixed bound and `timeout_s`).
pub fn run_nvidia_smi(
    arguments: &[&str],
    timeout_s: Option<f64>,
) -> core::result::Result<(i32, String), ResourceError> {
    let bound = timeout_s.map_or(QUERY_TIMEOUT_SECONDS, |t| t.min(QUERY_TIMEOUT_SECONDS));
    if bound.is_nan() || bound <= 0. {
        return Err(ResourceError::Unavailable(
            "no time left in the attempt bound for the free-memory read".into(),
        ));
    }
    let mut child = match Command::new("nvidia-smi")
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ResourceError::Unavailable(
                "nvidia-smi is not available; free device memory cannot be read".into(),
            ));
        }
        Err(e) => {
            return Err(ResourceError::Unavailable(format!(
                "nvidia-smi query failed: OSError: {e}"
            )));
        }
    };
    let started = Instant::now();
    let limit = Duration::from_secs_f64(bound);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if started.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ResourceError::Unavailable(format!(
                    "nvidia-smi query failed: TimeoutExpired: timed out after {bound} seconds"
                )));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                return Err(ResourceError::Unavailable(format!(
                    "nvidia-smi query failed: OSError: {e}"
                )));
            }
        }
    }
    let output = child.wait_with_output().map_err(|e| {
        ResourceError::Unavailable(format!("nvidia-smi query failed: OSError: {e}"))
    })?;
    Ok((
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    ))
}

/// Fresh free/total bytes of the configured CUDA device, bound to its physical
/// identity through the process environment's `CUDA_VISIBLE_DEVICES`.
pub fn nvidia_smi_memory(
    device: &str,
    timeout_s: Option<f64>,
) -> core::result::Result<Value, ResourceError> {
    device_index(device).ok_or_else(|| {
        ResourceError::Unavailable(format!("{} is not a CUDA device", py_repr_str(device)))
    })?;
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let (code, output) = run_nvidia_smi(
        &[
            "--query-gpu=index,uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout_s,
    )?;
    interpret_nvidia_smi(device, code, &output, visible.as_deref())
}

/// Free-memory read `(device, remaining attempt seconds)`.
pub type MemoryQuery = Box<dyn Fn(&str, Option<f64>) -> core::result::Result<Value, ResourceError>>;

/// Applies one immutable pair of ceilings to native attempts.
pub struct ResourceGuard {
    limits: Value,
    host_limit: i128,
    device_limit: i128,
    query: MemoryQuery,
}

impl ResourceGuard {
    /// `query` None reads `nvidia-smi`.
    pub fn new(
        host_memory_limit_bytes: &Value,
        device_memory_limit_bytes: &Value,
        query: Option<MemoryQuery>,
    ) -> Result<Self> {
        let limits = validate_limits(host_memory_limit_bytes, device_memory_limit_bytes)?;
        Ok(Self {
            host_limit: integer(host_memory_limit_bytes).unwrap_or_default(),
            device_limit: integer(device_memory_limit_bytes).unwrap_or_default(),
            limits,
            query: query.unwrap_or_else(|| Box::new(nvidia_smi_memory)),
        })
    }
    pub fn limits(&self) -> &Value {
        &self.limits
    }

    /// Admission receipt, or `ResourceError::Refused` carrying it. `estimate`:
    /// the route compiler's resource mapping; `timeout_s`: the time left in the
    /// attempt bound, which bounds the device read.
    pub fn admit(
        &self,
        device: &str,
        estimate: &Value,
        new_allocation: bool,
        timeout_s: Option<f64>,
    ) -> core::result::Result<Value, ResourceError> {
        let field = |k: &str| estimate.get(k).cloned().unwrap_or(Value::Null);
        let mut receipt = json!({"version":RECEIPT_VERSION,"limits":self.limits,"checked_at":now_iso(),"device":device,
            "estimated_device_bytes":field("estimated_device_bytes"),"estimated_host_bytes":field("estimated_host_bytes"),
            "estimates_are_measurements":false,"new_allocation":new_allocation,"device_memory":null,
            "decision":"admitted","reasons":[],"caveat":CAVEAT});
        let mut reasons: Vec<String> = Vec::new();
        match integer(&field("estimated_host_bytes")) {
            Some(host) if host >= 0 => {
                if host > self.host_limit {
                    reasons.push(format!(
                        "estimated host bytes {host} exceed the host ceiling {}",
                        self.host_limit
                    ));
                }
            }
            _ => reasons.push("host estimate unavailable or negative".into()),
        }
        if device_index(device).is_none() {
            receipt["device_memory"] =
                json!({"status":"not_applicable","reason":"CPU route: no device allocation"});
        } else {
            let need = integer(&field("estimated_device_bytes"));
            match need {
                Some(n) if n >= 0 => {
                    if n > self.device_limit {
                        reasons.push(format!(
                            "estimated device bytes {n} exceed the device ceiling {}",
                            self.device_limit
                        ));
                    }
                }
                _ => reasons.push("device estimate unavailable or negative".into()),
            }
            let read = (self.query)(device, timeout_s).and_then(|memory| {
                let (free, total) = (integer(&memory["free_bytes"]), integer(&memory["total_bytes"]));
                match (free, total) {
                    (Some(f), Some(t)) if f >= 0 && t > 0 && f <= t => Ok((memory, f)),
                    _ => Err(ResourceError::Unavailable(
                        "free-memory read is not a valid pair of byte counts with 0 <= free <= total".into(),
                    )),
                }
            });
            match read {
                Ok((memory, free)) => {
                    let mut record = json!({"status":"read"});
                    if let Some(object) = memory.as_object() {
                        for (k, v) in object {
                            record[k] = v.clone();
                        }
                    }
                    if new_allocation
                        && let Some(n) = need
                        && n > free
                    {
                        reasons.push(format!(
                            "estimated device bytes {n} exceed the fresh free device memory {free}"
                        ));
                    }
                    if !new_allocation {
                        record["note"] = json!(
                            "the resident evaluator of this variant already holds its allocation; the free-memory comparison applies to new allocations"
                        );
                    }
                    receipt["device_memory"] = record;
                }
                Err(ResourceError::Unavailable(error)) => {
                    receipt["device_memory"] = json!({"status":"unavailable","error":error});
                    reasons.push(
                        "fresh free device memory could not be read; refusing rather than assuming"
                            .into(),
                    );
                }
                Err(other) => return Err(other),
            }
        }
        receipt["reasons"] = json!(reasons);
        if !reasons.is_empty() {
            receipt["decision"] = json!("refused");
            return Err(ResourceError::Refused {
                message: reasons.join("; "),
                receipt,
            });
        }
        Ok(receipt)
    }

    /// Post-attempt measurement receipt; `decision` is `within` or `overrun`.
    pub fn measure(
        &self,
        device: &str,
        device_peak_reserved_bytes: &Value,
        host_usage: &Value,
    ) -> Value {
        let usage = if host_usage.is_object() {
            host_usage.clone()
        } else {
            json!({})
        };
        let host_peak = usage
            .get("peak_job_memory_bytes")
            .cloned()
            .unwrap_or(Value::Null);
        let mut receipt = json!({"version":RECEIPT_VERSION,"limits":self.limits,"measured_at":now_iso(),"device":device,
            "device_peak_reserved_bytes":device_peak_reserved_bytes,"host_peak_job_memory_bytes":host_peak,
            "host_enforcement":usage.get("kind").cloned().unwrap_or(Value::Null),"decision":"within","reasons":[],
            "caveat":CAVEAT});
        let mut reasons: Vec<String> = Vec::new();
        if device_index(device).is_some() {
            match integer(device_peak_reserved_bytes) {
                Some(p) if p >= 0 => {
                    if p > self.device_limit {
                        reasons.push(format!(
                            "measured device pool peak {p} exceeds the device ceiling {}",
                            self.device_limit
                        ));
                    }
                }
                _ => reasons.push(
                    "device pool peak was not reported, or is negative, for a CUDA attempt".into(),
                ),
            }
        }
        if !host_peak.is_null() && !integer(&host_peak).is_some_and(|h| h >= 0) {
            reasons.push("measured host peak is not a nonnegative integer".into());
        } else if let Some(h) = integer(&host_peak)
            && h > self.host_limit
        {
            reasons.push(format!(
                "measured host peak {h} exceeds the host ceiling {}",
                self.host_limit
            ));
        }
        if !reasons.is_empty() {
            receipt["decision"] = json!("overrun");
        }
        receipt["reasons"] = json!(reasons);
        receipt
    }
}
