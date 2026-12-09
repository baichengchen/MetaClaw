//! Durable reduced-only CPU worker owner. Numerical admission happens once,
//! outside this owner. Failed/refused queries retain their actual elapsed cost;
//! they never silently run a native fallback or inherit a previous answer.
use super::{
    artifact, deployment::Admitted, evaluator::Evaluator, response::Limits as ResponseLimits,
};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy)]
pub struct Limits {
    pub response: ResponseLimits,
    pub maximum_output_bytes: usize,
    pub maximum_queries: usize,
    pub query_seconds: f64,
    pub session_seconds: f64,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            response: ResponseLimits::default(),
            maximum_output_bytes: 64 << 20,
            maximum_queries: 1024,
            query_seconds: 120.,
            session_seconds: 3600.,
        }
    }
}
pub fn safe_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
}
/// Shared no-link path admission for separately packaged native worker inputs.
pub fn checked(path: &Path) -> Result<(), String> {
    artifact::no_links(path).map_err(|e| format!("output path: {e:?}"))
}
/// Trusted deployment file only; request messages never select a family path.
pub fn read_configuration(path: &Path) -> Result<Value, String> {
    checked(path)?;
    let metadata = fs::symlink_metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > 4 << 20 {
        return Err("bounded local configuration file required".into());
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000);
    }
    let opened = options.open(path).map_err(|e| e.to_string())?;
    if opened.metadata().map_err(|e| e.to_string())?.len() != metadata.len() {
        return Err("configuration changed before open".into());
    }
    let mut raw = Vec::new();
    opened
        .take((4 << 20) + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 != metadata.len() {
        return Err("configuration changed while reading".into());
    }
    checked(path)?;
    serde_json::from_slice(&raw).map_err(|e| e.to_string())
}
pub(super) fn write(path: &Path, value: &Value, remaining: &mut usize) -> Result<usize, String> {
    let parent = path.parent().ok_or("output has no owner")?;
    checked(parent)?;
    let raw = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    let n = raw.len().checked_add(1).ok_or("output overflow")?;
    if n > *remaining {
        return Err("output storage budget".into());
    }
    // Charge the attempted bytes even if a partial write later fails.
    *remaining -= n;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    f.write_all(&raw)
        .and_then(|()| f.write_all(b"\n"))
        .and_then(|()| f.sync_all())
        .map_err(|e| e.to_string())?;
    checked(path)?;
    if serde_json::from_slice::<Value>(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?
        != *value
    {
        return Err("durable output readback differs".into());
    }
    Ok(n)
}
pub struct Session<'a> {
    evaluator: Evaluator<'a>,
    root: PathBuf,
    canonical: PathBuf,
    limits: Limits,
    remaining: usize,
    admitted: &'a Admitted,
    started: Instant,
    queries: usize,
    closed: bool,
    poisoned: bool,
}
impl<'a> Session<'a> {
    /// An exclusive session directory is required. No old artifacts or partial
    /// directories are removed or accepted as a new output transaction.
    pub fn new(admitted: &'a Admitted, root: &Path, limits: Limits) -> Result<Self, String> {
        if limits.maximum_output_bytes < 8192
            || limits.maximum_output_bytes > 1 << 30
            || limits.maximum_queries == 0
            || limits.maximum_queries > 1024
            || !limits.query_seconds.is_finite()
            || !(0. < limits.query_seconds && limits.query_seconds <= 3600.)
            || !limits.session_seconds.is_finite()
            || limits.session_seconds < limits.query_seconds
            || limits.session_seconds > 86400.
        {
            return Err("worker limits outside explicit bounds".into());
        }
        let parent = root.parent().ok_or("session parent required")?;
        checked(parent)?;
        if !root.is_absolute()
            || root
                .file_name()
                .and_then(|s| s.to_str())
                .is_none_or(|s| !safe_id(s))
        {
            return Err("safe absolute session root required".into());
        }
        let evaluator = admitted
            .online
            .evaluator(limits.response)
            .map_err(|e| format!("{e:?}"))?;
        fs::create_dir(root).map_err(|e| e.to_string())?;
        checked(root)?;
        let canonical = root.canonicalize().map_err(|e| e.to_string())?;
        let mut value = Self {
            evaluator,
            root: root.to_owned(),
            canonical,
            limits,
            remaining: limits.maximum_output_bytes,
            admitted,
            started: Instant::now(),
            queries: 0,
            closed: false,
            poisoned: false,
        };
        write(
            &value.root.join("ADMISSION.json"),
            &json!({"schema":"metaclaw.whole-device-worker-admission/1","family":admitted.online.describe(),"cost":admitted.cost,"actual_mode":"whole_device_rom","actual_device":"cpu","native_steps":0,"accuracy_qualified":false}),
            &mut value.remaining,
        )?;
        Ok(value)
    }
    fn owner(&self) -> Result<(), String> {
        checked(&self.root)?;
        if self.root.canonicalize().map_err(|e| e.to_string())? != self.canonical {
            return Err("session owner changed".into());
        }
        Ok(())
    }
    pub fn deadline_reached(&self) -> bool {
        self.started.elapsed().as_secs_f64() >= self.limits.session_seconds
    }
    pub fn description(&self) -> Value {
        self.admitted.online.describe()
    }
    pub fn fresh_solve_count(&self) -> u64 {
        self.evaluator.fresh_solve_count()
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        if self.closed || self.poisoned {
            return Err("worker closed or output owner poisoned".into());
        }
        self.owner()?;
        if !safe_id(id) || self.queries >= self.limits.maximum_queries || self.deadline_reached() {
            return Err("request identity/count/deadline refused".into());
        }
        let dir = self.root.join(id);
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        checked(&dir)?;
        self.queries += 1;
        let begin = Instant::now();
        let before = self.fresh_solve_count();
        let operation = (|| -> Result<Value, String> {
            write(&dir.join("QUERY.json"), query, &mut self.remaining)?;
            self.evaluator
                .set_query(query, "cpu", "float64")
                .map_err(|e| format!("query: {e:?}"))?;
            // Conservative serialized-array allowance admitted before the solve.
            let count = query["frequencies_hz"]
                .as_array()
                .ok_or("frequency roster")?
                .len();
            if count
                .checked_mul(2048)
                .and_then(|n| n.checked_add(8192))
                .is_none_or(|n| n > self.remaining)
            {
                return Err("complete numerical output budget".into());
            }
            let session_start = self.started;
            let mut evaluation = self
                .evaluator
                .evaluate(|| {
                    cancel()
                        || begin.elapsed().as_secs_f64() >= self.limits.query_seconds
                        || session_start.elapsed().as_secs_f64() >= self.limits.session_seconds
                })
                .map_err(|e| format!("evaluate: {e:?}"))?;
            if cancel() {
                return Err("cancelled before output commit".into());
            }
            evaluation.result["request_id"] = json!(id);
            evaluation.result["output_persistence"] = json!(
                "RESULT.json contains all required RF arrays; completion is the matching complete.json marker"
            );
            evaluation.result["worker_cost_scope"] = json!({"offline_admission":self.admitted.cost,"native_fallback_calls":0,"operational_reference_solves":0,"qualification":"none performed; diagnostic response only"});
            let bytes = write(
                &dir.join("RESULT.json"),
                &evaluation.result,
                &mut self.remaining,
            )?;
            self.owner()?;
            if cancel()
                || begin.elapsed().as_secs_f64() >= self.limits.query_seconds
                || self.deadline_reached()
            {
                return Err(
                    "cancelled/deadline after partial durable output; no completion".into(),
                );
            }
            let delivery = json!({"schema":"metaclaw.whole-device-worker-delivery/1","request_id":id,"result_file":"RESULT.json","result_bytes":bytes,"query_file":"QUERY.json","fresh_solve_count":self.fresh_solve_count(),"request_to_result_readback_s":begin.elapsed().as_secs_f64(),"durable_file_contents_read_back":true,"native_fallback_calls":0,"full_grid_update_calls":0});
            write(&dir.join("DELIVERY.json"), &delivery, &mut self.remaining)?;
            write(
                &dir.join("complete.pending"),
                &delivery,
                &mut self.remaining,
            )?;
            fs::rename(dir.join("complete.pending"), dir.join("complete.json"))
                .map_err(|e| e.to_string())?;
            Ok(
                json!({"event":"result","request_id":id,"result":evaluation.result,"delivery":delivery,"output_directory":dir,"request_to_completion_marker_s":begin.elapsed().as_secs_f64()}),
            )
        })();
        match operation {
            Ok(v) => Ok(v),
            Err(error) => {
                let failure = json!({"event":"failed","request_id":id,"error":error,"elapsed_s":begin.elapsed().as_secs_f64(),"fresh_solve_count_before":before,"fresh_solve_count_after":self.fresh_solve_count(),"native_fallback_calls":0,"operational_reference_solves":0,"completion_published":false});
                if self.owner().is_err()
                    || write(&dir.join("FAILURE.json"), &failure, &mut self.remaining).is_err()
                {
                    self.poisoned = true;
                    return Err(format!(
                        "{error}; failure receipt could not be committed; worker poisoned"
                    ));
                }
                Ok(failure)
            }
        }
    }
    pub fn close(&mut self, reason: &str) -> Result<Value, String> {
        if self.closed {
            return Err("worker already closed".into());
        }
        self.evaluator.close();
        self.closed = true;
        let record = json!({"event":"closed","reason":reason,"attempted_queries":self.queries,"fresh_solve_count":self.fresh_solve_count(),"owned_numerical_resources_released":true,"gpu_context_created":false,"native_steps":0,"session_wall_s":self.started.elapsed().as_secs_f64(),"poisoned":self.poisoned});
        self.owner()?;
        write(&self.root.join("CLOSED.json"), &record, &mut self.remaining)?;
        Ok(record)
    }
}
impl Drop for Session<'_> {
    fn drop(&mut self) {
        self.evaluator.close();
    }
}

impl super::protocol::Session for Session<'_> {
    fn deadline_reached(&self) -> bool {
        Session::deadline_reached(self)
    }
    fn fresh_solve_count(&self) -> u64 {
        Session::fresh_solve_count(self)
    }
    fn evaluate(
        &mut self,
        id: &str,
        query: &Value,
        cancel: impl FnMut() -> bool,
    ) -> Result<Value, String> {
        Session::evaluate(self, id, query, cancel)
    }
    fn close(&mut self, reason: &str) -> Result<Value, String> {
        Session::close(self, reason)
    }
}
