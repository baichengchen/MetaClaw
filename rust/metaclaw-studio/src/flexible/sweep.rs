//! Original fixed-bend port sweep, with independent drafts and durable requests.
//! These curves contain no E/H or broadband qualification.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
pub const SCHEMA: &str = "metaclaw.flexible-frequency-sweep/1";
pub const SCOPE: &str = "PORT_ONLY_BROADBAND_QUALIFICATION_PENDING";
const MAX_BYTES: usize = 2 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    pub start_ghz: String,
    pub stop_ghz: String,
    pub count: String,
    pub state_index: String,
}
impl Default for Draft {
    fn default() -> Self {
        Self {
            start_ghz: "2".into(),
            stop_ghz: "3".into(),
            count: "11".into(),
            state_index: "15".into(),
        }
    }
}
impl Draft {
    pub fn request(&self, model: Model) -> Result<Value> {
        let start = self
            .start_ghz
            .parse::<f64>()
            .map_err(|_| "Start GHz must be numeric")?;
        let stop = self
            .stop_ghz
            .parse::<f64>()
            .map_err(|_| "Stop GHz must be numeric")?;
        let count = self
            .count
            .parse::<usize>()
            .map_err(|_| "Point count must be an integer")?;
        let state = self
            .state_index
            .parse::<usize>()
            .map_err(|_| "Bend state must be an integer")?;
        require(state <= 30, "Bend state must be 0..30")?;
        Ok(
            json!({"project":project(model),"state_index":state,"frequencies_hz":frequencies(start,stop,count)?}),
        )
    }
}
pub fn frequencies(start: f64, stop: f64, count: usize) -> Result<Vec<f64>> {
    require(
        start.is_finite()
            && stop.is_finite()
            && start >= 1.
            && stop <= 4.
            && start < stop
            && (2..=41).contains(&count),
        "Choose 1–4 GHz, stop above start and 2–41 solved samples",
    )?;
    let f = (0..count)
        .map(|i| ((start + (stop - start) * i as f64 / (count - 1) as f64) * 1e9).round())
        .collect::<Vec<_>>();
    require(
        f.windows(2).all(|w| w[0] < w[1]),
        "Frequency interval is too narrow for distinct samples",
    )?;
    Ok(f)
}
fn physical(v: &Value) -> Value {
    json!({"project":v["project"],"state_index":v["state_index"],"frequencies_hz":v["frequencies_hz"]})
}
fn request(v: &Value, model: Model) -> Result<()> {
    require(
        validate_project(&v["project"])? == model && integer(&v["state_index"], 30).is_ok(),
        "Sweep physical model or bend differs",
    )?;
    let f = v["frequencies_hz"]
        .as_array()
        .filter(|a| (2..=41).contains(&a.len()))
        .ok_or("Sweep needs 2–41 frequencies")?;
    let f = f.iter().map(number).collect::<Result<Vec<_>>>()?;
    require(
        f.iter().all(|f| (1e9..=4e9).contains(f)) && f.windows(2).all(|w| w[0] < w[1]),
        "Frequencies must increase strictly within 1–4 GHz",
    )
}
fn pair(v: &Value) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("Complex port pair missing")?;
    Ok([number(&a[0])?, number(&a[1])?])
}
fn near(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.)
}
fn mapping(v: &Value, max: usize, nonempty: bool) -> bool {
    v.as_object().is_some_and(|a| {
        (!nonempty || !a.is_empty()) && serde_json::to_vec(v).is_ok_and(|b| b.len() <= max)
    })
}
fn same_summary(a: &Value, b: &Value) -> bool {
    if let Some(b) = b.as_f64() {
        return a.as_f64().is_some_and(|a| near(a, b));
    }
    if let Some(b) = b.as_array() {
        return a.as_array().is_some_and(|a| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_summary(a, b))
        });
    }
    if let Some(b) = b.as_object() {
        return a.is_object() && b.iter().all(|(k, b)| same_summary(&a[k], b));
    }
    a == b
}
fn summarize(samples: &[Value], total: usize) -> Value {
    let mut zeros = Vec::new();
    for s in samples {
        if s["z_in_ohm"][1].as_f64() == Some(0.) {
            zeros.push(json!({"kind":"sample_zero","frequency_hz":s["frequency_hz"],"lower_frequency_hz":s["frequency_hz"],"upper_frequency_hz":s["frequency_hz"],"lower_point_index":s["point_index"],"upper_point_index":s["point_index"]}));
        }
    }
    for w in samples.windows(2) {
        let (a, b) = (
            w[0]["z_in_ohm"][1].as_f64().unwrap(),
            w[1]["z_in_ohm"][1].as_f64().unwrap(),
        );
        if a * b < 0. {
            let scale = a.abs().max(b.abs());
            let t = (a.abs() / scale) / (a.abs() / scale + b.abs() / scale);
            let f = w[0]["frequency_hz"].as_f64().unwrap();
            let end = w[1]["frequency_hz"].as_f64().unwrap();
            zeros.push(json!({"kind":"linear_interpolation","frequency_hz":f+t*(end-f),"lower_frequency_hz":f,"upper_frequency_hz":end,"lower_point_index":w[0]["point_index"],"upper_point_index":w[1]["point_index"]}));
        }
    }
    zeros.sort_by(|a, b| {
        a["frequency_hz"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["frequency_hz"].as_f64().unwrap())
    });
    let norm = |s: &Value| {
        let p = pair(&s["s11"]).unwrap();
        p[0].hypot(p[1])
    };
    let best=samples.iter().min_by(|a,b|norm(a).total_cmp(&norm(b))).map(|s|json!({"point_index":s["point_index"],"frequency_hz":s["frequency_hz"],"s11_db":s["s11_db"],"abs_s11":norm(s),"at_sweep_boundary":s["point_index"]==0||s["point_index"]==total-1}));
    json!({"sample_count":samples.len(),"complete":samples.len()==total,"best_sampled_match":best,"reactance_zero_crossings":zeros})
}
/// Original frontend sweep reader, including complete sampled port algebra,
/// immutable frequency roster, native point lineage and bounded summaries.
pub fn admit(v: &Value, model: Model) -> Result<()> {
    request(v, model)?;
    require(
        v["schema"] == SCHEMA
            && v["operation"] == "sweep"
            && v["scope"] == SCOPE
            && v["qualified"] == false
            && hex(&v["run_id"], 12)
            && ["queued", "running", "success", "error", "cancelled"]
                .contains(&v["status"].as_str().unwrap_or(""))
            && [
                "queued",
                "reattaching",
                "solving",
                "complete",
                "cancelled",
                "error",
            ]
            .contains(&v["phase"].as_str().unwrap_or(""))
            && v["worker_active"].is_boolean(),
        "Invalid sweep status, scope or owner",
    )?;
    require(
        v["resumed_from_run_id"].is_null() || hex(&v["resumed_from_run_id"], 12),
        "Invalid sweep resume origin",
    )?;
    require(
        v["error"].is_null() || v["error"].is_string(),
        "Invalid sweep error",
    )?;
    let q = curvature(integer(&v["state_index"], 30)?)?;
    require(
        near(number(&v["curvature_m_inv"])?, q),
        "Sweep curvature differs",
    )?;
    let fs = v["frequencies_hz"].as_array().unwrap();
    let samples = v["samples"]
        .as_array()
        .filter(|a| a.len() <= fs.len())
        .ok_or("Sweep sample prefix missing")?;
    v["point_source_run_ids"]
        .as_array()
        .filter(|a| a.len() == samples.len() && a.iter().all(|v| hex(v, 12)))
        .ok_or("Point source lineage missing")?;
    let mut ids = BTreeSet::new();
    for (i, p) in samples.iter().enumerate() {
        require(
            p["point_index"] == i
                && p["frequency_hz"] == fs[i]
                && p["model"] == model.key()
                && p["state_index"] == v["state_index"]
                && near(number(&p["curvature_m_inv"])?, q)
                && hex(&p["sample_id"], 32)
                && ids.insert(p["sample_id"].as_str().unwrap())
                && p["status"] == "computed_unqualified"
                && p["converged"] == true,
            "Sweep point identity or convergence differs",
        )?;
        let d = &p["diagnostics"];
        require(
            mapping(&p["solver_policy"], 8192, true)
                && mapping(d, 16384, false)
                && d["frequency_hz"] == p["frequency_hz"]
                && near(number(&d["curvature_m_inv"])?, q)
                && d["postprocessing"] == "port_only"
                && d["fields_computed"] == false
                && d["radiation_computed"] == false,
            "Sweep diagnostics or port-only scope differs",
        )?;
        let [r, x] = pair(&p["z_in_ohm"])?;
        let [sr, si] = pair(&p["s11"])?;
        let [vr, vi] = pair(&p["voltage_v"])?;
        let [ir, ii] = pair(&p["current_a"])?;
        let den = (r + 50.).powi(2) + x * x;
        let power = number(&p["accepted_power_w"])?;
        let mag = sr.hypot(si);
        require(
            den > 0.
                && near(sr, (r * r + x * x - 2500.) / den)
                && near(si, 100. * x / den)
                && near(vr + 50. * ir, 20.)
                && near(vi + 50. * ii, 0.)
                && near(vr, r * ir - x * ii)
                && near(vi, r * ii + x * ir)
                && near(power, 0.5 * (vr * ir + vi * ii))
                && near(power, 1. - mag * mag)
                && power >= 0.,
            "Sweep port normalization/algebra differs",
        )?;
        require(
            (0.0..=1e-6).contains(&number(&p["true_relative_residual"])?)
                && number(&p["solve_elapsed_s"])? >= 0.,
            "Sweep residual or duration invalid",
        )?;
        require(
            if mag == 0. {
                p["s11_db"].is_null()
            } else {
                near(number(&p["s11_db"])?, 20. * mag.log10())
            },
            "S11 dB differs from complex sample",
        )?;
    }
    if v["current_point_index"].is_null() {
        require(
            v["current_frequency_hz"].is_null(),
            "Current sweep frequency has no index",
        )?;
    } else {
        let i = integer(&v["current_point_index"], fs.len() - 1)?;
        require(
            v["current_frequency_hz"] == fs[i],
            "Current frequency differs",
        )?;
    }
    if !v["solver_progress"].is_null() {
        require(
            v["phase"] == "solving" && !v["current_point_index"].is_null(),
            "Unexpected sweep progress",
        )?;
        workspace::progress(&v["solver_progress"], &v["state_index"])?;
    }
    require(
        same_summary(&v["summary"], &summarize(samples, fs.len()))
            && (!(v["status"] == "success" || v["phase"] == "complete")
                || samples.len() == fs.len()),
        "Sweep summary or completion differs",
    )?;
    require(
        serde_json::to_vec(v).map_err(|e| e.to_string())?.len() <= MAX_BYTES,
        "Sweep exceeds browser storage bound",
    )
}
fn transition(old: &Value, new: &Value, resume: bool) -> Result<()> {
    let reattaching = resume
        && ["queued", "reattaching", "cancelled", "error"]
            .contains(&new["phase"].as_str().unwrap_or(""));
    let a = old["samples"].as_array().ok_or("Prior samples missing")?;
    let b = new["samples"].as_array().ok_or("Samples missing")?;
    require(
        same_data(&physical(old), &physical(new))
            && (reattaching || b.len() >= a.len())
            && a.iter().zip(b).all(|(a, b)| same_data(a, b))
            && old["point_source_run_ids"]
                .as_array()
                .unwrap()
                .iter()
                .zip(new["point_source_run_ids"].as_array().unwrap())
                .all(|(a, b)| a == b),
        "Sweep update changed immutable plan or saved samples",
    )?;
    require(
        if resume {
            new["run_id"] != old["run_id"] && new["resumed_from_run_id"] == old["run_id"]
        } else {
            new["run_id"] == old["run_id"]
                && (!["success", "error", "cancelled"]
                    .contains(&old["status"].as_str().unwrap_or(""))
                    || new["status"] == old["status"])
        },
        "Sweep update changed owner or closed status",
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub id: String,
    pub request: Value,
    pub resume: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Owner {
    pub base: String,
    pub namespace_id: String,
    pub job: Option<Value>,
    pub pending: Option<Pending>,
    pub unknown: bool,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub draft: Draft,
    pub owner: Option<Owner>,
    pub by_state: BTreeMap<String, Value>,
    #[serde(default)]
    pub selected_state: Option<usize>,
    #[serde(default)]
    pub legacy_active_run: Option<String>,
    #[serde(skip)]
    pub history: Vec<Value>,
    #[serde(skip)]
    pub poll_epoch: u64,
}
impl State {
    pub fn validate(&self, model: Model) -> Result<()> {
        require(
            [
                &self.draft.start_ghz,
                &self.draft.stop_ghz,
                &self.draft.count,
                &self.draft.state_index,
            ]
            .iter()
            .all(|v| v.len() <= 64),
            "Sweep draft is too large",
        )?;
        require(self.by_state.len() <= 31, "Too many saved bend curves")?;
        require(
            self.selected_state.is_none_or(|n| n <= 30)
                && self
                    .legacy_active_run
                    .as_ref()
                    .is_none_or(|r| hex(&json!(r), 12)),
            "Saved sweep selection or legacy owner malformed",
        )?;
        for (key, v) in &self.by_state {
            admit(v, model)?;
            require(
                key == &v["state_index"].to_string(),
                "Saved sweep state key differs",
            )?;
        }
        if let Some(o) = &self.owner {
            require(
                o.base.len() <= 2048
                    && (o.base.starts_with("http://") || o.base.starts_with("https://"))
                    && hex(&json!(o.namespace_id), 32),
                "Sweep runtime owner invalid",
            )?;
            if let Some(j) = &o.job {
                admit(j, model)?;
                require(
                    j["namespace_id"] == o.namespace_id && hex(&j["client_request_id"], 32),
                    "Saved sweep namespace differs",
                )?;
            }
            if let Some(p) = &o.pending {
                require(
                    hex(&json!(p.id), 32) && p.resume.as_ref().is_none_or(|r| hex(&json!(r), 12)),
                    "Sweep pending identity invalid",
                )?;
                request(&p.request, model)?;
            }
            require(
                !o.unknown
                    || o.pending.is_some()
                    || o.job
                        .as_ref()
                        .is_some_and(|j| j["completion_unknown"] == true),
                "Unknown sweep lacks saved ownership",
            )?;
        }
        require(
            serde_json::to_vec(self).map_err(|e| e.to_string())?.len() <= MAX_BYTES,
            "Saved sweeps exceed 2 MiB; earlier curves retained",
        )
    }
    pub fn busy(&self) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|o| o.unknown || o.job.as_ref().is_some_and(native::active))
    }
    pub fn edit(&mut self, key: &str, value: String) -> Result<()> {
        require(value.len() <= 64, "Sweep input too large")?;
        match key {
            "sweep-start" => self.draft.start_ghz = value,
            "sweep-stop" => self.draft.stop_ghz = value,
            "sweep-count" => self.draft.count = value,
            "sweep-state" => self.draft.state_index = value,
            _ => return Err("Unknown sweep input".into()),
        }
        Ok(())
    }
    pub fn connect(&mut self, base: &str, cap: &Value, model: Model) -> Result<()> {
        let namespace = native::catalog(cap, model)?;
        if let Some(o) = &self.owner {
            require(
                o.base == base && o.namespace_id == namespace,
                "Reconnect original sweep runtime namespace",
            )?;
        } else {
            self.owner = Some(Owner {
                base: base.into(),
                namespace_id: namespace.into(),
                job: None,
                pending: None,
                unknown: false,
            });
        }
        self.validate(model)
    }
    pub fn begin(
        &mut self,
        base: &str,
        cap: &Value,
        model: Model,
        id: String,
        resume: bool,
    ) -> Result<(String, Value)> {
        self.validate(model)?;
        require(!self.busy(), "Resolve active or uncertain sweep first")?;
        self.connect(base, cap, model)?;
        require(
            hex(&json!(id), 32)
                && cap["frequency_sweep"]["ready"] == true
                && cap["frequency_sweep"]["models"][model.key()] == true,
            "Runtime has not admitted this model's port sweep",
        )?;
        let o = self.owner.as_ref().unwrap();
        require(
            o.pending.as_ref().is_none_or(|p| p.id != id),
            "Fresh request identity required",
        )?;
        let (input, prior) = if resume {
            let j = o.job.as_ref().ok_or("No saved runtime sweep to resume")?;
            require(
                ["success", "error", "cancelled"].contains(&j["status"].as_str().unwrap_or(""))
                    && j["completion_unknown"] != true,
                "Resume requires known closed sweep",
            )?;
            (physical(j), Some(j["run_id"].as_str().unwrap().to_owned()))
        } else {
            (self.draft.request(model)?, None)
        };
        let mut body = input.clone();
        body["client_request_id"] = json!(id);
        let tail = if let Some(r) = &prior {
            body = json!({"client_request_id":id});
            format!("sweeps/{r}/resume")
        } else {
            "sweeps".into()
        };
        let o = self.owner.as_mut().unwrap();
        o.pending = Some(Pending {
            id,
            request: input,
            resume: prior,
        });
        o.unknown = true;
        Ok((tail, body))
    }
    pub fn accept(
        &mut self,
        j: Value,
        model: Model,
        expected: Option<&str>,
        pending: bool,
    ) -> Result<()> {
        admit(&j, model)?;
        let o = self.owner.as_ref().ok_or("Sweep owner absent")?;
        require(
            j["namespace_id"] == o.namespace_id
                && hex(&j["client_request_id"], 32)
                && expected.is_none_or(|r| j["run_id"] == r),
            "Sweep response owner differs",
        )?;
        let binding = if pending || o.unknown {
            let p = o
                .pending
                .as_ref()
                .ok_or("Exact saved sweep request absent")?;
            require(
                j["client_request_id"] == p.id
                    && same_data(&physical(&j), &p.request)
                    && j["resumed_from_run_id"] == json!(p.resume),
                "Sweep acknowledgment differs from saved request",
            )?;
            Some(p)
        } else {
            None
        };
        if let Some(old) = &o.job {
            if old["run_id"] == j["run_id"] {
                transition(old, &j, false)?;
            } else if binding.is_some_and(|p| p.resume.is_some()) {
                transition(old, &j, true)?;
            }
        }
        let mut next = self.clone();
        let o = next.owner.as_mut().unwrap();
        o.unknown = j["completion_unknown"] == true;
        o.job = Some(j.clone());
        next.selected_state = Some(j["state_index"].as_u64().unwrap() as usize);
        next.by_state.insert(j["state_index"].to_string(), j);
        next.validate(model)?;
        *self = next;
        Ok(())
    }
    pub fn recover(&mut self, j: Value, model: Model) -> Result<String> {
        let o = self.owner.as_ref().ok_or("Sweep owner absent")?;
        let p = o.pending.as_ref().ok_or("No saved sweep request")?;
        require(
            j["namespace_id"] == o.namespace_id && j["client_request_id"] == p.id,
            "Sweep lookup owner differs",
        )?;
        match j["found"].as_bool() {
            Some(false) => {
                require(
                    j.get("run_id").is_none() && j.get("project").is_none(),
                    "Contradictory sweep absence",
                )?;
                self.owner.as_mut().unwrap().unknown = false;
                Ok(
                    "Runtime confirmed no reservation. A new sweep requires an explicit action."
                        .into(),
                )
            }
            Some(true) => {
                self.accept(j, model, None, true)?;
                Ok("Exact saved sweep recovered without another submission.".into())
            }
            _ => Err("Sweep lookup presence missing".into()),
        }
    }
    pub fn import_legacy(&mut self, v: &Value, model: Model) -> Result<()> {
        require(
            v["schema"] == "metahz.flexible-sweeps/1",
            "Original sweep store schema differs",
        )?;
        let map = v["byState"]
            .as_object()
            .ok_or("Original saved curves absent")?;
        let mut next = self.clone();
        require(
            next.by_state.is_empty() && next.owner.is_none(),
            "New sweep storage already owns data",
        )?;
        require(
            v["activeRun"].is_null() || hex(&v["activeRun"], 12),
            "Original active run malformed",
        )?;
        for (k, s) in map {
            admit(s, model)?;
            require(
                k == &s["state_index"].to_string(),
                "Original saved bend differs",
            )?;
            next.by_state.insert(k.clone(), s.clone());
        }
        // Legacy curves have no namespace/token provenance. They remain viewable
        // offline; they cannot silently become a new runtime's owned job.
        if !v["resumeSource"].is_null() {
            admit(&v["resumeSource"], model)?;
        }
        next.legacy_active_run = v["activeRun"].as_str().map(str::to_string);
        next.validate(model)?;
        *self = next;
        Ok(())
    }
    pub fn select_saved(&mut self, j: &Value, model: Model) -> Result<()> {
        admit(j, model)?;
        let i = j["state_index"].as_u64().unwrap() as usize;
        require(
            self.by_state.get(&i.to_string()) == Some(j),
            "Local curve differs from saved state",
        )?;
        self.selected_state = Some(i);
        Ok(())
    }
    pub fn selected(&self) -> Option<&Value> {
        self.selected_state
            .and_then(|i| self.by_state.get(&i.to_string()))
            .or_else(|| self.owner.as_ref().and_then(|o| o.job.as_ref()))
            .or_else(|| self.by_state.get(&self.draft.state_index))
    }
    pub fn csv(&self) -> Result<String> {
        let j = self.selected().ok_or("No saved sweep")?;
        let mut out="run_id,source_run_id,sample_id,state_index,frequency_hz,s11_real,s11_imag,s11_db,resistance_ohm,reactance_ohm,accepted_power_w,true_relative_residual,solve_elapsed_s\n".to_string();
        for (i, p) in j["samples"].as_array().unwrap().iter().enumerate() {
            let _ = writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{},{},{},{}",
                j["run_id"].as_str().unwrap(),
                j["point_source_run_ids"][i].as_str().unwrap(),
                p["sample_id"].as_str().unwrap(),
                p["state_index"],
                p["frequency_hz"],
                p["s11"][0],
                p["s11"][1],
                if p["s11_db"].is_null() {
                    String::new()
                } else {
                    p["s11_db"].to_string()
                },
                p["z_in_ohm"][0],
                p["z_in_ohm"][1],
                p["accepted_power_w"],
                p["true_relative_residual"],
                p["solve_elapsed_s"]
            );
        }
        Ok(out)
    }
}

pub fn render(s: &Session, blocked: bool) -> String {
    use crate::view::escape;
    let state = &s.work().sweep;
    let owner = state.owner.as_ref();
    let busy = state.busy();
    let ready = s.native_catalog.as_ref().is_some_and(|(_, v)| {
        v["frequency_sweep"]["ready"] == true
            && v["frequency_sweep"]["models"][s.model.key()] == true
    });
    let mut h="<section aria-label=\"Flexible frequency sweep\"><h2>Frequency response at one bend</h2><p>Fresh integral-equation port solutions, 1–4 GHz. Curves are computed samples; broadband qualification, E/H and radiation are not supplied by this sweep.</p>".to_string();
    for (key, label, value) in [
        ("start", "Start (GHz)", &state.draft.start_ghz),
        ("stop", "Stop (GHz)", &state.draft.stop_ghz),
        ("count", "Solved samples (2–41)", &state.draft.count),
        (
            "state",
            "Bend state (0–30; 15 is flat)",
            &state.draft.state_index,
        ),
    ] {
        let _ = write!(
            h,
            "<label>{label}<input data-flexible-input=\"sweep-{key}\" value=\"{}\" {}></label>",
            escape(value),
            if blocked || busy { "disabled" } else { "" }
        );
    }
    for (id, label, disabled) in [
        (
            "start",
            "Calculate frequency sweep",
            blocked || s.native_busy() || !ready,
        ),
        (
            "resume",
            "Resume saved sweep",
            blocked || busy || !ready || owner.is_none_or(|o| o.job.is_none()),
        ),
        (
            "refresh",
            "Refresh owned sweep",
            blocked || owner.is_none_or(|o| o.job.is_none()),
        ),
        (
            "cancel",
            "Cancel owned sweep",
            blocked || owner.is_none_or(|o| o.job.as_ref().is_none_or(|j| !native::active(j))),
        ),
        (
            "recover",
            "Recover saved sweep request",
            blocked || owner.is_none_or(|o| o.pending.is_none()),
        ),
        (
            "history",
            "List saved sweeps",
            blocked || s.native_catalog.is_none(),
        ),
        (
            "export",
            "Export saved sweep JSON",
            blocked || state.selected().is_none(),
        ),
        (
            "csv",
            "Export sampled ports CSV",
            blocked || state.selected().is_none(),
        ),
    ] {
        let _ = write!(
            h,
            "<button data-action=\"flexible-sweep-{id}\" {}>{label}</button>",
            if disabled { "disabled" } else { "" }
        );
    }
    if owner.is_some_and(|o| o.unknown) {
        h.push_str("<p class=\"error\">Sweep completion is unknown. Recover the exact saved request; no automatic resubmission occurs.</p>");
    }
    if !ready {
        h.push_str("<p>Check native runtime for this model's actual sweep admission. Printed and wire availability are separate.</p>");
    }
    if let Some(id) = &state.legacy_active_run {
        let _ = write!(
            h,
            "<p>Original saved runtime run {} is retained without adopting its missing namespace identity. Use the original runtime inventory to read its actual state.</p>",
            escape(id)
        );
    }
    for (key, j) in &state.by_state {
        let _ = write!(
            h,
            "<button data-action=\"flexible-sweep-local-{key}\" {}>Saved bend {} · {}</button>",
            if blocked || busy { "disabled" } else { "" },
            key,
            escape(j["run_id"].as_str().unwrap())
        );
    }
    if let Some(j) = state.selected() {
        let _ = write!(
            h,
            "<p data-flexible-sweep-run=\"{}\">Run {} · {} · state {} · {} / {} actual samples</p>",
            escape(j["run_id"].as_str().unwrap()),
            escape(j["run_id"].as_str().unwrap()),
            escape(j["status"].as_str().unwrap()),
            j["state_index"],
            j["samples"].as_array().unwrap().len(),
            j["frequencies_hz"].as_array().unwrap().len()
        );
        let samples = j["samples"].as_array().unwrap();
        let values = samples
            .iter()
            .filter_map(|p| p["s11_db"].as_f64())
            .collect::<Vec<_>>();
        if !values.is_empty() {
            let lo = values.iter().copied().fold(0f64, f64::min) - 3.;
            let hi = values.iter().copied().fold(0f64, f64::max) + 3.;
            let fs = j["frequencies_hz"].as_array().unwrap();
            let f0 = fs[0].as_f64().unwrap();
            let f1 = fs.last().unwrap().as_f64().unwrap();
            h.push_str("<svg viewBox=\"0 0 640 230\" role=\"img\" aria-label=\"Sampled sweep S11 in dB\"><path d=\"M40 10V200H625\" fill=\"none\" stroke=\"currentColor\"/>");
            for p in samples {
                if let Some(db) = p["s11_db"].as_f64() {
                    let x = 40. + 585. * (p["frequency_hz"].as_f64().unwrap() - f0) / (f1 - f0);
                    let y = 200. - 185. * (db - lo) / (hi - lo);
                    let _ = write!(
                        h,
                        "<circle cx=\"{x}\" cy=\"{y}\" r=\"3\" fill=\"currentColor\"><title>{}Hz: {db}dB</title></circle>",
                        p["frequency_hz"]
                    );
                }
            }
            h.push_str("<text x=\"45\" y=\"222\">frequency (Hz), sampled points only</text></svg>");
        }
        h.push_str("<table><thead><tr><th>GHz</th><th>S11 dB</th><th>R Ω</th><th>X Ω</th><th>Accepted W</th><th>Sample / source</th></tr></thead><tbody>");
        for (i, p) in samples.iter().enumerate() {
            let _ = write!(
                h,
                "<tr><td>{:.6}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{} / {}</td></tr>",
                p["frequency_hz"].as_f64().unwrap() / 1e9,
                if p["s11_db"].is_null() {
                    "−∞ (exact zero)".into()
                } else {
                    p["s11_db"].to_string()
                },
                p["z_in_ohm"][0],
                p["z_in_ohm"][1],
                p["accepted_power_w"],
                escape(p["sample_id"].as_str().unwrap()),
                escape(j["point_source_run_ids"][i].as_str().unwrap())
            );
        }
        h.push_str("</tbody></table>");
        let _ = write!(
            h,
            "<p>Minimum is over solved samples only. Reactance zeros are samples or interpolation inside adjacent solved brackets.</p><pre>{}</pre>",
            escape(&serde_json::to_string_pretty(&j["summary"]).unwrap())
        );
    }
    for j in &state.history {
        if j["project"]["model"] == s.model.key() {
            let id = j["run_id"].as_str().unwrap_or("");
            let _ = write!(
                h,
                "<button data-action=\"flexible-sweep-open-{id}\" {}>Open sweep {} · {}</button>",
                if blocked || busy { "disabled" } else { "" },
                escape(id),
                escape(j["status"].as_str().unwrap_or(""))
            );
        }
    }
    h.push_str("</section>");
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cap() -> Value {
        json!({"schema":"metaclaw.flexible-antenna/1","namespace_id":"a".repeat(32),"supports_client_request_id":true,"model_availability":{"wire":{"project":project(Model::Wire)}},"frequency_sweep":{"ready":true,"models":{"wire":true,"printed":false}}})
    }
    fn job(id: &str) -> Value {
        let samples=(0..3).map(|i|json!({"sample_id":format!("{:032x}",i+1),"model":"wire","state_index":15,"curvature_m_inv":0.,"point_index":i,"frequency_hz":2e9+i as f64*5e8,"z_in_ohm":[50.,0.],"s11":[0.,0.],"voltage_v":[10.,0.],"current_a":[0.2,0.],"s11_db":null,"accepted_power_w":1.,"true_relative_residual":1e-12,"solve_elapsed_s":1.,"solver_policy":{"fixture":"exact matched port; no native solve"},"diagnostics":{"frequency_hz":2e9+i as f64*5e8,"curvature_m_inv":0.,"postprocessing":"port_only","fields_computed":false,"radiation_computed":false},"status":"computed_unqualified","converged":true})).collect::<Vec<_>>();
        json!({"schema":SCHEMA,"operation":"sweep","run_id":id,"client_request_id":"b".repeat(32),"namespace_id":"a".repeat(32),"status":"success","error":null,"project":project(Model::Wire),"state_index":15,"curvature_m_inv":0.,"frequencies_hz":[2e9,2.5e9,3e9],"point_source_run_ids":[id,id,id],"summary":summarize(&samples,3),"samples":samples,"current_point_index":null,"current_frequency_hz":null,"phase":"complete","solver_progress":null,"worker_active":false,"resumed_from_run_id":null,"qualified":false,"scope":SCOPE})
    }
    #[test]
    fn sweep_draft_axis_and_independent_serialization() {
        assert_eq!(frequencies(1., 4., 3).unwrap(), vec![1e9, 2.5e9, 4e9]);
        for (a, b, n) in [
            (0.9, 4., 3),
            (1., 4.1, 3),
            (3., 2., 3),
            (1., 4., 42),
            (1., 1. + 1e-12, 3),
        ] {
            assert!(frequencies(a, b, n).is_err());
        }
        let mut state = State::default();
        state.edit("sweep-start", "invalid draft".into()).unwrap();
        let raw = serde_json::to_string(&state).unwrap();
        let restored: State = serde_json::from_str(&raw).unwrap();
        restored.validate(Model::Wire).unwrap();
        assert!(restored.draft.request(Model::Wire).is_err());
        assert_eq!(State::default().draft.start_ghz, "2");
    }
    #[test]
    fn sweep_samples_reject_wrong_phase_lineage_and_summary() {
        let j = job(&"c".repeat(12));
        admit(&j, Model::Wire).unwrap();
        for (pointer, value) in [
            ("/samples/0/voltage_v/1", json!(1.)),
            ("/point_source_run_ids/0", json!("foreign")),
            ("/samples/0/diagnostics/fields_computed", json!(true)),
            ("/summary/complete", json!(false)),
            ("/qualified", json!(true)),
            ("/samples/0/true_relative_residual", json!(1e-3)),
            ("/samples/1/sample_id", j["samples"][0]["sample_id"].clone()),
        ] {
            let mut bad = j.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            assert!(admit(&bad, Model::Wire).is_err(), "{pointer}");
        }
    }
    #[test]
    fn sweep_pending_survives_reload_wrong_ack_and_conclusive_absence() {
        let mut s = State::default();
        s.draft.count = "3".into();
        let (_, body) = s
            .begin(
                "http://127.0.0.1:8517",
                &cap(),
                Model::Wire,
                "b".repeat(32),
                false,
            )
            .unwrap();
        assert!(s.busy());
        assert_eq!(body["frequencies_hz"], json!([2e9, 2.5e9, 3e9]));
        let mut s: State = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        s.validate(Model::Wire).unwrap();
        let mut wrong = job(&"c".repeat(12));
        wrong["client_request_id"] = json!("d".repeat(32));
        assert!(s.accept(wrong, Model::Wire, None, true).is_err());
        assert!(s.busy());
        assert!(
            s.connect("http://127.0.0.1:9999", &cap(), Model::Wire)
                .is_err()
        );
        s.recover(
            json!({"namespace_id":"a".repeat(32),"client_request_id":"b".repeat(32),"found":false}),
            Model::Wire,
        )
        .unwrap();
        assert!(!s.busy());
        assert!(s.owner.as_ref().unwrap().pending.is_some());
        assert!(s.owner.as_ref().unwrap().job.is_none());
    }
    #[test]
    fn sweep_resume_is_fresh_owner_same_exact_plan_and_samples() {
        let mut s = State::default();
        s.connect("http://127.0.0.1:8517", &cap(), Model::Wire)
            .unwrap();
        let j = job(&"c".repeat(12));
        s.accept(j.clone(), Model::Wire, None, false).unwrap();
        s.draft.start_ghz = "1".into();
        let (tail, body) = s
            .begin(
                "http://127.0.0.1:8517",
                &cap(),
                Model::Wire,
                "d".repeat(32),
                true,
            )
            .unwrap();
        assert_eq!(tail, format!("sweeps/{}/resume", "c".repeat(12)));
        assert_eq!(body, json!({"client_request_id":"d".repeat(32)}));
        let mut next = j.clone();
        next["run_id"] = json!("e".repeat(12));
        next["client_request_id"] = json!("d".repeat(32));
        next["resumed_from_run_id"] = j["run_id"].clone();
        let mut wrong = next.clone();
        wrong["samples"][0]["solve_elapsed_s"] = json!(2.);
        assert!(s.accept(wrong, Model::Wire, None, true).is_err());
        assert!(s.busy());
        s.accept(next, Model::Wire, None, true).unwrap();
        assert!(!s.busy());
        assert_eq!(
            s.selected().unwrap()["point_source_run_ids"],
            j["point_source_run_ids"]
        );
    }
    #[test]
    fn sweep_legacy_curve_export_does_not_adopt_missing_runtime_identity() {
        let mut s = State::default();
        let j = job(&"c".repeat(12));
        s.import_legacy(&json!({"schema":"metahz.flexible-sweeps/1","byState":{"15":j},"activeRun":"c".repeat(12)}),Model::Wire).unwrap();
        assert!(s.owner.is_none());
        assert_eq!(s.legacy_active_run.as_deref(), Some("cccccccccccc"));
        let saved = s.by_state["15"].clone();
        s.select_saved(&saved, Model::Wire).unwrap();
        assert_eq!(s.csv().unwrap().lines().count(), 4);
        assert!(s.csv().unwrap().contains("source_run_id,sample_id"));
        let mut session = Session {
            model: Model::Wire,
            ..Default::default()
        };
        session.wire.sweep = s;
        let html = render(&session, false);
        assert!(!html.contains("Sampled sweep S11 in dB"));
        assert!(html.contains("−∞ (exact zero)"));
        assert!(html.contains("missing namespace identity"));
    }
    #[test]
    #[ignore = "Explicit retained actual three-port protocol, no numerical work"]
    fn sweep_retained_actual_curve_reader() {
        let raw =
            std::fs::read_to_string(std::env::var("METACLAW_SWEEP_RETAINED").unwrap()).unwrap();
        let j: Value = serde_json::from_str(&raw).unwrap();
        admit(&j, Model::Wire).unwrap();
        let mut s = State::default();
        s.by_state.insert("15".into(), j);
        s.validate(Model::Wire).unwrap();
        assert_eq!(s.csv().unwrap().lines().count(), 4);
        let mut session = Session {
            model: Model::Wire,
            ..Default::default()
        };
        session.wire.sweep = s;
        let html = render(&session, false);
        assert!(html.contains("Sampled sweep S11 in dB"));
        assert_eq!(html.matches("<circle ").count(), 3);
    }
}
