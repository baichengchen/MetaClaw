//! Original prepared-cavity UI contract. This module owns no numerical solve.
use crate::{
    model::{Result, same_data},
    view::{escape, pretty},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const STORAGE: &str = "prepared-design-family-v1";
pub const HARMONIC: &str = "metaclaw.harp-whole-device-query/1";
pub const WINDOW: &str = "metaclaw.harp-finite-window-query/1";
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("Finite number required".into())
}
fn pair(v: &Value) -> bool {
    v.as_array()
        .is_some_and(|a| a.len() == 2 && a.iter().all(|x| number(x).is_ok()))
}
pub fn id(v: &str) -> bool {
    v.len() == 32
        && v.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn frequencies(v: &Value) -> Result<()> {
    let a = v
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 10001)
        .ok_or("Frequency roster absent or oversized")?;
    let mut p = 0.;
    for x in a {
        let n = number(x)?;
        if n <= p {
            return Err("Frequency roster must increase above zero".into());
        }
        p = n;
    }
    Ok(())
}
pub fn query(v: &Value) -> Result<()> {
    if ![HARMONIC, WINDOW].iter().any(|s| v["schema"] == *s)
        || v["family_id"]
            .as_str()
            .is_none_or(|s| s.is_empty() || s.len() > 256)
        || number(&v["width_mm"])? <= 0.
    {
        return Err("Prepared query identity or width invalid".into());
    }
    frequencies(&v["frequencies_hz"])?;
    if v["schema"] == WINDOW {
        if v["accuracy_policy"] != "validated_points"
            || v["expected_evaluations"]
                .as_u64()
                .is_none_or(|n| !(1..=1_000_000).contains(&n))
        {
            return Err("Invalid finite-window workload or policy".into());
        }
    } else if ![
        "diagnostic",
        "engineering_validated_domain",
        "certified_pointwise",
    ]
    .iter()
    .any(|s| v["accuracy_policy"] == *s)
    {
        return Err("Unsupported harmonic policy".into());
    }
    Ok(())
}
pub fn catalog(v: &Value) -> Result<()> {
    if v["schema"] != "metaclaw.harp-whole-device-families/1" {
        return Err("Prepared family catalog schema differs".into());
    }
    let families = v["families"]
        .as_array()
        .filter(|a| a.len() <= 256)
        .ok_or("Family list absent or oversized")?;
    let mut keys = BTreeSet::new();
    for f in families {
        if f["family_id"]
            .as_str()
            .is_none_or(|s| s.is_empty() || s.len() > 256)
            || !f["available"].is_boolean()
            || f.get("query_schema")
                .is_some_and(|s| s != HARMONIC && s != WINDOW)
            || !keys.insert(key(f))
        {
            return Err("Family identity absent".into());
        }
        if f["available"] == true {
            let bounds = &f["width_bounds_mm"];
            if !pair(bounds)
                || number(&bounds[0])? <= 0.
                || number(&bounds[0])? >= number(&bounds[1])?
                || f["rank"].as_u64().is_none_or(|n| n == 0)
                || f["full_dimension"]
                    .as_u64()
                    .is_none_or(|n| n < f["rank"].as_u64().unwrap_or(u64::MAX))
                || !f["geometry"].is_object()
                || !f["device"].is_string()
            {
                return Err("Prepared family numerical contract incomplete".into());
            }
            frequencies(&f["frequencies_hz"])?;
            if !f["accuracy_scope"].is_string()
                && !(f["query_schema"] == WINDOW && f["accuracy_scope"].is_object())
            {
                return Err("Prepared scope absent".into());
            }
        }
    }
    Ok(())
}
pub fn result(v: &Value, q: &Value) -> Result<()> {
    query(q)?;
    let finite = q["schema"] == WINDOW;
    if v["schema"]
        != if finite {
            "metaclaw.harp-finite-window-result/1"
        } else {
            "metaclaw.harp-whole-device-result/1"
        }
        || !same_data(&v["query"], q)
        || !same_data(&v["frequencies_hz"], &q["frequencies_hz"])
    {
        return Err("Response is detached from the exact query".into());
    }
    let modes = if finite {
        &["direct", "hybrid", "reduced", "adaptive"][..]
    } else {
        &["whole_device_rom"][..]
    };
    if !modes.iter().any(|m| v["actual_mode"] == *m) {
        return Err("Actual execution mode missing".into());
    }
    let n = q["frequencies_hz"].as_array().unwrap().len();
    for field in ["s11", "impedance_pole", "impedance_ohm"] {
        if v[field].as_array().is_none_or(|a| a.len() != n) {
            return Err("Complex spectrum incomplete".into());
        }
    }
    for i in 0..n {
        if !pair(&v["s11"][i])
            || !v["impedance_pole"][i].is_boolean()
            || if v["impedance_pole"][i] == true {
                !v["impedance_ohm"][i].is_null()
            } else {
                !pair(&v["impedance_ohm"][i])
            }
        {
            return Err("Complex value or impedance pole invalid".into());
        }
    }
    if v["evidence"]["fresh_solve_count"]
        .as_u64()
        .is_none_or(|n| n == 0)
    {
        return Err("Fresh solve counter absent".into());
    }
    if !finite {
        for key in [
            "full_grid_update_calls",
            "full_grid_field_allocations",
            "operational_reference_solves",
            "basis_reconstructions",
        ] {
            if v["evidence"][key] != 0 {
                return Err(format!("Harmonic online invariant failed: {key}"));
            }
        }
    } else {
        let device = v["actual_device"].as_str().unwrap_or("");
        if !["direct", "hybrid", "hybrid_response", "whole_device_window"]
            .iter()
            .any(|m| v["implementation_mode"] == *m)
            || !v["planning"].is_object()
            || v["precision"] != "float64/complex128"
            || !(device == "cpu"
                || device == "cuda"
                || device
                    .strip_prefix("cuda:")
                    .is_some_and(|d| !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit())))
            || v["implementation_mode"] == "whole_device_window" && device != "cpu"
        {
            return Err(
                "Finite-window implementation, planning, device or precision invalid".into(),
            );
        }
    }
    if v["rank"].as_u64().is_none_or(|n| n == 0)
        || v["full_dimension"]
            .as_u64()
            .is_none_or(|n| n < v["rank"].as_u64().unwrap_or(u64::MAX))
        || !v["actual_device"].is_string()
        || !v["geometry"].is_object()
        || !v["timings_s"].is_object()
        || !(v["accuracy_scope"].is_string() || finite && v["accuracy_scope"].is_object())
    {
        return Err("Execution metadata incomplete".into());
    }
    Ok(())
}
pub fn job(v: &Value) -> Result<()> {
    if !v["id"].as_str().is_some_and(id)
        || !v["status"].as_str().is_some_and(|s| {
            [
                "queued",
                "running",
                "cancelling",
                "succeeded",
                "failed",
                "cancelled",
                "interrupted",
            ]
            .contains(&s)
        })
    {
        return Err("Invalid prepared response owner".into());
    }
    query(&v["query"])?;
    if let Some(s) = v.get("settings") {
        settings(&v["query"], s)?;
    }
    if v["status"] == "succeeded" {
        result(&v["result"], &v["query"])?;
        if v["query"]["schema"] == WINDOW
            && v["settings"]["harp_mode"] != v["result"]["actual_mode"]
        {
            return Err("Result differs from requested mode".into());
        }
    }
    Ok(())
}
fn settings(q: &Value, v: &Value) -> Result<()> {
    if !v.is_object()
        || v.get("seconds")
            .is_some_and(|n| number(n).is_err() || n.as_f64().unwrap_or(0.) <= 0.)
        || (q["schema"] == WINDOW
            && (!v["harp_mode"]
                .as_str()
                .is_some_and(|s| ["direct", "hybrid", "reduced", "adaptive"].contains(&s))
                || v.get("reduction_implementation").is_some_and(|s| {
                    !s.as_str().is_some_and(|s| {
                        ["whole_device_window", "local_response", "auto"].contains(&s)
                    })
                })))
    {
        return Err("Prepared evaluation settings invalid".into());
    }
    Ok(())
}
fn owner_text(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 2048 && !s.chars().any(char::is_control)
}
fn namespace(v: &Value) -> Result<&str> {
    v["namespace_id"]
        .as_str()
        .filter(|s| owner_text(s) && s.len() <= 256)
        .ok_or("Prepared runtime namespace absent or invalid".into())
}
fn history(v: &[Value], ns: Option<&str>) -> Result<()> {
    if v.len() > 256 {
        return Err("Prepared history exceeds 256 records".into());
    }
    let mut ids = BTreeSet::new();
    for row in v {
        let identifier = row["id"]
            .as_str()
            .filter(|s| id(s))
            .ok_or("Invalid history owner")?;
        if !ids.insert(identifier)
            || row["created_at"]
                .as_str()
                .is_none_or(|s| !owner_text(s) || s.len() > 128)
            || !row["status"].as_str().is_some_and(|s| {
                [
                    "queued",
                    "running",
                    "cancelling",
                    "succeeded",
                    "failed",
                    "cancelled",
                    "interrupted",
                ]
                .contains(&s)
            })
        {
            return Err("Prepared history contains invalid or duplicate records".into());
        }
        query(&row["query"])?;
        if let Some(expected) = ns
            && row.get("namespace_id").is_some_and(|n| n != expected)
        {
            return Err("Saved history changed runtime namespace".into());
        }
        if row.get("result").is_some_and(|r| !r.is_null()) {
            job(row)?;
        }
    }
    Ok(())
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub id: String,
    pub base: String,
    pub namespace: String,
    pub request: Value,
    pub missing: bool,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub family_key: String,
    pub width: String,
    pub mode: String,
    pub reduction: String,
    pub policy: String,
    pub expected: String,
    pub families: Value,
    pub history: Vec<Value>,
    pub job: Option<Value>,
    pub pending: Option<Pending>,
    pub reopened: bool,
    #[serde(default)]
    pub owner_base: Option<String>,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: "metahz.prepared-family-workspace/1".into(),
            family_key: String::new(),
            width: "10".into(),
            mode: "adaptive".into(),
            reduction: "whole_device_window".into(),
            policy: "diagnostic".into(),
            expected: "5".into(),
            families: json!({"schema":"metaclaw.harp-whole-device-families/1","families":[]}),
            history: vec![],
            job: None,
            pending: None,
            reopened: false,
            owner_base: None,
        }
    }
}
pub fn key(f: &Value) -> String {
    format!(
        "{}:{}",
        f["query_schema"].as_str().unwrap_or(HARMONIC),
        f["family_id"].as_str().unwrap_or("")
    )
}
impl Session {
    pub fn locked(&self) -> bool {
        self.pending.is_some()
            || self.job.as_ref().is_some_and(|j| {
                ["queued", "running", "cancelling"]
                    .iter()
                    .any(|s| j["status"] == *s)
            })
    }
    pub fn family(&self) -> Option<&Value> {
        self.families["families"]
            .as_array()?
            .iter()
            .find(|f| key(f) == self.family_key)
    }
    pub fn admit_catalog(&mut self, v: Value) -> Result<()> {
        catalog(&v)?;
        if self.locked() && self.families["namespace_id"] != v["namespace_id"] {
            return Err("Pending family runtime namespace changed".into());
        }
        let mut next = self.clone();
        next.families = v;
        if next.family().is_none()
            && let Some(f) = next.families["families"]
                .as_array()
                .unwrap()
                .iter()
                .find(|f| f["available"] == true && f["query_schema"] == WINDOW)
                .or_else(|| {
                    next.families["families"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|f| f["available"] == true)
                })
        {
            next.family_key = key(f);
            next.width = 10f64
                .clamp(
                    number(&f["width_bounds_mm"][0])?,
                    number(&f["width_bounds_mm"][1])?,
                )
                .to_string();
        }
        *self = next;
        Ok(())
    }
    pub fn admit_catalog_for(&mut self, v: Value, base: &str) -> Result<()> {
        if !owner_text(base) {
            return Err("Prepared runtime endpoint invalid".into());
        }
        let ns = namespace(&v)?;
        let changed =
            self.owner_base.as_deref() != Some(base) || self.families["namespace_id"] != ns;
        if changed && self.locked() {
            return Err(
                "Resolve the original prepared runtime request before changing owner".into(),
            );
        }
        let mut next = self.clone();
        next.admit_catalog(v)?;
        if changed {
            next.job = None;
            next.history.clear();
            next.reopened = false;
        }
        next.owner_base = Some(base.into());
        *self = next;
        Ok(())
    }
    pub fn admit_history(&mut self, v: Value, base: &str) -> Result<()> {
        if self.owner_base.as_deref() != Some(base) || namespace(&v)? != namespace(&self.families)?
        {
            return Err("Prepared history changed runtime owner".into());
        }
        let rows = v["jobs"].as_array().ok_or("Prepared history list absent")?;
        history(rows, Some(namespace(&v)?))?;
        self.history = rows.clone();
        Ok(())
    }
    pub fn edit(&mut self, field: &str, value: String) -> Result<()> {
        if self.locked() {
            return Err("Resolve the active or uncertain evaluation before editing".into());
        }
        if value.len() > 1024 {
            return Err("Prepared input exceeds its text bound".into());
        }
        match field {
            "family" => {
                if !self.families["families"]
                    .as_array()
                    .is_some_and(|fs| fs.iter().any(|f| key(f) == value))
                {
                    return Err("Prepared family is absent from the catalog".into());
                }
                self.family_key = value;
            }
            "width" => self.width = value,
            "expected" => self.expected = value,
            "mode" if ["direct", "hybrid", "reduced", "adaptive"].contains(&value.as_str()) => {
                self.mode = value
            }
            "reduction"
                if ["whole_device_window", "local_response", "auto"].contains(&value.as_str()) =>
            {
                self.reduction = value
            }
            "policy"
                if [
                    "diagnostic",
                    "engineering_validated_domain",
                    "certified_pointwise",
                ]
                .contains(&value.as_str()) =>
            {
                self.policy = value
            }
            _ => return Err("Unknown prepared input or unsupported choice".into()),
        }
        self.job = None;
        self.reopened = false;
        Ok(())
    }
    pub fn request(&self) -> Result<Value> {
        let f = self
            .family()
            .filter(|f| f["available"] == true)
            .ok_or("Choose an available prepared family")?;
        let width = self
            .width
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or("Insert width must be finite")?;
        if width < number(&f["width_bounds_mm"][0])? || width > number(&f["width_bounds_mm"][1])? {
            return Err("Width is outside the prepared family".into());
        }
        let finite = f["query_schema"] == WINDOW;
        let mut q = json!({"schema":if finite{WINDOW}else{HARMONIC},"family_id":f["family_id"],"width_mm":width,"frequencies_hz":f["frequencies_hz"],"accuracy_policy":if finite{"validated_points"}else{&self.policy}});
        if finite {
            q["expected_evaluations"] = json!(
                self.expected
                    .parse::<u32>()
                    .map_err(|_| "Expected evaluations must be a positive integer")?
            );
        }
        query(&q)?;
        if !["direct", "hybrid", "reduced", "adaptive"].contains(&self.mode.as_str())
            || !["whole_device_window", "local_response", "auto"].contains(&self.reduction.as_str())
        {
            return Err("Mode or reduction implementation invalid".into());
        }
        Ok(
            json!({"query":q,"settings":if finite{json!({"seconds":300,"harp_mode":self.mode,"reduction_implementation":if self.mode=="reduced"{&self.reduction}else{"auto"}})}else{json!({"seconds":120})}}),
        )
    }
    pub fn admit_job(&mut self, v: Value, base: &str, reopened: bool) -> Result<()> {
        job(&v)?;
        if self.owner_base.as_deref() != Some(base) || namespace(&v)? != namespace(&self.families)?
        {
            return Err("Response changed the prepared runtime endpoint or namespace".into());
        }
        if reopened && self.locked() {
            return Err("Resolve the active or uncertain response before opening history".into());
        }
        if let Some(p) = &self.pending {
            if p.base != base
                || v["namespace_id"] != p.namespace
                || v["id"] != p.id
                || v["client_request_id"] != p.id
                || !same_data(&v["query"], &p.request["query"])
                || !same_data(&v["settings"], &p.request["settings"])
            {
                return Err("Response changed the saved request owner or input".into());
            }
        } else if !reopened
            && self
                .job
                .as_ref()
                .is_some_and(|j| j["id"] != v["id"] || j["namespace_id"] != v["namespace_id"])
        {
            return Err("Response owner changed".into());
        }
        if self.pending.is_none() && !reopened && self.job.is_none() {
            return Err("Response has no saved request or recorded owner".into());
        }
        if reopened {
            let q = &v["query"];
            self.family_key = format!(
                "{}:{}",
                q["schema"].as_str().unwrap(),
                q["family_id"].as_str().unwrap()
            );
            self.width = number(&q["width_mm"])?.to_string();
            self.policy = q["accuracy_policy"].as_str().unwrap().into();
            if q["schema"] == WINDOW {
                self.expected = q["expected_evaluations"].to_string();
                self.mode = v["settings"]["harp_mode"]
                    .as_str()
                    .unwrap_or("reduced")
                    .into();
                self.reduction = v["settings"]["reduction_implementation"]
                    .as_str()
                    .unwrap_or("whole_device_window")
                    .into();
            }
        }
        self.pending = None;
        self.job = Some(v);
        self.reopened = reopened;
        Ok(())
    }
    pub fn restore(raw: &str) -> Result<Self> {
        if raw.len() > 16 << 20 {
            return Err("Prepared workspace exceeds16MiB".into());
        }
        let s: Self = serde_json::from_str(raw).map_err(|_| "Prepared workspace malformed")?;
        if s.schema != "metahz.prepared-family-workspace/1" {
            return Err("Prepared workspace schema differs".into());
        }
        catalog(&s.families)?;
        if [&s.family_key, &s.width, &s.expected]
            .iter()
            .any(|v| v.len() > 1024)
            || !["direct", "hybrid", "reduced", "adaptive"].contains(&s.mode.as_str())
            || !["whole_device_window", "local_response", "auto"].contains(&s.reduction.as_str())
            || ![
                "diagnostic",
                "engineering_validated_domain",
                "certified_pointwise",
                "validated_points",
            ]
            .contains(&s.policy.as_str())
        {
            return Err(
                "Saved prepared inputs contain unsupported choices or oversized drafts".into(),
            );
        }
        if let Some(base) = &s.owner_base {
            if !owner_text(base) {
                return Err("Saved runtime endpoint invalid".into());
            }
            namespace(&s.families)?;
        }
        history(&s.history, s.families["namespace_id"].as_str())?;
        if let Some(v) = &s.job {
            job(v)?;
            if s.owner_base.is_some() && namespace(v)? != namespace(&s.families)? {
                return Err("Saved response runtime namespace differs".into());
            }
            if s.family_key
                != format!(
                    "{}:{}",
                    v["query"]["schema"].as_str().unwrap(),
                    v["query"]["family_id"].as_str().unwrap()
                )
                || s.width.parse::<f64>().ok() != v["query"]["width_mm"].as_f64()
                || v["query"]["schema"] == WINDOW
                    && s.mode != v["settings"]["harp_mode"].as_str().unwrap_or("")
            {
                return Err("Saved response is detached from the selected inputs".into());
            }
        }
        if let Some(p) = &s.pending {
            if !id(&p.id)
                || !owner_text(&p.base)
                || !owner_text(&p.namespace)
                || s.owner_base.as_deref() != Some(p.base.as_str())
                || s.families["namespace_id"] != p.namespace
                || s.job.is_some()
                || p.request["client_request_id"] != p.id
                || p.request.as_object().is_none_or(|o| {
                    o.len() != 3 || !o.contains_key("query") || !o.contains_key("settings")
                })
            {
                return Err("Pending request owner absent".into());
            }
            query(&p.request["query"])?;
            settings(&p.request["query"], &p.request["settings"])?;
            let current = s.request()?;
            if !same_data(&current["query"], &p.request["query"])
                || !same_data(&current["settings"], &p.request["settings"])
            {
                return Err("Saved pending input differs from the retained draft".into());
            }
        }
        if s.locked() && s.owner_base.is_none() {
            return Err("Active response has no saved runtime endpoint".into());
        }
        Ok(s)
    }
    pub fn persist(&self) -> Result<String> {
        let raw = serde_json::to_string(self).map_err(|e| e.to_string())?;
        Self::restore(&raw)?;
        Ok(raw)
    }
}
fn select(name: &str, label: &str, value: &str, options: &[(&str, &str)], off: bool) -> String {
    let mut h = format!(
        "<label>{}<select data-family-input=\"{name}\" {}>",
        escape(label),
        if off { "disabled" } else { "" }
    );
    for (v, l) in options {
        h.push_str(&format!(
            "<option value=\"{}\" {}>{}</option>",
            escape(v),
            if value == *v { "selected" } else { "" },
            escape(l)
        ))
    }
    h + "</select></label>"
}
pub fn render(s: &Session, disabled: bool, message: &str, error: bool) -> String {
    let off = disabled || s.locked();
    let attr = if off { "disabled" } else { "" };
    let mut h = format!(
        "<main class=\"prepared-family\"><h1>HARP · Prepared design family</h1><p>Closed dielectric-loaded cavity. Its prepared family fixes the grid, PEC walls, finite50Ω terminal and material law. Each accepted query executes a fresh response. No full fields are reconstructed for spectrum queries.</p><p role=\"status\" class=\"notice {}\">{}</p><button data-action=\"family-load\" {}>Load configured families</button><button data-action=\"family-history\" {}>Show saved responses</button>",
        if error { "error" } else { "" },
        escape(message),
        if disabled { "disabled" } else { "" },
        if disabled { "disabled" } else { "" }
    );
    let fs = s.families["families"].as_array().unwrap();
    let opts = fs
        .iter()
        .map(|f| {
            (
                key(f),
                format!(
                    "{}{}",
                    f["family_id"].as_str().unwrap_or(""),
                    if f["available"] == true {
                        ""
                    } else {
                        " · unavailable"
                    }
                ),
            )
        })
        .collect::<Vec<_>>();
    h.push_str(&select(
        "family",
        "Prepared family",
        &s.family_key,
        &opts
            .iter()
            .map(|(v, l)| (v.as_str(), l.as_str()))
            .collect::<Vec<_>>(),
        off,
    ));
    h.push_str(&format!(
        "<label>Insert width (mm)<input data-family-input=\"width\" value=\"{}\" {attr}></label>",
        escape(&s.width)
    ));
    if let Some(f) = s.family() {
        h.push_str(&format!(
            "<p>{}–{}mm · {} frequencies · rank{} of{} · {}</p><p>Prepared accuracy scope: {}</p>",
            f["width_bounds_mm"][0],
            f["width_bounds_mm"][1],
            f["frequencies_hz"].as_array().map_or(0, Vec::len),
            f["rank"],
            f["full_dimension"],
            escape(f["device"].as_str().unwrap_or("unavailable")),
            escape(&pretty(&f["accuracy_scope"]))
        ));
        if f["query_schema"] == WINDOW {
            h.push_str(&select(
                "mode",
                "HARP mode",
                &s.mode,
                &[
                    ("direct", "Direct"),
                    ("hybrid", "Hybrid"),
                    ("reduced", "Reduced"),
                    ("adaptive", "Adaptive"),
                ],
                off,
            ));
            if s.mode == "reduced" {
                h.push_str(&select(
                    "reduction",
                    "Reduced implementation",
                    &s.reduction,
                    &[
                        ("whole_device_window", "Whole device · CPU"),
                        (
                            "local_response",
                            "Local response · configured native device",
                        ),
                    ],
                    off,
                ));
            }
            h.push_str(&format!("<label>Expected evaluations at this width<input data-family-input=\"expected\" value=\"{}\" {attr}></label><p>Adaptive selects among admitted implementations for the exact width/workload and charges planning to setup. Qualified widths: {}mm. This does not establish continuum convergence.</p>",escape(&s.expected),escape(&pretty(&f["qualified_widths_mm"]))));
        } else {
            h.push_str(&select(
                "policy",
                "Accuracy policy",
                &s.policy,
                &[
                    ("diagnostic", "Diagnostic · unqualified"),
                    (
                        "engineering_validated_domain",
                        "Validated engineering domain",
                    ),
                    ("certified_pointwise", "Certified pointwise"),
                ],
                off,
            ));
        }
        if let Ok(width) = s.width.parse::<f64>()
            && width.is_finite()
            && width > 0.
        {
            h.push_str(&geometry(&f["geometry"], width));
        }
        h.push_str(&format!("<details><summary>Exact family, geometry, source and window</summary><pre>{}</pre></details>",escape(&pretty(f))));
    } else {
        h.push_str("<p>No configured family selected. Load families from the paired runtime; configuration alone does not qualify a model.</p>");
    }
    h.push_str(&format!(
        "<button data-action=\"family-start\" {}>Evaluate new response</button>",
        if off || s.request().is_err() || s.families["request_identity"] != "client_request_id/1" {
            "disabled"
        } else {
            ""
        }
    ));
    if let Some(p) = &s.pending {
        h.push_str(&format!("<p>Saved pending request{}. Recovery reads its exact owner and never submits again.</p><button data-action=\"family-recover\" {}>Recover pending request</button>",escape(&p.id),if disabled{"disabled"}else{""}));
        if p.missing {
            h.push_str(
                "<button data-action=\"family-clear\">Clear confirmed unsubmitted request</button>",
            );
        }
    }
    if let Some(j) = &s.job {
        h.push_str(&format!("<p>Recorded job{} · {}</p><button data-action=\"family-refresh\" {}>Refresh recorded response</button>",escape(j["id"].as_str().unwrap()),escape(j["status"].as_str().unwrap()),if disabled{"disabled"}else{""}));
        if s.locked() && s.pending.is_none() {
            h.push_str(&format!(
                "<button data-action=\"family-cancel\" {}>Cancel evaluation</button>",
                if disabled { "disabled" } else { "" }
            ));
        }
    }
    h.push_str("<section id=\"prepared-family-result\">");
    if let Some(j) = &s.job
        && j["status"] == "succeeded"
    {
        let r = &j["result"];
        h.push_str(&format!("<div data-family-recorded-geometry data-family-job=\"{}\"><h3>Recorded response geometry</h3>{}</div>",escape(j["id"].as_str().unwrap()),geometry(&r["geometry"],r["query"]["width_mm"].as_f64().unwrap())));
        h.push_str(&format!(
            "<h2>{}</h2><p>{} → {} · {} · preparation{}s · evaluation{}s · fresh counter{}</p>",
            if s.reopened {
                "Reopened recorded complex response"
            } else {
                "Fresh complex response"
            },
            escape(r["actual_mode"].as_str().unwrap_or("")),
            escape(r["implementation_mode"].as_str().unwrap_or("harmonic")),
            escape(r["actual_device"].as_str().unwrap_or("")),
            r["preparation_wall_s"],
            r["evaluation_wall_s"],
            r["evidence"]["fresh_solve_count"]
        ));
        h.push_str(&chart(r, "s11", "Complex S11"));
        h.push_str(&chart(
            r,
            "impedance_ohm",
            "Impedance (Ω); explicit poles omitted",
        ));
        h.push_str(&format!("<details><summary>Exact response, independent scope and execution evidence</summary><pre>{}</pre></details>",escape(&pretty(r))));
    }
    h.push_str("</section><h2>Saved responses</h2>");
    for j in &s.history {
        h.push_str(&format!("<button data-action=\"family-open\" data-family-job=\"{}\" {attr}>{} · {}mm · {}</button>",escape(j["id"].as_str().unwrap_or("")),escape(j["query"]["family_id"].as_str().unwrap_or("")),j["query"]["width_mm"],escape(j["status"].as_str().unwrap_or(""))));
    }
    h + "</main>"
}
fn chart(r: &Value, key: &str, label: &str) -> String {
    let fs = r["frequencies_hz"].as_array().unwrap();
    let ys = r[key].as_array().unwrap();
    let values = ys
        .iter()
        .filter_map(Value::as_array)
        .flat_map(|a| a.iter().filter_map(Value::as_f64))
        .collect::<Vec<_>>();
    if values.is_empty() {
        return format!("<p>{}: no finite samples.</p>", escape(label));
    }
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let xlo = fs[0].as_f64().unwrap();
    let dx = (fs.last().unwrap().as_f64().unwrap() - xlo).max(1.);
    let dy = (hi - lo).max(1e-12);
    let mut h = format!(
        "<svg viewBox=\"0 0 720 260\" role=\"img\" aria-label=\"{}\"><text x=\"35\" y=\"20\">{}</text><text x=\"35\" y=\"250\">{}–{} GHz; real blue, imaginary orange</text>",
        escape(label),
        escape(label),
        xlo / 1e9,
        fs.last().unwrap().as_f64().unwrap() / 1e9
    );
    for c in 0..2 {
        let mut segment = String::new();
        for (f, row) in fs.iter().zip(ys.iter()) {
            if let Some(y) = row[c].as_f64() {
                segment.push_str(&format!(
                    "{:.3},{:.3} ",
                    35. + 650. * (f.as_f64().unwrap() - xlo) / dx,
                    225. - 190. * (y - lo) / dy
                ));
            } else if !segment.is_empty() {
                h.push_str(&format!(
                    "<polyline fill=\"none\" stroke=\"{}\" points=\"{segment}\"/>",
                    if c == 0 { "#277aab" } else { "#c97526" }
                ));
                segment.clear();
            }
        }
        if !segment.is_empty() {
            h.push_str(&format!(
                "<polyline fill=\"none\" stroke=\"{}\" points=\"{segment}\"/>",
                if c == 0 { "#277aab" } else { "#c97526" }
            ));
        }
    }
    h + "</svg>"
}
fn geometry(g: &Value, width: f64) -> String {
    fn vec3(v: &Value) -> Option<[f64; 3]> {
        let a = v.as_array()?;
        if a.len() != 3 {
            return None;
        }
        Some([
            number(&a[0]).ok()?,
            number(&a[1]).ok()?,
            number(&a[2]).ok()?,
        ])
    }
    let (Some(size), Some(origin), Some(insert), Some(center)) = (
        vec3(&g["cavity_size_mm"]),
        vec3(&g["cavity_origin_mm"]),
        vec3(&g["insert_size_mm"]),
        vec3(&g["insert_center_mm"]),
    ) else {
        return "<p>Exact geometry is retained below; this geometry schema has no preview.</p>"
            .into();
    };
    let project = |p: [f64; 3]| {
        format!(
            "{},{}",
            100. + (p[0] - origin[0] - (p[1] - origin[1]) * 0.5) * 7.,
            250. - (p[2] - origin[2] + (p[1] - origin[1]) * 0.4) * 7.
        )
    };
    let corners = |lo: [f64; 3], hi: [f64; 3]| {
        [
            [lo[0], lo[1], lo[2]],
            [hi[0], lo[1], lo[2]],
            [hi[0], hi[1], lo[2]],
            [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]],
            [hi[0], lo[1], hi[2]],
            [hi[0], hi[1], hi[2]],
            [lo[0], hi[1], hi[2]],
        ]
    };
    let shell = corners(origin, std::array::from_fn(|i| origin[i] + size[i]));
    let d = [width, insert[1], insert[2]];
    let block = corners(
        std::array::from_fn(|i| center[i] - d[i] / 2.),
        std::array::from_fn(|i| center[i] + d[i] / 2.),
    );
    let mut h="<svg viewBox=\"-20 0 520 310\" role=\"img\" aria-label=\"Prepared PEC cavity and current dielectric insert input geometry\">".to_owned();
    for [a, b] in [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ] {
        h.push_str(&format!(
            "<polyline fill=\"none\" stroke=\"#64748b\" points=\"{} {}\"/>",
            project(shell[a]),
            project(shell[b])
        ))
    }
    for face in [[0, 1, 5, 4], [1, 2, 6, 5], [4, 5, 6, 7]] {
        h.push_str(&format!(
            "<polygon fill=\"#52a7bf\" fill-opacity=\".45\" stroke=\"#24637a\" points=\"{}\"/>",
            face.iter()
                .map(|i| project(block[*i]))
                .collect::<Vec<_>>()
                .join(" ")
        ))
    }
    if let Some(a) = g["port_path_mm"].as_array()
        && a.len() == 2
        && let (Some(a), Some(b)) = (vec3(&a[0]), vec3(&a[1]))
    {
        h.push_str(&format!("<polyline fill=\"none\" stroke=\"#cf5349\" stroke-width=\"4\" points=\"{} {}\"><title>Actual finite terminal voltage path</title></polyline>",project(a),project(b)))
    }
    h + "</svg>"
}
