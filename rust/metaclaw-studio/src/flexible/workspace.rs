use super::*;
use std::collections::BTreeSet;
pub fn progress(v: &Value, state: &Value) -> Result<()> {
    if v.is_null() {
        return Ok(());
    }
    let phases = [
        "geometry",
        "assembly",
        "compressed_assembly",
        "preconditioner",
        "linear_solve",
        "true_residual",
        "fields_and_radiation",
        "completed",
    ];
    require(
        integer(state, 30).is_ok()
            && v["state_index"] == *state
            && phases.contains(&v["phase"].as_str().unwrap_or(""))
            && number(&v["elapsed_s"])? >= 0.,
        "Invalid solver progress state or duration",
    )?;
    let allowed = [
        "state_index",
        "phase",
        "elapsed_s",
        "region",
        "region_elapsed_s",
        "completed_test_triangles",
        "total_test_triangles",
        "completed_row_groups",
        "total_row_groups",
        "operator_storage_bytes",
        "unknowns",
        "observation_count",
        "true_scaled_relative_residual",
        "completed_iterations",
        "maximum_iterations",
        "preconditioned_relative_residual",
    ];
    require(
        v.as_object()
            .is_some_and(|m| m.keys().all(|k| allowed.contains(&k.as_str()))),
        "Unknown solver progress detail",
    )?;
    if let Some(r) = v.get("region") {
        require(
            ["assembly", "true_residual"].contains(&v["phase"].as_str().unwrap_or(""))
                && ["exterior", "interior"].contains(&r.as_str().unwrap_or("")),
            "Invalid solver progress region",
        )?;
    }
    for (done, total, phase) in [
        (
            "completed_test_triangles",
            "total_test_triangles",
            "assembly",
        ),
        (
            "completed_row_groups",
            "total_row_groups",
            "compressed_assembly",
        ),
        ("completed_iterations", "maximum_iterations", "linear_solve"),
    ] {
        if v.get(done).is_some() || v.get(total).is_some() {
            let limit = if phase == "linear_solve" {
                100000
            } else {
                2000000
            };
            let n = integer(&v[total], limit)?;
            require(
                n > 0
                    && integer(&v[done], limit)? <= n
                    && (v["phase"] == phase
                        || phase == "assembly" && v["phase"] == "true_residual"),
                "Invalid solver progress count",
            )?;
        }
    }
    for k in ["unknowns", "observation_count", "operator_storage_bytes"] {
        if let Some(n) = v.get(k) {
            require(
                n.as_u64().is_some_and(|n| n <= 9_007_199_254_740_991),
                "Invalid solver progress integer",
            )?;
        }
    }
    if v["phase"] == "preconditioner" {
        require(
            v["unknowns"].as_u64().is_some_and(|n| n > 0),
            "Missing positive current count",
        )?;
    }
    for k in [
        "region_elapsed_s",
        "true_scaled_relative_residual",
        "preconditioned_relative_residual",
    ] {
        if let Some(n) = v.get(k) {
            require(
                number(n)? >= 0.
                    && (k != "preconditioned_relative_residual" || v["phase"] == "linear_solve"),
                "Invalid solver progress residual or duration",
            )?;
        }
    }
    Ok(())
}
pub fn job(j: &Value, model: Model) -> Result<()> {
    require(
        validate_project(&j["project"])? == model
            && hex(&j["run_id"], 12)
            && ["queued", "running", "success", "error", "cancelled"]
                .contains(&j["status"].as_str().unwrap_or("")),
        "Invalid Flexible job owner",
    )?;
    let states = j["completed_states"]
        .as_array()
        .filter(|a| a.len() <= 31)
        .ok_or("Completed states missing")?;
    let unique = states
        .iter()
        .map(|v| integer(v, 30))
        .collect::<Result<BTreeSet<_>>>()?;
    require(unique.len() == states.len(), "Duplicate solved state")?;
    require(
        ["flat", "bends"].contains(&j["operation"].as_str().unwrap_or(""))
            && j["phase"].is_string()
            && j["qualified"].is_boolean()
            && (j["current_state"].is_null() || integer(&j["current_state"], 30).is_ok()),
        "Invalid Flexible operation or state",
    )?;
    if let Some(v) = j.get("worker_active") {
        require(v.is_boolean(), "Invalid worker activity")?;
    }
    for key in ["field_scale_v_per_m", "field_scale_a_per_m"] {
        if j[key].is_null() {
            require(states.is_empty(), "Solved sequence scale missing")?;
        } else {
            let n = number(&j[key])?;
            require(
                n >= 0. && (states.is_empty() || n > 0.),
                "Invalid saved field scale",
            )?;
        }
    }
    require(
        j["operation"] != "flat" || unique.iter().all(|n| *n == 15),
        "Flat operation includes a bend",
    )?;
    require(
        j["phase"] != "complete" || states.len() == if j["operation"] == "flat" { 1 } else { 31 },
        "Completed operation missing states",
    )?;
    progress(&j["solver_progress"], &j["current_state"])
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Work {
    pub display: Display,
    pub saved: Option<Value>,
    #[serde(default)]
    pub native: Option<native::Owner>,
    #[serde(default)]
    pub sweep: sweep::State,
    #[serde(skip)]
    pub current_scales: [f64; 3],
}
impl Default for Work {
    fn default() -> Self {
        Self {
            display: Display::default(),
            saved: None,
            native: None,
            sweep: Default::default(),
            current_scales: [0.; 3],
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub model: Model,
    pub solver: String,
    pub pane: String,
    pub printed: Work,
    pub wire: Work,
    pub x_index: usize,
    pub z_index: usize,
    #[serde(skip)]
    pub decoded: Option<std::sync::Arc<frame::Decoded>>,
    #[serde(default)]
    pub harp: Option<crate::model::Workspace>,
    #[serde(default)]
    pub harp_base: Option<String>,
    #[serde(skip)]
    pub harp_readiness: Option<(String, Value, Value)>,
    #[serde(skip)]
    pub native_catalog: Option<(String, Value)>,
    #[serde(skip)]
    pub native_history: Vec<Value>,
    #[serde(skip)]
    pub play_mode: String,
    #[serde(skip)]
    pub play_epoch: u64,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: "metahz.flexible-workspace/1".into(),
            model: Model::Printed,
            solver: "harp_v1".into(),
            pane: "model".into(),
            printed: Work::default(),
            wire: Work::default(),
            x_index: 64,
            z_index: 64,
            decoded: None,
            harp: None,
            harp_base: None,
            harp_readiness: None,
            native_catalog: None,
            native_history: Vec::new(),
            play_mode: String::new(),
            play_epoch: 0,
        }
    }
}
impl Session {
    pub fn native_busy(&self) -> bool {
        [&self.printed, &self.wire]
            .iter()
            .any(|w| w.native.as_ref().is_some_and(native::Owner::busy) || w.sweep.busy())
    }
    pub fn work(&self) -> &Work {
        if self.model == Model::Printed {
            &self.printed
        } else {
            &self.wire
        }
    }
    pub fn work_mut(&mut self) -> &mut Work {
        if self.model == Model::Printed {
            &mut self.printed
        } else {
            &mut self.wire
        }
    }
    pub fn state(&self) -> usize {
        playback()[self.work().display.position]
    }
    pub fn frame(&self) -> Option<&Value> {
        self.work()
            .saved
            .as_ref()?
            .get("frames")?
            .as_array()?
            .iter()
            .find(|f| f["state_index"] == self.state())
    }
    pub fn open(&mut self, v: Value) -> Result<()> {
        let model = validate_project(&v["project"])?;
        require(
            model == self.model,
            "Choose the saved physical model before opening this project",
        )?;
        let scales = admit_document(&v)?;
        let mut display: Display = if v.get("display").is_some() {
            serde_json::from_value(v["display"].clone()).map_err(|e| format!("Display: {e}"))?
        } else {
            Display::default()
        };
        display.validate(model)?;
        let states = v["job"]["completed_states"]
            .as_array()
            .ok_or("Completed states missing")?;
        if !states.contains(&json!(playback()[display.position])) {
            display.position = playback()
                .iter()
                .position(|s| states.contains(&json!(s)))
                .ok_or("Saved states missing")?;
        }
        self.work_mut().saved = Some(v);
        self.work_mut().display = display;
        self.work_mut().current_scales = scales;
        self.refresh()
    }
    pub fn refresh(&mut self) -> Result<()> {
        self.decoded = self
            .frame()
            .map(|f| {
                frame::admit(f, &project(self.model), self.state(), None).map(std::sync::Arc::new)
            })
            .transpose()?;
        Ok(())
    }
    /// Small display state; recorded arrays are persisted independently per model.
    pub fn metadata(&self) -> Result<String> {
        serde_json::to_string(&json!({"schema":self.schema,"model":self.model,"solver":self.solver,"pane":self.pane,"printed":{"display":self.printed.display,"saved":null,"native":self.printed.native,"sweep":self.printed.sweep},"wire":{"display":self.wire.display,"saved":null,"native":self.wire.native,"sweep":self.wire.sweep},"x_index":self.x_index,"z_index":self.z_index,"harp":self.harp,"harp_base":self.harp_base})).map_err(|e|e.to_string())
    }
    pub fn export(&self) -> Result<Value> {
        let mut v = self
            .work()
            .saved
            .clone()
            .ok_or("No retained native sequence to export")?;
        v["display"] = serde_json::to_value(&self.work().display).map_err(|e| e.to_string())?;
        Ok(v)
    }
    pub fn persist(&self) -> Result<String> {
        let raw = serde_json::to_string(self).map_err(|e| e.to_string())?;
        require(
            raw.len() <= 2 * MAX_DOCUMENT,
            "Combined Flexible workspace exceeds 256 MiB",
        )?;
        Ok(raw)
    }
    pub fn restore(raw: &str) -> Result<Self> {
        require(
            raw.len() <= 2 * MAX_DOCUMENT,
            "Saved Flexible workspace exceeds 256 MiB",
        )?;
        let mut s: Self = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if let Some(w) = &s.harp {
            harp::validate(w)?;
            require(
                s.harp_base.as_ref().is_some_and(|v| {
                    v.len() <= 2048 && (v.starts_with("http://") || v.starts_with("https://"))
                }),
                "Saved HARP runtime owner missing",
            )?;
        }
        require(
            s.schema == "metahz.flexible-workspace/1"
                && ["harp_v1", "native"].contains(&s.solver.as_str())
                && ["model", "simulation"].contains(&s.pane.as_str())
                && s.x_index < 129
                && s.z_index < 129,
            "Invalid Flexible workspace selections",
        )?;
        for (m, w) in [(Model::Printed, &mut s.printed), (Model::Wire, &mut s.wire)] {
            w.display.validate(m)?;
            w.sweep.validate(m)?;
            if let Some(owner) = &w.native {
                owner.validate(m)?;
            }
            if let Some(v) = &w.saved {
                require(
                    validate_project(&v["project"])? == m,
                    "Saved physical model replaced",
                )?;
                w.current_scales = admit_document(v)?;
            }
        }
        s.refresh()?;
        Ok(s)
    }
}
pub fn validate_document(v: &Value) -> Result<()> {
    admit_document(v).map(|_| ())
}
fn admit_document(v: &Value) -> Result<[f64; 3]> {
    require(
        serde_json::to_vec(v).map_err(|e| e.to_string())?.len() <= MAX_DOCUMENT,
        "Saved sequence exceeds 128 MiB",
    )?;
    require(
        v["schema"] == "metaclaw.flexible-project-file/1" && v["playback"] == json!(playback()),
        "Unsupported saved Flexible sequence",
    )?;
    let model = validate_project(&v["project"])?;
    let j = &v["job"];
    job(j, model)?;
    let frames = v["frames"]
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= 31)
        .ok_or("Saved sequence missing frames")?;
    require(
        same_data(&j["project"], &v["project"])
            && frames.len()
                == j["completed_states"]
                    .as_array()
                    .ok_or("Solved states missing")?
                    .len(),
        "Saved job and field bundles disagree",
    )?;
    let mut states = BTreeSet::new();
    let mut solutions = BTreeSet::new();
    let mut e = 0.0_f64;
    let mut h = 0.0_f64;
    let mut qualified = true;
    let mut scales = [0.0_f64; 3];
    for f in frames {
        let state = integer(&f["state_index"], 30)?;
        let decoded = frame::admit(f, &v["project"], state, j["run_id"].as_str())?;
        require(
            states.insert(state)
                && solutions.insert(f["solution_id"].as_str().ok_or("Solution missing")?)
                && j["completed_states"]
                    .as_array()
                    .is_some_and(|a| a.contains(&json!(state))),
            "Saved sequence has duplicate or inconsistent lineage",
        )?;
        e = e.max(number(&f["field_scale_v_per_m"])?);
        h = h.max(number(&f["field_scale_a_per_m"])?);
        qualified &= f["status"] == "qualified";
        for (i, layer) in ["conductor", "electric", "magnetic"].iter().enumerate() {
            if model == Model::Wire && i > 0 {
                continue;
            }
            for n in samples::currents(f, &decoded, layer)?.magnitudes(0., false) {
                scales[i] = scales[i].max(n);
            }
        }
    }
    require(
        close(number(&j["field_scale_v_per_m"])?, e)
            && close(number(&j["field_scale_a_per_m"])?, h)
            && j["qualified"] == qualified,
        "Sequence field scales or qualification differ from frames",
    )?;
    Ok(scales)
}
