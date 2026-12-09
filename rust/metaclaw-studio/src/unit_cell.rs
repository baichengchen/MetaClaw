//! MetaHz Unit Cell Designer: the original `/3d` Metasurface unit-cell and retained-run panels
//! (`python/simulation/templates/3d.html:259-308`, `static/native-design-workflow.js`,
//! `static/unit-cell-campaign.js`). Geometry follows the original builder arithmetic; RF values
//! are admitted only from verified native receipts. Nothing here launches a solver, a model or
//! a Python runtime. A native request is saved with its exact body and runtime owner before its
//! only POST, and every unresolved outcome keeps new numerical dispatch blocked.
pub mod design;
pub mod kinds;
pub mod remote;
pub mod view;
use crate::model::{Result, same_data};
use remote::{Run, RunState};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const PRODUCT: &str = "MetaHz Unit Cell Designer";
/// IndexedDB key for `browser_storage::read_for` and `write_for`.
pub const STORAGE_KEY: &str = "metahz-unit-cell";
pub const SCHEMA: &str = "metahz.unit-cell-session/2";
const SCHEMA_V1: &str = "metahz.unit-cell-session/1";
const SESSION_BYTES: usize = 32 * 1024 * 1024;
const SESSION_NODES: usize = 4_000_000;
pub const TABS: [&str; 2] = ["unit_cell", "campaign"];
pub const STATUS_INITIAL: &str =
    "Build to review exact millimetre dimensions and solver compatibility.";
pub const STATUS_BUILDING: &str = "Building exact canonical geometry…";
/// Verbatim original text (native-design-workflow.js:72), including its missing space.
pub const STATUS_POLL_LIMIT: &str =
    "Stopped polling after75 minutes; the native job is not automatically cancelled.";
pub const STATUS_TRACED: &str = "Native S11 sweep retained. Adaptive convergence and scientific validation are separate evidence checks.";
pub const STALE_TRACE: &str =
    "Native result belongs to an earlier geometry; the completed job remains retained.";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Status {
    pub text: String,
    /// `role="alert"` (build failures) instead of `role="status"`.
    pub alert: bool,
}
fn alert(text: &str) -> Status {
    Status {
        text: text.into(),
        alert: true,
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub schema: String,
    pub tab: String,
    /// `hollow_cube_unit_cell` (the UC-001 route) or a structural v2 kind from [`kinds`].
    pub editor: String,
    pub inputs: design::Inputs,
    #[serde(default)]
    pub drafts: kinds::Drafts,
    /// Inputs flagged `aria-invalid` until their next edit.
    #[serde(default)]
    pub invalid: BTreeSet<String>,
    pub generation: u64,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prepared: Option<remote::Prepared>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<Run>,
    #[serde(default)]
    pub campaign: remote::Campaign,
}
impl Default for Session {
    fn default() -> Self {
        Self {
            schema: SCHEMA.into(),
            tab: "unit_cell".into(),
            editor: design::KIND.into(),
            inputs: design::Inputs::default(),
            drafts: kinds::Drafts::default(),
            invalid: BTreeSet::new(),
            generation: 0,
            status: Status {
                text: STATUS_INITIAL.into(),
                alert: false,
            },
            prepared: None,
            run: None,
            campaign: remote::Campaign::default(),
        }
    }
}
impl Session {
    /// The saved native request that blocks new numerical dispatch, if any.
    pub fn lock(&self) -> Option<&Run> {
        self.run.as_ref().filter(|r| r.locks())
    }
    pub fn numerical_block(&self) -> Option<String> {
        let r = self.lock()?;
        let (id, owner) = (&r.client_request_id, &r.owner);
        let job = r.job_id.as_deref().unwrap_or("not bound");
        Some(match r.state {
            RunState::Submitting => format!(
                "Native request {id} is being submitted once to {owner}; its outcome must be read before anything else is sent."
            ),
            RunState::Unknown => format!(
                "Native request {id} on {owner} has an unknown outcome{}. Recover it from that exact runtime; nothing new is sent until it is reconciled.",
                r.note
                    .as_deref()
                    .map(|n| format!(" ({n})"))
                    .unwrap_or_default()
            ),
            RunState::Absent => format!(
                "Native request {id} is reported absent by {owner}. Retry sends the identical saved request with the same id; nothing else is sent."
            ),
            RunState::Accepted => format!(
                "HFSS job {job} (request {id}) on {owner} is not terminal. Refresh or cancel it on that exact runtime before another native run."
            ),
            RunState::Terminal | RunState::Refused => return None,
        })
    }
    /// The original panel disables Build while its native run is pending.
    pub fn build_block(&self) -> Option<String> {
        if self.editor != design::KIND {
            return Some(
                "Only the hollow-cube unit cell (UC-001) has the original no-launch build route."
                    .into(),
            );
        }
        self.numerical_block()
    }
    /// The exact reason Run is unavailable, or `None` when it may be sent.
    pub fn run_block(&self) -> Option<String> {
        if self.editor != design::KIND {
            return Some(format!(
                "No route registers the v2 canonical builders; native registration {}.",
                kinds::NATIVE_REGISTRATION
            ));
        }
        if let Some(block) = self.numerical_block() {
            return Some(block);
        }
        match &self.prepared {
            None => Some("Build the current inputs first; Run sends only the prepared canonical native request.".into()),
            Some(p) if !p.compatible() => Some("The HFSS adapter assessed the prepared SimIR as incompatible (compatibility.compatible = false); the original panel keeps Run disabled.".into()),
            Some(_) => None,
        }
    }
    /// `invalidate()` (native-design-workflow.js:37): an input or geometry change discards the
    /// prepared request and a finished result; an unresolved native request is never dropped.
    pub fn invalidate(&mut self) {
        self.prepared = None;
        self.generation += 1;
        if self.run.as_ref().is_some_and(|r| !r.locks()) {
            self.run = None;
        }
    }
    /// One `input`/`change` event on a `data-unit-property` control.
    pub fn edit(&mut self, property: &str, raw: &str) -> Result<()> {
        match property {
            "editor" => return self.select_editor(raw),
            "campaign_run" => {
                if !self.campaign.runs.iter().any(|r| r["run_id"] == raw) {
                    return Err("Unknown retained unit-cell run".into());
                }
                self.campaign.selected = raw.into();
                return Ok(());
            }
            "campaign_floor" => {
                if raw.len() > 256 {
                    return Err("R2 floor text is too long".into());
                }
                self.campaign.floor = raw.into();
                return Ok(());
            }
            _ => {}
        }
        if self.editor == design::KIND {
            self.inputs.set(property, raw)?;
            self.invalid.remove(property);
            self.invalidate();
        } else {
            let editor = self.editor.clone();
            self.drafts.set(&editor, property, raw)?;
        }
        Ok(())
    }
    pub fn select_editor(&mut self, id: &str) -> Result<()> {
        if id != design::KIND && kinds::kind(id).is_none() {
            return Err("Unknown canonical unit-cell kind".into());
        }
        self.editor = id.into();
        Ok(())
    }
    /// Local `data-action`s. Build, Run and runtime reads are browser effects.
    pub fn act(&mut self, action: &str, value: &str) -> Result<()> {
        match action {
            "unit-cell-tab" => {
                if !TABS.contains(&value) {
                    return Err("Unknown unit-cell workspace section".into());
                }
                self.tab = value.into();
            }
            "unit-cell-editor" => self.select_editor(value)?,
            "unit-cell-example" => self.example()?,
            // `metaclaw:geometry-changed` (native-design-workflow.js:39).
            "unit-cell-geometry-changed" => self.invalidate(),
            "unit-cell-kind-reset" | "unit-cell-kind-fixture" => {
                let editor = self.editor.clone();
                if kinds::kind(&editor).is_none() {
                    return Err("Select a v2 canonical kind first".into());
                }
                if action == "unit-cell-kind-reset" {
                    self.drafts.reset(&editor)?;
                } else {
                    self.drafts.load_fixture(&editor)?;
                }
            }
            _ => return Err("Unknown unit-cell action".into()),
        }
        Ok(())
    }
    /// `useExample` (3d.html:1133-1143) sets seven inputs; the browser then performs Build.
    pub fn example(&mut self) -> Result<()> {
        self.editor = design::KIND.into();
        self.tab = "unit_cell".into();
        for (key, value) in design::EXAMPLE_VALUES {
            self.edit(key, value)?;
        }
        Ok(())
    }
    /// The Build click. Returns the exact body for the no-launch build route. A mapping the
    /// original builder refuses is reported with the builder's message and is not sent.
    pub fn begin_build(&mut self) -> Result<Value> {
        if let Some(block) = self.build_block() {
            return Err(block);
        }
        self.tab = "unit_cell".into();
        self.invalidate();
        self.status = Status {
            text: STATUS_BUILDING.into(),
            alert: false,
        };
        let body = match design::request_body(&self.inputs) {
            Ok(body) => body,
            Err(e) => {
                self.invalid.insert(e.key.into());
                self.status = alert(&e.message);
                return Err(e.message);
            }
        };
        if let Err(e) = design::admit_request(&body) {
            self.status = alert(&e);
            return Err(e);
        }
        Ok(body)
    }
    /// The build reply for `generation`; replies for earlier inputs are ignored.
    pub fn admit_build(&mut self, generation: u64, sent: &Value, reply: &Value) -> Result<()> {
        if generation != self.generation {
            return Ok(());
        }
        let outcome = match remote::refused(reply) {
            Some(e) => Err(e),
            None => remote::admit_prepared(sent, reply),
        };
        match outcome {
            Ok(d) => {
                let fixed = |x: f64| view::to_fixed(x, 6);
                self.status = Status {
                    text: format!(
                        "Outer {} mm; void {} mm; wall {} mm; period {} mm. {} discrete native frequencies. HFSS compatible: {}. Native execution has not run.",
                        fixed(d.edge_mm),
                        fixed(d.void_mm),
                        fixed(d.wall_mm),
                        fixed(d.pitch_mm),
                        d.points,
                        reply["compatibility"]["compatible"] == true
                    ),
                    alert: false,
                };
                self.prepared = Some(remote::Prepared {
                    generation,
                    reply: reply.clone(),
                });
                Ok(())
            }
            Err(e) => {
                self.status = alert(&e);
                Err(e)
            }
        }
    }
    pub fn build_failed(&mut self, generation: u64, message: &str) {
        if generation == self.generation {
            self.status = alert(message);
        }
    }
    /// The Run click: records the exact request for `owner`. Persist it before the only POST.
    pub fn begin_run(&mut self, client_request_id: &str, owner: &str) -> Result<Value> {
        if let Some(block) = self.run_block() {
            return Err(block);
        }
        if !remote::hex(client_request_id, 32) || !remote::owner(owner) {
            return Err("Native request identity or runtime owner is invalid".into());
        }
        let prepared = self
            .prepared
            .as_ref()
            .ok_or("Build the current inputs first")?;
        let request = remote::run_body(client_request_id, prepared.native_request());
        self.run = Some(Run {
            client_request_id: client_request_id.into(),
            owner: owner.into(),
            request: request.clone(),
            generation: self.generation,
            state: RunState::Submitting,
            job_id: None,
            job: None,
            polls: 0,
            evidence: None,
            note: None,
        });
        self.status.text =
            format!("Native request {client_request_id} saved for {owner}; it is submitted once.");
        Ok(request)
    }
    /// Explicit same-id retry, only after the exact owner reported the request absent.
    pub fn begin_retry(&mut self, owner: &str) -> Result<Value> {
        let run = self.run.as_mut().ok_or("No saved native request")?;
        if run.state != RunState::Absent {
            return Err(
                "Retry is available only after the exact runtime reports this request id absent"
                    .into(),
            );
        }
        if run.owner != owner {
            return Err(format!(
                "This native request belongs to {}; pair this tab with that exact runtime",
                run.owner
            ));
        }
        run.state = RunState::Submitting;
        run.note = None;
        self.status.text = format!(
            "Retrying native request {} once with its original body.",
            run.client_request_id
        );
        Ok(run.request.clone())
    }
    fn submitting(&mut self) -> Result<&mut Run> {
        self.run
            .as_mut()
            .filter(|r| r.state == RunState::Submitting)
            .ok_or_else(|| "No native request is being submitted".to_string())
    }
    /// The reply of the only POST.
    pub fn admit_queued(&mut self, reply: &Value) -> Result<String> {
        let run = self
            .run
            .as_mut()
            .filter(|r| r.state == RunState::Submitting)
            .ok_or("No native request is being submitted")?;
        if let Some(e) = remote::refused(reply) {
            run.state = RunState::Refused;
            run.note = Some(e.clone());
            self.status.text = e.clone();
            return Err(e);
        }
        match remote::admit_queued(reply, &run.client_request_id) {
            Ok(id) => {
                run.state = RunState::Accepted;
                run.job_id = Some(id.clone());
                self.status.text = format!(
                    "HFSS job {id} queued; input, runtime and fresh license checks precede launch."
                );
                Ok(id)
            }
            Err(e) => {
                run.state = RunState::Unknown;
                run.note = Some(e.clone());
                self.status.text = format!(
                    "{e}. The request may have been accepted; recover it before anything else."
                );
                Err(e)
            }
        }
    }
    /// Transport loss, 5xx, pairing change or time-out: the request may have been accepted.
    pub fn run_uncertain(&mut self, message: &str) {
        if let Ok(run) = self.submitting() {
            run.state = RunState::Unknown;
            run.note = Some(message.into());
        }
        self.status.text = format!(
            "{message} The native request is kept as unknown; recover it from its exact runtime."
        );
    }
    /// A definitive refusal before or of the POST: no job exists for this request.
    pub fn run_refused(&mut self, message: &str) {
        if let Ok(run) = self.submitting() {
            run.state = RunState::Refused;
            run.note = Some(message.into());
        }
        self.status.text = format!("{message} No native job was created for this request.");
    }
    /// The request binding read for an unknown or absent request.
    pub fn admit_recovery(&mut self, reply: &Value) -> Result<()> {
        if reply["found"] == false {
            let run = self
                .run
                .as_ref()
                .ok_or("No unresolved native request to recover")?;
            remote::admit_absent(reply, &run.client_request_id)?;
            return self.recovery_absent();
        }
        let run = self
            .run
            .as_mut()
            .filter(|r| matches!(r.state, RunState::Unknown | RunState::Absent))
            .ok_or("No unresolved native request to recover")?;
        let (id, job) = remote::admit_binding(reply, run)?;
        run.job_id = Some(id.clone());
        run.state = if job.as_ref().is_some_and(remote::terminal) {
            RunState::Terminal
        } else {
            RunState::Accepted
        };
        run.job = job;
        run.note = None;
        self.status.text = format!(
            "Recovered native request {}: HFSS job {id}. No work was submitted.",
            run.client_request_id
        );
        Ok(())
    }
    /// The exact owner answered that it has no record of this request id.
    pub fn recovery_absent(&mut self) -> Result<()> {
        let run = self
            .run
            .as_mut()
            .filter(|r| matches!(r.state, RunState::Unknown | RunState::Absent))
            .ok_or("No unresolved native request to recover")?;
        run.state = RunState::Absent;
        self.status.text = format!(
            "{} has no record of native request {}. Nothing runs for it; Retry sends the identical saved request with the same id.",
            run.owner, run.client_request_id
        );
        Ok(())
    }
    /// Admits one job read. Returns `true` when its native S11 trace should be read next.
    pub fn admit_job(&mut self, job: &Value) -> Result<bool> {
        let generation = self.generation;
        let prepared = self.prepared.is_some();
        let run = self
            .run
            .as_mut()
            .filter(|r| r.job_id.is_some())
            .ok_or("No bound HFSS job")?;
        let id = run.job_id.clone().unwrap_or_default();
        if let Some(e) = remote::refused(job) {
            self.status.text = e.clone();
            return Err(e);
        }
        remote::admit_job(job, &id)?;
        run.job = Some(job.clone());
        self.status.text = remote::job_status_text(job);
        if !remote::terminal(job) {
            run.state = RunState::Accepted;
            let before = run.polls;
            run.polls = run.polls.saturating_add(1).min(remote::MAX_POLLS);
            if run.polls == remote::MAX_POLLS && before < remote::MAX_POLLS {
                self.status.text = STATUS_POLL_LIMIT.into();
            }
            return Ok(false);
        }
        run.state = RunState::Terminal;
        if run.generation != generation {
            self.status.text = format!(
                "HFSS job {id} finished for an earlier geometry. Its evidence is retained; rebuild the current unit cell before another native run."
            );
            return Ok(false);
        }
        Ok(prepared && run.evidence.is_none())
    }
    /// Automatic GET reads continue only for a bound, non-terminal job below the original cut-off.
    pub fn polling(&self) -> bool {
        self.run
            .as_ref()
            .is_some_and(|r| r.state == RunState::Accepted && r.polls < remote::MAX_POLLS)
    }
    /// The bound job for `owner`, refusing any other runtime (no fallback).
    pub fn owned_job(&self, owner: &str) -> Result<String> {
        let run = self.run.as_ref().ok_or("No saved native request")?;
        if run.owner != owner {
            return Err(format!(
                "This native request belongs to {}; pair this tab with that exact runtime (no fallback is used)",
                run.owner
            ));
        }
        run.job_id
            .clone()
            .ok_or_else(|| "The native request is not bound to a job; recover it first".into())
    }
    pub fn owned_request(&self, owner: &str) -> Result<String> {
        let run = self.run.as_ref().ok_or("No saved native request")?;
        if run.owner != owner {
            return Err(format!(
                "This native request belongs to {}; pair this tab with that exact runtime (no fallback is used)",
                run.owner
            ));
        }
        if !matches!(run.state, RunState::Unknown | RunState::Absent) {
            return Err("Only an unknown or absent native request is recovered by its id".into());
        }
        Ok(run.client_request_id.clone())
    }
    /// The job whose native S11 evidence belongs to the current prepared design.
    pub fn trace_job(&self) -> Option<String> {
        let run = self.run.as_ref()?;
        (run.state == RunState::Terminal
            && run.generation == self.generation
            && self.prepared.is_some()
            && run.evidence.is_none())
        .then(|| run.job_id.clone())
        .flatten()
    }
    pub fn admit_trace(&mut self, evidence: &Value) -> Result<()> {
        let current = self.trace_job().is_some();
        let design = self.prepared.as_ref().map(remote::Prepared::design);
        let run = self.run.as_mut().ok_or("No native run awaits its trace")?;
        let job = run.job.clone().unwrap_or_default();
        let outcome = (|| {
            if !current {
                return Err(STALE_TRACE.to_string());
            }
            if let Some(e) = remote::refused(evidence) {
                return Err(e);
            }
            if evidence["job_id"].as_str() != run.job_id.as_deref() {
                return Err("Native trace belongs to a different HFSS job".into());
            }
            remote::admit_evidence(evidence, &design.ok_or(STALE_TRACE)??)
        })();
        match outcome {
            Ok(()) => {
                run.evidence = Some(evidence.clone());
                self.status.text = STATUS_TRACED.into();
                Ok(())
            }
            Err(e) => {
                self.status.text = format!("{}. {e}", remote::job_failure_text(&job));
                Err(e)
            }
        }
    }
    pub fn trace_failed(&mut self, message: &str) {
        let job = self
            .run
            .as_ref()
            .and_then(|r| r.job.clone())
            .unwrap_or_default();
        self.status.text = format!("{}. {message}", remote::job_failure_text(&job));
    }
    pub fn admit_listing(&mut self, data: &Value) -> Result<()> {
        self.campaign.listed = true;
        match remote::admit_listing(data) {
            Ok(runs) => {
                self.campaign.status = if runs.is_empty() {
                    "No retained canonical unit-cell run is readable.".into()
                } else {
                    format!(
                        "{} retained run(s) available. Loading is read-only.",
                        runs.len()
                    )
                };
                if !runs
                    .iter()
                    .any(|r| r["run_id"] == self.campaign.selected.as_str())
                {
                    self.campaign.selected = runs
                        .first()
                        .and_then(|r| r["run_id"].as_str())
                        .unwrap_or_default()
                        .into();
                }
                self.campaign.runs = runs;
                Ok(())
            }
            Err(e) => {
                self.campaign_failed(&e);
                Err(e)
            }
        }
    }
    pub fn campaign_failed(&mut self, message: &str) {
        self.campaign.status = message.into();
        if !self.campaign.listed || self.campaign.runs.is_empty() {
            self.campaign.selected.clear();
        }
        self.campaign.view = None;
    }
    /// The Load click (unit-cell-campaign.js:110-121): the run and raw floor to read.
    pub fn begin_campaign_view(&mut self) -> Result<(String, String)> {
        if self.campaign.selected.is_empty() {
            return Err("Show complex TE/TM phase is disabled: no readable retained run".into());
        }
        self.tab = "campaign".into();
        self.campaign.status = "Reading retained run…".into();
        Ok((self.campaign.selected.clone(), self.campaign.floor.clone()))
    }
    pub fn admit_campaign_view(&mut self, run: &str, floor: &str, data: &Value) -> Result<()> {
        match remote::admit_view(data, run, floor) {
            Ok(v) => {
                let count = |key: &str| v.view[key].as_array().map_or(0, Vec::len);
                self.campaign.status = format!(
                    "Retained run loaded read-only: {} native frequencies, {} series. No solver was launched.",
                    count("frequencies_ghz"),
                    count("series")
                );
                self.campaign.view = Some(v);
                Ok(())
            }
            Err(e) => {
                self.campaign_failed(&e);
                Err(e)
            }
        }
    }
    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA
            || !TABS.contains(&self.tab.as_str())
            || (self.editor != design::KIND && kinds::kind(&self.editor).is_none())
            || self.status.text.len() > 4096
            || self.invalid.iter().any(|k| design::field(k).is_none())
        {
            return Err("Saved unit-cell session is invalid".into());
        }
        self.inputs.validate()?;
        self.drafts.validate()?;
        self.campaign.validate()?;
        if let Some(p) = &self.prepared {
            let body = design::request_body(&self.inputs).map_err(|e| e.message)?;
            if p.generation != self.generation {
                return Err(
                    "Saved prepared unit cell belongs to an earlier input generation".into(),
                );
            }
            remote::admit_prepared(&body, &p.reply)?;
        }
        if let Some(run) = &self.run {
            run.validate()?;
            if run.generation > self.generation {
                return Err("Saved native run belongs to an unknown input generation".into());
            }
            let current = self
                .prepared
                .as_ref()
                .filter(|_| run.generation == self.generation);
            if let Some(p) = current
                && !same_data(&run.request["native_request"], p.native_request())
            {
                return Err("Saved native request differs from its prepared unit cell".into());
            }
            if let Some(evidence) = &run.evidence {
                let p = current.ok_or("Saved native evidence has no prepared unit cell")?;
                if evidence["job_id"].as_str() != run.job_id.as_deref() {
                    return Err("Saved native trace belongs to a different HFSS job".into());
                }
                remote::admit_evidence(evidence, &p.design()?)?;
            }
        }
        Ok(())
    }
    pub fn persist(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string(self).map_err(|_| "Unit-cell session is not serializable".into())
    }
    /// The portable workspace document (the same validated session, indented).
    pub fn export(&self) -> Result<String> {
        self.validate()?;
        serde_json::to_string_pretty(self)
            .map_err(|_| "Unit-cell session is not serializable".into())
    }
    /// Restores saved or pasted text after re-admitting every stored reply. A request whose
    /// POST outcome was never read becomes `unknown` and keeps new numerical dispatch blocked.
    pub fn restore(raw: &str) -> Result<Self> {
        let mut value = crate::document::decode(raw, SESSION_BYTES, SESSION_NODES)?;
        if value["schema"] == SCHEMA_V1 {
            migrate_v1(&mut value)?;
        }
        let mut session: Self =
            serde_json::from_value(value).map_err(|_| "Saved unit-cell session is incomplete")?;
        session.validate()?;
        if let Some(run) = session.run.as_mut()
            && run.state == RunState::Submitting
        {
            run.state = RunState::Unknown;
            run.note = Some("the page closed before the POST outcome was read".into());
        }
        Ok(session)
    }
    /// Opens pasted portable text. Refused while this tab owns an unresolved native request.
    pub fn import(&mut self, raw: &str) -> Result<()> {
        if let Some(block) = self.numerical_block() {
            return Err(format!("Import refused: {block}"));
        }
        *self = Self::restore(raw)?;
        Ok(())
    }
    pub fn render(&self) -> String {
        view::render(self, false)
    }
}
/// v1 sessions had no durable native request. Editor state migrates; an in-flight v1 request
/// cannot be reconciled under the agreed contract, so such a session is refused, never unlocked.
fn migrate_v1(value: &mut Value) -> Result<()> {
    let pending = value.get("pending").is_some_and(|p| !p.is_null());
    let run = value.get("run").is_some_and(|r| !r.is_null());
    if pending || run {
        return Err("Saved v1 unit-cell session holds an in-flight native request that the durable request contract cannot reconcile; export its original bytes".into());
    }
    let object = value
        .as_object_mut()
        .ok_or("Saved unit-cell session must be a mapping")?;
    object.remove("sequence");
    object.remove("pending");
    object.insert("schema".into(), Value::String(SCHEMA.into()));
    if let Some(campaign) = object.get_mut("campaign").and_then(Value::as_object_mut) {
        campaign.remove("pending");
        campaign.remove("requested");
    }
    Ok(())
}
