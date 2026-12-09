//! Production composition of the original host resource lock and journal.
//! The owned worker arms inside its suspended-child hook; host reconciliation
//! runs only after its explicit process-tree fence. No vendor launch is here.
use super::{
    fresh::Request,
    resource_journal::{HostLease, Input, Journal, ResourceAdmission},
};
use serde_json::{Value, json};
use std::{io::Write, path::Path};
type Result<T> = std::result::Result<T, String>;
pub struct Context {
    lease: HostLease,
    journal: Journal,
    id: String,
    config: std::path::PathBuf,
}
impl Context {
    pub fn begin(request: &Request) -> Result<Self> {
        request.validate()?;
        let resources = request
            .canonical_resources
            .as_ref()
            .ok_or("Canonical resource request absent")?;
        let mut lease = HostLease::acquire()?;
        let result = (|| {
            // Refuse foreign owners before opening or reading the actual host file.
            lease.observe_empty()?;
            let journal = Journal::open(&resources.journal_root)?;
            let decision = journal.reconcile(&lease, &resources.user_config)?;
            if !decision.accepted_host_state || !decision.launch_permitted {
                return Err(format!(
                    "Host resource launch refused; fresh invocation required: {decision:?}"
                ));
            }
            let acf = request.root().join("selected.acf");
            super::reject_links(&acf)?;
            let mut f = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&acf)
                .map_err(|e| e.to_string())?;
            f.write_all(resources.acf.as_bytes())
                .map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
            journal.begin(
                &lease,
                Input {
                    transaction_id: request.solve_id.clone(),
                    attempt_root: request.root().into(),
                    user_config: resources.user_config.clone(),
                    selected_config: resources.selected_config.clone(),
                    source_binding: json!({"fresh_request":request}),
                    acf_file: acf,
                },
            )?;
            Ok(journal)
        })();
        match result {
            Ok(journal) => Ok(Self {
                lease,
                journal,
                id: request.solve_id.clone(),
                config: resources.user_config.clone(),
            }),
            Err(e) => {
                let close = lease.close();
                Err(format!("{e}; explicit host mutex close: {close:?}"))
            }
        }
    }
    pub fn prelaunch(&self) -> Result<metaclaw_runtime::hfss_resource_owner::Prelaunch<'_>> {
        self.lease.prelaunch()
    }
    pub fn arm<'a>(
        &'a self,
        child: metaclaw_runtime::hfss_resource_owner::ChildObservation<'a>,
        process: &Path,
        license: &Path,
        command: Value,
    ) -> Result<ResourceAdmission<'a>> {
        self.journal
            .arm_owned_child(child, &self.id, process, license, command)
    }
    /// Must be called after owned vendor cleanup. Reconciliation itself requires
    /// a fresh empty inventory and refuses unknown/corrupt/foreign state.
    pub fn close(mut self) -> Result<Value> {
        let result = self.journal.reconcile(&self.lease, &self.config);
        let close = self.lease.close();
        match (result, close) {
            (Ok(decision), Ok(released)) => Ok(
                json!({"accepted_host_state":decision.accepted_host_state,"decision":decision,"mutex_released":released}),
            ),
            (a, b) => Err(format!(
                "Host resource reconcile={a:?}; explicit mutex close={b:?}"
            )),
        }
    }
}
