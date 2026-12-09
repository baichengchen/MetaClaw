//! Persistent arm deadline, source binding and aggregate storage bounds.
//! The service acquires its namespace lease before constructing this guard.
use super::Result;
use crate::amplifier_service::storage as files;
use metaclaw_amplifier::t1::{campaign, protocol::*};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
pub const ARM_BYTES: u64 = 2 << 30;
pub const HEADROOM: u64 = 64 << 20;
pub struct Guard {
    pub root: PathBuf,
    pub campaign: Value,
    pub cancel: Arc<AtomicBool>,
    pub source_root: PathBuf,
    pub model_root: PathBuf,
    start: Value,
    opened_epoch: f64,
    opened: Instant,
    dispatch_allowed: bool,
}
pub fn tree_bytes(root: &Path) -> Result<u64> {
    files::safe(root)?;
    if !root.is_absolute() || !root.is_dir() {
        return Err("Absolute existing T1 root required".into());
    }
    let mut total = 0u64;
    let mut count = 0usize;
    let mut dirs = vec![(root.to_path_buf(), 0usize)];
    while let Some((dir, depth)) = dirs.pop() {
        if depth > 16 {
            return Err("T1 artifact tree exceeds depth bound".into());
        }
        for entry in fs::read_dir(dir).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            files::safe(&p)?;
            count += 1;
            if count > 20_000 {
                return Err("T1 artifact tree exceeds entry bound".into());
            }
            let m = fs::symlink_metadata(&p).map_err(|e| e.to_string())?;
            if m.is_dir() {
                dirs.push((p, depth + 1));
            } else if m.is_file() {
                total = total
                    .checked_add(m.len())
                    .ok_or("T1 storage count overflow")?;
            } else {
                return Err("T1 artifact tree contains a special file".into());
            }
            if total > ARM_BYTES {
                return Err("T1 aggregate artifact ceiling exceeded".into());
            }
        }
    }
    Ok(total)
}
fn epoch() -> Result<f64> {
    Ok(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_secs_f64())
}
impl Guard {
    pub fn open(
        root: PathBuf,
        campaign: Value,
        source_root: PathBuf,
        model_root: PathBuf,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        Self::open_mode(root, campaign, source_root, model_root, cancel, true)
    }
    /// Inspect/reconcile the recorded source without starting an unused arm's
    /// wall clock. This guard cannot admit native or model dispatch.
    pub fn for_reconciliation(
        root: PathBuf,
        campaign: Value,
        source_root: PathBuf,
        model_root: PathBuf,
        cancel: Arc<AtomicBool>,
    ) -> Result<Self> {
        Self::open_mode(root, campaign, source_root, model_root, cancel, false)
    }
    fn open_mode(
        root: PathBuf,
        campaign: Value,
        source_root: PathBuf,
        model_root: PathBuf,
        cancel: Arc<AtomicBool>,
        dispatch_allowed: bool,
    ) -> Result<Self> {
        campaign::validate(&campaign)?;
        for p in [&root, &source_root, &model_root] {
            files::safe(p)?;
            if !p.is_absolute() || !p.is_dir() {
                return Err("Existing absolute source/model/arm directories required".into());
            }
        }
        if files::yaml(&root.join("campaign.yaml"), 1 << 20)? != campaign {
            return Err("Campaign differs from its retained document".into());
        }
        let opened_epoch = epoch()?;
        let path = root.join("arm-start.yaml");
        let start = if path.exists() {
            files::yaml(&path, 16 << 10)?
        } else {
            let v = json!({"schema":"metahz.rfic-circuit-t1-arm-start/1","campaign_id":campaign["id"],"started_at":files::now()?,"started_epoch_s":opened_epoch,"deadline_epoch_s":opened_epoch+finite(&campaign["limits"]["wall_clock_seconds"])? ,"commit_margin_seconds":campaign["limits"]["commit_margin_seconds"]});
            if dispatch_allowed {
                files::save_yaml(&path, &v, false)?;
            }
            v
        };
        closed(
            &start,
            &[
                "schema",
                "campaign_id",
                "started_at",
                "started_epoch_s",
                "deadline_epoch_s",
                "commit_margin_seconds",
            ],
        )?;
        campaign::timestamp(text(&start["started_at"])?)?;
        if start["schema"] != "metahz.rfic-circuit-t1-arm-start/1"
            || start["campaign_id"] != campaign["id"]
            || start["commit_margin_seconds"] != campaign["limits"]["commit_margin_seconds"]
            || finite(&start["started_epoch_s"])? <= 0.
            || finite(&start["started_epoch_s"])? > opened_epoch + 1.
            || finite(&start["deadline_epoch_s"])?
                != finite(&start["started_epoch_s"])?
                    + finite(&campaign["limits"]["wall_clock_seconds"])?
        {
            return Err("Retained arm clock differs from its immutable campaign".into());
        }
        Ok(Self {
            root,
            campaign,
            cancel,
            source_root,
            model_root,
            start,
            opened_epoch,
            opened: Instant::now(),
            dispatch_allowed,
        })
    }
    pub fn remaining(&self) -> Result<f64> {
        // A backwards system-clock correction cannot extend a running arm.
        let now = epoch()?.max(self.opened_epoch + self.opened.elapsed().as_secs_f64());
        Ok(finite(&self.start["deadline_epoch_s"])?
            - finite(&self.start["commit_margin_seconds"])?
            - now)
    }
    pub fn require_open(&self) -> Result<()> {
        for name in ["arm-terminal.yaml", "deadline-reached.yaml"] {
            let p = self.root.join(name);
            if p.exists() {
                files::safe(&p)?;
                return Err(format!("Arm has retained {name}; start a new campaign"));
            }
        }
        Ok(())
    }
    pub fn terminal(&self, status: &str, reason: &str, detail: &str) -> Result<()> {
        if !["failed", "blocked"].contains(&status) || reason.is_empty() || reason.len() > 128 {
            return Err("Invalid arm terminal reason".into());
        }
        let record = json!({"schema":"metahz.rfic-circuit-t1-terminal/1","status":status,"reason":reason,"detail":detail.chars().take(4000).collect::<String>(),"recorded_at":files::now()?,"resumable":false});
        for n in 1..=100 {
            let p = self.root.join(if n == 1 {
                "arm-terminal.yaml".into()
            } else {
                format!("arm-terminal-{n}.yaml")
            });
            if p.exists() {
                files::safe(&p)?;
                continue;
            }
            return files::save_yaml(&p, &record, false);
        }
        Err("Terminal receipt inventory exceeds bound; first condition remains retained".into())
    }
    pub fn source_identity(&self) -> Result<()> {
        self.require_open()?;
        for (group, live, captured) in [
            ("sources", &self.source_root, "source"),
            ("models", &self.model_root, "models"),
        ] {
            for relative in self.campaign["snapshot"][group]
                .as_array()
                .ok_or("Snapshot roster missing")?
            {
                let relative = text(relative)?;
                super::store::artifact_name(relative)?;
                let source = live.join(relative);
                let stored = self.root.join("snapshot").join(captured).join(relative);
                if files::bytes(&source, 64 << 20)? != files::bytes(&stored, 64 << 20)? {
                    self.terminal(
                        "blocked",
                        "source_or_model_drift",
                        &format!("{group}:{relative}: live bytes differ from campaign snapshot"),
                    )?;
                    return Err("Live source/model bytes changed; start a new campaign".into());
                }
            }
        }
        Ok(())
    }
    fn deadline(&self) -> Result<()> {
        self.cancel.store(true, Ordering::SeqCst);
        let p = self.root.join("deadline-reached.yaml");
        if p.exists() {
            files::safe(&p)
        } else {
            files::save_yaml(
                &p,
                &json!({"schema":"metahz.rfic-circuit-t1-deadline/1","recorded_at":files::now()?,"deadline_epoch_s":self.start["deadline_epoch_s"],"resumable":false}),
                false,
            )
        }
    }
    pub fn cancelled(&self) -> Result<bool> {
        let p = self.root.join("cancel.requested");
        if p.exists() {
            files::safe(&p)?;
            self.cancel.store(true, Ordering::SeqCst);
        }
        if self.remaining()? < finite(&self.campaign["native"]["per_trial_timeout_seconds"])? {
            self.deadline()?;
        }
        Ok(self.cancel.load(Ordering::SeqCst))
    }
    fn before(&self, minimum: f64) -> Result<()> {
        if !self.dispatch_allowed {
            return Err("Reconciliation guard cannot dispatch native or model work".into());
        }
        self.require_open()?;
        if self.cancel.load(Ordering::SeqCst) || self.root.join("cancel.requested").exists() {
            return Err("Cancellation observed before external dispatch".into());
        }
        if self.remaining()? < minimum {
            self.deadline()?;
            return Err("Original arm deadline cannot admit the complete bounded operation".into());
        }
        if !launch_storage_admissible(tree_bytes(&self.root)?) {
            self.terminal(
                "failed",
                "storage_exhausted",
                "Original per-arm headroom cannot admit another launch",
            )?;
            return Err("Per-arm storage allowance cannot admit dispatch".into());
        }
        Ok(())
    }
    pub fn before_launch(&self) -> Result<()> {
        self.source_identity()?;
        self.before(finite(
            &self.campaign["limits"]["native_minimum_remaining_seconds"],
        )?)
    }
    pub fn before_model(&self) -> Result<u64> {
        self.source_identity()?;
        self.before(finite(
            &self.campaign["limits"]["model_minimum_remaining_seconds"],
        )?)?;
        Ok(self.remaining()?.floor().min(90.) as u64)
    }
}
