//! Native Analyze control. Fresh transactions require separate authorization
//! and independently verify required outputs after this control returns.
//! Current migration tests do not authorize a vendor Analyze call.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use crate::{Command, Operation};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::time::{Duration, Instant};

/// Explicit authorization plus the already owned desktop identity. No attach
/// or process discovery is performed by this control layer.
pub struct Admission {
    setup: String,
    owned_pid: u32,
    timeout: Duration,
    fence: Duration,
}
impl Admission {
    pub fn from_owned_command(
        command: &Command,
        setup: &str,
        owned_pid: u32,
        analysis_authorized: bool,
        timeout_s: u64,
        fence_s: u64,
    ) -> Result<Self, String> {
        command.validate().map_err(|e| e.message)?;
        if command.operation != Operation::SolveFresh
            || !analysis_authorized
            || !super::name(setup)
            || owned_pid == 0
            || !(1..=14400).contains(&timeout_s)
            || !(1..=120).contains(&fence_s)
        {
            return Err("Explicit owned SolveFresh authorization, named setup and bounded deadlines required".into());
        }
        Ok(Self {
            setup: setup.into(),
            owned_pid,
            timeout: Duration::from_secs(timeout_s),
            fence: Duration::from_secs(fence_s),
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Terminal {
    StoppedUnqualified,
    Cancelled,
    TimedOut,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub terminal: Terminal,
    pub analyze_calls: u32,
    pub stop_calls: u32,
    pub native_busy_observed: bool,
    pub no_simulation_running_observed: bool,
    pub required_output_qualification: bool,
    pub elapsed_s: f64,
}
/// Single Analyze dispatch, cooperative vendor stop and bounded completion
/// fence. A transport error returns unknown completion to the owner; it never
/// retries Analyze or treats a stopped job as a successful solved result.
pub async fn run(
    c: &mut Client,
    design: &w::Service,
    admission: Admission,
) -> Result<Outcome, String> {
    let pid: w::Integer = c
        .call(&w::desktop(), w::Method::GetProcessId, w::Empty {})
        .await?;
    if pid.value as u32 != admission.owned_pid {
        return Err("Analyze endpoint differs from admitted owned desktop".into());
    }
    let busy: w::Boolean = c
        .call(
            &w::desktop(),
            w::Method::AreThereSimulationsRunning,
            w::Empty {},
        )
        .await?;
    if busy.value {
        return Err("Owned desktop already has a simulation; Analyze refused".into());
    }
    if super::scripting::cancellation_requested()? {
        return Err("Cancelled before Analyze dispatch".into());
    }
    let began = Instant::now();
    c.call::<_, w::Empty>(
        design,
        w::Method::Analyze,
        Positional(vec![json!(admission.setup), json!(false)]),
    )
    .await?;
    let mut observed = false;
    let mut terminal = None;
    let mut stopped_at = None;
    loop {
        let cancelling = super::scripting::cancellation_requested()?;
        if terminal.is_none() && (cancelling || began.elapsed() >= admission.timeout) {
            terminal = Some(if cancelling {
                Terminal::Cancelled
            } else {
                Terminal::TimedOut
            });
            // clean_stop=1, matching installed PyAEDT Desktop.stop_simulations.
            let _: w::Text = c
                .call(
                    &w::desktop(),
                    w::Method::StopSimulations,
                    Positional(vec![json!(1)]),
                )
                .await?;
            stopped_at = Some(Instant::now());
        }
        let busy: w::Boolean = c
            .call(
                &w::desktop(),
                w::Method::AreThereSimulationsRunning,
                w::Empty {},
            )
            .await?;
        observed |= busy.value;
        if !busy.value {
            return Ok(Outcome {
                terminal: terminal.unwrap_or(Terminal::StoppedUnqualified),
                analyze_calls: 1,
                stop_calls: u32::from(stopped_at.is_some()),
                native_busy_observed: observed,
                no_simulation_running_observed: true,
                required_output_qualification: false,
                elapsed_s: began.elapsed().as_secs_f64(),
            });
        }
        if stopped_at.is_some_and(|s| s.elapsed() >= admission.fence) {
            return Err("Owned native cancellation fence expired; completion unknown; owner must close/fence its Job".into());
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}
