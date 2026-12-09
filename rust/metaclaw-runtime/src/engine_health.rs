//! Route-scoped discovery. Package presence, liveness and physics are distinct.

use serde::Serialize;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WorkerHealth {
    Idle,
    Busy,
    Closed,
    Exited,
    CompletionUnknown,
}

/// One readiness vocabulary for every tool and route. A state names the first
/// failing check; `checks` keeps the other facts, so an unchecked license or
/// device is never reported as passed.
pub const READINESS_SCHEMA: &str = "metaclaw.readiness/1";

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessState {
    Healthy,
    MissingPackage,
    DisconnectedService,
    UnsupportedDevice,
    LicenseUnavailable,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Check {
    Pass,
    Fail,
    NotChecked,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Checks {
    pub package: Check,
    pub service: Check,
    pub device: Check,
    pub license: Check,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct Readiness {
    pub schema: &'static str,
    pub state: ReadinessState,
    /// `package`, `service`, `device` or `license`; `None` only when healthy.
    pub failing_check: Option<&'static str>,
    pub checks: Checks,
    pub cause: String,
    pub next_action: String,
}

const REPORTED_LIMIT: usize = 600;

/// Sorts reported failure text into the check it names. The text itself is
/// always shown with the result; this only selects the state.
pub fn failure_check(text: &str) -> Option<&'static str> {
    let text = text.to_ascii_lowercase();
    let has = |words: &[&str]| words.iter().any(|word| text.contains(word));
    if has(&["license", "licence", "flexlm", "seat"]) {
        Some("license")
    } else if has(&["cuda", "gpu", "nvidia", "nvml", "vram"]) {
        Some("device")
    } else if has(&[
        "not installed",
        "not found",
        "no such file",
        "cannot find",
        "does not exist",
        "missing",
        "absent",
    ]) {
        Some("package")
    } else if has(&[
        "connect",
        "timed out",
        "timeout",
        "unreachable",
        "ssh",
        "exited",
        "closed",
        "not running",
    ]) {
        Some("service")
    } else {
        None
    }
}

/// Package, then service, then device, then license: each later check needs
/// the earlier one, so the first failure is the one the visitor can act on.
pub fn classify(
    subject: &str,
    checks: Checks,
    reported: Option<&str>,
    next_action: Option<&str>,
) -> Readiness {
    let (state, failing_check) = if checks.package == Check::Fail {
        (ReadinessState::MissingPackage, Some("package"))
    } else if checks.service == Check::Fail {
        (ReadinessState::DisconnectedService, Some("service"))
    } else if checks.device == Check::Fail {
        (ReadinessState::UnsupportedDevice, Some("device"))
    } else if checks.license == Check::Fail {
        (ReadinessState::LicenseUnavailable, Some("license"))
    } else {
        (ReadinessState::Healthy, None)
    };
    let pending: Vec<&str> = [
        ("package", checks.package),
        ("service", checks.service),
        ("device", checks.device),
        ("license", checks.license),
    ]
    .into_iter()
    .filter(|(_, check)| *check == Check::NotChecked)
    .map(|(name, _)| name)
    .collect();
    let mut cause = match state {
        ReadinessState::Healthy if pending.is_empty() => {
            format!("{subject}: no failing check.")
        }
        ReadinessState::Healthy => format!(
            "{subject}: no failing check observed. Not checked until a job starts: {}.",
            pending.join(", ")
        ),
        ReadinessState::MissingPackage => {
            format!("{subject} is not installed or not set up in this runtime.")
        }
        ReadinessState::DisconnectedService => format!(
            "{subject} is installed, but its service or worker is not running or cannot be reached."
        ),
        ReadinessState::UnsupportedDevice => {
            format!("{subject} cannot use this computer's GPU or compute device.")
        }
        ReadinessState::LicenseUnavailable => {
            format!("{subject} could not obtain a license.")
        }
    };
    if let Some(text) = reported.map(str::trim).filter(|text| !text.is_empty()) {
        cause.push_str(" Reported: ");
        cause.extend(text.chars().take(REPORTED_LIMIT));
    }
    let default_action = match state {
        ReadinessState::Healthy if pending.is_empty() => "No action needed.",
        ReadinessState::Healthy => "No action needed; the remaining checks run when a job starts.",
        ReadinessState::MissingPackage => {
            "Install or update MetaClaw with this component, finish its setup, then reconnect."
        }
        ReadinessState::DisconnectedService => {
            "Restart MetaClaw or reconnect the saved remote connection, then refresh status."
        }
        ReadinessState::UnsupportedDevice => {
            "Use a supported NVIDIA GPU with a current driver, or save a remote GPU route."
        }
        ReadinessState::LicenseUnavailable => {
            "Check that the license server is reachable and a seat is free, then retry."
        }
    };
    Readiness {
        schema: READINESS_SCHEMA,
        state,
        failing_check,
        checks,
        cause,
        next_action: next_action.unwrap_or(default_action).into(),
    }
}

/// What one owner actually observed about itself. `refusal` is its own
/// startup or admission error text, when it has one.
#[derive(Debug, Clone, Copy)]
pub struct Observation<'a> {
    pub subject: &'a str,
    pub package_present: bool,
    pub worker_status: &'a str,
    pub device: Check,
    pub license: Check,
    pub refusal: Option<&'a str>,
    pub next_action: Option<&'a str>,
}

pub fn observe(observation: Observation<'_>) -> Readiness {
    let Observation {
        subject,
        package_present,
        worker_status,
        device,
        license,
        refusal,
        next_action,
    } = observation;
    let mut checks = Checks {
        package: if package_present {
            Check::Pass
        } else {
            Check::Fail
        },
        service: match worker_status {
            "idle" | "busy" => Check::Pass,
            "configured_not_started" => Check::NotChecked,
            // An absent package has no service to observe.
            _ if !package_present => Check::NotChecked,
            _ => Check::Fail,
        },
        device,
        license,
    };
    let refusal = refusal.map(str::trim).filter(|text| !text.is_empty());
    if let Some(text) = refusal {
        let fallback = if package_present {
            "service"
        } else {
            "package"
        };
        let named = failure_check(text);
        match named.unwrap_or(fallback) {
            "license" => checks.license = Check::Fail,
            "device" => checks.device = Check::Fail,
            "package" => checks.package = Check::Fail,
            _ => checks.service = Check::Fail,
        }
        // A worker that is down because its device or license was refused is
        // that refusal's consequence, not a second, earlier failure.
        if matches!(named, Some("license" | "device")) && checks.service == Check::Fail {
            checks.service = Check::NotChecked;
        }
    }
    let status;
    let reported = match refusal {
        Some(text) => Some(text),
        None if checks.service == Check::Fail => {
            status = format!("worker status {worker_status}");
            Some(status.as_str())
        }
        None => None,
    };
    classify(subject, checks, reported, next_action)
}

/// What one bounded external query did. A probe treats only a completed,
/// parsed answer as evidence; everything else leaves its check unanswered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandOutcome {
    Ran {
        code: i32,
        stdout: String,
        stderr: String,
    },
    NotFound,
    TimedOut,
    Failed(String),
}

/// The machine facts the probes read. Tests supply their own.
pub trait ProbeHost {
    fn run(&self, program: &str, arguments: &[&str], timeout: Duration) -> CommandOutcome;
    fn env(&self, name: &str) -> Option<String>;
    fn file_exists(&self, path: &str) -> bool;
    fn tcp_reachable(&self, host: &str, port: u16, timeout: Duration) -> bool;
}

/// This computer. It starts no GPU context and requests no license seat.
pub struct SystemHost;

impl ProbeHost for SystemHost {
    fn run(&self, program: &str, arguments: &[&str], timeout: Duration) -> CommandOutcome {
        use std::process::{Command, Stdio};
        let mut command = Command::new(program);
        command
            .args(arguments)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return CommandOutcome::NotFound;
            }
            Err(error) => return CommandOutcome::Failed(error.kind().to_string()),
        };
        let started = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if started.elapsed() >= timeout => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return CommandOutcome::TimedOut;
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(error) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return CommandOutcome::Failed(error.kind().to_string());
                }
            }
        }
        match child.wait_with_output() {
            Ok(output) => CommandOutcome::Ran {
                code: output.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            },
            Err(error) => CommandOutcome::Failed(error.kind().to_string()),
        }
    }

    fn env(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    fn file_exists(&self, path: &str) -> bool {
        std::path::Path::new(path).is_file()
    }

    fn tcp_reachable(&self, host: &str, port: u16, timeout: Duration) -> bool {
        use std::net::{TcpStream, ToSocketAddrs};
        let (sender, receiver) = std::sync::mpsc::channel();
        let host = host.to_string();
        // Name resolution has no timeout of its own, so it runs off this thread.
        std::thread::spawn(move || {
            let reachable = (host.as_str(), port)
                .to_socket_addrs()
                .is_ok_and(|mut addresses| {
                    addresses.any(|address| TcpStream::connect_timeout(&address, timeout).is_ok())
                });
            let _ = sender.send(reachable);
        });
        receiver.recv_timeout(timeout + timeout).unwrap_or(false)
    }
}

pub const GPU_PROBE_SCHEMA: &str = "metaclaw.gpu-probe/1";
const GPU_PROBE_SOURCE: &str = "nvidia-smi name,driver_version,memory.total,compute_cap";
const GPU_QUERY: [&str; 2] = [
    "--query-gpu=name,driver_version,memory.total,compute_cap",
    "--format=csv,noheader,nounits",
];
const GPU_QUERY_TIMEOUT: Duration = Duration::from_secs(4);
/// The default embedded HARP GPU image targets sm_89
/// (`metaclaw-cuda-driver/src/canonical.rs`); an older device cannot load it.
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 9);
const PROBE_TEXT_LIMIT: usize = 200;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum GpuOutcome {
    Supported,
    /// `nvidia-smi` is absent or cannot reach the driver.
    NoDriver,
    NoDevice,
    /// A GPU answered, below the compute capability the GPU code needs.
    Unsupported,
    /// The query ran but gave no answer that can be trusted either way.
    Indeterminate,
    NotRun,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GpuDevice {
    pub name: String,
    pub driver_version: String,
    pub memory_total_mib: u64,
    pub compute_capability: String,
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct GpuProbe {
    pub schema: &'static str,
    pub outcome: GpuOutcome,
    /// `pass` only for a parsed, supported answer; `fail` only for a definite
    /// no-driver, no-device or too-old answer; otherwise `not_checked`.
    pub check: Check,
    pub source: &'static str,
    pub required_compute_capability: String,
    pub devices: Vec<GpuDevice>,
    pub detail: String,
}

fn required_capability() -> String {
    format!("{}.{}", MIN_COMPUTE_CAPABILITY.0, MIN_COMPUTE_CAPABILITY.1)
}

impl GpuProbe {
    fn new(outcome: GpuOutcome, devices: Vec<GpuDevice>, detail: impl Into<String>) -> Self {
        Self {
            schema: GPU_PROBE_SCHEMA,
            outcome,
            check: match outcome {
                GpuOutcome::Supported => Check::Pass,
                GpuOutcome::NoDriver | GpuOutcome::NoDevice | GpuOutcome::Unsupported => {
                    Check::Fail
                }
                GpuOutcome::Indeterminate | GpuOutcome::NotRun => Check::NotChecked,
            },
            source: GPU_PROBE_SOURCE,
            required_compute_capability: required_capability(),
            devices,
            detail: detail.into(),
        }
    }

    pub fn not_run() -> Self {
        Self::new(GpuOutcome::NotRun, Vec::new(), "The GPU probe was not run.")
    }
}

fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .chars()
        .take(PROBE_TEXT_LIMIT)
        .collect()
}

fn unsigned(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

fn compute_capability(text: &str) -> Option<(u32, u32)> {
    let (major, minor) = text.split_once('.')?;
    Some((
        u32::try_from(unsigned(major)?).ok()?,
        u32::try_from(unsigned(minor)?).ok()?,
    ))
}

/// Reads one answer to the GPU identity query. `cuda_visible_devices` is the
/// runtime's own environment value, which its workers inherit.
pub fn interpret_gpu_query(
    outcome: &CommandOutcome,
    cuda_visible_devices: Option<&str>,
) -> GpuProbe {
    let indeterminate =
        |detail: String| GpuProbe::new(GpuOutcome::Indeterminate, Vec::new(), detail);
    let (code, stdout, stderr) = match outcome {
        CommandOutcome::NotFound => {
            return GpuProbe::new(
                GpuOutcome::NoDriver,
                Vec::new(),
                "nvidia-smi was not found: no NVIDIA GPU driver is installed on this computer.",
            );
        }
        CommandOutcome::TimedOut => {
            return indeterminate(format!(
                "nvidia-smi did not answer within {} s; the GPU was not checked.",
                GPU_QUERY_TIMEOUT.as_secs()
            ));
        }
        CommandOutcome::Failed(error) => {
            return indeterminate(format!(
                "nvidia-smi could not be run ({}); the GPU was not checked.",
                first_line(error)
            ));
        }
        CommandOutcome::Ran {
            code,
            stdout,
            stderr,
        } => (*code, stdout.as_str(), stderr.as_str()),
    };
    let said = format!("{stdout}\n{stderr}").to_ascii_lowercase();
    if said.contains("no devices were found") {
        return GpuProbe::new(
            GpuOutcome::NoDevice,
            Vec::new(),
            "The NVIDIA driver reports no GPU on this computer.",
        );
    }
    if said.contains("couldn't communicate with the nvidia driver") {
        return GpuProbe::new(
            GpuOutcome::NoDriver,
            Vec::new(),
            "nvidia-smi cannot reach the NVIDIA GPU driver; it is not installed or not loaded.",
        );
    }
    if code != 0 {
        let reported = first_line(if stderr.trim().is_empty() {
            stdout
        } else {
            stderr
        });
        return indeterminate(format!(
            "nvidia-smi exited with code {code}; the GPU was not checked. {reported}"
        ));
    }
    let mut devices = Vec::new();
    for line in stdout.lines().filter(|line| !line.trim().is_empty()) {
        // The name comes first and is the only field that may hold a comma.
        let mut fields = line.rsplitn(4, ',').map(str::trim);
        let (Some(capability), Some(memory), Some(driver), Some(name)) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return indeterminate(
                "nvidia-smi answered with a row that is not four fields; the GPU was not checked."
                    .into(),
            );
        };
        let (Some(version), Some(memory_total_mib)) =
            (compute_capability(capability), unsigned(memory))
        else {
            return indeterminate(
                "nvidia-smi did not report a compute capability and memory size; the GPU was not checked."
                    .into(),
            );
        };
        if name.is_empty() || driver.is_empty() || memory_total_mib == 0 {
            return indeterminate(
                "nvidia-smi answered with an empty device field; the GPU was not checked.".into(),
            );
        }
        devices.push(GpuDevice {
            name: name.chars().take(PROBE_TEXT_LIMIT).collect(),
            driver_version: driver.chars().take(PROBE_TEXT_LIMIT).collect(),
            memory_total_mib,
            compute_capability: format!("{}.{}", version.0, version.1),
            supported: version >= MIN_COMPUTE_CAPABILITY,
        });
    }
    if devices.is_empty() {
        return indeterminate(
            "nvidia-smi answered without a device row; the GPU was not checked.".into(),
        );
    }
    if cuda_visible_devices.is_some_and(|value| matches!(value.trim(), "" | "-1")) {
        return GpuProbe::new(
            GpuOutcome::NoDevice,
            devices,
            "CUDA_VISIBLE_DEVICES hides every GPU from this runtime.",
        );
    }
    let supported = devices.iter().filter(|device| device.supported).count();
    let required = required_capability();
    if supported == devices.len() {
        let detail = format!(
            "{} (driver {}, CUDA compute capability {}) meets the required {required}.",
            devices[0].name, devices[0].driver_version, devices[0].compute_capability
        );
        GpuProbe::new(GpuOutcome::Supported, devices, detail)
    } else if supported == 0 {
        let detail = format!(
            "{} has CUDA compute capability {}; MetaHz HARP GPU code needs {required} or newer.",
            devices[0].name, devices[0].compute_capability
        );
        GpuProbe::new(GpuOutcome::Unsupported, devices, detail)
    } else {
        let detail = format!(
            "{supported} of {} GPUs meet CUDA compute capability {required}; which one a worker would use is not resolved, so the GPU was not checked.",
            devices.len()
        );
        GpuProbe::new(GpuOutcome::Indeterminate, devices, detail)
    }
}

/// One bounded `nvidia-smi` identity query. It creates no CUDA context and
/// starts no kernel.
pub fn gpu_probe(host: &dyn ProbeHost) -> GpuProbe {
    let outcome = host.run("nvidia-smi", &GPU_QUERY, GPU_QUERY_TIMEOUT);
    interpret_gpu_query(&outcome, host.env("CUDA_VISIBLE_DEVICES").as_deref())
}

pub const LICENSE_PROBE_SCHEMA: &str = "metaclaw.license-probe/1";
/// The native HFSS route reads exactly this variable
/// (`metaclaw-hfss/src/bin/metaclaw-hfss-native.rs`).
pub const ANSYS_LICENSE_VARIABLE: &str = "ANSYSLMD_LICENSE_FILE";
const ANSYS_DEFAULT_PORT: u16 = 1055;
const LICENSE_CONNECT_TIMEOUT: Duration = Duration::from_millis(750);
const LICENSE_SERVER_LIMIT: usize = 3;

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LicenseOutcome {
    ServerReachable,
    LicenseFilePresent,
    NotConfigured,
    ServerUnreachable,
    LicenseFileMissing,
    Malformed,
    NotRun,
}

/// Counts and outcome only: the server names, ports and file paths held by
/// the variable never leave this module.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct LicenseProbe {
    pub schema: &'static str,
    pub product: &'static str,
    pub variable: &'static str,
    pub outcome: LicenseOutcome,
    /// Never `pass`: a reachable server or present file is not a granted
    /// seat, which is requested only when a job starts.
    pub check: Check,
    pub configured_servers: usize,
    pub probed_servers: usize,
    pub server_reachable: bool,
    pub license_files: usize,
    pub license_files_present: usize,
    pub malformed_entries: usize,
    pub detail: String,
}

impl LicenseProbe {
    pub fn not_run() -> Self {
        Self {
            schema: LICENSE_PROBE_SCHEMA,
            product: "Ansys HFSS",
            variable: ANSYS_LICENSE_VARIABLE,
            outcome: LicenseOutcome::NotRun,
            check: Check::NotChecked,
            configured_servers: 0,
            probed_servers: 0,
            server_reachable: false,
            license_files: 0,
            license_files_present: 0,
            malformed_entries: 0,
            detail: "The license probe was not run.".into(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LicenseEntry {
    Server { host: String, port: u16 },
    File(String),
    Malformed,
}

/// `<port>@<host>` servers and license files, separated by `;` or `,` (and `:`
/// away from Windows, where it is part of a drive path).
fn license_entries(value: &str, windows: bool) -> Vec<LicenseEntry> {
    value
        .split(|character: char| matches!(character, ';' | ',') || (!windows && character == ':'))
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(|entry| match entry.split_once('@') {
            Some((port, host)) => {
                let (port, host) = (port.trim(), host.trim());
                let port = if port.is_empty() {
                    Some(ANSYS_DEFAULT_PORT)
                } else {
                    unsigned(port)
                        .and_then(|port| u16::try_from(port).ok())
                        .filter(|port| *port != 0)
                };
                let named = !host.is_empty()
                    && host.chars().all(|character| {
                        character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_')
                    });
                match port {
                    Some(port) if named => LicenseEntry::Server {
                        host: host.to_string(),
                        port,
                    },
                    _ => LicenseEntry::Malformed,
                }
            }
            None => LicenseEntry::File(entry.to_string()),
        })
        .collect()
}

/// Environment, then license file presence, then whether a named license
/// daemon accepts a connection. No seat is requested.
pub fn ansys_license_probe(host: &dyn ProbeHost, windows: bool) -> LicenseProbe {
    let value = host.env(ANSYS_LICENSE_VARIABLE).unwrap_or_default();
    let mut probe = LicenseProbe::not_run();
    for entry in license_entries(&value, windows) {
        match entry {
            LicenseEntry::Server { host: name, port } => {
                probe.configured_servers += 1;
                if !probe.server_reachable && probe.probed_servers < LICENSE_SERVER_LIMIT {
                    probe.probed_servers += 1;
                    probe.server_reachable =
                        host.tcp_reachable(&name, port, LICENSE_CONNECT_TIMEOUT);
                }
            }
            LicenseEntry::File(path) => {
                probe.license_files += 1;
                if host.file_exists(&path) {
                    probe.license_files_present += 1;
                }
            }
            LicenseEntry::Malformed => probe.malformed_entries += 1,
        }
    }
    let variable = ANSYS_LICENSE_VARIABLE;
    let entries = probe.configured_servers + probe.license_files + probe.malformed_entries;
    let (outcome, detail) = if entries == 0 {
        (
            LicenseOutcome::NotConfigured,
            format!("{variable} is not set, so no Ansys license source is known."),
        )
    } else if probe.server_reachable {
        (
            LicenseOutcome::ServerReachable,
            format!(
                "A license server named by {variable} accepts connections; a seat is requested only when a job starts."
            ),
        )
    } else if probe.license_files_present > 0 {
        (
            LicenseOutcome::LicenseFilePresent,
            format!(
                "{variable} names a license file that exists; a seat is requested only when a job starts."
            ),
        )
    } else if probe.configured_servers > 0 {
        (
            LicenseOutcome::ServerUnreachable,
            format!(
                "None of the {} license server(s) tried from {variable} accepted a connection within {} ms.",
                probe.probed_servers,
                LICENSE_CONNECT_TIMEOUT.as_millis()
            ),
        )
    } else if probe.license_files > 0 {
        (
            LicenseOutcome::LicenseFileMissing,
            format!("{variable} names a license file that does not exist."),
        )
    } else {
        (
            LicenseOutcome::Malformed,
            format!("{variable} is set but holds no usable <port>@<host> entry or license file."),
        )
    };
    probe.outcome = outcome;
    probe.check = match outcome {
        LicenseOutcome::ServerReachable | LicenseOutcome::LicenseFilePresent => Check::NotChecked,
        _ => Check::Fail,
    };
    probe.detail = detail;
    probe
}

/// The license fact alone, in the shared vocabulary. Package and service
/// belong to the route that uses the license and are not claimed here.
pub fn license_readiness(subject: &str, probe: &LicenseProbe) -> Readiness {
    classify(
        subject,
        Checks {
            package: Check::NotChecked,
            service: Check::NotChecked,
            device: Check::NotApplicable,
            license: probe.check,
        },
        Some(&probe.detail),
        None,
    )
}

/// HARP readiness from its worker and the GPU probe. The worker's own
/// refusal text, when present, keeps precedence over the probe.
pub fn harp_readiness(
    package_present: bool,
    worker_status: &str,
    refusal: Option<&str>,
    next_action: Option<&str>,
    gpu: &GpuProbe,
) -> Readiness {
    let subject = "MetaHz HARP";
    let refusal = refusal.map(str::trim).filter(|text| !text.is_empty());
    let observed = observe(Observation {
        subject,
        package_present,
        worker_status,
        device: gpu.check,
        license: Check::NotApplicable,
        refusal,
        next_action,
    });
    if gpu.check != Check::Fail || refusal.is_some() || observed.checks.package == Check::Fail {
        return observed;
    }
    // Without a usable GPU the worker cannot run; a stopped worker is then
    // that failure's consequence, not an earlier one.
    let mut checks = observed.checks;
    if checks.service == Check::Fail {
        checks.service = Check::NotChecked;
    }
    classify(subject, checks, Some(&gpu.detail), next_action)
}

const PROBE_CACHE: Duration = Duration::from_secs(30);
static GPU_CACHE: Mutex<Option<(Instant, GpuProbe)>> = Mutex::new(None);
static LICENSE_CACHE: Mutex<Option<(Instant, LicenseProbe)>> = Mutex::new(None);

fn cached<T: Clone>(cell: &Mutex<Option<(Instant, T)>>, probe: impl FnOnce() -> T) -> T {
    let Ok(mut slot) = cell.lock() else {
        return probe();
    };
    if let Some((at, value)) = slot.as_ref()
        && at.elapsed() < PROBE_CACHE
    {
        return value.clone();
    }
    let value = probe();
    *slot = Some((Instant::now(), value.clone()));
    value
}

/// This computer's GPU probe, reused for 30 s. Unit tests never touch the
/// machine: they get `not_run`.
pub fn system_gpu_probe() -> GpuProbe {
    if cfg!(test) {
        return GpuProbe::not_run();
    }
    cached(&GPU_CACHE, || gpu_probe(&SystemHost))
}

/// This computer's Ansys license probe, reused for 30 s; `not_run` in tests.
pub fn system_ansys_license_probe() -> LicenseProbe {
    if cfg!(test) {
        return LicenseProbe::not_run();
    }
    cached(&LICENSE_CACHE, || {
        ansys_license_probe(&SystemHost, cfg!(windows))
    })
}

#[derive(Debug, Serialize)]
pub struct EngineHealth<'a> {
    pub label: &'static str,
    pub backend_id: &'static str,
    pub implementation: &'static str,
    pub available: bool,
    pub status: &'static str,
    pub installation_status: &'static str,
    pub service_status: &'static str,
    pub worker_status: WorkerHealth,
    pub profile_id: &'a str,
    pub modes: [&'static str; 1],
    pub admitted_designs: Vec<&'a str>,
    /// An engine inventory cannot admit an arbitrary physical request.
    pub ready_for_execution: bool,
    pub profile_accepting_requests: bool,
    pub scientific_ready: bool,
    pub readiness_label: &'static str,
    pub notes: [&'static str; 2],
    pub readiness: Readiness,
}

fn worker_text(worker_status: WorkerHealth) -> &'static str {
    match worker_status {
        WorkerHealth::Idle => "idle",
        WorkerHealth::Busy => "busy",
        WorkerHealth::Closed => "closed",
        WorkerHealth::Exited => "exited",
        WorkerHealth::CompletionUnknown => "completion_unknown",
    }
}

pub fn direct_profile<'a>(
    profile_id: &'a str,
    admitted_designs: Vec<&'a str>,
    worker_status: WorkerHealth,
) -> EngineHealth<'a> {
    EngineHealth {
        label: "MetaHz HARP (private Rust)",
        backend_id: "harp_v1",
        implementation: "rust",
        available: true,
        status: "package_present",
        installation_status: "requires_installation_receipt",
        service_status: "running",
        worker_status,
        profile_id,
        modes: ["direct"],
        admitted_designs,
        ready_for_execution: false,
        profile_accepting_requests: worker_status == WorkerHealth::Idle,
        scientific_ready: false,
        readiness_label: "Frozen Direct profile; exact request check required",
        notes: [
            "This running Rust service reports its own worker. Installation must be established by its separate package receipt; Python module discovery does not describe it.",
            "Only the listed frozen scenes are admitted. Software parity, observed output agreement and independent reference qualification are separate result evidence.",
        ],
        readiness: observe(Observation {
            subject: "MetaHz HARP",
            package_present: true,
            worker_status: worker_text(worker_status),
            device: Check::NotChecked,
            license: Check::NotApplicable,
            refusal: None,
            next_action: None,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_worker_does_not_uninstall_the_package() {
        for state in [
            WorkerHealth::Closed,
            WorkerHealth::Exited,
            WorkerHealth::CompletionUnknown,
        ] {
            let health = direct_profile("fixture", vec!["D0"], state);
            assert!(health.available);
            assert_eq!(health.status, "package_present");
            assert_eq!(health.installation_status, "requires_installation_receipt");
            assert!(!health.profile_accepting_requests);
            assert!(!health.ready_for_execution);
            assert!(!health.scientific_ready);
        }
    }

    #[test]
    fn idle_profile_still_requires_exact_request_admission() {
        let health = direct_profile("fixture", vec!["D0"], WorkerHealth::Idle);
        assert!(health.profile_accepting_requests);
        assert!(!health.ready_for_execution);
        assert!(!health.scientific_ready);
        assert_eq!(health.modes, ["direct"]);
        assert_eq!(health.admitted_designs, ["D0"]);
        assert!(
            !direct_profile("fixture", vec!["D0"], WorkerHealth::Busy).profile_accepting_requests
        );
    }

    fn observation(
        package_present: bool,
        worker_status: &'static str,
        refusal: Option<&'static str>,
    ) -> Observation<'static> {
        Observation {
            subject: "Fixture solver",
            package_present,
            worker_status,
            device: Check::NotChecked,
            license: Check::NotChecked,
            refusal,
            next_action: None,
        }
    }

    #[test]
    fn five_readiness_states_have_distinct_state_cause_and_action() {
        let cases = [
            (
                observation(true, "idle", None),
                ReadinessState::Healthy,
                None,
            ),
            (
                observation(false, "not_configured", None),
                ReadinessState::MissingPackage,
                Some("package"),
            ),
            (
                observation(true, "exited", None),
                ReadinessState::DisconnectedService,
                Some("service"),
            ),
            (
                observation(true, "idle", Some("CUDA driver version is unsupported")),
                ReadinessState::UnsupportedDevice,
                Some("device"),
            ),
            (
                observation(true, "idle", Some("License checkout failed")),
                ReadinessState::LicenseUnavailable,
                Some("license"),
            ),
        ];
        let mut causes = std::collections::BTreeSet::new();
        let mut actions = std::collections::BTreeSet::new();
        let mut states = std::collections::BTreeSet::new();
        for (input, state, failing_check) in cases {
            let readiness = observe(input);
            assert_eq!(readiness.schema, READINESS_SCHEMA);
            assert_eq!(readiness.state, state);
            assert_eq!(readiness.failing_check, failing_check);
            assert!(readiness.cause.starts_with("Fixture solver"));
            let wire = serde_json::to_value(&readiness).unwrap();
            states.insert(wire["state"].as_str().unwrap().to_string());
            causes.insert(
                readiness
                    .cause
                    .split(" Reported: ")
                    .next()
                    .unwrap()
                    .to_string(),
            );
            actions.insert(readiness.next_action);
        }
        assert_eq!(
            states.into_iter().collect::<Vec<_>>(),
            [
                "disconnected_service",
                "healthy",
                "license_unavailable",
                "missing_package",
                "unsupported_device"
            ]
        );
        assert_eq!(causes.len(), 5);
        assert_eq!(actions.len(), 5);
    }

    #[test]
    fn healthy_never_claims_an_unchecked_device_or_license() {
        let readiness = observe(observation(true, "configured_not_started", None));
        assert_eq!(readiness.state, ReadinessState::Healthy);
        assert_eq!(readiness.checks.service, Check::NotChecked);
        assert_eq!(readiness.checks.device, Check::NotChecked);
        assert_eq!(readiness.checks.license, Check::NotChecked);
        assert!(readiness.cause.contains("service, device, license"));
        let wire = serde_json::to_value(&readiness).unwrap();
        assert_eq!(wire["checks"]["license"], "not_checked");
        assert_eq!(wire["failing_check"], serde_json::Value::Null);
    }

    #[test]
    fn first_failing_check_wins_and_reported_text_is_kept() {
        let checks = Checks {
            package: Check::Pass,
            service: Check::Fail,
            device: Check::Fail,
            license: Check::Fail,
        };
        let readiness = classify("Fixture", checks, Some("  worker lost  "), Some("Do this."));
        assert_eq!(readiness.state, ReadinessState::DisconnectedService);
        assert_eq!(readiness.checks, checks);
        assert!(readiness.cause.ends_with("Reported: worker lost"));
        assert_eq!(readiness.next_action, "Do this.");
        let long = "x".repeat(REPORTED_LIMIT * 2);
        let bounded = classify("Fixture", checks, Some(&long), None);
        assert!(bounded.cause.len() < REPORTED_LIMIT + 200);
    }

    #[test]
    fn reported_text_selects_its_own_check_with_a_stated_fallback() {
        assert_eq!(failure_check("FlexLM licence denied"), Some("license"));
        assert_eq!(failure_check("No NVIDIA GPU was detected"), Some("device"));
        assert_eq!(
            failure_check("ngspice executable does not exist"),
            Some("package")
        );
        assert_eq!(failure_check("SSH connection timed out"), Some("service"));
        assert_eq!(failure_check("Conflicting selections"), None);
        // Unrecognised text: an installed owner cannot be reached; an absent one is not set up.
        assert_eq!(
            observe(observation(true, "idle", Some("Conflicting selections"))).state,
            ReadinessState::DisconnectedService
        );
        assert_eq!(
            observe(observation(
                false,
                "not_configured",
                Some("Conflicting selections")
            ))
            .state,
            ReadinessState::MissingPackage
        );
    }

    #[test]
    fn a_worker_stopped_by_its_device_or_license_reports_that_cause() {
        let device = observe(observation(
            true,
            "startup_failed",
            Some("CUDA out of memory"),
        ));
        assert_eq!(device.state, ReadinessState::UnsupportedDevice);
        assert_eq!(device.checks.service, Check::NotChecked);
        let license = observe(observation(true, "exited", Some("license denied")));
        assert_eq!(license.state, ReadinessState::LicenseUnavailable);
        // Without such a report the stopped worker is the failure.
        let stopped = observe(observation(true, "startup_failed", None));
        assert_eq!(stopped.state, ReadinessState::DisconnectedService);
        assert!(
            stopped
                .cause
                .ends_with("Reported: worker status startup_failed")
        );
    }

    #[test]
    fn direct_profile_keeps_every_legacy_key_and_adds_readiness() {
        let wire = serde_json::to_value(direct_profile("fixture", vec!["D0"], WorkerHealth::Idle))
            .unwrap();
        for key in [
            "label",
            "backend_id",
            "implementation",
            "available",
            "status",
            "installation_status",
            "service_status",
            "worker_status",
            "profile_id",
            "modes",
            "admitted_designs",
            "ready_for_execution",
            "profile_accepting_requests",
            "scientific_ready",
            "readiness_label",
            "notes",
        ] {
            assert!(!wire[key].is_null(), "{key}");
        }
        assert_eq!(wire["status"], "package_present");
        assert_eq!(wire["readiness"]["state"], "healthy");
        assert_eq!(wire["readiness"]["checks"]["device"], "not_checked");
        for state in [
            WorkerHealth::Closed,
            WorkerHealth::Exited,
            WorkerHealth::CompletionUnknown,
        ] {
            let health = direct_profile("fixture", vec!["D0"], state);
            assert_eq!(health.readiness.state, ReadinessState::DisconnectedService);
            assert_eq!(health.readiness.checks.package, Check::Pass);
        }
    }

    /// A machine that exists only in the test.
    struct FakeHost {
        command: CommandOutcome,
        variables: Vec<(&'static str, &'static str)>,
        files: Vec<&'static str>,
        listening: Vec<(&'static str, u16)>,
        connections: std::cell::Cell<usize>,
    }

    fn host(command: CommandOutcome) -> FakeHost {
        FakeHost {
            command,
            variables: Vec::new(),
            files: Vec::new(),
            listening: Vec::new(),
            connections: std::cell::Cell::new(0),
        }
    }

    fn licensed(value: &'static str) -> FakeHost {
        let mut fake = host(CommandOutcome::NotFound);
        fake.variables.push((ANSYS_LICENSE_VARIABLE, value));
        fake
    }

    impl ProbeHost for FakeHost {
        fn run(&self, program: &str, arguments: &[&str], timeout: Duration) -> CommandOutcome {
            assert_eq!(program, "nvidia-smi");
            assert_eq!(arguments, GPU_QUERY);
            assert_eq!(timeout, GPU_QUERY_TIMEOUT);
            self.command.clone()
        }
        fn env(&self, name: &str) -> Option<String> {
            self.variables
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
        fn file_exists(&self, path: &str) -> bool {
            self.files.iter().any(|file| *file == path)
        }
        fn tcp_reachable(&self, host: &str, port: u16, timeout: Duration) -> bool {
            assert_eq!(timeout, LICENSE_CONNECT_TIMEOUT);
            self.connections.set(self.connections.get() + 1);
            self.listening
                .iter()
                .any(|(name, open)| *name == host && *open == port)
        }
    }

    fn ran(code: i32, stdout: &str, stderr: &str) -> CommandOutcome {
        CommandOutcome::Ran {
            code,
            stdout: stdout.into(),
            stderr: stderr.into(),
        }
    }

    #[test]
    fn gpu_probe_parses_a_supported_device() {
        let probe = gpu_probe(&host(ran(
            0,
            "NVIDIA GeForce RTX 5090, 610.88, 32607, 12.0\r\n",
            "",
        )));
        assert_eq!(probe.outcome, GpuOutcome::Supported);
        assert_eq!(probe.check, Check::Pass);
        assert_eq!(
            probe.devices,
            [GpuDevice {
                name: "NVIDIA GeForce RTX 5090".into(),
                driver_version: "610.88".into(),
                memory_total_mib: 32607,
                compute_capability: "12.0".into(),
                supported: true,
            }]
        );
        let wire = serde_json::to_value(&probe).unwrap();
        assert_eq!(wire["schema"], GPU_PROBE_SCHEMA);
        assert_eq!(wire["outcome"], "supported");
        assert_eq!(wire["check"], "pass");
        assert_eq!(wire["required_compute_capability"], "8.9");
        // The floor itself is admitted, and a comma in the name is kept.
        let floor = interpret_gpu_query(&ran(0, "Fixture, Card, 1.0, 8192, 8.9\n", ""), None);
        assert_eq!(floor.outcome, GpuOutcome::Supported);
        assert_eq!(floor.devices[0].name, "Fixture, Card");
    }

    #[test]
    fn gpu_probe_fails_only_on_a_definite_answer() {
        let old = interpret_gpu_query(
            &ran(0, "NVIDIA GeForce RTX 3090, 560.1, 24576, 8.6\n", ""),
            None,
        );
        assert_eq!(old.outcome, GpuOutcome::Unsupported);
        assert_eq!(old.check, Check::Fail);
        assert!(old.detail.contains("8.6") && old.detail.contains("8.9"));
        assert!(!old.devices[0].supported);
        let absent = interpret_gpu_query(&CommandOutcome::NotFound, None);
        assert_eq!(absent.outcome, GpuOutcome::NoDriver);
        assert_eq!(absent.check, Check::Fail);
        let unloaded = interpret_gpu_query(
            &ran(
                9,
                "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
                "",
            ),
            None,
        );
        assert_eq!(unloaded.outcome, GpuOutcome::NoDriver);
        let none = interpret_gpu_query(&ran(6, "No devices were found\n", ""), None);
        assert_eq!(none.outcome, GpuOutcome::NoDevice);
        assert_eq!(none.check, Check::Fail);
        for hidden in ["", " -1 "] {
            let probe = interpret_gpu_query(
                &ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607, 12.0\n", ""),
                Some(hidden),
            );
            assert_eq!(probe.outcome, GpuOutcome::NoDevice);
            assert_eq!(probe.check, Check::Fail);
        }
        let visible = interpret_gpu_query(
            &ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607, 12.0\n", ""),
            Some("0"),
        );
        assert_eq!(visible.outcome, GpuOutcome::Supported);
    }

    #[test]
    fn gpu_probe_never_passes_an_answer_it_cannot_read() {
        let unreadable = [
            CommandOutcome::TimedOut,
            CommandOutcome::Failed("permission denied".into()),
            ran(
                2,
                "",
                "Field \"compute_cap\" is not a valid field to query.\n",
            ),
            ran(0, "", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607\n", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, [N/A], 12.0\n", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607, [N/A]\n", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607, 12\n", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, 0, 12.0\n", ""),
            ran(0, "NVIDIA GeForce RTX 5090, 610.88, -1, 12.0\n", ""),
            // Mixed hosts: which device a worker would take is not resolved.
            ran(0, "New, 610.88, 32607, 12.0\nOld, 610.88, 24576, 8.6\n", ""),
        ];
        for outcome in unreadable {
            let probe = interpret_gpu_query(&outcome, None);
            assert_eq!(probe.outcome, GpuOutcome::Indeterminate, "{outcome:?}");
            assert_eq!(probe.check, Check::NotChecked, "{outcome:?}");
            assert!(probe.detail.contains("not checked"), "{outcome:?}");
        }
        let refused = interpret_gpu_query(
            &ran(
                2,
                "",
                "Field \"compute_cap\" is not a valid field to query.\n",
            ),
            None,
        );
        assert!(refused.detail.contains("code 2"));
        assert!(refused.detail.contains("not a valid field"));
        assert_eq!(GpuProbe::not_run().check, Check::NotChecked);
        assert_eq!(system_gpu_probe(), GpuProbe::not_run());
        assert_eq!(system_ansys_license_probe(), LicenseProbe::not_run());
    }

    #[test]
    fn license_entries_are_parsed_per_platform() {
        let server = |host: &str, port| LicenseEntry::Server {
            host: host.into(),
            port,
        };
        assert_eq!(
            license_entries("1055@192.0.2.12; @lic-b.example ,27000@192.0.2.1", true),
            [
                server("192.0.2.12", 1055),
                server("lic-b.example", ANSYS_DEFAULT_PORT),
                server("192.0.2.1", 27000)
            ]
        );
        assert_eq!(
            license_entries("C:\\Ansys\\license.lic;1055@192.0.2.13", true),
            [
                LicenseEntry::File("C:\\Ansys\\license.lic".into()),
                server("192.0.2.13", 1055)
            ]
        );
        assert_eq!(
            license_entries("1055@192.0.2.10:/opt/ansys/license.lic", false),
            [
                server("192.0.2.10", 1055),
                LicenseEntry::File("/opt/ansys/license.lic".into())
            ]
        );
        for bad in [
            "port@192.0.2.13",
            "0@192.0.2.13",
            "70000@192.0.2.13",
            "1055@",
            "1055@192.0.2.13/x",
            "1055@192.0.2.10 b",
        ] {
            assert_eq!(
                license_entries(bad, true),
                [LicenseEntry::Malformed],
                "{bad}"
            );
        }
        assert!(license_entries(" ; , ", true).is_empty());
    }

    #[test]
    fn license_probe_reports_each_outcome_without_claiming_a_seat() {
        let unset = ansys_license_probe(&host(CommandOutcome::NotFound), true);
        assert_eq!(unset.outcome, LicenseOutcome::NotConfigured);
        assert_eq!(unset.check, Check::Fail);
        assert_eq!(
            ansys_license_probe(&licensed("  "), true).outcome,
            LicenseOutcome::NotConfigured
        );

        let mut up = licensed("1055@192.0.2.11;1055@192.0.2.24;1055@192.0.2.23");
        up.listening.push(("192.0.2.24", 1055));
        let reachable = ansys_license_probe(&up, true);
        assert_eq!(reachable.outcome, LicenseOutcome::ServerReachable);
        // Reaching the daemon is not a granted seat.
        assert_eq!(reachable.check, Check::NotChecked);
        assert_eq!(reachable.configured_servers, 3);
        assert_eq!(reachable.probed_servers, 2);
        assert_eq!(up.connections.get(), 2);

        let down = licensed("1055@192.0.2.15;1055@192.0.2.16;1055@192.0.2.17;1055@192.0.2.18;1055@192.0.2.19");
        let unreachable = ansys_license_probe(&down, true);
        assert_eq!(unreachable.outcome, LicenseOutcome::ServerUnreachable);
        assert_eq!(unreachable.check, Check::Fail);
        assert_eq!(unreachable.configured_servers, 5);
        assert_eq!(down.connections.get(), LICENSE_SERVER_LIMIT);
        assert!(
            unreachable
                .detail
                .contains("None of the 3 license server(s)")
        );

        let mut file = licensed("C:\\Ansys\\license.lic");
        assert_eq!(
            ansys_license_probe(&file, true).outcome,
            LicenseOutcome::LicenseFileMissing
        );
        assert_eq!(ansys_license_probe(&file, true).check, Check::Fail);
        file.files.push("C:\\Ansys\\license.lic");
        let present = ansys_license_probe(&file, true);
        assert_eq!(present.outcome, LicenseOutcome::LicenseFilePresent);
        assert_eq!(present.check, Check::NotChecked);
        assert_eq!(file.connections.get(), 0);

        let malformed = ansys_license_probe(&licensed("port@192.0.2.20"), true);
        assert_eq!(malformed.outcome, LicenseOutcome::Malformed);
        assert_eq!(malformed.check, Check::Fail);
        assert_eq!(malformed.malformed_entries, 1);
    }

    #[test]
    fn license_probe_never_publishes_the_server_or_path() {
        let mut fake = licensed("27001@192.0.2.14;D:\\private\\site.lic");
        for listening in [false, true] {
            if listening {
                fake.listening.push(("192.0.2.14", 27001));
            }
            let probe = ansys_license_probe(&fake, true);
            let readiness = license_readiness("Ansys HFSS license", &probe);
            let wire = format!(
                "{}{}",
                serde_json::to_string(&probe).unwrap(),
                serde_json::to_string(&readiness).unwrap()
            );
            for secret in ["192.0.2.14", "27001", "private", "site.lic"] {
                assert!(!wire.contains(secret), "{secret}");
            }
            assert!(wire.contains(ANSYS_LICENSE_VARIABLE));
            assert_eq!(probe.schema, LICENSE_PROBE_SCHEMA);
        }
    }

    #[test]
    fn license_readiness_is_unavailable_or_unchecked_never_passed() {
        let failed = license_readiness(
            "Ansys HFSS license",
            &ansys_license_probe(&licensed("1055@192.0.2.21"), true),
        );
        assert_eq!(failed.state, ReadinessState::LicenseUnavailable);
        assert_eq!(failed.failing_check, Some("license"));
        assert!(failed.cause.contains("accepted a connection"));
        let mut up = licensed("1055@192.0.2.22");
        up.listening.push(("192.0.2.22", 1055));
        let reachable = license_readiness("Ansys HFSS license", &ansys_license_probe(&up, true));
        assert_eq!(reachable.state, ReadinessState::Healthy);
        assert_eq!(reachable.checks.license, Check::NotChecked);
        assert_eq!(reachable.checks.device, Check::NotApplicable);
        assert!(reachable.cause.contains("package, service, license"));
    }

    #[test]
    fn probes_drive_all_five_states_on_the_wire() {
        let good = interpret_gpu_query(
            &ran(0, "NVIDIA GeForce RTX 5090, 610.88, 32607, 12.0\n", ""),
            None,
        );
        let old = interpret_gpu_query(
            &ran(0, "NVIDIA GeForce RTX 3090, 560.1, 24576, 8.6\n", ""),
            None,
        );
        let license = license_readiness(
            "Ansys HFSS license",
            &ansys_license_probe(&host(CommandOutcome::NotFound), true),
        );
        let records = [
            harp_readiness(true, "idle", None, None, &good),
            harp_readiness(false, "not_configured", None, None, &good),
            harp_readiness(true, "exited", None, None, &good),
            harp_readiness(true, "idle", None, None, &old),
            license,
        ];
        let states: Vec<String> = records
            .iter()
            .map(|record| {
                let wire = serde_json::to_value(record).unwrap();
                assert_eq!(wire["schema"], READINESS_SCHEMA);
                wire["state"].as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(
            states,
            [
                "healthy",
                "missing_package",
                "disconnected_service",
                "unsupported_device",
                "license_unavailable"
            ]
        );
        // A probed GPU is a passed check, not an unchecked one.
        assert_eq!(records[0].checks.device, Check::Pass);
        assert_eq!(records[0].cause, "MetaHz HARP: no failing check.");
        assert!(
            records[3]
                .cause
                .contains("Reported: NVIDIA GeForce RTX 3090")
        );
    }

    #[test]
    fn harp_readiness_orders_the_gpu_probe_with_the_worker() {
        let old = interpret_gpu_query(
            &ran(0, "NVIDIA GeForce RTX 3090, 560.1, 24576, 8.6\n", ""),
            None,
        );
        // A worker that is down on a computer without a usable GPU names the GPU.
        for status in ["exited", "startup_failed", "configured_not_started"] {
            let record = harp_readiness(true, status, None, None, &old);
            assert_eq!(record.state, ReadinessState::UnsupportedDevice, "{status}");
            assert_eq!(record.checks.service, Check::NotChecked, "{status}");
        }
        // Nothing installed stays the first failure, with the device still recorded.
        let absent = harp_readiness(false, "not_configured", None, None, &old);
        assert_eq!(absent.state, ReadinessState::MissingPackage);
        assert_eq!(absent.checks.device, Check::Fail);
        assert!(!absent.cause.contains("Reported"));
        // The owner's own refusal keeps precedence and its next action.
        let unsaved = harp_readiness(
            true,
            "not_configured",
            Some("No HARP route is saved"),
            Some("Save the route."),
            &old,
        );
        assert_eq!(unsaved.state, ReadinessState::DisconnectedService);
        assert_eq!(unsaved.next_action, "Save the route.");
        assert!(unsaved.cause.ends_with("Reported: No HARP route is saved"));
        // An unreadable probe leaves the device unchecked and changes nothing else.
        let unknown = interpret_gpu_query(&CommandOutcome::TimedOut, None);
        let record = harp_readiness(true, "idle", Some("  "), None, &unknown);
        assert_eq!(record.state, ReadinessState::Healthy);
        assert_eq!(record.checks.device, Check::NotChecked);
        assert_eq!(record.checks.license, Check::NotApplicable);
        assert!(
            record
                .cause
                .contains("Not checked until a job starts: device")
        );
        assert_eq!(
            harp_readiness(true, "idle", None, None, &GpuProbe::not_run()),
            direct_profile("fixture", vec!["D0"], WorkerHealth::Idle).readiness
        );
    }
}
