//! Host-backed resource resolution for the additive board schema only.
use super::{Result, integer};
use serde_json::{Value, json};

const MIB: u64 = 1024 * 1024;

#[derive(Clone, Copy)]
struct Host {
    physical_bytes: u64,
    logical_cpus: usize,
}

pub(super) struct Resources {
    pub memory_bytes: u64,
    pub threads: usize,
    pub report: Value,
}

pub(super) fn resolve(settings: &Value) -> Result<Resources> {
    resolve_on(settings, host()?)
}

/// Device syntax is admitted without creating a native context. Actual CUDA
/// availability and memory are checked by the queue immediately before work.
pub(super) fn device(settings: &Value) -> Result<&str> {
    let value = match settings.get("device") {
        None => "cpu",
        Some(value) => value
            .as_str()
            .ok_or("Layout device must be cpu, cuda or cuda:N")?,
    };
    crate::two_port::Device::parse(value).map_err(|error| error.to_string())?;
    Ok(value)
}

#[cfg(windows)]
fn query_output(command: &mut std::process::Command) -> Result<std::process::Output> {
    use std::{
        io::Read,
        process::Stdio,
        time::{Duration, Instant},
    };
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Cannot query host resources: {e}"))?;
    let stdout = child.stdout.take().expect("piped query stdout");
    let stderr = child.stderr.take().expect("piped query stderr");
    // Drain both pipes concurrently, with finite retention. A query that writes
    // too much loses its pipe rather than blocking indefinitely on a full pipe.
    let read = |stream: &mut dyn Read, limit: u64| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        stream
            .take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Cannot read host resource response: {e}"))?;
        if bytes.len() as u64 > limit {
            return Err("Host resource response exceeds its output limit".into());
        }
        Ok(bytes)
    };
    std::thread::scope(|scope| {
        let out = scope.spawn(move || read(&mut { stdout }, 16 * 1024));
        let err = scope.spawn(move || read(&mut { stderr }, 4 * 1024));
        let started = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) if started.elapsed() < Duration::from_secs(15) => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                state => {
                    let reason = match state {
                        Ok(None) => "Host resource query exceeded 15 seconds".into(),
                        Err(error) => format!("Cannot wait for host resource query: {error}"),
                        Ok(Some(_)) => unreachable!(),
                    };
                    let killed = child.kill();
                    let waited = child.wait();
                    break Err(format!("{reason}; terminate: {killed:?}; wait: {waited:?}"));
                }
            }
        };
        // Explicit joins preserve owned-reader completion even on timeout.
        let stdout = out
            .join()
            .map_err(|_| "Host resource stdout reader panicked")?;
        let stderr = err
            .join()
            .map_err(|_| "Host resource stderr reader panicked")?;
        Ok(std::process::Output {
            status: status?,
            stdout: stdout?,
            stderr: stderr?,
        })
    })
}

fn resolve_on(settings: &Value, host: Host) -> Result<Resources> {
    if host.physical_bytes < 64 * MIB || host.logical_cpus == 0 {
        return Err("Host physical memory or logical CPU count is unavailable".into());
    }
    let requested_mb = integer(&settings["memory_limit_mb"], 0, u64::MAX)?;
    let resolved_mb = if requested_mb == 0 {
        // Round down to whole MiB, retaining at least a ten-percent reserve.
        (host.physical_bytes - host.physical_bytes.div_ceil(10)) / MIB
    } else {
        requested_mb
    };
    let memory_bytes = resolved_mb
        .checked_mul(MIB)
        .filter(|bytes| *bytes <= host.physical_bytes)
        .ok_or_else(|| {
            format!(
                "Requested memory budget {requested_mb} MiB exceeds host physical memory {} bytes",
                host.physical_bytes
            )
        })?;
    if resolved_mb < 64 {
        return Err("Memory budget must be zero (automatic) or at least 64 MiB".into());
    }
    let requested_threads = integer(&settings["cpu_threads"], 0, usize::MAX as u64)?;
    let threads = if requested_threads == 0 {
        host.logical_cpus
    } else {
        requested_threads as usize
    };
    let requested_parallel = settings
        .get("parallel_runs")
        .map(|v| integer(v, 0, usize::MAX as u64))
        .transpose()?
        .unwrap_or(0);
    let parallel_runs = if requested_parallel == 0 {
        (host.logical_cpus / threads).max(1)
    } else {
        requested_parallel as usize
    };
    Ok(Resources {
        memory_bytes,
        threads,
        report: json!({
            "host_physical_memory_bytes": host.physical_bytes,
            "host_logical_cpus": host.logical_cpus,
            "memory_limit_mb_requested": requested_mb,
            "memory_limit_mb_resolved": resolved_mb,
            "memory_limit_bytes_resolved": memory_bytes,
            "cpu_threads_requested": requested_threads,
            "cpu_threads_resolved": threads,
            "threads_per_run": threads,
            "parallel_runs_requested": requested_parallel,
            "parallel_runs_resolved": parallel_runs,
        }),
    })
}

#[cfg(windows)]
fn host() -> Result<Host> {
    use std::os::windows::process::CommandExt;
    use std::sync::OnceLock;
    // The HARP crate forbids unsafe code. Query the host's .NET/registry inventory in a
    // hidden, noninteractive child instead of adding FFI or a dependency. Unlike
    // available_parallelism(), this reports all Windows processor groups.
    static HOST: OnceLock<Result<Host>> = OnceLock::new();
    HOST.get_or_init(|| {
        let output = query_output(std::process::Command::new("powershell.exe")
            .args([
                "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
                r"$ErrorActionPreference='Stop'; Add-Type -AssemblyName Microsoft.VisualBasic; $info=New-Object Microsoft.VisualBasic.Devices.ComputerInfo; [pscustomobject]@{TotalPhysicalMemory=$info.TotalPhysicalMemory; NumberOfLogicalProcessors=(Get-ChildItem -LiteralPath 'Registry::HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor').Count} | ConvertTo-Json -Compress",
            ])
            .creation_flags(0x08000000))?; // CREATE_NO_WINDOW
        if !output.status.success() {
            return Err(format!("Host resource query failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()));
        }
        let value: Value = serde_json::from_slice(&output.stdout)
            .map_err(|e| format!("Invalid host resource response: {e}"))?;
        let physical_bytes = value["TotalPhysicalMemory"].as_u64()
            .ok_or("Host physical memory is unavailable")?;
        let logical_cpus = value["NumberOfLogicalProcessors"].as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or("Host logical CPU count is unavailable")?;
        Ok(Host { physical_bytes, logical_cpus })
    }).clone()
}

#[cfg(target_os = "linux")]
fn host() -> Result<Host> {
    let memory = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| format!("Cannot read host physical memory: {e}"))?;
    let stat = std::fs::read_to_string("/proc/stat")
        .map_err(|e| format!("Cannot read host logical CPUs: {e}"))?;
    linux_inventory(&memory, &stat)
}

#[cfg(any(target_os = "linux", test))]
fn linux_inventory(memory: &str, stat: &str) -> Result<Host> {
    let physical_bytes = memory
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            if fields.next()? != "MemTotal:" {
                return None;
            }
            let kb = fields.next()?.parse::<u64>().ok()?;
            (fields.next()? == "kB")
                .then(|| kb.checked_mul(1024))
                .flatten()
        })
        .ok_or("Host MemTotal is missing or invalid")?;
    let logical_cpus = stat
        .lines()
        .filter(|line| {
            line.split_whitespace()
                .next()
                .and_then(|s| s.strip_prefix("cpu"))
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        })
        .count();
    Ok(Host {
        physical_bytes,
        logical_cpus,
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
fn host() -> Result<Host> {
    Err("Board host resource discovery supports Windows and Linux".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_resources_resolve_zeros_from_host_without_fixed_caps() {
        for cpus in [24, 112] {
            let host = Host {
                physical_bytes: 767 * 1024 * MIB + 123,
                logical_cpus: cpus,
            };
            let resolved = resolve_on(&json!({"memory_limit_mb":0,"cpu_threads":0}), host).unwrap();
            assert_eq!(resolved.threads, cpus);
            assert_eq!(resolved.memory_bytes, 706867 * MIB);
            assert!(
                host.physical_bytes - resolved.memory_bytes >= host.physical_bytes.div_ceil(10)
            );
            let explicit =
                resolve_on(&json!({"memory_limit_mb":131072,"cpu_threads":112}), host).unwrap();
            assert_eq!(explicit.memory_bytes, 131072 * MIB);
            assert_eq!(explicit.threads, 112);
        }
    }

    #[test]
    fn board_resources_refuse_physical_overflow_and_invalid_budgets() {
        let host = Host {
            physical_bytes: 128 * MIB,
            logical_cpus: 24,
        };
        for value in [json!(129), json!(u64::MAX)] {
            assert!(
                resolve_on(&json!({"memory_limit_mb":value,"cpu_threads":1}), host)
                    .err()
                    .unwrap()
                    .contains("exceeds host physical memory")
            );
        }
        for value in [json!(-1), json!(1.5), json!(63)] {
            assert!(resolve_on(&json!({"memory_limit_mb":value,"cpu_threads":1}), host).is_err());
        }
        assert!(resolve_on(&json!({"memory_limit_mb":64,"cpu_threads":1.5}), host).is_err());
        assert!(resolve_on(&json!({"memory_limit_mb":64,"cpu_threads":-1}), host).is_err());
    }

    #[test]
    fn parallel_runs_share_the_resolved_thread_budget_without_fixed_caps() {
        let host = Host {
            physical_bytes: 128 * MIB,
            logical_cpus: 112,
        };
        for (threads, parallel) in [(4, 28), (8, 14), (16, 7), (112, 1), (200, 1)] {
            let resources = resolve_on(
                &json!({
                    "memory_limit_mb":0, "cpu_threads":threads, "parallel_runs":0
                }),
                host,
            )
            .unwrap();
            assert_eq!(resources.report["threads_per_run"], threads);
            assert_eq!(resources.report["parallel_runs_resolved"], parallel);
        }
        let explicit = resolve_on(
            &json!({
                "memory_limit_mb":0, "cpu_threads":16, "parallel_runs":100_000
            }),
            host,
        )
        .unwrap();
        assert_eq!(explicit.report["parallel_runs_resolved"], 100_000);
        for invalid in [json!(-1), json!(1.5), json!(null), json!(true)] {
            assert!(
                resolve_on(
                    &json!({
                        "memory_limit_mb":0, "cpu_threads":16, "parallel_runs":invalid
                    }),
                    host
                )
                .is_err()
            );
        }
    }

    #[test]
    fn board_host_resources_are_available() {
        let host = host().unwrap();
        assert!(host.physical_bytes >= 64 * MIB);
        assert!(host.logical_cpus > 0);
    }

    #[test]
    fn linux_inventory_counts_all_logical_cpus_and_checks_memory() {
        let stat = format!(
            "cpu 0 0 0\n{}intr 0\n",
            (0..24)
                .map(|cpu| format!("cpu{cpu} 0 0 0\n"))
                .collect::<String>()
        );
        let host = linux_inventory("MemTotal: 1000000 kB\nMemFree: 200000 kB\n", &stat).unwrap();
        assert_eq!(host.physical_bytes, 1_024_000_000);
        assert_eq!(host.logical_cpus, 24);
        for memory in [
            "MemFree: 100 kB",
            "MemTotal: 18446744073709551615 kB",
            "MemTotal: 100 MB",
        ] {
            assert!(linux_inventory(memory, &stat).is_err());
        }
        let host = linux_inventory("MemTotal: 1000000 kB", "cpu 0 0\ncpuX 0 0\nintr 0").unwrap();
        assert!(resolve_on(&json!({"memory_limit_mb":0,"cpu_threads":0}), host).is_err());
    }
}
