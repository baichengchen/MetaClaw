//! Original shared finite allocation. Reservation precedes native launch and an
//! unresolved attempt keeps its full timeout charge across restarts.
use super::{Config, Result, storage};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};
fn positive(v: &Value) -> bool {
    v.as_f64().is_some_and(|n| n.is_finite() && n > 0.)
}
fn timestamp(s: &str) -> bool {
    let Some((date, time)) = s.split_once('T') else {
        return false;
    };
    let d: Vec<_> = date.split('-').map(str::parse::<u32>).collect();
    if date.len() != 10 || d.len() != 3 || d.iter().any(|v| v.is_err()) {
        return false;
    }
    let (y, m, day) = (
        d[0].as_ref().unwrap(),
        d[1].as_ref().unwrap(),
        d[2].as_ref().unwrap(),
    );
    if *y == 0 || *y > 9999 || !(1..=12).contains(m) {
        return false;
    }
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    if *day == 0
        || *day
            > [
                31,
                if leap { 29 } else { 28 },
                31,
                30,
                31,
                30,
                31,
                31,
                30,
                31,
                30,
                31,
            ][*m as usize - 1]
    {
        return false;
    }
    let clock = if let Some(t) = time.strip_suffix('Z') {
        t
    } else {
        let Some(i) = time.find(['+', '-']) else {
            return false;
        };
        let offset = &time[i + 1..];
        let Some((h, m)) = offset.split_once(':') else {
            return false;
        };
        if h.len() != 2
            || m.len() != 2
            || h.parse::<u32>().map_or(true, |v| v > 23)
            || m.parse::<u32>().map_or(true, |v| v > 59)
        {
            return false;
        }
        &time[..i]
    };
    let clock = if let Some((c, f)) = clock.split_once('.') {
        if f.is_empty() || !f.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        c
    } else {
        clock
    };
    let t: Vec<_> = clock.split(':').collect();
    t.len() == 3
        && t.iter().all(|s| s.len() == 2)
        && t[0].parse::<u32>().is_ok_and(|v| v < 24)
        && t[1].parse::<u32>().is_ok_and(|v| v < 60)
        && t[2].parse::<u32>().is_ok_and(|v| v < 60)
}
pub fn plan(config: &Config) -> Result<Value> {
    let p = storage::yaml(&config.allocation_plan, 128 << 10)?;
    if p["schema"] != "metahz.rfic-amplifier-run-plan/v1"
        || p["project_id"] != metaclaw_amplifier::source::reference()["project"]["project_id"]
        || p["ownership"].as_str().is_none_or(|s| s.trim().is_empty())
        || p["recorded_at"].as_str().is_none_or(|s| !timestamp(s))
        || p["limits"]["aggregate_native_runs"]
            .as_u64()
            .is_none_or(|n| n == 0 || n > 16384)
        || !positive(&p["limits"]["aggregate_native_seconds"])
    {
        return Err("Invalid explicit amplifier allocation".into());
    }
    for family in ["circuit", "nonlinear", "em"] {
        let l = &p["limits"][family];
        if l["maximum_runs"].as_u64().is_none()
            || [
                "timeout_seconds",
                "memory_bytes",
                "artifact_bytes",
                "threads",
            ]
            .iter()
            .any(|k| l[k].as_u64().is_none_or(|n| n == 0))
        {
            return Err("Invalid amplifier family allocation".into());
        }
        if family != "em"
            && (l["threads"] != 2
                || l["timeout_seconds"].as_u64().unwrap() > 3600
                || !(32 << 20..=4u64 << 30).contains(&l["memory_bytes"].as_u64().unwrap())
                || l["artifact_bytes"].as_u64().unwrap() > 512 << 20)
        {
            return Err("Amplifier allocation exceeds supported execution bounds".into());
        }
    }
    Ok(p)
}
fn entries(root: &Path) -> Result<Vec<Value>> {
    storage::safe(root)?;
    let mut out = vec![];
    let mut total = 0u64;
    for entry in fs::read_dir(root).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if p.extension().is_none_or(|s| s != "yaml") {
            continue;
        }
        if out.len() >= 16384 {
            return Err("Amplifier ledger entry bound exceeded".into());
        }
        storage::safe(&p)?;
        total = total
            .checked_add(fs::metadata(&p).map_err(|e| e.to_string())?.len())
            .ok_or("Ledger size overflow")?;
        if total > 64 << 20 {
            return Err("Amplifier ledger exceeds bounded inventory bytes".into());
        }
        let v = storage::yaml(&p, 128 << 10)?;
        if v["schema"] != "metahz.rfic-amplifier-native-ledger/v1"
            || !["circuit", "nonlinear", "em"].contains(&v["family"].as_str().unwrap_or_default())
            || !positive(&v["timeout_seconds"])
        {
            return Err("Invalid retained amplifier ledger entry".into());
        }
        if !v["elapsed_seconds"].is_null()
            && v["elapsed_seconds"]
                .as_f64()
                .is_none_or(|n| !n.is_finite() || n < 0.)
        {
            return Err("Invalid amplifier elapsed charge".into());
        }
        out.push(json!({"family":v["family"],"timeout_seconds":v["timeout_seconds"],"elapsed_seconds":v["elapsed_seconds"],"status":v["status"],"cleanup_verified":v["cleanup_verified"]}));
    }
    Ok(out)
}
pub fn remaining(config: &Config) -> Result<Value> {
    let p = plan(config)?;
    let rows = entries(&config.allocation_ledger)?;
    remaining_rows(&p, &rows)
}
fn remaining_rows(p: &Value, rows: &[Value]) -> Result<Value> {
    let seconds = rows.iter().try_fold(0., |sum, r| {
        // New unknown completion cannot return time to the allocation. Old
        // original receipts retain their original elapsed accounting contract.
        let v = if r["cleanup_verified"] == false || r["status"] == "running" {
            &r["timeout_seconds"]
        } else if r["elapsed_seconds"].is_number() {
            &r["elapsed_seconds"]
        } else {
            &r["timeout_seconds"]
        };
        v.as_f64()
            .map(|v| sum + v)
            .ok_or("Invalid ledger time charge")
    })?;
    let seconds = (p["limits"]["aggregate_native_seconds"].as_f64().unwrap() - seconds).max(0.);
    let runs = p["limits"]["aggregate_native_runs"]
        .as_u64()
        .unwrap()
        .saturating_sub(rows.len() as u64);
    let mut families = serde_json::Map::new();
    for family in ["circuit", "nonlinear", "em"] {
        let l = &p["limits"][family];
        let n = l["maximum_runs"]
            .as_u64()
            .unwrap()
            .saturating_sub(rows.iter().filter(|r| r["family"] == family).count() as u64);
        families.insert(family.into(),json!({"runs_remaining":n,"allowed":n>0&&runs>0&&seconds>=l["timeout_seconds"].as_f64().unwrap()}));
    }
    Ok(
        json!({"aggregate_runs_remaining":runs,"aggregate_seconds_remaining":seconds,"families":families}),
    )
}
struct Lock {
    path: PathBuf,
    file: Option<File>,
}
impl Drop for Lock {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = fs::remove_file(&self.path);
    }
}
pub fn reserve(config: &Config, family: &str, run: &Path) -> Result<(PathBuf, Value)> {
    storage::safe(&config.allocation_ledger)?;
    let path = config.allocation_ledger.join(".ledger.lock");
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .map_err(|_| "Shared amplifier ledger is busy; no native run started")?;
    file.write_all(std::process::id().to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    let _lock = Lock {
        path,
        file: Some(file),
    };
    let p = plan(config)?;
    let r = remaining_rows(&p, &entries(&config.allocation_ledger)?)?;
    if !["circuit", "nonlinear"].contains(&family) || r["families"][family]["allowed"] != true {
        return Err("Explicit native amplifier allocation is exhausted".into());
    }
    let id = storage::id()?;
    let receipt = json!({"schema":"metahz.rfic-amplifier-native-ledger/v1","ledger_id":id,"family":family,
        "case":if family=="circuit"{"amplifier_dc_ac"}else{"amplifier_transient_sweep"},"engine":"ngspice","run_directory":run,
        "started_at":storage::now()?,"timeout_seconds":p["limits"][family]["timeout_seconds"],"limits":p["limits"][family],
        "status":"running","parent_pid":std::process::id(),"cleanup_verified":false});
    let path = config.allocation_ledger.join(format!("{id}.yaml"));
    storage::save_yaml(&path, &receipt, false)?;
    Ok((path, receipt))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_timezone_and_calendar_are_required() {
        for good in [
            "2026-10-13T16:59:10.001Z",
            "2024-02-29T23:59:59-07:00",
            "2026-10-13T00:00:00+00:00",
        ] {
            assert!(timestamp(good), "{good}");
        }
        for bad in [
            "badTZ",
            "2026-02-29T23:00:00Z",
            "2026-10-13T24:00:00Z",
            "2026-10-13T00:00:00",
            "2026-10-13T00:00:00+25:00",
        ] {
            assert!(!timestamp(bad), "{bad}");
        }
    }
    #[test]
    fn unresolved_attempt_keeps_timeout_and_failed_attempt_keeps_count() {
        let limits = json!({"maximum_runs":2,"timeout_seconds":10});
        let p = json!({"limits":{"aggregate_native_runs":3,"aggregate_native_seconds":30,"circuit":limits,"nonlinear":limits,"em":limits}});
        let mut rows = vec![
            json!({"family":"circuit","timeout_seconds":10,"elapsed_seconds":1,"status":"process_completed","cleanup_verified":false}),
        ];
        let r = remaining_rows(&p, &rows).unwrap();
        assert_eq!(r["aggregate_seconds_remaining"], 20.);
        assert_eq!(r["aggregate_runs_remaining"], 2);
        rows[0]["cleanup_verified"] = json!(true);
        assert_eq!(
            remaining_rows(&p, &rows).unwrap()["aggregate_seconds_remaining"],
            29.
        );
        rows.push(json!({"family":"circuit","timeout_seconds":10,"elapsed_seconds":0.2,"status":"failed_or_interrupted","cleanup_verified":true}));
        let r = remaining_rows(&p, &rows).unwrap();
        assert_eq!(r["families"]["circuit"]["allowed"], false);
        assert_eq!(r["aggregate_runs_remaining"], 1);
        assert_eq!(r["families"]["nonlinear"]["allowed"], true);
    }
}
