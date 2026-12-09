//! Bounded status waits and numerical worker wakeups on the Studio loop.
use super::API;
use std::{
    sync::{Arc, Weak, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};
use tiny_http::{Request, Server};

pub(super) const MAX_WAIT_MS: u64 = 10_000;
pub(super) const MAX_WAITERS: usize = 16;

pub(super) fn is_status_path(path: &str) -> bool {
    path.strip_prefix(API).and_then(|p| p.strip_prefix("/jobs/"))
        .is_some_and(crate::studio_history::valid_id)
}

pub(super) fn json_status(value: &serde_json::Value) -> (u16, Vec<u8>) {
    fn bounded(value: &serde_json::Value, depth: usize, nodes: &mut usize) -> bool {
        *nodes += 1;
        if depth > 64 || *nodes > 100_000 { return false; }
        match value {
            serde_json::Value::Array(values) =>
                values.iter().all(|v| bounded(v, depth + 1, nodes)),
            serde_json::Value::Object(values) => {
                *nodes += values.len();
                *nodes <= 100_000 && values.values().all(|v| bounded(v, depth + 1, nodes))
            }
            _ => true,
        }
    }
    if bounded(value, 0, &mut 0)
        && let Ok(bytes) = serde_json::to_vec(value)
        && bytes.len() <= 16 << 20
    {
        return (200, bytes);
    }
    (422, br#"{"error":"Job status exceeds response limit","code":"response_limit","result_preserved":true}"#.to_vec())
}

pub(super) fn status_wait(url: &str) -> Option<(&str, &str, Duration)> {
    let (path, query) = url.split_once('?')?;
    let job = path.strip_prefix(API)?.strip_prefix("/jobs/")?;
    let ms = query.strip_prefix("wait_ms=")?;
    if !crate::studio_history::valid_id(job)
        || ms.is_empty() || ms.len() > 5 || !ms.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let ms = ms.parse::<u64>().ok()?;
    (ms <= MAX_WAIT_MS).then(|| (path, job, Duration::from_millis(ms)))
}

pub(super) struct Pending {
    pub request: Request,
    pub job: String,
    pub expires: Instant,
}

impl Pending {
    pub fn ready(&self, active: Option<&str>, now: Instant) -> bool {
        active != Some(&self.job) || now >= self.expires
    }
}

pub(super) struct WorkerWake {
    server: Weak<Server>,
    queued: AtomicBool,
}

impl WorkerWake {
    pub fn new(server: &Arc<Server>) -> Self {
        Self { server: Arc::downgrade(server), queued: AtomicBool::new(false) }
    }

    pub fn notify(&self) {
        if !self.queued.swap(true, Ordering::AcqRel) && let Some(server) = self.server.upgrade() {
            server.unblock();
        }
    }

    // Clear the coalescing latch before inspecting the worker queue. An event
    // racing the drain either becomes visible to it or queues another wake.
    pub fn before_drain(&self) {
        self.queued.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_wait_only_accepts_one_bounded_query_on_a_job_status_path() {
        let job = "a".repeat(32);
        let path = format!("{API}/jobs/{job}");
        let url = format!("{path}?wait_ms=10000");
        assert_eq!(status_wait(&url), Some((path.as_str(), job.as_str(), Duration::from_secs(10))));
        for bad in ["", "?wait_ms=", "?wait_ms=10001", "?wait_ms=+1",
            "?wait_ms=1&wait_ms=2", "?other=1", "/cancel?wait_ms=1", "/fields?wait_ms=1"] {
            assert!(status_wait(&format!("{path}{bad}")).is_none(), "{bad}");
        }
        assert!(status_wait(&format!("{API}/jobs/invalid?wait_ms=1")).is_none());
    }

    #[test]
    fn compact_job_json_is_exact_and_bounded() {
        let job = serde_json::json!({"status":"succeeded","result":[1.5,-2.5]});
        let (status, body) = json_status(&job);
        assert_eq!(status, 200);
        assert_eq!(body, serde_json::to_vec(&job).unwrap());
        assert_eq!(json_status(&serde_json::Value::Array(vec![serde_json::Value::Null; 100_001])).0, 422);
    }

    #[test]
    fn queued_worker_wake_unblocks_an_idle_http_receive() {
        let server = Arc::new(Server::http("127.0.0.1:0").unwrap());
        let wake = WorkerWake::new(&server);
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        crate::worker_stream::forward_events_with_notify(
            std::io::Cursor::new(b"{\"event\":\"result\"}\n"), tx, || wake.notify(),
        );
        let start = Instant::now();
        assert!(server.recv_timeout(Duration::from_secs(2)).unwrap().is_none());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(rx.try_recv().unwrap()["event"], "result");
        assert_eq!(rx.try_recv().unwrap()["event"], "connection_lost");
    }
}
