//! Paired CPU-only VNA requests. The first request starts one processing thread.
use super::ReplyFrame;
use crate::filter_designer_service::Reply;
use serde_json::json;
use std::{collections::BTreeMap, io::Read, sync::mpsc, thread};
use tiny_http::Request;

mod payload;
#[cfg(test)]
mod tests;

pub(super) const PREFIX: &str = "/api/vna/";
const MAX_BYTES: usize = 16 << 20;

fn response(status: u16, content_type: &str, body: Vec<u8>) -> Reply {
    Reply {
        status,
        content_type: content_type.into(),
        body,
        headers: BTreeMap::new(),
    }
}

fn error(status: u16, message: &str) -> Reply {
    response(
        status,
        "application/json",
        json!({"kind":"VnaError","error":message})
            .to_string()
            .into_bytes(),
    )
}

fn http(request: &mut Request) -> Reply {
    let export = match request.url().split('?').next() {
        Some("/api/vna/analyze") => false,
        Some("/api/vna/export-touchstone") => true,
        _ => return error(404, "Unknown VNA route"),
    };
    if request.method() != &tiny_http::Method::Post {
        return error(405, "VNA requests require POST");
    }
    if request.body_length().is_some_and(|n| n > MAX_BYTES) {
        return error(413, "VNA input exceeds 16 MiB");
    }
    let mut body = Vec::new();
    if request
        .as_reader()
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut body)
        .is_err()
    {
        return error(400, "Could not read VNA request");
    }
    if body.len() > MAX_BYTES {
        return error(413, "VNA input exceeds 16 MiB");
    }
    let payload = match serde_json::from_slice::<payload::Request>(&body) {
        Ok(payload) => payload,
        Err(e) => return error(400, &e.to_string()),
    };
    payload
        .execute(export)
        .unwrap_or_else(|e| error(422, &e.to_string()))
}

type Job = (Request, ReplyFrame);

pub(super) struct Worker {
    sender: mpsc::SyncSender<Job>,
    thread: thread::JoinHandle<()>,
}

impl Worker {
    fn start() -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel::<Job>(1);
        let thread = thread::Builder::new().name("vna".into()).spawn(move || {
            for (mut request, frame) in receiver {
                let reply = http(&mut request);
                frame.respond(request, reply);
            }
        })?;
        Ok(Self { sender, thread })
    }

    pub(super) fn close(self) {
        drop(self.sender);
        let _ = self.thread.join();
    }
}

pub(super) fn submit(worker: &mut Option<Worker>, request: Request, frame: ReplyFrame) {
    if worker.is_none() {
        *worker = Worker::start().ok();
    }
    let Some(active) = worker else {
        frame.respond(request, error(503, "Cannot start VNA processing thread"));
        return;
    };
    match active.sender.try_send((request, frame)) {
        Ok(()) => {}
        Err(mpsc::TrySendError::Full((request, frame))) => {
            frame.respond(request, error(503, "VNA request queue is full"));
        }
        Err(mpsc::TrySendError::Disconnected((request, frame))) => {
            if let Some(finished) = worker.take() {
                finished.close();
            }
            frame.respond(request, error(503, "VNA processing thread exited"));
        }
    }
}
