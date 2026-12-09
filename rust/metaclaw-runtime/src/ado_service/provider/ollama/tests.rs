use super::*;
use std::{
    io::{Read, Write},
    net::TcpListener,
    thread,
    time::Duration,
};

fn selection() -> Selection {
    Selection {
        provider: "ollama".into(),
        model: "software-fixture:1".into(),
        base_url: "http://127.0.0.1:11434".into(),
        remote: None,
    }
}
fn request() -> ModelRequest {
    ModelRequest {
        system: "Exact system text".into(),
        user: "Exact user text".into(),
        seed: 7,
        context_tokens: CONTEXT,
        output_tokens: OUTPUT,
    }
}
fn response() -> Value {
    json!({"model":"software-fixture:1","done":true,"done_reason":"stop","message":{"role":"assistant","content":"{}"},"prompt_eval_count":1400,"eval_count":32})
}
#[test]
fn terminal_requires_real_exact_counters_and_provider() {
    let accepted = terminal(
        &selection(),
        &request(),
        response(),
        json!({"software_fixture":true}),
        0.1,
    )
    .unwrap();
    assert_eq!((accepted.prompt_tokens, accepted.output_tokens), (1400, 32));
    assert_eq!(accepted.receipt["request_policy"]["truncate"], false);
    for (key, value) in [
        ("prompt_eval_count", Value::Null),
        ("eval_count", json!(0)),
        ("eval_count", json!(201)),
        ("prompt_eval_count", json!(CONTEXT - 100)),
        ("done", json!(false)),
        ("model", json!("other")),
        ("truncated", json!(true)),
        ("shifted", json!(true)),
    ] {
        let mut changed = response();
        changed[key] = value;
        assert!(
            terminal(&selection(), &request(), changed, Value::Null, 0.1).is_err(),
            "{key}"
        );
    }
    let mut changed = response();
    changed["done_reason"] = json!("length");
    let ended = terminal(&selection(), &request(), changed, Value::Null, 0.1).unwrap();
    assert!(
        metaclaw_ado::reply::validate(&ended.content, &ended.done_reason, &Default::default())
            .is_err()
    );
}
#[test]
fn unavailable_preflight_is_not_zero_and_unknown_close_is_not_server_cleanup() {
    let mut p = OllamaModel::new(selection());
    p.warmed = true;
    let stop = AtomicBool::new(false);
    let a = p
        .admit_prompt("count-1", "system", "user", 1., &stop)
        .unwrap();
    assert!(a.tokens.is_none());
    assert_eq!(serde_json::to_value(a).unwrap()["tokens"], Value::Null);
    assert!(
        p.count_prompt("count-2", "system", "user", 1., &stop)
            .is_err()
    );
    p.unknown_inference = true;
    assert!(p.select("select-1", &request(), 1., &stop).is_err());
    let close = p.close();
    assert_eq!(close["cleanup_verified"], false);
    assert_eq!(close["server_stopped"], false);
    assert_eq!(close["process_started"], false);
}

fn server(replies: Vec<Option<Value>>) -> (Selection, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut selected = selection();
    selected.base_url = format!("http://{}", listener.local_addr().unwrap());
    let handle = thread::spawn(move || {
        let mut requests = vec![];
        for reply in replies {
            let until = Instant::now() + Duration::from_secs(3);
            let mut stream = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until =>
                    {
                        thread::sleep(Duration::from_millis(2))
                    }
                    Err(e) => panic!("software fixture accept: {e}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            let mut raw = vec![];
            let mut buffer = [0; 2048];
            let (head, payload) = loop {
                let n = stream.read(&mut buffer).unwrap();
                assert!(n > 0);
                raw.extend_from_slice(&buffer[..n]);
                assert!(raw.len() < 32768);
                if let Some(end) = raw.windows(4).position(|v| v == b"\r\n\r\n") {
                    let head = std::str::from_utf8(&raw[..end]).unwrap();
                    let len = head
                        .lines()
                        .find_map(|s| s.strip_prefix("Content-Length: "))
                        .unwrap()
                        .parse::<usize>()
                        .unwrap();
                    if raw.len() == end + 4 + len {
                        break (head.to_owned(), raw[end + 4..].to_vec());
                    }
                }
            };
            requests.push(json!({"line":head.lines().next().unwrap(),"body":if payload.is_empty(){Value::Null}else{serde_json::from_slice::<Value>(&payload).unwrap()}}));
            if let Some(mut reply) = reply {
                let status = reply.as_object_mut().unwrap().remove("__http_status").and_then(|v|v.as_u64()).unwrap_or(200);
                let body = serde_json::to_vec(&reply).unwrap();
                write!(
                    stream,
                    "HTTP/1.1 {status} Fixture\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(&body).unwrap();
            } else {
                // Wait for the owned client's bounded cancellation/timeout.
                let n = stream.read(&mut buffer).unwrap();
                assert_eq!(n, 0);
            }
        }
        requests
    });
    (selected, handle)
}

#[test]
fn complete_context_rejection_settles_only_explicit_pre_inference_failure() {
    for (status, text, settled) in [
        (400, "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it", true),
        (500, "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it", false),
        (400, "out of memory", false),
        (400, "request (9000 tokens) exceeds the available context size (4096 tokens), try increasing it", false),
        (400, "request (8000 tokens) exceeds the available context size (8192 tokens), try increasing it", false),
    ] {
        let (selected, server) = server(vec![Some(json!({"version":"0.34.2"})),Some(tags()),Some(json!({"__http_status":status,"error":text}))]);
        let mut model = OllamaModel::new(selected);
        let stop = AtomicBool::new(false);
        model.warm("warm", 2., &stop).unwrap();
        assert!(model.select("select", &request(), 2., &stop).unwrap_err().contains("model_http_error"));
        let receipt = model.describe()["last_request"].clone();
        assert_eq!(receipt["http_error"]["body"]["error"], text);
        assert_eq!(receipt["prompt_tokens"], Value::Null);
        assert_eq!(model.close()["inference_completion_verified"], settled);
        assert_eq!(server.join().unwrap().len(), 3);
    }
}

#[test]
fn sixteen_target_sized_prompt_count_fits_new_context_without_truncation() {
    let mut observed = response(); observed["prompt_eval_count"] = json!(4640);
    let reply = terminal(&selection(), &request(), observed, Value::Null, 0.1).unwrap();
    assert_eq!(reply.prompt_tokens, 4640);
    assert_eq!(reply.receipt["request_policy"]["context_tokens"], 8192);
    assert_eq!(reply.receipt["request_policy"]["truncate"], false);
}
fn tags() -> Value {
    json!({"models":[{"name":"software-fixture:1"}]})
}
#[test]
fn bounded_selected_http_route_preserves_messages_options_real_counts_and_close() {
    let (selection, server) = server(vec![
        Some(json!({"version":"0.17.0"})),
        Some(tags()),
        Some(response()),
    ]);
    let mut p = OllamaModel::new(selection);
    let stop = AtomicBool::new(false);
    assert_eq!(p.warm("warm-1", 2., &stop).unwrap()["inference_count"], 0);
    let r = request();
    assert!(
        p.admit_prompt("count-1", &r.system, &r.user, 2., &stop)
            .unwrap()
            .tokens
            .is_none()
    );
    let answer = p.select("reply-1", &r, 2., &stop).unwrap();
    assert_eq!((answer.prompt_tokens, answer.output_tokens), (1400, 32));
    assert_eq!(p.close()["cleanup_verified"], true);
    let observed = server.join().unwrap();
    assert_eq!(observed.len(), 3);
    assert_eq!(observed[0]["line"], "GET /api/version HTTP/1.1");
    assert_eq!(observed[1]["line"], "GET /api/tags HTTP/1.1");
    let sent = &observed[2]["body"];
    assert_eq!(sent["messages"][0]["content"], r.system);
    assert_eq!(sent["messages"][1]["content"], r.user);
    assert_eq!(sent["format"], reply_schema());
    assert_eq!(answer.receipt["request_policy"]["format"], sent["format"]);
    assert_eq!(
        sent["options"],
        json!({"seed":7,"temperature":0.,"num_ctx":8192,"num_predict":200})
    );
    for key in ["stream", "think", "truncate", "shift"] {
        assert_eq!(sent[key], false);
    }
    assert!(
        sent.get("keep_alive").is_none(),
        "shared model lifetime must not be changed"
    );
}
#[test]
fn unsupported_server_and_cloud_alias_refuse_before_chat() {
    for (version, catalogue) in [
        ("0.16.9", None),
        (
            "0.17.0",
            Some(json!({"models":[{"name":"software-fixture:1","remote_host":"cloud.example"}]})),
        ),
    ] {
        let mut replies = vec![Some(json!({"version":version}))];
        if let Some(v) = catalogue {
            replies.push(Some(v));
        }
        let (selection, server) = server(replies);
        let mut p = OllamaModel::new(selection);
        assert!(p.warm("warm-1", 2., &AtomicBool::new(false)).is_err());
        assert_eq!(p.close()["cleanup_verified"], true);
        assert!(
            server
                .join()
                .unwrap()
                .iter()
                .all(|v| v["line"] != "POST /api/chat HTTP/1.1")
        );
    }
    for version in ["0.17", "0.17.0-dev", "garbage", "999999999999999999999.0.0"] {
        assert!(!supports_context_refusal(version));
    }
}
#[test]
fn dispatched_timeout_remains_unknown_without_retry_or_shared_server_kill() {
    let (selection, server) = server(vec![Some(json!({"version":"0.17.0"})), Some(tags()), None]);
    let mut p = OllamaModel::new(selection);
    let stop = AtomicBool::new(false);
    p.warm("warm-1", 2., &stop).unwrap();
    assert!(p.select("reply-1", &request(), 0.08, &stop).is_err());
    assert!(p.select("reply-2", &request(), 1., &stop).is_err());
    let close = p.close();
    assert_eq!(close["unknown_inference"], true);
    assert_eq!(close["cleanup_verified"], false);
    assert_eq!(server.join().unwrap().len(), 3);
}

#[test]
fn completed_but_rejected_terminal_keeps_raw_reply_and_settles_inference_ownership() {
    let mut rejected = response();
    // A terminal answer that consumed the reserved output margin still rejects.
    rejected["prompt_eval_count"] = json!(CONTEXT - 262);
    rejected["eval_count"] = json!(44);
    rejected["message"]["content"] = json!("{\"experiment_id\":\"retained-invalid\"}");
    let (selection, server) = server(vec![
        Some(json!({"version":"0.17.0"})),
        Some(tags()),
        Some(rejected.clone()),
    ]);
    let mut p = OllamaModel::new(selection);
    let stop = AtomicBool::new(false);
    p.warm("warm-1", 2., &stop).unwrap();
    assert!(
        p.select("reply-1", &request(), 2., &stop)
            .unwrap_err()
            .contains("allowance")
    );
    let receipt = p.describe()["last_request"].clone();
    assert_eq!(receipt["completion"], "observed_terminal_rejected");
    assert_eq!(receipt["terminal_response"], rejected);
    assert_eq!(receipt["prompt_tokens"], CONTEXT - 262);
    assert_eq!(receipt["output_tokens"], 44);
    assert_eq!(receipt["retryable_prompt_context"], true);
    assert!(receipt["error"].as_str().unwrap().contains("allowance"));
    assert_eq!(p.close()["inference_completion_verified"], true);
    assert_eq!(server.join().unwrap().len(), 3);
}

#[test]
fn cancellation_during_request_preserves_unknown_inference_after_socket_close() {
    let (selection, server) = server(vec![Some(json!({"version":"0.17.0"})), Some(tags()), None]);
    let mut p = OllamaModel::new(selection);
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    p.warm("warm-1", 2., &stop).unwrap();
    let signal = stop.clone();
    let cancel = thread::spawn(move || {
        thread::sleep(Duration::from_millis(40));
        signal.store(true, Ordering::Release);
    });
    let error = p.select("reply-1", &request(), 1., &stop).unwrap_err();
    assert!(error.contains("cancelled"));
    cancel.join().unwrap();
    assert_eq!(p.describe()["last_request"]["prompt_tokens"], Value::Null);
    assert_eq!(p.close()["cleanup_verified"], false);
    assert_eq!(server.join().unwrap().len(), 3);
}
