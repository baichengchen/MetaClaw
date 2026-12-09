use super::*;
use std::net::TcpListener;
fn read(stream: &mut TcpStream) -> (String, Value) {
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut bytes = Vec::new();
    while !bytes.ends_with(b"\r\n\r\n") {
        let mut one = [0];
        stream.read_exact(&mut one).unwrap();
        bytes.push(one[0]);
        assert!(bytes.len() < 16384);
    }
    let text = String::from_utf8(bytes).unwrap();
    let length = text
        .lines()
        .find_map(|l| {
            l.to_ascii_lowercase()
                .strip_prefix("content-length:")
                .map(|s| s.trim().parse::<usize>().unwrap())
        })
        .unwrap_or(0);
    assert!(length < 128 * 1024);
    let mut body = vec![0; length];
    stream.read_exact(&mut body).unwrap();
    (
        text,
        if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        },
    )
}
fn response(stream: &mut TcpStream, value: Value) {
    let body = value.to_string();
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
}
#[test]
fn learning_interpretation_uses_exact_installed_model_and_bounded_data_protocol() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (header, body) = read(&mut stream);
        assert!(header.starts_with("GET /api/tags "));
        assert!(body.is_null());
        response(
            &mut stream,
            json!({"models":[{"name":"fixture:installed"}]}),
        );
        drop(stream);
        let (mut stream, _) = listener.accept().unwrap();
        let (header, body) = read(&mut stream);
        assert!(header.starts_with("POST /api/chat "));
        assert_eq!(body["model"], "fixture:installed");
        assert_eq!(body["stream"], false);
        assert_eq!(body["options"]["num_predict"], 80);
        response(
            &mut stream,
            json!({"model":"fixture:installed","done":true,"done_reason":"stop","message":{"content":"canonical_id: result.s_parameters"}}),
        );
    });
    let selection = Selection {
        provider: "ollama".into(),
        model: "fixture:installed".into(),
        base_url: base,
        remote: None,
    };
    let (raw, receipt) = interpret_data(
        &selection,
        "Fixed reviewed candidate-selection contract",
        &json!({"candidates":["result.s_parameters"]}),
        5.,
        80,
    )
    .unwrap();
    assert_eq!(raw, "canonical_id: result.s_parameters");
    assert_eq!(receipt["inference_count"], 1);
    assert_eq!(receipt["downloads"], 0);
    server.join().unwrap();
}
#[test]
fn missing_installed_model_does_not_issue_chat_or_download() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (header, _) = read(&mut stream);
        assert!(header.starts_with("GET /api/tags "));
        response(
            &mut stream,
            json!({"models":[{"name":"different:installed"}]}),
        );
    });
    let selection = Selection {
        provider: "ollama".into(),
        model: "fixture:absent".into(),
        base_url: base,
        remote: None,
    };
    assert!(interpret_data(&selection, "Fixed reviewed contract", &json!({}), 5., 80).is_err());
    server.join().unwrap();
}
