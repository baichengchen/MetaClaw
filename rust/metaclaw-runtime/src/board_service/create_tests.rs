//! One board of record (WEB-041): the host side of the two create routes.
//! No worker runs here; what the worker does with an admitted body is covered
//! by `python/metaclaw_board/tests/test_board_of_record.py`.
use super::*;

const EMPTY: &[u8] =
    br#"{"schema":"metaclaw.board-empty/1","name":"amp board","width_mm":40,"height_mm":25}"#;
const DRAFT: &[u8] = br#"{"schema":"metaclaw.board-draft/1","outline_mm":[[0,0],[30,0],[30,12],[0,12]]}"#;

fn message(reply: &Reply) -> String {
    let value: Value = serde_json::from_slice(&reply.body).unwrap();
    value["error"].as_str().unwrap().to_owned()
}

#[test]
fn create_routes_are_board_routes_and_only_those_two() {
    assert_eq!(CREATE_EMPTY_ROUTE, format!("{PREFIX}boards/create-empty"));
    assert_eq!(CREATE_FROM_DRAFT_ROUTE, format!("{PREFIX}boards/create-from-draft"));
    assert_eq!(create_route(CREATE_EMPTY_ROUTE), Some(CREATE_EMPTY_ROUTE));
    assert_eq!(create_route(CREATE_FROM_DRAFT_ROUTE), Some(CREATE_FROM_DRAFT_ROUTE));
    assert_eq!(
        create_route(&format!("{CREATE_EMPTY_ROUTE}?x=1")),
        Some(CREATE_EMPTY_ROUTE)
    );
    for other in [
        "/api/board/boards",
        "/api/board/boards/create",
        "/api/board/boards/create-empty/",
        "/api/board/boards/0123456789abcdef01234567/create-empty",
        "/api/geometry/models/create-empty",
    ] {
        assert_eq!(create_route(other), None, "{other}");
    }
    // A board id is 24 hexadecimal characters; neither route name is one.
    for route in [CREATE_EMPTY_ROUTE, CREATE_FROM_DRAFT_ROUTE] {
        let leaf = route.rsplit('/').next().unwrap();
        assert!(leaf.len() != 24 || !leaf.bytes().all(|b| b.is_ascii_hexdigit()));
    }
}

#[test]
fn host_refuses_a_malformed_create_request_before_the_worker_is_asked() {
    // No worker is configured: a 4xx here was decided by the host alone.
    let mut service = Service::new(None);
    let cases: [(&str, &str, &[u8], u16, &str); 6] = [
        ("GET", "application/json", b"", 405, "POST only"),
        ("PUT", "application/json", EMPTY, 405, "POST only"),
        ("POST", "application/octet-stream", EMPTY, 415, "application/json"),
        ("POST", "", EMPTY, 415, "application/json"),
        ("POST", "application/json", b"[1,2]", 400, "must be a JSON object"),
        ("POST", "application/json; charset=utf-8", b"{not json", 400, "must be a JSON object"),
    ];
    for route in [CREATE_EMPTY_ROUTE, CREATE_FROM_DRAFT_ROUTE] {
        for (method, content_type, body, status, text) in cases {
            let reply = service.request(method, route, content_type, body);
            assert_eq!(reply.status, status, "{method} {content_type}");
            assert!(message(&reply).contains(text), "{}", message(&reply));
        }
        let large = vec![b' '; MAX_CREATE_BYTES + 1];
        let reply = service.request("POST", route, "application/json", &large);
        assert_eq!(reply.status, 413);
        assert!(message(&reply).contains("Board draft is too large"));
    }
    const { assert!(MAX_CREATE_BYTES < MAX_REQUEST_BYTES) };
}

#[test]
fn an_admitted_create_request_goes_to_the_worker_and_is_never_answered_by_the_host() {
    // Without a worker the admitted request is a 503, not a board: the host
    // holds no board of its own and never invents a reply.
    let mut service = Service::new(None);
    for reply in [
        service.create_empty_board(EMPTY),
        service.create_board_from_draft(DRAFT),
        service.request("POST", CREATE_EMPTY_ROUTE, "Application/JSON; charset=utf-8", EMPTY),
    ] {
        assert_eq!(reply.status, 503, "{}", message(&reply));
        assert!(message(&reply).contains("worker unavailable"));
    }
    // The upload route is unchanged by the create checks.
    let upload = service.request("POST", &format!("{PREFIX}boards"), "application/octet-stream", b"(kicad_pcb)");
    assert_eq!(upload.status, 503);
}
