//! CIR-004 host binding of the optional `deembed` block, with the stub worker.
//! No solve runs: the stub copies its input and a prepared result. These cases
//! show transport, refusal before start and readback, not de-embedding itself.
use super::*;

const SCHEMAS: [&str; 3] = [
    "metahz.layout-em-input/1",
    "metahz.layout-em-input/2",
    "metahz.layout-em-input/4",
];

fn advertise(fixture: &Fixture, schemas: &[&str]) {
    fixture.schemas(&SCHEMAS);
    let path = fixture.root.join("capabilities.json");
    let mut caps: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    caps["deembed"] = json!({"schema":"metaclaw.layout-em-deembed/1","input_field":"deembed",
        "input_schemas":schemas,"result_field":"deembed","raw_s":"s",
        "statuses":["applied","refused"]});
    fixture.capabilities(caps);
}
fn port(id: &str, toward: &str) -> Value {
    json!({"id":id,"toward":toward,"shift_mm":1.0,"feed_bounds_mm":[0.0,4.0,-0.5,0.5],
        "line":{"z0_ohms":50.0,"eps_eff":1.87,"loss_db_per_m":0.0}})
}
fn block() -> Value {
    json!({"schema":"metaclaw.layout-em-deembed/1","passivity_tolerance":0.001,
        "ports":[port("P1","+x"),port("P2","-x")]})
}
fn deembed_request(schema: &str) -> Value {
    json!({"schema":"metaclaw.layout-em-request/1","input":{"schema":schema,
        "settings":{"max_wall_s":600.0,"device":"cpu"},
        "ports":[{"id":"P1","axis":"x"},{"id":"P2","axis":"x"}],
        "deembed":block()}})
}
fn applied() -> Value {
    json!({"status":"applied","raw_s":"s","passivity_tolerance":0.001,
        "s":[[[[0.0,0.0],[0.5,-0.25]],[[0.5,-0.25],[0.0,0.0]]]],
        "max_singular_value":[0.5590169943749475],"reference_planes":[{"id":"P1"},{"id":"P2"}]})
}
fn dataset(deembed: Option<Value>) -> Value {
    let mut dataset = json!({"schema":"metahz.layout-em-dataset/2","resources":{},
        "s":[[[[0.1,0.0],[0.9,0.0]],[[0.9,0.0],[0.1,0.0]]]]});
    if let Some(deembed) = deembed {
        dataset["deembed"] = deembed;
    }
    dataset
}
fn run(service: &mut Service, fixture: &Fixture, id: &str, request: &Value, data: Value) -> Value {
    fixture.result_dataset(request, data);
    let row = submit(service, id, request.clone()).unwrap();
    settle(service, row["id"].as_str().unwrap())
}

#[test]
fn deembed_block_reaches_the_worker_unchanged_and_its_result_block_reads_back() {
    let fixture = Fixture::new();
    advertise(&fixture, &SCHEMAS);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    assert_eq!(
        service.capabilities()["worker"]["deembed"]["schema"],
        "metaclaw.layout-em-deembed/1"
    );
    let mut ids = Vec::new();
    for (index, schema) in SCHEMAS.into_iter().enumerate() {
        let request = deembed_request(schema);
        let row = run(
            &mut service,
            &fixture,
            &format!("applied-{index}"),
            &request,
            dataset(Some(applied())),
        );
        assert_eq!(row["status"], "completed", "{row}");
        assert_eq!(row["deembed"]["status"], "applied");
        assert_eq!(row["deembed"]["error"], Value::Null);
        let id = row["id"].as_str().unwrap().to_string();
        // The worker's own copy of what it was given, byte for byte.
        let received = fs::read(
            fixture
                .config()
                .root
                .join("jobs")
                .join(&id)
                .join("process/output/input.json"),
        )
        .unwrap();
        assert_eq!(received, serde_json::to_vec(&request).unwrap());
        let input = service
            .request(&format!("jobs/{id}/input"), false, None)
            .unwrap();
        assert_eq!(input["input"]["deembed"], block());
        let result = service
            .request(&format!("jobs/{id}/result"), false, None)
            .unwrap();
        assert_eq!(result["dataset"]["deembed"], applied());
        assert_eq!(result["dataset"]["source_input"]["deembed"], block());
        // The gap-port matrix is still the dataset's own `s`.
        assert_eq!(result["dataset"]["s"], dataset(None)["s"]);
        ids.push(id);
    }
    // A worker refusal after the solve keeps the completed gap-port result.
    let mut second = deembed_request(SCHEMAS[1]);
    second["input"]["settings"]["max_wall_s"] = json!(601.0);
    let refused = json!({"status":"refused","raw_s":"s",
        "error":"Solved S matrix is not passive within the de-embedding tolerance",
        "reference_planes":[{"id":"P1"},{"id":"P2"}]});
    let row = run(
        &mut service,
        &fixture,
        "refused",
        &second,
        dataset(Some(refused.clone())),
    );
    assert_eq!(row["status"], "completed", "{row}");
    assert_eq!(row["deembed"]["status"], "refused");
    assert_eq!(row["deembed"]["error"], refused["error"]);
    let refused_id = row["id"].as_str().unwrap().to_string();
    // A request without the block is unchanged and reports no deembed state.
    let plain = request(600.);
    let row = run(&mut service, &fixture, "plain", &plain, dataset(None));
    assert_eq!(row["status"], "completed", "{row}");
    assert_eq!(row["deembed"], Value::Null);
    // Saved records reopen with both blocks intact.
    service.close().unwrap();
    drop(service);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    for id in &ids {
        let result = service
            .request(&format!("jobs/{id}/result"), false, None)
            .unwrap();
        assert_eq!(result["dataset"]["deembed"], applied());
        let row = service.request(&format!("jobs/{id}"), false, None).unwrap();
        assert_eq!(row["deembed"]["status"], "applied");
    }
    let result = service
        .request(&format!("jobs/{refused_id}/result"), false, None)
        .unwrap();
    assert_eq!(result["dataset"]["deembed"], refused);
    service.close().unwrap();
}

fn not_object(r: &mut Value) {
    r["input"]["deembed"] = json!(true);
}
fn wrong_tag(r: &mut Value) {
    r["input"]["deembed"]["schema"] = json!("metaclaw.layout-em-deembed/2");
}
fn no_ports(r: &mut Value) {
    r["input"]["deembed"]["ports"] = json!([]);
}
fn ports_absent(r: &mut Value) {
    r["input"]["deembed"]
        .as_object_mut()
        .unwrap()
        .remove("ports");
}
fn port_count(r: &mut Value) {
    r["input"]["deembed"]["ports"] = json!([port("P1", "+x")]);
}
fn base_mesh(r: &mut Value) {
    r["input"]["settings"]["base_mesh_only"] = json!(true);
}
fn excitation(r: &mut Value) {
    r["input"]["settings"]["excitation_ports"] = json!(["P1"]);
}
fn line_mode(r: &mut Value) {
    r["input"]["ports"][1]["line_mode"] = json!({"plane_offset_mm":1.0});
}

#[test]
fn deembed_request_the_worker_cannot_honour_is_refused_before_any_process_starts() {
    let fixture = Fixture::new();
    // Input schemas /1, /2 and /4 are admitted, but no deembed entry is advertised.
    fixture.schemas(&SCHEMAS);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let error = submit(&mut service, "old-worker", deembed_request(SCHEMAS[1])).unwrap_err();
    assert!(error.contains("does not advertise de-embedding"), "{error}");
    service.close().unwrap();
    drop(service);
    // Advertised for /2 and /4 only.
    advertise(&fixture, &SCHEMAS[1..]);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let error = submit(&mut service, "schema-1", deembed_request(SCHEMAS[0])).unwrap_err();
    assert!(error.contains("does not advertise de-embedding"), "{error}");
    let edits: [(&str, fn(&mut Value), &str); 8] = [
        ("not-object", not_object, "must be an object"),
        ("wrong-tag", wrong_tag, "must be an object"),
        ("no-ports", no_ports, "every layout port"),
        ("ports-absent", ports_absent, "every layout port"),
        ("port-count", port_count, "every layout port"),
        ("base-mesh", base_mesh, "base_mesh_only or excitation_ports"),
        (
            "excitation",
            excitation,
            "base_mesh_only or excitation_ports",
        ),
        ("line-mode", line_mode, "line-mode ports"),
    ];
    for (id, edit, expected) in edits {
        let mut request = deembed_request(SCHEMAS[1]);
        edit(&mut request);
        let error = submit(&mut service, id, request).unwrap_err();
        assert!(error.contains(expected), "{id}: {error}");
    }
    assert!(!service.busy());
    let jobs = service.request("jobs", false, None).unwrap();
    assert_eq!(jobs["jobs"], json!([]));
    assert!(!fixture.root.join("pid").exists(), "no worker job started");
    // The unedited request is admitted by the same service.
    let request = deembed_request(SCHEMAS[2]);
    let row = run(
        &mut service,
        &fixture,
        "admitted",
        &request,
        dataset(Some(applied())),
    );
    assert_eq!(row["status"], "completed", "{row}");
    service.close().unwrap();
}

#[test]
fn completed_layout_result_must_carry_the_deembed_block_exactly_when_requested() {
    let fixture = Fixture::new();
    advertise(&fixture, &SCHEMAS);
    let mut service = Service::open_layout_em(fixture.config()).unwrap();
    let mut without_matrix = applied();
    without_matrix.as_object_mut().unwrap().remove("s");
    let mut refused_with_matrix = applied();
    refused_with_matrix["status"] = json!("refused");
    refused_with_matrix["error"] = json!("not passive");
    let shape = "deembed block must be";
    let bad = [
        ("omitted", true, None, "omits the requested deembed block"),
        ("no-matrix", true, Some(without_matrix), shape),
        ("refused-matrix", true, Some(refused_with_matrix), shape),
        ("no-reason", true, Some(json!({"status":"refused"})), shape),
        (
            "other-status",
            true,
            Some(json!({"status":"skipped","s":[]})),
            shape,
        ),
        ("not-object", true, Some(json!("applied")), shape),
        ("unrequested", false, Some(applied()), "did not ask for"),
    ];
    for (index, (id, requested, deembed, expected)) in bad.into_iter().enumerate() {
        let mut request = deembed_request(SCHEMAS[1]);
        request["input"]["settings"]["max_wall_s"] = json!(600.0 + index as f64);
        if !requested {
            request["input"].as_object_mut().unwrap().remove("deembed");
        }
        let row = run(&mut service, &fixture, id, &request, dataset(deembed));
        assert_eq!(row["status"], "failed", "{id}: {row}");
        assert!(
            row["error"].as_str().unwrap().contains(expected),
            "{id}: {row}"
        );
        assert_eq!(row["cleanup_verified"], true);
        let id = row["id"].as_str().unwrap();
        assert!(
            service
                .request(&format!("jobs/{id}/result"), false, None)
                .is_err(),
            "a refused readback publishes no result"
        );
    }
    assert!(!service.busy());
    service.close().unwrap();
}
