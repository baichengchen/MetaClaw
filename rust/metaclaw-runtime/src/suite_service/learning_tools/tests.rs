use super::*;
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!(
                "learning-tools-{}",
                metaclaw_remote::preset::store::identifier().unwrap()
            ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }
    fn catalog(&self) -> Value {
        json!({"schema":"metaclaw.learning-resources/1","skills":[],"papers":[],"taxonomy":[],"terminology":{"concepts":{},"solvers":{}},"calculator_system":"Original fixture contract","calculator_argument_order":{"dbm_watts":["dbm","watts"]},"calculator_definitions":[{"id":"dbm_watts","parameters":{"type":"object","properties":{"dbm":{"type":"number"},"watts":{"type":"number"}}}}]})
    }
    fn open(&self, catalog: &Value) -> Result<Service> {
        std::fs::write(
            self.0.join("catalog.json"),
            serde_json::to_vec(catalog).unwrap(),
        )
        .unwrap();
        Service::open(Config {
            resource_root: self.0.clone(),
            paper_root: Some(self.0.join("papers")),
        })
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}
#[test]
fn malformed_installed_calculator_metadata_refuses_at_startup() {
    let f = Fixture::new();
    std::fs::create_dir(f.0.join("papers")).unwrap();
    let mut catalog = f.catalog();
    f.open(&catalog).unwrap();
    catalog["calculator_argument_order"]["dbm_watts"] = json!(["dbm", "dbm"]);
    assert!(f.open(&catalog).is_err());
    catalog["calculator_argument_order"]["dbm_watts"] = json!(["dbm", "watts", "unexpected"]);
    assert!(f.open(&catalog).is_err());
    catalog = f.catalog();
    catalog["calculator_definitions"] = json!(null);
    assert!(f.open(&catalog).is_err());
}
#[test]
fn local_pdf_reads_only_single_bounded_library_member() {
    let f = Fixture::new();
    std::fs::create_dir(f.0.join("papers")).unwrap();
    std::fs::write(f.0.join("papers/reviewed.pdf"), b"%PDF-1.7\nfixture").unwrap();
    std::fs::write(f.0.join("outside.pdf"), b"%PDF-1.7\noutside").unwrap();
    std::fs::write(f.0.join("papers/fake.pdf"), b"not a PDF").unwrap();
    let service = f.open(&f.catalog()).unwrap();
    assert_eq!(
        service.paper_resource("reviewed.pdf").unwrap(),
        b"%PDF-1.7\nfixture"
    );
    for name in [
        "../outside.pdf",
        "papers/reviewed.pdf",
        "C:/outside.pdf",
        "fake.pdf",
        "missing.pdf",
    ] {
        assert!(service.paper_resource(name).is_err());
    }
    let unconfigured = Service::open(Config {
        resource_root: f.0.clone(),
        paper_root: None,
    })
    .unwrap();
    assert!(unconfigured.paper_resource("reviewed.pdf").is_err());
}
#[test]
fn runtime_owned_coplanar_calculators_join_the_installed_catalog() {
    let f = Fixture::new();
    std::fs::create_dir(f.0.join("papers")).unwrap();
    let service = f.open(&f.catalog()).unwrap();
    assert_eq!(service.capabilities()["calculators"], 3);
    let list = service.dispatch("/api/calc", true, &json!({})).unwrap();
    for id in ["coplanar_waveguide", "coplanar_waveguide_synthesis"] {
        assert!(list["calculators"][id].is_string());
        let definition = list["definitions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|d| d["id"] == id)
            .unwrap();
        let properties = definition["parameters"]["properties"].as_object().unwrap();
        let order = service.catalog["calculator_argument_order"][id]
            .as_array()
            .unwrap();
        assert_eq!(order.len(), properties.len());
        assert!(
            order
                .iter()
                .all(|k| properties.contains_key(k.as_str().unwrap()))
        );
        assert_eq!(order[0], "structure");
    }
    let out = service
        .dispatch(
            "/api/calc",
            true,
            &json!({"calculator":"coplanar_waveguide","params":{"structure":"gcpw","width_mm":1,"gap_mm":0.3,"height_mm":1.6,"eps_r":4.4,"t_mm":0.03479,"freq_ghz":5}}),
        )
        .unwrap();
    assert_eq!(out["success"], true);
    assert_eq!(out["calculator"], "coplanar_waveguide");
    let z = out["result"]["Z0_ohm"].as_f64().unwrap();
    assert!((z - 57.81537033).abs() < 1e-7);
    assert_eq!(out["result"]["defaulted_inputs"], json!(["roughness_um"]));
    assert!(
        service
            .dispatch(
                "/api/calc",
                true,
                &json!({"calculator":"coplanar_waveguide","params":{"structure":"gcpw","width_mm":1,"gap_mm":0.09,"height_mm":1.6,"eps_r":4.4,"t_mm":0.03479}}),
            )
            .is_err()
    );
}
#[test]
fn packaged_entry_with_a_runtime_owned_id_is_replaced() {
    let f = Fixture::new();
    std::fs::create_dir(f.0.join("papers")).unwrap();
    let mut catalog = f.catalog();
    catalog["calculator_definitions"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"coplanar_waveguide","description":"stale packaged entry","parameters":{"type":"object","properties":{"width":{"type":"number"}}}}));
    catalog["calculator_argument_order"]["coplanar_waveguide"] = json!(["width"]);
    let service = f.open(&catalog).unwrap();
    assert_eq!(service.capabilities()["calculators"], 3);
    let definitions = service.catalog["calculator_definitions"]
        .as_array()
        .unwrap();
    let rows: Vec<_> = definitions
        .iter()
        .filter(|d| d["id"] == "coplanar_waveguide")
        .collect();
    assert_eq!(rows.len(), 1);
    assert!(rows[0]["parameters"]["properties"]["structure"].is_object());
    assert!(rows[0]["parameters"]["properties"].get("width").is_none());
    assert_eq!(
        service.catalog["calculator_argument_order"]["coplanar_waveguide"][0],
        "structure"
    );
    // The original entry is untouched and stays first.
    assert_eq!(definitions[0]["id"], "dbm_watts");
}
#[test]
fn explicit_coplanar_queries_need_no_model() {
    let f = Fixture::new();
    std::fs::create_dir(f.0.join("papers")).unwrap();
    let service = f.open(&f.catalog()).unwrap();
    let ask = |query: &str| {
        service
            .dispatch("/api/calc", true, &json!({"query":query}))
            .unwrap()["result"]
            .clone()
    };
    // The five retained comparison queries keep the grounded ids.
    for query in [
        "GCPW width=1.5mm gap=0.3mm height=1.6mm er=4.4",
        "CPWG find width 50ohm gap 300um height 1.6mm eps_r 4.4",
        "CPW synthesize gap 50 ohms width=1.5mm height=1.6mm er=4.4",
        "GCPW width=1.5 gap=.3mm er=4.4",
        "GCPW width=60mil spacing=12mil substrate=63mil er=4.4",
    ] {
        let result = ask(query);
        assert!(
            result["calculator"]
                .as_str()
                .unwrap()
                .starts_with("grounded_coplanar_"),
            "{query}"
        );
    }
    let result = ask("ungrounded CPW width=1mm gap=0.3mm height=1.6mm er=4.4 metal 34.79um 5GHz");
    assert_eq!(result["calculator"], "coplanar_waveguide");
    assert_eq!(result["structure"], "cpw");
    assert!((result["Z0_ohm"].as_f64().unwrap() - 58.02943491).abs() < 1e-7);
    let result = ask("CPW width=1mm gap=0.3mm height=1.6mm er=4.4 5GHz");
    assert_eq!(result["status"], "needs_input");
    assert_eq!(result["missing_inputs"], json!(["structure"]));
    // Anything else still needs a model.
    assert_eq!(
        ask("What is the wavelength at 5 GHz?")["status"],
        "needs_model"
    );
}
