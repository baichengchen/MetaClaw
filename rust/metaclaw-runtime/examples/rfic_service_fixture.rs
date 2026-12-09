//! Source-only original-consumer fixture. Writes retained exports; no solver.
use metaclaw_runtime::rfic_service::{Config, Service, canonical_project_id};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(std::env::args().nth(1).ok_or("evidence output required")?);
    fs::create_dir(&out)?;
    let out = fs::canonicalize(out)?;
    let root = out.join("owned-source");
    let mut service = Service::open(Config { root: root.clone() })?;
    let write = |name: &str, v: &Value| -> Result<(), Box<dyn std::error::Error>> {
        fs::write(out.join(name), serde_json::to_vec_pretty(v)?)?;
        Ok(())
    };
    for (a, label) in [("monolithic_on_die", "die"), ("single_die_aip", "aip")] {
        let id = canonical_project_id(&format!("design_{a}"))?;
        service.create(a, id)?;
        let request = json!({"expected_revision_id":"rev_0001","idempotency_key":format!("{label}-request"),"operations":[{"op":"set_parameter","scope":"instance","entity_id":"ant_ch_00","parameter":"patch_length","value":{"value":1.2,"unit":"mm"}}]});
        let result = service.transact(id, &request)?;
        assert_eq!(result["status"], "applied");
        write(&format!("{label}-request.json"), &request)?;
        write(&format!("{label}-reply.json"), &result)?;
        write(&format!("{label}-design.json"), &service.design(id, None)?)?;
        write(
            &format!("{label}-revision.json"),
            &service.design(id, Some("rev_0001"))?,
        )?;
        write(&format!("{label}-bundle.json"), &service.bundle(id)?)?;
    }
    write("readiness.json", &service.readiness())?;
    write("close.json", &service.close()?)?;
    assert_eq!(fs::canonicalize(&root)?.parent(), Some(out.as_path()));
    fs::remove_dir_all(root)?;
    Ok(())
}
