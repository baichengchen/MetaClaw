//! Separate layout-EM namespace using the existing owned leaf-job lifecycle.
//! A completed Maxwell run is not a mesh-convergence or physical qualification.
pub use crate::circuit_service::{Config, MAX_ARTIFACT_RESPONSE_BYTES, Result, artifact_route};
use crate::filter_designer_service::Reply;

pub(crate) const BOARD_CPU_GROUP_PLACEMENT: &str = "windows_pg1_idle_group_v1";

fn board_pg1_eligible(capabilities: &serde_json::Value) -> bool {
    let worker = &capabilities["worker"];
    capabilities["ready"] == true
        && worker["ready"] == true
        && worker["board_cpu_group_placement"] == BOARD_CPU_GROUP_PLACEMENT
}

#[cfg(test)]
#[test]
fn board_pg1_requires_the_ready_selected_workers_exact_capability() {
    use serde_json::json;

    for (caps, expected) in [
        (json!({"ready": true, "worker": {"ready": true}}), false),
        (json!({"ready": true, "worker": {"ready": true, "board_cpu_group_placement": true}}), false),
        (json!({"ready": true, "worker": {"ready": true, "board_cpu_group_placement": "unknown_version"}}), false),
        (json!({"ready": true, "board_cpu_group_placement": BOARD_CPU_GROUP_PLACEMENT}), false),
        (json!({"ready": false, "worker": {"ready": true, "board_cpu_group_placement": BOARD_CPU_GROUP_PLACEMENT}}), false),
        (json!({"ready": true, "worker": {"ready": false, "board_cpu_group_placement": BOARD_CPU_GROUP_PLACEMENT}}), false),
        (json!({"ready": true, "worker": {"ready": true, "board_cpu_group_placement": BOARD_CPU_GROUP_PLACEMENT}}), true),
    ] {
        assert_eq!(board_pg1_eligible(&caps), expected, "{caps}");
    }
}

pub struct Service(crate::circuit_service::Service);
impl Service {
    pub fn open(config: Config) -> Result<Self> {
        crate::circuit_service::Service::open_layout_em(config).map(Self)
    }
    pub fn capabilities(&self) -> serde_json::Value {
        self.0.capabilities()
    }
    /// The cached probe comes from the exact executable this service dispatches.
    pub(crate) fn board_pg1_eligible(&self) -> bool {
        board_pg1_eligible(&self.0.capabilities())
    }
    pub fn busy(&self) -> bool {
        self.0.busy()
    }
    pub fn request(
        &mut self,
        tail: &str,
        post: bool,
        body: Option<serde_json::Value>,
    ) -> Result<serde_json::Value> {
        self.0.request(tail, post, body)
    }
    /// One stored artifact of a completed job; `ranges` are the request's
    /// `Range` header values (at most one is accepted).
    pub fn artifact_download(&mut self, id: &str, name: &str, ranges: &[String]) -> Reply {
        self.0.artifact_download(id, name, ranges)
    }
    pub fn tick(&mut self) -> Result<()> {
        self.0.tick()
    }
    pub fn close(&mut self) -> Result<serde_json::Value> {
        self.0.close()
    }
}

/// HTTP entry for `GET /api/layout-em/jobs/{id}/artifacts/{name}`. Returns
/// None for every other path. Pairing and origin checks stay with the caller.
pub fn artifact_http(
    service: Option<&mut Service>,
    get: bool,
    path: &str,
    ranges: &[String],
) -> Option<Reply> {
    let (id, name) = artifact_route(path)?;
    Some(match service {
        _ if !get => crate::circuit_service::artifact_error(405, "Layout artifacts accept GET"),
        None => crate::circuit_service::artifact_error(404, "Layout EM service is not configured"),
        Some(service) => service.artifact_download(id, name, ranges),
    })
}
