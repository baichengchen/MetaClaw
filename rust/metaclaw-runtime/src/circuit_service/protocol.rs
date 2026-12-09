//! Explicit protocols sharing the durable, owned leaf-job lifecycle.
//! The legacy circuit namespace and wire contract remain unchanged.
/// Largest layout job directory the host will keep (1 GiB).
pub(super) const LAYOUT_ARTIFACT_CEILING: u64 = 1 << 30;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Protocol {
    Circuit,
    LayoutEm,
}

impl Protocol {
    pub fn accepts_gpu(self, value: &serde_json::Value) -> bool {
        match self {
            Self::Circuit => value == false,
            Self::LayoutEm => value.is_boolean(),
        }
    }
    pub fn accepts_wall_policy(self, seconds: u64) -> bool {
        match self {
            Self::Circuit => (1..=1800).contains(&seconds),
            // The host owns the per-schema policy; an operator may lower it.
            Self::LayoutEm => (1..=604800).contains(&seconds),
        }
    }
    pub fn schema_wall_policy(self) -> &'static [(&'static str, u64)] {
        match self {
            Self::Circuit => &[],
            // Matches layout_em/README.md. Worker capability output advertises
            // schemas, but does not advertise numeric per-schema wall ceilings.
            Self::LayoutEm => &[
                ("metahz.layout-em-input/1", 3600),
                ("metahz.layout-em-input/2", 604800),
                ("metahz.layout-em-input/4", 604800),
            ],
        }
    }
    pub fn accepts_artifact_policy(self, bytes: u64) -> bool {
        match self {
            Self::Circuit => (1 << 20..=128 << 20).contains(&bytes),
            // Board jobs may keep a 512 MiB field capture beside their records.
            Self::LayoutEm => (1 << 20..=LAYOUT_ARTIFACT_CEILING).contains(&bytes),
        }
    }
    /// Per-schema job directory ceilings; the operator configuration may lower
    /// them. /2 and /4 admit field capture (worker default 512 MiB).
    pub fn schema_artifact_policy(self) -> &'static [(&'static str, u64)] {
        match self {
            Self::Circuit => &[],
            Self::LayoutEm => &[
                ("metahz.layout-em-input/1", 128 << 20),
                ("metahz.layout-em-input/2", LAYOUT_ARTIFACT_CEILING),
                ("metahz.layout-em-input/4", LAYOUT_ARTIFACT_CEILING),
            ],
        }
    }
    /// Result dataset schemas the host stores. The worker owns their physics.
    pub fn dataset_schemas(self) -> &'static [&'static str] {
        match self {
            Self::Circuit => &[],
            Self::LayoutEm => &["metahz.layout-em-dataset/2", "metahz.layout-em-dataset/3"],
        }
    }
    pub fn namespace(self) -> &'static str {
        match self {
            Self::Circuit => "metaclaw.circuit-namespace/1",
            Self::LayoutEm => "metaclaw.layout-em-namespace/1",
        }
    }
    pub fn job(self) -> &'static str {
        match self {
            Self::Circuit => "metaclaw.circuit-job/1",
            Self::LayoutEm => "metaclaw.layout-em-job/1",
        }
    }
    pub fn request(self) -> &'static str {
        match self {
            Self::Circuit => "metaclaw.circuit-request/1",
            Self::LayoutEm => "metaclaw.layout-em-request/1",
        }
    }
    pub fn result(self) -> &'static str {
        match self {
            Self::Circuit => "metaclaw.circuit-result/1",
            Self::LayoutEm => "metaclaw.layout-em-result/1",
        }
    }
    pub fn capabilities(self) -> &'static str {
        match self {
            Self::Circuit => "metaclaw.circuit-worker-capabilities/1",
            Self::LayoutEm => "metaclaw.layout-em-worker-capabilities/1",
        }
    }
    pub fn version(self) -> u8 {
        match self {
            Self::Circuit => 2,
            Self::LayoutEm => 1,
        }
    }
    pub fn success(self) -> &'static str {
        match self {
            Self::Circuit => "numerical_converged",
            Self::LayoutEm => "completed",
        }
    }
    pub fn capability(self) -> &'static str {
        match self {
            Self::Circuit => "circuit.cpu.numerical",
            Self::LayoutEm => "layout.em.harp.cpu",
        }
    }
    pub fn owner(self) -> (&'static str, &'static str) {
        match self {
            Self::Circuit => ("circuit-cpu", "metaclaw-circuit-protocol-2"),
            Self::LayoutEm => ("layout-em-cpu", "metaclaw-layout-em-protocol-1"),
        }
    }
    pub fn from_job(schema: &str) -> Option<Self> {
        match schema {
            "metaclaw.circuit-job/1" => Some(Self::Circuit),
            "metaclaw.layout-em-job/1" => Some(Self::LayoutEm),
            _ => None,
        }
    }
}
