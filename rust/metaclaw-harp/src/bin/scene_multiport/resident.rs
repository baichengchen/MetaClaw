//! A bounded, process-owned CUDA session for the standalone multiport binary.
use super::{CONTEXT_RESERVE, SceneCudaOwner, Selection, closed_cavity, native, payload_bytes};
use metaclaw_harp::{
    scene::multiport_execution::PreparedMultiportScene,
    two_port::{MultiTerminalConfig, TwoPortError},
};
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Eq, PartialEq)]
pub(super) struct Shape {
    closed: bool,
    layout: [i32; 31],
    lengths: [usize; 8],
    supports: Vec<usize>,
}

impl Shape {
    pub(super) fn new(c: &MultiTerminalConfig<'_, f64>) -> Self {
        let f = &c.coefficients;
        Self {
            closed: closed_cavity(f),
            layout: c.layout.v,
            lengths: [
                f.widths.len(),
                f.sh.len(),
                f.ie.len(),
                f.ca.len(),
                f.cb.len(),
                f.profiles.len(),
                f.pec.len(),
                c.pulse.len(),
            ],
            supports: c.terminals.iter().map(|t| t.indices.len()).collect(),
        }
    }

    pub(super) fn same_grid(&self, other: &Self) -> bool {
        // The allocation prefix precedes the port supports and histories.
        self.closed == other.closed && self.layout == other.layout && self.lengths[..7] == other.lengths[..7]
    }
}

// Also compiled into the existing integrated worker, which uses its original
// per-request ownership contract.
#[allow(dead_code)]
#[derive(Default)]
pub struct Resident {
    owner: Option<SceneCudaOwner>,
    static_binding: Option<Vec<u8>>,
    prepared: Option<PreparedMultiportScene>,
    acquired: usize,
    completed: usize,
    fatal: Option<String>,
}

#[allow(dead_code)]
impl Resident {
    pub fn take_prepared(&mut self, binding: &[u8]) -> Option<PreparedMultiportScene> {
        let previous = self.prepared.take();
        if self.static_binding.as_deref() == Some(binding) {
            previous
        } else {
            None
        }
    }

    pub fn acquire(
        &mut self,
        config: MultiTerminalConfig<'_, f64>,
        binding: &[u8],
        device: usize,
        cap: usize,
    ) -> Result<(&mut SceneCudaOwner, &'static str), TwoPortError> {
        self.acquire_with_tiling(config, binding, device, cap, true)
    }

    pub fn acquire_with_tiling(
        &mut self, config: MultiTerminalConfig<'_, f64>, binding: &[u8], device: usize,
        cap: usize, allowed: bool,
    ) -> Result<(&mut SceneCudaOwner, &'static str), TwoPortError> {
        if self.fatal.is_some() {
            return Err(native("resident CUDA session is unavailable"));
        }
        let selected = Selection::new(&config, allowed)?;
        let packed = matches!(selected, Selection::Packed);
        let tiled = matches!(selected, Selection::Tiled(_));
        let mixed = packed || tiled;
        let shape = Shape::new(&config);
        let route = match &self.owner {
            None => "created",
            Some(owner)
                if self.static_binding.as_deref() == Some(binding) && owner.shape == shape
                    && owner.packed.is_some() == packed && owner.tiled.is_some() == tiled =>
            {
                let payload = owner.receipt["device_payload_bytes"]
                    .as_u64()
                    .unwrap_or(u64::MAX);
                if payload.saturating_add(CONTEXT_RESERVE as u64) > cap as u64 {
                    return Err(TwoPortError::Memory(
                        "Resident CUDA payload and context reserve exceed the device budget".into(),
                    ));
                }
                "exact"
            }
            Some(owner) if mixed || owner.packed.is_some() || owner.tiled.is_some() => "recreated",
            Some(owner) if owner.shape == shape => "graph_and_buffers_rebound",
            Some(owner) if owner.shape.same_grid(&shape) => "grid_buffers_reused",
            Some(_) => "context_and_module_reused",
        };
        if route != "exact" {
            if !mixed && payload_bytes(&config)?.saturating_add(CONTEXT_RESERVE) > cap {
                return Err(TwoPortError::Memory(
                    "Scene multiport CUDA payload and context reserve exceed the device budget"
                        .into(),
                ));
            }
            if route == "recreated" {
                if let Err(error) = self.owner.as_mut().unwrap().close() {
                    self.fatal = Some(error.to_string());
                    return Err(error);
                }
                self.owner = None;
            }
            let acquired = selected.create(config, device, cap, &mut self.owner);
            match acquired {
                Ok(owner) => self.owner = Some(owner),
                Err(error) => {
                    if self.owner.is_none() {
                        self.fatal = Some(error.to_string());
                    }
                    return Err(error);
                }
            }
        }
        // A frequency-dependent request may leave a different conduction
        // operator bound. Exact replay is only armed after request cleanup.
        self.static_binding = None;
        self.acquired += 1;
        let owner = self.owner.as_mut().expect("resident owner acquired");
        owner.fence_count = 0;
        owner.fence_seconds = 0.;
        owner.excitation_count = 0;
        Ok((owner, route))
    }

    pub fn finish_request(
        &mut self,
        binding: Vec<u8>,
        prepared: Option<PreparedMultiportScene>,
        result: &Result<Value, TwoPortError>,
    ) {
        if let Err(error) = result {
            self.fatal = Some(error.to_string());
        } else {
            self.static_binding = prepared.is_some().then_some(binding);
            self.prepared = prepared;
            self.completed += 1;
        }
    }

    pub fn fatal(&self) -> bool {
        self.fatal.is_some()
    }

    pub fn close(&mut self, reason: &str) -> Value {
        let started = Instant::now();
        let (cuda, close_error) = match self.owner.take() {
            Some(mut owner) => match owner.close() {
                Ok(receipt) => (receipt, None),
                Err(error) => (owner.receipt(), Some(error.to_string())),
            },
            None => (Value::Null, None),
        };
        let close_s = started.elapsed().as_secs_f64();
        let status = if self.fatal() || close_error.is_some() {
            "failed"
        } else {
            "closed"
        };
        json!({"schema":"metaclaw.scene-multiport-session-close/1","status":status,
            "reason":reason,"cuda":cuda,"close_s":close_s,"acquired_requests":self.acquired,
            "reset_requests":self.completed,"session_error":self.fatal,"close_error":close_error})
    }
}

impl SceneCudaOwner {
    #[allow(dead_code)]
    pub fn reset_for_session(&mut self, route: &str) -> Result<Value, TwoPortError> {
        self.clear_request()?;
        let mut receipt = self.receipt();
        receipt["teardown_strategy"] = json!("fenced_resident_reset");
        receipt["completion_fence"] = json!(true);
        receipt["wait_receipt"] = json!("completed");
        receipt["close_receipt"] = json!("retained");
        receipt["session_reuse"] = json!(route);
        receipt["retained_allocation_count"] = json!(match route {
            "exact" | "graph_and_buffers_rebound" => self.arena()?.allocation_count(),
            "grid_buffers_reused" => self.grid_slots,
            _ => 0,
        });
        Ok(receipt)
    }

    fn clear_request(&mut self) -> Result<(), TwoPortError> {
        self.fence()?;
        self.zero_dynamic_buffers()?;
        self.fence()?;
        self.count = 0;
        self.sampled = false;
        self.state.fill([0.; 5]);
        self.energy = (0., 0.);
        Ok(())
    }
}
