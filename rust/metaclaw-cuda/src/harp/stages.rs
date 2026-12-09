//! Ordered, internal graph assembly. Kernels and numerical arguments stay fixed.
use super::storage::invalid;
use crate::driver::KernelArena;
use metaclaw_contracts::ApiError;

/// One kernel launch. `descriptor` is the allocation holding the kernel's
/// descriptor image. Descriptor-ABI entries receive its device address; the
/// by-value entries of [`by_value_block`] receive the image itself, from the
/// owner's host copy of that allocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Stage {
    pub module: usize,
    pub entry: &'static str,
    pub descriptor: usize,
    pub count: usize,
}

/// By-value field, local and hybrid entries and their block widths.
/// Every other entry takes one descriptor pointer.
const BY_VALUE: [(&str, u32); 22] = [
    ("harp_rust_h_packed_byval", 256),
    ("harp_rust_h_dense_byval", 256),
    ("harp_rust_e_packed_byval", 256),
    ("harp_rust_e_dense_byval", 256),
    ("harp_rust_snapshot_byval", 256),
    (
        "harp_rust_port_byval",
        metaclaw_harp_device::stage::PORT_BLOCK as u32,
    ),
    (
        "harp_lumped_port_byval",
        metaclaw_harp_device::stage::PORT_BLOCK as u32,
    ),
    ("harp_lumped_observe_byval", 256),
    ("local_gather_byval", 256),
    ("local_apply_maps_byval", 256),
    ("local_reconstruct_byval", 256),
    ("local_correct_commit_byval", 256),
    ("local_port_byval", 256),
    ("hybrid_begin_byval", 256),
    ("hybrid_sum_byval", 256),
    ("hybrid_correct_h_byval", 256),
    ("hybrid_commit_e_byval", 256),
    ("hybrid_observe_byval", 256),
    (
        "harp_rust_h_local_packed_byval",
        metaclaw_harp_device::local::LOCAL_BLOCK as u32,
    ),
    (
        "harp_rust_h_local_dense_byval",
        metaclaw_harp_device::local::LOCAL_BLOCK as u32,
    ),
    ("harp_rust_e_local_packed_byval", 256),
    ("harp_rust_e_local_dense_byval", 256),
];

pub(super) fn by_value_block(entry: &str) -> Option<u32> {
    BY_VALUE.iter().find(|(e, _)| *e == entry).map(|(_, b)| *b)
}

/// Host copies of by-value parameter images, keyed by their allocation.
pub(super) type Images = [(usize, Vec<u64>)];

#[derive(Clone, Copy)]
pub(super) struct FieldStages {
    pub module: usize,
    /// Compact CPML histories (`*_packed_byval`), else dense term-major.
    pub packed: bool,
    /// By-value images: `YeeParams`, `MagneticParams` without and with the
    /// previous-E gather, `SnapshotParams` and `PortParams`.
    pub electric: usize,
    pub magnetic: usize,
    pub magnetic_snapshot: usize,
    pub snapshot: usize,
    pub port_values: usize,
    /// Global `StepDeviceView` of the descriptor-ABI copper/edge/observe stages.
    pub step: usize,
    pub ne: usize,
    pub nh: usize,
    pub copper: usize,
    pub poles: usize,
    pub port: usize,
    pub zero_port: usize,
    /// Port kind 2: distributed edges replace the single port stage.
    pub distributed: bool,
    pub observers: usize,
    pub surface: usize,
    pub frequencies: usize,
}

impl FieldStages {
    fn stage(self, entry: &'static str, descriptor: usize, count: usize) -> Stage {
        Stage {
            module: self.module,
            entry,
            descriptor,
            count,
        }
    }
    fn gather(self) -> usize {
        self.copper.max(self.port).max(self.zero_port).max(1)
    }
    fn h_entry(self) -> &'static str {
        if self.packed {
            "harp_rust_h_packed_byval"
        } else {
            "harp_rust_h_dense_byval"
        }
    }
    /// Previous-E gather of port, zero-port and copper edges.
    pub fn snapshot(self) -> Stage {
        self.stage("harp_rust_snapshot_byval", self.snapshot, self.gather())
    }
    pub fn magnetic(self) -> Stage {
        self.stage(self.h_entry(), self.magnetic, self.nh)
    }
    /// H update with the previous-E gather folded in: the H stage reads E but
    /// never writes it, so the gathered values equal a separate snapshot.
    pub fn magnetic_with_snapshot(self) -> Stage {
        self.stage(
            self.h_entry(),
            self.magnetic_snapshot,
            self.nh.max(self.gather()),
        )
    }
    pub fn electric(self) -> Stage {
        self.stage(
            if self.packed {
                "harp_rust_e_packed_byval"
            } else {
                "harp_rust_e_dense_byval"
            },
            self.electric,
            self.ne,
        )
    }
    pub fn copper_correct(self) -> Option<Stage> {
        (self.copper > 0).then(|| self.stage("harp_rust_copper_correct", self.step, self.copper))
    }
    pub fn copper_update(self) -> Option<Stage> {
        (self.copper > 0).then(|| {
            self.stage(
                "harp_rust_copper_update",
                self.step,
                self.copper * self.poles,
            )
        })
    }
    /// The original Direct graph order, including both conditional Cu stages,
    /// with the snapshot folded into the H stage.
    pub fn direct(self) -> Vec<Stage> {
        let mut stages = vec![self.magnetic_with_snapshot(), self.electric()];
        stages.extend(self.copper_correct());
        if self.distributed {
            // antenna_port_edges, then a separate single-thread probe launch.
            stages.push(self.stage("harp_rust_port_edges", self.step, self.port));
            stages.push(self.stage("harp_rust_port_edges_observe", self.step, 1));
        } else {
            stages.push(self.stage(
                "harp_rust_port_byval",
                self.port_values,
                metaclaw_harp_device::stage::PORT_BLOCK,
            ));
        }
        stages.extend(self.copper_update());
        stages.push(self.stage(
            "harp_rust_observe",
            self.step,
            self.observers.max(self.surface).max(1) * self.frequencies,
        ));
        stages
    }
}

/// # Safety
/// Each internal stage must describe only allocations in this arena, exact PTX
/// descriptor or by-value ABI, validated extents and ordered disjoint writes.
/// Every by-value stage's image must be the host copy of its descriptor.
/// Not public API.
pub(super) unsafe fn capture(
    arena: &mut KernelArena,
    stages: &[Stage],
    images: &Images,
) -> Result<usize, ApiError> {
    if stages.is_empty()
        || stages
            .iter()
            .any(|s| s.count == 0 || s.count > u32::MAX as usize)
    {
        return Err(invalid("empty or invalid graph stage"));
    }
    for stage in stages {
        if by_value_block(stage.entry).is_some()
            && !images.iter().any(|(id, _)| *id == stage.descriptor)
        {
            return Err(invalid("by-value stage without parameter image"));
        }
    }
    arena.begin_capture()?;
    let mut failure = None;
    for stage in stages {
        let launched = match by_value_block(stage.entry) {
            Some(block) => {
                let image = images
                    .iter()
                    .find(|(id, _)| *id == stage.descriptor)
                    .map(|(_, words)| words.as_slice())
                    .unwrap_or_default();
                // SAFETY: The internal constructor establishes the contract
                // above; the image is the host copy of this stage's descriptor.
                unsafe { arena.launch_value(stage.module, stage.entry, image, stage.count, block) }
            }
            // SAFETY: The internal constructor establishes the contract above.
            None => unsafe {
                arena.launch_descriptor(stage.module, stage.entry, stage.descriptor, stage.count)
            },
        };
        if let Err(error) = launched {
            failure = Some(error);
            break;
        }
    }
    // End even a failed capture before cleanup. The arena retains/quarantines
    // actual resources on an unsuccessful fence; no completion is fabricated.
    let end = arena.end_capture();
    match (failure, end) {
        (None, result) => result,
        (Some(error), Ok(_)) => Err(error),
        (Some(error), Err(cleanup)) => Err(ApiError::new(
            cleanup.code,
            format!("graph capture failed: {error}; capture closure failed: {cleanup}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fields(copper: usize, packed: bool, distributed: bool) -> FieldStages {
        FieldStages {
            module: 2,
            packed,
            electric: 4,
            magnetic: 5,
            magnetic_snapshot: 6,
            snapshot: 7,
            port_values: 9,
            step: 8,
            ne: 240,
            nh: 450,
            copper,
            poles: 12,
            port: 2,
            zero_port: 3,
            distributed,
            observers: 2,
            surface: 7,
            frequencies: 2,
        }
    }
    #[test]
    fn direct_order_arguments_optional_copper_and_port_kind_are_preserved() {
        for (packed, copper, distributed) in (0..8).map(|k| (k & 1 != 0, 3 * (k >> 1 & 1), k >= 4))
        {
            let f = fields(copper, packed, distributed);
            let stages = f.direct();
            let (h, e) = if packed {
                ("harp_rust_h_packed_byval", "harp_rust_e_packed_byval")
            } else {
                ("harp_rust_h_dense_byval", "harp_rust_e_dense_byval")
            };
            let mut expected = vec![(h, 6, 450), (e, 4, 240)];
            if copper > 0 {
                expected.push(("harp_rust_copper_correct", 8, 3));
            }
            if distributed {
                expected.push(("harp_rust_port_edges", 8, 2));
                expected.push(("harp_rust_port_edges_observe", 8, 1));
            } else {
                expected.push(("harp_rust_port_byval", 9, 256));
            }
            if copper > 0 {
                expected.push(("harp_rust_copper_update", 8, 36));
            }
            expected.push(("harp_rust_observe", 8, 14));
            assert_eq!(
                stages
                    .iter()
                    .map(|s| (s.entry, s.descriptor, s.count))
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(stages.iter().all(|s| s.module == 2));
            // Separate stages for the local graph: plain H, standalone gather.
            assert_eq!(
                (
                    f.magnetic().entry,
                    f.magnetic().descriptor,
                    f.magnetic().count
                ),
                (h, 5, 450)
            );
            assert_eq!(
                (
                    f.snapshot().entry,
                    f.snapshot().descriptor,
                    f.snapshot().count
                ),
                ("harp_rust_snapshot_byval", 7, 3)
            );
        }
    }
    #[test]
    fn by_value_entries_are_exactly_the_parameter_image_kernels() {
        for (entry, block) in BY_VALUE {
            assert_eq!(by_value_block(entry), Some(block));
            assert!(entry.ends_with("_byval"));
        }
        for entry in [
            "harp_rust_port",
            "harp_rust_observe",
            "harp_rust_copper_correct",
            "harp_rust_copper_update",
            "harp_rust_port_edges",
            "harp_rust_port_edges_observe",
            "harp_rust_snapshot",
            "local_port",
        ] {
            assert_eq!(by_value_block(entry), None);
        }
    }
}
