//! Padding-explicit wire encoding shared by the two CUDA scene owners.
use super::stages::Stage;
use super::storage::invalid;
use metaclaw_contracts::ApiError;
use metaclaw_harp::lumped_scene::PreparedElement;
use metaclaw_harp_device::stage::PORT_BLOCK;

pub(super) fn observe_base(old_count: usize) -> usize {
    old_count.next_multiple_of(32)
}

pub(super) fn observe_image(step: u64, old_count: usize, view: &[u64]) -> Vec<u64> {
    let mut words = vec![step, observe_base(old_count) as u64];
    words.extend_from_slice(view);
    words.push(0);
    words
}

/// Rank-one with the dense observer reuses the source and observer slots;
/// `images` is (port image, observe image, the observe image's base). Other
/// port forms and the sparse observer retain a separate element stage
/// immediately before observers. On error `stages` is unchanged.
pub(super) fn append_stage(
    stages: &mut Vec<Stage>,
    module: usize,
    lumped: &Allocation,
    images: Option<(usize, usize, usize)>,
) -> Result<(), ApiError> {
    let observe = stages
        .iter()
        .position(|s| matches!(s.entry, "harp_rust_observe" | "harp_rust_observe_sparse"))
        .ok_or_else(|| invalid("Missing Direct observer stage for lumped elements."))?;
    if let Some((port_image, observe_image, base)) = images {
        if stages[observe].entry != "harp_rust_observe" {
            return Err(invalid("Fused lumped observer requires the dense Direct observer."));
        }
        if observe_base(stages[observe].count) != base {
            return Err(invalid("Lumped observer base does not match the Direct observer launch."));
        }
        let source = stages[..observe]
            .iter()
            .position(|s| s.entry == "harp_rust_port_byval")
            .ok_or_else(|| invalid("Missing Direct rank-one port stage for lumped elements."))?;
        stages[source] = Stage {
            module,
            entry: "harp_lumped_port_byval",
            descriptor: port_image,
            count: PORT_BLOCK * (1 + lumped.count.div_ceil(PORT_BLOCK)),
        };
        stages[observe] = Stage {
            module,
            entry: "harp_lumped_observe_byval",
            descriptor: observe_image,
            count: base + lumped.count * lumped.frequencies,
        };
    } else {
        stages.insert(
            observe,
            Stage {
                module,
                entry: "harp_lumped_f32",
                descriptor: lumped.descriptor,
                count: lumped.count * 256,
            },
        );
    }
    Ok(())
}

pub(crate) fn encode(elements: &[PreparedElement]) -> [Vec<u8>; 6] {
    let mut offsets = Vec::with_capacity(8 * (elements.len() + 1));
    let mut indices = Vec::new();
    let mut weights = Vec::new();
    let mut coefficients = Vec::with_capacity(64 * elements.len());
    let mut response = Vec::new();
    let mut metrics = Vec::with_capacity(16 * elements.len());
    let mut count = 0u64;
    offsets.extend(count.to_ne_bytes());
    for element in elements {
        for (&index, &weight) in element.indices.iter().zip(&element.weights) {
            indices.extend((index as u64).to_ne_bytes());
            weights.extend(weight.to_ne_bytes());
        }
        count += element.indices.len() as u64;
        offsets.extend(count.to_ne_bytes());
        for &value in &element.response {
            response.extend(value.to_ne_bytes());
        }
        metrics.extend(element.beta.to_ne_bytes());
        metrics.extend(element.inverse_denominator.to_ne_bytes());
        let c = element.coefficients;
        for value in [c.topology, c.has_inductor, c.has_capacitor, 0] {
            coefficients.extend(value.to_ne_bytes());
        }
        for value in [
            c.conductance_s,
            c.history_i,
            c.history_v,
            c.inductor_step,
            c.capacitor_step,
            c.r_ohm,
        ] {
            coefficients.extend(value.to_ne_bytes());
        }
    }
    [offsets, indices, weights, response, coefficients, metrics]
}

pub(crate) fn binding(elements: &[PreparedElement]) -> Vec<u8> {
    let mut out = b"lumped-elements/1".to_vec();
    out.extend((elements.len() as u64).to_ne_bytes());
    for bytes in encode(elements) {
        out.extend((bytes.len() as u64).to_ne_bytes());
        out.extend(bytes);
    }
    out
}

pub(crate) struct Allocation {
    pub descriptor: usize,
    pub dft: usize,
    pub state: usize,
    pub old_voltage: usize,
    pub count: usize,
    pub frequencies: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fused_descriptor_has_exact_two_pointer_wire_shape() {
        use metaclaw_harp_device::{lumped::{LumpedObserveParams, LumpedPortParams}, stage::PortParams};
        assert_eq!(core::mem::size_of::<LumpedPortParams>(), 33 * 8);
        assert_eq!(core::mem::offset_of!(LumpedPortParams, lumped), core::mem::size_of::<PortParams>());
        assert_eq!(core::mem::size_of::<LumpedObserveParams>(), 19 * 8);
        assert_eq!(core::mem::offset_of!(LumpedObserveParams, step), 0);
        assert_eq!(core::mem::offset_of!(LumpedObserveParams, base), 8);
        assert_eq!(core::mem::offset_of!(LumpedObserveParams, lumped), 16);
        assert_eq!(core::mem::offset_of!(LumpedObserveParams, reserved), 18 * 8);
    }
    #[test]
    fn rank_one_fuses_in_source_slot_and_fallback_preserves_observer_order() {
        let allocation = Allocation {
            descriptor: 13,
            dft: 14,
            state: 15,
            old_voltage: 16,
            count: 10,
            frequencies: 101,
        };
        let make = |entry| Stage {
            module: 2,
            entry,
            descriptor: 3,
            count: 256,
        };
        for observer_count in [256, 2048] {
            let mut stages = vec![
                make("harp_rust_e_packed_byval"),
                make("harp_rust_port_byval"),
                make("harp_rust_copper_update"),
                make("harp_rust_observe"),
            ];
            stages[3].count = observer_count;
            append_stage(&mut stages, 2, &allocation, Some((19, 20, observe_base(observer_count))))
                .unwrap();
            assert_eq!(
                stages,
                [
                    make("harp_rust_e_packed_byval"),
                    Stage {
                        module: 2,
                        entry: "harp_lumped_port_byval",
                        descriptor: 19,
                        count: 512,
                    },
                    make("harp_rust_copper_update"),
                    Stage {
                        module: 2,
                        entry: "harp_lumped_observe_byval",
                        descriptor: 20,
                        count: observe_base(observer_count) + 1010,
                    },
                ],
            );
            // A wrong base or a sparse observer refuses without touching the list.
            for (observer, base) in [
                ("harp_rust_observe", observe_base(observer_count) + 32),
                ("harp_rust_observe_sparse", observe_base(observer_count)),
            ] {
                let mut refused = vec![
                    make("harp_rust_e_packed_byval"),
                    make("harp_rust_port_byval"),
                    make(observer),
                ];
                refused[2].count = observer_count;
                let before = refused.clone();
                assert!(append_stage(&mut refused, 2, &allocation, Some((19, 20, base))).is_err());
                assert_eq!(refused, before);
            }
        }
        let mut missing_port = vec![make("harp_rust_observe")];
        assert!(append_stage(&mut missing_port, 2, &allocation, Some((19, 20, 256))).is_err());
        assert_eq!(missing_port, [make("harp_rust_observe")]);
        assert!(append_stage(&mut Vec::new(), 2, &allocation, None).is_err());
        let mut uniform = vec![make("harp_rust_port_byval"), make("harp_rust_observe")];
        append_stage(&mut uniform, 2, &allocation, None).unwrap();
        assert_eq!(uniform[1].count, 10 * 256);
        assert_eq!(
            uniform.iter().map(|s| s.entry).collect::<Vec<_>>(),
            [
                "harp_rust_port_byval",
                "harp_lumped_f32",
                "harp_rust_observe"
            ]
        );
        let mut stages = vec![
            make("harp_rust_port_edges"),
            make("harp_rust_port_edges_observe"),
            make("harp_rust_observe"),
        ];
        append_stage(&mut stages, 2, &allocation, None).unwrap();
        assert_eq!(stages[2].count, 10 * 256);
        assert_eq!(
            stages.iter().map(|s| s.entry).collect::<Vec<_>>(),
            [
                "harp_rust_port_edges",
                "harp_rust_port_edges_observe",
                "harp_lumped_f32",
                "harp_rust_observe"
            ]
        );
        let mut sparse = vec![make("harp_rust_port_byval"), make("harp_rust_observe_sparse")];
        append_stage(&mut sparse, 2, &allocation, None).unwrap();
        assert_eq!(sparse[1].count, 10 * 256);
        assert_eq!(
            sparse.iter().map(|s| s.entry).collect::<Vec<_>>(),
            ["harp_rust_port_byval", "harp_lumped_f32", "harp_rust_observe_sparse"]
        );
    }

    #[test]
    fn observe_count_and_base() {
        let view = [7; 16];
        for (frequencies, base, count) in [(1, 32, 42), (101, 128, 1138)] {
            let image = observe_image(3, frequencies, &view);
            assert_eq!(image.len(), 3 + view.len());
            assert_eq!(image[0..2], [3, base]);
            assert_eq!(image[2..18], view);
            assert_eq!(image[18], 0);
            assert_eq!(observe_base(frequencies) + 10 * frequencies, count);
        }
    }
}
