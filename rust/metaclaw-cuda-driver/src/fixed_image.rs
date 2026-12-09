//! Closed repository-owned image selection. No paths, environment or AOT inputs.
//! An artifact target is not native parity or physical qualification.
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum CanonicalArchitecture {
    /// Original local route; existing constructors always select this variant.
    #[default]
    Sm89,
    /// Explicit Ampere image. Native parity remains a separate admission gate.
    Sm86,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct FixedImageProvenance {
    pub artifact: &'static str,
    pub ptx_target: &'static str,
    pub kernel_family: &'static str,
    pub source_record: &'static str,
}

#[derive(Clone, Copy)]
pub(crate) enum KernelFamily {
    Yee,
    Temporal,
}

pub(crate) struct FixedImage {
    pub ptx: &'static str,
    pub provenance: FixedImageProvenance,
}

pub(crate) fn image(architecture: CanonicalArchitecture, family: KernelFamily) -> FixedImage {
    let kernel_family = match family {
        KernelFamily::Yee => "canonical_yee_fp64",
        KernelFamily::Temporal => "raw_temporal_fp64",
    };
    let (ptx, artifact, ptx_target, source_record) = match (architecture, family) {
        (CanonicalArchitecture::Sm89, KernelFamily::Yee) => (
            include_str!("../assets/harp_fp64_sm89.ptx"),
            "harp_fp64_sm89.ptx",
            "sm_89",
            "assets/README.md: original fixed canonical image",
        ),
        (CanonicalArchitecture::Sm89, KernelFamily::Temporal) => (
            include_str!("../assets/harp_temporal_fp64_sm89.ptx"),
            "harp_temporal_fp64_sm89.ptx",
            "sm_89",
            "assets/README.md: original fixed temporal image",
        ),
        (CanonicalArchitecture::Sm86, _) => (
            include_str!("../assets/harp_fp64_sm86.ptx"),
            "harp_fp64_sm86.ptx",
            "sm_86",
            "assets/SM86_PROVENANCE.md: 2026-11-07T01:40:47.816Z",
        ),
    };
    FixedImage {
        ptx,
        provenance: FixedImageProvenance {
            artifact,
            ptx_target,
            kernel_family,
            source_record,
        },
    }
}

/// Isolated observation family; no runtime path or caller-supplied image.
pub(crate) fn observation_image(architecture: CanonicalArchitecture) -> FixedImage {
    let (ptx, artifact, ptx_target) = match architecture {
        CanonicalArchitecture::Sm89 => (
            include_str!("../assets/harp_resident_observation_fp64_sm89.ptx"),
            "harp_resident_observation_fp64_sm89.ptx",
            "sm_89",
        ),
        CanonicalArchitecture::Sm86 => (
            include_str!("../assets/harp_resident_observation_fp64_sm86.ptx"),
            "harp_resident_observation_fp64_sm86.ptx",
            "sm_86",
        ),
    };
    FixedImage {
        ptx,
        provenance: FixedImageProvenance {
            artifact,
            ptx_target,
            kernel_family: "raw_resident_observation_fp64",
            source_record: "assets/OBSERVATION_PROVENANCE.md",
        },
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_is_original_image_for_both_families() {
        assert_eq!(
            CanonicalArchitecture::default(),
            CanonicalArchitecture::Sm89
        );
        assert_eq!(
            image(CanonicalArchitecture::default(), KernelFamily::Yee).ptx,
            include_str!("../assets/harp_fp64_sm89.ptx")
        );
        assert_eq!(
            image(CanonicalArchitecture::default(), KernelFamily::Temporal).ptx,
            include_str!("../assets/harp_temporal_fp64_sm89.ptx")
        );
    }
    #[test]
    fn every_closed_selection_has_matching_target_and_entries() {
        for arch in [CanonicalArchitecture::Sm89, CanonicalArchitecture::Sm86] {
            for family in [KernelFamily::Yee, KernelFamily::Temporal] {
                let selected = image(arch, family);
                assert!(selected.ptx.lines().any(
                    |line| line.trim() == format!(".target {}", selected.provenance.ptx_target)
                ));
                for entry in ["harp_f64_e", "harp_f64_h"] {
                    assert!(selected.ptx.contains(&format!(".entry {entry}(")));
                }
                if matches!(family, KernelFamily::Temporal) {
                    assert!(selected.ptx.contains(".entry harp_temporal_f64_add("));
                }
                assert!(!selected.ptx.as_bytes().contains(&0));
                let entries = match family {
                    KernelFamily::Yee => &["harp_f64_e", "harp_f64_h"][..],
                    KernelFamily::Temporal => {
                        &["harp_f64_e", "harp_f64_h", "harp_temporal_f64_add"][..]
                    }
                };
                for entry in entries {
                    let marker = format!(".visible .entry {entry}(");
                    let body = selected
                        .ptx
                        .split_once(&marker)
                        .expect("entry")
                        .1
                        .split("\n.visible .entry ")
                        .next()
                        .unwrap();
                    assert!(!body.contains("fma.rn.f64"), "{entry}");
                    assert!(!body.contains("fma.rn.f32"), "{entry}");
                }
            }
        }
    }
    #[test]
    fn explicit_architectures_preserve_pre_native_resource_refusal() {
        for arch in [CanonicalArchitecture::Sm89, CanonicalArchitecture::Sm86] {
            assert!(
                crate::canonical::CanonicalTileKernel::new_for_architecture(
                    0,
                    0,
                    1024 * 1024 * 1024,
                    1,
                    1.0,
                    arch
                )
                .is_err()
            );
            assert!(
                crate::temporal::TemporalTileKernel64::new_for_architecture(
                    0,
                    0,
                    1024 * 1024 * 1024,
                    1,
                    1.0,
                    arch
                )
                .is_err()
            );
        }
    }
    #[test]
    fn ampere_selection_has_explicit_provenance_and_no_runtime_image_input() {
        let yee = image(CanonicalArchitecture::Sm86, KernelFamily::Yee);
        let temporal = image(CanonicalArchitecture::Sm86, KernelFamily::Temporal);
        assert_eq!(yee.ptx, temporal.ptx);
        assert_eq!(yee.provenance.artifact, "harp_fp64_sm86.ptx");
        assert_eq!(yee.provenance.ptx_target, "sm_86");
        assert_ne!(
            yee.provenance.kernel_family,
            temporal.provenance.kernel_family
        );
        assert!(
            yee.provenance
                .source_record
                .contains("2026-11-07T01:40:47.816Z")
        );
    }
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    fn fragment(arch: CanonicalArchitecture) -> &'static str {
        match arch {
            CanonicalArchitecture::Sm86 => {
                include_str!("../assets/observation/harp_resident_f64_observe_sm86.ptx.inc")
            }
            CanonicalArchitecture::Sm89 => {
                include_str!("../assets/observation/harp_resident_f64_observe_sm89.ptx.inc")
            }
        }
    }

    #[test]
    fn observation_images_preserve_every_existing_byte_and_select_closed_provenance() {
        for architecture in [CanonicalArchitecture::Sm86, CanonicalArchitecture::Sm89] {
            let old = image(architecture, KernelFamily::Temporal);
            let selected = observation_image(architecture);
            assert_eq!(
                selected.ptx,
                format!(
                    "{}
{}",
                    old.ptx,
                    fragment(architecture)
                )
            );
            assert_eq!(
                selected.provenance.kernel_family,
                "raw_resident_observation_fp64"
            );
            assert_eq!(selected.provenance.ptx_target, old.provenance.ptx_target);
            assert_ne!(selected.provenance.artifact, old.provenance.artifact);
            assert!(
                selected.ptx.lines().any(
                    |line| line.trim() == format!(".target {}", selected.provenance.ptx_target)
                )
            );
            assert_eq!(
                selected
                    .ptx
                    .matches(".entry harp_resident_f64_observe(")
                    .count(),
                1
            );
            assert_eq!(
                selected.ptx.matches(".visible .entry ").count(),
                old.ptx.matches(".visible .entry ").count() + 1
            );
            assert!(!selected.ptx.as_bytes().contains(&0));
        }
    }

    #[test]
    fn rust_observation_entry_has_exact_division_and_separate_fp64_rounding() {
        for architecture in [CanonicalArchitecture::Sm86, CanonicalArchitecture::Sm89] {
            let source = fragment(architecture);
            let normalized = source.split_whitespace().collect::<Vec<_>>().join(" ");
            assert_eq!(source.matches(".param .u64").count(), 1);
            for offset in [16, 24, 32, 40, 48, 56, 64] {
                assert!(source.contains(&format!("[%rd1+{offset}]")));
            }
            // LLVM selects E at descriptor base and H at base+8.
            assert!(normalized.contains("mov.b64 %rd38, %rd1;"));
            assert!(normalized.contains("add.s64 %rd38, %rd1, 8;"));
            assert!(normalized.contains("ld.global.b64 %rd12, [%rd38];"));
            assert!(normalized.contains("setp.ge.u64 %p1, %rd2, %rd7;"));
            assert!(normalized.contains("setp.lt.u64 %p2, %rd39, %rd3;"));
            assert!(normalized.contains("sub.s64 %rd39, %rd39, %rd3;"));
            assert!(normalized.contains("setp.ge.u64 %p3, %rd39, %rd11;"));
            assert!(normalized.contains("mov.b64 %rd37, 3;"));
            assert!(normalized.contains("mad.lo.s64 %rd17, %rd2, 24, %rd16;"));
            assert_eq!(source.matches("div.rn.f64").count(), 1);
            assert_eq!(source.matches("mul.rn.f64").count(), 3);
            assert_eq!(source.matches("add.rn.f64").count(), 3);
            assert!(normalized.contains(concat!(
                "div.rn.f64 %rd30, %rd20, %rd23; ",
                "mul.rn.f64 %rd31, %rd30, %rd24; ",
                "add.rn.f64 %rd32, %rd31, %rd27; ",
                "mul.rn.f64 %rd33, %rd30, %rd25; ",
                "add.rn.f64 %rd34, %rd33, %rd28; ",
                "mul.rn.f64 %rd35, %rd30, %rd26; ",
                "add.rn.f64 %rd36, %rd35, %rd29; ",
                "st.b64 [%rd17], %rd32; ",
                "st.b64 [%rd17+8], %rd34; ",
                "st.b64 [%rd17+16], %rd36;"
            )));
            for forbidden in [
                "fma.",
                "mad.rn.f64",
                "atom.",
                "red.",
                "approx",
                "sin.",
                "cos.",
                "call",
            ] {
                assert!(!source.contains(forbidden), "{forbidden}");
            }
        }
    }
}
