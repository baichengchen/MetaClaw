//! Attest the PEC constraint mask installed in an owned HARP antenna operator.
//!
//! Port of `python/metaclaw_solvers/harp/antenna_native_mask.py`. The native
//! E update zeroes every electric DOF whose `pec` byte is set. The attestation
//! reads the installed byte mask, checks the actual mesh axes, layouts and DOF
//! counts against the declared lowering, and reports the declared fixed/design
//! edges with the design bits found installed. The candidate supplies only the
//! independent expectation; its mask is never echoed as installed state.
//! Electric outer truncation is implicit in the native grid and has no DOF or
//! mask bit. Passing attests the executed constraint set, not field accuracy
//! or convergence.
//!
//! The declared lowering (`workspace_geometry.lower_scene` and
//! `candidate_mask`) and the declared copper interior exclusion
//! (`compile_scene` + `install_surface_geometry`) are computed by the caller
//! and passed in explicitly. Python container, dtype, contiguity and
//! CUDA-tensor residency checks are enforced here by the Rust types.

use serde_json::{Value, json};

use super::pyfmt::repr;
use super::{AnalysisError, ErrorKind};

pub const SCHEMA: &str = "metaclaw.antenna-native-mask/1";

/// Whole Yee edge `[component, i, j, k]` in node indices.
pub type YeeEdge = [i64; 4];

const LAYOUT_FIELDS: [(&str, usize, usize); 7] = [
    ("cell counts", 0, 3),
    ("reserved slot", 3, 4),
    ("electric dims", 4, 13),
    ("electric offsets", 13, 16),
    ("magnetic dims", 16, 25),
    ("magnetic offsets", 25, 28),
    ("width offsets", 28, 31),
];

fn value_error(message: impl Into<String>) -> AnalysisError {
    AnalysisError::new(ErrorKind::Value, message)
}

/// 31-slot native layout and electric DOF count implied by declared node axes.
///
/// E_c spans the n_c cells along c and only the n_a-1 internal nodes across c;
/// H_c spans n_c+1 dual nodes along c and the cells across c. Slots: cells, a
/// reserved zero, E dims, E offsets, H dims, H offsets, per-axis width offsets.
pub fn declared_layout(axes: [&[f64]; 3]) -> Result<([i32; 31], i64), AnalysisError> {
    let n = axes.map(|a| a.len() as i64 - 1);
    let electric = [0, 1, 2].map(|c| [0, 1, 2].map(|a| if a == c { n[a] } else { n[a] - 1 }));
    let magnetic = [0, 1, 2].map(|c| [0, 1, 2].map(|a| if a == c { n[a] + 1 } else { n[a] }));
    let e = electric.map(|d| d.iter().product::<i64>());
    let h = magnetic.map(|d| d.iter().product::<i64>());
    let mut values = Vec::with_capacity(31);
    values.extend(n);
    values.push(0);
    values.extend(electric.iter().flatten());
    values.extend([0, e[0], e[0] + e[1]]);
    values.extend(magnetic.iter().flatten());
    values.extend([0, h[0], h[0] + h[1]]);
    values.extend([0, n[0], n[0] + n[1]]);
    let ne = e.iter().sum::<i64>();
    let too_large = values.iter().chain([&ne]).any(|&v| v > i64::from(i32::MAX));
    let too_small = values.iter().any(|&v| v < i64::from(i32::MIN));
    if too_large || too_small {
        return Err(value_error("Declared grid exceeds the native int32 layout"));
    }
    let mut layout = [0i32; 31];
    for (slot, v) in layout.iter_mut().zip(values) {
        *slot = v as i32;
    }
    Ok((layout, ne))
}

/// Native E indices of whole Yee edges `[c, i, j, k]` under the actual layout.
///
/// Along c the index is the cell. Across c it is a node and only internal
/// nodes carry native unknowns, so those indices shift by -1. An edge on the
/// implicit outer truncation has no DOF: it is rejected, never clipped.
pub fn electric_dofs(layout: &[i32; 31], edges: &[YeeEdge]) -> Result<Vec<i64>, AnalysisError> {
    if edges.iter().any(|e| !(0..=2).contains(&e[0])) {
        return Err(value_error(
            "Declared edges must be [component, i, j, k] with component 0, 1 or 2",
        ));
    }
    edges
        .iter()
        .map(|e| {
            let c = e[0] as usize;
            let dims = [0, 1, 2].map(|a| i64::from(layout[4 + 3 * c + a]));
            let position = [0, 1, 2].map(|a| e[1 + a] - i64::from(a != c));
            if (0..3).any(|a| position[a] < 0 || position[a] >= dims[a]) {
                return Err(value_error(
                    "A declared edge lies on the implicit outer electric truncation or outside the native grid",
                ));
            }
            Ok(i64::from(layout[13 + c])
                + (position[0] * dims[1] + position[1]) * dims[2]
                + position[2])
        })
        .collect()
}

/// Edge `[c, i, j, k]` of one native E index, decoded as the native loop does.
pub fn electric_edge(layout: &[i32; 31], index: i64) -> YeeEdge {
    let c = if index >= i64::from(layout[15]) {
        2
    } else if index >= i64::from(layout[14]) {
        1
    } else {
        0
    };
    let (d1, d2) = (i64::from(layout[5 + 3 * c]), i64::from(layout[6 + 3 * c]));
    let local = index - i64::from(layout[13 + c]);
    let g = [local / (d1 * d2), local / d2 % d1, local % d2];
    [
        c as i64,
        g[0] + i64::from(c != 0),
        g[1] + i64::from(c != 1),
        g[2] + i64::from(c != 2),
    ]
}

fn edge_repr(edge: &YeeEdge) -> String {
    format!("[{}, {}, {}, {}]", edge[0], edge[1], edge[2], edge[3])
}

/// The declared lowering and candidate expectation, computed independently
/// of the installed state (`lower_scene(scene, enforce_worker_limits=False,
/// port_convention='positive_to_negative', ...)` and `candidate_mask`).
#[derive(Clone, Copy, Debug)]
pub struct DeclaredLowering<'a> {
    pub axes: [&'a [f64]; 3],
    pub design_edges: &'a [YeeEdge],
    pub fixed_pec_edges: &'a [YeeEdge],
    /// `lowered['port']['source_edges']`: indices into `design_edges`.
    pub source_edges: &'a [usize],
    /// `candidate_mask(lowered, candidate)` over `design_edges`.
    pub expected: &'a [bool],
    /// `case['candidate']['id']`, quoted with Python `repr` in refusals.
    pub candidate_id: &'a Value,
}

/// A CUDA local mode's E ownership map (0 free, 1 PEC, 2 local) and its
/// declared local partition (`evaluator.local_indices`).
#[derive(Clone, Copy, Debug)]
pub struct LocalOwnership<'a> {
    pub e_kind: &'a [u8],
    pub local_indices: &'a [usize],
}

/// The evaluator state the attestation reads. `None` buffers are unavailable
/// (closed or incomplete evaluator).
#[derive(Clone, Copy, Debug)]
pub struct InstalledNative<'a> {
    /// `case.get('auxiliary_fixture') is not None`.
    pub auxiliary_fixture: bool,
    /// `evaluator.device`; only `"cpu"` and `"cuda"` are attested.
    pub device: &'a str,
    pub executed_mode: Option<&'a str>,
    /// `evaluator.response_policy is not None`.
    pub response_policy: bool,
    pub mesh_axes: &'a [&'a [f64]],
    pub mesh_layout: &'a [i32],
    /// Host snapshot of `buffers['layout']`.
    pub layout_buffer: Option<&'a [i32]>,
    /// The ctypes `layout_param` captured into every CUDA launch.
    pub launch_layout: Option<&'a [i32]>,
    pub mesh_ne: usize,
    pub evaluator_ne: usize,
    /// Host snapshot of `buffers['pec']`.
    pub pec: Option<&'a [u8]>,
    /// The executed CUDA local mode's ownership map, when one is running.
    pub local: Option<LocalOwnership<'a>>,
    /// Declared copper interior exclusion (`compile_scene` +
    /// `install_surface_geometry`) when the evaluator has a copper surface.
    pub copper_exclusion: Option<&'a [u8]>,
}

/// The attested record (`schema`, `design_edges`, `fixed_pec_edges`, `selected`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeMask {
    pub design_edges: Vec<YeeEdge>,
    pub fixed_pec_edges: Vec<YeeEdge>,
    pub selected: Vec<bool>,
}

impl NativeMask {
    pub fn to_json(&self) -> Value {
        json!({
            "schema": SCHEMA,
            "design_edges": self.design_edges,
            "fixed_pec_edges": self.fixed_pec_edges,
            "selected": self.selected,
        })
    }
}

fn take(installed: &[bool], indices: &[i64]) -> Result<Vec<bool>, AnalysisError> {
    indices
        .iter()
        .map(|&i| {
            usize::try_from(i)
                .ok()
                .and_then(|i| installed.get(i).copied())
                .ok_or_else(|| {
                    AnalysisError::new(
                        ErrorKind::Index,
                        format!(
                            "index {i} is out of bounds for axis 0 with size {}",
                            installed.len()
                        ),
                    )
                })
        })
        .collect()
}

/// Declared fixed/design edges with the design bits actually installed.
///
/// Refuses unless the actual mesh axes, layout (and, on CUDA, the captured
/// launch layout) and DOF counts equal the declared lowering, every fixed edge
/// is installed, no driven source edge is clamped, the installed design bits
/// equal the candidate expectation, and no other native E DOF is constrained.
/// CUDA local modes clamp E through a separate `e_kind` map, attested only
/// when a response policy owns that map.
pub fn attest_native_mask(
    declared: &DeclaredLowering<'_>,
    installed: &InstalledNative<'_>,
) -> Result<NativeMask, AnalysisError> {
    if installed.auxiliary_fixture {
        return Err(value_error(
            "Native mask attestation covers declared scene/candidate cases, not auxiliary fixtures",
        ));
    }
    if !matches!(installed.device, "cpu" | "cuda") {
        return Err(value_error(
            "Native mask attestation needs an owned cpu or cuda evaluator",
        ));
    }
    let cuda = installed.device == "cuda";
    let local_cuda = cuda && installed.executed_mode != Some("direct");
    if local_cuda && !installed.response_policy {
        return Err(value_error(
            "CUDA local modes clamp E through their own e_kind map; only the direct CUDA PEC buffer is attested",
        ));
    }
    let (layout, ne) = declared_layout(declared.axes)?;
    if installed.mesh_axes.len() != 3 {
        return Err(value_error("Native mesh axes must be three node arrays"));
    }
    for ((name, actual), expected) in ["x", "y", "z"]
        .iter()
        .zip(installed.mesh_axes)
        .zip(declared.axes)
    {
        if actual.len() != expected.len() || actual.iter().zip(expected).any(|(a, b)| a != b) {
            return Err(value_error(format!(
                "Native mesh {name} axis differs from the declared lowering"
            )));
        }
    }
    let buffer = installed.layout_buffer.ok_or_else(|| {
        value_error("Native layout buffer is unavailable; the evaluator is closed or incomplete")
    })?;
    let mut layouts: Vec<(&str, &[i32])> = vec![
        ("mesh.layout", installed.mesh_layout),
        ("native layout buffer", buffer),
    ];
    if cuda {
        let launch = installed.launch_layout.ok_or_else(|| {
            value_error(
                "Captured CUDA launch layout is unavailable; the kernels read evaluator.layout_param",
            )
        })?;
        layouts.push(("captured CUDA launch layout", launch));
    }
    for (label, actual) in &layouts {
        if actual.len() != 31 {
            return Err(value_error(format!(
                "{label} must be the 31-entry int32 native layout"
            )));
        }
        let differing: Vec<&str> = LAYOUT_FIELDS
            .iter()
            .filter(|(_, lo, hi)| actual[*lo..*hi] != layout[*lo..*hi])
            .map(|(field, _, _)| *field)
            .collect();
        if !differing.is_empty() {
            return Err(value_error(format!(
                "{label} differs from the declared lowering in its {}",
                differing.join(", ")
            )));
        }
    }
    for (label, count) in [
        ("mesh.ne", installed.mesh_ne),
        ("evaluator.ne", installed.evaluator_ne),
    ] {
        if count as i128 != i128::from(ne) {
            return Err(value_error(format!(
                "{label} differs from the declared electric DOF count"
            )));
        }
    }
    let ne = ne as usize;
    let mut pec: Vec<u8> = installed
        .pec
        .ok_or_else(|| {
            value_error("Native pec buffer is unavailable; the evaluator is closed or incomplete")
        })?
        .to_vec();
    if local_cuda {
        let local = installed.local.ok_or_else(|| {
            AnalysisError::new(ErrorKind::Key, repr(&Value::from(installed.executed_mode)))
        })?;
        let kinds = local.e_kind;
        if kinds.len() != ne || kinds.iter().any(|&k| k > 2) {
            return Err(value_error("Native local E ownership map is invalid"));
        }
        let mut partition = vec![false; ne];
        for &i in local.local_indices {
            *partition.get_mut(i).ok_or_else(|| {
                AnalysisError::new(
                    ErrorKind::Index,
                    format!("index {i} is out of bounds for axis 0 with size {ne}"),
                )
            })? = true;
        }
        let owned_match = kinds.iter().zip(&partition).all(|(&k, &p)| (k == 2) == p);
        let pec_match =
            pec.len() == ne && kinds.iter().zip(&pec).all(|(&k, &b)| (k == 1) == (b != 0));
        if !owned_match || !pec_match {
            return Err(value_error(
                "Native local E ownership differs from local partition or installed PEC constraints",
            ));
        }
        pec = kinds.iter().map(|&k| u8::from(k == 1)).collect();
    }
    if pec.len() != ne {
        return Err(value_error(
            "Native PEC buffer must hold one uint8 byte per electric DOF",
        ));
    }
    if pec.iter().any(|&b| b > 1) {
        return Err(value_error(
            "Native PEC buffer holds values other than 0 and 1",
        ));
    }
    let installed_bits: Vec<bool> = pec.iter().map(|&b| b != 0).collect();
    let mesh_layout: [i32; 31] = installed
        .mesh_layout
        .try_into()
        .expect("mesh.layout length checked above");
    let design = electric_dofs(&mesh_layout, declared.design_edges)?;
    let fixed = electric_dofs(&mesh_layout, declared.fixed_pec_edges)?;
    let fixed_bits = take(&installed_bits, &fixed)?;
    let dropped: Vec<usize> = (0..fixed_bits.len()).filter(|&i| !fixed_bits[i]).collect();
    if let Some(&first) = dropped.first() {
        return Err(value_error(format!(
            "{} declared fixed PEC edges are not installed; first {}",
            dropped.len(),
            edge_repr(&declared.fixed_pec_edges[first])
        )));
    }
    let mut source = Vec::with_capacity(declared.source_edges.len());
    for &s in declared.source_edges {
        source.push(*design.get(s).ok_or_else(|| {
            AnalysisError::new(
                ErrorKind::Index,
                format!(
                    "index {s} is out of bounds for axis 0 with size {}",
                    design.len()
                ),
            )
        })?);
    }
    if take(&installed_bits, &source)?.iter().any(|&b| b) {
        return Err(value_error(
            "Installed PEC clamps the driven finite-port source edges",
        ));
    }
    let selected = take(&installed_bits, &design)?;
    if declared.expected.len() != selected.len() {
        return Err(value_error(format!(
            "operands could not be broadcast together with shapes ({},) ({},) ",
            selected.len(),
            declared.expected.len()
        )));
    }
    let mismatched: Vec<usize> = (0..selected.len())
        .filter(|&i| selected[i] != declared.expected[i])
        .collect();
    if let Some(&first) = mismatched.first() {
        return Err(value_error(format!(
            "Installed design bits differ from candidate {} at {} declared edges; first {} installed={}",
            repr(declared.candidate_id),
            mismatched.len(),
            edge_repr(&declared.design_edges[first]),
            if selected[first] { "True" } else { "False" }
        )));
    }
    let mut constrained = vec![false; ne];
    for &i in &fixed {
        constrained[i as usize] = true;
    }
    for (&i, &on) in design.iter().zip(&selected) {
        if on {
            constrained[i as usize] = true;
        }
    }
    if let Some(exclusion) = installed.copper_exclusion {
        // Absent interior conductor coordinates; tangential exterior surface E
        // remains solved through the coupled finite admittance.
        let same = exclusion.len() == ne
            && installed_bits
                .iter()
                .zip(exclusion)
                .all(|(&a, &b)| a == (b != 0));
        if !same {
            return Err(value_error(
                "Native copper interior exclusion differs from declared finite solid",
            ));
        }
        for (slot, &b) in constrained.iter_mut().zip(exclusion) {
            *slot |= b != 0;
        }
    }
    let extra: Vec<usize> = (0..ne)
        .filter(|&i| installed_bits[i] && !constrained[i])
        .collect();
    if let Some(&first) = extra.first() {
        return Err(value_error(format!(
            "{} installed PEC DOFs lie outside the declared fixed and selected constraints; first native DOF {first}, edge {}",
            extra.len(),
            edge_repr(&electric_edge(&mesh_layout, first as i64))
        )));
    }
    Ok(NativeMask {
        design_edges: declared.design_edges.to_vec(),
        fixed_pec_edges: declared.fixed_pec_edges.to_vec(),
        selected,
    })
}
