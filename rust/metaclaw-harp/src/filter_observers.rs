//! Line-reference and modal-energy observers for filter standards, ported from the Python solver.
//!
//! Faithful Rust port of the FIL-024 observers `metaclaw_solvers/harp/line_reference.py`
//! ([`line_reference`]: field-integral V/I, native cross-section capacitance,
//! Marks-Williams impedance and the line-reference receipt) and
//! `metaclaw_solvers/harp/modal_energy.py` ([`modal_energy`]: subdomain
//! partition of the native curl, exact per-step channel ledger, windowed DFT,
//! modal projection, matrix-pencil poles, channel Q values and admission).
//! Everything is pure post-processing on a compiled [`PhysicalMesh`] and
//! observed binary64 field data; nothing here runs a solve, changes a HARP
//! default or awards qualification. Parity with the Python reference is
//! checked by `tests/filter_observers_parity.rs`.
#![forbid(unsafe_code)]

pub mod line_reference;
pub mod modal_energy;
pub mod numeric;

pub use numeric::C64;

use crate::Layout;
use crate::physical::PhysicalMesh;
use core::fmt;

/// Refusal of an observer input. `Display` reproduces the Python
/// `ValueError` text where the reference raises one; variants marked
/// Rust-only replace a Python `IndexError`/`ZeroDivisionError` or a silent
/// non-finite result with an explicit refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObserverError {
    // line reference
    InvalidAxes,
    VoltagePathNotTiled,
    LoopExtents,
    LoopNotTiled,
    PhasorAlignment,
    NonFinitePhasors,
    GammaUnavailable,
    HalfWavelength,
    InvalidKappa,
    StripGroundSets,
    DirichletOuter,
    IsolatedFreeNodes,
    NotNodePlane,
    NoConductor,
    ConnectedStripGround,
    FloatingConductor,
    FitCount,
    CapacitanceBoundaries,
    // modal energy
    MaskShape,
    EmptySubdomain,
    NonFiniteCurl,
    LossRate,
    TerminalSupport(String),
    TerminalStraddles(String),
    TerminalOutside(String),
    TerminalLabels,
    TerminalOverlap,
    InvalidBox,
    ClearanceCells,
    CpmlClearance { axis: usize, cells: usize },
    NativeLoss(&'static str),
    InvalidDt,
    TerminalStates,
    NoSteps,
    SamplesShape,
    ProjectionInputs,
    PoleNotDecaying,
    TooFewFrequencies,
    TooFewSamples,
    PencilWindow,
    PencilPairs,
    PhasorCoverage,
    TerminalPhasors,
    // Rust-only refusals
    SingularStatic,
    MeshShape,
    NodeIndex,
    CpmlLayers,
    SparseShape,
    StateShape,
    Decomposition,
    ZeroDivision,
    Identity,
    ReservedTerminalLabel(String),
}

impl fmt::Display for ObserverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use numeric::py_repr;
        match self {
            Self::InvalidAxes => f.write_str("Distinct propagation and vertical axes are required"),
            Self::VoltagePathNotTiled => {
                f.write_str("Voltage path is not tiled by stored primal edges on the declared line")
            }
            Self::LoopExtents => f.write_str("Loop bounds need positive extents"),
            Self::LoopNotTiled => f.write_str("Current loop side is not tiled by stored dual H segments"),
            Self::PhasorAlignment => f.write_str("Aligned excitation-by-plane V and I phasors are required"),
            Self::NonFinitePhasors => f.write_str("Finite V/I phasors are required"),
            Self::GammaUnavailable => {
                f.write_str("gamma must be supplied or three equally spaced V planes observed")
            }
            Self::HalfWavelength => f.write_str(
                "Plane spacing is too close to a half-wavelength multiple for a stable fit",
            ),
            Self::InvalidKappa => f.write_str("Positive finite kappa per (node, node) edge is required"),
            Self::StripGroundSets => f.write_str("Disjoint nonempty strip and ground node sets are required"),
            Self::DirichletOuter => f.write_str("Dirichlet bracket requires declared outer nodes"),
            Self::IsolatedFreeNodes => f.write_str("Isolated free nodes make the static problem singular"),
            Self::NotNodePlane => f.write_str("Capacitance plane must be a primal node plane"),
            Self::NoConductor => f.write_str("No PEC conductor nodes on the capacitance plane"),
            Self::ConnectedStripGround => {
                f.write_str("Strip and ground are one connected PEC component on this plane")
            }
            Self::FloatingConductor => {
                f.write_str("Additional floating PEC components on the plane are not modelled")
            }
            Self::FitCount => f.write_str("One line fit per frequency is required"),
            Self::CapacitanceBoundaries => {
                f.write_str("Neumann capacitance and a Dirichlet bracket are required")
            }
            Self::MaskShape => f.write_str(
                "Boolean electric/magnetic subdomain masks matching the curl shape are required",
            ),
            Self::EmptySubdomain => {
                f.write_str("The declared subdomain contains no electric or magnetic states")
            }
            Self::NonFiniteCurl => f.write_str("Finite curl entries are required"),
            Self::LossRate => f.write_str("A finite nonnegative per-electric-state loss rate is required"),
            Self::TerminalSupport(label) => {
                write!(f, "Terminal {} needs unique finite electric support", py_repr(label))
            }
            Self::TerminalStraddles(label) => {
                write!(f, "Terminal {} straddles the subdomain boundary", py_repr(label))
            }
            Self::TerminalOutside(label) => write!(
                f,
                "Terminal {} lies outside D; its work would be counted as flux",
                py_repr(label)
            ),
            Self::TerminalLabels => f.write_str("Terminal labels must be distinct"),
            Self::TerminalOverlap => f.write_str("Terminal supports overlap"),
            Self::InvalidBox => f.write_str("A finite box with positive extents is required"),
            Self::ClearanceCells => f.write_str("cpml_clearance_cells must be an integer >= 2"),
            Self::CpmlClearance { axis, cells } => {
                write!(f, "Observer box axis {axis} is within {cells} cells of CPML")
            }
            Self::NativeLoss(name) => write!(
                f,
                "Native {name} inside the observer box is not transcribed in this revision; refused instead of omitted"
            ),
            Self::InvalidDt => f.write_str("A positive finite dt is required"),
            Self::TerminalStates => {
                f.write_str("One finite (V_mid, I) pair per partition terminal is required")
            }
            Self::NoSteps => f.write_str("No observed steps"),
            Self::SamplesShape => f.write_str("samples must be states by sample times"),
            Self::ProjectionInputs => {
                f.write_str("DFT states by declared frequencies and at least one pole are required")
            }
            Self::PoleNotDecaying => f.write_str("Poles must be decaying with positive angular frequency"),
            Self::TooFewFrequencies => {
                f.write_str("At least one declared DFT frequency per mode is required")
            }
            Self::TooFewSamples => f.write_str("Too few samples for the requested mode count"),
            Self::PencilWindow => f.write_str("window shape cannot be larger than input array shape"),
            Self::PencilPairs => {
                f.write_str("Matrix pencil did not return the requested conjugate pole pairs")
            }
            Self::PhasorCoverage => f.write_str(
                "Phasors must cover exactly the partition's observed states for every pole",
            ),
            Self::TerminalPhasors => f.write_str("Terminal channels require projected terminal (V, I) phasors"),
            Self::SingularStatic => f.write_str(
                "A free node component has no path to a fixed conductor; the static problem is singular",
            ),
            Self::MeshShape => f.write_str("Mesh arrays do not match the compiled layout"),
            Self::NodeIndex => f.write_str("Node index outside the declared node count"),
            Self::CpmlLayers => f.write_str("CPML layer counts exceed the axis"),
            Self::SparseShape => f.write_str("Sparse operator storage is inconsistent with its shape"),
            Self::StateShape => f.write_str("State or phasor lengths do not match the partition"),
            Self::Decomposition => f.write_str("Dense decomposition did not converge"),
            Self::ZeroDivision => f.write_str("division by zero"),
            Self::Identity => f.write_str("Receipt identity must be a JSON object"),
            Self::ReservedTerminalLabel(label) => write!(
                f,
                "Terminal label {} collides with a field channel name",
                py_repr(label)
            ),
        }
    }
}

impl std::error::Error for ObserverError {}

/// Structural admission of a compiled mesh before observer construction.
pub(crate) fn check_mesh(mesh: &PhysicalMesh) -> Result<(), ObserverError> {
    let layout = &mesh.layout;
    if layout.validate().is_err()
        || (0..3).any(|a| {
            mesh.axes[a].len() < 3
                || mesh.axes[a].len() - 1 != layout.v[a] as usize
                || mesh.axes[a].iter().any(|x| !x.is_finite())
                || mesh.axes[a].windows(2).any(|w| w[0] >= w[1])
        })
    {
        return Err(ObserverError::MeshShape);
    }
    let (ne, nh) = (layout.count(true), layout.count(false));
    let cells: usize = (0..3).map(|a| layout.v[a] as usize).sum();
    if mesh.ie.len() != ne
        || mesh.pec.len() != ne
        || mesh.loss.len() != ne
        || mesh.copper_loss.len() != ne
        || mesh.dielectric_loss.len() != ne
        || mesh.sh.len() != nh
        || mesh.widths.len() != cells
    {
        return Err(ObserverError::MeshShape);
    }
    Ok(())
}

/// Component and physical grid index (`field_observer._decode`): E_c is a
/// cell along c and a node elsewhere (stored E omits the outer tangential
/// nodes, so its node index is shifted by one); H_c is a node along c.
pub(crate) fn native_decode(layout: &Layout, t: usize, magnetic: bool) -> (usize, [usize; 3]) {
    let (c, mut g) = layout.decode(t, !magnetic);
    if !magnetic {
        for (a, x) in g.iter_mut().enumerate() {
            if a != c {
                *x += 1;
            }
        }
    }
    (c, g)
}

/// Physical coordinates of every compiled native E or H state.
///
/// E_c sits at the cell centre along c and a node along the other axes; H_c
/// at a node along c and cell centres elsewhere.
pub fn native_coordinates(
    mesh: &PhysicalMesh,
    magnetic: bool,
) -> Result<Vec<[f64; 3]>, ObserverError> {
    check_mesh(mesh)?;
    let centre: [Vec<f64>; 3] = core::array::from_fn(|a| numeric::centres(&mesh.axes[a]));
    let total = mesh.layout.count(!magnetic);
    Ok((0..total)
        .map(|t| {
            let (c, g) = native_decode(&mesh.layout, t, magnetic);
            core::array::from_fn(|a| {
                let cell = if magnetic { c != a } else { c == a };
                if cell {
                    centre[a][g[a].min(centre[a].len() - 1)]
                } else {
                    mesh.axes[a][g[a].min(mesh.axes[a].len() - 1)]
                }
            })
        })
        .collect())
}
