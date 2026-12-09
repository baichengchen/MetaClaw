"""Deterministic, no-launch catalog for supported filterlib entrypoints.

The filter library mixes reusable analytical APIs, artifact generators,
research workflows, demos, and externally gated solver paths.  This module
keeps those interfaces discoverable without importing NumPy, PyAEDT, or any
solver-facing module.  Static validation parses source files with :mod:`ast`;
it never imports an entrypoint or launches a process.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
from metaclaw_core import yaml_io
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence, TextIO


CATALOG_SCHEMA = "metaclaw.filterlib-entrypoint-catalog/1.0"
VALIDATION_SCHEMA = "metaclaw.filterlib-entrypoint-catalog-validation/1.0"

_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
_MODULE_RE = re.compile(r"^filterlib(?:\.[a-z_][a-z0-9_]*)+$")
_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_LIFECYCLES = frozenset({"stable", "experimental", "legacy"})
_KINDS = frozenset({"library_api", "workflow", "demo"})
_AVAILABILITY = frozenset({"local", "optional_external", "externally_gated"})
_EVIDENCE_ROLES = frozenset(
    {
        "analytical_model",
        "structural_artifact",
        "solver_execution",
        "evidence_validation",
    }
)
_MAX_SOURCE_BYTES = 2 * 1024 * 1024


class CatalogError(ValueError):
    """Base error raised for catalog lookup and validation failures."""


class CatalogValidationError(CatalogError):
    """Raised when one or more catalog records fail static validation."""

    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True, slots=True)
class Entrypoint:
    """One supported interface and the strongest claim it can make alone."""

    id: str
    module: str
    symbol: str
    kind: str
    lifecycle: str
    availability: str
    evidence_role: str
    recommended_for_new_callers: bool
    claim_limit: str
    summary: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# Keep declaration order alphabetical by id.  Validation enforces this so the
# source, API results, and CLI output remain reviewable and deterministic.
_ENTRYPOINTS: tuple[Entrypoint, ...] = (
    Entrypoint(
        "analytical.coupling_matrix",
        "filterlib.synthesis",
        "coupling_matrix",
        "library_api",
        "stable",
        "local",
        "analytical_model",
        True,
        "Circuit-model synthesis is not a physical or full-wave validation.",
        "Synthesize a coupling matrix from a filter specification.",
    ),
    Entrypoint(
        "analytical.generalized_chebyshev",
        "filterlib.synthesis",
        "generalized_chebyshev",
        "library_api",
        "stable",
        "local",
        "analytical_model",
        True,
        "Polynomial synthesis establishes analytical behavior only.",
        "Generate generalized-Chebyshev synthesis polynomials.",
    ),
    Entrypoint(
        "analytical.response",
        "filterlib.response",
        "cm_sparams_bandpass",
        "library_api",
        "stable",
        "local",
        "analytical_model",
        True,
        "Computed S-parameters describe the supplied circuit matrix, not a fabricated structure.",
        "Evaluate bandpass S-parameters for a coupling matrix.",
    ),
    Entrypoint(
        "analytical.spec",
        "filterlib.spec",
        "FilterSpec",
        "library_api",
        "stable",
        "local",
        "analytical_model",
        True,
        "A specification object is an input contract, not evidence of a realized design.",
        "Construct the pinned analytical filter specification.",
    ),
    Entrypoint(
        "demo.branched_filter",
        "filterlib.demo_branched_filter",
        "run_demo",
        "demo",
        "experimental",
        "optional_external",
        "structural_artifact",
        False,
        "Default output is a demo bundle; optional HFSS output needs separate evidence review.",
        "Run the branched-filter demonstration workflow.",
    ),
    Entrypoint(
        "demo.calibrated_rerun",
        "filterlib.demo_calibrated_rerun",
        "run_calibrated_rerun",
        "demo",
        "experimental",
        "optional_external",
        "structural_artifact",
        False,
        "A rerun report does not establish convergence or scientific validity by itself.",
        "Run the calibration-driven demonstration workflow.",
    ),
    Entrypoint(
        "demo.exotic_three_path",
        "filterlib.demo_exotic_three_path",
        "run_demo",
        "demo",
        "experimental",
        "optional_external",
        "analytical_model",
        False,
        "Demo metrics remain circuit-model results unless separately bound to native evidence.",
        "Run the exotic three-path circuit demonstration.",
    ),
    Entrypoint(
        "demo.filter_studio_three_path",
        "filterlib.demo_filter_studio_three_path",
        "run_demo",
        "demo",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Quasi-static network of drawn microstrip dimensions (junction/bend/step discontinuities neglected); no full-wave or measured validation, and failed controls are not proofs that no design of those topologies exists.",
        "Run the Filter Studio three-path divider search with cascade and equal-split negative controls and write retained YAML, Touchstone and SVG artifacts.",
    ),
    Entrypoint(
        "demo.hydra_r3d",
        "filterlib.demo_hydra_r3d",
        "run_demo",
        "demo",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "The bundle validates construction structure, not solved electromagnetic performance.",
        "Build the Hydra R3D structural demonstration bundle.",
    ),
    Entrypoint(
        "demo.multimode_filter",
        "filterlib.demo_multimode_filter",
        "run_demo",
        "demo",
        "experimental",
        "optional_external",
        "analytical_model",
        False,
        "Deterministic fixtures and analytical traces are not native calibration evidence.",
        "Run the multimode-filter demonstration.",
    ),
    Entrypoint(
        "demo.planar_pla",
        "filterlib.demo_planar_pla",
        "run_demo",
        "demo",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Nominal PLA dimension-driven component-model example; not web delivery, EM validation or fabricated-board qualification.",
        "Generate a bounded PLA microstrip bandpass example, CAD and model-response evidence.",
    ),
    Entrypoint(
        "demo.true_branched",
        "filterlib.demo_true_branched",
        "run_demo",
        "demo",
        "experimental",
        "optional_external",
        "analytical_model",
        False,
        "Demo topology fitting is not physical realizability or full-wave validation.",
        "Run the true-branched topology demonstration.",
    ),
    Entrypoint(
        "designer.analytic.response",
        "filterlib.designer.analytic",
        "response",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Lossless electrical synthesis response is not the response of drawn copper, HARP, or measured hardware.",
        "Evaluate the ideal synthesized network as analytic fidelity.",
    ),
    Entrypoint(
        "designer.circuit.response",
        "filterlib.designer.circuit",
        "response",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Circuit-only component prediction omits unmodelled radiation and coupling; not an EM-calibrated reduced or full-wave result.",
        "Evaluate a lossy distributed network from canonical drawn parameters.",
    ),
    Entrypoint(
        "designer.contracts.filter_requirement",
        "filterlib.designer.contracts",
        "FilterRequirement",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "A valid versioned requirement records requested constraints; it does not establish feasibility, synthesis success or physical performance.",
        "Construct and validate the shared versioned filter requirement contract.",
    ),
    Entrypoint(
        "designer.demo_runs.run_demos",
        "filterlib.designer.demo_runs",
        "run_demos",
        "demo",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Experimental demonstrator receipts include refusals and unmet targets; they are not canonical APIs, full D1-D6 acceptance or EM qualification.",
        "Run bounded D2/D4/D5/D6 circuit workflows and save actual receipts.",
    ),
    Entrypoint(
        "designer.demo_showcase.run_showcase",
        "filterlib.designer.demo_showcase",
        "run_showcase",
        "demo",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Curated prompts chosen because the circuit tuner reaches their masks; circuit-model only, not a success rate, EM qualification or fabrication evidence.",
        "Tune curated prompts to their own mask, recheck on a dense grid and save receipts.",
    ),
    Entrypoint(
        "designer.drc.check",
        "filterlib.designer.drc",
        "check",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Static bounded DRC is not comprehensive fabrication approval, EM execution or RF qualification.",
        "Report geometry, connectivity, stack, port and manufacturing-rule violations.",
    ),
    Entrypoint(
        "designer.em_extraction.resonance",
        "filterlib.designer.em_extraction",
        "resonance",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "A bounded fit over supplied complex response data does not prove native execution, convergence, calibrated ports or physical qualification.",
        "Extract a guarded resonance diagnostic from supplied complex transmission data.",
    ),
    Entrypoint(
        "designer.exports.dxf",
        "filterlib.designer.exports",
        "dxf",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Export copper artwork as DXF.",
    ),
    Entrypoint(
        "designer.exports.excellon_drill",
        "filterlib.designer.exports",
        "excellon_drill",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Export declared drills as Excellon.",
    ),
    Entrypoint(
        "designer.exports.gerber_copper",
        "filterlib.designer.exports",
        "gerber_copper",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Export copper regions and board outline as Gerber.",
    ),
    Entrypoint(
        "designer.exports.harp_bundle",
        "filterlib.designer.exports",
        "harp_bundle",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Package revision-bound HARP inputs and settings.",
    ),
    Entrypoint(
        "designer.exports.scene_json",
        "filterlib.designer.exports",
        "scene_json",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Serialize the canonical physical scene.",
    ),
    Entrypoint(
        "designer.exports.svg",
        "filterlib.designer.exports",
        "svg",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Export copper artwork as SVG.",
    ),
    Entrypoint(
        "designer.exports.touchstone_s2p",
        "filterlib.designer.exports",
        "touchstone_s2p",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exports preserve supplied geometry or evaluation fidelity; files alone prove neither fabrication readiness nor a solver run.",
        "Serialize supplied full complex two-port data.",
    ),
    Entrypoint(
        "designer.harp_adapter.capabilities",
        "filterlib.designer.harp_adapter",
        "capabilities",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Discovery, admission and compilation are not native execution; calibrated microstrip evaluation remains unsupported.",
        "Describe native dependencies separately from production qualification.",
    ),
    Entrypoint(
        "designer.harp_adapter.compile_scene",
        "filterlib.designer.harp_adapter",
        "compile_scene",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Discovery, admission and compilation are not native execution; calibrated microstrip evaluation remains unsupported.",
        "Compile canonical two-excitation diagnostic scene views.",
    ),
    Entrypoint(
        "designer.harp_adapter.evaluate",
        "filterlib.designer.harp_adapter",
        "evaluate",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "Experimental lumped-terminal HARP remains unqualified; sensitivity agreement cannot award calibrated microstrip HARP_QUALIFIED.",
        "Execute explicitly opted-in HARP two-terminal diagnostics.",
    ),
    Entrypoint(
        "designer.harp_adapter.preflight",
        "filterlib.designer.harp_adapter",
        "preflight",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Discovery, admission and compilation are not native execution; calibrated microstrip evaluation remains unsupported.",
        "Check explicit HARP geometry, port, numerical and resource admission.",
    ),
    Entrypoint(
        "designer.harp_adapter.qualify",
        "filterlib.designer.harp_adapter",
        "qualify",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "Experimental lumped-terminal HARP remains unqualified; sensitivity agreement cannot award calibrated microstrip HARP_QUALIFIED.",
        "Run HARP mesh, window and padding sensitivity diagnostics.",
    ),
    Entrypoint(
        "designer.harp_calibration.deembed",
        "filterlib.designer.harp_calibration",
        "deembed",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Apply guarded de-embedding only with the required physical calibration evidence.",
    ),
    Entrypoint(
        "designer.harp_calibration.deembed_diagnostic",
        "filterlib.designer.harp_calibration",
        "deembed_diagnostic",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Apply diagnostic error boxes with their assumptions retained.",
    ),
    Entrypoint(
        "designer.harp_calibration.extract_propagation",
        "filterlib.designer.harp_calibration",
        "extract_propagation",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Extract branch-tracked line propagation from two supplied line standards.",
    ),
    Entrypoint(
        "designer.harp_calibration.launch_signature",
        "filterlib.designer.harp_calibration",
        "launch_signature",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Describe local launch geometry and actual mesh stencils.",
    ),
    Entrypoint(
        "designer.harp_calibration.two_line_calibration",
        "filterlib.designer.harp_calibration",
        "two_line_calibration",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Fit explicitly assumed two-line error-box diagnostics.",
    ),
    Entrypoint(
        "designer.harp_calibration.validate_third_line",
        "filterlib.designer.harp_calibration",
        "validate_third_line",
        "library_api",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "Two-line and mirror assumptions do not establish independent physical impedance calibration or qualified microstrip reflection.",
        "Check an independent third line against supplied propagation references.",
    ),
    Entrypoint(
        "designer.intent.interpret",
        "filterlib.designer.intent",
        "interpret",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Deterministic grammar and refusal checks do not establish feasibility or a solved design.",
        "Interpret a prompt and overrides into a typed requirement with explicit assumptions.",
    ),
    Entrypoint(
        "designer.layout.generate",
        "filterlib.designer.layout",
        "generate",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Drawn first-order geometry and axis alignment do not establish manufacturability, HARP admission or RF accuracy.",
        "Generate a finalized parametric copper-on-substrate design.",
    ),
    Entrypoint(
        "designer.layout.is_axis_aligned",
        "filterlib.designer.layout",
        "is_axis_aligned",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Drawn first-order geometry and axis alignment do not establish manufacturability, HARP admission or RF accuracy.",
        "Inspect board and copper edges for axis alignment.",
    ),
    Entrypoint(
        "designer.layout.regenerate",
        "filterlib.designer.layout",
        "regenerate",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Drawn first-order geometry and axis alignment do not establish manufacturability, HARP admission or RF accuracy.",
        "Apply bounded edits and regenerate the canonical physical design.",
    ),
    Entrypoint(
        "designer.microstrip.coupled_even_odd",
        "filterlib.designer.microstrip",
        "coupled_even_odd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Quasi-TEM and empirical fits within documented geometry/frequency/loss bounds; not EM calibration or measured loss.",
        "Evaluate bounded even/odd coupled-line parameters.",
    ),
    Entrypoint(
        "designer.microstrip.line_attenuation",
        "filterlib.designer.microstrip",
        "line_attenuation",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Quasi-TEM and empirical fits within documented geometry/frequency/loss bounds; not EM calibration or measured loss.",
        "Estimate bounded conductor and dielectric amplitude attenuation.",
    ),
    Entrypoint(
        "designer.microstrip.microstrip_z0_eeff",
        "filterlib.designer.microstrip",
        "microstrip_z0_eeff",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Quasi-TEM and empirical fits within documented geometry/frequency/loss bounds; not EM calibration or measured loss.",
        "Evaluate bounded dispersive isolated-microstrip impedance and permittivity.",
    ),
    Entrypoint(
        "designer.microstrip.open_end_extension_m",
        "filterlib.designer.microstrip",
        "open_end_extension_m",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Quasi-TEM and empirical fits within documented geometry/frequency/loss bounds; not EM calibration or measured loss.",
        "Estimate microstrip open-end length extension.",
    ),
    Entrypoint(
        "designer.microstrip.width_for_z0",
        "filterlib.designer.microstrip",
        "width_for_z0",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Quasi-TEM and empirical fits within documented geometry/frequency/loss bounds; not EM calibration or measured loss.",
        "Invert isolated-microstrip impedance with a bracketed width root.",
    ),
    Entrypoint(
        "designer.networks.abcd_to_s",
        "filterlib.designer.networks",
        "abcd_to_s",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Convert chain matrices to equal-real-reference power-wave scattering.",
    ),
    Entrypoint(
        "designer.networks.cascade",
        "filterlib.designer.networks",
        "cascade",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Cascade chain matrices in device order.",
    ),
    Entrypoint(
        "designer.networks.group_delay_s",
        "filterlib.designer.networks",
        "group_delay_s",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Compute phase-derived delay with weak-transmission masking.",
    ),
    Entrypoint(
        "designer.networks.passivity_max_singular_value",
        "filterlib.designer.networks",
        "passivity_max_singular_value",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Observe maximum scattering singular value.",
    ),
    Entrypoint(
        "designer.networks.reciprocity_error",
        "filterlib.designer.networks",
        "reciprocity_error",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Observe scattering reciprocity residual.",
    ),
    Entrypoint(
        "designer.networks.s_to_abcd",
        "filterlib.designer.networks",
        "s_to_abcd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Convert nonsingular scattering to chain matrices.",
    ),
    Entrypoint(
        "designer.networks.series_z_abcd",
        "filterlib.designer.networks",
        "series_z_abcd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Construct series-impedance chain matrices.",
    ),
    Entrypoint(
        "designer.networks.shunt_y_abcd",
        "filterlib.designer.networks",
        "shunt_y_abcd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Construct shunt-admittance chain matrices.",
    ),
    Entrypoint(
        "designer.networks.stub_abcd",
        "filterlib.designer.networks",
        "stub_abcd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Construct open or short stub chain matrices.",
    ),
    Entrypoint(
        "designer.networks.tline_abcd",
        "filterlib.designer.networks",
        "tline_abcd",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Two-port algebra assesses supplied model arrays; it does not establish causal materials, physical ports or EM accuracy.",
        "Construct uniform-line chain matrices.",
    ),
    Entrypoint(
        "designer.openems_adapter.available",
        "filterlib.designer.openems_adapter",
        "available",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Runtime-path discovery and job preparation do not prove successful external execution or reference-plane accuracy.",
        "Inspect independent openEMS interpreter and runtime paths.",
    ),
    Entrypoint(
        "designer.openems_adapter.build_job",
        "filterlib.designer.openems_adapter",
        "build_job",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Runtime-path discovery and job preparation do not prove successful external execution or reference-plane accuracy.",
        "Build an independent openEMS job from canonical geometry.",
    ),
    Entrypoint(
        "designer.openems_adapter.evaluate",
        "filterlib.designer.openems_adapter",
        "evaluate",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "External openEMS evidence remains separate from HARP; convergence and reference-plane agreement require review of actual same-scene results.",
        "Run the isolated external openEMS two-excitation process.",
    ),
    Entrypoint(
        "designer.openems_adapter.qualify",
        "filterlib.designer.openems_adapter",
        "qualify",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "External openEMS evidence remains separate from HARP; convergence and reference-plane agreement require review of actual same-scene results.",
        "Assess independent openEMS mesh and window refinements.",
    ),
    Entrypoint(
        "designer.openems_remote.run_job",
        "filterlib.designer.openems_remote",
        "run_job",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "A one-attempt remote worker result records external process evidence; it does not by itself prove convergence or reference-plane accuracy.",
        "Stage, launch and collect one isolated openEMS job through the owned-server relay.",
    ),
    Entrypoint(
        "designer.openems_worker.run_solve",
        "filterlib.designer.openems_worker",
        "run_solve",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "A worker result records openEMS process and extraction output; convergence and physical accuracy require separate same-scene review.",
        "Execute the isolated native openEMS two-excitation worker for a validated job document.",
    ),
    Entrypoint(
        "designer.optimize.frequency_grid",
        "filterlib.designer.optimize",
        "frequency_grid",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Search preserves evaluator fidelity; sampled mask acceptance and candidate selection do not grant EM qualification or continuous-band guarantees.",
        "Build the requirement-aware optimizer frequency grid.",
    ),
    Entrypoint(
        "designer.optimize.metrics",
        "filterlib.designer.optimize",
        "metrics",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Search preserves evaluator fidelity; sampled mask acceptance and candidate selection do not grant EM qualification or continuous-band guarantees.",
        "Compute sampled RF and footprint metrics from an evaluation.",
    ),
    Entrypoint(
        "designer.optimize.objective",
        "filterlib.designer.optimize",
        "objective",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Search preserves evaluator fidelity; sampled mask acceptance and candidate selection do not grant EM qualification or continuous-band guarantees.",
        "Score sampled constraints while retaining rejection reasons.",
    ),
    Entrypoint(
        "designer.optimize.run",
        "filterlib.designer.optimize",
        "run",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Search preserves evaluator fidelity; sampled mask acceptance and candidate selection do not grant EM qualification or continuous-band guarantees.",
        "Run seeded budgeted GA or ADO with retained candidate lineage.",
    ),
    Entrypoint(
        "designer.optimize.select_for_full_wave",
        "filterlib.designer.optimize",
        "select_for_full_wave",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Search preserves evaluator fidelity; sampled mask acceptance and candidate selection do not grant EM qualification or continuous-band guarantees.",
        "Select retained candidate snapshots for later full-wave evaluation.",
    ),
    Entrypoint(
        "designer.planner.candidates",
        "filterlib.designer.planner",
        "candidates",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Circuit predictions and ranking are not feasibility proofs, calibrated EM evidence or guaranteed mask success.",
        "Rank topology/prototype/order candidates with bounded circuit predictions.",
    ),
    Entrypoint(
        "designer.planner.summarize",
        "filterlib.designer.planner",
        "summarize",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Circuit predictions and ranking are not feasibility proofs, calibrated EM evidence or guaranteed mask success.",
        "Build the requirement and candidate planning summary.",
    ),
    Entrypoint(
        "designer.planner.tradeoffs",
        "filterlib.designer.planner",
        "tradeoffs",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Circuit predictions and ranking are not feasibility proofs, calibrated EM evidence or guaranteed mask success.",
        "Summarize assessed targets and tradeoffs across supplied candidates.",
    ),
    Entrypoint(
        "designer.prototypes.butterworth_g",
        "filterlib.designer.prototypes",
        "butterworth_g",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Ideal prototype mathematics only; order and frequency transformations alone do not guarantee a physical mask.",
        "Compute normalized Butterworth prototype element values.",
    ),
    Entrypoint(
        "designer.prototypes.chebyshev_g",
        "filterlib.designer.prototypes",
        "chebyshev_g",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Ideal prototype mathematics only; order and frequency transformations alone do not guarantee a physical mask.",
        "Compute normalized Chebyshev prototype values including the load.",
    ),
    Entrypoint(
        "designer.prototypes.lowpass_prototype_omega",
        "filterlib.designer.prototypes",
        "lowpass_prototype_omega",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Ideal prototype mathematics only; order and frequency transformations alone do not guarantee a physical mask.",
        "Map physical frequencies to the signed lowpass prototype axis.",
    ),
    Entrypoint(
        "designer.prototypes.minimum_order",
        "filterlib.designer.prototypes",
        "minimum_order",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Ideal prototype mathematics only; order and frequency transformations alone do not guarantee a physical mask.",
        "Compute a mathematical minimum order from normalized attenuation targets.",
    ),
    Entrypoint(
        "designer.substrates.list_substrates",
        "filterlib.designer.substrates",
        "list_substrates",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Nominal material data do not establish broadband, lot-specific or fabricated-board properties.",
        "List nominal sourced substrate records.",
    ),
    Entrypoint(
        "designer.substrates.lookup",
        "filterlib.designer.substrates",
        "lookup",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Nominal material data do not establish broadband, lot-specific or fabricated-board properties.",
        "Resolve a local substrate record with source and optional thickness.",
    ),
    Entrypoint(
        "designer.synthesis.synthesize",
        "filterlib.designer.synthesis",
        "synthesize",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Electrical seeds retain narrowband and termination assumptions; no physical realization or mask success is implied.",
        "Synthesize prototype values and topology-specific electrical targets.",
    ),
    Entrypoint(
        "designer.units.format_quantity",
        "filterlib.designer.units",
        "format_quantity",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Unit conversion is input handling, not filter feasibility or physical evidence.",
        "Format an SI quantity for display.",
    ),
    Entrypoint(
        "designer.units.parse_quantity",
        "filterlib.designer.units",
        "parse_quantity",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Unit conversion is input handling, not filter feasibility or physical evidence.",
        "Parse a dimensional quantity into SI units.",
    ),
    Entrypoint(
        "evidence.hydra_bound_runs",
        "filterlib.hydra_r3d_bound_evidence",
        "verify_hydra_bound_fullwave_runs",
        "workflow",
        "experimental",
        "local",
        "evidence_validation",
        True,
        "The validator assesses supplied evidence; it does not create missing native evidence.",
        "Verify hash-bound Hydra full-wave run evidence.",
    ),
    Entrypoint(
        "evidence.hydra_original_integrity",
        "filterlib.hydra_r3d_bound_evidence",
        "inspect_hydra_original_run",
        "workflow",
        "legacy",
        "local",
        "evidence_validation",
        False,
        "Original file integrity only; no current runner authorization, native success, scientific qualification, or launch permission.",
        "Inspect original Hydra generation-2 records without changing or resealing them.",
    ),
    Entrypoint(
        "export.geometry_yaml",
        "filterlib.export",
        "write_geometry_yaml",
        "library_api",
        "stable",
        "local",
        "structural_artifact",
        True,
        "Serialization proves schema-preserving output only, not manufacturability.",
        "Write a deterministic filter-geometry YAML artifact.",
    ),
    Entrypoint(
        "export.planar_coupled_geometry",
        "filterlib.planar_web",
        "export_planar_geometry",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "Preserves admitted copper, internal model ports and nominal stackup; does not establish connector or fabricated-board accuracy.",
        "Export validated coupled-microstrip geometry as JSON or DXF.",
    ),
    Entrypoint(
        "export.touchstone",
        "filterlib.export",
        "write_touchstone",
        "library_api",
        "stable",
        "local",
        "structural_artifact",
        True,
        "The exporter preserves supplied arrays and does not establish their physical provenance.",
        "Write two-port S-parameters in Touchstone RI format.",
    ),
    Entrypoint(
        "hydra_chain.circuit_mask",
        "filterlib.hydra_chain_retune",
        "check_chain_circuit_mask",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Certifies or rejects the in-band mask of a fitted six-cell circuit; native time-window, mesh and hardware qualification are separate.",
        "Screen a fitted FIL-005 combline circuit over the full in-band interval.",
    ),
    Entrypoint(
        "hydra_chain.features",
        "filterlib.hydra_chain_retune",
        "chain_features",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Returns loaded poles and S11 reflection zeros of the supplied fit; the roots do not identify an internal coupling matrix.",
        "Extract the complex port-response roots of a fitted FIL-005 combline chain.",
    ),
    Entrypoint(
        "hydra_chain.retune_step",
        "filterlib.hydra_chain_retune",
        "plan_chain_step",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Uses one-knob PEC trace fits to predict a bounded local step; the new geometry needs a fresh native evaluation.",
        "Plan a FIL-005 combline retune in loaded-pole and reflection-zero coordinates.",
    ),
    Entrypoint(
        "hydra_pcb.copper_audit",
        "filterlib.hydra_pcb_cad",
        "audit_copper",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "Structural checks of drawn copper polygons (simple outlines, board containment, six galvanic nets, net clearance, unmodelled proximities); not an RF result and not a fabrication-house DRC.",
        "Audit Hydra-6 copper polygons and list unmodelled close approaches between nets.",
    ),
    Entrypoint(
        "hydra_pcb.hfss_prepare",
        "filterlib.hydra_pcb",
        "prepare_hfss_simir",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "Prepares the canonical planar HFSS SimIR of a drawn Hydra candidate; nothing is launched and native execution, convergence and evidence remain separate gates.",
        "Project a Hydra-6 Studio candidate's drawn copper onto the canonical planar HFSS SimIR without launching.",
    ),
    Entrypoint(
        "hydra_pcb.kicad_cli_check",
        "filterlib.hydra_pcb_cad",
        "kicad_cli_check",
        "library_api",
        "experimental",
        "optional_external",
        "structural_artifact",
        False,
        "Uses a local kicad-cli to load, DRC and plot the board; KiCad 10 DRC does not check clearance between copper graphic shapes, so clearance rests on audit_copper.",
        "Let KiCad load the exported board, run DRC and compare its F.Cu Gerber with the drawn copper.",
    ),
    Entrypoint(
        "hydra_pcb.kicad_export",
        "filterlib.hydra_pcb_cad",
        "kicad_pcb_text",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "KiCad board of the drawn copper with the PLA stackup; read_kicad_pcb reconstructs the design from that copper. A written or loaded board is not S-parameter validation.",
        "Export a Hydra-6 candidate as a KiCad .kicad_pcb and read it back to the same design.",
    ),
    Entrypoint(
        "hydra_pcb.physical_payload",
        "filterlib.hydra_pcb",
        "physical_design_payload",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Legacy design-route body for the physical Hydra-6 realization (seed evaluated from drawn copper plus the Studio job request); the search and exports run on the Studio job API; not full-wave or measured.",
        "Build the /api/filter/design response for technology microstrip_parallel_paths (physical Hydra-6 route).",
    ),
    Entrypoint(
        "hydra_pcb.reference",
        "filterlib.hydra_pcb_reference",
        "compare_with_engine",
        "library_api",
        "experimental",
        "optional_external",
        "evidence_validation",
        False,
        "Independent scikit-rf component-model assembly of the same read-back geometry; agreement checks the engine's quasi-static model, not full-wave or measured accuracy.",
        "Compare an independent scikit-rf assembly of a read-back Studio design with the engine's response.",
    ),
    Entrypoint(
        "hydra_pcb.studio_spec",
        "filterlib.hydra_pcb",
        "studio_spec",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "The mask is derived from the recorded Hydra-6 spec with the stackup's material-implied Q and the seed hint is a search start; the physical response is the quasi-static model of drawn copper, not full-wave or measured evidence.",
        "Build the Filter Studio spec (derived mask, PLA stackup, seed hint) for a Hydra-6 requirement.",
    ),
    Entrypoint(
        "hydra_pcb.targets",
        "filterlib.hydra_pcb",
        "hydra_pcb_targets",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Resonant frequencies, couplings, external Qs and signs of the exact circuit fit on the drawable graph; normalized values are not dimensions and no geometry performance is claimed.",
        "Convert the drawable three-path Hydra-6 circuit fit into per-mode and per-path physical targets.",
    ),
    Entrypoint(
        "hydra_pcb.topology_check",
        "filterlib.hydra_pcb_cad",
        "topology_check",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "Labelled graph isomorphism of the coupling graph extracted from copper with the Ay-By + Bx-Cy Hydra-6 graph; checks which couplings are drawn, not their strength.",
        "Check that drawn copper realizes the Ay-By + Bx-Cy three-path coupling graph.",
    ),
    Entrypoint(
        "planar.coupled_response",
        "filterlib.planar_coupled",
        "analyze_sections",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Quasi-static coupled-line component prediction with explicit loss/discontinuity assumptions; not full-wave or hardware evidence.",
        "Compute two-port response from physical coupled-microstrip section dimensions.",
    ),
    Entrypoint(
        "planar.coupled_synthesis",
        "filterlib.planar_coupled",
        "synthesize_planar_bandpass",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Bounded three-pole synthesis reports model-mask acceptance separately from physical qualification and runtime delivery.",
        "Synthesize and tune a declared three-pole coupled-microstrip bandpass example.",
    ),
    Entrypoint(
        "planar.web_design",
        "filterlib.planar_web",
        "design_planar_web",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        False,
        "Existing web-route payload for a bounded three-resonator component model; nominal mask acceptance is separate from hardware validation and installed release.",
        "Validate web inputs and synthesize dimension-derived coupled-microstrip layouts and responses.",
    ),
    Entrypoint(
        "realization.open_loop",
        "filterlib.realization",
        "design_open_loop_filter",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Generated planar geometry is an unvalidated realization seed.",
        "Map a coupling matrix to open-loop planar geometry.",
    ),
    Entrypoint(
        "solver.coupling_calibration",
        "filterlib.calibrate_couplings",
        "run_campaign",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "Process completion alone does not establish convergence or scientific validity.",
        "Execute the solver-backed coupling calibration campaign.",
    ),
    Entrypoint(
        "solver.planar_hfss",
        "filterlib.hfss_validate",
        "validate_geometry",
        "workflow",
        "experimental",
        "externally_gated",
        "solver_execution",
        False,
        "A returned Touchstone file still requires convergence and semantic review.",
        "Build and solve planar filter geometry in HFSS.",
    ),
    Entrypoint(
        "structural.canonical_hfss",
        "filterlib.canonical_hfss",
        "build_filter_simir",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Exact PEC-sheet layout translation and adapter compatibility do not prove native execution or convergence.",
        "Translate orthogonal planar filters into canonical HFSS SimIR with explicit ports and material assumptions.",
    ),
    Entrypoint(
        "structural.geometry_validation",
        "filterlib.hfss_validate",
        "validate_geometry_dict",
        "library_api",
        "stable",
        "local",
        "structural_artifact",
        True,
        "Geometry validation is static and does not invoke or validate a solver.",
        "Validate the pinned planar filter geometry contract without HFSS.",
    ),
    Entrypoint(
        "studio.readback",
        "filterlib.branched_studio",
        "read_candidate_geometry",
        "library_api",
        "experimental",
        "local",
        "structural_artifact",
        False,
        "Reconstructs a Studio design from exported CAD copper and the spec's stackup/ports only; the re-drawn copper must match, but this is a geometry/model round trip, not physical validation.",
        "Read a Filter Studio candidate's physical design back from its exported YAML or DXF copper.",
    ),
    Entrypoint(
        "topology.branched",
        "filterlib.branched",
        "synthesize_topology",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "A numerically fitted topology remains a circuit model.",
        "Fit a synthesis result to a constrained branched topology.",
    ),
    Entrypoint(
        "topology.multimode",
        "filterlib.multimode",
        "four_mode_network",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "The network model does not prove the physical calibration or realized response.",
        "Build the four-mode analytical network contract.",
    ),
    Entrypoint(
        "topology.three_path",
        "filterlib.parallel_paths",
        "synthesize_three_path",
        "library_api",
        "experimental",
        "local",
        "analytical_model",
        True,
        "Topology synthesis does not establish physical realization or full-wave behavior.",
        "Synthesize the constrained three-parallel-path topology.",
    ),
    Entrypoint(
        "workflow.hydra_v1_seed",
        "filterlib.hydra_r3d",
        "generate_hydra_r3d_design",
        "workflow",
        "legacy",
        "local",
        "structural_artifact",
        False,
        "Version 1 is retained for compatibility; new work should use the v2 seed.",
        "Generate the legacy Hydra R3D v1 structural seed.",
    ),
    Entrypoint(
        "workflow.hydra_v2_case_source",
        "filterlib.hydra_r3d_hfss",
        "prepare_hydra_r3d_v2_hfss_case_source",
        "workflow",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "Case-source preparation is no-launch and does not prove native execution.",
        "Prepare a hash-bound no-launch HFSS case source for Hydra v2.",
    ),
    Entrypoint(
        "workflow.hydra_v2_seed",
        "filterlib.hydra_r3d_v2",
        "generate_hydra_r3d_v2_design",
        "workflow",
        "experimental",
        "local",
        "structural_artifact",
        True,
        "The deterministic physical seed is not calibrated full-wave evidence.",
        "Generate the current Hydra R3D v2 structural seed.",
    ),
)


def _record_errors(record: Entrypoint, index: int) -> list[str]:
    prefix = f"entrypoints[{index}]"
    errors: list[str] = []
    if not _ID_RE.fullmatch(record.id):
        errors.append(f"{prefix}.id is invalid: {record.id!r}")
    if not _MODULE_RE.fullmatch(record.module):
        errors.append(f"{prefix}.module must be a filterlib module: {record.module!r}")
    if not _SYMBOL_RE.fullmatch(record.symbol):
        errors.append(f"{prefix}.symbol is invalid: {record.symbol!r}")
    if record.kind not in _KINDS:
        errors.append(f"{prefix}.kind is unsupported: {record.kind!r}")
    if record.lifecycle not in _LIFECYCLES:
        errors.append(f"{prefix}.lifecycle is unsupported: {record.lifecycle!r}")
    if record.availability not in _AVAILABILITY:
        errors.append(f"{prefix}.availability is unsupported: {record.availability!r}")
    if record.evidence_role not in _EVIDENCE_ROLES:
        errors.append(f"{prefix}.evidence_role is unsupported: {record.evidence_role!r}")
    if not isinstance(record.recommended_for_new_callers, bool):
        errors.append(f"{prefix}.recommended_for_new_callers must be boolean")
    if not record.claim_limit.strip():
        errors.append(f"{prefix}.claim_limit must not be empty")
    if not record.summary.strip():
        errors.append(f"{prefix}.summary must not be empty")
    if record.kind == "demo" and record.lifecycle == "stable":
        errors.append(f"{prefix}: demo entrypoints cannot be stable")
    if record.lifecycle == "legacy" and record.recommended_for_new_callers:
        errors.append(f"{prefix}: legacy entrypoints cannot be recommended")
    if record.evidence_role == "solver_execution" and record.availability == "local":
        errors.append(f"{prefix}: solver execution cannot be classified as local")
    return errors


def _source_path(package_dir: Path, module: str) -> Path:
    relative_parts = module.split(".")[1:]
    candidate = package_dir.joinpath(*relative_parts).with_suffix(".py")
    package_root = package_dir.resolve()
    resolved = candidate.resolve()
    if resolved.parent != package_root and package_root not in resolved.parents:
        raise CatalogError(f"module path escapes filterlib: {module!r}")
    return resolved


def _top_level_symbols(path: Path) -> frozenset[str]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CatalogError(f"cannot stat entrypoint source {path}: {exc}") from exc
    if size > _MAX_SOURCE_BYTES:
        raise CatalogError(
            f"entrypoint source exceeds {_MAX_SOURCE_BYTES} bytes: {path} ({size} bytes)"
        )
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise CatalogError(f"cannot parse entrypoint source {path}: {exc}") from exc
    return frozenset(
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    )


def validate_entrypoints(
    entrypoints: Iterable[Entrypoint], *, package_dir: str | Path | None = None
) -> dict[str, object]:
    """Validate catalog records and their target symbols without importing them.

    Returns a deterministic success report.  Any invalid record raises
    :class:`CatalogValidationError` containing every detected problem.
    """

    records = tuple(entrypoints)
    root = Path(package_dir) if package_dir is not None else Path(__file__).resolve().parent
    errors: list[str] = []

    ids = [record.id for record in records]
    if ids != sorted(ids):
        errors.append("entrypoint ids must be declared in ascending order")
    duplicates = sorted({entry_id for entry_id in ids if ids.count(entry_id) > 1})
    if duplicates:
        errors.append(f"duplicate entrypoint ids: {', '.join(duplicates)}")

    targets = [(record.module, record.symbol) for record in records]
    duplicate_targets = sorted({target for target in targets if targets.count(target) > 1})
    if duplicate_targets:
        rendered = ", ".join(f"{module}:{symbol}" for module, symbol in duplicate_targets)
        errors.append(f"duplicate entrypoint targets: {rendered}")

    symbols_by_path: dict[Path, frozenset[str]] = {}
    for index, record in enumerate(records):
        errors.extend(_record_errors(record, index))
        if not _MODULE_RE.fullmatch(record.module) or not _SYMBOL_RE.fullmatch(record.symbol):
            continue
        try:
            source_path = _source_path(root, record.module)
            if source_path not in symbols_by_path:
                symbols_by_path[source_path] = _top_level_symbols(source_path)
            if record.symbol not in symbols_by_path[source_path]:
                errors.append(
                    f"entrypoints[{index}] target is missing: "
                    f"{record.module}:{record.symbol}"
                )
        except CatalogError as exc:
            errors.append(f"entrypoints[{index}]: {exc}")

    if errors:
        raise CatalogValidationError(errors)
    return {
        "schema": VALIDATION_SCHEMA,
        "valid": True,
        "entrypoint_count": len(records),
        "module_count": len({record.module for record in records}),
        "validation_mode": "static_ast_no_import_no_launch",
    }


def validate_catalog(*, package_dir: str | Path | None = None) -> dict[str, object]:
    """Validate the built-in catalog without importing target modules."""

    return validate_entrypoints(_ENTRYPOINTS, package_dir=package_dir)


def list_entrypoints(
    *,
    lifecycle: str | None = None,
    kind: str | None = None,
    availability: str | None = None,
    recommended_only: bool = False,
) -> tuple[Entrypoint, ...]:
    """Return catalog entries in deterministic id order with optional filters."""

    if lifecycle is not None and lifecycle not in _LIFECYCLES:
        raise CatalogError(f"unsupported lifecycle: {lifecycle!r}")
    if kind is not None and kind not in _KINDS:
        raise CatalogError(f"unsupported kind: {kind!r}")
    if availability is not None and availability not in _AVAILABILITY:
        raise CatalogError(f"unsupported availability: {availability!r}")
    return tuple(
        record
        for record in _ENTRYPOINTS
        if (lifecycle is None or record.lifecycle == lifecycle)
        and (kind is None or record.kind == kind)
        and (availability is None or record.availability == availability)
        and (not recommended_only or record.recommended_for_new_callers)
    )


def describe_entrypoint(entrypoint_id: str) -> Entrypoint:
    """Return one catalog record or fail closed for an unknown id."""

    for record in _ENTRYPOINTS:
        if record.id == entrypoint_id:
            return record
    raise CatalogError(f"unknown filterlib entrypoint: {entrypoint_id!r}")


def catalog_payload(
    *,
    lifecycle: str | None = None,
    kind: str | None = None,
    availability: str | None = None,
    recommended_only: bool = False,
) -> dict[str, object]:
    """Return a versioned, YAML-serializable catalog payload."""

    records = list_entrypoints(
        lifecycle=lifecycle,
        kind=kind,
        availability=availability,
        recommended_only=recommended_only,
    )
    return {
        "schema": CATALOG_SCHEMA,
        "entrypoint_count": len(records),
        "entrypoints": [record.to_dict() for record in records],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or statically validate filterlib entrypoints without launching a solver."
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--describe", metavar="ID", help="describe one entrypoint")
    action.add_argument("--validate", action="store_true", help="validate all target symbols")
    parser.add_argument("--lifecycle", choices=sorted(_LIFECYCLES))
    parser.add_argument("--kind", choices=sorted(_KINDS))
    parser.add_argument("--availability", choices=sorted(_AVAILABILITY))
    parser.add_argument("--recommended", action="store_true", help="list recommended entrypoints only")
    return parser


def _emit(value: object, *, stream: TextIO | None = None) -> None:
    print(
        yaml_io.dumps(value, sort_keys=True),
        end="",
        file=sys.stdout if stream is None else stream,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.validate:
            _emit(validate_catalog())
        elif args.describe:
            _emit({"schema": CATALOG_SCHEMA, "entrypoint": describe_entrypoint(args.describe).to_dict()})
        else:
            _emit(
                catalog_payload(
                    lifecycle=args.lifecycle,
                    kind=args.kind,
                    availability=args.availability,
                    recommended_only=args.recommended,
                )
            )
    except CatalogValidationError as exc:
        _emit(
            {"schema": VALIDATION_SCHEMA, "valid": False, "errors": list(exc.errors)},
            stream=sys.stderr,
        )
        return 1
    except CatalogError as exc:
        _emit({"schema": CATALOG_SCHEMA, "error": str(exc)}, stream=sys.stderr)
        return 2
    return 0


__all__ = [
    "CATALOG_SCHEMA",
    "VALIDATION_SCHEMA",
    "CatalogError",
    "CatalogValidationError",
    "Entrypoint",
    "catalog_payload",
    "describe_entrypoint",
    "list_entrypoints",
    "main",
    "validate_catalog",
    "validate_entrypoints",
]


if __name__ == "__main__":
    raise SystemExit(main())
