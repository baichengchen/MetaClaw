/**
 * translation/llm-prompts.ts
 * --------------------------
 * Prompt templates for LLM-backed translators (Ansys, COMSOL, Remcom).
 *
 * Why a separate module
 * ---------------------
 * Each third-party suite has its own scripting dialect and its own
 * trapdoors (units, axis conventions, mesh-element keywords). Centralising
 * the prompts here lets us:
 *   1. Unit-test the *prompt body* (we assert on substrings) without
 *      ever calling a live LLM.
 *   2. Reuse a shared header that pins down units (mm + GHz) and axis
 *      conventions (X = column index, Y = row index, Z = up) so a
 *      mistake fixed in one translator propagates to all of them.
 *
 * Each builder returns a single string. Translators feed it to their
 * injected `LlmClient.query()`.
 */

import { dumps } from "../../utils/yaml-codec.mjs";
import type { StandardGeometry } from "./base.js";

/** Shared preamble — pin units and axes so every translator agrees. */
const COMMON_HEADER = [
  "You are a metasurface CAE engineer translating a normalised geometry",
  "spec into the EXACT script syntax of one specific simulator.",
  "",
  "Conventions you MUST follow:",
  "  - All lengths are in millimetres (mm).",
  "  - All frequencies are in gigahertz (GHz).",
  "  - Right-handed coordinate system: X = column index direction,",
  "    Y = row index direction, Z = surface normal (up).",
  "  - Cells are tiled in the X–Y plane; the metallisation sits on",
  "    +Z of a substrate of thickness substrate_thickness_mm.",
  "  - The first cell (index 0,0) has its corner at the origin.",
  "  - Output ONLY the script body — no markdown fences, no prose,",
  "    no \"```python\" wrappers.",
].join("\n");

/** YAML-formatted facts of the geometry for the LLM. */
function geometryFacts(geometry: StandardGeometry): string {
  const layout = geometry.layout;
  const lines: string[] = [
    `skill_key: ${geometry.skillKey}`,
    `frequency_ghz: ${geometry.frequencyGhz}`,
    `cell_width_mm: ${geometry.cellWidthMm}`,
    `cell_height_mm: ${geometry.cellHeightMm}`,
    `substrate_er: ${geometry.substrateEr}`,
    `substrate_thickness_mm: ${geometry.substrateThicknessMm}`,
    `metal_thickness_mm: ${geometry.metalThicknessMm ?? 0.035}`,
    `unit_cell_shape: ${geometry.shape}`,
    `array_nx: ${layout.nx}`,
    `array_ny: ${layout.ny}`,
    `pitch_mm: ${layout.pitchMm ?? Math.max(geometry.cellWidthMm, geometry.cellHeightMm)}`,
  ];
  if (geometry.materials?.substrate) {
    lines.push(`substrate_material: ${dumps(geometry.materials.substrate.name).trimEnd()}`);
    if (geometry.materials.substrate.relativePermittivity !== undefined) {
      lines.push(
        `substrate_material_relative_permittivity: ${geometry.materials.substrate.relativePermittivity}`,
      );
    }
    if (geometry.materials.substrate.lossTangent !== undefined) {
      lines.push(`substrate_loss_tangent: ${geometry.materials.substrate.lossTangent}`);
    }
  }
  if (geometry.materials?.conductor) {
    lines.push(`conductor_material: ${geometry.materials.conductor.name}`);
    if (geometry.materials.conductor.conductivitySiemensPerM !== undefined) {
      lines.push(
        `conductor_conductivity_s_per_m: ${geometry.materials.conductor.conductivitySiemensPerM}`,
      );
    }
  }
  if (geometry.requestedOutputs?.length) {
    lines.push(`requested_outputs: ${geometry.requestedOutputs.join(", ")}`);
  }
  if (Object.keys(geometry.shapeParams).length > 0) {
    lines.push("shape_params:");
    for (const [k, v] of Object.entries(geometry.shapeParams)) {
      lines.push(`  ${k}: ${v}`);
    }
  }
  if (geometry.layout.perCell && geometry.layout.perCell.length > 0) {
    lines.push(
      `per_cell_${geometry.layout.perCellField ?? "override"}_count: ${geometry.layout.perCell.length}`,
    );
  }
  if (geometry.solverHints) {
    const hints: string[] = [];
    if (geometry.solverHints.sweepStartGhz !== undefined)
      hints.push(`sweep_start_ghz: ${geometry.solverHints.sweepStartGhz}`);
    if (geometry.solverHints.sweepStopGhz !== undefined)
      hints.push(`sweep_stop_ghz: ${geometry.solverHints.sweepStopGhz}`);
    if (geometry.solverHints.sweepPoints !== undefined)
      hints.push(`sweep_points: ${geometry.solverHints.sweepPoints}`);
    if (geometry.solverHints.meshDensity !== undefined)
      hints.push(`mesh_density: ${geometry.solverHints.meshDensity}`);
    if (hints.length) {
      lines.push("solver_hints:");
      for (const h of hints) lines.push(`  ${h}`);
    }
  }
  return lines.join("\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-target prompt builders
// ─────────────────────────────────────────────────────────────────────────────

export function buildAnsysAedtPrompt(geometry: StandardGeometry): string {
  return [
    COMMON_HEADER,
    "",
    "TARGET: Ansys Electronics Desktop / HFSS, scripted via PyAEDT.",
    "API HINTS:",
    "  - Use `from ansys.aedt.core import Hfss`",
    "  - Open a project: hfss = Hfss(specified_version='2024.2', new_desktop_session=True)",
    "  - Materials: hfss.materials.add_material('substrate', permittivity=…)",
    "  - Geometry: hfss.modeler.create_box(...) for substrate, ground, patch",
    "  - Boundary: hfss.assign_perfecte_to_sheets / hfss.create_floquet_port",
    "  - Sweep: hfss.create_linear_count_sweep(setupname='Setup1', …)",
    "  - Always end with hfss.analyze_setup() and hfss.export_results_table(...)",
    "",
    "GEOMETRY FACTS:",
    geometryFacts(geometry),
    "",
    "Output a review-only PyAEDT draft; do not claim it has executed or been validated.",
  ].join("\n");
}

export function buildComsolPrompt(geometry: StandardGeometry): string {
  return [
    COMMON_HEADER,
    "",
    "TARGET: COMSOL Multiphysics, scripted via the Java Application Builder API.",
    "API HINTS:",
    "  - Use the `com.comsol.model.*` Java API.",
    "  - Build a model: ModelUtil.create('Model'); model.geom().create('geom1', 3);",
    "  - RF module: model.physics().create('emw', 'ElectromagneticWaves', 'geom1');",
    "  - Periodic BCs on side faces, scattering BC on top, PEC on bottom.",
    "  - Use PARAMETERS for every dimension so a sweep can drive them.",
    "  - End with model.study().create('std1'); model.study('std1').create('freq', …)",
    "",
    "GEOMETRY FACTS:",
    geometryFacts(geometry),
    "",
    "Output a review-only COMSOL Java draft; do not claim it has executed or been validated.",
  ].join("\n");
}

export function buildRemcomXfdtdPrompt(geometry: StandardGeometry): string {
  return [
    COMMON_HEADER,
    "",
    "TARGET: Remcom XFdtd (translation unavailable).",
    "MetaClaw has no validated executable XFdtd automation API contract.",
    "Do not invent imports, API calls, solver completion, or output semantics.",
    "Use the separate Remcom Wireless InSite existing-project runner when appropriate.",
    "",
    "GEOMETRY FACTS:",
    geometryFacts(geometry),
    "",
    "Return only a statement that XFdtd translation is unsupported.",
  ].join("\n");
}
