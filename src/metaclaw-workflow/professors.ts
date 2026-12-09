import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type {
  FabricationConstraints,
  GeometryGuidance,
  PaperSummary,
  SolverPlan,
  TaskPacket,
} from "./protocol.js";

function getNumericParam(taskPacket: TaskPacket, key: string): number | null {
  const value = taskPacket.provenance[key]?.value;
  if (typeof value === "number") return value;
  if (typeof value === "string") {
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

function getStringParam(taskPacket: TaskPacket, key: string): string | null {
  const value = taskPacket.provenance[key]?.value;
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

export function proposeSolverPlan(
  taskPacket: TaskPacket,
  matchedSkill?: MetaClawSkillDef,
): SolverPlan {
  const frequency = getNumericParam(taskPacket, "frequency_ghz");
  const twoPort = matchedSkill?.simulation?.force_two_port !== false;
  const reportTerms = matchedSkill?.simulation?.report_terms?.join(", ") ?? "S11, S21";
  const boundarySetup = taskPacket.design_family
    ? "Periodic unit-cell boundaries with master/slave or equivalent lattice pairing."
    : "Boundary choice unresolved; start from periodic unit-cell assumptions and review manually.";
  const portSetup = twoPort
    ? "Floquet two-port setup with orthogonal mode review."
    : "Wave-port setup with manual port verification.";

  return {
    solver: "HFSS",
    boundary_setup: boundarySetup,
    port_setup: portSetup,
    sweep_plan:
      frequency != null
        ? `Adaptive sweep centered around ${frequency} GHz with coarse-to-fine refinement.`
        : "Adaptive frequency sweep around the paper-reported band once frequency is confirmed.",
    convergence_targets: [
      "Adaptive mesh until S-parameter magnitude stabilizes over consecutive passes.",
      "Flag degenerate-mode or polarization ambiguity before promotion.",
    ],
    rationale: [
      "Periodic unit-cell papers usually require explicit boundary and Floquet reasoning.",
      `The current evidence targets prioritize ${reportTerms}.`,
      taskPacket.uncertainties.length > 0
        ? "Uncertainties remain explicit and must be reviewed before public promotion."
        : "Current packet is sufficiently specified for an execution attempt.",
    ],
    evidence_targets: taskPacket.evidence_targets.map((target) => target.key),
    required_inputs: taskPacket.uncertainties.map((item) => item.field),
  };
}

export function proposeFabricationConstraints(
  taskPacket: TaskPacket,
): FabricationConstraints {
  const substrate = getStringParam(taskPacket, "substrate_material");
  const conductor = getStringParam(taskPacket, "metal_material");
  const frequency = getNumericParam(taskPacket, "frequency_ghz");
  const additiveProcess =
    substrate != null && /tpu|pla|petg|nylon/i.test(substrate);
  const process = additiveProcess
    ? "3d_printed_polymer_plus_metallization"
    : substrate != null && /fr4|rogers/i.test(substrate)
    ? "pcb_or_laminate_fabrication"
    : "fabrication_review_required";

  const unresolvedCritical = taskPacket.uncertainties.some((item) => item.severity === "critical");
  const fabricationReady =
    !unresolvedCritical && Boolean(substrate) && Boolean(conductor);

  return {
    process,
    fabrication_ready: fabricationReady,
    material_stack: [substrate ?? "unknown substrate", conductor ?? "unknown conductor"],
    constraints: [
      additiveProcess
        ? "Constrain unsupported overhangs and minimum printable wall thickness before parametric search."
        : "Constrain conductor gaps and laminate tolerances before parametric search.",
      frequency != null
        ? `Validate manufacturing tolerances against ${frequency} GHz operating wavelength.`
        : "Validate manufacturing tolerances once the operating frequency is confirmed.",
      "Keep fabrication realism in the loop before promoting any paper-derived skill.",
    ],
    tolerance_notes: [
      "If conductor gaps are inferred rather than measured, keep the skill catalog-only.",
      additiveProcess
        ? "Polymer shrinkage and post-metallization variability should be treated conservatively."
        : "Substrate thickness and etch tolerances should be checked against the inferred geometry.",
    ],
    fabrication_card: {
      steps: additiveProcess
        ? [
            "Generate printable geometry preview.",
            "Select print orientation and support strategy.",
            "Apply conductor or metallization process.",
          ]
        : [
            "Prepare laminate stack-up.",
            "Generate CAD/fabrication drawing.",
            "Review conductor and via tolerances.",
          ],
      risks: [
        "Paper-derived dimensions may omit tolerance-critical details.",
        "Manufacturing assumptions must remain explicit in the artifact record.",
      ],
      outputs: ["fabrication_note", "process_checklist", "handoff_packet"],
    },
  };
}

export function needsGeometryProfessor(
  taskPacket: TaskPacket,
  paperSummary: PaperSummary,
): boolean {
  const combinedText = `${taskPacket.objective} ${paperSummary.source_excerpt ?? ""}`.toLowerCase();
  return /\b(conformal|curved|sphere|spherical|ball|3d|retroreflect)\b/.test(combinedText);
}

export function proposeGeometryGuidance(
  taskPacket: TaskPacket,
  paperSummary: PaperSummary,
  fabConstraints?: FabricationConstraints | null,
): GeometryGuidance {
  const needed = needsGeometryProfessor(taskPacket, paperSummary);
  if (!needed) {
    return {
      needed: false,
      motifs: [],
      mesh_notes: [],
      rationale: [],
    };
  }

  return {
    needed: true,
    motifs: [
      "spherical motif",
      "conformal tiling",
      "mesh-aware parametric preview",
      ...(fabConstraints?.process === "3d_printed_polymer_plus_metallization"
        ? ["printable bead or shell motif"]
        : []),
    ],
    mesh_notes: [
      "Preserve CAD parameters that map cleanly onto curved or volumetric surfaces.",
      "Keep geometry regularization explicit before meshing or fabrication handoff.",
      ...(fabConstraints
        ? [`Apply fabrication guardrails from process ${fabConstraints.process} before finalizing geometry.`]
        : []),
    ],
    rationale: [
      "The task mentions conformal or volumetric behavior that benefits from explicit geometry review.",
      `Geometry guidance was triggered by paper cues in ${paperSummary.title}.`,
      ...(fabConstraints
        ? ["Fabrication constraints were applied before geometry recommendations were accepted."]
        : []),
    ],
  };
}
