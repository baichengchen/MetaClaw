import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import type { MetaClawProvider } from "../metaclaw/parser.js";
import type { OverlayServer } from "../overlay/overlay-server.js";
import { decidePromotion } from "./curriculum.js";
import { createDocumentationArtifact, createLessonSummary } from "./documentation.js";
import {
  consultAgent,
  CEM_PROFESSOR,
  GEOMETRY_PROFESSOR,
  OPTICS_PROFESSOR,
  MATERIALS_PROFESSOR,
  MANUFACTURING_PROFESSOR,
  REVIEWER_AGENT,
  type AgentLlmConfig,
  type AgentResponse,
} from "./llm-agent.js";
import { analyzePaper } from "./paper-agent.js";
import type {
  ProtocolMessage,
  ReviewFinding,
  TaskPacket,
  WorkflowArtifacts,
  WorkflowPhase,
  WorkflowSnapshotInput,
} from "./protocol.js";
import { createProtocolMessage, createTaskPacket, protocolYaml } from "./protocol.js";
import { proposeFabricationConstraints, proposeGeometryGuidance, proposeSolverPlan } from "./professors.js";
import { MetaClawRepository, type PersistedWorkflowRun } from "./repository.js";
import { createReviewRecord } from "./review.js";
import {
  MetaClawSimulationOperator,
  type MetaClawLogger,
} from "./simulation-operator.js";

export type PaperReproductionRequest = {
  paperPath: string;
  objective?: string;
  runSimulation?: boolean;
  extractedMetadata?: Record<string, unknown>;
  /** When true, skip LLM agent consultations for faster execution. */
  fastMode?: boolean;
};

export type PaperReproductionResult = {
  workflow: WorkflowArtifacts;
  persisted: PersistedWorkflowRun;
  outputLines: string[];
};

export type PaperReproductionOrchestratorDeps = {
  projectRoot: string;
  skills: MetaClawSkillDef[];
  simulationOperator?: MetaClawSimulationOperator;
  repository?: MetaClawRepository;
  overlayServer?: OverlayServer;
  /** LLM provider for agent consultations. Set to "none" to disable. */
  llmProvider?: MetaClawProvider;
  /** LLM model override for agent consultations. */
  llmModel?: string;
  /** Timeout for each LLM agent call in milliseconds. */
  llmTimeoutMs?: number;
  openAiApiKey?: string;
  anthropicApiKey?: string;
};

function computeEvidenceSatisfied(workflow: WorkflowArtifacts): string[] {
  const satisfied = new Set<string>();
  if (workflow.fab_constraints) satisfied.add("fabrication_note");
  if (workflow.simulation_artifact?.status === "completed") {
    satisfied.add("report_csv");
    satisfied.add("s_parameters");
    if (workflow.evidence_targets.some((target) => target.key === "phase_map")) {
      satisfied.add("phase_map");
    }
    if (workflow.evidence_targets.some((target) => target.key === "field_profile")) {
      satisfied.add("field_profile");
    }
  }
  return [...satisfied];
}

function computeEvidenceCoverage(workflow: WorkflowArtifacts, evidenceSatisfied: string[]): number {
  const required = workflow.evidence_targets.filter((target) => target.required);
  if (required.length === 0) return 1;
  const satisfied = new Set(evidenceSatisfied);
  const covered = required.filter((target) => satisfied.has(target.key)).length;
  return covered / required.length;
}

function buildReviewFindings(workflow: WorkflowArtifacts): ReviewFinding[] {
  const findings: ReviewFinding[] = [];
  if (!workflow.design_family) {
    findings.push({
      severity: "critical",
      field: "design_family",
      message: "No design family was matched to an existing skill.",
    });
  }
  if (workflow.simulation_artifact?.status === "routed") {
    findings.push({
      severity: "warning",
      field: "simulation_artifact",
      message: "The workflow only routed to a runnable skill; no simulation evidence was produced yet.",
    });
  }
  if (workflow.simulation_artifact?.status === "catalog_only") {
    findings.push({
      severity: "warning",
      field: "simulation_artifact",
      message: "The matched skill is catalog-only and cannot be executed automatically yet.",
    });
  }
  if (workflow.simulation_artifact?.status === "failed") {
    findings.push({
      severity: "critical",
      field: "simulation_artifact",
      message: "Simulation execution failed in the operator stage.",
    });
  }
  for (const uncertainty of workflow.uncertainties) {
    if (uncertainty.severity === "high") {
      findings.push({
        severity: "warning",
        field: uncertainty.field,
        message: `High uncertainty remains for ${uncertainty.field}.`,
      });
    }
  }
  return findings;
}

function buildAgentLlmConfig(deps: PaperReproductionOrchestratorDeps): AgentLlmConfig | null {
  const provider = deps.llmProvider ?? "none";
  if (provider === "none") return null;
  return {
    provider,
    model: deps.llmModel,
    timeoutMs: deps.llmTimeoutMs,
    openAiApiKey: deps.openAiApiKey,
    anthropicApiKey: deps.anthropicApiKey,
  };
}

function isAgentEnabled(
  agentConfig: AgentLlmConfig | null,
  fastMode: boolean,
): agentConfig is AgentLlmConfig {
  return agentConfig !== null && !fastMode;
}

/** Safely attempt an agent consultation; returns null on failure so the workflow can continue. */
async function safeConsult(
  ...args: Parameters<typeof consultAgent>
): Promise<AgentResponse | null> {
  try {
    return await consultAgent(...args);
  } catch {
    return null;
  }
}

type MutableWorkflowState = WorkflowSnapshotInput;

function createInitialWorkflowState(taskPacket: TaskPacket): MutableWorkflowState {
  return {
    objective: taskPacket.objective,
    physicsDomain: taskPacket.physics_domain,
    designFamily: taskPacket.design_family,
    evidenceTargets: taskPacket.evidence_targets,
    uncertainties: taskPacket.uncertainties,
    solverPlan: null,
    fabConstraints: null,
    reviewVerdict: null,
    promotion: null,
    lessonSummary: null,
    docArtifact: null,
  };
}

function collectExecutionTrace(messages: ProtocolMessage[]): string[] {
  return messages
    .filter((message) => message.kind === "documentation")
    .map((message) => `[${message.phase}] ${message.message}`);
}

export class PaperReproductionOrchestrator {
  private readonly skills: MetaClawSkillDef[];
  private readonly repository: MetaClawRepository;
  private readonly simulationOperator: MetaClawSimulationOperator;
  private readonly overlayServer?: OverlayServer;
  private readonly agentConfig: AgentLlmConfig | null;

  constructor(deps: PaperReproductionOrchestratorDeps) {
    this.skills = deps.skills;
    this.repository = deps.repository ?? new MetaClawRepository(deps.projectRoot);
    this.simulationOperator = deps.simulationOperator ?? new MetaClawSimulationOperator();
    this.overlayServer = deps.overlayServer;
    this.agentConfig = buildAgentLlmConfig(deps);
  }

  async run(
    request: PaperReproductionRequest,
    logger?: MetaClawLogger,
  ): Promise<PaperReproductionResult> {
    const fastMode = request.fastMode === true;
    const useAgent = isAgentEnabled(this.agentConfig, fastMode);

    // Initialize overlay agents panel
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "running" },
      { name: "CEM Prof", state: "idle" },
      { name: "Mfg Prof", state: "idle" },
      { name: "Reviewer", state: "idle" },
      { name: "Curriculum", state: "idle" },
    ]);

    logger?.("[MetaClaw] 1/8 Paper agent analyzing source.");
    this.overlayServer?.setActiveWorkflow({
      taskId: "",
      objective: request.objective ?? "Paper reproduction",
      phase: "paper_parsing",
      iteration: 1,
      maxIterations: 8,
    });
    this.overlayServer?.pushMessage("Paper Agent: analyzing source document");
    const paperSummary = await analyzePaper({
      paperPath: request.paperPath,
      availableSkills: this.skills,
      objective: request.objective,
      extractedMetadata: request.extractedMetadata,
    });
    const matchedSkill = this.skills.find((skill) => skill.key === paperSummary.matched_skill_key);

    const taskPacket = createTaskPacket({
      objective: paperSummary.objective,
      physicsDomain: paperSummary.physics_domain,
      designFamily: paperSummary.matched_skill_key,
      evidenceTargets: paperSummary.evidence_targets,
      uncertainties: paperSummary.uncertainties,
      sourceDocuments: paperSummary.paper_path ? [paperSummary.paper_path] : [],
      provenance: paperSummary.extracted_parameters,
      notes: paperSummary.notes,
    });

    const workflowState = createInitialWorkflowState(taskPacket);
    const protocolMessages: ProtocolMessage[] = [];
    const recordMessage = (
      phase: WorkflowPhase,
      actor: string,
      kind: ProtocolMessage["kind"],
      message: string,
      related?: string,
      payload?: Record<string, unknown>,
    ): void => {
      protocolMessages.push(
        createProtocolMessage({
          kind,
          phase,
          actor,
          message,
          related,
          payload,
          snapshot: { ...workflowState },
        }),
      );
    };

    recordMessage(
      "paper_analysis",
      "paper_agent",
      "log",
      `Parsed ${paperSummary.title} and recovered ${taskPacket.uncertainties.length} unresolved field(s).`,
      "paper_summary",
      {
        paper_path: paperSummary.paper_path ?? null,
        matched_skill_key: paperSummary.matched_skill_key,
        family_candidates: paperSummary.design_family_candidates.slice(0, 3),
      },
    );
    recordMessage(
      "task_packet",
      "orchestrator",
      "decision",
      "Built typed task packet with provenance, evidence targets, and explicit uncertainties.",
      "task_packet",
      {
        task_id: taskPacket.task_id,
        source_documents: taskPacket.source_documents,
        provenance_fields: Object.keys(taskPacket.provenance),
        unresolved_fields: taskPacket.uncertainties.map((item) => item.field),
      },
    );
    recordMessage(
      "paper_analysis",
      "research_engineer",
      "documentation",
      "Started the paper reproduction record from the parsed source and task packet.",
      "doc_artifact",
      {
        paper_title: paperSummary.title,
        evidence_targets: taskPacket.evidence_targets.map((target) => target.key),
      },
    );

    // Update overlay after paper parsing
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done", lastAction: `Parsed: ${paperSummary.title}` },
      { name: "CEM Prof", state: "running" },
      { name: "Mfg Prof", state: "idle" },
      { name: "Reviewer", state: "idle" },
      { name: "Curriculum", state: "idle" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "paper_parsing",
      iteration: 2,
      maxIterations: 8,
    });

    // -------------------------------------------------------------------
    // CEM Professor: solver setup recommendations (rule-based + LLM)
    // -------------------------------------------------------------------
    logger?.("[MetaClaw] 2/8 CEM professor proposing solver plan.");
    this.overlayServer?.pushMessage("CEM Professor: proposing solver plan");
    recordMessage(
      "faculty_consult",
      "cem_professor",
      "prompt",
      "Prepare the solver plan from the typed task packet.",
      "solver_plan",
      {
        objective: taskPacket.objective,
        physics_domain: taskPacket.physics_domain,
        design_family: taskPacket.design_family,
      },
    );
    const solverPlan = proposeSolverPlan(taskPacket, matchedSkill);
    workflowState.solverPlan = solverPlan;
    recordMessage(
      "faculty_consult",
      "cem_professor",
      "response",
      `Proposed ${solverPlan.solver} plan with ${solverPlan.evidence_targets.length} evidence target(s).`,
      "solver_plan",
      {
        solver_plan: solverPlan,
      },
    );

    if (useAgent) {
      logger?.("[MetaClaw]   -> Consulting CEM Professor LLM agent for solver guidance.");
      this.overlayServer?.pushMessage("CEM Professor: consulting LLM agent");
      const cemPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Physics domain: ${taskPacket.physics_domain}`,
        `Design family: ${taskPacket.design_family ?? "unknown"}`,
        `Current solver plan: ${protocolYaml(solverPlan)}`,
        `Uncertainties: ${protocolYaml(taskPacket.uncertainties)}`,
        `Provenance: ${protocolYaml(taskPacket.provenance)}`,
        "",
        "Review the solver plan above and provide specific improvements or confirmations.",
        "Focus on boundary conditions, mesh strategy, and convergence criteria.",
      ].join("\n");
      recordMessage(
        "faculty_consult",
        "cem_professor",
        "prompt",
        "Requested LLM review of the solver plan.",
        "solver_plan",
        {
          prompt: cemPrompt,
        },
      );
      const cemResponse = await safeConsult(CEM_PROFESSOR, cemPrompt, this.agentConfig);
      if (cemResponse) {
        logger?.(`[MetaClaw]   -> CEM Professor responded (${cemResponse.provider}/${cemResponse.model}).`);
        taskPacket.notes.push(`[CEM Professor] ${cemResponse.text}`);
        solverPlan.rationale.push(`LLM CEM review (${cemResponse.model}): see task notes.`);
        recordMessage(
          "faculty_consult",
          "cem_professor",
          "response",
          `LLM CEM review returned additional guidance (${cemResponse.provider}/${cemResponse.model}).`,
          "solver_plan",
          {
            provider: cemResponse.provider,
            model: cemResponse.model,
            text: cemResponse.text,
          },
        );
      }
    }

    // -------------------------------------------------------------------
    // Materials Professor: substrate/material review (LLM-powered)
    // -------------------------------------------------------------------
    logger?.("[MetaClaw] 3/8 Manufacturing professor constraining fabrication.");
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done", lastAction: `Solver: ${solverPlan.solver}` },
      { name: "Mfg Prof", state: "running" },
      { name: "Reviewer", state: "idle" },
      { name: "Curriculum", state: "idle" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "simulation",
      iteration: 3,
      maxIterations: 8,
    });
    this.overlayServer?.pushMessage("Manufacturing Professor: constraining fabrication");
    recordMessage(
      "fabrication_gate",
      "manufacturing_professor",
      "prompt",
      "Derive fabrication constraints before geometry or solver commitment.",
      "fab_constraints",
      {
        objective: taskPacket.objective,
        design_family: taskPacket.design_family,
      },
    );
    const fabConstraints = proposeFabricationConstraints(taskPacket);
    workflowState.fabConstraints = fabConstraints;
    recordMessage(
      "fabrication_gate",
      "manufacturing_professor",
      "response",
      `Fabrication gate selected process ${fabConstraints.process}.`,
      "fab_constraints",
      {
        fab_constraints: fabConstraints,
      },
    );

    const hasMaterialUncertainty = taskPacket.uncertainties.some(
      (u) =>
        /substrate|material|dielectric|permittivity|conductor/i.test(u.field) ||
        /substrate|material|dielectric|permittivity|conductor/i.test(u.description),
    );

    if (useAgent && hasMaterialUncertainty) {
      logger?.("[MetaClaw]   -> Consulting Materials Professor LLM agent for material guidance.");
      this.overlayServer?.pushMessage("Materials Professor: consulting LLM agent for material guidance");
      const matPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Physics domain: ${taskPacket.physics_domain}`,
        `Current material stack: ${protocolYaml(fabConstraints.material_stack)}`,
        `Material-related uncertainties: ${protocolYaml(
          taskPacket.uncertainties.filter(
            (u) => /substrate|material|dielectric|permittivity|conductor/i.test(u.field + " " + u.description),
          ))}`,
        `Provenance: ${protocolYaml(taskPacket.provenance)}`,
        "",
        "Recommend specific materials and provide permittivity/loss values.",
        "Flag any materials that need further clarification.",
      ].join("\n");
      recordMessage(
        "faculty_consult",
        "materials_professor",
        "prompt",
        "Requested materials review for unresolved substrate or conductor assumptions.",
        "fab_constraints",
        {
          prompt: matPrompt,
        },
      );
      const matResponse = await safeConsult(MATERIALS_PROFESSOR, matPrompt, this.agentConfig);
      if (matResponse) {
        logger?.(`[MetaClaw]   -> Materials Professor responded (${matResponse.provider}/${matResponse.model}).`);
        taskPacket.notes.push(`[Materials Professor] ${matResponse.text}`);
        fabConstraints.tolerance_notes.push(`LLM Materials review (${matResponse.model}): see task notes.`);
        recordMessage(
          "faculty_consult",
          "materials_professor",
          "response",
          `Materials review returned additional substrate guidance (${matResponse.provider}/${matResponse.model}).`,
          "fab_constraints",
          {
            provider: matResponse.provider,
            model: matResponse.model,
            text: matResponse.text,
          },
        );
      }
    }

    // -------------------------------------------------------------------
    // Geometry and optics guidance (LLM-powered when applicable)
    // -------------------------------------------------------------------
    logger?.("[MetaClaw] 4/8 Geometry professor evaluating whether explicit geometry guidance is needed.");
    this.overlayServer?.pushMessage("Geometry Professor: evaluating geometry guidance");
    const geometryGuidance = proposeGeometryGuidance(taskPacket, paperSummary, fabConstraints);
    recordMessage(
      "geometry_gate",
      "geometry_professor",
      geometryGuidance.needed ? "response" : "log",
      geometryGuidance.needed
        ? "Geometry guidance was activated because the paper implies conformal or volumetric geometry."
        : "Geometry professor was not required for this paper-reproduction slice.",
      "geometry_guidance",
      geometryGuidance.needed
        ? {
            geometry_guidance: geometryGuidance,
          }
        : undefined,
    );

    if (useAgent && geometryGuidance.needed) {
      logger?.("[MetaClaw]   -> Consulting Geometry Professor LLM agent for geometry guidance.");
      this.overlayServer?.pushMessage("Geometry Professor: consulting LLM agent for geometry guidance");
      const geometryPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Design family: ${taskPacket.design_family ?? "unknown"}`,
        `Geometry guidance: ${protocolYaml(geometryGuidance)}`,
        `Fabrication constraints: ${protocolYaml(fabConstraints)}`,
        `Provenance: ${protocolYaml(taskPacket.provenance)}`,
        "",
        "Provide geometry and CAD guidance focused on parametric constraints, conformal mapping, and mesh-aware simplification.",
      ].join("\n");
      recordMessage(
        "geometry_gate",
        "geometry_professor",
        "prompt",
        "Requested LLM geometry guidance with fabrication constraints already applied.",
        "geometry_guidance",
        {
          prompt: geometryPrompt,
        },
      );
      const geometryResponse = await safeConsult(GEOMETRY_PROFESSOR, geometryPrompt, this.agentConfig);
      if (geometryResponse) {
        taskPacket.notes.push(`[Geometry Professor] ${geometryResponse.text}`);
        geometryGuidance.rationale.push(`LLM Geometry review (${geometryResponse.model}): see task notes.`);
        recordMessage(
          "geometry_gate",
          "geometry_professor",
          "response",
          `LLM geometry review returned CAD guidance (${geometryResponse.provider}/${geometryResponse.model}).`,
          "geometry_guidance",
          {
            provider: geometryResponse.provider,
            model: geometryResponse.model,
            text: geometryResponse.text,
          },
        );
      }
    }

    const isOpticsTask =
      taskPacket.physics_domain === "optics" ||
      /\b(phase|diffraction|beam.?steer|focus|lens|holograph|polariz)/i.test(taskPacket.objective);

    if (useAgent && isOpticsTask) {
      logger?.("[MetaClaw]   -> Consulting Optics Professor LLM agent for phase/diffraction guidance.");
      this.overlayServer?.pushMessage("Optics Professor: consulting LLM agent for phase/diffraction guidance");
      const optPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Physics domain: ${taskPacket.physics_domain}`,
        `Design family: ${taskPacket.design_family ?? "unknown"}`,
        `Evidence targets: ${protocolYaml(taskPacket.evidence_targets)}`,
        `Provenance: ${protocolYaml(taskPacket.provenance)}`,
        "",
        "Provide guidance on phase profile design, meta-atom selection, and diffraction efficiency.",
        "If a beam-steering or focusing function is implied, specify the required phase gradient.",
      ].join("\n");
      recordMessage(
        "geometry_gate",
        "optics_professor",
        "prompt",
        "Requested optics review for phase or diffraction behavior.",
        "geometry_guidance",
        {
          prompt: optPrompt,
        },
      );
      const optResponse = await safeConsult(OPTICS_PROFESSOR, optPrompt, this.agentConfig);
      if (optResponse) {
        logger?.(`[MetaClaw]   -> Optics Professor responded (${optResponse.provider}/${optResponse.model}).`);
        taskPacket.notes.push(`[Optics Professor] ${optResponse.text}`);
        recordMessage(
          "geometry_gate",
          "optics_professor",
          "response",
          `Optics review returned wavefront guidance (${optResponse.provider}/${optResponse.model}).`,
          "geometry_guidance",
          {
            provider: optResponse.provider,
            model: optResponse.model,
            text: optResponse.text,
          },
        );
      }
    }

    // -------------------------------------------------------------------
    // Manufacturing Professor: fabrication feasibility (LLM-powered)
    // -------------------------------------------------------------------
    if (useAgent) {
      logger?.("[MetaClaw]   -> Consulting Manufacturing Professor LLM agent for fabrication review.");
      this.overlayServer?.pushMessage("Manufacturing Professor: consulting LLM agent for fabrication feasibility");
      const mfgPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Design family: ${taskPacket.design_family ?? "unknown"}`,
        `Process: ${fabConstraints.process}`,
        `Material stack: ${protocolYaml(fabConstraints.material_stack)}`,
        `Fabrication constraints: ${protocolYaml(fabConstraints.constraints)}`,
        `Provenance: ${protocolYaml(taskPacket.provenance)}`,
        "",
        "Evaluate fabrication feasibility. Identify minimum feature sizes, tolerance risks,",
        "and recommend process adjustments if needed.",
      ].join("\n");
      recordMessage(
        "fabrication_gate",
        "manufacturing_professor",
        "prompt",
        "Requested LLM fabrication-feasibility review.",
        "fab_constraints",
        {
          prompt: mfgPrompt,
        },
      );
      const mfgResponse = await safeConsult(MANUFACTURING_PROFESSOR, mfgPrompt, this.agentConfig);
      if (mfgResponse) {
        logger?.(`[MetaClaw]   -> Manufacturing Professor responded (${mfgResponse.provider}/${mfgResponse.model}).`);
        taskPacket.notes.push(`[Manufacturing Professor] ${mfgResponse.text}`);
        fabConstraints.constraints.push(`LLM Manufacturing review (${mfgResponse.model}): see task notes.`);
        recordMessage(
          "fabrication_gate",
          "manufacturing_professor",
          "response",
          `Manufacturing review returned process guidance (${mfgResponse.provider}/${mfgResponse.model}).`,
          "fab_constraints",
          {
            provider: mfgResponse.provider,
            model: mfgResponse.model,
            text: mfgResponse.text,
          },
        );
      }
    }

    // -------------------------------------------------------------------
    // Simulation execution
    // -------------------------------------------------------------------
    logger?.("[MetaClaw] 5/8 Simulation operator routing or executing.");
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done" },
      { name: "Mfg Prof", state: "done" },
      { name: "Sim Operator", state: "running" },
      { name: "Reviewer", state: "idle" },
      { name: "Curriculum", state: "idle" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "simulation",
      iteration: 5,
      maxIterations: 8,
    });
    this.overlayServer?.pushMessage("Simulation Operator: routing or executing");
    recordMessage(
      "simulation",
      "simulation_operator",
      "prompt",
      request.runSimulation
        ? "Executing the matched skill through the simulation adapter."
        : "Routing the matched skill through the simulation adapter without execution.",
      "simulation_artifact",
      {
        run_simulation: Boolean(request.runSimulation),
        matched_skill_key: matchedSkill?.key ?? null,
      },
    );
    const simulationArtifact = await this.simulationOperator.execute(
      {
        taskPacket,
        matchedSkill,
        runSimulation: Boolean(request.runSimulation),
      },
      logger,
    );
    recordMessage(
      "simulation",
      "simulation_operator",
      "response",
      `Simulation stage finished with status ${simulationArtifact.status}.`,
      "simulation_artifact",
      {
        simulation_artifact: simulationArtifact,
      },
    );
    recordMessage(
      "simulation",
      "research_engineer",
      "documentation",
      `Captured simulation-operator status ${simulationArtifact.status}.`,
      "doc_artifact",
      {
        status: simulationArtifact.status,
        notes: simulationArtifact.notes,
      },
    );

    const workflowBase: WorkflowArtifacts = {
      task_packet: taskPacket,
      paper_summary: paperSummary,
      objective: taskPacket.objective,
      physics_domain: taskPacket.physics_domain,
      design_family: taskPacket.design_family,
      evidence_targets: taskPacket.evidence_targets,
      uncertainties: taskPacket.uncertainties,
      protocol_messages: protocolMessages,
      solver_plan: solverPlan,
      fab_constraints: fabConstraints,
      geometry_guidance: geometryGuidance.needed ? geometryGuidance : null,
      simulation_artifact: simulationArtifact,
      review_verdict: null,
      promotion: null,
      lesson_summary: null,
      doc_artifact: null,
    };

    const evidenceSatisfied = computeEvidenceSatisfied(workflowBase);
    const evidenceCoverage = computeEvidenceCoverage(workflowBase, evidenceSatisfied);
    const findings = buildReviewFindings(workflowBase);
    const contradictions =
      paperSummary.design_family_candidates.length > 1 &&
      (paperSummary.design_family_candidates[0]?.score ?? 0) -
        (paperSummary.design_family_candidates[1]?.score ?? 0) <=
        1
        ? [
            `Top family candidates ${paperSummary.design_family_candidates[0]?.key} and ${paperSummary.design_family_candidates[1]?.key} are nearly tied.`,
          ]
        : [];

    // -------------------------------------------------------------------
    // Reviewer Agent: post-simulation validation (LLM-powered)
    // -------------------------------------------------------------------
    logger?.("[MetaClaw] 6/8 Reviewer evaluating evidence and uncertainties.");
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done" },
      { name: "Mfg Prof", state: "done" },
      { name: "Sim Operator", state: "done", lastAction: `Status: ${simulationArtifact.status}` },
      { name: "Reviewer", state: "running" },
      { name: "Curriculum", state: "idle" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "review",
      iteration: 6,
      maxIterations: 8,
    });
    this.overlayServer?.pushMessage("Reviewer: evaluating evidence and uncertainties");
    recordMessage(
      "review_gate",
      "reviewer_ta",
      "prompt",
      "Apply the independent post-simulation gate before any promotion decision.",
      "review_verdict",
      {
        evidence_targets: taskPacket.evidence_targets.map((target) => target.key),
        evidence_satisfied: evidenceSatisfied,
      },
    );

    if (useAgent) {
      logger?.("[MetaClaw]   -> Consulting Reviewer Agent LLM for result validation.");
      this.overlayServer?.pushMessage("Reviewer Agent: consulting LLM for result validation");
      const reviewPrompt = [
        `Objective: ${taskPacket.objective}`,
        `Design family: ${taskPacket.design_family ?? "unknown"}`,
        `Simulation status: ${simulationArtifact.status}`,
        `Simulation notes: ${protocolYaml(simulationArtifact.notes)}`,
        `Solver plan: ${protocolYaml(solverPlan)}`,
        `Fabrication constraints: ${protocolYaml(fabConstraints)}`,
        `Evidence satisfied: ${protocolYaml(evidenceSatisfied)}`,
        `Evidence targets: ${protocolYaml(taskPacket.evidence_targets)}`,
        `Uncertainties: ${protocolYaml(taskPacket.uncertainties)}`,
        `Contradictions: ${protocolYaml(contradictions)}`,
        `Findings so far: ${protocolYaml(findings)}`,
        "",
        "Critically review the workflow results. Identify any physical implausibility,",
        "convergence concerns, missing evidence, or unresolved uncertainties.",
        "Provide your assessment with severity levels for each finding.",
      ].join("\n");
      recordMessage(
        "review_gate",
        "reviewer_agent",
        "prompt",
        "Requested advisory LLM review. Rule-based reviewer gate remains canonical.",
        "review_verdict",
        {
          prompt: reviewPrompt,
        },
      );
      const reviewResponse = await safeConsult(REVIEWER_AGENT, reviewPrompt, this.agentConfig);
      if (reviewResponse) {
        logger?.(`[MetaClaw]   -> Reviewer Agent responded (${reviewResponse.provider}/${reviewResponse.model}).`);
        taskPacket.notes.push(`[Reviewer Agent] ${reviewResponse.text}`);
        recordMessage(
          "review_gate",
          "reviewer_agent",
          "response",
          `Advisory LLM reviewer returned a critique (${reviewResponse.provider}/${reviewResponse.model}).`,
          "review_verdict",
          {
            provider: reviewResponse.provider,
            model: reviewResponse.model,
            text: reviewResponse.text,
          },
        );
      }
    }

    const reviewRecord = createReviewRecord(
      "reviewer_ta",
      {
        findings,
        uncertainties: taskPacket.uncertainties,
        evidenceTargets: taskPacket.evidence_targets,
        evidenceSatisfied,
        contradictions,
        requiresHumanReview: contradictions.length > 0,
        fabricationReady: fabConstraints.fabrication_ready,
        simulationArtifact,
      },
      ["paper_summary", "solver_plan", "fab_constraints", "simulation_artifact"],
      {
        reviewStage: "post_simulation_gate",
        independentFrom: ["simulation_operator"],
      },
    );
    workflowState.reviewVerdict = reviewRecord;
    recordMessage(
      "review_gate",
      "reviewer_ta",
      "review",
      `Reviewer gate produced ${reviewRecord.review_verdict}.`,
      "review_verdict",
      {
        review_record: reviewRecord,
      },
    );
    recordMessage(
      "review_gate",
      "research_engineer",
      "documentation",
      `Recorded independent reviewer verdict ${reviewRecord.review_verdict}.`,
      "doc_artifact",
      {
        blocking_issues: reviewRecord.blocking_issues,
      },
    );

    logger?.("[MetaClaw] 7/8 Research engineer writing lesson summary and documentation.");
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done" },
      { name: "Reviewer", state: "done", lastAction: `Verdict: ${reviewRecord.review_verdict}` },
      { name: "Documentation", state: "running" },
      { name: "Curriculum", state: "idle" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "documentation",
      iteration: 7,
      maxIterations: 8,
    });
    this.overlayServer?.pushMessage("Research Engineer: writing lesson summary and documentation");
    const lessonSummary = createLessonSummary({
      objective: taskPacket.objective,
      acceptedDesignFamily:
        reviewRecord.review_verdict === "fail" ? null : taskPacket.design_family,
      keyTakeaways: [
        matchedSkill
          ? `Reuse ${matchedSkill.key} as the initial paper-derived family anchor.`
          : "No existing family match was found; preserve this as a catalog-only candidate.",
        "Keep provenance explicit for extracted frequency, materials, and design-family assumptions.",
        fabConstraints.fabrication_ready
          ? "Fabrication constraints are concrete enough to stay in the loop before promotion."
          : "Fabrication realism remains incomplete and should block public promotion.",
      ],
      pitfalls: [
        ...taskPacket.uncertainties.map((item) => `${item.field}: ${item.description}`),
        ...(simulationArtifact.status !== "completed"
          ? ["No completed solver evidence is available yet."]
          : []),
      ],
      nextActions: [
        request.runSimulation
          ? "Review generated reports and verify that they align with the paper claims."
          : "Run the routed skill through HFSS once the remaining uncertainties are resolved.",
        "Preserve the review record before promoting the skill.",
      ],
    });
    workflowState.lessonSummary = lessonSummary;
    recordMessage(
      "documentation",
      "research_engineer",
      "documentation",
      "Recorded lesson summary and next actions while execution context was still live.",
      "lesson_summary",
      {
        lesson_summary: lessonSummary,
      },
    );

    const documentationArtifact = createDocumentationArtifact({
      kind: request.runSimulation ? "experiment_digest" : "research_note",
      title: `Paper reproduction workflow: ${paperSummary.title}`,
      objective: taskPacket.objective,
      evidenceTargets: taskPacket.evidence_targets.map((target) => target.key),
      assumptions: [
        ...solverPlan.rationale,
        ...fabConstraints.constraints,
        ...(geometryGuidance.needed ? geometryGuidance.rationale : []),
      ],
      outcomes: [
        `Review verdict: ${reviewRecord.review_verdict}`,
        `Simulation operator status: ${simulationArtifact.status}`,
        ...simulationArtifact.notes.slice(0, 3),
      ],
      fabricationNotes: [
        `Process: ${fabConstraints.process}`,
        ...fabConstraints.tolerance_notes,
      ],
      provenanceNotes: Object.entries(taskPacket.provenance).map(
        ([key, value]) =>
          `${key}: ${String(value.value)} (${value.provenance}${value.source ? ` from ${value.source}` : ""})`,
      ),
      executionTrace: collectExecutionTrace(protocolMessages),
    });
    workflowState.docArtifact = documentationArtifact;
    recordMessage(
      "documentation",
      "research_engineer",
      "documentation",
      "Published the documentation artifact from the live execution trace.",
      "doc_artifact",
      {
        title: documentationArtifact.doc_artifact.title,
        execution_trace_length: documentationArtifact.doc_artifact.execution_trace.length,
      },
    );

    logger?.("[MetaClaw] 8/8 Curriculum agent deciding promotion state.");
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done" },
      { name: "Reviewer", state: "done" },
      { name: "Documentation", state: "done" },
      { name: "Curriculum", state: "running" },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "documentation",
      iteration: 8,
      maxIterations: 8,
      score: evidenceCoverage,
      recommendation: reviewRecord.review_verdict,
    });
    this.overlayServer?.pushMessage("Curriculum Agent: deciding promotion state");
    const promotionRecord = decidePromotion({
      review: reviewRecord,
      evidenceCoverage,
      fabricationReady: fabConstraints.fabrication_ready,
      simulationExecuted: simulationArtifact.status === "completed",
    });
    workflowState.promotion = promotionRecord;
    recordMessage(
      "promotion_gate",
      "curriculum_agent",
      "decision",
      `Promotion decision recorded as ${promotionRecord.promotion}.`,
      "promotion",
      {
        promotion: promotionRecord,
      },
    );

    const workflow: WorkflowArtifacts = {
      ...workflowBase,
      review_verdict: reviewRecord,
      promotion: promotionRecord,
      lesson_summary: lessonSummary,
      doc_artifact: documentationArtifact,
    };

    const persisted = await this.repository.saveWorkflowRun(workflow);
    const outputLines = [
      "",
      `MetaClaw paper workflow complete: ${paperSummary.title}`,
      `  Task ID:          ${taskPacket.task_id}`,
      `  Design family:    ${taskPacket.design_family ?? "(unmatched)"}`,
      `  Simulation:       ${simulationArtifact.status}`,
      `  Review verdict:   ${reviewRecord.review_verdict}`,
      `  Promotion:        ${promotionRecord.promotion}`,
      `  Evidence coverage:${promotionRecord.evidence_coverage.toFixed(2)}`,
      `  LLM agents:       ${useAgent ? "enabled" : "disabled"}`,
      `  Run directory:    ${persisted.runDirectory}`,
      `  Workflow YAML:    ${persisted.files.workflow}`,
      `  Protocol YAML:    ${persisted.files.protocolMessages}`,
      `  Review YAML:      ${persisted.files.review}`,
      `  Doc artifact:     ${persisted.files.documentationMarkdown}`,
    ];

    // Final overlay update — all agents done
    this.overlayServer?.setAgents([
      { name: "Paper Agent", state: "done" },
      { name: "CEM Prof", state: "done" },
      { name: "Reviewer", state: "done", lastAction: `Verdict: ${reviewRecord.review_verdict}` },
      { name: "Documentation", state: "done" },
      { name: "Curriculum", state: "done", lastAction: `Promotion: ${promotionRecord.promotion}` },
    ]);
    this.overlayServer?.setActiveWorkflow({
      taskId: taskPacket.task_id,
      objective: taskPacket.objective,
      phase: "documentation",
      iteration: 8,
      maxIterations: 8,
      score: evidenceCoverage,
      recommendation: `${reviewRecord.review_verdict} / ${promotionRecord.promotion}`,
    });
    this.overlayServer?.pushMessage(`Workflow complete: ${reviewRecord.review_verdict} / ${promotionRecord.promotion}`);

    return { workflow, persisted, outputLines };
  }
}
