import fs from "node:fs/promises";
import path from "node:path";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";
import { parsePdf, type ParsedPaper } from "../utils/pdf-parser.js";
import { readYaml } from "../utils/yaml-file.mjs";
import {
  type CandidateDesignFamily,
  type EvidenceTarget,
  type PaperSummary,
  type ParameterProvenanceMap,
  type PhysicsDomain,
  type UncertaintyRecord,
  withProvenance,
  protocolYaml,
} from "./protocol.js";

export type AnalyzePaperInput = {
  paperPath: string;
  availableSkills: MetaClawSkillDef[];
  objective?: string;
  extractedMetadata?: Record<string, unknown>;
};

function normalizeText(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function compactWhitespace(value: string): string {
  return value.replace(/\s+/g, " ").trim();
}

function stripTexMarkup(value: string): string {
  return value
    .replace(/%.*$/gm, " ")
    .replace(/\\[a-zA-Z*]+(?:\[[^\]]*\])?(?:\{([^}]*)\})?/g, " $1 ")
    .replace(/[{}]/g, " ");
}

function inferPhysicsDomain(text: string): PhysicsDomain {
  const lower = text.toLowerCase();
  if (/\b(optical|photonics|nanophotonic|wavelength|diffraction)\b/.test(lower)) {
    return /\b(acoustic|ultrasound)\b/.test(lower) ? "mixed" : "optics";
  }
  if (/\b(acoustic|ultrasound|pressure field|impedance)\b/.test(lower)) {
    return "acoustics";
  }
  if (/\b(rf|microwave|millimeter|wireless|ghz|floquet|s-parameter|hfss)\b/.test(lower)) {
    return "rf";
  }
  return "mixed";
}

function scoreSkillMatch(
  paperBaseName: string,
  normalizedText: string,
  skill: MetaClawSkillDef,
): CandidateDesignFamily | null {
  const reasons: string[] = [];
  let score = 0;
  const key = normalizeText(skill.key);
  const label = normalizeText(skill.label);
  const paperFile = normalizeText(skill.paper_file ?? "");

  if (paperBaseName === key || paperBaseName === paperFile) {
    score += 6;
    reasons.push("paper filename matches skill key or paper_file");
  }
  if (paperFile && paperBaseName.includes(paperFile)) {
    score += 4;
    reasons.push("paper filename contains declared paper_file");
  }
  if (key && normalizedText.includes(` ${key} `)) {
    score += 4;
    reasons.push("paper text mentions skill key");
  }
  if (label && normalizedText.includes(` ${label} `)) {
    score += 3;
    reasons.push("paper text mentions skill label");
  }
  if (
    skill.description &&
    normalizeText(skill.description)
      .split(" ")
      .filter((token) => token.length > 5)
      .some((token) => normalizedText.includes(token))
  ) {
    score += 2;
    reasons.push("paper text overlaps with skill description");
  }

  if (score === 0) {
    return null;
  }
  return { key: skill.key, score, reasons };
}

function uniqueStrings(items: string[]): string[] {
  return [...new Set(items.filter(Boolean))];
}

function extractFrequency(text: string): number | null {
  const match = text.match(/(\d+(?:\.\d+)?)\s*ghz\b/i);
  if (!match?.[1]) return null;
  const parsed = Number.parseFloat(match[1]);
  return Number.isFinite(parsed) ? parsed : null;
}

function extractMaterials(text: string): string[] {
  const materialCandidates = [
    "TPU",
    "PLA",
    "PETG",
    "Nylon",
    "FR4_epoxy",
    "FR4",
    "silicon",
    "alumina",
    "copper",
    "aluminum",
    "silver",
    "gold",
    "Rogers RT/duroid 5880 (tm)",
  ];

  const found: string[] = [];
  for (const candidate of materialCandidates) {
    const escaped = candidate.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (new RegExp(`\\b${escaped}\\b`, "i").test(text)) {
      found.push(candidate);
    }
  }
  return uniqueStrings(found);
}

function buildEvidenceTargets(
  matchedSkill: MetaClawSkillDef | undefined,
  text: string,
): EvidenceTarget[] {
  const targets: EvidenceTarget[] = [];

  if (matchedSkill?.simulation?.report_terms?.length) {
    targets.push({
      key: "s_parameters",
      kind: "s_parameters",
      description: `Validate ${matchedSkill.simulation.report_terms.join(", ")} from the reconstructed model.`,
      required: true,
      expectedArtifact: "csv",
    });
  } else {
    targets.push({
      key: "s_parameters",
      kind: "s_parameters",
      description: "Produce S-parameter evidence for the reproduced structure.",
      required: true,
      expectedArtifact: "csv",
    });
  }

  if (/\bphase\b/i.test(text)) {
    targets.push({
      key: "phase_map",
      kind: "phase_map",
      description: "Capture phase behavior or phase map evidence mentioned by the source.",
      required: false,
      expectedArtifact: "report_dir",
    });
  }
  if (/\b(field|focus|retroreflect|beam)\b/i.test(text)) {
    targets.push({
      key: "field_profile",
      kind: "field_profile",
      description: "Capture field or focusing evidence if the source claims it.",
      required: false,
      expectedArtifact: "report_dir",
    });
  }

  targets.push({
    key: "fabrication_note",
    kind: "fabrication_note",
    description: "Emit a fabrication-oriented note before promotion.",
    required: true,
    expectedArtifact: "fabrication_card",
  });
  targets.push({
    key: "report_csv",
    kind: "report_csv",
    description: "Produce or route to a report CSV artifact.",
    required: true,
    expectedArtifact: "csv",
  });

  return targets;
}

async function readPaperSource(
  paperPath: string,
  extractedMetadata?: Record<string, unknown>,
): Promise<{
  title: string;
  text: string;
  metadata: Record<string, unknown>;
  notes: string[];
  parsedPaper?: ParsedPaper;
}> {
  const ext = path.extname(paperPath).toLowerCase();
  const notes: string[] = [];
  const metadata = { ...(extractedMetadata ?? {}) };

  // ---- PDF parsing ----
  if (ext === ".pdf") {
    try {
      const parsed = await parsePdf(paperPath);
      const sectionText = parsed.sections.map((s) => `${s.heading}: ${s.content}`).join(" ");
      const fullText = compactWhitespace(
        [parsed.title, parsed.abstract, sectionText, parsed.rawText].filter(Boolean).join(" "),
      );
      notes.push(`PDF parsed successfully (${parsed.sections.length} sections detected).`);
      if (parsed.figures.length > 0) {
        notes.push(`Detected ${parsed.figures.length} figure caption(s).`);
      }
      if (parsed.tables.length > 0) {
        notes.push(`Detected ${parsed.tables.length} table(s).`);
      }
      return {
        title: parsed.title,
        text: fullText,
        metadata: { ...metadata, abstract: parsed.abstract },
        notes,
        parsedPaper: parsed,
      };
    } catch (err) {
      notes.push(
        `PDF parsing failed: ${err instanceof Error ? err.message : String(err)}. Falling back to filename-level matching.`,
      );
      return {
        title: compactWhitespace(path.basename(paperPath, ext)),
        text: "",
        metadata,
        notes,
      };
    }
  }

  // ---- Existing non-PDF formats ----
  try {
    if (ext === ".yaml" || ext === ".yml" || ext === ".json") {
      const value = await readYaml(paperPath);
      if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Paper metadata must be a mapping.");
      const parsed = value as Record<string, unknown>;
      const merged = { ...parsed, ...metadata };
      const title =
        typeof merged.title === "string"
          ? merged.title
          : compactWhitespace(path.basename(paperPath, ext));
      const text =
        typeof merged.summary === "string"
          ? merged.summary
          : typeof merged.abstract === "string"
          ? merged.abstract
          : protocolYaml(merged);
      return { title, text: compactWhitespace(text), metadata: merged, notes };
    }
    const raw = await fs.readFile(paperPath, "utf8");
    if (ext === ".tex") {
      const titleMatch = raw.match(/\\title\{([^}]*)\}/);
      const title = compactWhitespace(titleMatch?.[1] ?? path.basename(paperPath, ext));
      return { title, text: compactWhitespace(stripTexMarkup(raw)), metadata, notes };
    }
    if (ext === ".md" || ext === ".txt") {
      return {
        title: compactWhitespace(path.basename(paperPath, ext)),
        text: compactWhitespace(raw),
        metadata,
        notes,
      };
    }


    notes.push(
      `Unsupported paper format ${ext || "(none)"}. Falling back to filename-level matching and provided metadata.`,
    );
  } catch (err) {
    notes.push(`Could not read paper source: ${err instanceof Error ? err.message : String(err)}`);
  }

  return {
    title: compactWhitespace(path.basename(paperPath, ext)),
    text: "",
    metadata,
    notes,
  };
}

export async function analyzePaper(input: AnalyzePaperInput): Promise<PaperSummary> {
  const resolvedPath = path.resolve(input.paperPath);
  const paperBaseName = normalizeText(path.basename(resolvedPath, path.extname(resolvedPath)));
  const source = await readPaperSource(resolvedPath, input.extractedMetadata);
  const normalizedText = ` ${normalizeText(source.text)} `;

  const candidates = input.availableSkills
    .map((skill) => scoreSkillMatch(paperBaseName, normalizedText, skill))
    .filter((candidate): candidate is CandidateDesignFamily => candidate !== null)
    .sort((left, right) => right.score - left.score);

  const matchedSkill =
    candidates.length > 0
      ? input.availableSkills.find((skill) => skill.key === candidates[0]?.key)
      : undefined;

  const extractedParameters: ParameterProvenanceMap = {};
  const uncertainties: UncertaintyRecord[] = [];

  const frequency = extractFrequency(source.text);
  if (frequency != null) {
    extractedParameters.frequency_ghz = withProvenance(
      frequency,
      "direct_from_paper",
      resolvedPath,
      "Frequency extracted from paper text.",
    );
  } else {
    uncertainties.push({
      field: "frequency_ghz",
      severity: "medium",
      description: "Operating frequency was not found directly in the paper source.",
      provenance: "unresolved",
      resolutionHint: "Check figures, captions, or supply extracted metadata.",
    });
  }

  const materials = extractMaterials(source.text);
  if (materials[0]) {
    extractedParameters.substrate_material = withProvenance(
      materials[0],
      "inferred",
      resolvedPath,
      "First detected material token was used as the substrate/material hint.",
    );
  } else {
    uncertainties.push({
      field: "substrate_material",
      severity: "medium",
      description: "No clear substrate or fabrication material was detected.",
      provenance: "unresolved",
      resolutionHint: "Review material section or provide metadata.",
    });
  }
  if (materials[1]) {
    extractedParameters.metal_material = withProvenance(
      materials[1],
      "inferred",
      resolvedPath,
      "Second detected material token was used as the conductor/material hint.",
    );
  }

  if (matchedSkill) {
    extractedParameters.design_family = withProvenance(
      matchedSkill.key,
      candidates[0]?.reasons.some((reason) => reason.includes("filename"))
        ? "direct_from_paper"
        : "inferred",
      resolvedPath,
      candidates[0]?.reasons.join("; "),
    );
  } else {
    uncertainties.push({
      field: "design_family",
      severity: "high",
      description: "No existing skill matched the supplied paper strongly enough.",
      provenance: "unresolved",
      resolutionHint: "Create a new catalog skill or provide extracted metadata.",
    });
  }

  const objective =
    input.objective?.trim() ||
    (typeof source.metadata.objective === "string" ? source.metadata.objective : "") ||
    `Reproduce ${source.title} as an auditable MetaClaw paper workflow.`;

  return {
    paper_path: resolvedPath,
    title: source.title,
    objective,
    physics_domain: inferPhysicsDomain(source.text),
    matched_skill_key: matchedSkill?.key ?? null,
    design_family_candidates: candidates,
    extracted_parameters: extractedParameters,
    evidence_targets: buildEvidenceTargets(matchedSkill, source.text),
    uncertainties,
    notes: [
      ...source.notes,
      ...(matchedSkill
        ? [`Matched to skill ${matchedSkill.key}${matchedSkill.implemented === false ? " (catalog only)" : ""}.`]
        : ["No direct skill match; workflow will stay catalog-only unless promoted later."]),
    ],
    source_excerpt: source.text ? source.text.slice(0, 1200) : undefined,
  };
}
