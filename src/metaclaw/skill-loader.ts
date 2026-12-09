import fs from "node:fs/promises";
import path from "node:path";
import { readYaml } from "../utils/yaml-file.mjs";
import {
  isFlaskBackedSimulationEngine,
  isSimulationEngine,
  type SimulationEngine,
} from "./simulation-backend-catalog.js";

export type { SimulationEngine } from "./simulation-backend-catalog.js";

export const RUNTIME_SKILL_PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0" as const;

export type HfssSkillProfile = {
  geometry?: {
    cuboid_origin_mode?: "bottom_at_zero" | "top_at_zero";
  };
  ports?: {
    mode?: "floquet_two_port" | "reflection_top";
    port1_deembed?: {
      reference?: "cuboid_top" | "cuboid_bottom";
      offset_mm?: number;
    };
  };
  mock_response?: {
    q_factor?: number;
    loss?: number;
  };
};

export type CanonicalCompilerParameterDefinition = {
  type: "number";
  default: number;
  minimum: number;
  maximum: number;
  canonical_unit: string;
};

export type RuntimeArtifactBinding = {
  role: string;
  path: string;
  sha256: string;
  byte_count: number;
  evidence_scope: string;
};

export type MetaClawSkillDef = {
  catalog_schema_version: typeof RUNTIME_SKILL_PROFILE_SCHEMA;
  key: string;
  label: string;
  engine: SimulationEngine;
  /** Explicitly reviewed legacy alternates; the primary engine must be included. */
  engines?: SimulationEngine[];
  execution_interface?: "canonical_control_plane";
  canonical_compiler?: {
    schema_version: "metaclaw.canonical-skill-compiler/1.0";
    compiler_id: string;
    solver: SimulationEngine;
    projection_profile: string;
    output_domain: "near_field" | "far_field";
    compiler_manifest_sha256: string;
    parameters: Record<string, CanonicalCompilerParameterDefinition>;
  };
  description?: string;
  paper_file?: string;
  hfss_pattern?: string;
  hfss?: HfssSkillProfile;
  defaults: Record<string, unknown>;
  simulation?: {
    force_two_port?: boolean;
    report_terms?: string[];
  };
  tmm?: {
    config_path: string;
  };
  implemented?: boolean;
  ui_enabled?: boolean;
  status?: string;
  maturity?: string;
  verification_scope?: string;
  notes?: string;
  /** Declarative result semantics only; never treated as execution evidence. */
  output_contract?: Record<string, unknown>;
  observable_contract?: Record<string, unknown>;
  immutable_defaults?: string[];
  /** Repository-owned byte identities; not execution or scientific evidence. */
  artifact_bindings?: RuntimeArtifactBinding[];
};

const ARTIFACT_ROLE_PATTERN = /^[a-z][a-z0-9_]{0,63}$/;
const SHA256_PATTERN = /^[0-9a-f]{64}$/;

function parseArtifactBindings(raw: unknown): RuntimeArtifactBinding[] | undefined | null {
  if (raw === undefined) return undefined;
  if (!Array.isArray(raw) || raw.length === 0 || raw.length > 32) return null;
  const allowed = new Set(["role", "path", "sha256", "byte_count", "evidence_scope"]);
  const roles = new Set<string>();
  const paths = new Set<string>();
  const bindings: RuntimeArtifactBinding[] = [];
  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) return null;
    const value = item as Record<string, unknown>;
    const keys = Object.keys(value);
    if (keys.length !== allowed.size || keys.some((key) => !allowed.has(key))) return null;
    const role = typeof value.role === "string" ? value.role : "";
    const artifactPath = typeof value.path === "string" ? value.path : "";
    const pathParts = artifactPath.split("/");
    if (
      !ARTIFACT_ROLE_PATTERN.test(role) ||
      roles.has(role) ||
      artifactPath.length === 0 ||
      artifactPath.length > 512 ||
      artifactPath.startsWith("/") ||
      artifactPath.includes("\\") ||
      artifactPath.includes(":") ||
      pathParts.some((part) => part.length === 0 || part === "." || part === "..") ||
      paths.has(artifactPath) ||
      typeof value.sha256 !== "string" ||
      !SHA256_PATTERN.test(value.sha256) ||
      typeof value.byte_count !== "number" ||
      !Number.isSafeInteger(value.byte_count) ||
      value.byte_count <= 0 ||
      typeof value.evidence_scope !== "string" ||
      value.evidence_scope.trim().length === 0 ||
      value.evidence_scope.length > 500
    ) {
      return null;
    }
    roles.add(role);
    paths.add(artifactPath);
    bindings.push({
      role,
      path: artifactPath,
      sha256: value.sha256,
      byte_count: value.byte_count,
      evidence_scope: value.evidence_scope.trim(),
    });
  }
  return bindings;
}

function parseSkillRecord(raw: unknown, filename: string): MetaClawSkillDef | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;

  if (obj.catalog_schema_version !== RUNTIME_SKILL_PROFILE_SCHEMA) return null;

  // Paper-ingestion failures are research records, never executable profiles.
  // Reject them before legacy defaults can synthesize a key or HFSS engine.
  if (
    obj.skill_source === "batch_extracted" ||
    Object.prototype.hasOwnProperty.call(obj, "extraction_errors")
  ) {
    return null;
  }

  const key = typeof obj.key === "string" ? obj.key.trim() : "";
  const filenameStem = path.basename(filename, path.extname(filename));
  if (!/^[a-z0-9][a-z0-9_.-]{0,127}$/.test(key) || filenameStem.toLowerCase() !== key) {
    return null;
  }

  const hasExplicitEngine = typeof obj.engine === "string" && obj.engine.trim().length > 0;
  if (!hasExplicitEngine) return null;
  const rawEngine = (obj.engine as string).trim().toLowerCase();
  if (!isSimulationEngine(rawEngine)) return null;
  const engine = rawEngine;
  let engines: SimulationEngine[] | undefined;
  if (obj.engines !== undefined) {
    if (!Array.isArray(obj.engines) || obj.engines.length === 0) return null;
    const normalized = obj.engines.map((value) =>
      typeof value === "string" ? value.trim().toLowerCase() : "",
    );
    if (
      normalized.some((value) => !isSimulationEngine(value)) ||
      new Set(normalized).size !== normalized.length ||
      !normalized.includes(engine)
    ) {
      return null;
    }
    engines = normalized as SimulationEngine[];
  }
  if (!obj.defaults || typeof obj.defaults !== "object" || Array.isArray(obj.defaults)) {
    return null;
  }
  if (typeof obj.implemented !== "boolean" || typeof obj.ui_enabled !== "boolean") {
    return null;
  }
  const status = typeof obj.status === "string" ? obj.status.trim().toLowerCase() : "";
  const maturity =
    typeof obj.maturity === "string" ? obj.maturity.trim().toLowerCase() : "";
  if (!status && !maturity) return null;
  const defaults = obj.defaults as Record<string, unknown>;
  const artifactBindings = parseArtifactBindings(obj.artifact_bindings);
  if (artifactBindings === null) return null;

  const executionInterface =
    obj.execution_interface === "canonical_control_plane"
      ? "canonical_control_plane" as const
      : undefined;
  if (executionInterface && engines && (engines.length !== 1 || engines[0] !== engine)) {
    return null;
  }
  const rawCompiler =
    obj.canonical_compiler && typeof obj.canonical_compiler === "object" &&
    !Array.isArray(obj.canonical_compiler)
      ? obj.canonical_compiler as Record<string, unknown>
      : undefined;
  let canonicalCompiler: MetaClawSkillDef["canonical_compiler"];
  if (executionInterface) {
    const allowedDomains = new Set(["near_field", "far_field"]);
    const compilerKeys = new Set([
      "schema_version",
      "compiler_id",
      "solver",
      "projection_profile",
      "output_domain",
      "compiler_manifest_sha256",
      "parameters",
    ]);
    if (
      !rawCompiler ||
      Object.keys(rawCompiler).length !== compilerKeys.size ||
      Object.keys(rawCompiler).some((field) => !compilerKeys.has(field)) ||
      rawCompiler.schema_version !== "metaclaw.canonical-skill-compiler/1.0" ||
      typeof rawCompiler.compiler_id !== "string" ||
      !/^[a-z][a-z0-9_]{0,127}$/.test(rawCompiler.compiler_id) ||
      rawCompiler.solver !== engine ||
      typeof rawCompiler.projection_profile !== "string" ||
      !/^[A-Za-z][A-Za-z0-9_.-]{0,127}$/.test(rawCompiler.projection_profile) ||
      !allowedDomains.has(String(rawCompiler.output_domain)) ||
      typeof rawCompiler.compiler_manifest_sha256 !== "string" ||
      !/^[0-9a-f]{64}$/.test(rawCompiler.compiler_manifest_sha256) ||
      !rawCompiler.parameters ||
      typeof rawCompiler.parameters !== "object" ||
      Array.isArray(rawCompiler.parameters)
    ) {
      return null;
    }
    const rawParameters = rawCompiler.parameters as Record<string, unknown>;
    const parameterEntries = Object.entries(rawParameters).sort(([left], [right]) =>
      left.localeCompare(right),
    );
    if (parameterEntries.length === 0 || parameterEntries.length > 24) return null;
    const parameters: Record<string, CanonicalCompilerParameterDefinition> = {};
    const parameterKeys = new Set(["type", "default", "minimum", "maximum", "canonical_unit"]);
    for (const [name, rawParameter] of parameterEntries) {
      if (
        !/^[a-z][a-z0-9_]{0,63}$/.test(name) ||
        !rawParameter ||
        typeof rawParameter !== "object" ||
        Array.isArray(rawParameter)
      ) {
        return null;
      }
      const parameter = rawParameter as Record<string, unknown>;
      if (
        Object.keys(parameter).length !== parameterKeys.size ||
        Object.keys(parameter).some((field) => !parameterKeys.has(field)) ||
        parameter.type !== "number" ||
        typeof parameter.default !== "number" ||
        !Number.isFinite(parameter.default) ||
        typeof parameter.minimum !== "number" ||
        !Number.isFinite(parameter.minimum) ||
        typeof parameter.maximum !== "number" ||
        !Number.isFinite(parameter.maximum) ||
        parameter.minimum > parameter.maximum ||
        parameter.default < parameter.minimum ||
        parameter.default > parameter.maximum ||
        typeof parameter.canonical_unit !== "string" ||
        !/^[A-Za-z0-9][A-Za-z0-9/^*._-]{0,31}$/.test(parameter.canonical_unit)
      ) {
        return null;
      }
      parameters[name] = {
        type: "number",
        default: parameter.default,
        minimum: parameter.minimum,
        maximum: parameter.maximum,
        canonical_unit: parameter.canonical_unit,
      };
    }
    const declaredNames = Object.keys(parameters).sort();
    const defaultNames = Object.keys(defaults).sort();
    if (
      declaredNames.length !== defaultNames.length ||
      declaredNames.some((name, index) => name !== defaultNames[index]) ||
      declaredNames.some(
        (name) =>
          typeof defaults[name] !== "number" ||
          !Number.isFinite(defaults[name]) ||
          defaults[name] !== parameters[name]?.default,
      )
    ) {
      return null;
    }
    canonicalCompiler = {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: rawCompiler.compiler_id,
      solver: engine,
      projection_profile: rawCompiler.projection_profile,
      output_domain: rawCompiler.output_domain as "near_field" | "far_field",
      compiler_manifest_sha256: rawCompiler.compiler_manifest_sha256,
      parameters,
    };
  } else if (rawCompiler || obj.execution_interface !== undefined) {
    return null;
  }

  const rawTmm =
    obj.tmm && typeof obj.tmm === "object" ? (obj.tmm as Record<string, unknown>) : {};
  const tmmConfigPath =
    typeof rawTmm.config_path === "string"
      ? rawTmm.config_path
      : typeof obj.config_path === "string"
      ? obj.config_path
      : undefined;

  return {
    catalog_schema_version: RUNTIME_SKILL_PROFILE_SCHEMA,
    key,
    label: typeof obj.label === "string" ? obj.label : key,
    engine,
    engines,
    execution_interface: executionInterface,
    canonical_compiler: canonicalCompiler,
    description: typeof obj.description === "string" ? obj.description : undefined,
    paper_file: typeof obj.paper_file === "string" ? obj.paper_file : undefined,
    hfss_pattern: typeof obj.hfss_pattern === "string" ? obj.hfss_pattern : undefined,
    hfss:
      obj.hfss && typeof obj.hfss === "object"
        ? (obj.hfss as HfssSkillProfile)
        : undefined,
    defaults,
    simulation:
      obj.simulation && typeof obj.simulation === "object"
        ? (obj.simulation as MetaClawSkillDef["simulation"])
        : undefined,
    tmm:
      engine === "tmm" && tmmConfigPath
        ? {
            config_path: tmmConfigPath,
          }
        : undefined,
    implemented: obj.implemented,
    ui_enabled: obj.ui_enabled,
    status: status || undefined,
    maturity: maturity || undefined,
    verification_scope:
      typeof obj.verification_scope === "string" ? obj.verification_scope.trim() : undefined,
    notes: typeof obj.notes === "string" ? obj.notes : undefined,
    output_contract:
      obj.output_contract && typeof obj.output_contract === "object" && !Array.isArray(obj.output_contract)
        ? (obj.output_contract as Record<string, unknown>)
        : undefined,
    observable_contract:
      obj.observable_contract &&
      typeof obj.observable_contract === "object" &&
      !Array.isArray(obj.observable_contract)
        ? (obj.observable_contract as Record<string, unknown>)
        : undefined,
    immutable_defaults: Array.isArray(obj.immutable_defaults)
      ? obj.immutable_defaults.filter(
          (value): value is string => typeof value === "string" && value.trim().length > 0,
        )
      : undefined,
    artifact_bindings: artifactBindings,
  };
}

export async function loadSkillsFromDisk(skillsDir: string): Promise<MetaClawSkillDef[]> {
  let entries: string[];
  try {
    entries = await fs.readdir(skillsDir);
  } catch {
    return [];
  }

  const yamlFiles = entries.filter((fileName) => fileName.endsWith(".yaml")).sort();
  const skills: MetaClawSkillDef[] = [];

  for (const filename of yamlFiles) {
    const filePath = path.join(skillsDir, filename);
    try {
      const raw = await readYaml(filePath, { maxBytes: 1024 * 1024 });
      const skill = parseSkillRecord(raw, filename);
      if (skill) skills.push(skill);
    } catch (err) {
      console.error(`[metaclaw] Warning: could not parse skill file ${filename}: ${String(err)}`);
    }
  }

  return skills;
}

/**
 * Only HFSS skills feed parameters into the Flask modeler. TMM skills carry a
 * different configuration model, so they intentionally return an empty map.
 */
export function isHfssSkill(skill: MetaClawSkillDef): boolean {
  return (
    (skill.engine ?? "hfss") === "hfss" &&
    skill.execution_interface !== "canonical_control_plane"
  );
}

export function isTmmSkill(skill: MetaClawSkillDef): boolean {
  return skill.engine === "tmm";
}

export function isWitwinSkill(skill: MetaClawSkillDef): boolean {
  return skill.engine === "witwin";
}

export function isOpenEmsSkill(skill: MetaClawSkillDef): boolean {
  return skill.engine === "openems";
}

export function isSionnaSkill(skill: MetaClawSkillDef): boolean {
  return skill.engine === "sionna";
}

export function isLlmHfssSkill(skill: MetaClawSkillDef): boolean {
  return skill.engine === "llm_hfss";
}

/** Engines whose simulations route through the Flask backend (3-step pipeline). */
export function isFlaskBackedSkill(skill: MetaClawSkillDef): boolean {
  if (skill.execution_interface === "canonical_control_plane") return false;
  return isFlaskBackedSimulationEngine(skill.engine ?? "hfss");
}

export function getSkillDefaults(skill: MetaClawSkillDef): Record<string, string> {
  if (isTmmSkill(skill) || skill.execution_interface === "canonical_control_plane") {
    return {};
  }

  const result: Record<string, string> = {
    pattern_type: skill.key,
  };

  const writeIfPresent = (key: string): void => {
    const value = skill.defaults[key];
    if (value == null) return;
    result[key] = String(value);
  };

  writeIfPresent("cell_width");
  writeIfPresent("cell_height");
  writeIfPresent("substrate_er");
  writeIfPresent("substrate_thickness");
  writeIfPresent("frequency_ghz");
  writeIfPresent("substrate_material");
  writeIfPresent("metal_material");

  return result;
}
