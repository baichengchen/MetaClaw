import { loads } from "../utils/yaml-codec.mjs";
import { CANONICAL_DATA_BINDING } from "../utils/canonical-yaml.js";
import { CANONICAL_MODEL_BINDING } from "../agents/ir/canonical/contract.js";
import type { LocalHfCanonicalCompilerEvidence } from "./local-hf-planner-conformance.js";

export const SOURCE_CERTIFICATION_SCHEMA = "metaclaw.canonical-skill-source-certification/2.0" as const;
const SOURCE_EVIDENCE_SCOPE = "canonical_construct_and_solver_project_source_no_launch";
const REQUIRED_SOURCE_BINDINGS = new Set([
  "hfss_canonical_nearfield", "hfss_canonical_farfield", "comsol_canonical_nearfield",
  "remcom_xfdtd_canonical_nearfield", "remcom_xfdtd_canonical_farfield",
]);
function asObject(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be a mapping.`);
  return value as Record<string, unknown>;
}
/** Accept only actual verified v2 source evidence, never an original certificate relabeled as fresh. */
export function parseCanonicalSourceEvidence(stdout: string): Record<string, LocalHfCanonicalCompilerEvidence> {
  if (Buffer.byteLength(stdout, "utf8") > 1_048_576) throw new Error("Canonical source evidence exceeds its byte limit.");
  let parsed: Record<string, unknown>;
  try {
    parsed = asObject(loads(stdout.trim()), "verified construction compiler evidence");
  } catch (error) {
    throw new Error(
      `Canonical compiler/source evidence verifier emitted invalid bounded data: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
  }
  const topLevelKeys = new Set([
    "schema_version",
    "data_format", "binding_format", "model_binding_format", "compiler_binding_format", "artifact_retention_mode",
    "report_core_sha256",
    "report_file_sha256",
    "evidence_scope",
    "deterministic",
    "two_root_stable",
    "current_projector_source_regenerated",
    "launch_attempted",
    "bindings",
    "status",
  ]);
  if (
    Object.keys(parsed).length !== topLevelKeys.size ||
    Object.keys(parsed).some((key) => !topLevelKeys.has(key)) ||
    parsed.schema_version !== SOURCE_CERTIFICATION_SCHEMA ||
    parsed.data_format !== "yaml/1" || parsed.binding_format !== CANONICAL_DATA_BINDING ||
    parsed.model_binding_format !== CANONICAL_MODEL_BINDING || parsed.compiler_binding_format !== CANONICAL_DATA_BINDING ||
    !["normalized_inventory_only", "two_root_text_artifacts"].includes(String(parsed.artifact_retention_mode)) ||
    parsed.status !== "verified_bindings" ||
    parsed.evidence_scope !== SOURCE_EVIDENCE_SCOPE ||
    parsed.deterministic !== true ||
    parsed.two_root_stable !== true ||
    parsed.current_projector_source_regenerated !== true ||
    parsed.launch_attempted !== false
  ) {
    throw new Error("Canonical compiler/source evidence has an invalid verification contract.");
  }
  for (const field of ["report_core_sha256", "report_file_sha256"] as const) {
    if (typeof parsed[field] !== "string" || !/^[0-9a-f]{64}$/u.test(parsed[field])) {
      throw new Error(`Canonical compiler/source evidence ${field} is invalid.`);
    }
  }
  const bindings = asObject(parsed.bindings, "verified construction compiler evidence bindings");
  const bindingKeys = new Set(Object.keys(bindings));
  if (
    bindingKeys.size !== REQUIRED_SOURCE_BINDINGS.size ||
    [...REQUIRED_SOURCE_BINDINGS].some((key) => !bindingKeys.has(key))
  ) {
    throw new Error("Canonical compiler/source evidence does not contain the exact source-capable skill set.");
  }
  const result: Record<string, LocalHfCanonicalCompilerEvidence> = {};
  for (const [skill, rawEvidence] of Object.entries(bindings)) {
    if (!/^[a-z][a-z0-9_]{0,127}$/u.test(skill)) {
      throw new Error("Construction compiler evidence contains an invalid skill id.");
    }
    const evidence = asObject(rawEvidence, `construction compiler evidence for ${skill}`);
    const allowed = new Set([
      "solver",
      "certificate_schema", "model_binding_format", "compiler_binding_format",
      "projection_profile",
      "evidence_scope",
      "compiler_manifest_sha256",
      "canonical_model_sha256",
      "projector_source_test_sha256",
    ]);
    if (Object.keys(evidence).some((key) => !allowed.has(key)) || Object.keys(evidence).length !== allowed.size) {
      throw new Error(`Construction compiler evidence for ${skill} has an invalid shape.`);
    }
    if (!new Set(["hfss", "comsol", "remcom_xfdtd"]).has(String(evidence.solver))) {
      throw new Error(`Construction compiler evidence for ${skill} has an invalid solver.`);
    }
    const sha = (field: string): string => {
      const value = evidence[field];
      if (typeof value !== "string" || !/^[0-9a-f]{64}$/.test(value)) {
        throw new Error(`Construction compiler evidence for ${skill}.${field} is invalid.`);
      }
      return value;
    };
    if (typeof evidence.projection_profile !== "string" || !evidence.projection_profile.trim()) {
      throw new Error(`Construction compiler evidence for ${skill} has no projection profile.`);
    }
    if (evidence.certificate_schema !== SOURCE_CERTIFICATION_SCHEMA || evidence.model_binding_format !== CANONICAL_MODEL_BINDING || evidence.compiler_binding_format !== CANONICAL_DATA_BINDING) throw new Error(`Construction compiler evidence for ${skill} has an invalid binding version.`);
    if (evidence.evidence_scope !== SOURCE_EVIDENCE_SCOPE) {
      throw new Error(`Construction compiler evidence for ${skill} has an invalid evidence scope.`);
    }
    result[skill] = {
      certificateSchema: SOURCE_CERTIFICATION_SCHEMA, modelBindingFormat: CANONICAL_MODEL_BINDING, compilerBindingFormat: CANONICAL_DATA_BINDING,
      solver: evidence.solver as LocalHfCanonicalCompilerEvidence["solver"],
      projectionProfile: evidence.projection_profile.trim(),
      compilerManifestSha256: sha("compiler_manifest_sha256"),
      canonicalModelSha256: sha("canonical_model_sha256"),
      projectorSourceTestSha256: sha("projector_source_test_sha256"),
    };
  }
  return result;
}
