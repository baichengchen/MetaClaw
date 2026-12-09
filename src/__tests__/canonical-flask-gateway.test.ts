import { CANONICAL_MODEL_BINDING } from "../agents/ir/canonical/contract.js";
import { CANONICAL_DATA_BINDING, canonicalDataSha256 } from "../utils/canonical-yaml.js";
import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { FlaskCanonicalSolverGateway } from "../metaclaw/canonical-flask-gateway.js";
import type { MetaClawFlaskBridge } from "../metaclaw/flask-bridge.js";
import type { MetaClawSkillDef } from "../metaclaw/skill-loader.js";

const workflowId = `wf_${"1".repeat(32)}`;
const instruction = "simulate the registered near-field case";
const binding = {
  schema_version: "metaclaw.canonical-skill-compiler/1.0" as const,
  compiler_id: "hfss_canonical_nearfield_v1",
  solver: "hfss" as const,
  projection_profile: "hfss_v242_canonical_source_v1",
  output_domain: "near_field" as const,
  compiler_manifest_sha256: "a".repeat(64),
};
const skill: MetaClawSkillDef = {
  key: "hfss_canonical_nearfield",
  label: "HFSS canonical near field",
  engine: "hfss",
  execution_interface: "canonical_control_plane",
  canonical_compiler: binding,
  defaults: {},
};

function response(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    schema_version: "metaclaw.canonical-control-plane/2.0",
    binding_format: CANONICAL_DATA_BINDING, data_format: "yaml/1", model_binding_format: CANONICAL_MODEL_BINDING,
    operation: "construct_skill",
    success: true,
    workflow_id: workflowId,
    task_id: "construct",
    skill_key: skill.key,
    compiler_id: binding.compiler_id,
    compiler_manifest_sha256: binding.compiler_manifest_sha256,
    solver: binding.solver,
    projection_profile: binding.projection_profile,
    instruction_sha256: createHash("sha256").update(instruction, "utf8").digest("hex"),
    launch_attempted: false,
    model: { schema: { name: "metaclaw.canonical_simulation", version: "1.0" } },
    ...overrides,
  };
}

function gateway(payload: Record<string, unknown>): FlaskCanonicalSolverGateway {
  return new FlaskCanonicalSolverGateway({
    canonicalRequest: vi.fn(async () => payload),
  } as unknown as MetaClawFlaskBridge);
}

describe("FlaskCanonicalSolverGateway registered compiler binding", () => {
  it("accepts only a response bound to the exact compiler request", async () => {
    const model = await gateway(response()).constructRegisteredSkill({
      workflowId,
      taskId: "construct",
      skill,
      params: {},
      userInstruction: instruction,
    });
    expect(model.schema).toEqual({ name: "metaclaw.canonical_simulation", version: "1.0" });
  });

  it.each([
    ["compiler_manifest_sha256", "b".repeat(64)],
    ["solver", "comsol"],
    ["projection_profile", "forged_profile"],
    ["instruction_sha256", "0".repeat(64)],
    ["launch_attempted", true],
  ])("rejects forged %s", async (field, value) => {
    await expect(gateway(response({ [field]: value })).constructRegisteredSkill({
      workflowId,
      taskId: "construct",
      skill,
      params: {},
      userInstruction: instruction,
    })).rejects.toThrow(/not bound/);
  });

  it("rejects a legacy skill before contacting the gateway", async () => {
    const legacy: MetaClawSkillDef = { ...skill, execution_interface: undefined, canonical_compiler: undefined };
    await expect(gateway(response()).constructRegisteredSkill({
      workflowId,
      taskId: "construct",
      skill: legacy,
      params: {},
      userInstruction: instruction,
    })).rejects.toThrow(/not bound to a canonical compiler/);
  });
});


describe("canonical v2 capability identity", () => {
  it("accepts bound capability data and rejects mutation, wrong solver and old format", async () => {
    const capabilities = { schemaVersion: "1.0", solver: "hfss" };
    const payload = response({ operation: "capabilities", capabilities, capability_profile_sha256: canonicalDataSha256(capabilities, "canonical-gateway") });
    await expect(gateway(payload).capabilitiesFor("hfss")).resolves.toEqual(capabilities);
    for (const changed of [{ capabilities: { ...capabilities, enabled: true } }, { solver: "comsol" }, { binding_format: "legacy-jcs-v1" }]) {
      await expect(gateway({ ...payload, ...changed }).capabilitiesFor("hfss")).rejects.toThrow(/invalid identity/);
    }
  });
});
