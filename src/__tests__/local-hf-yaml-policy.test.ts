import { describe, expect, it } from "vitest";
import { loads } from "../utils/yaml-codec.mjs";
import { localHfPlannerBindingYaml, LOCAL_HF_PLANNER_BINDING_FORMAT, LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION } from "../metaclaw/local-hf-planner-policy.js";

describe("new application planner YAML binding representation", () => {
  it("uses an explicit new identity domain and stable sorted readable fields", () => {
    const first = localHfPlannerBindingYaml({ model_kind: "full_model", files: { "b.safetensors": "b", "a.safetensors": "a" } }, "checkpoint_content");
    const second = localHfPlannerBindingYaml({ files: { "a.safetensors": "a", "b.safetensors": "b" }, model_kind: "full_model" }, "checkpoint_content");
    expect(first).toBe(second);
    expect(first).toMatch(/^kind: checkpoint_content\nschema: metaclaw.local-hf-planner-binding\/2\nvalue:\n/);
    expect(loads(first)).toEqual({ schema: LOCAL_HF_PLANNER_BINDING_FORMAT, kind: "checkpoint_content", value: { model_kind: "full_model", files: { "a.safetensors": "a", "b.safetensors": "b" } } });
    expect(LOCAL_HF_PLANNER_EVALUATION_SCHEMA_VERSION).toBe("metaclaw.local-hf-planner-evaluation/2.0");
  });

  it("preserves explicit domain separation and rejects unserializable data", () => {
    expect(localHfPlannerBindingYaml({}, "tool_registry")).not.toBe(localHfPlannerBindingYaml({}, "checkpoint_content"));
    expect(() => localHfPlannerBindingYaml({ x: undefined }, "tool_registry")).toThrow();
    expect(() => localHfPlannerBindingYaml({ x: Infinity }, "tool_registry")).toThrow();
  });
});
