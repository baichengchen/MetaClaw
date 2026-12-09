import { describe, expect, it } from "vitest";
import { modelAuthoredFabricationBlock } from "../metaclaw/engine.js";

describe("model-authored fabrication authorization", () => {
  it("blocks fabrication inferred without explicit user intent", () => {
    expect(modelAuthoredFabricationBlock(
      [{ action: "fabricate", params: {} }],
      "make the design better",
    )).toMatch(/requires explicit fabrication/i);
  });

  it("allows an STL export the user explicitly requested", () => {
    expect(modelAuthoredFabricationBlock(
      [{ action: "fabricate", params: {} }],
      "Export an STL for this reviewed design",
    )).toBeUndefined();
  });

  it("does not turn export intent into printer authorization", () => {
    expect(modelAuthoredFabricationBlock(
      [{ action: "fabricate", params: { print: "true", printer_name: "lab" } }],
      "Export an STL for this design",
    )).toMatch(/physical print submission requires explicit/i);
  });

  it("allows print submission only when the user explicitly says print", () => {
    expect(modelAuthoredFabricationBlock(
      [{ action: "fabricate", params: { print: "true", printer_name: "lab" } }],
      "3D-print this design on the lab printer",
    )).toBeUndefined();
  });

  it("does not affect non-fabrication tasks", () => {
    expect(modelAuthoredFabricationBlock(
      [{ action: "simulate", params: {} }],
      "simulate the near field",
    )).toBeUndefined();
  });
});
