import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { loads } from "../utils/yaml-codec.mjs";
import {
  CANONICAL_SIMULATION_ENGINE_IDS,
  CANONICAL_SIMULATION_ENGINE_SET,
  FLASK_BACKED_ENGINE_IDS,
  FLASK_BACKED_ENGINE_SET,
  SIMULATION_BACKEND_CATALOG,
  SIMULATION_ENGINE_IDS,
  STRUCTURED_SIMULATION_ENGINE_IDS,
  STRUCTURED_SIMULATION_ENGINE_SET,
  hasCanonicalSimulationAdapter,
  isFlaskBackedSimulationEngine,
  isSimulationEngine,
  isStructuredSimulationEngine,
} from "../metaclaw/simulation-backend-catalog.js";
import {
  isFlaskBackedSkill,
  type MetaClawSkillDef,
  type SimulationEngine,
} from "../metaclaw/skill-loader.js";

function skill(engine: SimulationEngine): MetaClawSkillDef {
  return { key: `${engine}_test`, label: engine, engine, defaults: {} };
}

describe("simulation backend catalog", () => {
  it("is the immutable, exhaustive source of all registered engine identifiers", () => {
    const compatibleReExport: readonly SimulationEngine[] = SIMULATION_ENGINE_IDS;
    expect(compatibleReExport).toEqual([
      "hfss",
      "tmm",
      "witwin",
      "openems",
      "sionna",
      "llm_hfss",
      "hfss_simir",
      "comsol",
      "remcom_wireless_insite",
      "remcom_xfdtd",
      "nuhertz_filtersolutions",
      "harp_v1",
    ]);
    expect(Object.isFrozen(SIMULATION_BACKEND_CATALOG)).toBe(true);
    expect(
      Object.values(SIMULATION_BACKEND_CATALOG).every((descriptor) =>
        Object.isFrozen(descriptor),
      ),
    ).toBe(true);
    expect(isSimulationEngine("comsol")).toBe(true);
    expect(isSimulationEngine("unknown")).toBe(false);
  });

  it("matches the Python and repository-validation engine vocabulary", () => {
    const registry = loads(
      fs.readFileSync(path.join(process.cwd(), "python", "simulation", "engine_ids.yaml"), "utf8"),
    ) as { schema: string; engines: string[] };
    expect(registry.schema).toBe("metaclaw.simulation-engine-ids/1.0");
    expect(registry.engines).toEqual(SIMULATION_ENGINE_IDS);
  });

  it("derives dispatch and canonical subsets without duplicate lists", () => {
    expect(FLASK_BACKED_ENGINE_IDS).toEqual(SIMULATION_ENGINE_IDS.filter((engine) => engine !== "tmm"));
    expect(STRUCTURED_SIMULATION_ENGINE_IDS).toEqual([
      "hfss_simir",
      "comsol",
      "remcom_wireless_insite",
      "remcom_xfdtd",
      "harp_v1",
    ]);
    expect(CANONICAL_SIMULATION_ENGINE_IDS).toEqual([
      "hfss",
      "comsol",
      "remcom_xfdtd",
    ]);
    for (const engine of SIMULATION_ENGINE_IDS) {
      expect(isFlaskBackedSimulationEngine(engine)).toBe(engine !== "tmm");
      expect(isStructuredSimulationEngine(engine)).toBe(
        STRUCTURED_SIMULATION_ENGINE_SET.has(engine),
      );
      expect(hasCanonicalSimulationAdapter(engine)).toBe(
        CANONICAL_SIMULATION_ENGINE_SET.has(engine),
      );
      expect(FLASK_BACKED_ENGINE_SET.has(engine)).toBe(engine !== "tmm");
    }
  });

  it("keeps backend class, project capability, and scientific policy explicit", () => {
    expect(SIMULATION_BACKEND_CATALOG.harp_v1).toEqual({
      kind: "native_field_solver", nativeProjectSolver: false,
      canonicalAdapter: "none", dispatchOwner: "flask_registry",
      flaskProtocol: "structured_job", scientificAcceptance: "disabled",
      currentCapability: "native_evidence_only",
    });
    expect(SIMULATION_BACKEND_CATALOG.tmm).toMatchObject({
      kind: "reduced_order_solver",
      nativeProjectSolver: false,
      dispatchOwner: "node_tmm_orchestrator",
      scientificAcceptance: "reduced_order_convergence",
      currentCapability: "reduced_order_scientific",
    });
    expect(SIMULATION_BACKEND_CATALOG.witwin).toMatchObject({
      kind: "analytical_estimator",
      scientificAcceptance: "disabled",
      currentCapability: "analytical_evidence_only",
    });
    expect(SIMULATION_BACKEND_CATALOG.llm_hfss).toMatchObject({
      kind: "prompt_generator",
      flaskProtocol: "prompt_action",
      currentCapability: "prompt_only",
    });
    expect(SIMULATION_BACKEND_CATALOG.sionna).toMatchObject({
      kind: "native_scene_preparer",
      nativeProjectSolver: false,
      currentCapability: "preparation_only",
    });
    expect(SIMULATION_BACKEND_CATALOG.nuhertz_filtersolutions).toMatchObject({
      kind: "circuit_synthesis_vendor_tool",
      nativeProjectSolver: false,
      canonicalAdapter: "none",
      flaskProtocol: "atomic_action",
      scientificAcceptance: "disabled",
      currentCapability: "design_entry_only",
    });
    for (const engine of CANONICAL_SIMULATION_ENGINE_IDS) {
      expect(SIMULATION_BACKEND_CATALOG[engine]).toMatchObject({
        nativeProjectSolver: true,
        canonicalAdapter: "source_generation_only",
      });
    }
  });

  it("derives skill transport while canonical skills bypass the Flask registry", () => {
    for (const engine of SIMULATION_ENGINE_IDS) {
      expect(isFlaskBackedSkill(skill(engine))).toBe(engine !== "tmm");
    }
    expect(
      isFlaskBackedSkill({
        ...skill("hfss"),
        execution_interface: "canonical_control_plane",
      }),
    ).toBe(false);
  });
});
