/**
 * Authoritative TypeScript taxonomy for every registered simulation backend.
 *
 * An engine identifier is not necessarily a native solver. The discriminants
 * below keep transport, project capability, canonical availability, and
 * scientific-acceptance policy separate so adding a backend cannot silently
 * inherit the behavior of another list.
 */

export type SimulationBackendKind =
  | "legacy_native_alias"
  | "reduced_order_solver"
  | "analytical_estimator"
  | "native_field_solver"
  | "native_project_preparer"
  | "native_scene_preparer"
  | "prompt_generator"
  | "native_project_adapter"
  | "existing_project_adapter"
  | "circuit_synthesis_vendor_tool";

export type SimulationDispatchOwner =
  | "flask_registry"
  | "node_tmm_orchestrator";

export type FlaskSimulationProtocol =
  | "none"
  | "atomic_action"
  | "prompt_action"
  | "structured_job";

export type CanonicalAdapterAvailability =
  | "none"
  | "source_generation_only";

export type ScientificAcceptanceMode =
  | "disabled"
  | "reduced_order_convergence"
  | "solver_bound_contract";

export type CurrentBackendCapability =
  | "blocked"
  | "reduced_order_scientific"
  | "analytical_evidence_only"
  | "preparation_only"
  | "prompt_only"
  | "native_evidence_only"
  | "design_entry_only";

type BackendDescriptor<
  Kind extends SimulationBackendKind,
  NativeProjectSolver extends boolean,
  CanonicalAdapter extends CanonicalAdapterAvailability,
  DispatchOwner extends SimulationDispatchOwner,
  FlaskProtocol extends FlaskSimulationProtocol,
  ScientificAcceptance extends ScientificAcceptanceMode,
  CurrentCapability extends CurrentBackendCapability,
> = Readonly<{
  kind: Kind;
  nativeProjectSolver: NativeProjectSolver;
  canonicalAdapter: CanonicalAdapter;
  /** Owner for a non-canonical registered skill; canonical skills use the separate adapter. */
  dispatchOwner: DispatchOwner;
  flaskProtocol: FlaskProtocol;
  scientificAcceptance: ScientificAcceptance;
  currentCapability: CurrentCapability;
}>;

export type SimulationBackendDescriptor =
  | BackendDescriptor<
      "native_field_solver", false, "none", "flask_registry",
      "structured_job", "disabled", "native_evidence_only"
    >
  | BackendDescriptor<
      "legacy_native_alias", true, "source_generation_only", "flask_registry",
      "atomic_action", "disabled", "blocked"
    >
  | BackendDescriptor<
      "reduced_order_solver", false, "none", "node_tmm_orchestrator",
      "none", "reduced_order_convergence", "reduced_order_scientific"
    >
  | BackendDescriptor<
      "analytical_estimator", false, "none", "flask_registry",
      "atomic_action", "disabled", "analytical_evidence_only"
    >
  | BackendDescriptor<
      "native_project_preparer", true, "none", "flask_registry",
      "atomic_action", "solver_bound_contract", "preparation_only"
    >
  | BackendDescriptor<
      "native_scene_preparer", false, "none", "flask_registry",
      "atomic_action", "solver_bound_contract", "preparation_only"
    >
  | BackendDescriptor<
      "prompt_generator", false, "none", "flask_registry",
      "prompt_action", "disabled", "prompt_only"
    >
  | BackendDescriptor<
      "native_project_adapter", true, CanonicalAdapterAvailability, "flask_registry",
      "structured_job", "solver_bound_contract", "native_evidence_only"
    >
  | BackendDescriptor<
      "existing_project_adapter", true, "none", "flask_registry",
      "structured_job", "solver_bound_contract", "native_evidence_only"
    >
  /**
   * A vendor circuit-synthesis tool with no headless execution route on the
   * installed release: design-entry preparation only, solve fails closed.
   */
  | BackendDescriptor<
      "circuit_synthesis_vendor_tool", false, "none", "flask_registry",
      "atomic_action", "disabled", "design_entry_only"
    >;

function defineBackendCatalog<
  const Catalog extends Record<string, SimulationBackendDescriptor>,
>(catalog: Catalog): Readonly<{ [Engine in keyof Catalog]: Readonly<Catalog[Engine]> }> {
  for (const descriptor of Object.values(catalog)) Object.freeze(descriptor);
  return Object.freeze(catalog);
}

export const SIMULATION_BACKEND_CATALOG = defineBackendCatalog({
  hfss: {
    kind: "legacy_native_alias",
    nativeProjectSolver: true,
    canonicalAdapter: "source_generation_only",
    dispatchOwner: "flask_registry",
    flaskProtocol: "atomic_action",
    scientificAcceptance: "disabled",
    currentCapability: "blocked",
  },
  tmm: {
    kind: "reduced_order_solver",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "node_tmm_orchestrator",
    flaskProtocol: "none",
    scientificAcceptance: "reduced_order_convergence",
    currentCapability: "reduced_order_scientific",
  },
  witwin: {
    kind: "analytical_estimator",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "atomic_action",
    scientificAcceptance: "disabled",
    currentCapability: "analytical_evidence_only",
  },
  openems: {
    kind: "native_project_preparer",
    nativeProjectSolver: true,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "atomic_action",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "preparation_only",
  },
  sionna: {
    kind: "native_scene_preparer",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "atomic_action",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "preparation_only",
  },
  llm_hfss: {
    kind: "prompt_generator",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "prompt_action",
    scientificAcceptance: "disabled",
    currentCapability: "prompt_only",
  },
  hfss_simir: {
    kind: "native_project_adapter",
    nativeProjectSolver: true,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "structured_job",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "native_evidence_only",
  },
  comsol: {
    kind: "native_project_adapter",
    nativeProjectSolver: true,
    canonicalAdapter: "source_generation_only",
    dispatchOwner: "flask_registry",
    flaskProtocol: "structured_job",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "native_evidence_only",
  },
  remcom_wireless_insite: {
    kind: "existing_project_adapter",
    nativeProjectSolver: true,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "structured_job",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "native_evidence_only",
  },
  remcom_xfdtd: {
    kind: "native_project_adapter",
    nativeProjectSolver: true,
    canonicalAdapter: "source_generation_only",
    dispatchOwner: "flask_registry",
    flaskProtocol: "structured_job",
    scientificAcceptance: "solver_bound_contract",
    currentCapability: "native_evidence_only",
  },
  // Ansys Nuhertz FilterSolutions 2024 R2: no headless API on the installed
  // release (FilterSolutionsAPI.dll first ships with AEDT 2025 R1; no COM
  // server; no CLI). Design-entry preparation only; solve fails closed.
  nuhertz_filtersolutions: {
    kind: "circuit_synthesis_vendor_tool",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "atomic_action",
    scientificAcceptance: "disabled",
    currentCapability: "design_entry_only",
  },
  harp_v1: {
    kind: "native_field_solver",
    nativeProjectSolver: false,
    canonicalAdapter: "none",
    dispatchOwner: "flask_registry",
    flaskProtocol: "structured_job",
    scientificAcceptance: "disabled",
    currentCapability: "native_evidence_only",
  },
});

export type SimulationEngine = keyof typeof SIMULATION_BACKEND_CATALOG;

type EnginesMatching<
  Field extends keyof SimulationBackendDescriptor,
  Value,
> = {
  [Engine in SimulationEngine]: (typeof SIMULATION_BACKEND_CATALOG)[Engine][Field] extends Value
    ? Engine
    : never;
}[SimulationEngine];

export type FlaskBackedSimulationEngine = EnginesMatching<
  "dispatchOwner",
  "flask_registry"
>;
export type StructuredSimulationEngine = EnginesMatching<
  "flaskProtocol",
  "structured_job"
>;
export type CanonicalSimulationEngine = EnginesMatching<
  "canonicalAdapter",
  "source_generation_only"
>;

export const SIMULATION_ENGINE_IDS = Object.freeze(
  Object.keys(SIMULATION_BACKEND_CATALOG) as SimulationEngine[],
) as readonly SimulationEngine[];

export const FLASK_BACKED_ENGINE_IDS = Object.freeze(
  SIMULATION_ENGINE_IDS.filter(
    (engine): engine is FlaskBackedSimulationEngine =>
      SIMULATION_BACKEND_CATALOG[engine].dispatchOwner === "flask_registry",
  ),
) as readonly FlaskBackedSimulationEngine[];

export const STRUCTURED_SIMULATION_ENGINE_IDS = Object.freeze(
  SIMULATION_ENGINE_IDS.filter(
    (engine): engine is StructuredSimulationEngine =>
      SIMULATION_BACKEND_CATALOG[engine].flaskProtocol === "structured_job",
  ),
) as readonly StructuredSimulationEngine[];

export const CANONICAL_SIMULATION_ENGINE_IDS = Object.freeze(
  SIMULATION_ENGINE_IDS.filter(
    (engine): engine is CanonicalSimulationEngine =>
      SIMULATION_BACKEND_CATALOG[engine].canonicalAdapter === "source_generation_only",
  ),
) as readonly CanonicalSimulationEngine[];

const SIMULATION_ENGINE_SET: ReadonlySet<string> = new Set(SIMULATION_ENGINE_IDS);
export const FLASK_BACKED_ENGINE_SET: ReadonlySet<SimulationEngine> = new Set(
  FLASK_BACKED_ENGINE_IDS,
);
export const STRUCTURED_SIMULATION_ENGINE_SET: ReadonlySet<SimulationEngine> = new Set(
  STRUCTURED_SIMULATION_ENGINE_IDS,
);
export const CANONICAL_SIMULATION_ENGINE_SET: ReadonlySet<SimulationEngine> = new Set(
  CANONICAL_SIMULATION_ENGINE_IDS,
);

export function isSimulationEngine(value: unknown): value is SimulationEngine {
  return typeof value === "string" && SIMULATION_ENGINE_SET.has(value);
}

export function isFlaskBackedSimulationEngine(
  engine: SimulationEngine,
): engine is FlaskBackedSimulationEngine {
  return FLASK_BACKED_ENGINE_SET.has(engine);
}

export function isStructuredSimulationEngine(
  engine: SimulationEngine,
): engine is StructuredSimulationEngine {
  return STRUCTURED_SIMULATION_ENGINE_SET.has(engine);
}

export function hasCanonicalSimulationAdapter(
  engine: SimulationEngine,
): engine is CanonicalSimulationEngine {
  return CANONICAL_SIMULATION_ENGINE_SET.has(engine);
}
