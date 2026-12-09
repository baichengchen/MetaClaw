import { describe, expect, it, vi } from "vitest";
import { readFileSync } from "node:fs";
import { loads as parseYaml } from "../utils/yaml-codec.mjs";
import {
  CANONICAL_UNITS,
  canonicalSimulationModelJson,
  canonicalSimulationModelSha256,
  canonicalizeSimulationModel,
  negotiateCanonicalCapabilities,
  topologicallyOrderGeometry,
  validateCanonicalSolverCapabilities,
  validateCanonicalSimulationModel,
  type CanonicalSimulationModel,
  type CanonicalSolverCapabilities,
} from "../agents/ir/canonical/contract.js";
import type {
  CanonicalTranslationSubAgent,
  StandardGeometry,
  TranslationArtifact,
} from "../agents/translation/base.js";
import { TranslationRegistry } from "../agents/translation/registry.js";

function comprehensiveModel(): CanonicalSimulationModel {
  return {
    schema: { name: "metaclaw.canonical_simulation", version: "1.0" },
    id: "ProjectOne",
    units: { ...CANONICAL_UNITS },
    coordinateSystem: "right_handed_z_up",
    parameters: [
      { id: "Width", dimension: "length", value: 10, minimum: 1, maximum: 20 },
      { id: "Turn", dimension: "angle", value: 30 },
      { id: "Er", dimension: "dimensionless", value: 2.2 },
      { id: "Sigma", dimension: "conductivity", value: 5.8e7 },
      { id: "Rho", dimension: "density", value: 2200 },
      { id: "Fstart", dimension: "frequency", value: 55 },
      { id: "Fstop", dimension: "frequency", value: 65 },
      { id: "Duration", dimension: "time", value: 10 },
      { id: "Stretch", dimension: "dimensionless", value: 1.1 },
      { id: "FieldAmp", dimension: "electric_field", value: 1 },
      { id: "PortZ", dimension: "impedance", value: 50 },
      { id: "DriveW", dimension: "power", value: 0.001 },
    ],
    materials: [
      {
        id: "DielectricMat",
        name: "Reviewed anisotropic dielectric",
        kind: "dielectric",
        electromagnetic: {
          relativePermittivity: {
            representation: "tensor",
            value: [
              [{ parameterId: "Er" }, 0.05, 0],
              [0.05, 2.3, 0],
              [0, 0, 2.4],
            ],
            unit: "1",
          },
          relativePermeability: { representation: "scalar", value: 1, unit: "1" },
          conductivity: { representation: "scalar", value: { parameterId: "Sigma" }, unit: "S/m" },
          electricLossTangent: { representation: "scalar", value: 0.001, unit: "1" },
          magneticLossTangent: {
            representation: "tensor",
            value: [[0.0001, 0, 0], [0, 0.0001, 0], [0, 0, 0.0002]],
            unit: "1",
          },
          frequencyValidity: {
            minimum: { parameterId: "Fstart" },
            maximum: { parameterId: "Fstop" },
            unit: "GHz",
          },
        },
        density: { value: { parameterId: "Rho" }, unit: "kg/m^3" },
      },
      { id: "PecMat", name: "PEC", kind: "perfect_electric_conductor" },
    ],
    geometry: [
      {
        id: "BaseBox",
        kind: "primitive",
        definition: { primitive: "box", size: [{ parameterId: "Width" }, 8, 2], unit: "mm" },
        materialId: "DielectricMat",
        constructionOnly: true,
        transforms: [
          { kind: "translate", vector: [1, 2, 3], unit: "mm", basis: "project" },
          { kind: "rotate_axis_angle", axis: [0, 0, 1], angle: { parameterId: "Turn" }, unit: "deg", basis: "project", pivot: [1, 2, 3], pivotUnit: "mm" },
          { kind: "scale", factors: [2, 2, 2], basis: "project", pivot: [1, 2, 3], pivotUnit: "mm" },
        ],
      },
      {
        id: "Bore",
        kind: "primitive",
        definition: { primitive: "cylinder", radius: 1, height: 3, axis: "z", unit: "mm" },
        materialId: "PecMat",
        constructionOnly: true,
      },
      {
        id: "Ball",
        kind: "primitive",
        definition: { primitive: "sphere", radius: 2, unit: "mm" },
        materialId: "DielectricMat",
        constructionOnly: true,
        transforms: [
          { kind: "rotate_euler", angles: [10, 20, 30], convention: "intrinsic_xyz", unit: "deg", basis: "project", pivot: [0, 0, 0], pivotUnit: "mm" },
          { kind: "scale", factors: [{ parameterId: "Stretch" }, 1, -1], basis: "project", pivot: [0, 0, 0], pivotUnit: "mm" },
        ],
      },
      {
        id: "Taper",
        kind: "primitive",
        definition: { primitive: "cone", bottomRadius: 2, topRadius: 0, height: 4, axis: "y", unit: "mm" },
        materialId: "DielectricMat",
        constructionOnly: true,
      },
      {
        id: "PatchSheet",
        kind: "primitive",
        definition: { primitive: "sheet", size: [5, 4], unit: "mm" },
        materialId: "PecMat",
      },
      {
        id: "ReferencePlane",
        kind: "primitive",
        definition: { primitive: "plane" },
      },
      {
        id: "CutBody",
        kind: "boolean",
        operation: "subtract",
        operands: ["BaseBox", "Bore"],
        materialId: "DielectricMat",
        keepOperands: false,
        constructionOnly: true,
      },
      {
        id: "AddedBody",
        kind: "boolean",
        operation: "union",
        operands: ["CutBody", "Ball"],
        materialId: "DielectricMat",
        keepOperands: true,
        constructionOnly: true,
      },
      {
        id: "FinalBody",
        kind: "boolean",
        operation: "intersect",
        operands: ["AddedBody", "Taper"],
        materialId: "DielectricMat",
        keepOperands: false,
      },
    ],
    excitations: [
      {
        id: "IncidentWave",
        kind: "plane_wave",
        propagationDirection: [0, 0, -1],
        polarization: [1, 0, 0],
        amplitude: { value: { parameterId: "FieldAmp" }, unit: "V/m" },
        phase: { value: 0, unit: "deg" },
      },
      {
        id: "LumpedSource",
        kind: "lumped_port",
        sheetGeometryId: "PatchSheet",
        referenceImpedance: { value: { parameterId: "PortZ" }, unit: "ohm" },
        drivePower: { value: { parameterId: "DriveW" }, unit: "W" },
        phase: { value: 0, unit: "deg" },
        integrationLine: { start: [-1, 0, 0], end: [1, 0, 0], unit: "mm" },
      },
      {
        id: "WaveSource",
        kind: "wave_port",
        sheetGeometryId: "PatchSheet",
        referenceImpedance: { value: 50, unit: "ohm" },
        modeCount: 2,
        propagationDirection: [0, 0, 1],
      },
      {
        id: "FloquetSource",
        kind: "floquet_port",
        sheetGeometryId: "PatchSheet",
        referenceImpedance: { value: 50, unit: "ohm" },
        modes: ["TE", "TM"],
        propagationDirection: [0, 0, 1],
      },
    ],
    boundaries: [
      { id: "PecBoundary", kind: "pec", targetGeometryIds: ["PatchSheet"] },
      { id: "PmcBoundary", kind: "pmc", targetGeometryIds: ["ReferencePlane"] },
      { id: "RadiationBoundary", kind: "radiation", targetGeometryIds: ["ReferencePlane"] },
      { id: "PmlBoundary", kind: "pml", targetGeometryIds: ["FinalBody"], layers: 8 },
      {
        id: "PeriodicBoundary",
        kind: "periodic",
        primaryGeometryId: "PatchSheet",
        secondaryGeometryId: "ReferencePlane",
        phaseShift: { value: 0, unit: "deg" },
      },
      {
        id: "ImpedanceBoundary",
        kind: "impedance",
        targetGeometryIds: ["PatchSheet"],
        surfaceImpedance: { real: { parameterId: "PortZ" }, imaginary: 5, unit: "ohm" },
      },
    ],
    monitors: [
      {
        id: "NearFrequencyGrid",
        kind: "near_field",
        fields: ["E", "H"],
        components: ["x", "y", "z", "magnitude"],
        grid: { origin: [-5, -5, 1], spacing: [0.5, 0.5, 0.5], counts: [21, 21, 3], unit: "mm" },
        sampling: { domain: "frequency", frequencies: { kind: "list", values: [58, 60, 62], unit: "GHz" } },
        complexRepresentation: "real_imag",
      },
      {
        id: "NearTimeGrid",
        kind: "near_field",
        fields: ["E"],
        components: ["magnitude"],
        grid: { origin: [0, 0, 0], spacing: [1, 1, 1], counts: [3, 3, 3], unit: "mm" },
        sampling: { domain: "time", times: { kind: "linear", start: 0, stop: 10, points: 101, unit: "ns" } },
        complexRepresentation: "magnitude_phase",
      },
      {
        id: "FarPattern",
        kind: "far_field",
        theta: { kind: "linear", start: 0, stop: 180, points: 37, unit: "deg" },
        phi: { kind: "linear", start: 0, stop: 355, points: 72, unit: "deg" },
        frequencies: { kind: "single", value: 60, unit: "GHz" },
        polarization: "total",
        quantity: "realized_gain",
        normalization: "absolute",
      },
    ],
    studies: [
      {
        id: "FrequencyStudy",
        kind: "frequency_domain_em",
        geometryIds: ["FinalBody", "PatchSheet", "ReferencePlane"],
        excitationIds: ["WaveSource"],
        boundaryIds: ["PecBoundary", "PmcBoundary", "RadiationBoundary", "PmlBoundary", "PeriodicBoundary", "ImpedanceBoundary"],
        monitorIds: ["NearFrequencyGrid", "FarPattern"],
        frequencies: {
          kind: "linear",
          start: { parameterId: "Fstart" },
          stop: { parameterId: "Fstop" },
          points: 101,
          unit: "GHz",
        },
        mesh: {
          maxElementSize: { value: 0.2, unit: "mm" },
          cellsPerWavelength: 20,
          adaptivePasses: 4,
          convergenceDelta: 0.01,
        },
        outputs: ["s_parameters", "near_field_e", "near_field_h", "far_field", "surface_current", "field_profile"],
      },
      {
        id: "TransientStudy",
        kind: "time_domain_em",
        geometryIds: ["FinalBody", "PatchSheet"],
        excitationIds: ["IncidentWave"],
        boundaryIds: ["PecBoundary", "PmlBoundary"],
        monitorIds: ["NearTimeGrid"],
        duration: { value: { parameterId: "Duration" }, unit: "ns" },
        outputs: ["near_field_e"],
      },
      {
        id: "EigenStudy",
        kind: "eigenmode_em",
        geometryIds: ["FinalBody"],
        excitationIds: [],
        boundaryIds: [],
        monitorIds: [],
        outputs: ["field_profile"],
      },
    ],
  };
}

function fullCapabilities(): CanonicalSolverCapabilities {
  const certified = (label: string) => ({ status: "certified" as const, evidence: [`evidence/${label}.json#sha256=abc`] });
  return {
    profileVersion: "1.0",
    target: "hfss",
    canonicalSchemaVersions: ["1.0"],
    projectGeneration: "solver_script",
    lifecycle: {
      deterministicSource: certified("source"),
      nativeProjectMaterialization: certified("project"),
      physicsSetup: certified("physics"),
      solverInputGeneration: certified("input"),
      nativeLaunch: certified("launch"),
      outputParsing: {
        s_parameters: certified("sparams"),
        near_field_e: certified("near-e"),
        near_field_h: certified("near-h"),
        far_field: certified("far"),
        surface_current: certified("current"),
        field_profile: certified("profile"),
      },
      scientificValidation: certified("science"),
    },
    namedParameters: true,
    primitives: ["box", "cylinder", "sphere", "cone", "sheet", "plane"],
    booleans: ["union", "subtract", "intersect"],
    keepBooleanOperands: true,
    transforms: {
      ordered: true,
      projectBasis: true,
      arbitraryPivot: true,
      translate: true,
      rotateAxisAngle: true,
      eulerConventions: ["intrinsic_xyz"],
      uniformScale: true,
      nonUniformScale: true,
      negativeScale: true,
    },
    materials: {
      kinds: ["vacuum", "dielectric", "conductor", "perfect_electric_conductor"],
      relativePermittivity: "full_tensor",
      relativePermeability: "full_tensor",
      conductivity: "full_tensor",
      electricLossTangent: "full_tensor",
      magneticLossTangent: "full_tensor",
      density: true,
      frequencyValidity: true,
      perfectElectricConductor: true,
    },
    excitations: {
      kinds: ["plane_wave", "lumped_port", "wave_port", "floquet_port"],
      planeWaveAmplitudePhase: true,
      portReferenceImpedance: true,
      portDrivePower: true,
    },
    boundaries: {
      kinds: ["pec", "pmc", "radiation", "pml", "periodic", "impedance"],
      pmlLayers: true,
      periodicPhaseShift: true,
      complexImpedance: true,
    },
    monitors: {
      nearField: {
        enabled: true,
        fields: ["E", "H"],
        components: ["x", "y", "z", "magnitude"],
        frequencySampling: true,
        timeSampling: true,
        cartesianGrid: true,
        nativePlaneGrid: true,
        complexRepresentations: ["real_imag", "magnitude_phase"],
      },
      farField: {
        enabled: true,
        quantities: ["electric_field", "directivity", "gain", "realized_gain"],
        polarizations: ["total", "theta", "phi", "rhcp", "lhcp"],
        angularSampling: true,
        frequencySampling: true,
        normalizations: ["absolute", "normalized"],
      },
    },
    studies: ["frequency_domain_em", "time_domain_em", "eigenmode_em"],
    outputs: ["s_parameters", "near_field_e", "near_field_h", "far_field", "surface_current", "field_profile"],
    mesh: {
      maxElementSize: true,
      cellsPerWavelength: true,
      adaptivePasses: true,
      convergenceDelta: true,
    },
  };
}

function selectionCapabilities(): CanonicalSolverCapabilities {
  const capabilities = fullCapabilities();
  capabilities.selections = {
    versions: ["1.0"],
    entityKinds: ["face"],
    geometryOwners: true,
    computationalDomain: true,
    selectors: ["all_boundary_faces", "axis_extremum", "normal"],
    projectCoordinateFrame: true,
    expectedCardinality: true,
    topologyFingerprint: true,
  };
  return capabilities;
}

function selectionModel(): CanonicalSimulationModel {
  const model = comprehensiveModel();
  model.selections = [
    {
      id: "DomainFaces",
      version: "1.0",
      entityKind: "face",
      entityDimension: 2,
      scope: "computational_domain",
      selector: { kind: "all_boundary_faces" },
      expectedCardinality: 6,
    },
    {
      id: "DomainForward",
      version: "1.0",
      entityKind: "face",
      entityDimension: 2,
      scope: "computational_domain",
      selector: {
        kind: "normal",
        direction: [0, 0, 1],
        coordinateFrame: "project",
        angularTolerance: { value: 0.1, unit: "deg" },
      },
      expectedCardinality: 1,
    },
    {
      id: "BodyZMax",
      version: "1.0",
      entityKind: "face",
      entityDimension: 2,
      scope: "geometry",
      ownerGeometryIds: ["FinalBody"],
      selector: {
        kind: "axis_extremum",
        axis: "z",
        extremum: "maximum",
        coordinateFrame: "project",
        tolerance: { value: 0.001, unit: "mm" },
      },
      expectedCardinality: 1,
      topologyFingerprint: { algorithm: "sha256", digest: "a".repeat(64) },
    },
    {
      id: "BodyZMin",
      version: "1.0",
      entityKind: "face",
      entityDimension: 2,
      scope: "geometry",
      ownerGeometryIds: ["FinalBody"],
      selector: {
        kind: "axis_extremum",
        axis: "z",
        extremum: "minimum",
        coordinateFrame: "project",
        tolerance: { value: 0.001, unit: "mm" },
      },
      expectedCardinality: 1,
    },
  ];

  const wave = model.excitations.find((entry) => entry.id === "WaveSource")!;
  if (wave.kind !== "wave_port") throw new Error("fixture drift");
  delete wave.sheetGeometryId;
  wave.apertureSelectionId = "BodyZMax";

  const pec = model.boundaries.find((entry) => entry.id === "PecBoundary")!;
  if (pec.kind !== "pec") throw new Error("fixture drift");
  delete pec.targetGeometryIds;
  pec.targetSelectionIds = ["DomainForward", "BodyZMax"];

  const radiation = model.boundaries.find((entry) => entry.id === "RadiationBoundary")!;
  if (radiation.kind !== "radiation") throw new Error("fixture drift");
  delete radiation.targetGeometryIds;
  radiation.targetSelectionIds = ["DomainFaces"];

  const pml = model.boundaries.find((entry) => entry.id === "PmlBoundary")!;
  if (pml.kind !== "pml") throw new Error("fixture drift");
  delete pml.targetGeometryIds;
  pml.targetSelectionIds = ["DomainFaces"];

  const periodic = model.boundaries.find((entry) => entry.id === "PeriodicBoundary")!;
  if (periodic.kind !== "periodic") throw new Error("fixture drift");
  delete periodic.primaryGeometryId;
  delete periodic.secondaryGeometryId;
  periodic.primarySelectionId = "BodyZMax";
  periodic.secondarySelectionId = "BodyZMin";

  const impedance = model.boundaries.find((entry) => entry.id === "ImpedanceBoundary")!;
  if (impedance.kind !== "impedance") throw new Error("fixture drift");
  delete impedance.targetGeometryIds;
  impedance.targetSelectionIds = ["DomainForward"];
  return model;
}

function hashVectorModel(): CanonicalSimulationModel {
  return {
    schema: { name: "metaclaw.canonical_simulation", version: "1.0" },
    id: "HashVector",
    units: { ...CANONICAL_UNITS },
    coordinateSystem: "right_handed_z_up",
    parameters: [
      { id: "Tiny", dimension: "dimensionless", value: 1e-7, description: "Ångström 😀" },
      { id: "NegativeZero", dimension: "dimensionless", value: -0 },
    ],
    materials: [{
      id: "UnicodeMat",
      name: "Ångström 😀",
      kind: "dielectric",
      electromagnetic: { relativePermittivity: { representation: "scalar", value: 2.2, unit: "1" } },
    }],
    geometry: [{
      id: "HashBox",
      kind: "primitive",
      definition: { primitive: "box", size: [1, 1, 1], unit: "mm" },
      materialId: "UnicodeMat",
    }],
    excitations: [],
    boundaries: [],
    monitors: [],
    studies: [{
      id: "EigenHash",
      kind: "eigenmode_em",
      geometryIds: ["HashBox"],
      excitationIds: [],
      boundaryIds: [],
      monitorIds: [],
      outputs: ["field_profile"],
    }],
  };
}

describe("canonical simulation model", () => {
  it("rejects malformed or extension-smuggled solver capability profiles", () => {
    const profile = structuredClone(fullCapabilities()) as CanonicalSolverCapabilities & {
      executable?: string;
    };
    profile.executable = "C:\\untrusted\\solver.exe";
    (profile.lifecycle.deterministicSource as { status: string; evidence: readonly string[]; trusted?: boolean }).trusted = true;
    (profile.monitors.nearField as { enabled: boolean; fields: readonly ("E" | "H")[]; components: readonly string[]; frequencySampling: boolean; timeSampling: boolean; cartesianGrid: boolean; complexRepresentations: readonly string[]; hidden?: string }).hidden = "payload";
    (profile as any).selections = {
      ...selectionCapabilities().selections,
      hidden: "payload",
    };

    expect(validateCanonicalSolverCapabilities(profile)).toEqual(expect.arrayContaining([
      expect.objectContaining({ path: "$.capabilities.executable", code: "invalid_capability_profile" }),
      expect.objectContaining({ path: "$.capabilities.lifecycle.deterministicSource.trusted", code: "invalid_capability_profile" }),
      expect.objectContaining({ path: "$.capabilities.monitors.nearField.hidden", code: "invalid_capability_profile" }),
      expect.objectContaining({ path: "$.capabilities.selections.hidden", code: "invalid_capability_profile" }),
    ]));
  });

  it("publishes a parseable structural schema with typed execution definitions", () => {
    const schema = parseYaml(readFileSync(new URL("../agents/ir/canonical-simulation.schema.yaml", import.meta.url), "utf8")) as Record<string, any>;
    expect(schema.properties.selections.items.$ref).toBe("#/$defs/Selection");
    expect(schema.$defs.Selection.required).toEqual(expect.arrayContaining(["version", "entityKind", "entityDimension", "expectedCardinality"]));
    expect(schema.properties.excitations.items.$ref).toBe("#/$defs/Excitation");
    expect(schema.properties.boundaries.items.$ref).toBe("#/$defs/Boundary");
    expect(schema.properties.monitors.items.$ref).toBe("#/$defs/FieldMonitor");
    expect(schema.$defs.FieldMonitor.oneOf.some(
      (entry: any) => entry?.properties?.kind?.const === "near_field_native_plane",
    )).toBe(true);
    expect(schema.$defs.Study.required).toEqual(expect.arrayContaining(["excitationIds", "boundaryIds", "monitorIds"]));
  });

  it("validates every required primitive, boolean, transform, material, and study semantic", () => {
    expect(validateCanonicalSimulationModel(comprehensiveModel())).toEqual([]);
    expect(negotiateCanonicalCapabilities(comprehensiveModel(), fullCapabilities())).toEqual({
      compatible: true,
      exact: true,
      issues: [],
    });
  });

  it("models exact geometry-owned and computational-domain face topology", () => {
    const model = selectionModel();
    expect(validateCanonicalSimulationModel(model)).toEqual([]);
    expect(negotiateCanonicalCapabilities(model, selectionCapabilities())).toEqual({
      compatible: true,
      exact: true,
      issues: [],
    });
  });

  it("distinguishes an explicit Cartesian grid from a solver-native near-field plane", () => {
    const model = comprehensiveModel();
    model.monitors.push({
      id: "NativeNearPlane",
      kind: "near_field_native_plane",
      fields: ["H", "E"],
      position: [0, 0, 1],
      normal: [0, 0, 1],
      unit: "mm",
      coordinateFrame: "project",
      samplingGrid: "solver_native",
      sampling: {
        domain: "frequency",
        frequencies: { kind: "single", value: 60, unit: "GHz" },
      },
    });
    model.studies.find((study) => study.id === "FrequencyStudy")!.monitorIds.push("NativeNearPlane");

    expect(validateCanonicalSimulationModel(model)).toEqual([]);
    expect(canonicalizeSimulationModel(model).monitors.find(
      (monitor) => monitor.id === "NativeNearPlane",
    )).toMatchObject({ fields: ["E", "H"], samplingGrid: "solver_native" });
    expect(negotiateCanonicalCapabilities(model, fullCapabilities())).toMatchObject({
      compatible: true,
      exact: true,
    });

    const cartesianOnly = fullCapabilities();
    delete cartesianOnly.monitors.nearField.nativePlaneGrid;
    const blocked = negotiateCanonicalCapabilities(model, cartesianOnly);
    expect(blocked.compatible).toBe(false);
    expect(blocked.issues).toEqual(expect.arrayContaining([
      expect.objectContaining({
        feature: "monitor:near_field_native_plane",
        code: "lossy",
      }),
    ]));

    const invalid = structuredClone(model) as unknown as Record<string, any>;
    invalid.monitors.find((monitor: any) => monitor.id === "NativeNearPlane").normal = [0, 0, 2];
    expect(validateCanonicalSimulationModel(invalid)).toEqual(expect.arrayContaining([
      expect.objectContaining({ path: expect.stringContaining(".normal"), code: "range" }),
    ]));
  });

  it("fails closed when an adapter omits or narrows selection support", () => {
    const model = selectionModel();
    const omitted = negotiateCanonicalCapabilities(model, fullCapabilities());
    expect(omitted.compatible).toBe(false);
    expect(omitted.issues).toEqual(expect.arrayContaining([
      expect.objectContaining({ path: "$.selections", feature: "selections", code: "unsupported" }),
    ]));

    const narrowed = selectionCapabilities();
    narrowed.selections = {
      ...narrowed.selections!,
      computationalDomain: false,
      selectors: ["all_boundary_faces"],
      projectCoordinateFrame: false,
      expectedCardinality: false,
      topologyFingerprint: false,
    };
    const result = negotiateCanonicalCapabilities(model, narrowed);
    expect(result.compatible).toBe(false);
    expect(result.issues).toEqual(expect.arrayContaining([
      expect.objectContaining({ feature: "selection_scope:computational_domain" }),
      expect.objectContaining({ feature: "selection_selector:axis_extremum" }),
      expect.objectContaining({ feature: "selection_coordinate_frame:project", code: "lossy" }),
      expect.objectContaining({ feature: "selection_expected_cardinality", code: "lossy" }),
      expect.objectContaining({ feature: "selection_topology_fingerprint", code: "lossy" }),
    ]));
  });

  it("validates selection references, topology dimensions, cardinality, exclusivity, and construction state", () => {
    const invalid = selectionModel() as unknown as Record<string, any>;
    invalid.selections[0].ownerGeometryIds = ["FinalBody"];
    invalid.selections[0].unexpected = true;
    invalid.selections[1].entityDimension = 3;
    invalid.selections[2].ownerGeometryIds = ["BaseBox"];
    invalid.selections[2].expectedCardinality = 0;
    invalid.selections[2].selector.tolerance.value = 0;
    invalid.excitations.find((entry: any) => entry.id === "WaveSource").sheetGeometryId = "PatchSheet";
    invalid.boundaries.find((entry: any) => entry.id === "PecBoundary").targetGeometryIds = ["PatchSheet"];
    invalid.boundaries.find((entry: any) => entry.id === "ImpedanceBoundary").targetSelectionIds = ["MissingSelection"];
    invalid.selections.find((entry: any) => entry.id === "BodyZMin").expectedCardinality = 2;

    const issues = validateCanonicalSimulationModel(invalid);
    expect(issues).toEqual(expect.arrayContaining([
      expect.objectContaining({ path: "$.selections[0].ownerGeometryIds", code: "inconsistent" }),
      expect.objectContaining({ path: "$.selections[0].unexpected", code: "unknown" }),
      expect.objectContaining({ path: "$.selections[1].entityDimension", code: "dimension" }),
      expect.objectContaining({ path: "$.selections[2].ownerGeometryIds[0]", code: "inconsistent" }),
      expect.objectContaining({ path: "$.selections[2].expectedCardinality", code: "range" }),
      expect.objectContaining({ path: "$.selections[2].selector.tolerance.value", code: "range" }),
    ]));
    expect(issues.some((issue) => issue.message.includes("exactly one of sheetGeometryId or apertureSelectionId"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("exactly one of targetGeometryIds or targetSelectionIds"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("periodic selection pairs must have equal expectedCardinality"))).toBe(true);
    expect(issues.some((issue) => issue.code === "missing_reference" && issue.message.includes("MissingSelection"))).toBe(true);
  });

  it("canonicalizes only new selection collections while preserving legacy hashes", () => {
    const model = selectionModel();
    const shuffled = structuredClone(model);
    shuffled.selections!.reverse();
    const pec = shuffled.boundaries.find((entry) => entry.id === "PecBoundary")!;
    if (pec.kind !== "pec") throw new Error("fixture drift");
    pec.targetSelectionIds!.reverse();

    expect(canonicalSimulationModelSha256(shuffled)).toBe(canonicalSimulationModelSha256(model));
    expect(canonicalizeSimulationModel(shuffled).selections?.map((entry) => entry.id)).toEqual([
      "BodyZMax", "BodyZMin", "DomainFaces", "DomainForward",
    ]);
    expect("selections" in canonicalizeSimulationModel(hashVectorModel())).toBe(false);
  });

  it("produces deterministic topological order and content hash", () => {
    const model = comprehensiveModel();
    const shuffled = structuredClone(model);
    shuffled.parameters.reverse();
    shuffled.materials.reverse();
    shuffled.geometry.reverse();
    shuffled.studies.reverse();
    for (const study of shuffled.studies) {
      study.geometryIds.reverse();
      study.outputs.reverse();
    }

    const ordered = topologicallyOrderGeometry(shuffled.geometry).map((node) => node.id);
    expect(ordered.indexOf("BaseBox")).toBeLessThan(ordered.indexOf("CutBody"));
    expect(ordered.indexOf("CutBody")).toBeLessThan(ordered.indexOf("AddedBody"));
    expect(ordered.indexOf("AddedBody")).toBeLessThan(ordered.indexOf("FinalBody"));
    expect(canonicalSimulationModelSha256(shuffled)).toBe(canonicalSimulationModelSha256(model));
    expect(canonicalizeSimulationModel(shuffled).geometry.at(-1)?.id).toBe("FinalBody");
  });

  it("uses a fixed RFC 8785/JCS cross-language hash vector", () => {
    const json = canonicalSimulationModelJson(hashVectorModel());
    expect(json).toContain('"value":1e-7');
    expect(json).toContain('"id":"NegativeZero","value":0');
    expect(json).toContain("Ångström 😀");
    expect(canonicalSimulationModelSha256(hashVectorModel(), "legacy-jcs-v1"))
      .toBe("34ac9e0f25f97b7c1bc4274d78d98c48ee8e6e99d745ef1cf75f6e2dccf98260");
  });

  it("rejects zero scale, dimension mismatches, missing references, duplicate IDs, and dependency cycles", () => {
    const invalid = comprehensiveModel() as unknown as Record<string, any>;
    invalid.geometry[0].transforms[2].factors[0] = 0;
    invalid.geometry[1].definition.radius = { parameterId: "Turn" };
    invalid.geometry[2].materialId = "MissingMaterial";
    invalid.geometry[3].id = "basebox";
    invalid.geometry[6].operands = ["BaseBox", "AddedBody"];

    const issues = validateCanonicalSimulationModel(invalid);
    expect(issues.some((issue) => issue.code === "range" && issue.path.includes("factors"))).toBe(true);
    expect(issues.some((issue) => issue.code === "dimension" && issue.path.includes("radius"))).toBe(true);
    expect(issues.some((issue) => issue.code === "missing_reference" && issue.path.includes("materialId"))).toBe(true);
    expect(issues.some((issue) => issue.code === "duplicate_id")).toBe(true);
    expect(issues.some((issue) => issue.code === "cycle")).toBe(true);
  });

  it("rejects incomplete runnable near/far-field setup and material ambiguity", () => {
    const invalid = comprehensiveModel() as unknown as Record<string, any>;
    delete invalid.geometry.find((node: any) => node.id === "FinalBody").materialId;
    invalid.geometry.find((node: any) => node.id === "PatchSheet").materialId = "DielectricMat";
    invalid.excitations.find((entry: any) => entry.kind === "plane_wave").polarization = [0, 0, 1];
    invalid.monitors.find((entry: any) => entry.id === "NearFrequencyGrid").grid.counts = [1000, 1000, 1000];
    invalid.studies.find((entry: any) => entry.id === "FrequencyStudy").monitorIds = ["NearFrequencyGrid"];
    invalid.studies.find((entry: any) => entry.id === "FrequencyStudy").frequencies.stop = 70;

    const issues = validateCanonicalSimulationModel(invalid);
    expect(issues.some((issue) => issue.message.includes("boolean result"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("orthogonal"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("10,000,000-point"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("far_field requires"))).toBe(true);
    expect(issues.some((issue) => issue.message.includes("outside study range") || issue.message.includes("lies outside"))).toBe(true);
  });

  it("enforces bounded model and per-node collection sizes at the trust boundary", () => {
    const model = comprehensiveModel();
    model.parameters = Array.from({ length: 257 }, (_, index) => ({
      id: `P${index}`,
      dimension: "dimensionless" as const,
      value: index,
    }));
    model.geometry[0]!.transforms = Array.from({ length: 65 }, () => ({
      kind: "translate" as const,
      vector: [0, 0, 0],
      unit: "mm" as const,
      basis: "project" as const,
    }));
    model.selections = Array.from({ length: 1_025 }, (_, index) => ({
      id: `S${index}`,
      version: "1.0" as const,
      entityKind: "face" as const,
      entityDimension: 2 as const,
      scope: "computational_domain" as const,
      selector: { kind: "all_boundary_faces" as const },
      expectedCardinality: 6,
    }));

    const issues = validateCanonicalSimulationModel(model);
    expect(issues).toEqual(expect.arrayContaining([
      expect.objectContaining({ path: "$.parameters", code: "range" }),
      expect.objectContaining({ path: "$.geometry[0].transforms", code: "range" }),
      expect.objectContaining({ path: "$.selections", code: "range" }),
    ]));
  });

  it("reports every unsupported or lossy mapping instead of silently degrading it", () => {
    const limited: CanonicalSolverCapabilities = {
      ...fullCapabilities(),
      projectGeneration: "native_project",
      namedParameters: false,
      primitives: ["box", "cylinder", "sphere", "cone"],
      booleans: ["subtract"],
      keepBooleanOperands: false,
      transforms: {
        ordered: false,
        projectBasis: false,
        arbitraryPivot: false,
        translate: true,
        rotateAxisAngle: true,
        eulerConventions: [],
        uniformScale: true,
        nonUniformScale: false,
        negativeScale: false,
      },
      materials: {
        kinds: ["dielectric"],
        relativePermittivity: "scalar",
        relativePermeability: "scalar",
        conductivity: "scalar",
        electricLossTangent: "scalar",
        magneticLossTangent: "scalar",
        density: false,
        frequencyValidity: false,
        perfectElectricConductor: false,
      },
      excitations: {
        kinds: ["wave_port"],
        planeWaveAmplitudePhase: false,
        portReferenceImpedance: false,
        portDrivePower: false,
      },
      boundaries: {
        kinds: ["pec"],
        pmlLayers: false,
        periodicPhaseShift: false,
        complexImpedance: false,
      },
      monitors: {
        nearField: {
          enabled: true,
          fields: ["E"],
          components: ["magnitude"],
          frequencySampling: false,
          timeSampling: false,
          cartesianGrid: false,
          complexRepresentations: ["magnitude_phase"],
        },
        farField: {
          enabled: false,
          quantities: [],
          polarizations: [],
          angularSampling: false,
          frequencySampling: false,
          normalizations: [],
        },
      },
      studies: ["frequency_domain_em"],
      outputs: ["s_parameters"],
      mesh: {
        maxElementSize: false,
        cellsPerWavelength: false,
        adaptivePasses: false,
        convergenceDelta: false,
      },
    };
    const result = negotiateCanonicalCapabilities(comprehensiveModel(), limited);
    expect(result.compatible).toBe(false);
    expect(result.exact).toBe(false);
    expect(result.issues.some((issue) => issue.feature === "named_parameters" && issue.code === "lossy")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "primitive:sheet")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "boolean:union")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "boolean:keep_operands")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "ordered_transforms")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "transform:project_basis")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "transform:arbitrary_pivot")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "negative_scale")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "material:relativePermittivity:full_tensor")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "material:frequency_validity")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "material:density")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "excitation:plane_wave")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "boundary:periodic")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "monitor:far_field")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "study:time_domain_em")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "output:far_field")).toBe(true);
    expect(result.issues.some((issue) => issue.feature === "mesh:convergence_delta")).toBe(true);
  });

  it("rejects unsupported lifecycle stages and unsubstantiated certification claims", () => {
    const capabilities = fullCapabilities();
    capabilities.lifecycle.physicsSetup = { status: "unsupported", evidence: [] };
    capabilities.lifecycle.nativeLaunch = { status: "certified", evidence: [] };
    const result = negotiateCanonicalCapabilities(comprehensiveModel(), capabilities);
    expect(result.compatible).toBe(false);
    expect(result.issues.some((issue) => issue.feature === "lifecycle:physics_setup")).toBe(true);
    expect(result.issues.some((issue) => issue.code === "invalid_capability_profile" && issue.feature === "lifecycle_evidence")).toBe(true);
  });
});

class CanonicalFakeTranslator implements CanonicalTranslationSubAgent {
  readonly target = "hfss" as const;
  readonly canonicalCapabilities = fullCapabilities();
  readonly translateCanonical = vi.fn(async (model: CanonicalSimulationModel): Promise<TranslationArtifact> => ({
    target: this.target,
    kind: "script",
    payload: JSON.stringify(model.geometry.map((node) => node.id)),
    metadata: { paramCount: model.parameters.length, arrayCellCount: 1, warnings: [] },
  }));

  canHandle(_geometry: StandardGeometry): { ok: true } {
    return { ok: true };
  }

  translate(_geometry: StandardGeometry): TranslationArtifact {
    return { target: this.target, kind: "params", payload: "{}", metadata: { paramCount: 0, arrayCellCount: 1, warnings: [] } };
  }
}

describe("canonical translation registry boundary", () => {
  it("negotiates, canonicalizes, translates, and hash-binds an exact artifact", async () => {
    const translator = new CanonicalFakeTranslator();
    const registry = new TranslationRegistry([translator]);
    const model = comprehensiveModel();
    model.geometry.reverse();

    const artifact = await registry.translateCanonicalFor("hfss", model);
    expect(registry.listCanonicalTargets()).toEqual(["hfss"]);
    expect(registry.canonicalCapabilitiesFor("hfss")).not.toBe(translator.canonicalCapabilities);
    expect(translator.translateCanonical).toHaveBeenCalledOnce();
    const received = translator.translateCanonical.mock.calls[0]![0];
    expect(received.geometry.indexOf(received.geometry.find((node) => node.id === "BaseBox")!))
      .toBeLessThan(received.geometry.indexOf(received.geometry.find((node) => node.id === "CutBody")!));
    expect(artifact.metadata.canonicalContract).toEqual({
      schemaVersion: "1.0",
      modelSha256: canonicalSimulationModelSha256(model),
      modelBindingFormat: "metaclaw.canonical-model-binding/2",
      capabilityProfileVersion: "1.0",
      exact: true,
      artifactStage: "deterministic_source",
      adapterReadiness: {
        nativeLaunchCertified: true,
        requestedOutputsParsedCertified: true,
        scientificValidationCertified: true,
      },
    });
  });

  it("does not reinterpret a legacy translator as an arbitrary-project generator", async () => {
    const registry = new TranslationRegistry();
    expect(registry.negotiateCanonicalFor("hfss", comprehensiveModel()).compatible).toBe(false);
    await expect(registry.translateCanonicalFor("hfss", comprehensiveModel()))
      .rejects.toThrow(/legacy metasurface DTO|canonical/i);
  });

  it("rejects a mismatched capability target before invoking translator code", async () => {
    const translator = new CanonicalFakeTranslator();
    translator.canonicalCapabilities.target = "comsol";
    const registry = new TranslationRegistry([translator]);
    await expect(registry.translateCanonicalFor("hfss", comprehensiveModel())).rejects.toThrow(/does not match|cannot preserve/i);
    expect(translator.translateCanonical).not.toHaveBeenCalled();
  });
});
