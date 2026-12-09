/**
 * Versioned, solver-neutral construction contract for production project generation.
 *
 * The legacy `StandardGeometry` DTO describes one metasurface cell/array.  This
 * contract is deliberately separate: it represents an ordered CAD construction
 * graph, explicit electromagnetic materials, and solver-neutral studies without
 * pretending that every backend can preserve every feature.  Translation must
 * pass capability negotiation before a solver adapter receives this model.
 */

import { createHash } from "node:crypto";
import { canonicalDataSha256 } from "../../../utils/canonical-yaml.js";
import { dumps, type YamlValue } from "../../../utils/yaml-codec.mjs";
import { legacyJcsSerialize } from "./legacy-jcs.js";
const diagnostic = (value: unknown): string => value === undefined ? "undefined" : dumps(value as YamlValue).trimEnd();

export const CANONICAL_SIMULATION_SCHEMA_NAME = "metaclaw.canonical_simulation" as const;
export const CANONICAL_SIMULATION_SCHEMA_VERSION = "1.0" as const;

export type CanonicalIdentifier = string;

export type CanonicalUnits = {
  length: "mm";
  frequency: "GHz";
  angle: "deg";
  time: "ns";
  conductivity: "S/m";
  density: "kg/m^3";
  electricField: "V/m";
  impedance: "ohm";
  power: "W";
};

export const CANONICAL_UNITS: CanonicalUnits = Object.freeze({
  length: "mm",
  frequency: "GHz",
  angle: "deg",
  time: "ns",
  conductivity: "S/m",
  density: "kg/m^3",
  electricField: "V/m",
  impedance: "ohm",
  power: "W",
});

export type ParameterDimension =
  | "dimensionless"
  | "length"
  | "frequency"
  | "angle"
  | "time"
  | "conductivity"
  | "density"
  | "electric_field"
  | "impedance"
  | "power";

export type CanonicalParameter = {
  id: CanonicalIdentifier;
  dimension: ParameterDimension;
  value: number;
  /** Optional inclusive bounds, expressed in the canonical unit for `dimension`. */
  minimum?: number;
  maximum?: number;
  description?: string;
};

/** A concrete value or a reference to one declared, finite canonical parameter. */
export type CanonicalScalar = number | { parameterId: CanonicalIdentifier };
export type CanonicalVector2 = [CanonicalScalar, CanonicalScalar];
export type CanonicalVector3 = [CanonicalScalar, CanonicalScalar, CanonicalScalar];
export type NumericVector3 = [number, number, number];

export type CanonicalTensor3 = [
  [CanonicalScalar, CanonicalScalar, CanonicalScalar],
  [CanonicalScalar, CanonicalScalar, CanonicalScalar],
  [CanonicalScalar, CanonicalScalar, CanonicalScalar],
];

export type ScalarOrTensorProperty = {
  representation: "scalar";
  value: CanonicalScalar;
  unit: "1";
} | {
  representation: "tensor";
  value: CanonicalTensor3;
  unit: "1";
};

export type ConductivityProperty = {
  representation: "scalar";
  value: CanonicalScalar;
  unit: "S/m";
} | {
  representation: "tensor";
  value: CanonicalTensor3;
  unit: "S/m";
};

export type FrequencyValidity = {
  minimum: CanonicalScalar;
  maximum: CanonicalScalar;
  unit: "GHz";
};

export type CanonicalMaterial = {
  id: CanonicalIdentifier;
  name: string;
  kind: "vacuum" | "dielectric" | "conductor" | "perfect_electric_conductor";
  electromagnetic?: {
    /** Real tensors are expressed in the fixed project coordinate basis. */
    relativePermittivity?: ScalarOrTensorProperty;
    relativePermeability?: ScalarOrTensorProperty;
    conductivity?: ConductivityProperty;
    electricLossTangent?: ScalarOrTensorProperty;
    magneticLossTangent?: ScalarOrTensorProperty;
    frequencyValidity?: FrequencyValidity;
  };
  density?: { value: CanonicalScalar; unit: "kg/m^3" };
  /** Optional reviewed catalog aliases; property values remain authoritative. */
  aliases?: string[];
};

export type EulerConvention =
  | "intrinsic_xyz"
  | "intrinsic_xzy"
  | "intrinsic_yxz"
  | "intrinsic_yzx"
  | "intrinsic_zxy"
  | "intrinsic_zyx"
  | "extrinsic_xyz"
  | "extrinsic_xzy"
  | "extrinsic_yxz"
  | "extrinsic_yzx"
  | "extrinsic_zxy"
  | "extrinsic_zyx";

export type CanonicalTransform =
  | {
      kind: "translate";
      vector: CanonicalVector3;
      unit: "mm";
      basis: "project";
    }
  | {
      kind: "rotate_axis_angle";
      axis: NumericVector3;
      angle: CanonicalScalar;
      unit: "deg";
      basis: "project";
      pivot: CanonicalVector3;
      pivotUnit: "mm";
    }
  | {
      kind: "rotate_euler";
      angles: CanonicalVector3;
      convention: EulerConvention;
      unit: "deg";
      basis: "project";
      pivot: CanonicalVector3;
      pivotUnit: "mm";
    }
  | {
      kind: "scale";
      factors: CanonicalVector3;
      basis: "project";
      pivot: CanonicalVector3;
      pivotUnit: "mm";
    };

export type CanonicalPrimitiveKind =
  | "box"
  | "cylinder"
  | "sphere"
  | "cone"
  | "sheet"
  | "plane";

export type CanonicalPrimitive =
  | {
      primitive: "box";
      /** Full extents; the box is centered on the local origin. */
      size: CanonicalVector3;
      unit: "mm";
    }
  | {
      primitive: "cylinder";
      /** Axis passes through the local origin; height spans -h/2 through +h/2. */
      radius: CanonicalScalar;
      height: CanonicalScalar;
      axis: "x" | "y" | "z";
      unit: "mm";
    }
  | {
      primitive: "sphere";
      /** Sphere center is the local origin. */
      radius: CanonicalScalar;
      unit: "mm";
    }
  | {
      primitive: "cone";
      /** Bottom is at -h/2 and top at +h/2 on the selected local axis. */
      bottomRadius: CanonicalScalar;
      topRadius: CanonicalScalar;
      height: CanonicalScalar;
      axis: "x" | "y" | "z";
      unit: "mm";
    }
  | {
      /** Finite zero-thickness rectangle centered in the local XY plane. */
      primitive: "sheet";
      size: CanonicalVector2;
      unit: "mm";
    }
  | {
      /** Infinite local XY plane through the local origin with +Z normal. */
      primitive: "plane";
    };

export type CanonicalBooleanOperation = "union" | "subtract" | "intersect";

export type CanonicalPrimitiveNode = {
  id: CanonicalIdentifier;
  kind: "primitive";
  definition: CanonicalPrimitive;
  materialId?: CanonicalIdentifier;
  /**
   * Active affine operations applied left-to-right after local construction.
   * Every basis is the fixed project basis; rotation/scale use their explicit
   * project-coordinate pivot. No adapter may substitute a local/body basis.
   */
  transforms?: CanonicalTransform[];
  constructionOnly?: boolean;
};

export type CanonicalBooleanNode = {
  id: CanonicalIdentifier;
  kind: "boolean";
  operation: CanonicalBooleanOperation;
  /**
   * Ordered dependencies.  Subtract means operands[0] minus every subsequent
   * operand in order. Union and intersect are canonicalized by operand ID.
   */
  operands: CanonicalIdentifier[];
  /** Authoritative result material; overrides every operand material. */
  materialId?: CanonicalIdentifier;
  transforms?: CanonicalTransform[];
  keepOperands: boolean;
  constructionOnly?: boolean;
};

export type CanonicalGeometryNode = CanonicalPrimitiveNode | CanonicalBooleanNode;

/**
 * Stable topology selection contract for solver entities that are not geometry
 * construction nodes themselves. Version 1.0 deliberately supports faces
 * only: these are the entities required by electromagnetic boundaries and
 * port apertures. A future selector vocabulary must use another version
 * instead of changing the meaning of an existing selector.
 */
export type CanonicalSelection = {
  id: CanonicalIdentifier;
  version: "1.0";
  entityKind: "face";
  entityDimension: 2;
  /** Geometry ownership is explicit; the computational domain has no owner geometry. */
  scope: "geometry" | "computational_domain";
  ownerGeometryIds?: CanonicalIdentifier[];
  selector:
    | { kind: "all_boundary_faces" }
    | {
        kind: "axis_extremum";
        axis: "x" | "y" | "z";
        extremum: "minimum" | "maximum";
        coordinateFrame: "project";
        tolerance: { value: CanonicalScalar; unit: "mm" };
      }
    | {
        kind: "normal";
        direction: NumericVector3;
        coordinateFrame: "project";
        angularTolerance: { value: CanonicalScalar; unit: "deg" };
      };
  /** Exact number of faces that must be found during native-project readback. */
  expectedCardinality: number;
  /** Optional digest of the adapter's deterministic, sorted topology readback. */
  topologyFingerprint?: {
    algorithm: "sha256";
    digest: string;
  };
};

export type CanonicalSelectionSelectorKind = CanonicalSelection["selector"]["kind"];

export type CanonicalOutputRequest =
  | "s_parameters"
  | "near_field_e"
  | "near_field_h"
  | "far_field"
  | "surface_current"
  | "field_profile";

export type CanonicalExcitationKind = "plane_wave" | "lumped_port" | "wave_port" | "floquet_port";

type CanonicalPortCommon = {
  id: CanonicalIdentifier;
  /** Legacy explicit sheet aperture. Exactly one aperture form is required. */
  sheetGeometryId?: CanonicalIdentifier;
  /** Stable single-face aperture selected from geometry or the computational domain. */
  apertureSelectionId?: CanonicalIdentifier;
  referenceImpedance: { value: CanonicalScalar; unit: "ohm" };
  drivePower?: { value: CanonicalScalar; unit: "W" };
  phase?: { value: CanonicalScalar; unit: "deg" };
};

export type CanonicalExcitation =
  | {
      id: CanonicalIdentifier;
      kind: "plane_wave";
      /** Unit propagation vector in fixed project coordinates. */
      propagationDirection: NumericVector3;
      /** Real unit E-field polarization vector, orthogonal to propagation. */
      polarization: NumericVector3;
      amplitude: { value: CanonicalScalar; unit: "V/m" };
      phase: { value: CanonicalScalar; unit: "deg" };
    }
  | (CanonicalPortCommon & {
      kind: "lumped_port";
      integrationLine: {
        start: CanonicalVector3;
        end: CanonicalVector3;
        unit: "mm";
      };
    })
  | (CanonicalPortCommon & {
      kind: "wave_port";
      modeCount: number;
      propagationDirection: NumericVector3;
    })
  | (CanonicalPortCommon & {
      kind: "floquet_port";
      modes: Array<"TE" | "TM">;
      propagationDirection: NumericVector3;
    });

export type CanonicalBoundaryKind = "pec" | "pmc" | "radiation" | "pml" | "periodic" | "impedance";

export type CanonicalBoundary =
  | {
      id: CanonicalIdentifier;
      kind: "pec" | "pmc" | "radiation";
      /** Exactly one target form is required. Geometry IDs are the legacy sheet/plane form. */
      targetGeometryIds?: CanonicalIdentifier[];
      targetSelectionIds?: CanonicalIdentifier[];
    }
  | {
      id: CanonicalIdentifier;
      kind: "pml";
      /** Legacy targets are volumes; selection targets are computational/geometry faces. */
      targetGeometryIds?: CanonicalIdentifier[];
      targetSelectionIds?: CanonicalIdentifier[];
      layers: number;
    }
  | {
      id: CanonicalIdentifier;
      kind: "periodic";
      primaryGeometryId?: CanonicalIdentifier;
      secondaryGeometryId?: CanonicalIdentifier;
      primarySelectionId?: CanonicalIdentifier;
      secondarySelectionId?: CanonicalIdentifier;
      phaseShift: { value: CanonicalScalar; unit: "deg" };
    }
  | {
      id: CanonicalIdentifier;
      kind: "impedance";
      targetGeometryIds?: CanonicalIdentifier[];
      targetSelectionIds?: CanonicalIdentifier[];
      surfaceImpedance: {
        real: CanonicalScalar;
        imaginary: CanonicalScalar;
        unit: "ohm";
      };
    };

export type CanonicalFrequencySampling =
  | { kind: "single"; value: CanonicalScalar; unit: "GHz" }
  | { kind: "list"; values: CanonicalScalar[]; unit: "GHz" }
  | {
      kind: "linear" | "log";
      start: CanonicalScalar;
      stop: CanonicalScalar;
      points: number;
      unit: "GHz";
    };

export type CanonicalTimeSampling =
  | { kind: "single"; value: CanonicalScalar; unit: "ns" }
  | { kind: "list"; values: CanonicalScalar[]; unit: "ns" }
  | {
      kind: "linear";
      start: CanonicalScalar;
      stop: CanonicalScalar;
      points: number;
      unit: "ns";
    };

export type CanonicalAngularSampling =
  | { kind: "single"; value: CanonicalScalar; unit: "deg" }
  | { kind: "list"; values: CanonicalScalar[]; unit: "deg" }
  | {
      kind: "linear";
      start: CanonicalScalar;
      stop: CanonicalScalar;
      points: number;
      unit: "deg";
    };

export type CanonicalNearFieldComponent = "x" | "y" | "z" | "magnitude";
export type CanonicalFarFieldPolarization = "total" | "theta" | "phi" | "rhcp" | "lhcp";
export type CanonicalFarFieldQuantity = "electric_field" | "directivity" | "gain" | "realized_gain";

export type CanonicalFieldMonitor =
  | {
      id: CanonicalIdentifier;
      kind: "near_field";
      fields: Array<"E" | "H">;
      components: CanonicalNearFieldComponent[];
      /** Axis-aligned grid in fixed project coordinates. */
      grid: {
        origin: CanonicalVector3;
        spacing: CanonicalVector3;
        counts: [number, number, number];
        unit: "mm";
      };
      sampling:
        | { domain: "frequency"; frequencies: CanonicalFrequencySampling }
        | { domain: "time"; times: CanonicalTimeSampling };
      complexRepresentation: "real_imag" | "magnitude_phase";
    }
  | {
      id: CanonicalIdentifier;
      /**
       * Planar E/H collection on the solver's native computational grid.
       *
       * This is intentionally distinct from `near_field`: a native FDTD/FEM
       * plane does not promise the explicit Cartesian sample coordinates of
       * the grid monitor and must never be negotiated as one.
       */
      kind: "near_field_native_plane";
      fields: Array<"E" | "H">;
      position: CanonicalVector3;
      normal: [number, number, number];
      unit: "mm";
      coordinateFrame: "project";
      samplingGrid: "solver_native";
      sampling: { domain: "frequency"; frequencies: CanonicalFrequencySampling };
    }
  | {
      id: CanonicalIdentifier;
      kind: "far_field";
      theta: CanonicalAngularSampling;
      phi: CanonicalAngularSampling;
      frequencies: CanonicalFrequencySampling;
      polarization: CanonicalFarFieldPolarization;
      quantity: CanonicalFarFieldQuantity;
      normalization: "absolute" | "normalized";
    };

export type CanonicalStudyKind = "frequency_domain_em" | "time_domain_em" | "eigenmode_em";

export type CanonicalStudy = {
  id: CanonicalIdentifier;
  kind: CanonicalStudyKind;
  /** Final geometry nodes included in the study; construction-only nodes are forbidden. */
  geometryIds: CanonicalIdentifier[];
  excitationIds: CanonicalIdentifier[];
  boundaryIds: CanonicalIdentifier[];
  monitorIds: CanonicalIdentifier[];
  frequencies?: CanonicalFrequencySampling;
  duration?: { value: CanonicalScalar; unit: "ns" };
  mesh?: {
    maxElementSize?: { value: CanonicalScalar; unit: "mm" };
    cellsPerWavelength?: number;
    adaptivePasses?: number;
    convergenceDelta?: number;
  };
  outputs: CanonicalOutputRequest[];
};

export type CanonicalSimulationModel = {
  schema: {
    name: typeof CANONICAL_SIMULATION_SCHEMA_NAME;
    version: typeof CANONICAL_SIMULATION_SCHEMA_VERSION;
  };
  id: CanonicalIdentifier;
  units: CanonicalUnits;
  coordinateSystem: "right_handed_z_up";
  parameters: CanonicalParameter[];
  materials: CanonicalMaterial[];
  geometry: CanonicalGeometryNode[];
  /** Optional so every pre-selection 1.0 document retains identical JCS bytes. */
  selections?: CanonicalSelection[];
  excitations: CanonicalExcitation[];
  boundaries: CanonicalBoundary[];
  monitors: CanonicalFieldMonitor[];
  studies: CanonicalStudy[];
};

export type CanonicalIssueCode =
  | "type"
  | "enum"
  | "unit"
  | "range"
  | "duplicate_id"
  | "missing_reference"
  | "dimension"
  | "cycle"
  | "unknown"
  | "inconsistent";

export type CanonicalValidationIssue = {
  path: string;
  code: CanonicalIssueCode;
  message: string;
};

export class CanonicalModelValidationError extends Error {
  readonly issues: CanonicalValidationIssue[];

  constructor(context: string, issues: CanonicalValidationIssue[]) {
    super(`${context}: ${issues.map((issue) => `${issue.path}: ${issue.message}`).join("; ")}`);
    this.name = "CanonicalModelValidationError";
    this.issues = issues;
  }
}

const ID_PATTERN = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
const EULER_CONVENTIONS = new Set<EulerConvention>([
  "intrinsic_xyz", "intrinsic_xzy", "intrinsic_yxz", "intrinsic_yzx", "intrinsic_zxy", "intrinsic_zyx",
  "extrinsic_xyz", "extrinsic_xzy", "extrinsic_yxz", "extrinsic_yzx", "extrinsic_zxy", "extrinsic_zyx",
]);
const OUTPUTS = new Set<CanonicalOutputRequest>([
  "s_parameters", "near_field_e", "near_field_h", "far_field", "surface_current", "field_profile",
]);
const STUDY_KINDS = new Set<CanonicalStudyKind>(["frequency_domain_em", "time_domain_em", "eigenmode_em"]);
/** Hard resource ceilings at every untrusted canonical-model entry point. */
export const CANONICAL_MODEL_LIMITS = Object.freeze({
  parameters: 256,
  materials: 256,
  geometry: 1_024,
  selections: 1_024,
  excitations: 128,
  boundaries: 256,
  monitors: 128,
  studies: 64,
  transformsPerNode: 64,
  booleanOperands: 512,
  aliasesPerMaterial: 32,
  ownersPerSelection: 1_024,
  selectedEntityCardinality: 1_000_000,
  referencesPerStudy: 1_024,
});
const PARAMETER_UNITS: Record<ParameterDimension, string> = {
  dimensionless: "1",
  length: "mm",
  frequency: "GHz",
  angle: "deg",
  time: "ns",
  conductivity: "S/m",
  density: "kg/m^3",
  electric_field: "V/m",
  impedance: "ohm",
  power: "W",
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function rejectUnknownKeys(
  value: Record<string, unknown>,
  allowed: readonly string[],
  path: string,
  issues: CanonicalValidationIssue[],
): void {
  const allowedSet = new Set(allowed);
  for (const key of Object.keys(value)) {
    if (!allowedSet.has(key)) issues.push({ path: `${path}.${key}`, code: "unknown", message: "is not part of canonical schema 1.0" });
  }
}

function rejectOversizedArray(
  value: readonly unknown[],
  path: string,
  maximum: number,
  issues: CanonicalValidationIssue[],
): void {
  if (value.length > maximum) {
    issues.push({ path, code: "range", message: `may contain at most ${maximum} entries` });
  }
}

function validateIdentifier(
  value: unknown,
  path: string,
  issues: CanonicalValidationIssue[],
): value is string {
  if (typeof value !== "string" || !ID_PATTERN.test(value)) {
    issues.push({ path, code: "type", message: "must match ^[A-Za-z][A-Za-z0-9_]{0,63}$" });
    return false;
  }
  return true;
}

function registerId(
  value: unknown,
  path: string,
  namespace: string,
  seen: Map<string, { path: string; namespace: string; value: string }>,
  issues: CanonicalValidationIssue[],
): void {
  if (!validateIdentifier(value, path, issues)) return;
  const key = value.toLowerCase();
  const previous = seen.get(key);
  if (previous) {
    issues.push({
      path,
      code: "duplicate_id",
      message: `collides case-insensitively with ${previous.namespace} ID ${diagnostic(previous.value)} at ${previous.path}`,
    });
    return;
  }
  seen.set(key, { path, namespace, value });
}

type ParameterLookup = Map<string, CanonicalParameter>;

function validateScalar(
  value: unknown,
  path: string,
  expectedDimension: ParameterDimension,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
  options: { positive?: boolean; nonNegative?: boolean; nonZero?: boolean } = {},
): number | undefined {
  let resolved: number | undefined;
  if (isFiniteNumber(value)) {
    resolved = value;
  } else if (isRecord(value) && typeof value.parameterId === "string") {
    rejectUnknownKeys(value, ["parameterId"], path, issues);
    const parameter = parameters.get(value.parameterId.toLowerCase());
    if (!parameter) {
      issues.push({ path: `${path}.parameterId`, code: "missing_reference", message: `unknown parameter ${diagnostic(value.parameterId)}` });
      return undefined;
    }
    if (parameter.dimension !== expectedDimension) {
      issues.push({
        path: `${path}.parameterId`,
        code: "dimension",
        message: `parameter ${diagnostic(parameter.id)} is ${parameter.dimension}; expected ${expectedDimension}`,
      });
    }
    resolved = parameter.value;
  } else {
    issues.push({ path, code: "type", message: "must be a finite number or { parameterId }" });
    return undefined;
  }
  if (options.positive && resolved <= 0) {
    issues.push({ path, code: "range", message: "must resolve to a positive value" });
  }
  if (options.nonNegative && resolved < 0) {
    issues.push({ path, code: "range", message: "must resolve to a non-negative value" });
  }
  if (options.nonZero && resolved === 0) {
    issues.push({ path, code: "range", message: "must resolve to a nonzero value" });
  }
  return resolved;
}

function validateVector(
  value: unknown,
  length: 2 | 3,
  path: string,
  dimension: ParameterDimension,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
  options: { positive?: boolean; nonNegative?: boolean; nonZero?: boolean } = {},
): void {
  if (!Array.isArray(value) || value.length !== length) {
    issues.push({ path, code: "type", message: `must contain exactly ${length} entries` });
    return;
  }
  value.forEach((entry, index) => validateScalar(entry, `${path}[${index}]`, dimension, parameters, issues, options));
}

function validateProperty(
  value: unknown,
  path: string,
  dimension: ParameterDimension,
  expectedUnit: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
  options: { positive?: boolean; nonNegative?: boolean } = {},
): void {
  if (!isRecord(value)) {
    issues.push({ path, code: "type", message: "must be a scalar/tensor property object" });
    return;
  }
  rejectUnknownKeys(value, ["representation", "value", "unit"], path, issues);
  if (value.unit !== expectedUnit) {
    issues.push({ path: `${path}.unit`, code: "unit", message: `must be ${expectedUnit}` });
  }
  if (value.representation === "scalar") {
    validateScalar(value.value, `${path}.value`, dimension, parameters, issues, options);
    return;
  }
  if (value.representation !== "tensor") {
    issues.push({ path: `${path}.representation`, code: "enum", message: "must be scalar or tensor" });
    return;
  }
  if (!Array.isArray(value.value) || value.value.length !== 3) {
    issues.push({ path: `${path}.value`, code: "type", message: "must be a 3x3 tensor" });
    return;
  }
  value.value.forEach((row, rowIndex) => {
    if (!Array.isArray(row) || row.length !== 3) {
      issues.push({ path: `${path}.value[${rowIndex}]`, code: "type", message: "must contain exactly 3 entries" });
      return;
    }
    row.forEach((entry, columnIndex) => validateScalar(
      entry,
      `${path}.value[${rowIndex}][${columnIndex}]`,
      dimension,
      parameters,
      issues,
      rowIndex === columnIndex ? options : {},
    ));
  });
}

function validateTransforms(
  value: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (value === undefined) return;
  if (!Array.isArray(value)) {
    issues.push({ path, code: "type", message: "must be an ordered array" });
    return;
  }
  rejectOversizedArray(value, path, CANONICAL_MODEL_LIMITS.transformsPerNode, issues);
  value.forEach((raw, index) => {
    const itemPath = `${path}[${index}]`;
    if (!isRecord(raw) || typeof raw.kind !== "string") {
      issues.push({ path: itemPath, code: "type", message: "must be a transform object with kind" });
      return;
    }
    switch (raw.kind) {
      case "translate":
        rejectUnknownKeys(raw, ["kind", "vector", "unit", "basis"], itemPath, issues);
        if (raw.unit !== "mm") issues.push({ path: `${itemPath}.unit`, code: "unit", message: "must be mm" });
        if (raw.basis !== "project") issues.push({ path: `${itemPath}.basis`, code: "enum", message: "must be project" });
        validateVector(raw.vector, 3, `${itemPath}.vector`, "length", parameters, issues);
        break;
      case "rotate_axis_angle": {
        rejectUnknownKeys(raw, ["kind", "axis", "angle", "unit", "basis", "pivot", "pivotUnit"], itemPath, issues);
        if (raw.unit !== "deg") issues.push({ path: `${itemPath}.unit`, code: "unit", message: "must be deg" });
        if (raw.basis !== "project") issues.push({ path: `${itemPath}.basis`, code: "enum", message: "must be project" });
        if (raw.pivotUnit !== "mm") issues.push({ path: `${itemPath}.pivotUnit`, code: "unit", message: "must be mm" });
        validateVector(raw.pivot, 3, `${itemPath}.pivot`, "length", parameters, issues);
        if (!Array.isArray(raw.axis) || raw.axis.length !== 3 || !raw.axis.every(isFiniteNumber)) {
          issues.push({ path: `${itemPath}.axis`, code: "type", message: "must be a finite numeric 3-vector" });
        } else if (Math.hypot(...raw.axis) === 0) {
          issues.push({ path: `${itemPath}.axis`, code: "range", message: "rotation axis must be nonzero" });
        }
        validateScalar(raw.angle, `${itemPath}.angle`, "angle", parameters, issues);
        break;
      }
      case "rotate_euler":
        rejectUnknownKeys(raw, ["kind", "angles", "convention", "unit", "basis", "pivot", "pivotUnit"], itemPath, issues);
        if (raw.unit !== "deg") issues.push({ path: `${itemPath}.unit`, code: "unit", message: "must be deg" });
        if (raw.basis !== "project") issues.push({ path: `${itemPath}.basis`, code: "enum", message: "must be project" });
        if (raw.pivotUnit !== "mm") issues.push({ path: `${itemPath}.pivotUnit`, code: "unit", message: "must be mm" });
        validateVector(raw.pivot, 3, `${itemPath}.pivot`, "length", parameters, issues);
        if (typeof raw.convention !== "string" || !EULER_CONVENTIONS.has(raw.convention as EulerConvention)) {
          issues.push({ path: `${itemPath}.convention`, code: "enum", message: "must declare a supported intrinsic/extrinsic Euler convention" });
        }
        validateVector(raw.angles, 3, `${itemPath}.angles`, "angle", parameters, issues);
        break;
      case "scale":
        rejectUnknownKeys(raw, ["kind", "factors", "basis", "pivot", "pivotUnit"], itemPath, issues);
        if (raw.basis !== "project") issues.push({ path: `${itemPath}.basis`, code: "enum", message: "must be project" });
        if (raw.pivotUnit !== "mm") issues.push({ path: `${itemPath}.pivotUnit`, code: "unit", message: "must be mm" });
        validateVector(raw.pivot, 3, `${itemPath}.pivot`, "length", parameters, issues);
        validateVector(raw.factors, 3, `${itemPath}.factors`, "dimensionless", parameters, issues, { nonZero: true });
        break;
      default:
        issues.push({ path: `${itemPath}.kind`, code: "enum", message: "must be translate, rotate_axis_angle, rotate_euler, or scale" });
    }
  });
}

function validatePrimitive(
  definition: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!isRecord(definition) || typeof definition.primitive !== "string") {
    issues.push({ path, code: "type", message: "must be a primitive definition" });
    return;
  }
  const requireMm = (): void => {
    if (definition.unit !== "mm") issues.push({ path: `${path}.unit`, code: "unit", message: "must be mm" });
  };
  switch (definition.primitive) {
    case "box":
      rejectUnknownKeys(definition, ["primitive", "size", "unit"], path, issues);
      requireMm();
      validateVector(definition.size, 3, `${path}.size`, "length", parameters, issues, { positive: true });
      break;
    case "cylinder":
      rejectUnknownKeys(definition, ["primitive", "radius", "height", "axis", "unit"], path, issues);
      requireMm();
      validateScalar(definition.radius, `${path}.radius`, "length", parameters, issues, { positive: true });
      validateScalar(definition.height, `${path}.height`, "length", parameters, issues, { positive: true });
      if (!new Set(["x", "y", "z"]).has(String(definition.axis))) {
        issues.push({ path: `${path}.axis`, code: "enum", message: "must be x, y, or z" });
      }
      break;
    case "sphere":
      rejectUnknownKeys(definition, ["primitive", "radius", "unit"], path, issues);
      requireMm();
      validateScalar(definition.radius, `${path}.radius`, "length", parameters, issues, { positive: true });
      break;
    case "cone":
      rejectUnknownKeys(definition, ["primitive", "bottomRadius", "topRadius", "height", "axis", "unit"], path, issues);
      requireMm();
      validateScalar(definition.bottomRadius, `${path}.bottomRadius`, "length", parameters, issues, { nonNegative: true });
      validateScalar(definition.topRadius, `${path}.topRadius`, "length", parameters, issues, { nonNegative: true });
      validateScalar(definition.height, `${path}.height`, "length", parameters, issues, { positive: true });
      if (!new Set(["x", "y", "z"]).has(String(definition.axis))) {
        issues.push({ path: `${path}.axis`, code: "enum", message: "must be x, y, or z" });
      }
      if (
        validateScalar(definition.bottomRadius, `${path}.bottomRadius`, "length", parameters, [], { nonNegative: true }) === 0 &&
        validateScalar(definition.topRadius, `${path}.topRadius`, "length", parameters, [], { nonNegative: true }) === 0
      ) {
        issues.push({ path, code: "range", message: "at least one cone radius must be positive" });
      }
      break;
    case "sheet":
      rejectUnknownKeys(definition, ["primitive", "size", "unit"], path, issues);
      requireMm();
      validateVector(definition.size, 2, `${path}.size`, "length", parameters, issues, { positive: true });
      break;
    case "plane":
      rejectUnknownKeys(definition, ["primitive"], path, issues);
      if (Object.prototype.hasOwnProperty.call(definition, "unit")) {
        issues.push({ path: `${path}.unit`, code: "inconsistent", message: "an infinite plane has no length-valued definition" });
      }
      break;
    default:
      issues.push({ path: `${path}.primitive`, code: "enum", message: "must be box, cylinder, sphere, cone, sheet, or plane" });
  }
}

function validateUnitNumericVector(
  value: unknown,
  path: string,
  issues: CanonicalValidationIssue[],
): NumericVector3 | null {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(isFiniteNumber)) {
    issues.push({ path, code: "type", message: "must be a finite numeric 3-vector" });
    return null;
  }
  const vector = value as NumericVector3;
  const norm = Math.hypot(...vector);
  if (Math.abs(norm - 1) > 1e-9) {
    issues.push({ path, code: "range", message: "must be normalized to unit length" });
  }
  return vector;
}

function geometryReference(
  value: unknown,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  issues: CanonicalValidationIssue[],
): Record<string, unknown> | null {
  if (!validateIdentifier(value, path, issues)) return null;
  const entry = geometryById.get(value.toLowerCase());
  if (!entry) {
    issues.push({ path, code: "missing_reference", message: `unknown geometry ${diagnostic(value)}` });
    return null;
  }
  return entry.node;
}

function validateGeometryReferenceList(
  value: unknown,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  issues: CanonicalValidationIssue[],
  options: { surfaceOnly?: boolean; volumeOnly?: boolean; forbidConstructionOnly?: boolean } = {},
): void {
  if (!Array.isArray(value) || value.length === 0) {
    issues.push({ path, code: "type", message: "must be a non-empty array" });
    return;
  }
  rejectOversizedArray(value, path, CANONICAL_MODEL_LIMITS.referencesPerStudy, issues);
  const seen = new Set<string>();
  value.forEach((id, index) => {
    const node = geometryReference(id, `${path}[${index}]`, geometryById, issues);
    if (typeof id === "string") {
      const key = id.toLowerCase();
      if (seen.has(key)) issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: "duplicates an earlier target" });
      seen.add(key);
    }
    const definition = node && isRecord(node.definition) ? node.definition : null;
    const primitive = definition?.primitive;
    if (options.surfaceOnly && primitive !== "sheet" && primitive !== "plane") {
      issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: "surface boundary targets must be explicit sheet or plane primitives" });
    }
    if (options.volumeOnly && (primitive === "sheet" || primitive === "plane")) {
      issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: "volumetric target cannot be a sheet or plane" });
    }
    if (options.forbidConstructionOnly && node?.constructionOnly === true) {
      issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: "cannot target a construction-only geometry node" });
    }
  });
}

type SelectionLookup = Map<string, { selection: Record<string, unknown>; index: number }>;

function geometryEntityDimension(
  node: Record<string, unknown>,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  visiting = new Set<string>(),
): 2 | 3 | null {
  if (node.kind === "primitive") {
    const definition = isRecord(node.definition) ? node.definition : null;
    return definition?.primitive === "sheet" || definition?.primitive === "plane" ? 2 : 3;
  }
  if (node.kind !== "boolean" || !Array.isArray(node.operands)) return null;
  const nodeKey = typeof node.id === "string" ? node.id.toLowerCase() : "";
  if (nodeKey && visiting.has(nodeKey)) return null;
  if (nodeKey) visiting.add(nodeKey);
  const dimensions = node.operands.map((id) => {
    const operand = typeof id === "string" ? geometryById.get(id.toLowerCase())?.node : undefined;
    return operand ? geometryEntityDimension(operand, geometryById, visiting) : null;
  });
  if (nodeKey) visiting.delete(nodeKey);
  return dimensions.length > 0 && dimensions.every((dimension) => dimension === dimensions[0])
    ? dimensions[0] ?? null
    : null;
}

function validateSelection(
  raw: Record<string, unknown>,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  rejectUnknownKeys(raw, [
    "id", "version", "entityKind", "entityDimension", "scope", "ownerGeometryIds",
    "selector", "expectedCardinality", "topologyFingerprint",
  ], path, issues);
  if (raw.version !== "1.0") issues.push({ path: `${path}.version`, code: "enum", message: "must be selection version 1.0" });
  if (raw.entityKind !== "face") issues.push({ path: `${path}.entityKind`, code: "enum", message: "selection version 1.0 supports face entities only" });
  if (raw.entityDimension !== 2) issues.push({ path: `${path}.entityDimension`, code: "dimension", message: "face entities must have topological dimension 2" });
  if (!Number.isInteger(raw.expectedCardinality) || (raw.expectedCardinality as number) < 1 || (raw.expectedCardinality as number) > CANONICAL_MODEL_LIMITS.selectedEntityCardinality) {
    issues.push({ path: `${path}.expectedCardinality`, code: "range", message: `must be an integer from 1 through ${CANONICAL_MODEL_LIMITS.selectedEntityCardinality}` });
  }

  if (raw.scope === "geometry") {
    if (!Array.isArray(raw.ownerGeometryIds) || raw.ownerGeometryIds.length === 0) {
      issues.push({ path: `${path}.ownerGeometryIds`, code: "type", message: "geometry-scoped selections require a non-empty owner list" });
    } else {
      rejectOversizedArray(raw.ownerGeometryIds, `${path}.ownerGeometryIds`, CANONICAL_MODEL_LIMITS.ownersPerSelection, issues);
      const seen = new Set<string>();
      raw.ownerGeometryIds.forEach((id, index) => {
        const ownerPath = `${path}.ownerGeometryIds[${index}]`;
        const owner = geometryReference(id, ownerPath, geometryById, issues);
        if (typeof id === "string") {
          const key = id.toLowerCase();
          if (seen.has(key)) issues.push({ path: ownerPath, code: "inconsistent", message: "duplicates an earlier owner" });
          seen.add(key);
        }
        if (owner?.constructionOnly === true) {
          issues.push({ path: ownerPath, code: "inconsistent", message: "a topology selection cannot be owned by construction-only geometry" });
        }
        if (owner && geometryEntityDimension(owner, geometryById) !== 3) {
          issues.push({ path: ownerPath, code: "dimension", message: "a face selector must be owned by volumetric geometry" });
        }
      });
    }
  } else if (raw.scope === "computational_domain") {
    if (raw.ownerGeometryIds !== undefined) {
      issues.push({ path: `${path}.ownerGeometryIds`, code: "inconsistent", message: "must be omitted for a computational-domain selection" });
    }
  } else {
    issues.push({ path: `${path}.scope`, code: "enum", message: "must be geometry or computational_domain" });
  }

  const selector = isRecord(raw.selector) ? raw.selector : null;
  if (!selector || typeof selector.kind !== "string") {
    issues.push({ path: `${path}.selector`, code: "type", message: "must be a versioned selector object with kind" });
  } else if (selector.kind === "all_boundary_faces") {
    rejectUnknownKeys(selector, ["kind"], `${path}.selector`, issues);
  } else if (selector.kind === "axis_extremum") {
    rejectUnknownKeys(selector, ["kind", "axis", "extremum", "coordinateFrame", "tolerance"], `${path}.selector`, issues);
    if (!new Set(["x", "y", "z"]).has(String(selector.axis))) issues.push({ path: `${path}.selector.axis`, code: "enum", message: "must be x, y, or z" });
    if (selector.extremum !== "minimum" && selector.extremum !== "maximum") issues.push({ path: `${path}.selector.extremum`, code: "enum", message: "must be minimum or maximum" });
    if (selector.coordinateFrame !== "project") issues.push({ path: `${path}.selector.coordinateFrame`, code: "enum", message: "must be project" });
    const tolerance = isRecord(selector.tolerance) ? selector.tolerance : null;
    if (!tolerance) issues.push({ path: `${path}.selector.tolerance`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(tolerance, ["value", "unit"], `${path}.selector.tolerance`, issues);
      if (tolerance.unit !== "mm") issues.push({ path: `${path}.selector.tolerance.unit`, code: "unit", message: "must be mm" });
      validateScalar(tolerance.value, `${path}.selector.tolerance.value`, "length", parameters, issues, { positive: true });
    }
  } else if (selector.kind === "normal") {
    rejectUnknownKeys(selector, ["kind", "direction", "coordinateFrame", "angularTolerance"], `${path}.selector`, issues);
    validateUnitNumericVector(selector.direction, `${path}.selector.direction`, issues);
    if (selector.coordinateFrame !== "project") issues.push({ path: `${path}.selector.coordinateFrame`, code: "enum", message: "must be project" });
    const tolerance = isRecord(selector.angularTolerance) ? selector.angularTolerance : null;
    if (!tolerance) issues.push({ path: `${path}.selector.angularTolerance`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(tolerance, ["value", "unit"], `${path}.selector.angularTolerance`, issues);
      if (tolerance.unit !== "deg") issues.push({ path: `${path}.selector.angularTolerance.unit`, code: "unit", message: "must be deg" });
      const resolved = validateScalar(tolerance.value, `${path}.selector.angularTolerance.value`, "angle", parameters, issues, { positive: true });
      if (resolved !== undefined && resolved > 180) issues.push({ path: `${path}.selector.angularTolerance.value`, code: "range", message: "must not exceed 180 degrees" });
    }
  } else {
    rejectUnknownKeys(selector, ["kind"], `${path}.selector`, issues);
    issues.push({ path: `${path}.selector.kind`, code: "enum", message: "must be all_boundary_faces, axis_extremum, or normal" });
  }

  if (raw.topologyFingerprint !== undefined) {
    const fingerprint = isRecord(raw.topologyFingerprint) ? raw.topologyFingerprint : null;
    if (!fingerprint) issues.push({ path: `${path}.topologyFingerprint`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(fingerprint, ["algorithm", "digest"], `${path}.topologyFingerprint`, issues);
      if (fingerprint.algorithm !== "sha256") issues.push({ path: `${path}.topologyFingerprint.algorithm`, code: "enum", message: "must be sha256" });
      if (typeof fingerprint.digest !== "string" || !/^[0-9a-f]{64}$/.test(fingerprint.digest)) {
        issues.push({ path: `${path}.topologyFingerprint.digest`, code: "type", message: "must be a lowercase 64-character SHA-256 digest" });
      }
    }
  }
}

function selectionReference(
  value: unknown,
  path: string,
  selectionById: SelectionLookup,
  issues: CanonicalValidationIssue[],
): Record<string, unknown> | null {
  if (!validateIdentifier(value, path, issues)) return null;
  const entry = selectionById.get(value.toLowerCase());
  if (!entry) {
    issues.push({ path, code: "missing_reference", message: `unknown selection ${diagnostic(value)}` });
    return null;
  }
  const selection = entry.selection;
  if (selection.entityKind !== "face" || selection.entityDimension !== 2) {
    issues.push({ path, code: "dimension", message: "must reference a face selection of topological dimension 2" });
  }
  return selection;
}

function validateSelectionReferenceList(
  value: unknown,
  path: string,
  selectionById: SelectionLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!Array.isArray(value) || value.length === 0) {
    issues.push({ path, code: "type", message: "must be a non-empty array" });
    return;
  }
  rejectOversizedArray(value, path, CANONICAL_MODEL_LIMITS.referencesPerStudy, issues);
  const seen = new Set<string>();
  value.forEach((id, index) => {
    selectionReference(id, `${path}[${index}]`, selectionById, issues);
    if (typeof id === "string") {
      const key = id.toLowerCase();
      if (seen.has(key)) issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: "duplicates an earlier target" });
      seen.add(key);
    }
  });
}

function validatePortCommon(
  raw: Record<string, unknown>,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  selectionById: SelectionLookup,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  const hasSheet = raw.sheetGeometryId !== undefined;
  const hasSelection = raw.apertureSelectionId !== undefined;
  if (hasSheet === hasSelection) {
    issues.push({ path, code: "inconsistent", message: "must declare exactly one of sheetGeometryId or apertureSelectionId" });
  }
  if (hasSheet) {
    const sheet = geometryReference(raw.sheetGeometryId, `${path}.sheetGeometryId`, geometryById, issues);
    const definition = sheet && isRecord(sheet.definition) ? sheet.definition : null;
    if (definition?.primitive !== "sheet") {
      issues.push({ path: `${path}.sheetGeometryId`, code: "inconsistent", message: "a legacy port aperture must reference a finite sheet primitive" });
    }
    if (sheet?.constructionOnly === true) {
      issues.push({ path: `${path}.sheetGeometryId`, code: "inconsistent", message: "a port aperture cannot target construction-only geometry" });
    }
  }
  if (hasSelection) {
    const selection = selectionReference(raw.apertureSelectionId, `${path}.apertureSelectionId`, selectionById, issues);
    if (selection && selection.expectedCardinality !== 1) {
      issues.push({ path: `${path}.apertureSelectionId`, code: "inconsistent", message: "a port aperture selection must have expectedCardinality 1" });
    }
  }
  const impedance = isRecord(raw.referenceImpedance) ? raw.referenceImpedance : null;
  if (!impedance) issues.push({ path: `${path}.referenceImpedance`, code: "type", message: "must be an object" });
  else {
    rejectUnknownKeys(impedance, ["value", "unit"], `${path}.referenceImpedance`, issues);
    if (impedance.unit !== "ohm") issues.push({ path: `${path}.referenceImpedance.unit`, code: "unit", message: "must be ohm" });
    validateScalar(impedance.value, `${path}.referenceImpedance.value`, "impedance", parameters, issues, { positive: true });
  }
  if (raw.drivePower !== undefined) {
    const power = isRecord(raw.drivePower) ? raw.drivePower : null;
    if (!power) issues.push({ path: `${path}.drivePower`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(power, ["value", "unit"], `${path}.drivePower`, issues);
      if (power.unit !== "W") issues.push({ path: `${path}.drivePower.unit`, code: "unit", message: "must be W" });
      validateScalar(power.value, `${path}.drivePower.value`, "power", parameters, issues, { positive: true });
    }
  }
  if (raw.phase !== undefined) {
    const phase = isRecord(raw.phase) ? raw.phase : null;
    if (!phase) issues.push({ path: `${path}.phase`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(phase, ["value", "unit"], `${path}.phase`, issues);
      if (phase.unit !== "deg") issues.push({ path: `${path}.phase.unit`, code: "unit", message: "must be deg" });
      validateScalar(phase.value, `${path}.phase.value`, "angle", parameters, issues);
    }
  }
}

function validateExcitation(
  raw: unknown,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  selectionById: SelectionLookup,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!isRecord(raw) || typeof raw.kind !== "string") {
    issues.push({ path, code: "type", message: "must be an excitation object with kind" });
    return;
  }
  if (raw.kind === "plane_wave") {
    rejectUnknownKeys(raw, ["id", "kind", "propagationDirection", "polarization", "amplitude", "phase"], path, issues);
    const direction = validateUnitNumericVector(raw.propagationDirection, `${path}.propagationDirection`, issues);
    const polarization = validateUnitNumericVector(raw.polarization, `${path}.polarization`, issues);
    if (direction && polarization) {
      const dot = direction.reduce((sum, entry, index) => sum + entry * polarization[index]!, 0);
      if (Math.abs(dot) > 1e-9) issues.push({ path: `${path}.polarization`, code: "inconsistent", message: "must be orthogonal to propagationDirection" });
    }
    const amplitude = isRecord(raw.amplitude) ? raw.amplitude : null;
    if (!amplitude) issues.push({ path: `${path}.amplitude`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(amplitude, ["value", "unit"], `${path}.amplitude`, issues);
      if (amplitude.unit !== "V/m") issues.push({ path: `${path}.amplitude.unit`, code: "unit", message: "must be V/m" });
      validateScalar(amplitude.value, `${path}.amplitude.value`, "electric_field", parameters, issues, { positive: true });
    }
    const phase = isRecord(raw.phase) ? raw.phase : null;
    if (!phase) issues.push({ path: `${path}.phase`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(phase, ["value", "unit"], `${path}.phase`, issues);
      if (phase.unit !== "deg") issues.push({ path: `${path}.phase.unit`, code: "unit", message: "must be deg" });
      validateScalar(phase.value, `${path}.phase.value`, "angle", parameters, issues);
    }
    return;
  }
  if (raw.kind !== "lumped_port" && raw.kind !== "wave_port" && raw.kind !== "floquet_port") {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be plane_wave, lumped_port, wave_port, or floquet_port" });
    return;
  }
  validatePortCommon(raw, path, geometryById, selectionById, parameters, issues);
  if (raw.kind === "lumped_port") {
    rejectUnknownKeys(raw, ["id", "kind", "sheetGeometryId", "apertureSelectionId", "referenceImpedance", "drivePower", "phase", "integrationLine"], path, issues);
    const line = isRecord(raw.integrationLine) ? raw.integrationLine : null;
    if (!line) issues.push({ path: `${path}.integrationLine`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(line, ["start", "end", "unit"], `${path}.integrationLine`, issues);
      if (line.unit !== "mm") issues.push({ path: `${path}.integrationLine.unit`, code: "unit", message: "must be mm" });
      validateVector(line.start, 3, `${path}.integrationLine.start`, "length", parameters, issues);
      validateVector(line.end, 3, `${path}.integrationLine.end`, "length", parameters, issues);
      if (Array.isArray(line.start) && Array.isArray(line.end) && line.start.length === 3 && line.end.length === 3) {
        const end = line.end;
        const identical = line.start.every((entry, index) => resolveScalarFromLookup(entry, parameters) === resolveScalarFromLookup(end[index], parameters));
        if (identical) issues.push({ path: `${path}.integrationLine`, code: "range", message: "start and end must differ" });
      }
    }
  } else {
    rejectUnknownKeys(
      raw,
      raw.kind === "wave_port"
        ? ["id", "kind", "sheetGeometryId", "apertureSelectionId", "referenceImpedance", "drivePower", "phase", "modeCount", "propagationDirection"]
        : ["id", "kind", "sheetGeometryId", "apertureSelectionId", "referenceImpedance", "drivePower", "phase", "modes", "propagationDirection"],
      path,
      issues,
    );
    validateUnitNumericVector(raw.propagationDirection, `${path}.propagationDirection`, issues);
    if (raw.kind === "wave_port" && (!Number.isInteger(raw.modeCount) || (raw.modeCount as number) < 1 || (raw.modeCount as number) > 100)) {
      issues.push({ path: `${path}.modeCount`, code: "range", message: "must be an integer from 1 through 100" });
    }
    if (raw.kind === "floquet_port") {
      if (!Array.isArray(raw.modes) || raw.modes.length === 0 || raw.modes.some((mode) => mode !== "TE" && mode !== "TM")) {
        issues.push({ path: `${path}.modes`, code: "enum", message: "must be a non-empty subset of TE and TM" });
      } else if (new Set(raw.modes).size !== raw.modes.length) {
        issues.push({ path: `${path}.modes`, code: "inconsistent", message: "must not contain duplicate modes" });
      }
    }
  }
}

function resolveScalarFromLookup(value: unknown, parameters: ParameterLookup): number | undefined {
  if (isFiniteNumber(value)) return value;
  if (isRecord(value) && typeof value.parameterId === "string") return parameters.get(value.parameterId.toLowerCase())?.value;
  return undefined;
}

function validateBoundary(
  raw: unknown,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  selectionById: SelectionLookup,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!isRecord(raw) || typeof raw.kind !== "string") {
    issues.push({ path, code: "type", message: "must be a boundary object with kind" });
    return;
  }
  if (raw.kind === "pec" || raw.kind === "pmc" || raw.kind === "radiation") {
    rejectUnknownKeys(raw, ["id", "kind", "targetGeometryIds", "targetSelectionIds"], path, issues);
    const hasGeometry = raw.targetGeometryIds !== undefined;
    const hasSelections = raw.targetSelectionIds !== undefined;
    if (hasGeometry === hasSelections) issues.push({ path, code: "inconsistent", message: "must declare exactly one of targetGeometryIds or targetSelectionIds" });
    if (hasGeometry) validateGeometryReferenceList(raw.targetGeometryIds, `${path}.targetGeometryIds`, geometryById, issues, { surfaceOnly: true, forbidConstructionOnly: true });
    if (hasSelections) validateSelectionReferenceList(raw.targetSelectionIds, `${path}.targetSelectionIds`, selectionById, issues);
  } else if (raw.kind === "pml") {
    rejectUnknownKeys(raw, ["id", "kind", "targetGeometryIds", "targetSelectionIds", "layers"], path, issues);
    const hasGeometry = raw.targetGeometryIds !== undefined;
    const hasSelections = raw.targetSelectionIds !== undefined;
    if (hasGeometry === hasSelections) issues.push({ path, code: "inconsistent", message: "must declare exactly one of targetGeometryIds or targetSelectionIds" });
    if (hasGeometry) validateGeometryReferenceList(raw.targetGeometryIds, `${path}.targetGeometryIds`, geometryById, issues, { volumeOnly: true, forbidConstructionOnly: true });
    if (hasSelections) validateSelectionReferenceList(raw.targetSelectionIds, `${path}.targetSelectionIds`, selectionById, issues);
    if (!Number.isInteger(raw.layers) || (raw.layers as number) < 1 || (raw.layers as number) > 100) {
      issues.push({ path: `${path}.layers`, code: "range", message: "must be an integer from 1 through 100" });
    }
  } else if (raw.kind === "periodic") {
    rejectUnknownKeys(raw, ["id", "kind", "primaryGeometryId", "secondaryGeometryId", "primarySelectionId", "secondarySelectionId", "phaseShift"], path, issues);
    const hasAnyGeometry = raw.primaryGeometryId !== undefined || raw.secondaryGeometryId !== undefined;
    const hasAnySelection = raw.primarySelectionId !== undefined || raw.secondarySelectionId !== undefined;
    if (hasAnyGeometry === hasAnySelection) {
      issues.push({ path, code: "inconsistent", message: "must declare exactly one complete geometry pair or selection pair" });
    }
    if (hasAnyGeometry) {
      if (raw.primaryGeometryId === undefined || raw.secondaryGeometryId === undefined) {
        issues.push({ path, code: "inconsistent", message: "periodic geometry form requires both primaryGeometryId and secondaryGeometryId" });
      }
      const primary = geometryReference(raw.primaryGeometryId, `${path}.primaryGeometryId`, geometryById, issues);
      const secondary = geometryReference(raw.secondaryGeometryId, `${path}.secondaryGeometryId`, geometryById, issues);
      for (const [node, targetPath] of [[primary, `${path}.primaryGeometryId`], [secondary, `${path}.secondaryGeometryId`]] as const) {
        const definition = node && isRecord(node.definition) ? node.definition : null;
        if (definition?.primitive !== "sheet" && definition?.primitive !== "plane") {
          issues.push({ path: targetPath, code: "inconsistent", message: "legacy periodic target must be an explicit sheet or plane primitive" });
        }
        if (node?.constructionOnly === true) issues.push({ path: targetPath, code: "inconsistent", message: "periodic targets cannot be construction-only geometry" });
      }
      if (typeof raw.primaryGeometryId === "string" && typeof raw.secondaryGeometryId === "string" && raw.primaryGeometryId.toLowerCase() === raw.secondaryGeometryId.toLowerCase()) {
        issues.push({ path, code: "inconsistent", message: "periodic primary and secondary targets must differ" });
      }
    }
    if (hasAnySelection) {
      if (raw.primarySelectionId === undefined || raw.secondarySelectionId === undefined) {
        issues.push({ path, code: "inconsistent", message: "periodic selection form requires both primarySelectionId and secondarySelectionId" });
      }
      const primary = selectionReference(raw.primarySelectionId, `${path}.primarySelectionId`, selectionById, issues);
      const secondary = selectionReference(raw.secondarySelectionId, `${path}.secondarySelectionId`, selectionById, issues);
      if (typeof raw.primarySelectionId === "string" && typeof raw.secondarySelectionId === "string" && raw.primarySelectionId.toLowerCase() === raw.secondarySelectionId.toLowerCase()) {
        issues.push({ path, code: "inconsistent", message: "periodic primary and secondary selections must differ" });
      }
      if (primary && secondary && primary.expectedCardinality !== secondary.expectedCardinality) {
        issues.push({ path, code: "inconsistent", message: "periodic selection pairs must have equal expectedCardinality" });
      }
    }
    const phase = isRecord(raw.phaseShift) ? raw.phaseShift : null;
    if (!phase) issues.push({ path: `${path}.phaseShift`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(phase, ["value", "unit"], `${path}.phaseShift`, issues);
      if (phase.unit !== "deg") issues.push({ path: `${path}.phaseShift.unit`, code: "unit", message: "must be deg" });
      validateScalar(phase.value, `${path}.phaseShift.value`, "angle", parameters, issues);
    }
  } else if (raw.kind === "impedance") {
    rejectUnknownKeys(raw, ["id", "kind", "targetGeometryIds", "targetSelectionIds", "surfaceImpedance"], path, issues);
    const hasGeometry = raw.targetGeometryIds !== undefined;
    const hasSelections = raw.targetSelectionIds !== undefined;
    if (hasGeometry === hasSelections) issues.push({ path, code: "inconsistent", message: "must declare exactly one of targetGeometryIds or targetSelectionIds" });
    if (hasGeometry) validateGeometryReferenceList(raw.targetGeometryIds, `${path}.targetGeometryIds`, geometryById, issues, { surfaceOnly: true, forbidConstructionOnly: true });
    if (hasSelections) validateSelectionReferenceList(raw.targetSelectionIds, `${path}.targetSelectionIds`, selectionById, issues);
    const impedance = isRecord(raw.surfaceImpedance) ? raw.surfaceImpedance : null;
    if (!impedance) issues.push({ path: `${path}.surfaceImpedance`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(impedance, ["real", "imaginary", "unit"], `${path}.surfaceImpedance`, issues);
      if (impedance.unit !== "ohm") issues.push({ path: `${path}.surfaceImpedance.unit`, code: "unit", message: "must be ohm" });
      validateScalar(impedance.real, `${path}.surfaceImpedance.real`, "impedance", parameters, issues, { nonNegative: true });
      validateScalar(impedance.imaginary, `${path}.surfaceImpedance.imaginary`, "impedance", parameters, issues);
    }
  } else {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be pec, pmc, radiation, pml, periodic, or impedance" });
  }
}

function validateUniqueResolvedSamples(
  values: unknown[],
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (values.length > 1_000_000) {
    issues.push({ path: `${path}.values`, code: "range", message: "exceeds the 1,000,000-sample safety limit" });
    return;
  }
  const resolved = values.map((entry) => resolveScalarFromLookup(entry, parameters));
  if (!resolved.some((entry) => entry === undefined) && new Set(resolved).size !== resolved.length) {
    issues.push({ path: `${path}.values`, code: "inconsistent", message: "contains duplicate resolved sample values" });
  }
}

function validateTimeSampling(
  value: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!isRecord(value)) {
    issues.push({ path, code: "type", message: "must be a time sampling object" });
    return;
  }
  if (value.unit !== "ns") issues.push({ path: `${path}.unit`, code: "unit", message: "must be ns" });
  if (value.kind === "single") {
    rejectUnknownKeys(value, ["kind", "value", "unit"], path, issues);
    validateScalar(value.value, `${path}.value`, "time", parameters, issues, { nonNegative: true });
  } else if (value.kind === "list") {
    rejectUnknownKeys(value, ["kind", "values", "unit"], path, issues);
    if (!Array.isArray(value.values) || value.values.length === 0) issues.push({ path: `${path}.values`, code: "type", message: "must be a non-empty array" });
    else {
      value.values.forEach((entry, index) => validateScalar(entry, `${path}.values[${index}]`, "time", parameters, issues, { nonNegative: true }));
      validateUniqueResolvedSamples(value.values, path, parameters, issues);
    }
  } else if (value.kind === "linear") {
    rejectUnknownKeys(value, ["kind", "start", "stop", "points", "unit"], path, issues);
    const start = validateScalar(value.start, `${path}.start`, "time", parameters, issues, { nonNegative: true });
    const stop = validateScalar(value.stop, `${path}.stop`, "time", parameters, issues, { positive: true });
    if (!Number.isInteger(value.points) || (value.points as number) < 2 || (value.points as number) > 1_000_000) issues.push({ path: `${path}.points`, code: "range", message: "must be an integer from 2 through 1,000,000" });
    if (start !== undefined && stop !== undefined && start >= stop) issues.push({ path, code: "range", message: "start must be below stop" });
  } else {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be single, list, or linear" });
  }
}

function validateAngularSampling(
  value: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
  limits: [number, number],
): void {
  if (!isRecord(value)) {
    issues.push({ path, code: "type", message: "must be an angular sampling object" });
    return;
  }
  if (value.unit !== "deg") issues.push({ path: `${path}.unit`, code: "unit", message: "must be deg" });
  const check = (entry: unknown, entryPath: string): number | undefined => {
    const resolved = validateScalar(entry, entryPath, "angle", parameters, issues);
    if (resolved !== undefined && (resolved < limits[0] || resolved > limits[1])) {
      issues.push({ path: entryPath, code: "range", message: `must be within [${limits[0]}, ${limits[1]}] deg` });
    }
    return resolved;
  };
  if (value.kind === "single") {
    rejectUnknownKeys(value, ["kind", "value", "unit"], path, issues);
    check(value.value, `${path}.value`);
  } else if (value.kind === "list") {
    rejectUnknownKeys(value, ["kind", "values", "unit"], path, issues);
    if (!Array.isArray(value.values) || value.values.length === 0) issues.push({ path: `${path}.values`, code: "type", message: "must be a non-empty array" });
    else {
      value.values.forEach((entry, index) => check(entry, `${path}.values[${index}]`));
      validateUniqueResolvedSamples(value.values, path, parameters, issues);
    }
  } else if (value.kind === "linear") {
    rejectUnknownKeys(value, ["kind", "start", "stop", "points", "unit"], path, issues);
    const start = check(value.start, `${path}.start`);
    const stop = check(value.stop, `${path}.stop`);
    if (!Number.isInteger(value.points) || (value.points as number) < 2 || (value.points as number) > 1_000_000) issues.push({ path: `${path}.points`, code: "range", message: "must be an integer from 2 through 1,000,000" });
    if (start !== undefined && stop !== undefined && start >= stop) issues.push({ path, code: "range", message: "start must be below stop" });
  } else {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be single, list, or linear" });
  }
}

function validateFieldMonitor(
  raw: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (!isRecord(raw) || typeof raw.kind !== "string") {
    issues.push({ path, code: "type", message: "must be a field monitor object with kind" });
    return;
  }
  if (raw.kind === "near_field") {
    rejectUnknownKeys(raw, ["id", "kind", "fields", "components", "grid", "sampling", "complexRepresentation"], path, issues);
    if (!Array.isArray(raw.fields) || raw.fields.length === 0 || raw.fields.some((entry) => entry !== "E" && entry !== "H")) {
      issues.push({ path: `${path}.fields`, code: "enum", message: "must be a non-empty subset of E and H" });
    } else if (new Set(raw.fields).size !== raw.fields.length) {
      issues.push({ path: `${path}.fields`, code: "inconsistent", message: "must not contain duplicates" });
    }
    const components = new Set(["x", "y", "z", "magnitude"]);
    if (!Array.isArray(raw.components) || raw.components.length === 0 || raw.components.some((entry) => !components.has(String(entry)))) {
      issues.push({ path: `${path}.components`, code: "enum", message: "must be a non-empty subset of x, y, z, magnitude" });
    } else if (new Set(raw.components).size !== raw.components.length) {
      issues.push({ path: `${path}.components`, code: "inconsistent", message: "must not contain duplicates" });
    }
    const grid = isRecord(raw.grid) ? raw.grid : null;
    if (!grid) issues.push({ path: `${path}.grid`, code: "type", message: "must be an axis-aligned Cartesian grid" });
    else {
      rejectUnknownKeys(grid, ["origin", "spacing", "counts", "unit"], `${path}.grid`, issues);
      if (grid.unit !== "mm") issues.push({ path: `${path}.grid.unit`, code: "unit", message: "must be mm" });
      validateVector(grid.origin, 3, `${path}.grid.origin`, "length", parameters, issues);
      validateVector(grid.spacing, 3, `${path}.grid.spacing`, "length", parameters, issues, { positive: true });
      if (!Array.isArray(grid.counts) || grid.counts.length !== 3 || grid.counts.some((entry) => !Number.isInteger(entry) || entry < 1)) {
        issues.push({ path: `${path}.grid.counts`, code: "range", message: "must contain three positive integers" });
      } else if (grid.counts.reduce((product, entry) => product * entry, 1) > 10_000_000) {
        issues.push({ path: `${path}.grid.counts`, code: "range", message: "grid exceeds the 10,000,000-point safety limit" });
      }
    }
    const sampling = isRecord(raw.sampling) ? raw.sampling : null;
    if (!sampling) issues.push({ path: `${path}.sampling`, code: "type", message: "must be an object" });
    else if (sampling.domain === "frequency") {
      rejectUnknownKeys(sampling, ["domain", "frequencies"], `${path}.sampling`, issues);
      validateFrequencySampling(sampling.frequencies, `${path}.sampling.frequencies`, parameters, issues);
    } else if (sampling.domain === "time") {
      rejectUnknownKeys(sampling, ["domain", "times"], `${path}.sampling`, issues);
      validateTimeSampling(sampling.times, `${path}.sampling.times`, parameters, issues);
    }
    else issues.push({ path: `${path}.sampling.domain`, code: "enum", message: "must be frequency or time" });
    if (raw.complexRepresentation !== "real_imag" && raw.complexRepresentation !== "magnitude_phase") {
      issues.push({ path: `${path}.complexRepresentation`, code: "enum", message: "must be real_imag or magnitude_phase" });
    }
  } else if (raw.kind === "near_field_native_plane") {
    rejectUnknownKeys(
      raw,
      ["id", "kind", "fields", "position", "normal", "unit", "coordinateFrame", "samplingGrid", "sampling"],
      path,
      issues,
    );
    if (!Array.isArray(raw.fields) || raw.fields.length === 0 || raw.fields.some((entry) => entry !== "E" && entry !== "H")) {
      issues.push({ path: `${path}.fields`, code: "enum", message: "must be a non-empty subset of E and H" });
    } else if (new Set(raw.fields).size !== raw.fields.length) {
      issues.push({ path: `${path}.fields`, code: "inconsistent", message: "must not contain duplicates" });
    }
    validateVector(raw.position, 3, `${path}.position`, "length", parameters, issues);
    validateUnitNumericVector(raw.normal, `${path}.normal`, issues);
    if (raw.unit !== "mm") issues.push({ path: `${path}.unit`, code: "unit", message: "must be mm" });
    if (raw.coordinateFrame !== "project") issues.push({ path: `${path}.coordinateFrame`, code: "enum", message: "must be project" });
    if (raw.samplingGrid !== "solver_native") issues.push({ path: `${path}.samplingGrid`, code: "enum", message: "must be solver_native" });
    const sampling = isRecord(raw.sampling) ? raw.sampling : null;
    if (!sampling) {
      issues.push({ path: `${path}.sampling`, code: "type", message: "must be a frequency-sampling object" });
    } else {
      rejectUnknownKeys(sampling, ["domain", "frequencies"], `${path}.sampling`, issues);
      if (sampling.domain !== "frequency") issues.push({ path: `${path}.sampling.domain`, code: "enum", message: "must be frequency" });
      validateFrequencySampling(sampling.frequencies, `${path}.sampling.frequencies`, parameters, issues);
    }
  } else if (raw.kind === "far_field") {
    rejectUnknownKeys(raw, ["id", "kind", "theta", "phi", "frequencies", "polarization", "quantity", "normalization"], path, issues);
    validateAngularSampling(raw.theta, `${path}.theta`, parameters, issues, [0, 180]);
    validateAngularSampling(raw.phi, `${path}.phi`, parameters, issues, [-360, 360]);
    validateFrequencySampling(raw.frequencies, `${path}.frequencies`, parameters, issues);
    if (!new Set(["total", "theta", "phi", "rhcp", "lhcp"]).has(String(raw.polarization))) {
      issues.push({ path: `${path}.polarization`, code: "enum", message: "is not a canonical far-field polarization" });
    }
    if (!new Set(["electric_field", "directivity", "gain", "realized_gain"]).has(String(raw.quantity))) {
      issues.push({ path: `${path}.quantity`, code: "enum", message: "is not a canonical far-field quantity" });
    }
    if (raw.normalization !== "absolute" && raw.normalization !== "normalized") {
      issues.push({ path: `${path}.normalization`, code: "enum", message: "must be absolute or normalized" });
    }
  } else {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be near_field, near_field_native_plane, or far_field" });
  }
}

function validateDefinitionReferences(
  value: unknown,
  path: string,
  definitions: Map<string, Record<string, unknown>>,
  label: string,
  issues: CanonicalValidationIssue[],
): void {
  if (!Array.isArray(value)) {
    issues.push({ path, code: "type", message: "must be an array" });
    return;
  }
  rejectOversizedArray(value, path, CANONICAL_MODEL_LIMITS.referencesPerStudy, issues);
  const seen = new Set<string>();
  value.forEach((id, index) => {
    if (!validateIdentifier(id, `${path}[${index}]`, issues)) return;
    const key = id.toLowerCase();
    if (!definitions.has(key)) issues.push({ path: `${path}[${index}]`, code: "missing_reference", message: `unknown ${label} ${diagnostic(id)}` });
    if (seen.has(key)) issues.push({ path: `${path}[${index}]`, code: "inconsistent", message: `duplicates an earlier ${label}` });
    seen.add(key);
  });
}

function samplingBounds(
  value: unknown,
  parameters: ParameterLookup,
): [number, number] | null {
  if (!isRecord(value)) return null;
  if (value.kind === "single") {
    const resolved = resolveScalarFromLookup(value.value, parameters);
    return resolved === undefined ? null : [resolved, resolved];
  }
  if (value.kind === "list" && Array.isArray(value.values)) {
    const resolved = value.values.map((entry) => resolveScalarFromLookup(entry, parameters));
    if (resolved.length === 0 || resolved.some((entry) => entry === undefined)) return null;
    return [Math.min(...resolved as number[]), Math.max(...resolved as number[])];
  }
  if (value.kind === "linear" || value.kind === "log") {
    const start = resolveScalarFromLookup(value.start, parameters);
    const stop = resolveScalarFromLookup(value.stop, parameters);
    return start === undefined || stop === undefined ? null : [start, stop];
  }
  return null;
}

function ensureBoundsWithin(
  inner: [number, number] | null,
  outer: [number, number] | null,
  path: string,
  label: string,
  issues: CanonicalValidationIssue[],
): void {
  if (inner && outer && (inner[0] < outer[0] || inner[1] > outer[1])) {
    issues.push({ path, code: "inconsistent", message: `${label} [${inner.join(", ")}] lies outside study range [${outer.join(", ")}]` });
  }
}

function validateStudyOutputDefinitions(
  study: Record<string, unknown>,
  path: string,
  geometryById: Map<string, { node: Record<string, unknown>; index: number }>,
  selectionById: SelectionLookup,
  materialById: Map<string, Record<string, unknown>>,
  excitationById: Map<string, Record<string, unknown>>,
  boundaryById: Map<string, Record<string, unknown>>,
  monitorById: Map<string, Record<string, unknown>>,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  const outputs = new Set(Array.isArray(study.outputs) ? study.outputs.filter((entry): entry is string => typeof entry === "string") : []);
  const excitationIds = Array.isArray(study.excitationIds) ? study.excitationIds.filter((entry): entry is string => typeof entry === "string") : [];
  const boundaryIds = Array.isArray(study.boundaryIds) ? study.boundaryIds.filter((entry): entry is string => typeof entry === "string") : [];
  const monitorIds = Array.isArray(study.monitorIds) ? study.monitorIds.filter((entry): entry is string => typeof entry === "string") : [];
  const monitors = monitorIds.map((id) => monitorById.get(id.toLowerCase())).filter((entry): entry is Record<string, unknown> => entry !== undefined);
  const excitations = excitationIds.map((id) => excitationById.get(id.toLowerCase())).filter((entry): entry is Record<string, unknown> => entry !== undefined);
  const hasPort = excitations.some((entry) => entry.kind === "lumped_port" || entry.kind === "wave_port" || entry.kind === "floquet_port");
  if (outputs.has("s_parameters") && !hasPort) {
    issues.push({ path: `${path}.outputs`, code: "inconsistent", message: "s_parameters requires at least one referenced port excitation" });
  }
  const nearMonitors = monitors.filter(
    (entry) => entry.kind === "near_field" || entry.kind === "near_field_native_plane",
  );
  const hasNearE = nearMonitors.some((entry) => Array.isArray(entry.fields) && entry.fields.includes("E"));
  const hasNearH = nearMonitors.some((entry) => Array.isArray(entry.fields) && entry.fields.includes("H"));
  const hasFar = monitors.some((entry) => entry.kind === "far_field");
  if (outputs.has("near_field_e") && !hasNearE) issues.push({ path: `${path}.monitorIds`, code: "inconsistent", message: "near_field_e requires a referenced near-field E monitor" });
  if (outputs.has("near_field_h") && !hasNearH) issues.push({ path: `${path}.monitorIds`, code: "inconsistent", message: "near_field_h requires a referenced near-field H monitor" });
  if (outputs.has("far_field") && !hasFar) issues.push({ path: `${path}.monitorIds`, code: "inconsistent", message: "far_field requires a referenced far-field monitor" });
  for (const monitor of monitors) {
    if (monitor.kind === "near_field" || monitor.kind === "near_field_native_plane") {
      const fields = Array.isArray(monitor.fields) ? monitor.fields : [];
      if (fields.includes("E") && !outputs.has("near_field_e")) issues.push({ path: `${path}.outputs`, code: "inconsistent", message: `near-field E monitor ${diagnostic(monitor.id)} is referenced but near_field_e is not requested` });
      if (fields.includes("H") && !outputs.has("near_field_h")) issues.push({ path: `${path}.outputs`, code: "inconsistent", message: `near-field H monitor ${diagnostic(monitor.id)} is referenced but near_field_h is not requested` });
      const sampling = isRecord(monitor.sampling) ? monitor.sampling : null;
      if (study.kind === "frequency_domain_em" && sampling?.domain !== "frequency") issues.push({ path: `${path}.monitorIds`, code: "inconsistent", message: `monitor ${diagnostic(monitor.id)} must use frequency sampling for a frequency-domain study` });
      if (study.kind === "time_domain_em" && sampling?.domain !== "time") issues.push({ path: `${path}.monitorIds`, code: "inconsistent", message: `monitor ${diagnostic(monitor.id)} must use time sampling for a time-domain study` });
      if (sampling?.domain === "frequency") ensureBoundsWithin(samplingBounds(sampling.frequencies, parameters), samplingBounds(study.frequencies, parameters), `${path}.monitorIds`, `monitor ${diagnostic(monitor.id)} frequency range`, issues);
      if (sampling?.domain === "time" && isRecord(study.duration)) {
        const duration = resolveScalarFromLookup(study.duration.value, parameters);
        ensureBoundsWithin(samplingBounds(sampling.times, parameters), duration === undefined ? null : [0, duration], `${path}.monitorIds`, `monitor ${diagnostic(monitor.id)} time range`, issues);
      }
    } else if (monitor.kind === "far_field") {
      if (!outputs.has("far_field")) issues.push({ path: `${path}.outputs`, code: "inconsistent", message: `far-field monitor ${diagnostic(monitor.id)} is referenced but far_field is not requested` });
      if (study.kind === "frequency_domain_em") ensureBoundsWithin(samplingBounds(monitor.frequencies, parameters), samplingBounds(study.frequencies, parameters), `${path}.monitorIds`, `monitor ${diagnostic(monitor.id)} frequency range`, issues);
    }
  }

  const selectedGeometry = new Set(Array.isArray(study.geometryIds)
    ? study.geometryIds.filter((entry): entry is string => typeof entry === "string").map((entry) => entry.toLowerCase())
    : []);
  const requiredTargets: Array<{ id: unknown; owner: string }> = [];
  const addSelectionOwners = (selectionId: unknown, owner: string): void => {
    if (typeof selectionId !== "string") return;
    const selection = selectionById.get(selectionId.toLowerCase())?.selection;
    if (selection?.scope === "geometry" && Array.isArray(selection.ownerGeometryIds)) {
      selection.ownerGeometryIds.forEach((id) => requiredTargets.push({ id, owner }));
    }
  };
  for (const excitation of excitations) {
    if (excitation.kind !== "plane_wave") {
      if (excitation.sheetGeometryId !== undefined) requiredTargets.push({ id: excitation.sheetGeometryId, owner: String(excitation.id) });
      addSelectionOwners(excitation.apertureSelectionId, String(excitation.id));
    }
  }
  for (const boundaryId of boundaryIds) {
    const boundary = boundaryById.get(boundaryId.toLowerCase());
    if (!boundary) continue;
    if (Array.isArray(boundary.targetGeometryIds)) boundary.targetGeometryIds.forEach((id) => requiredTargets.push({ id, owner: String(boundary.id) }));
    if (Array.isArray(boundary.targetSelectionIds)) boundary.targetSelectionIds.forEach((id) => addSelectionOwners(id, String(boundary.id)));
    if (boundary.kind === "periodic") {
      if (boundary.primaryGeometryId !== undefined) requiredTargets.push({ id: boundary.primaryGeometryId, owner: String(boundary.id) });
      if (boundary.secondaryGeometryId !== undefined) requiredTargets.push({ id: boundary.secondaryGeometryId, owner: String(boundary.id) });
      addSelectionOwners(boundary.primarySelectionId, String(boundary.id));
      addSelectionOwners(boundary.secondarySelectionId, String(boundary.id));
    }
  }
  for (const target of requiredTargets) {
    if (typeof target.id === "string" && !selectedGeometry.has(target.id.toLowerCase())) {
      issues.push({ path: `${path}.geometryIds`, code: "inconsistent", message: `must include geometry ${diagnostic(target.id)} referenced by ${diagnostic(target.owner)}` });
    }
  }
  const functionalSurfaceTargets = new Set(requiredTargets
    .map((target) => typeof target.id === "string" ? target.id.toLowerCase() : "")
    .filter(Boolean));
  for (const geometryId of selectedGeometry) {
    const node = geometryById.get(geometryId)?.node;
    if (!node || node.constructionOnly === true) continue;
    const definition = isRecord(node.definition) ? node.definition : null;
    const isSurface = definition?.primitive === "sheet" || definition?.primitive === "plane";
    if (typeof node.materialId !== "string" && (!isSurface || !functionalSurfaceTargets.has(geometryId))) {
      issues.push({
        path: `${path}.geometryIds`,
        code: "inconsistent",
        message: `study-visible geometry ${diagnostic(node.id)} requires an explicit materialId${node.kind === "boolean" ? " on the boolean result" : ""}`,
      });
    }
    const material = typeof node.materialId === "string" ? materialById.get(node.materialId.toLowerCase()) : undefined;
    const em = material && isRecord(material.electromagnetic) ? material.electromagnetic : null;
    const validity = em && isRecord(em.frequencyValidity) ? em.frequencyValidity : null;
    if (study.kind === "frequency_domain_em" && validity) {
      const materialBounds: [number, number] | null = (() => {
        const minimum = resolveScalarFromLookup(validity.minimum, parameters);
        const maximum = resolveScalarFromLookup(validity.maximum, parameters);
        return minimum === undefined || maximum === undefined ? null : [minimum, maximum];
      })();
      ensureBoundsWithin(
        samplingBounds(study.frequencies, parameters),
        materialBounds,
        `${path}.frequencies`,
        `study range for material ${diagnostic(material?.id)}`,
        issues,
      );
    }
  }
}

/** Validate the complete canonical model without mutating it. */
export function validateCanonicalSimulationModel(value: unknown): CanonicalValidationIssue[] {
  const issues: CanonicalValidationIssue[] = [];
  if (!isRecord(value)) return [{ path: "$", code: "type", message: "must be an object" }];
  rejectUnknownKeys(value, ["schema", "id", "units", "coordinateSystem", "parameters", "materials", "geometry", "selections", "excitations", "boundaries", "monitors", "studies"], "$", issues);

  const schema = isRecord(value.schema) ? value.schema : null;
  if (!schema || schema.name !== CANONICAL_SIMULATION_SCHEMA_NAME || schema.version !== CANONICAL_SIMULATION_SCHEMA_VERSION) {
    issues.push({ path: "$.schema", code: "enum", message: `must be ${CANONICAL_SIMULATION_SCHEMA_NAME}/${CANONICAL_SIMULATION_SCHEMA_VERSION}` });
  }
  if (schema) rejectUnknownKeys(schema, ["name", "version"], "$.schema", issues);
  const expectedUnits = CANONICAL_UNITS as Record<string, string>;
  const units = isRecord(value.units) ? value.units : null;
  if (!units || Object.entries(expectedUnits).some(([key, unit]) => units[key] !== unit)) {
    issues.push({ path: "$.units", code: "unit", message: `must be exactly ${diagnostic(CANONICAL_UNITS)}` });
  }
  if (units) rejectUnknownKeys(units, Object.keys(expectedUnits), "$.units", issues);
  if (value.coordinateSystem !== "right_handed_z_up") {
    issues.push({ path: "$.coordinateSystem", code: "enum", message: "must be right_handed_z_up" });
  }

  const globalIds = new Map<string, { path: string; namespace: string; value: string }>();
  registerId(value.id, "$.id", "model", globalIds, issues);

  const parameters = new Map<string, CanonicalParameter>();
  if (!Array.isArray(value.parameters)) {
    issues.push({ path: "$.parameters", code: "type", message: "must be an array" });
  } else {
    rejectOversizedArray(value.parameters, "$.parameters", CANONICAL_MODEL_LIMITS.parameters, issues);
    value.parameters.forEach((raw, index) => {
      const path = `$.parameters[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      rejectUnknownKeys(raw, ["id", "dimension", "value", "minimum", "maximum", "description"], path, issues);
      registerId(raw.id, `${path}.id`, "parameter", globalIds, issues);
      const dimensions = new Set(Object.keys(PARAMETER_UNITS));
      if (typeof raw.dimension !== "string" || !dimensions.has(raw.dimension)) {
        issues.push({ path: `${path}.dimension`, code: "enum", message: "is not a canonical parameter dimension" });
      }
      if (!isFiniteNumber(raw.value)) issues.push({ path: `${path}.value`, code: "type", message: "must be finite" });
      if (raw.description !== undefined && (typeof raw.description !== "string" || raw.description.length > 1_000 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/.test(raw.description))) {
        issues.push({ path: `${path}.description`, code: "type", message: "must be printable text of at most 1,000 characters" });
      }
      if (raw.minimum !== undefined && !isFiniteNumber(raw.minimum)) issues.push({ path: `${path}.minimum`, code: "type", message: "must be finite" });
      if (raw.maximum !== undefined && !isFiniteNumber(raw.maximum)) issues.push({ path: `${path}.maximum`, code: "type", message: "must be finite" });
      if (isFiniteNumber(raw.minimum) && isFiniteNumber(raw.maximum) && raw.minimum > raw.maximum) {
        issues.push({ path, code: "range", message: "minimum must not exceed maximum" });
      }
      if (isFiniteNumber(raw.value) && isFiniteNumber(raw.minimum) && raw.value < raw.minimum) {
        issues.push({ path: `${path}.value`, code: "range", message: "is below minimum" });
      }
      if (isFiniteNumber(raw.value) && isFiniteNumber(raw.maximum) && raw.value > raw.maximum) {
        issues.push({ path: `${path}.value`, code: "range", message: "is above maximum" });
      }
      if (typeof raw.id === "string" && typeof raw.dimension === "string" && isFiniteNumber(raw.value)) {
        parameters.set(raw.id.toLowerCase(), raw as CanonicalParameter);
      }
    });
  }

  const materialIds = new Set<string>();
  const materialById = new Map<string, Record<string, unknown>>();
  if (!Array.isArray(value.materials)) {
    issues.push({ path: "$.materials", code: "type", message: "must be an array" });
  } else {
    rejectOversizedArray(value.materials, "$.materials", CANONICAL_MODEL_LIMITS.materials, issues);
    value.materials.forEach((raw, index) => {
      const path = `$.materials[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      rejectUnknownKeys(raw, ["id", "name", "kind", "electromagnetic", "density", "aliases"], path, issues);
      registerId(raw.id, `${path}.id`, "material", globalIds, issues);
      if (typeof raw.id === "string") {
        materialIds.add(raw.id.toLowerCase());
        materialById.set(raw.id.toLowerCase(), raw);
      }
      if (typeof raw.name !== "string" || raw.name.trim().length === 0 || raw.name.length > 160 || /[\u0000-\u001f\u007f]/.test(raw.name)) {
        issues.push({ path: `${path}.name`, code: "type", message: "must be a non-empty printable name of at most 160 characters" });
      }
      if (!new Set(["vacuum", "dielectric", "conductor", "perfect_electric_conductor"]).has(String(raw.kind))) {
        issues.push({ path: `${path}.kind`, code: "enum", message: "is not a canonical material kind" });
      }
      if (raw.aliases !== undefined) {
        if (!Array.isArray(raw.aliases) || raw.aliases.some((alias) => typeof alias !== "string" || alias.trim().length === 0)) {
          issues.push({ path: `${path}.aliases`, code: "type", message: "must contain only non-empty strings" });
        } else {
          rejectOversizedArray(raw.aliases, `${path}.aliases`, CANONICAL_MODEL_LIMITS.aliasesPerMaterial, issues);
          if (raw.aliases.some((alias) => alias.length > 160 || /[\u0000-\u001f\u007f]/.test(alias))) {
            issues.push({ path: `${path}.aliases`, code: "type", message: "aliases must be printable strings of at most 160 characters" });
          }
          if (new Set(raw.aliases.map((alias) => alias.toLowerCase())).size !== raw.aliases.length) {
            issues.push({ path: `${path}.aliases`, code: "inconsistent", message: "must not contain case-insensitive duplicates" });
          }
        }
      }
      const em = raw.electromagnetic;
      if (em !== undefined && !isRecord(em)) {
        issues.push({ path: `${path}.electromagnetic`, code: "type", message: "must be an object" });
      } else if (isRecord(em)) {
        rejectUnknownKeys(em, ["relativePermittivity", "relativePermeability", "conductivity", "electricLossTangent", "magneticLossTangent", "frequencyValidity"], `${path}.electromagnetic`, issues);
        if (em.relativePermittivity !== undefined) validateProperty(em.relativePermittivity, `${path}.electromagnetic.relativePermittivity`, "dimensionless", "1", parameters, issues, { positive: true });
        if (em.relativePermeability !== undefined) validateProperty(em.relativePermeability, `${path}.electromagnetic.relativePermeability`, "dimensionless", "1", parameters, issues, { positive: true });
        if (em.conductivity !== undefined) validateProperty(em.conductivity, `${path}.electromagnetic.conductivity`, "conductivity", "S/m", parameters, issues, { nonNegative: true });
        if (em.electricLossTangent !== undefined) validateProperty(em.electricLossTangent, `${path}.electromagnetic.electricLossTangent`, "dimensionless", "1", parameters, issues, { nonNegative: true });
        if (em.magneticLossTangent !== undefined) validateProperty(em.magneticLossTangent, `${path}.electromagnetic.magneticLossTangent`, "dimensionless", "1", parameters, issues, { nonNegative: true });
        if (em.frequencyValidity !== undefined) {
          const validity = isRecord(em.frequencyValidity) ? em.frequencyValidity : null;
          if (!validity) {
            issues.push({ path: `${path}.electromagnetic.frequencyValidity`, code: "type", message: "must be an object" });
          } else {
            rejectUnknownKeys(validity, ["minimum", "maximum", "unit"], `${path}.electromagnetic.frequencyValidity`, issues);
            if (validity.unit !== "GHz") issues.push({ path: `${path}.electromagnetic.frequencyValidity.unit`, code: "unit", message: "must be GHz" });
            const minimum = validateScalar(validity.minimum, `${path}.electromagnetic.frequencyValidity.minimum`, "frequency", parameters, issues, { positive: true });
            const maximum = validateScalar(validity.maximum, `${path}.electromagnetic.frequencyValidity.maximum`, "frequency", parameters, issues, { positive: true });
            if (minimum !== undefined && maximum !== undefined && minimum > maximum) {
              issues.push({ path: `${path}.electromagnetic.frequencyValidity`, code: "range", message: "minimum must not exceed maximum" });
            }
          }
        }
      }
      if (raw.kind === "dielectric" && (!isRecord(em) || em.relativePermittivity === undefined)) {
        issues.push({ path: `${path}.electromagnetic.relativePermittivity`, code: "inconsistent", message: "is required for a dielectric" });
      }
      if (raw.kind === "conductor" && (!isRecord(em) || em.conductivity === undefined)) {
        issues.push({ path: `${path}.electromagnetic.conductivity`, code: "inconsistent", message: "is required for a conductor" });
      }
      if (raw.kind === "perfect_electric_conductor" && em !== undefined) {
        issues.push({ path: `${path}.electromagnetic`, code: "inconsistent", message: "must be omitted for ideal PEC" });
      }
      if (raw.kind === "vacuum" && em !== undefined) {
        issues.push({ path: `${path}.electromagnetic`, code: "inconsistent", message: "must be omitted; vacuum constants are defined by the contract" });
      }
      if (raw.density !== undefined) {
        const density = isRecord(raw.density) ? raw.density : null;
        if (!density) issues.push({ path: `${path}.density`, code: "type", message: "must be an object" });
        else {
          rejectUnknownKeys(density, ["value", "unit"], `${path}.density`, issues);
          if (density.unit !== "kg/m^3") issues.push({ path: `${path}.density.unit`, code: "unit", message: "must be kg/m^3" });
          validateScalar(density.value, `${path}.density.value`, "density", parameters, issues, { positive: true });
        }
      }
    });
  }

  const geometryById = new Map<string, { node: Record<string, unknown>; index: number }>();
  if (!Array.isArray(value.geometry) || value.geometry.length === 0) {
    issues.push({ path: "$.geometry", code: "type", message: "must be a non-empty array" });
  } else {
    rejectOversizedArray(value.geometry, "$.geometry", CANONICAL_MODEL_LIMITS.geometry, issues);
    value.geometry.forEach((raw, index) => {
      const path = `$.geometry[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      registerId(raw.id, `${path}.id`, "geometry", globalIds, issues);
      if (typeof raw.id === "string") geometryById.set(raw.id.toLowerCase(), { node: raw, index });
      if (raw.materialId !== undefined && (typeof raw.materialId !== "string" || !materialIds.has(raw.materialId.toLowerCase()))) {
        issues.push({ path: `${path}.materialId`, code: "missing_reference", message: `unknown material ${diagnostic(raw.materialId)}` });
      }
      if (raw.constructionOnly !== undefined && typeof raw.constructionOnly !== "boolean") {
        issues.push({ path: `${path}.constructionOnly`, code: "type", message: "must be boolean" });
      }
      validateTransforms(raw.transforms, `${path}.transforms`, parameters, issues);
      if (raw.kind === "primitive") {
        rejectUnknownKeys(raw, ["id", "kind", "definition", "materialId", "transforms", "constructionOnly"], path, issues);
        validatePrimitive(raw.definition, `${path}.definition`, parameters, issues);
      } else if (raw.kind === "boolean") {
        rejectUnknownKeys(raw, ["id", "kind", "operation", "operands", "materialId", "transforms", "keepOperands", "constructionOnly"], path, issues);
        if (!new Set(["union", "subtract", "intersect"]).has(String(raw.operation))) {
          issues.push({ path: `${path}.operation`, code: "enum", message: "must be union, subtract, or intersect" });
        }
        if (!Array.isArray(raw.operands) || raw.operands.length < 2) {
          issues.push({ path: `${path}.operands`, code: "type", message: "must contain at least two geometry IDs" });
        } else {
          rejectOversizedArray(raw.operands, `${path}.operands`, CANONICAL_MODEL_LIMITS.booleanOperands, issues);
          const operandKeys = new Set<string>();
          raw.operands.forEach((operand, operandIndex) => {
            if (!validateIdentifier(operand, `${path}.operands[${operandIndex}]`, issues)) return;
            const key = operand.toLowerCase();
            if (operandKeys.has(key)) issues.push({ path: `${path}.operands[${operandIndex}]`, code: "inconsistent", message: "duplicates an earlier operand" });
            operandKeys.add(key);
            if (typeof raw.id === "string" && key === raw.id.toLowerCase()) {
              issues.push({ path: `${path}.operands[${operandIndex}]`, code: "cycle", message: "a boolean cannot depend on itself" });
            }
          });
        }
        if (typeof raw.keepOperands !== "boolean") {
          issues.push({ path: `${path}.keepOperands`, code: "type", message: "must be explicit boolean" });
        }
      } else {
        issues.push({ path: `${path}.kind`, code: "enum", message: "must be primitive or boolean" });
      }
    });
  }

  for (const { node, index } of geometryById.values()) {
    if (node.kind !== "boolean" || !Array.isArray(node.operands)) continue;
    node.operands.forEach((operand, operandIndex) => {
      if (typeof operand === "string" && !geometryById.has(operand.toLowerCase())) {
        issues.push({ path: `$.geometry[${index}].operands[${operandIndex}]`, code: "missing_reference", message: `unknown geometry ${diagnostic(operand)}` });
      }
    });
  }

  if (geometryById.size > 0) {
    try {
      topologicallyOrderGeometry(value.geometry as CanonicalGeometryNode[]);
    } catch (error) {
      issues.push({ path: "$.geometry", code: "cycle", message: error instanceof Error ? error.message : String(error) });
    }
  }

  const selectionById: SelectionLookup = new Map();
  if (value.selections !== undefined) {
    if (!Array.isArray(value.selections)) {
      issues.push({ path: "$.selections", code: "type", message: "must be an array when present" });
    } else {
      rejectOversizedArray(value.selections, "$.selections", CANONICAL_MODEL_LIMITS.selections, issues);
      value.selections.forEach((raw, index) => {
        const path = `$.selections[${index}]`;
        if (!isRecord(raw)) {
          issues.push({ path, code: "type", message: "must be an object" });
          return;
        }
        registerId(raw.id, `${path}.id`, "selection", globalIds, issues);
        if (typeof raw.id === "string") selectionById.set(raw.id.toLowerCase(), { selection: raw, index });
        validateSelection(raw, path, geometryById, parameters, issues);
      });
    }
  }

  const excitationById = new Map<string, Record<string, unknown>>();
  if (!Array.isArray(value.excitations)) {
    issues.push({ path: "$.excitations", code: "type", message: "must be an array" });
  } else {
    rejectOversizedArray(value.excitations, "$.excitations", CANONICAL_MODEL_LIMITS.excitations, issues);
    value.excitations.forEach((raw, index) => {
      const path = `$.excitations[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      registerId(raw.id, `${path}.id`, "excitation", globalIds, issues);
      if (typeof raw.id === "string") excitationById.set(raw.id.toLowerCase(), raw);
      validateExcitation(raw, path, geometryById, selectionById, parameters, issues);
    });
  }

  const boundaryById = new Map<string, Record<string, unknown>>();
  if (!Array.isArray(value.boundaries)) {
    issues.push({ path: "$.boundaries", code: "type", message: "must be an array" });
  } else {
    rejectOversizedArray(value.boundaries, "$.boundaries", CANONICAL_MODEL_LIMITS.boundaries, issues);
    value.boundaries.forEach((raw, index) => {
      const path = `$.boundaries[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      registerId(raw.id, `${path}.id`, "boundary", globalIds, issues);
      if (typeof raw.id === "string") boundaryById.set(raw.id.toLowerCase(), raw);
      validateBoundary(raw, path, geometryById, selectionById, parameters, issues);
    });
  }

  const monitorById = new Map<string, Record<string, unknown>>();
  if (!Array.isArray(value.monitors)) {
    issues.push({ path: "$.monitors", code: "type", message: "must be an array" });
  } else {
    rejectOversizedArray(value.monitors, "$.monitors", CANONICAL_MODEL_LIMITS.monitors, issues);
    value.monitors.forEach((raw, index) => {
      const path = `$.monitors[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      registerId(raw.id, `${path}.id`, "monitor", globalIds, issues);
      if (typeof raw.id === "string") monitorById.set(raw.id.toLowerCase(), raw);
      validateFieldMonitor(raw, path, parameters, issues);
    });
  }

  if (!Array.isArray(value.studies) || value.studies.length === 0) {
    issues.push({ path: "$.studies", code: "type", message: "must be a non-empty array" });
  } else {
    rejectOversizedArray(value.studies, "$.studies", CANONICAL_MODEL_LIMITS.studies, issues);
    value.studies.forEach((raw, index) => {
      const path = `$.studies[${index}]`;
      if (!isRecord(raw)) {
        issues.push({ path, code: "type", message: "must be an object" });
        return;
      }
      rejectUnknownKeys(raw, ["id", "kind", "geometryIds", "excitationIds", "boundaryIds", "monitorIds", "frequencies", "duration", "mesh", "outputs"], path, issues);
      registerId(raw.id, `${path}.id`, "study", globalIds, issues);
      if (typeof raw.kind !== "string" || !STUDY_KINDS.has(raw.kind as CanonicalStudyKind)) {
        issues.push({ path: `${path}.kind`, code: "enum", message: "is not a canonical study kind" });
      }
      if (!Array.isArray(raw.geometryIds) || raw.geometryIds.length === 0) {
        issues.push({ path: `${path}.geometryIds`, code: "type", message: "must be a non-empty array" });
      } else {
        rejectOversizedArray(raw.geometryIds, `${path}.geometryIds`, CANONICAL_MODEL_LIMITS.referencesPerStudy, issues);
        const selected = new Set<string>();
        raw.geometryIds.forEach((id, selectedIndex) => {
          if (typeof id !== "string" || !geometryById.has(id.toLowerCase())) {
            issues.push({ path: `${path}.geometryIds[${selectedIndex}]`, code: "missing_reference", message: `unknown geometry ${diagnostic(id)}` });
            return;
          }
          const key = id.toLowerCase();
          if (selected.has(key)) issues.push({ path: `${path}.geometryIds[${selectedIndex}]`, code: "inconsistent", message: "duplicates an earlier target" });
          selected.add(key);
          if (geometryById.get(key)?.node.constructionOnly === true) {
            issues.push({ path: `${path}.geometryIds[${selectedIndex}]`, code: "inconsistent", message: "cannot select a construction-only node" });
          }
        });
      }
      validateDefinitionReferences(raw.excitationIds, `${path}.excitationIds`, excitationById, "excitation", issues);
      validateDefinitionReferences(raw.boundaryIds, `${path}.boundaryIds`, boundaryById, "boundary", issues);
      validateDefinitionReferences(raw.monitorIds, `${path}.monitorIds`, monitorById, "monitor", issues);
      if ((raw.kind === "frequency_domain_em" || raw.kind === "time_domain_em") && (!Array.isArray(raw.excitationIds) || raw.excitationIds.length === 0)) {
        issues.push({ path: `${path}.excitationIds`, code: "inconsistent", message: "driven EM studies require at least one source or port" });
      }
      if (raw.kind === "eigenmode_em" && Array.isArray(raw.excitationIds) && raw.excitationIds.length > 0) {
        issues.push({ path: `${path}.excitationIds`, code: "inconsistent", message: "eigenmode studies cannot contain driven excitations" });
      }
      validateFrequencySampling(raw.frequencies, `${path}.frequencies`, parameters, issues);
      if (raw.kind === "frequency_domain_em" && raw.frequencies === undefined) {
        issues.push({ path: `${path}.frequencies`, code: "inconsistent", message: "is required for frequency-domain EM" });
      }
      if (raw.kind === "time_domain_em") {
        if (!isRecord(raw.duration)) issues.push({ path: `${path}.duration`, code: "inconsistent", message: "is required for time-domain EM" });
        else {
          rejectUnknownKeys(raw.duration, ["value", "unit"], `${path}.duration`, issues);
          if (raw.duration.unit !== "ns") issues.push({ path: `${path}.duration.unit`, code: "unit", message: "must be ns" });
          validateScalar(raw.duration.value, `${path}.duration.value`, "time", parameters, issues, { positive: true });
        }
      } else if (raw.duration !== undefined) {
        issues.push({ path: `${path}.duration`, code: "inconsistent", message: "is only valid for time-domain EM" });
      }
      validateMesh(raw.mesh, `${path}.mesh`, parameters, issues);
      if (!Array.isArray(raw.outputs) || raw.outputs.length === 0) {
        issues.push({ path: `${path}.outputs`, code: "type", message: "must be a non-empty array" });
      } else {
        const seen = new Set<string>();
        raw.outputs.forEach((output, outputIndex) => {
          if (typeof output !== "string" || !OUTPUTS.has(output as CanonicalOutputRequest)) {
            issues.push({ path: `${path}.outputs[${outputIndex}]`, code: "enum", message: "is not a canonical output" });
          } else if (seen.has(output)) {
            issues.push({ path: `${path}.outputs[${outputIndex}]`, code: "inconsistent", message: "duplicates an earlier output" });
          }
          if (typeof output === "string") seen.add(output);
        });
      }
      validateStudyOutputDefinitions(raw, path, geometryById, selectionById, materialById, excitationById, boundaryById, monitorById, parameters, issues);
    });
  }

  return issues;
}

function validateFrequencySampling(
  value: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (value === undefined) return;
  if (!isRecord(value)) {
    issues.push({ path, code: "type", message: "must be a frequency sampling object" });
    return;
  }
  if (value.unit !== "GHz") issues.push({ path: `${path}.unit`, code: "unit", message: "must be GHz" });
  if (value.kind === "single") {
    rejectUnknownKeys(value, ["kind", "value", "unit"], path, issues);
    validateScalar(value.value, `${path}.value`, "frequency", parameters, issues, { positive: true });
  } else if (value.kind === "list") {
    rejectUnknownKeys(value, ["kind", "values", "unit"], path, issues);
    if (!Array.isArray(value.values) || value.values.length === 0) issues.push({ path: `${path}.values`, code: "type", message: "must be a non-empty array" });
    else {
      value.values.forEach((entry, index) => validateScalar(entry, `${path}.values[${index}]`, "frequency", parameters, issues, { positive: true }));
      validateUniqueResolvedSamples(value.values, path, parameters, issues);
    }
  } else if (value.kind === "linear" || value.kind === "log") {
    rejectUnknownKeys(value, ["kind", "start", "stop", "points", "unit"], path, issues);
    const start = validateScalar(value.start, `${path}.start`, "frequency", parameters, issues, { positive: true });
    const stop = validateScalar(value.stop, `${path}.stop`, "frequency", parameters, issues, { positive: true });
    if (!Number.isInteger(value.points) || (value.points as number) < 2 || (value.points as number) > 1_000_000) issues.push({ path: `${path}.points`, code: "range", message: "must be an integer from 2 through 1,000,000" });
    if (start !== undefined && stop !== undefined && start >= stop) issues.push({ path, code: "range", message: "start must be below stop" });
  } else {
    issues.push({ path: `${path}.kind`, code: "enum", message: "must be single, list, linear, or log" });
  }
}

function validateMesh(
  value: unknown,
  path: string,
  parameters: ParameterLookup,
  issues: CanonicalValidationIssue[],
): void {
  if (value === undefined) return;
  if (!isRecord(value)) {
    issues.push({ path, code: "type", message: "must be an object" });
    return;
  }
  rejectUnknownKeys(value, ["maxElementSize", "cellsPerWavelength", "adaptivePasses", "convergenceDelta"], path, issues);
  if (value.maxElementSize !== undefined) {
    const size = isRecord(value.maxElementSize) ? value.maxElementSize : null;
    if (!size) issues.push({ path: `${path}.maxElementSize`, code: "type", message: "must be an object" });
    else {
      rejectUnknownKeys(size, ["value", "unit"], `${path}.maxElementSize`, issues);
      if (size.unit !== "mm") issues.push({ path: `${path}.maxElementSize.unit`, code: "unit", message: "must be mm" });
      validateScalar(size.value, `${path}.maxElementSize.value`, "length", parameters, issues, { positive: true });
    }
  }
  if (value.cellsPerWavelength !== undefined && (!isFiniteNumber(value.cellsPerWavelength) || value.cellsPerWavelength <= 0)) {
    issues.push({ path: `${path}.cellsPerWavelength`, code: "range", message: "must be positive and finite" });
  }
  if (value.adaptivePasses !== undefined && (!Number.isInteger(value.adaptivePasses) || (value.adaptivePasses as number) < 0)) {
    issues.push({ path: `${path}.adaptivePasses`, code: "range", message: "must be a non-negative integer" });
  }
  if (value.convergenceDelta !== undefined && (!isFiniteNumber(value.convergenceDelta) || value.convergenceDelta <= 0)) {
    issues.push({ path: `${path}.convergenceDelta`, code: "range", message: "must be positive and finite" });
  }
}

export function assertValidCanonicalSimulationModel(
  value: unknown,
  context = "Invalid canonical simulation model",
): asserts value is CanonicalSimulationModel {
  const issues = validateCanonicalSimulationModel(value);
  if (issues.length > 0) throw new CanonicalModelValidationError(context, issues);
}

/**
 * Stable lexicographic topological ordering. Primitive inputs and independent
 * construction branches therefore produce identical order regardless of the
 * caller's array order. Transform order and subtract operand order are retained.
 */
export function topologicallyOrderGeometry(nodes: readonly CanonicalGeometryNode[]): CanonicalGeometryNode[] {
  const byId = new Map(nodes.map((node) => [node.id.toLowerCase(), node]));
  const indegree = new Map<string, number>();
  const consumers = new Map<string, string[]>();
  for (const key of byId.keys()) {
    indegree.set(key, 0);
    consumers.set(key, []);
  }
  for (const node of nodes) {
    if (node.kind !== "boolean") continue;
    const nodeKey = node.id.toLowerCase();
    for (const operand of node.operands) {
      const operandKey = operand.toLowerCase();
      if (!byId.has(operandKey)) continue;
      indegree.set(nodeKey, (indegree.get(nodeKey) ?? 0) + 1);
      consumers.get(operandKey)?.push(nodeKey);
    }
  }
  const ready = [...indegree.entries()].filter(([, degree]) => degree === 0).map(([key]) => key).sort();
  const ordered: CanonicalGeometryNode[] = [];
  while (ready.length > 0) {
    const key = ready.shift()!;
    ordered.push(byId.get(key)!);
    const nextConsumers = [...(consumers.get(key) ?? [])].sort();
    for (const consumer of nextConsumers) {
      const nextDegree = (indegree.get(consumer) ?? 0) - 1;
      indegree.set(consumer, nextDegree);
      if (nextDegree === 0) {
        ready.push(consumer);
        ready.sort();
      }
    }
  }
  if (ordered.length !== nodes.length) {
    const cyclic = [...indegree.entries()].filter(([, degree]) => degree > 0).map(([key]) => byId.get(key)?.id ?? key).sort();
    throw new Error(`geometry dependency cycle involves: ${cyclic.join(", ")}`);
  }
  return ordered;
}

/** Return a deep, deterministic representation suitable for hashing/translation. */
export function canonicalizeSimulationModel(model: CanonicalSimulationModel): CanonicalSimulationModel {
  assertValidCanonicalSimulationModel(model);
  const result = structuredClone(model);
  result.parameters.sort((a, b) => lexicalCompare(a.id, b.id));
  result.materials.sort((a, b) => lexicalCompare(a.id, b.id));
  for (const material of result.materials) material.aliases?.sort(lexicalCompare);
  result.geometry = topologicallyOrderGeometry(result.geometry).map((node) => {
    if (node.kind !== "boolean" || node.operation === "subtract") return node;
    return { ...node, operands: [...node.operands].sort(lexicalCompare) };
  });
  if (result.selections) {
    result.selections.sort((a, b) => lexicalCompare(a.id, b.id));
    for (const selection of result.selections) selection.ownerGeometryIds?.sort(lexicalCompare);
  }
  result.excitations.sort((a, b) => lexicalCompare(a.id, b.id));
  result.boundaries.sort((a, b) => lexicalCompare(a.id, b.id));
  for (const boundary of result.boundaries) {
    if ("targetSelectionIds" in boundary) boundary.targetSelectionIds?.sort(lexicalCompare);
  }
  result.monitors.sort((a, b) => lexicalCompare(a.id, b.id));
  result.studies.sort((a, b) => lexicalCompare(a.id, b.id));
  for (const study of result.studies) {
    study.geometryIds.sort(lexicalCompare);
    study.excitationIds.sort(lexicalCompare);
    study.boundaryIds.sort(lexicalCompare);
    study.monitorIds.sort(lexicalCompare);
    study.outputs.sort(lexicalCompare);
    if (study.frequencies?.kind === "list") {
      study.frequencies.values.sort((a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b));
    }
  }
  for (const monitor of result.monitors) {
    if (monitor.kind === "near_field") {
      monitor.fields.sort(lexicalCompare);
      monitor.components.sort(lexicalCompare);
      const sampling = monitor.sampling.domain === "frequency" ? monitor.sampling.frequencies : monitor.sampling.times;
      if (sampling.kind === "list") sampling.values.sort((a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b));
    } else if (monitor.kind === "near_field_native_plane") {
      monitor.fields.sort(lexicalCompare);
      if (monitor.sampling.frequencies.kind === "list") {
        monitor.sampling.frequencies.values.sort(
          (a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b),
        );
      }
    } else {
      if (monitor.frequencies.kind === "list") monitor.frequencies.values.sort((a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b));
      if (monitor.theta.kind === "list") monitor.theta.values.sort((a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b));
      if (monitor.phi.kind === "list") monitor.phi.values.sort((a, b) => resolveCanonicalScalar(result, a) - resolveCanonicalScalar(result, b));
    }
  }
  return result;
}

function lexicalCompare(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Retained original model identity encoding; not used by fresh records. */
export function canonicalSimulationModelJson(model: CanonicalSimulationModel): string {
  return legacyJcsSerialize(canonicalizeSimulationModel(model));
}

export const CANONICAL_MODEL_BINDING = "metaclaw.canonical-model-binding/2" as const;
export function canonicalSimulationModelYaml(model: CanonicalSimulationModel): string {
  return dumps(canonicalizeSimulationModel(model) as unknown as YamlValue, { sortKeys: true });
}
export function canonicalSimulationModelSha256(model: CanonicalSimulationModel, bindingFormat: typeof CANONICAL_MODEL_BINDING | "legacy-jcs-v1" = CANONICAL_MODEL_BINDING): string {
  if (bindingFormat === "legacy-jcs-v1") return createHash("sha256").update(canonicalSimulationModelJson(model), "utf8").digest("hex");
  if (bindingFormat !== CANONICAL_MODEL_BINDING) throw new Error("Unknown canonical model binding format");
  return canonicalDataSha256(canonicalizeSimulationModel(model), "canonical-model");
}

export type TensorSupport = "none" | "scalar" | "diagonal_tensor" | "full_tensor";

export type CanonicalEvidenceStatus = {
  status: "unsupported" | "implemented_unverified" | "certified";
  /** Immutable local/CI evidence references; required when status is certified. */
  evidence: readonly string[];
};

export type CanonicalLifecycleCapabilities = {
  deterministicSource: CanonicalEvidenceStatus;
  nativeProjectMaterialization: CanonicalEvidenceStatus;
  physicsSetup: CanonicalEvidenceStatus;
  solverInputGeneration: CanonicalEvidenceStatus;
  nativeLaunch: CanonicalEvidenceStatus;
  outputParsing: Partial<Record<CanonicalOutputRequest, CanonicalEvidenceStatus>>;
  scientificValidation: CanonicalEvidenceStatus;
};

export type CanonicalSolverCapabilities = {
  profileVersion: "1.0";
  target: string;
  canonicalSchemaVersions: readonly ["1.0", ..."1.0"[]];
  projectGeneration: "native_project" | "solver_script" | "none";
  lifecycle: CanonicalLifecycleCapabilities;
  namedParameters: boolean;
  primitives: readonly CanonicalPrimitiveKind[];
  booleans: readonly CanonicalBooleanOperation[];
  keepBooleanOperands: boolean;
  /** Omission means the adapter cannot preserve any topology selection. */
  selections?: {
    versions: readonly ["1.0", ..."1.0"[]];
    entityKinds: readonly ["face", ..."face"[]];
    geometryOwners: boolean;
    computationalDomain: boolean;
    selectors: readonly CanonicalSelectionSelectorKind[];
    projectCoordinateFrame: boolean;
    expectedCardinality: boolean;
    topologyFingerprint: boolean;
  };
  transforms: {
    ordered: boolean;
    projectBasis: boolean;
    arbitraryPivot: boolean;
    translate: boolean;
    rotateAxisAngle: boolean;
    eulerConventions: readonly EulerConvention[];
    uniformScale: boolean;
    nonUniformScale: boolean;
    negativeScale: boolean;
  };
  materials: {
    kinds: readonly CanonicalMaterial["kind"][];
    relativePermittivity: TensorSupport;
    relativePermeability: TensorSupport;
    conductivity: TensorSupport;
    electricLossTangent: TensorSupport;
    magneticLossTangent: TensorSupport;
    density: boolean;
    frequencyValidity: boolean;
    perfectElectricConductor: boolean;
  };
  excitations: {
    kinds: readonly CanonicalExcitationKind[];
    planeWaveAmplitudePhase: boolean;
    portReferenceImpedance: boolean;
    portDrivePower: boolean;
  };
  boundaries: {
    kinds: readonly CanonicalBoundaryKind[];
    pmlLayers: boolean;
    periodicPhaseShift: boolean;
    complexImpedance: boolean;
  };
  monitors: {
    nearField: {
      enabled: boolean;
      fields: readonly ("E" | "H")[];
      components: readonly CanonicalNearFieldComponent[];
      frequencySampling: boolean;
      timeSampling: boolean;
      cartesianGrid: boolean;
      /** Omission is equivalent to false for pre-extension capability profiles. */
      nativePlaneGrid?: boolean;
      complexRepresentations: readonly ("real_imag" | "magnitude_phase")[];
    };
    farField: {
      enabled: boolean;
      quantities: readonly CanonicalFarFieldQuantity[];
      polarizations: readonly CanonicalFarFieldPolarization[];
      angularSampling: boolean;
      frequencySampling: boolean;
      normalizations: readonly ("absolute" | "normalized")[];
    };
  };
  studies: readonly CanonicalStudyKind[];
  outputs: readonly CanonicalOutputRequest[];
  mesh: {
    maxElementSize: boolean;
    cellsPerWavelength: boolean;
    adaptivePasses: boolean;
    convergenceDelta: boolean;
  };
};

export type CapabilityNegotiationIssue = {
  path: string;
  code: "unsupported" | "lossy" | "invalid_capability_profile";
  feature: string;
  message: string;
};

export type CapabilityNegotiation = {
  compatible: boolean;
  exact: boolean;
  issues: CapabilityNegotiationIssue[];
};

const EVIDENCE_STATES = new Set(["unsupported", "implemented_unverified", "certified"]);
const TENSOR_SUPPORT = new Set<TensorSupport>(["none", "scalar", "diagonal_tensor", "full_tensor"]);

/** Validate an adapter capability document received across a process/plugin boundary. */
export function validateCanonicalSolverCapabilities(
  value: unknown,
): CapabilityNegotiationIssue[] {
  const issues: CapabilityNegotiationIssue[] = [];
  const invalid = (path: string, feature: string, message: string): void => {
    issues.push({ path, feature, message, code: "invalid_capability_profile" });
  };
  const exactKeys = (
    entry: Record<string, unknown>,
    allowed: readonly string[],
    path: string,
    feature: string,
  ): void => {
    const allowedKeys = new Set(allowed);
    for (const key of Object.keys(entry)) {
      if (!allowedKeys.has(key)) invalid(`${path}.${key}`, feature, "is not part of capability profile 1.0");
    }
  };
  if (!isRecord(value)) {
    invalid("$.capabilities", "profile_type", "must be an object");
    return issues;
  }
  const keys = new Set([
    "profileVersion", "target", "canonicalSchemaVersions", "projectGeneration", "lifecycle",
    "namedParameters", "primitives", "booleans", "keepBooleanOperands", "selections", "transforms",
    "materials", "excitations", "boundaries", "monitors", "studies", "outputs", "mesh",
  ]);
  for (const key of Object.keys(value)) {
    if (!keys.has(key)) invalid(`$.capabilities.${key}`, "unknown_profile_field", "is not part of capability profile 1.0");
  }
  if (value.profileVersion !== "1.0") invalid("$.capabilities.profileVersion", "profile_version", "must be 1.0");
  if (typeof value.target !== "string" || !/^[a-z][a-z0-9_]{0,63}$/.test(value.target)) {
    invalid("$.capabilities.target", "target_identity", "must be a bounded solver identifier");
  }
  if (!Array.isArray(value.canonicalSchemaVersions) || value.canonicalSchemaVersions.length === 0 || value.canonicalSchemaVersions.some((entry) => entry !== "1.0")) {
    invalid("$.capabilities.canonicalSchemaVersions", "canonical_schema_versions", "must be a non-empty array containing only 1.0");
  }
  if (!new Set(["native_project", "solver_script", "none"]).has(String(value.projectGeneration))) {
    invalid("$.capabilities.projectGeneration", "project_generation", "has an unsupported value");
  }

  const validateEvidence = (entry: unknown, path: string): void => {
    if (!isRecord(entry)) {
      invalid(path, "lifecycle_evidence", "must be an evidence-status object");
      return;
    }
    exactKeys(entry, ["status", "evidence"], path, "lifecycle_evidence");
    if (!EVIDENCE_STATES.has(String(entry.status))) invalid(`${path}.status`, "lifecycle_evidence", "has an unsupported status");
    if (!Array.isArray(entry.evidence) || entry.evidence.length > 64 || entry.evidence.some((item) => typeof item !== "string" || item.length === 0 || item.length > 1_024 || /[\u0000-\u001f\u007f]/.test(item))) {
      invalid(`${path}.evidence`, "lifecycle_evidence", "must contain at most 64 bounded printable evidence references");
    } else if (entry.status === "certified" && entry.evidence.length === 0) {
      invalid(`${path}.evidence`, "lifecycle_evidence", "certified status requires retained evidence");
    }
  };
  const lifecycle = isRecord(value.lifecycle) ? value.lifecycle : null;
  const lifecycleKeys = [
    "deterministicSource", "nativeProjectMaterialization", "physicsSetup",
    "solverInputGeneration", "nativeLaunch", "outputParsing", "scientificValidation",
  ];
  if (!lifecycle) {
    invalid("$.capabilities.lifecycle", "lifecycle", "must be an object");
  } else {
    exactKeys(lifecycle, lifecycleKeys, "$.capabilities.lifecycle", "lifecycle");
    for (const key of lifecycleKeys.filter((entry) => entry !== "outputParsing")) {
      validateEvidence(lifecycle[key], `$.capabilities.lifecycle.${key}`);
    }
    if (!isRecord(lifecycle.outputParsing)) {
      invalid("$.capabilities.lifecycle.outputParsing", "output_parsing", "must be an object");
    } else {
      for (const [output, status] of Object.entries(lifecycle.outputParsing)) {
        if (!OUTPUTS.has(output as CanonicalOutputRequest)) {
          invalid(`$.capabilities.lifecycle.outputParsing.${output}`, "output_parsing", "names an unknown output");
        }
        validateEvidence(status, `$.capabilities.lifecycle.outputParsing.${output}`);
      }
    }
  }

  const boolean = (object: Record<string, unknown> | null, key: string, path: string): void => {
    if (!object || typeof object[key] !== "boolean") invalid(`${path}.${key}`, key, "must be boolean");
  };
  boolean(value, "namedParameters", "$.capabilities");
  boolean(value, "keepBooleanOperands", "$.capabilities");
  const enumArray = <T extends string>(
    raw: unknown,
    allowed: ReadonlySet<T>,
    path: string,
    feature: string,
  ): void => {
    if (!Array.isArray(raw) || raw.length > 128 || raw.some((entry) => typeof entry !== "string" || !allowed.has(entry as T)) || new Set(raw).size !== raw.length) {
      invalid(path, feature, "must be a unique bounded array of supported values");
    }
  };
  enumArray(value.primitives, new Set<CanonicalPrimitiveKind>(["box", "cylinder", "sphere", "cone", "sheet", "plane"]), "$.capabilities.primitives", "primitives");
  enumArray(value.booleans, new Set<CanonicalBooleanOperation>(["union", "subtract", "intersect"]), "$.capabilities.booleans", "booleans");
  enumArray(value.studies, STUDY_KINDS, "$.capabilities.studies", "studies");
  enumArray(value.outputs, OUTPUTS, "$.capabilities.outputs", "outputs");

  if (value.selections !== undefined) {
    const selections = isRecord(value.selections) ? value.selections : null;
    if (!selections) invalid("$.capabilities.selections", "selections", "must be an object when present");
    else {
      exactKeys(selections, ["versions", "entityKinds", "geometryOwners", "computationalDomain", "selectors", "projectCoordinateFrame", "expectedCardinality", "topologyFingerprint"], "$.capabilities.selections", "selections");
      enumArray(selections.versions, new Set(["1.0"]), "$.capabilities.selections.versions", "selection_versions");
      enumArray(selections.entityKinds, new Set(["face"]), "$.capabilities.selections.entityKinds", "selection_entity_kinds");
      enumArray(selections.selectors, new Set<CanonicalSelectionSelectorKind>(["all_boundary_faces", "axis_extremum", "normal"]), "$.capabilities.selections.selectors", "selection_selectors");
      if (Array.isArray(selections.versions) && selections.versions.length === 0) invalid("$.capabilities.selections.versions", "selection_versions", "must contain at least selection version 1.0");
      if (Array.isArray(selections.entityKinds) && selections.entityKinds.length === 0) invalid("$.capabilities.selections.entityKinds", "selection_entity_kinds", "must contain the face entity kind");
      for (const key of ["geometryOwners", "computationalDomain", "projectCoordinateFrame", "expectedCardinality", "topologyFingerprint"]) {
        boolean(selections, key, "$.capabilities.selections");
      }
    }
  }

  const transforms = isRecord(value.transforms) ? value.transforms : null;
  if (!transforms) invalid("$.capabilities.transforms", "transforms", "must be an object");
  else exactKeys(transforms, ["ordered", "projectBasis", "arbitraryPivot", "translate", "rotateAxisAngle", "eulerConventions", "uniformScale", "nonUniformScale", "negativeScale"], "$.capabilities.transforms", "transforms");
  for (const key of ["ordered", "projectBasis", "arbitraryPivot", "translate", "rotateAxisAngle", "uniformScale", "nonUniformScale", "negativeScale"]) {
    boolean(transforms, key, "$.capabilities.transforms");
  }
  enumArray(transforms?.eulerConventions, EULER_CONVENTIONS, "$.capabilities.transforms.eulerConventions", "euler_conventions");

  const materials = isRecord(value.materials) ? value.materials : null;
  if (!materials) invalid("$.capabilities.materials", "materials", "must be an object");
  else exactKeys(materials, ["kinds", "relativePermittivity", "relativePermeability", "conductivity", "electricLossTangent", "magneticLossTangent", "density", "frequencyValidity", "perfectElectricConductor"], "$.capabilities.materials", "materials");
  enumArray(materials?.kinds, new Set<CanonicalMaterial["kind"]>(["vacuum", "dielectric", "conductor", "perfect_electric_conductor"]), "$.capabilities.materials.kinds", "material_kinds");
  for (const key of ["relativePermittivity", "relativePermeability", "conductivity", "electricLossTangent", "magneticLossTangent"]) {
    if (!materials || !TENSOR_SUPPORT.has(materials[key] as TensorSupport)) invalid(`$.capabilities.materials.${key}`, `material_${key}`, "must declare tensor support");
  }
  for (const key of ["density", "frequencyValidity", "perfectElectricConductor"]) boolean(materials, key, "$.capabilities.materials");

  const excitations = isRecord(value.excitations) ? value.excitations : null;
  if (!excitations) invalid("$.capabilities.excitations", "excitations", "must be an object");
  else exactKeys(excitations, ["kinds", "planeWaveAmplitudePhase", "portReferenceImpedance", "portDrivePower"], "$.capabilities.excitations", "excitations");
  enumArray(excitations?.kinds, new Set<CanonicalExcitationKind>(["plane_wave", "lumped_port", "wave_port", "floquet_port"]), "$.capabilities.excitations.kinds", "excitation_kinds");
  for (const key of ["planeWaveAmplitudePhase", "portReferenceImpedance", "portDrivePower"]) boolean(excitations, key, "$.capabilities.excitations");

  const boundaries = isRecord(value.boundaries) ? value.boundaries : null;
  if (!boundaries) invalid("$.capabilities.boundaries", "boundaries", "must be an object");
  else exactKeys(boundaries, ["kinds", "pmlLayers", "periodicPhaseShift", "complexImpedance"], "$.capabilities.boundaries", "boundaries");
  enumArray(boundaries?.kinds, new Set<CanonicalBoundaryKind>(["pec", "pmc", "radiation", "pml", "periodic", "impedance"]), "$.capabilities.boundaries.kinds", "boundary_kinds");
  for (const key of ["pmlLayers", "periodicPhaseShift", "complexImpedance"]) boolean(boundaries, key, "$.capabilities.boundaries");

  const monitors = isRecord(value.monitors) ? value.monitors : null;
  if (!monitors) invalid("$.capabilities.monitors", "monitors", "must be an object");
  else exactKeys(monitors, ["nearField", "farField"], "$.capabilities.monitors", "monitors");
  const near = monitors && isRecord(monitors.nearField) ? monitors.nearField : null;
  const far = monitors && isRecord(monitors.farField) ? monitors.farField : null;
  if (!near) invalid("$.capabilities.monitors.nearField", "near_field", "must be an object");
  if (!far) invalid("$.capabilities.monitors.farField", "far_field", "must be an object");
  if (near) exactKeys(near, ["enabled", "fields", "components", "frequencySampling", "timeSampling", "cartesianGrid", "nativePlaneGrid", "complexRepresentations"], "$.capabilities.monitors.nearField", "near_field");
  if (far) exactKeys(far, ["enabled", "quantities", "polarizations", "angularSampling", "frequencySampling", "normalizations"], "$.capabilities.monitors.farField", "far_field");
  for (const key of ["enabled", "frequencySampling", "timeSampling", "cartesianGrid"]) boolean(near, key, "$.capabilities.monitors.nearField");
  if (near?.nativePlaneGrid !== undefined) boolean(near, "nativePlaneGrid", "$.capabilities.monitors.nearField");
  enumArray(near?.fields, new Set(["E", "H"]), "$.capabilities.monitors.nearField.fields", "near_fields");
  enumArray(near?.components, new Set<CanonicalNearFieldComponent>(["x", "y", "z", "magnitude"]), "$.capabilities.monitors.nearField.components", "near_components");
  enumArray(near?.complexRepresentations, new Set(["real_imag", "magnitude_phase"]), "$.capabilities.monitors.nearField.complexRepresentations", "near_complex_representation");
  for (const key of ["enabled", "angularSampling", "frequencySampling"]) boolean(far, key, "$.capabilities.monitors.farField");
  enumArray(far?.quantities, new Set<CanonicalFarFieldQuantity>(["electric_field", "directivity", "gain", "realized_gain"]), "$.capabilities.monitors.farField.quantities", "far_quantities");
  enumArray(far?.polarizations, new Set<CanonicalFarFieldPolarization>(["total", "theta", "phi", "rhcp", "lhcp"]), "$.capabilities.monitors.farField.polarizations", "far_polarizations");
  enumArray(far?.normalizations, new Set(["absolute", "normalized"]), "$.capabilities.monitors.farField.normalizations", "far_normalizations");

  const mesh = isRecord(value.mesh) ? value.mesh : null;
  if (!mesh) invalid("$.capabilities.mesh", "mesh", "must be an object");
  else exactKeys(mesh, ["maxElementSize", "cellsPerWavelength", "adaptivePasses", "convergenceDelta"], "$.capabilities.mesh", "mesh");
  for (const key of ["maxElementSize", "cellsPerWavelength", "adaptivePasses", "convergenceDelta"]) boolean(mesh, key, "$.capabilities.mesh");
  return issues;
}

export function assertValidCanonicalSolverCapabilities(
  value: unknown,
): asserts value is CanonicalSolverCapabilities {
  const issues = validateCanonicalSolverCapabilities(value);
  if (issues.length > 0) throw new CanonicalCapabilityError("capability profile", issues);
}

export class CanonicalCapabilityError extends Error {
  readonly issues: CapabilityNegotiationIssue[];

  constructor(target: string, issues: CapabilityNegotiationIssue[]) {
    super(`${target} cannot preserve the canonical model: ${issues.map((issue) => `${issue.path}: ${issue.message}`).join("; ")}`);
    this.name = "CanonicalCapabilityError";
    this.issues = issues;
  }
}

const TENSOR_RANK: Record<TensorSupport, number> = {
  none: 0,
  scalar: 1,
  diagonal_tensor: 2,
  full_tensor: 3,
};

function requiredTensorSupport(property: unknown): TensorSupport {
  if (!isRecord(property)) return "none";
  if (property.representation === "scalar") return "scalar";
  if (property.representation !== "tensor" || !Array.isArray(property.value)) return "full_tensor";
  const matrix = property.value as unknown[][];
  const diagonal = matrix.length === 3 && matrix.every((row, i) =>
    Array.isArray(row) && row.length === 3 && row.every((entry, j) => i === j || resolveLiteralScalar(entry) === 0));
  return diagonal ? "diagonal_tensor" : "full_tensor";
}

function resolveLiteralScalar(value: unknown): number | undefined {
  return isFiniteNumber(value) ? value : undefined;
}

/**
 * Compare one valid canonical model with one backend's explicit capabilities.
 * Unsupported and lossy mappings are both fatal; there is no best-effort mode.
 */
export function negotiateCanonicalCapabilities(
  model: CanonicalSimulationModel,
  capabilities: CanonicalSolverCapabilities,
): CapabilityNegotiation {
  assertValidCanonicalSimulationModel(model);
  const issues: CapabilityNegotiationIssue[] = validateCanonicalSolverCapabilities(capabilities);
  const reject = (path: string, feature: string, message: string, code: "unsupported" | "lossy" = "unsupported"): void => {
    issues.push({ path, feature, message, code });
  };
  if (issues.length > 0) {
    // A malformed cross-process profile is never dereferenced as the typed
    // structure below. Preserve safe, high-value lifecycle diagnostics that
    // can be read without trusting the rest of the document.
    const raw = capabilities as unknown;
    const lifecycle = isRecord(raw) && isRecord(raw.lifecycle) ? raw.lifecycle : null;
    if (lifecycle) {
      const unsupported = (
        key: string,
        feature: string,
        message: string,
      ): void => {
        const status = lifecycle[key];
        if (isRecord(status) && status.status === "unsupported") {
          reject(`$.capabilities.lifecycle.${key}`, feature, message);
        }
      };
      unsupported("deterministicSource", "lifecycle:deterministic_source", "deterministic source emission is unsupported");
      unsupported("physicsSetup", "lifecycle:physics_setup", "physics/source/boundary setup is unsupported");
      unsupported("nativeProjectMaterialization", "lifecycle:native_project", "native project materialization is unsupported");
    }
    return { compatible: false, exact: false, issues };
  }
  if (capabilities.profileVersion !== "1.0") {
    issues.push({ path: "$.capabilities.profileVersion", feature: "profile_version", code: "invalid_capability_profile", message: "must be 1.0" });
  }
  if (!capabilities.canonicalSchemaVersions.includes(model.schema.version)) {
    reject("$.schema.version", "canonical_schema_version", `schema ${model.schema.version} is unsupported`);
  }
  if (capabilities.projectGeneration === "none") {
    reject("$", "project_generation", "backend cannot generate a native project or solver script");
  }
  const lifecycleEntries: Array<[string, CanonicalEvidenceStatus]> = [
    ["deterministicSource", capabilities.lifecycle.deterministicSource],
    ["nativeProjectMaterialization", capabilities.lifecycle.nativeProjectMaterialization],
    ["physicsSetup", capabilities.lifecycle.physicsSetup],
    ["solverInputGeneration", capabilities.lifecycle.solverInputGeneration],
    ["nativeLaunch", capabilities.lifecycle.nativeLaunch],
    ["scientificValidation", capabilities.lifecycle.scientificValidation],
    ...Object.entries(capabilities.lifecycle.outputParsing).map(([output, status]) => [`outputParsing.${output}`, status! ] as [string, CanonicalEvidenceStatus]),
  ];
  for (const [name, status] of lifecycleEntries) {
    if (status.status === "certified" && status.evidence.length === 0) {
      issues.push({ path: `$.capabilities.lifecycle.${name}.evidence`, feature: "lifecycle_evidence", code: "invalid_capability_profile", message: "certified lifecycle status requires retained evidence" });
    }
  }
  if (capabilities.lifecycle.deterministicSource.status === "unsupported") {
    reject("$.capabilities.lifecycle.deterministicSource", "lifecycle:deterministic_source", "deterministic source emission is unsupported");
  }
  if (capabilities.lifecycle.physicsSetup.status === "unsupported") {
    reject("$.capabilities.lifecycle.physicsSetup", "lifecycle:physics_setup", "physics/source/boundary setup is unsupported");
  }
  if (capabilities.projectGeneration === "native_project" && capabilities.lifecycle.nativeProjectMaterialization.status === "unsupported") {
    reject("$.capabilities.lifecycle.nativeProjectMaterialization", "lifecycle:native_project", "native project materialization is unsupported");
  }
  if (model.parameters.length > 0 && !capabilities.namedParameters) {
    reject("$.parameters", "named_parameters", "backend would have to bake named parameters into constants", "lossy");
  }
  if (model.selections && model.selections.length > 0) {
    const supported = capabilities.selections;
    if (!supported) {
      reject("$.selections", "selections", "backend does not declare topology-selection support");
    } else {
      model.selections.forEach((selection, index) => {
        const path = `$.selections[${index}]`;
        if (!supported.versions.includes(selection.version)) reject(`${path}.version`, `selection_version:${selection.version}`, `selection version ${selection.version} is unsupported`);
        if (!supported.entityKinds.includes(selection.entityKind)) reject(`${path}.entityKind`, `selection_entity:${selection.entityKind}`, `${selection.entityKind} selections are unsupported`);
        if (selection.scope === "geometry" && !supported.geometryOwners) reject(`${path}.scope`, "selection_scope:geometry", "geometry-owned selections are unsupported");
        if (selection.scope === "computational_domain" && !supported.computationalDomain) reject(`${path}.scope`, "selection_scope:computational_domain", "computational-domain selections are unsupported");
        if (!supported.selectors.includes(selection.selector.kind)) reject(`${path}.selector.kind`, `selection_selector:${selection.selector.kind}`, `${selection.selector.kind} selectors are unsupported`);
        if (selection.selector.kind !== "all_boundary_faces" && !supported.projectCoordinateFrame) {
          reject(`${path}.selector.coordinateFrame`, "selection_coordinate_frame:project", "project-coordinate selection predicates cannot be preserved", "lossy");
        }
        if (!supported.expectedCardinality) reject(`${path}.expectedCardinality`, "selection_expected_cardinality", "selection cardinality cannot be asserted during readback", "lossy");
        if (selection.topologyFingerprint && !supported.topologyFingerprint) reject(`${path}.topologyFingerprint`, "selection_topology_fingerprint", "topology fingerprint cannot be verified", "lossy");
      });
    }
  }
  for (const [index, node] of model.geometry.entries()) {
    const path = `$.geometry[${index}]`;
    if (node.kind === "primitive") {
      if (!capabilities.primitives.includes(node.definition.primitive)) {
        reject(`${path}.definition.primitive`, `primitive:${node.definition.primitive}`, `${node.definition.primitive} is unsupported`);
      }
    } else {
      if (!capabilities.booleans.includes(node.operation)) {
        reject(`${path}.operation`, `boolean:${node.operation}`, `${node.operation} is unsupported`);
      }
      if (node.keepOperands && !capabilities.keepBooleanOperands) {
        reject(`${path}.keepOperands`, "boolean:keep_operands", "backend cannot preserve boolean operands", "lossy");
      }
    }
    const transforms = node.transforms ?? [];
    if (transforms.length > 1 && !capabilities.transforms.ordered) {
      reject(`${path}.transforms`, "ordered_transforms", "backend cannot preserve transform order", "lossy");
    }
    transforms.forEach((transform, transformIndex) => {
      const transformPath = `${path}.transforms[${transformIndex}]`;
      if (!capabilities.transforms.projectBasis) reject(`${transformPath}.basis`, "transform:project_basis", "project-basis transform semantics cannot be preserved", "lossy");
      if (transform.kind !== "translate") {
        const pivot = transform.pivot.map((entry) => resolveCanonicalScalar(model, entry));
        if (pivot.some((entry) => entry !== 0) && !capabilities.transforms.arbitraryPivot) {
          reject(`${transformPath}.pivot`, "transform:arbitrary_pivot", "non-origin transform pivot is unsupported", "lossy");
        }
      }
      if (transform.kind === "translate" && !capabilities.transforms.translate) reject(transformPath, "translate", "translation is unsupported");
      if (transform.kind === "rotate_axis_angle" && !capabilities.transforms.rotateAxisAngle) reject(transformPath, "rotate_axis_angle", "axis-angle rotation is unsupported");
      if (transform.kind === "rotate_euler" && !capabilities.transforms.eulerConventions.includes(transform.convention)) {
        reject(`${transformPath}.convention`, `euler:${transform.convention}`, `${transform.convention} cannot be preserved`, "lossy");
      }
      if (transform.kind === "scale") {
        const resolved = transform.factors.map((entry) => resolveCanonicalScalar(model, entry));
        const negative = resolved.some((entry) => entry < 0);
        const nonUniform = new Set(resolved.map((entry) => entry.toPrecision(15))).size > 1;
        if (negative && !capabilities.transforms.negativeScale) reject(transformPath, "negative_scale", "reflection via negative scale is unsupported", "lossy");
        if (nonUniform && !capabilities.transforms.nonUniformScale) reject(transformPath, "non_uniform_scale", "non-uniform scale is unsupported", "lossy");
        if (!nonUniform && !capabilities.transforms.uniformScale) reject(transformPath, "uniform_scale", "uniform scale is unsupported");
      }
    });
  }
  for (const [index, material] of model.materials.entries()) {
    const path = `$.materials[${index}]`;
    if (!capabilities.materials.kinds.includes(material.kind)) {
      reject(`${path}.kind`, `material_kind:${material.kind}`, `${material.kind} is unsupported`);
    }
    if (material.kind === "perfect_electric_conductor" && !capabilities.materials.perfectElectricConductor) {
      reject(`${path}.kind`, "material:pec", "ideal PEC is unsupported");
    }
    if (material.density && !capabilities.materials.density) {
      reject(`${path}.density`, "material:density", "density would be discarded", "lossy");
    }
    const em = material.electromagnetic;
    if (!em) continue;
    const tensorFields: Array<[keyof typeof em, keyof CanonicalSolverCapabilities["materials"]]> = [
      ["relativePermittivity", "relativePermittivity"],
      ["relativePermeability", "relativePermeability"],
      ["conductivity", "conductivity"],
      ["electricLossTangent", "electricLossTangent"],
      ["magneticLossTangent", "magneticLossTangent"],
    ];
    for (const [field, capabilityField] of tensorFields) {
      const property = em[field];
      if (property === undefined) continue;
      const required = requiredTensorSupport(property);
      const supported = capabilities.materials[capabilityField] as TensorSupport;
      if (TENSOR_RANK[supported] < TENSOR_RANK[required]) {
        reject(`${path}.electromagnetic.${field}`, `material:${String(field)}:${required}`, `requires ${required}; backend supports ${supported}`, "lossy");
      }
    }
    if (em.frequencyValidity && !capabilities.materials.frequencyValidity) {
      reject(`${path}.electromagnetic.frequencyValidity`, "material:frequency_validity", "frequency validity would be discarded", "lossy");
    }
  }
  for (const [index, excitation] of model.excitations.entries()) {
    const path = `$.excitations[${index}]`;
    if (!capabilities.excitations.kinds.includes(excitation.kind)) {
      reject(`${path}.kind`, `excitation:${excitation.kind}`, `${excitation.kind} is unsupported`);
    }
    if (excitation.kind === "plane_wave" && !capabilities.excitations.planeWaveAmplitudePhase) {
      reject(path, "excitation:plane_wave_amplitude_phase", "plane-wave amplitude/phase cannot be preserved", "lossy");
    }
    if (excitation.kind !== "plane_wave") {
      if (!capabilities.excitations.portReferenceImpedance) reject(`${path}.referenceImpedance`, "port:reference_impedance", "port reference impedance cannot be preserved", "lossy");
      if (excitation.drivePower && !capabilities.excitations.portDrivePower) reject(`${path}.drivePower`, "port:drive_power", "port drive power cannot be preserved", "lossy");
    }
  }
  for (const [index, boundary] of model.boundaries.entries()) {
    const path = `$.boundaries[${index}]`;
    if (!capabilities.boundaries.kinds.includes(boundary.kind)) {
      reject(`${path}.kind`, `boundary:${boundary.kind}`, `${boundary.kind} is unsupported`);
    }
    if (boundary.kind === "pml" && !capabilities.boundaries.pmlLayers) reject(`${path}.layers`, "boundary:pml_layers", "explicit PML layer count cannot be preserved", "lossy");
    if (boundary.kind === "periodic" && !capabilities.boundaries.periodicPhaseShift) reject(`${path}.phaseShift`, "boundary:periodic_phase", "periodic phase shift cannot be preserved", "lossy");
    if (boundary.kind === "impedance" && !capabilities.boundaries.complexImpedance) reject(`${path}.surfaceImpedance`, "boundary:complex_impedance", "complex surface impedance cannot be preserved", "lossy");
  }
  for (const [index, monitor] of model.monitors.entries()) {
    const path = `$.monitors[${index}]`;
    if (monitor.kind === "near_field") {
      const supported = capabilities.monitors.nearField;
      if (!supported.enabled) reject(path, "monitor:near_field", "near-field monitors are unsupported");
      if (!supported.cartesianGrid) reject(`${path}.grid`, "monitor:near_field_cartesian_grid", "Cartesian near-field grid cannot be preserved", "lossy");
      monitor.fields.forEach((field, fieldIndex) => {
        if (!supported.fields.includes(field)) reject(`${path}.fields[${fieldIndex}]`, `monitor:near_field_${field}`, `${field}-field sampling is unsupported`);
      });
      monitor.components.forEach((component, componentIndex) => {
        if (!supported.components.includes(component)) reject(`${path}.components[${componentIndex}]`, `monitor:component_${component}`, `${component} component is unsupported`);
      });
      if (monitor.sampling.domain === "frequency" && !supported.frequencySampling) reject(`${path}.sampling`, "monitor:near_field_frequency_sampling", "frequency sampling is unsupported");
      if (monitor.sampling.domain === "time" && !supported.timeSampling) reject(`${path}.sampling`, "monitor:near_field_time_sampling", "time sampling is unsupported");
      if (!supported.complexRepresentations.includes(monitor.complexRepresentation)) reject(`${path}.complexRepresentation`, `monitor:complex_${monitor.complexRepresentation}`, `${monitor.complexRepresentation} is unsupported`, "lossy");
    } else if (monitor.kind === "near_field_native_plane") {
      const supported = capabilities.monitors.nearField;
      if (!supported.enabled) reject(path, "monitor:near_field", "near-field monitors are unsupported");
      if (supported.nativePlaneGrid !== true) {
        reject(
          `${path}.samplingGrid`,
          "monitor:near_field_native_plane",
          "solver-native planar near-field sampling cannot be preserved",
          "lossy",
        );
      }
      monitor.fields.forEach((field, fieldIndex) => {
        if (!supported.fields.includes(field)) reject(`${path}.fields[${fieldIndex}]`, `monitor:near_field_${field}`, `${field}-field sampling is unsupported`);
      });
      if (!supported.frequencySampling) reject(`${path}.sampling`, "monitor:near_field_frequency_sampling", "frequency sampling is unsupported");
    } else {
      const supported = capabilities.monitors.farField;
      if (!supported.enabled) reject(path, "monitor:far_field", "far-field monitors are unsupported");
      if (!supported.angularSampling) reject(path, "monitor:far_field_angular_sampling", "theta/phi sampling cannot be preserved", "lossy");
      if (!supported.frequencySampling) reject(`${path}.frequencies`, "monitor:far_field_frequency_sampling", "far-field frequency sampling cannot be preserved", "lossy");
      if (!supported.quantities.includes(monitor.quantity)) reject(`${path}.quantity`, `monitor:far_field_quantity_${monitor.quantity}`, `${monitor.quantity} is unsupported`);
      if (!supported.polarizations.includes(monitor.polarization)) reject(`${path}.polarization`, `monitor:far_field_polarization_${monitor.polarization}`, `${monitor.polarization} is unsupported`);
      if (!supported.normalizations.includes(monitor.normalization)) reject(`${path}.normalization`, `monitor:far_field_normalization_${monitor.normalization}`, `${monitor.normalization} is unsupported`, "lossy");
    }
  }
  for (const [index, study] of model.studies.entries()) {
    const path = `$.studies[${index}]`;
    if (!capabilities.studies.includes(study.kind)) reject(`${path}.kind`, `study:${study.kind}`, `${study.kind} is unsupported`);
    study.outputs.forEach((output, outputIndex) => {
      if (!capabilities.outputs.includes(output)) reject(`${path}.outputs[${outputIndex}]`, `output:${output}`, `${output} is unsupported`);
    });
    if (study.mesh?.maxElementSize && !capabilities.mesh.maxElementSize) reject(`${path}.mesh.maxElementSize`, "mesh:max_element_size", "explicit maximum element size is unsupported", "lossy");
    if (study.mesh?.cellsPerWavelength !== undefined && !capabilities.mesh.cellsPerWavelength) reject(`${path}.mesh.cellsPerWavelength`, "mesh:cells_per_wavelength", "cells-per-wavelength is unsupported", "lossy");
    if (study.mesh?.adaptivePasses !== undefined && !capabilities.mesh.adaptivePasses) reject(`${path}.mesh.adaptivePasses`, "mesh:adaptive_passes", "adaptive pass count is unsupported", "lossy");
    if (study.mesh?.convergenceDelta !== undefined && !capabilities.mesh.convergenceDelta) reject(`${path}.mesh.convergenceDelta`, "mesh:convergence_delta", "convergence criterion is unsupported", "lossy");
  }
  return { compatible: issues.length === 0, exact: issues.length === 0, issues };
}

export function assertCanonicalCapabilities(
  model: CanonicalSimulationModel,
  capabilities: CanonicalSolverCapabilities,
): void {
  const negotiation = negotiateCanonicalCapabilities(model, capabilities);
  if (!negotiation.compatible) throw new CanonicalCapabilityError(capabilities.target, negotiation.issues);
}

export function resolveCanonicalScalar(model: CanonicalSimulationModel, scalar: CanonicalScalar): number {
  if (typeof scalar === "number") return scalar;
  const parameter = model.parameters.find((entry) => entry.id.toLowerCase() === scalar.parameterId.toLowerCase());
  if (!parameter) throw new Error(`Unknown canonical parameter ${diagnostic(scalar.parameterId)}`);
  return parameter.value;
}

/** Human-readable unit for a named parameter dimension. */
export function canonicalParameterUnit(dimension: ParameterDimension): string {
  return PARAMETER_UNITS[dimension];
}
