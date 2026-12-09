import type {
  GeometryOutputRequest,
  SimulatorTarget,
  StandardGeometry,
} from "./base.js";

export type GeometryValidationIssue = {
  path: string;
  code:
    | "missing"
    | "type"
    | "range"
    | "enum"
    | "unit"
    | "collision"
    | "inconsistent"
    | "unsupported";
  message: string;
};

export class GeometryValidationError extends Error {
  readonly issues: GeometryValidationIssue[];

  constructor(context: string, issues: GeometryValidationIssue[]) {
    super(`${context}: ${issues.map((entry) => `${entry.path}: ${entry.message}`).join("; ")}`);
    this.name = "GeometryValidationError";
    this.issues = issues;
  }
}

const SHAPES = new Set(["rectangular_patch", "split_ring", "cross_dipole", "mushroom", "custom"]);
const MESH_DENSITIES = new Set(["coarse", "normal", "fine"]);
const PER_CELL_FIELDS = new Set(["phase_deg", "amplitude", "rotation_deg"]);
const CONDUCTORS = new Set(["copper", "aluminum", "gold", "silver", "pec"]);
const OUTPUTS = new Set<GeometryOutputRequest>([
  "s_parameters",
  "near_field_e",
  "near_field_h",
  "far_field",
  "surface_current",
  "field_profile",
]);

const RESERVED_SHAPE_PARAM_KEYS = new Set([
  "frequency_ghz",
  "cell_width",
  "cell_height",
  "substrate_er",
  "substrate_thickness",
  "substrate_material",
  "metal_material",
  "metal_thickness",
  "nx",
  "ny",
  "pitch",
  "sweep_start_ghz",
  "sweep_stop_ghz",
  "sweep_points",
  "mesh_density",
  "absorbing_boundary",
  "engine",
  "pattern_type",
]);

const AMBIGUOUS_ROOT_KEYS = [
  "frequency",
  "frequencyHz",
  "frequencyMhz",
  "cellWidth",
  "cellHeight",
  "substrateThickness",
  "metalThickness",
  "pitch",
] as const;

function objectRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function addFinitePositive(
  issues: GeometryValidationIssue[],
  path: string,
  value: unknown,
  options: { allowZero?: boolean; integer?: boolean } = {},
): void {
  if (!finite(value)) {
    issues.push({ path, code: "type", message: "must be a finite number" });
    return;
  }
  if (options.integer && !Number.isInteger(value)) {
    issues.push({ path, code: "type", message: "must be an integer" });
  }
  if (options.allowZero ? value < 0 : value <= 0) {
    issues.push({ path, code: "range", message: options.allowZero ? "must be non-negative" : "must be positive" });
  }
}

/** Runtime validation for the TypeScript-only StandardGeometry contract. */
export function validateStandardGeometry(value: unknown): GeometryValidationIssue[] {
  const issues: GeometryValidationIssue[] = [];
  const geometry = objectRecord(value);
  if (!geometry) {
    return [{ path: "$", code: "type", message: "must be an object" }];
  }

  for (const key of AMBIGUOUS_ROOT_KEYS) {
    if (Object.prototype.hasOwnProperty.call(geometry, key)) {
      issues.push({
        path: `$.${key}`,
        code: "unit",
        message: "ambiguous unitless alias is forbidden; use the canonical unit-suffixed field",
      });
    }
  }

  const unitSystem = geometry.unitSystem;
  if (unitSystem !== undefined) {
    const units = objectRecord(unitSystem);
    if (!units || units.length !== "mm" || units.frequency !== "GHz" || units.angle !== "deg") {
      issues.push({
        path: "$.unitSystem",
        code: "unit",
        message: 'must be exactly { length: "mm", frequency: "GHz", angle: "deg" }',
      });
    }
  }

  if (typeof geometry.skillKey !== "string" || !/^[a-z0-9][a-z0-9_-]{0,127}$/i.test(geometry.skillKey)) {
    issues.push({ path: "$.skillKey", code: "type", message: "must be a safe non-empty skill identifier" });
  }
  addFinitePositive(issues, "$.frequencyGhz", geometry.frequencyGhz);
  addFinitePositive(issues, "$.cellWidthMm", geometry.cellWidthMm);
  addFinitePositive(issues, "$.cellHeightMm", geometry.cellHeightMm);
  addFinitePositive(issues, "$.substrateEr", geometry.substrateEr);
  addFinitePositive(issues, "$.substrateThicknessMm", geometry.substrateThicknessMm);
  if (geometry.metalThicknessMm !== undefined) {
    addFinitePositive(issues, "$.metalThicknessMm", geometry.metalThicknessMm);
  }
  if (typeof geometry.shape !== "string" || !SHAPES.has(geometry.shape)) {
    issues.push({ path: "$.shape", code: "enum", message: `must be one of: ${[...SHAPES].join(", ")}` });
  }

  const shapeParams = objectRecord(geometry.shapeParams);
  if (!shapeParams) {
    issues.push({ path: "$.shapeParams", code: "type", message: "must be an object" });
  } else {
    for (const [key, raw] of Object.entries(shapeParams)) {
      if (!/^[a-z][a-z0-9_]{0,63}$/i.test(key)) {
        issues.push({ path: `$.shapeParams.${key}`, code: "type", message: "has an unsafe parameter name" });
      }
      if (RESERVED_SHAPE_PARAM_KEYS.has(key.toLowerCase())) {
        issues.push({
          path: `$.shapeParams.${key}`,
          code: "collision",
          message: "collides with a canonical simulation parameter",
        });
      }
      if (!finite(raw)) {
        issues.push({ path: `$.shapeParams.${key}`, code: "type", message: "must be finite" });
      }
    }
  }

  const layout = objectRecord(geometry.layout);
  if (!layout) {
    issues.push({ path: "$.layout", code: "type", message: "must be an object" });
  } else {
    addFinitePositive(issues, "$.layout.nx", layout.nx, { integer: true });
    addFinitePositive(issues, "$.layout.ny", layout.ny, { integer: true });
    if (layout.pitchMm !== undefined) addFinitePositive(issues, "$.layout.pitchMm", layout.pitchMm);
    const cellCount = finite(layout.nx) && finite(layout.ny) ? layout.nx * layout.ny : Number.NaN;
    if (Number.isFinite(cellCount) && cellCount > 1_000_000) {
      issues.push({ path: "$.layout", code: "range", message: "array exceeds the 1,000,000-cell safety limit" });
    }
    if (layout.perCell !== undefined) {
      if (!Array.isArray(layout.perCell)) {
        issues.push({ path: "$.layout.perCell", code: "type", message: "must be an array" });
      } else {
        if (!Number.isInteger(cellCount) || layout.perCell.length !== cellCount) {
          issues.push({
            path: "$.layout.perCell",
            code: "inconsistent",
            message: `length must equal nx * ny (${Number.isFinite(cellCount) ? cellCount : "invalid"})`,
          });
        }
        layout.perCell.forEach((entry, index) => {
          if (!finite(entry)) {
            issues.push({ path: `$.layout.perCell[${index}]`, code: "type", message: "must be finite" });
          }
        });
        if (typeof layout.perCellField !== "string" || !PER_CELL_FIELDS.has(layout.perCellField)) {
          issues.push({
            path: "$.layout.perCellField",
            code: "enum",
            message: `is required with perCell and must be one of: ${[...PER_CELL_FIELDS].join(", ")}`,
          });
        }
      }
    } else if (layout.perCellField !== undefined) {
      issues.push({
        path: "$.layout.perCellField",
        code: "inconsistent",
        message: "cannot be provided without perCell",
      });
    }
  }

  const hints = geometry.solverHints;
  if (hints !== undefined) {
    const solverHints = objectRecord(hints);
    if (!solverHints) {
      issues.push({ path: "$.solverHints", code: "type", message: "must be an object" });
    } else {
      if (solverHints.meshDensity !== undefined && !MESH_DENSITIES.has(String(solverHints.meshDensity))) {
        issues.push({ path: "$.solverHints.meshDensity", code: "enum", message: "must be coarse, normal, or fine" });
      }
      if (solverHints.sweepStartGhz !== undefined) {
        addFinitePositive(issues, "$.solverHints.sweepStartGhz", solverHints.sweepStartGhz);
      }
      if (solverHints.sweepStopGhz !== undefined) {
        addFinitePositive(issues, "$.solverHints.sweepStopGhz", solverHints.sweepStopGhz);
      }
      if (solverHints.sweepPoints !== undefined) {
        addFinitePositive(issues, "$.solverHints.sweepPoints", solverHints.sweepPoints, { integer: true });
        if (finite(solverHints.sweepPoints) && solverHints.sweepPoints < 2) {
          issues.push({ path: "$.solverHints.sweepPoints", code: "range", message: "must be at least 2" });
        }
      }
      if (solverHints.absorbingBoundary !== undefined && typeof solverHints.absorbingBoundary !== "boolean") {
        issues.push({ path: "$.solverHints.absorbingBoundary", code: "type", message: "must be boolean" });
      }
      if (
        finite(solverHints.sweepStartGhz) &&
        finite(solverHints.sweepStopGhz) &&
        solverHints.sweepStartGhz >= solverHints.sweepStopGhz
      ) {
        issues.push({ path: "$.solverHints", code: "range", message: "sweepStartGhz must be below sweepStopGhz" });
      }
      if (
        finite(geometry.frequencyGhz) &&
        finite(solverHints.sweepStartGhz) &&
        finite(solverHints.sweepStopGhz) &&
        (geometry.frequencyGhz < solverHints.sweepStartGhz || geometry.frequencyGhz > solverHints.sweepStopGhz)
      ) {
        issues.push({ path: "$.frequencyGhz", code: "inconsistent", message: "must lie inside the requested sweep" });
      }
    }
  }

  const materials = geometry.materials;
  if (materials !== undefined) {
    const materialRecord = objectRecord(materials);
    if (!materialRecord) {
      issues.push({ path: "$.materials", code: "type", message: "must be an object" });
    } else {
      if (materialRecord.substrate !== undefined) {
        const substrate = objectRecord(materialRecord.substrate);
        if (!substrate || typeof substrate.name !== "string" || !substrate.name.trim()) {
          issues.push({ path: "$.materials.substrate.name", code: "type", message: "must be non-empty" });
        } else if (substrate.name.length > 160 || /[\u0000-\u001f\u007f]/.test(substrate.name)) {
          issues.push({ path: "$.materials.substrate.name", code: "type", message: "must be a printable catalog name" });
        }
        if (substrate?.relativePermittivity !== undefined) {
          addFinitePositive(issues, "$.materials.substrate.relativePermittivity", substrate.relativePermittivity);
          if (
            finite(substrate.relativePermittivity) &&
            finite(geometry.substrateEr) &&
            Math.abs(substrate.relativePermittivity - geometry.substrateEr) > 1e-9
          ) {
            issues.push({
              path: "$.materials.substrate.relativePermittivity",
              code: "inconsistent",
              message: "must equal substrateEr",
            });
          }
        }
        if (substrate?.lossTangent !== undefined) {
          if (!finite(substrate.lossTangent) || substrate.lossTangent < 0 || substrate.lossTangent > 1) {
            issues.push({ path: "$.materials.substrate.lossTangent", code: "range", message: "must be between 0 and 1" });
          }
        }
      }
      if (materialRecord.conductor !== undefined) {
        const conductor = objectRecord(materialRecord.conductor);
        if (!conductor || typeof conductor.name !== "string" || !CONDUCTORS.has(conductor.name)) {
          issues.push({ path: "$.materials.conductor.name", code: "enum", message: `must be one of: ${[...CONDUCTORS].join(", ")}` });
        }
        if (conductor?.conductivitySiemensPerM !== undefined) {
          addFinitePositive(issues, "$.materials.conductor.conductivitySiemensPerM", conductor.conductivitySiemensPerM);
          if (conductor.name === "pec") {
            issues.push({
              path: "$.materials.conductor.conductivitySiemensPerM",
              code: "inconsistent",
              message: "cannot be set for ideal PEC",
            });
          }
        }
      }
    }
  }

  if (geometry.requestedOutputs !== undefined) {
    if (!Array.isArray(geometry.requestedOutputs) || geometry.requestedOutputs.length === 0) {
      issues.push({ path: "$.requestedOutputs", code: "type", message: "must be a non-empty array" });
    } else {
      const seen = new Set<string>();
      geometry.requestedOutputs.forEach((entry, index) => {
        if (typeof entry !== "string" || !OUTPUTS.has(entry as GeometryOutputRequest)) {
          issues.push({ path: `$.requestedOutputs[${index}]`, code: "enum", message: `must be one of: ${[...OUTPUTS].join(", ")}` });
        } else if (seen.has(entry)) {
          issues.push({ path: `$.requestedOutputs[${index}]`, code: "inconsistent", message: "duplicates an earlier output" });
        }
        if (typeof entry === "string") seen.add(entry);
      });
    }
  }

  return issues;
}

export function assertValidStandardGeometry(value: unknown, context = "Invalid StandardGeometry"): asserts value is StandardGeometry {
  const issues = validateStandardGeometry(value);
  if (issues.length > 0) throw new GeometryValidationError(context, issues);
}

/**
 * Fail closed when a selected translator cannot preserve an explicit request.
 * Review-only script translators retain the request text, while executable
 * command translators must actually support every requested setting/output.
 */
export function validateGeometryForTarget(
  target: SimulatorTarget,
  geometry: StandardGeometry,
): GeometryValidationIssue[] {
  const issues = validateStandardGeometry(geometry);
  const executableTarget = target === "hfss" || target === "tmm";

  if (target === "tmm" && (geometry.layout.nx !== 1 || geometry.layout.ny !== 1)) {
    issues.push({ path: "$.layout", code: "unsupported", message: "TMM cannot preserve an array request" });
  }
  if (target === "tmm" && geometry.materials) {
    issues.push({ path: "$.materials", code: "unsupported", message: "TMM cannot preserve named material semantics" });
  }
  if (executableTarget && geometry.solverHints?.absorbingBoundary !== undefined) {
    issues.push({
      path: "$.solverHints.absorbingBoundary",
      code: "unsupported",
      message: `${target} command translation does not implement this boundary setting`,
    });
  }
  if (target === "hfss" && geometry.solverHints?.meshDensity !== undefined) {
    issues.push({
      path: "$.solverHints.meshDensity",
      code: "unsupported",
      message: "HFSS command translation uses meshDensity only for ETA and cannot apply it to the solver",
    });
  }
  if (
    target === "hfss" &&
    geometry.materials?.conductor?.conductivitySiemensPerM !== undefined
  ) {
    issues.push({
      path: "$.materials.conductor.conductivitySiemensPerM",
      code: "unsupported",
      message: "HFSS command translation cannot preserve an explicit conductivity override",
    });
  }
  if (
    target === "tmm" &&
    (geometry.solverHints?.meshDensity !== undefined || geometry.solverHints?.sweepPoints !== undefined)
  ) {
    issues.push({ path: "$.solverHints", code: "unsupported", message: "TMM cannot preserve meshDensity or sweepPoints" });
  }
  if (executableTarget && geometry.requestedOutputs) {
    const unsupported = geometry.requestedOutputs.filter((output) => output !== "s_parameters");
    if (unsupported.length > 0) {
      issues.push({
        path: "$.requestedOutputs",
        code: "unsupported",
        message: `${target} command translation cannot produce: ${unsupported.join(", ")}`,
      });
    }
  }
  return issues;
}
