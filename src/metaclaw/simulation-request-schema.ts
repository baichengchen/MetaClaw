/**
 * Canonical validation for user supplied simulation overrides.
 *
 * The command layer transports values as strings, but unit-bearing values are
 * normalised here before they reach a skill or solver adapter.  Explicit
 * key=value commands may omit a unit because the canonical key encodes it
 * (`cell_width` is mm and `frequency_ghz` is GHz).  Natural-language values
 * must carry a unit so phrases such as "width 2" cannot silently become 2 mm.
 */

import { SIMULATION_ENGINE_IDS } from "./simulation-backend-catalog.js";

export type SimulationRequestIssue = {
  key: string;
  code: "invalid_number" | "invalid_unit" | "missing_unit" | "invalid_enum" | "invalid_value";
  message: string;
};

export type SimulationParamNormalization =
  | { ok: true; value: string }
  | { ok: false; issue: SimulationRequestIssue };

type QuantityKind =
  | "length_mm"
  | "frequency_ghz"
  | "frequency_mhz"
  | "conductivity_s_per_m"
  | "dimensionless"
  | "integer";

type ParameterSpec =
  | { kind: QuantityKind; minimum?: number; maximum?: number }
  | { kind: "boolean" }
  | { kind: "enum"; values: readonly string[]; aliases?: Readonly<Record<string, string>> }
  | { kind: "text" }
  | { kind: "output_list" };

const LENGTH_FACTORS_MM: Readonly<Record<string, number>> = {
  mm: 1,
  millimeter: 1,
  millimeters: 1,
  millimetre: 1,
  millimetres: 1,
  cm: 10,
  centimeter: 10,
  centimeters: 10,
  centimetre: 10,
  centimetres: 10,
  m: 1_000,
  meter: 1_000,
  meters: 1_000,
  metre: 1_000,
  metres: 1_000,
  um: 0.001,
  micrometer: 0.001,
  micrometers: 0.001,
  micrometre: 0.001,
  micrometres: 0.001,
  nm: 0.000001,
  mil: 0.0254,
  mils: 0.0254,
  in: 25.4,
  inch: 25.4,
  inches: 25.4,
};

const FREQUENCY_FACTORS_GHZ: Readonly<Record<string, number>> = {
  hz: 1e-9,
  khz: 1e-6,
  mhz: 1e-3,
  ghz: 1,
  thz: 1e3,
};

export const REQUESTED_OUTPUT_VALUES = [
  "s_parameters",
  "near_field_e",
  "near_field_h",
  "far_field",
  "surface_current",
  "field_profile",
] as const;

export type RequestedSimulationOutput = (typeof REQUESTED_OUTPUT_VALUES)[number];

const OUTPUT_ALIASES: Readonly<Record<string, RequestedSimulationOutput>> = {
  s: "s_parameters",
  sparam: "s_parameters",
  sparams: "s_parameters",
  sparameter: "s_parameters",
  sparameters: "s_parameters",
  efield: "near_field_e",
  nearfielde: "near_field_e",
  electricnearfield: "near_field_e",
  hfield: "near_field_h",
  nearfieldh: "near_field_h",
  magneticnearfield: "near_field_h",
  farfield: "far_field",
  surfacecurrent: "surface_current",
  surfacecurrents: "surface_current",
  fieldprofile: "field_profile",
};

const PARAMETER_SPECS: Readonly<Record<string, ParameterSpec>> = {
  cell_width: { kind: "length_mm", minimum: Number.EPSILON },
  cell_height: { kind: "length_mm", minimum: Number.EPSILON },
  substrate_thickness: { kind: "length_mm", minimum: Number.EPSILON },
  metal_thickness: { kind: "length_mm", minimum: Number.EPSILON },
  pitch: { kind: "length_mm", minimum: Number.EPSILON },
  air_box_height: { kind: "length_mm", minimum: Number.EPSILON },
  port_deembed_distance: { kind: "length_mm", minimum: 0 },
  mesh_max_length: { kind: "length_mm", minimum: Number.EPSILON },
  substrate_length_mm: { kind: "length_mm", minimum: Number.EPSILON },
  substrate_width_mm: { kind: "length_mm", minimum: Number.EPSILON },
  substrate_thickness_mm: { kind: "length_mm", minimum: Number.EPSILON },
  pad_length_mm: { kind: "length_mm", minimum: Number.EPSILON },
  pad_width_mm: { kind: "length_mm", minimum: Number.EPSILON },
  pad_thickness_mm: { kind: "length_mm", minimum: Number.EPSILON },
  gap_mm: { kind: "length_mm", minimum: 0 },
  vacuum_padding_mm: { kind: "length_mm", minimum: 0 },
  frequency_ghz: { kind: "frequency_ghz", minimum: Number.EPSILON },
  sweep_start_ghz: { kind: "frequency_ghz", minimum: Number.EPSILON },
  sweep_stop_ghz: { kind: "frequency_ghz", minimum: Number.EPSILON },
  sweep_step_ghz: { kind: "frequency_ghz", minimum: Number.EPSILON },
  target_freq_ghz: { kind: "frequency_ghz", minimum: Number.EPSILON },
  sweep_start_mhz: { kind: "frequency_mhz", minimum: Number.EPSILON },
  sweep_stop_mhz: { kind: "frequency_mhz", minimum: Number.EPSILON },
  substrate_er: { kind: "dimensionless", minimum: Number.EPSILON },
  loss_tangent: { kind: "dimensionless", minimum: 0, maximum: 1 },
  substrate_loss_tangent: { kind: "dimensionless", minimum: 0, maximum: 1 },
  pla_epsilon_r: { kind: "dimensionless", minimum: Number.EPSILON },
  conductive_pla_conductivity_s_per_m: {
    kind: "conductivity_s_per_m",
    minimum: 0,
  },
  nx: { kind: "integer", minimum: 1 },
  ny: { kind: "integer", minimum: 1 },
  sweep_points: { kind: "integer", minimum: 2 },
  num_modes: { kind: "integer", minimum: 1 },
  mesh_min_passes: { kind: "integer", minimum: 1 },
  mesh_max_passes: { kind: "integer", minimum: 1 },
  absorbing_boundary: { kind: "boolean" },
  allow_launch: { kind: "boolean" },
  graphical: { kind: "boolean" },
  mesh_density: {
    kind: "enum",
    values: ["coarse", "normal", "fine"],
    aliases: { medium: "normal", default: "normal" },
  },
  shape: {
    kind: "enum",
    values: ["rectangular_patch", "split_ring", "cross_dipole", "mushroom", "custom"],
    aliases: {
      patch: "rectangular_patch",
      rectangularpatch: "rectangular_patch",
      splitring: "split_ring",
      crossdipole: "cross_dipole",
    },
  },
  engine: {
    kind: "enum",
    values: SIMULATION_ENGINE_IDS,
    aliases: {
      ansyshfss: "hfss",
      xfdtd: "remcom_xfdtd",
      remcomxfdtd: "remcom_xfdtd",
      wirelessinsite: "remcom_wireless_insite",
      remcomwirelessinsite: "remcom_wireless_insite",
      sionnart: "sionna",
    },
  },
  substrate_material: { kind: "text" },
  metal_material: {
    kind: "enum",
    values: ["copper", "aluminum", "gold", "silver", "pec"],
    aliases: { aluminium: "aluminum", cu: "copper", al: "aluminum", perfectconductor: "pec" },
  },
  requested_outputs: { kind: "output_list" },
};

function compactToken(value: string): string {
  return value.trim().toLowerCase().replace(/[\s_-]+/g, "").replace(/[^a-z0-9]/g, "");
}

function canonicalNumber(value: number): string {
  return Object.is(value, -0) ? "0" : String(value);
}

function issue(
  key: string,
  code: SimulationRequestIssue["code"],
  message: string,
): SimulationParamNormalization {
  return { ok: false, issue: { key, code, message } };
}

function parseQuantity(
  key: string,
  rawValue: string,
  spec: Extract<ParameterSpec, { kind: QuantityKind }>,
  requireExplicitUnit: boolean,
): SimulationParamNormalization {
  // Accept the real micro sign (U+00B5), Greek mu (U+03BC), and the two
  // common UTF-8-as-Windows-1252 mojibake spellings without changing any
  // other characters.
  const cleaned = rawValue.trim().replace(/(?:Âµ|Î¼|µ|μ)/g, "u");
  const match = cleaned.match(
    /^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*([a-z]+(?:\/[a-z]+)?)?$/i,
  );
  if (!match?.[1]) {
    return issue(key, "invalid_number", `${key} must be one finite numeric value.`);
  }
  const parsed = Number(match[1]);
  if (!Number.isFinite(parsed)) {
    return issue(key, "invalid_number", `${key} must be finite.`);
  }

  const rawUnit = match[2]?.toLowerCase();
  let value = parsed;
  if (spec.kind === "length_mm") {
    if (!rawUnit && requireExplicitUnit) {
      return issue(key, "missing_unit", `${key} requires an explicit length unit.`);
    }
    if (rawUnit) {
      const factor = LENGTH_FACTORS_MM[rawUnit];
      if (factor === undefined) {
        return issue(key, "invalid_unit", `${key} uses unsupported length unit "${rawUnit}".`);
      }
      value *= factor;
    }
  } else if (spec.kind === "frequency_ghz" || spec.kind === "frequency_mhz") {
    if (!rawUnit && requireExplicitUnit) {
      return issue(key, "missing_unit", `${key} requires an explicit frequency unit.`);
    }
    if (rawUnit) {
      const factor = FREQUENCY_FACTORS_GHZ[rawUnit];
      if (factor === undefined) {
        return issue(key, "invalid_unit", `${key} uses unsupported frequency unit "${rawUnit}".`);
      }
      value *= spec.kind === "frequency_ghz" ? factor : factor * 1_000;
    }
  } else if (spec.kind === "conductivity_s_per_m") {
    if (rawUnit && rawUnit !== "s/m") {
      return issue(key, "invalid_unit", `${key} uses unsupported conductivity unit "${rawUnit}".`);
    }
  } else if (rawUnit) {
    return issue(key, "invalid_unit", `${key} is unitless and cannot use "${rawUnit}".`);
  }

  if (spec.kind === "integer" && !Number.isInteger(value)) {
    return issue(key, "invalid_number", `${key} must be an integer.`);
  }
  if (spec.minimum !== undefined && value < spec.minimum) {
    return issue(key, "invalid_value", `${key} must be at least ${spec.minimum}.`);
  }
  if (spec.maximum !== undefined && value > spec.maximum) {
    return issue(key, "invalid_value", `${key} must be at most ${spec.maximum}.`);
  }
  return { ok: true, value: canonicalNumber(value) };
}

function normaliseOutputList(key: string, rawValue: string): SimulationParamNormalization {
  const rawItems = rawValue
    .split(/\s*(?:,|;|\band\b)\s*/i)
    .map((item) => item.trim())
    .filter(Boolean);
  if (rawItems.length === 0) {
    return issue(key, "invalid_value", `${key} must name at least one output.`);
  }
  const outputs: RequestedSimulationOutput[] = [];
  for (const item of rawItems) {
    const compact = compactToken(item);
    if (compact === "nearfield") {
      return issue(
        key,
        "invalid_enum",
        "near_field is ambiguous; request near_field_e, near_field_h, or both.",
      );
    }
    const output = OUTPUT_ALIASES[compact] ??
      (REQUESTED_OUTPUT_VALUES.find((candidate) => compactToken(candidate) === compact) as
        | RequestedSimulationOutput
        | undefined);
    if (!output) {
      return issue(
        key,
        "invalid_enum",
        `${key} contains unsupported output "${item}"; allowed: ${REQUESTED_OUTPUT_VALUES.join(", ")}.`,
      );
    }
    if (!outputs.includes(output)) outputs.push(output);
  }
  return { ok: true, value: outputs.join(",") };
}

export function normalizeSimulationParam(
  rawKey: string,
  rawValue: string,
  options: { requireExplicitUnit?: boolean } = {},
): SimulationParamNormalization {
  const key = rawKey.trim().toLowerCase();
  const spec = PARAMETER_SPECS[key];
  if (!spec) {
    if (!rawValue.trim() || /[\u0000-\u001f\u007f]/.test(rawValue)) {
      return issue(key, "invalid_value", `${key || "parameter"} must be a non-empty printable value.`);
    }
    return { ok: true, value: rawValue.trim() };
  }

  if (
    spec.kind === "length_mm" ||
    spec.kind === "frequency_ghz" ||
    spec.kind === "frequency_mhz" ||
    spec.kind === "conductivity_s_per_m" ||
    spec.kind === "dimensionless" ||
    spec.kind === "integer"
  ) {
    return parseQuantity(key, rawValue, spec, options.requireExplicitUnit === true);
  }
  if (spec.kind === "boolean") {
    const token = compactToken(rawValue);
    if (["true", "yes", "on", "enabled", "enable", "1"].includes(token)) {
      return { ok: true, value: "true" };
    }
    if (["false", "no", "off", "disabled", "disable", "0"].includes(token)) {
      return { ok: true, value: "false" };
    }
    return issue(key, "invalid_enum", `${key} must be true or false.`);
  }
  if (spec.kind === "enum") {
    const token = compactToken(rawValue);
    const alias = spec.aliases?.[token];
    const value = alias ?? spec.values.find((candidate) => compactToken(candidate) === token);
    if (!value) {
      return issue(
        key,
        "invalid_enum",
        `${key} must be one of: ${spec.values.join(", ")}.`,
      );
    }
    return { ok: true, value };
  }
  if (spec.kind === "output_list") {
    return normaliseOutputList(key, rawValue);
  }

  const value = rawValue.trim().replace(/^['"]|['"]$/g, "").replace(/\s+/g, " ");
  if (!value || value.length > 160 || /[\u0000-\u001f\u007f]/.test(value)) {
    return issue(key, "invalid_value", `${key} must be a non-empty printable name.`);
  }
  return { ok: true, value };
}

export function normalizeSimulationParams(
  params: Record<string, string>,
  options: { requireExplicitUnitsFor?: ReadonlySet<string> } = {},
): { params: Record<string, string>; issues: SimulationRequestIssue[] } {
  const normalized: Record<string, string> = {};
  const issues: SimulationRequestIssue[] = [];
  for (const [rawKey, rawValue] of Object.entries(params)) {
    const key = rawKey.trim().toLowerCase();
    const result = normalizeSimulationParam(key, rawValue, {
      requireExplicitUnit: options.requireExplicitUnitsFor?.has(key) === true,
    });
    if (result.ok) normalized[key] = result.value;
    else issues.push(result.issue);
  }

  const start = Number(normalized.sweep_start_ghz);
  const stop = Number(normalized.sweep_stop_ghz);
  if (Number.isFinite(start) && Number.isFinite(stop) && start >= stop) {
    issues.push({
      key: "sweep_stop_ghz",
      code: "invalid_value",
      message: "sweep_stop_ghz must be greater than sweep_start_ghz.",
    });
  }
  const minPasses = Number(normalized.mesh_min_passes);
  const maxPasses = Number(normalized.mesh_max_passes);
  if (Number.isFinite(minPasses) && Number.isFinite(maxPasses) && minPasses > maxPasses) {
    issues.push({
      key: "mesh_max_passes",
      code: "invalid_value",
      message: "mesh_max_passes must be greater than or equal to mesh_min_passes.",
    });
  }
  return { params: normalized, issues };
}
