#!/usr/bin/env node

/**
 * Generate a minimal typed summary of validated runtime skill profiles.
 *
 * The YAML profiles remain authoritative. This generator emits only identity,
 * engine, lifecycle, execution/UI gates, execution interface, and exact source
 * bindings. It never copies defaults or infers solver support from flags.
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { isDeepStrictEqual } from "node:util";
import { loads, dumps } from "../src/utils/yaml-codec.mjs";
import { sourceLiteral } from "../src/utils/source-literal.mjs";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPOSITORY_ROOT = path.resolve(SCRIPT_DIR, "..");
const SKILLS_DIR = path.join(REPOSITORY_ROOT, "python", "simulation", "skills");
const ENGINE_CATALOG_PATH = path.join(
  REPOSITORY_ROOT,
  "python",
  "simulation",
  "engine_ids.yaml",
);
const OUTPUT_PATH = path.join(
  REPOSITORY_ROOT,
  "src",
  "generated",
  "runtime-skill-summary.ts",
);
const PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0";
const ENGINE_CATALOG_SCHEMA = "metaclaw.simulation-engine-ids/1.0";
const SUMMARY_SCHEMA = "metaclaw.runtime-skill-summary/2.0";
const MAX_YAML_BYTES = 1024 * 1024;
const KEY_RE = /^[a-z0-9][a-z0-9_.-]{0,127}$/;
const ENGINE_RE = /^[a-z][a-z0-9_]{0,63}$/;

const ENGINE_CATALOG_KEYS = Object.freeze(["schema", "engines"]);
const SUMMARY_KEYS = Object.freeze([
  "key",
  "engine",
  "engines",
  "lifecycle",
  "implemented",
  "ui_enabled",
  "execution_interface",
  "source",
]);
const LIFECYCLE_KEYS = Object.freeze(["status", "maturity"]);
const SOURCE_KEYS = Object.freeze(["path", "bytes", "sha256"]);

function fail(message) {
  throw new Error(`runtime skill summary: ${message}`);
}

function compareText(left, right) {
  return left < right ? -1 : left > right ? 1 : 0;
}

function isPlainObject(value) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return false;
  }
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function requireClosedObject(value, keys, label) {
  if (!isPlainObject(value)) fail(`${label} must be an object`);
  const actual = Object.keys(value).sort();
  const expected = [...keys].sort();
  if (!isDeepStrictEqual(actual, expected)) {
    const missing = expected.filter((key) => !actual.includes(key));
    const unknown = actual.filter((key) => !expected.includes(key));
    fail(
      `${label} has an invalid shape (missing: ${missing.join(", ") || "none"}; ` +
        `unknown: ${unknown.join(", ") || "none"})`,
    );
  }
}

function repositoryPath(value) {
  return path.relative(REPOSITORY_ROOT, value).replaceAll("\\", "/");
}

function readBoundYaml(filePath, label) {
  const metadata = fs.lstatSync(filePath);
  if (!metadata.isFile() || metadata.isSymbolicLink()) {
    fail(`${label} must be a regular non-symbolic-link file`);
  }
  if (metadata.size > MAX_YAML_BYTES) {
    fail(`${label} exceeds ${MAX_YAML_BYTES} bytes`);
  }
  const source = fs.readFileSync(filePath);
  if (source.byteLength !== metadata.size) fail(`${label} changed while being read`);
  let value;
  try {
    value = loads(source, { maxBytes: MAX_YAML_BYTES });
  } catch (error) {
    fail(`${label} is not valid YAML: ${error instanceof Error ? error.message : String(error)}`);
  }
  return {
    value,
    source,
    binding: {
      path: repositoryPath(filePath),
      bytes: source.byteLength,
      sha256: crypto.createHash("sha256").update(source).digest("hex"),
    },
  };
}

function nonEmptyLifecycle(value, label) {
  if (value === undefined) return null;
  if (typeof value !== "string" || value.trim().length === 0) {
    fail(`${label} must be a non-empty string when declared`);
  }
  return value.trim().toLowerCase();
}

function validateCanonicalInterface(profile, engine, engines, defaults, label) {
  const rawInterface = profile.execution_interface;
  const rawCompiler = profile.canonical_compiler;
  if (rawInterface === undefined) {
    if (rawCompiler !== undefined) {
      fail(`${label}.canonical_compiler requires execution_interface`);
    }
    return null;
  }
  if (rawInterface !== "canonical_control_plane") {
    fail(`${label}.execution_interface is unsupported`);
  }
  if (engines !== null && (engines.length !== 1 || engines[0] !== engine)) {
    fail(`${label}.engines is incompatible with canonical_control_plane`);
  }

  const compilerKeys = Object.freeze([
    "schema_version",
    "compiler_id",
    "solver",
    "projection_profile",
    "output_domain",
    "compiler_manifest_sha256",
    "parameters",
  ]);
  requireClosedObject(rawCompiler, compilerKeys, `${label}.canonical_compiler`);
  if (rawCompiler.schema_version !== "metaclaw.canonical-skill-compiler/1.0") {
    fail(`${label}.canonical_compiler has an unsupported schema`);
  }
  if (
    typeof rawCompiler.compiler_id !== "string" ||
    !/^[a-z][a-z0-9_]{0,127}$/.test(rawCompiler.compiler_id)
  ) {
    fail(`${label}.canonical_compiler.compiler_id is invalid`);
  }
  if (rawCompiler.solver !== engine) {
    fail(`${label}.canonical_compiler.solver must match the primary engine`);
  }
  if (
    typeof rawCompiler.projection_profile !== "string" ||
    !/^[A-Za-z][A-Za-z0-9_.-]{0,127}$/.test(rawCompiler.projection_profile)
  ) {
    fail(`${label}.canonical_compiler.projection_profile is invalid`);
  }
  if (!new Set(["near_field", "far_field"]).has(rawCompiler.output_domain)) {
    fail(`${label}.canonical_compiler.output_domain is invalid`);
  }
  if (
    typeof rawCompiler.compiler_manifest_sha256 !== "string" ||
    !/^[0-9a-f]{64}$/.test(rawCompiler.compiler_manifest_sha256)
  ) {
    fail(`${label}.canonical_compiler.compiler_manifest_sha256 is invalid`);
  }
  if (!isPlainObject(rawCompiler.parameters)) {
    fail(`${label}.canonical_compiler.parameters must be an object`);
  }

  const parameterEntries = Object.entries(rawCompiler.parameters).sort(([left], [right]) =>
    compareText(left, right),
  );
  if (parameterEntries.length === 0 || parameterEntries.length > 24) {
    fail(`${label}.canonical_compiler.parameters must contain 1-24 entries`);
  }
  const parameterKeys = Object.freeze([
    "type",
    "default",
    "minimum",
    "maximum",
    "canonical_unit",
  ]);
  const names = [];
  for (const [name, parameter] of parameterEntries) {
    if (!/^[a-z][a-z0-9_]{0,63}$/.test(name)) {
      fail(`${label}.canonical_compiler parameter name is invalid: ${sourceLiteral(name)}`);
    }
    requireClosedObject(
      parameter,
      parameterKeys,
      `${label}.canonical_compiler.parameters.${name}`,
    );
    if (
      parameter.type !== "number" ||
      typeof parameter.default !== "number" ||
      !Number.isFinite(parameter.default) ||
      typeof parameter.minimum !== "number" ||
      !Number.isFinite(parameter.minimum) ||
      typeof parameter.maximum !== "number" ||
      !Number.isFinite(parameter.maximum) ||
      parameter.minimum > parameter.maximum ||
      parameter.default < parameter.minimum ||
      parameter.default > parameter.maximum ||
      typeof parameter.canonical_unit !== "string" ||
      !/^[A-Za-z0-9][A-Za-z0-9/^*._-]{0,31}$/.test(parameter.canonical_unit)
    ) {
      fail(`${label}.canonical_compiler.parameters.${name} is invalid`);
    }
    if (defaults[name] !== parameter.default) {
      fail(`${label}.defaults.${name} must match the canonical parameter default`);
    }
    names.push(name);
  }
  const defaultNames = Object.keys(defaults).sort();
  if (!isDeepStrictEqual(names, defaultNames)) {
    fail(`${label}.defaults must exactly match canonical compiler parameters`);
  }
  return "canonical_control_plane";
}

function validateProfile(profile, filename, registeredEngines, binding) {
  const label = `profile ${sourceLiteral(filename)}`;
  if (!isPlainObject(profile)) fail(`${label} must be an object`);
  if (profile.skill_source === "batch_extracted" || "extraction_errors" in profile) {
    fail(`${label} is a rejected extraction record`);
  }
  if (profile.catalog_schema_version !== PROFILE_SCHEMA) {
    fail(`${label} must declare ${PROFILE_SCHEMA}`);
  }

  const key = typeof profile.key === "string" ? profile.key.trim() : "";
  const stem = path.basename(filename, path.extname(filename)).toLowerCase();
  if (!KEY_RE.test(key) || key !== stem) fail(`${label}.key is invalid or mismatched`);

  const engine = typeof profile.engine === "string" ? profile.engine.trim().toLowerCase() : "";
  if (!ENGINE_RE.test(engine) || !registeredEngines.has(engine)) {
    fail(`${label}.engine is unknown`);
  }
  let engines = null;
  if (profile.engines !== undefined) {
    if (!Array.isArray(profile.engines) || profile.engines.length === 0) {
      fail(`${label}.engines must be a non-empty array`);
    }
    engines = profile.engines.map((value, index) => {
      if (typeof value !== "string") fail(`${label}.engines[${index}] must be a string`);
      const normalized = value.trim().toLowerCase();
      if (!registeredEngines.has(normalized)) fail(`${label}.engines[${index}] is unknown`);
      return normalized;
    });
    if (new Set(engines).size !== engines.length || !engines.includes(engine)) {
      fail(`${label}.engines must be unique and include the primary engine`);
    }
  }

  if (!isPlainObject(profile.defaults)) fail(`${label}.defaults must be an object`);
  if (typeof profile.implemented !== "boolean" || typeof profile.ui_enabled !== "boolean") {
    fail(`${label} requires explicit boolean implemented and ui_enabled fields`);
  }
  const status = nonEmptyLifecycle(profile.status, `${label}.status`);
  const maturity = nonEmptyLifecycle(profile.maturity, `${label}.maturity`);
  if (status === null && maturity === null) fail(`${label} requires an explicit lifecycle`);
  const executionInterface = validateCanonicalInterface(
    profile,
    engine,
    engines,
    profile.defaults,
    label,
  );

  const summary = {
    key,
    engine,
    engines,
    lifecycle: { status, maturity },
    implemented: profile.implemented,
    ui_enabled: profile.ui_enabled,
    execution_interface: executionInterface,
    source: binding,
  };
  requireClosedObject(summary, SUMMARY_KEYS, `${label} summary`);
  requireClosedObject(summary.lifecycle, LIFECYCLE_KEYS, `${label} summary.lifecycle`);
  requireClosedObject(summary.source, SOURCE_KEYS, `${label} summary.source`);
  return summary;
}

function loadEngineCatalog() {
  const loaded = readBoundYaml(ENGINE_CATALOG_PATH, "engine catalog");
  requireClosedObject(loaded.value, ENGINE_CATALOG_KEYS, "engine catalog");
  if (loaded.value.schema !== ENGINE_CATALOG_SCHEMA) {
    fail(`unsupported engine catalog schema ${sourceLiteral(loaded.value.schema)}`);
  }
  if (!Array.isArray(loaded.value.engines) || loaded.value.engines.length === 0) {
    fail("engine catalog engines must be a non-empty array");
  }
  const engines = loaded.value.engines.map((value, index) => {
    if (typeof value !== "string" || !ENGINE_RE.test(value)) {
      fail(`engine catalog engines[${index}] is invalid`);
    }
    return value;
  });
  if (new Set(engines).size !== engines.length) fail("engine catalog contains duplicates");
  return { engines, binding: loaded.binding };
}

function buildSummary() {
  const engineCatalog = loadEngineCatalog();
  const registeredEngines = new Set(engineCatalog.engines);
  const directory = fs.lstatSync(SKILLS_DIR);
  if (!directory.isDirectory() || directory.isSymbolicLink()) {
    fail("skills source must be a regular non-symbolic-link directory");
  }
  const filenames = fs
    .readdirSync(SKILLS_DIR, { withFileTypes: true })
    .filter((entry) => entry.name.endsWith(".yaml"))
    .map((entry) => {
      if (!entry.isFile() || entry.isSymbolicLink()) {
        fail(`profile ${sourceLiteral(entry.name)} must be a regular file`);
      }
      return entry.name;
    })
    .sort(compareText);
  if (filenames.length === 0) fail("skills catalog contains no YAML profiles");

  const profiles = filenames.map((filename) => {
    const loaded = readBoundYaml(path.join(SKILLS_DIR, filename), `profile ${filename}`);
    return validateProfile(loaded.value, filename, registeredEngines, loaded.binding);
  });
  const keys = profiles.map((profile) => profile.key);
  if (new Set(keys).size !== keys.length) fail("skills catalog contains duplicate keys");
  if (!isDeepStrictEqual(keys, [...keys].sort(compareText))) {
    fail("profile keys must sort identically to filenames");
  }

  const core = {
    schema: SUMMARY_SCHEMA,
    profile_schema: PROFILE_SCHEMA,
    engine_catalog: {
      schema: ENGINE_CATALOG_SCHEMA,
      engines: engineCatalog.engines,
      source: engineCatalog.binding,
    },
    profile_count: profiles.length,
    profiles,
    evidence_notice:
      "Profile flags describe catalog gating only; they do not prove solver availability, execution, convergence, or scientific validity.",
  };
  return {
    ...core,
    summary_sha256: crypto.createHash("sha256").update(dumps(core, { sortKeys: true })).digest("hex"),
  };
}

function renderBinding(summary) {
  return `/* eslint-disable */
/**
 * GENERATED FILE. The YAML files under python/simulation/skills are authoritative.
 * Run \`npm run generate:runtime-skill-summary\` instead of editing this file.
 * Flags below are catalog declarations, never solver/runtime/scientific evidence.
 */

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    for (const child of Object.values(value as Record<string, unknown>)) {
      deepFreeze(child);
    }
    Object.freeze(value);
  }
  return value;
}

export const RUNTIME_SKILL_SUMMARY_SCHEMA = ${sourceLiteral(summary.schema)} as const;
export const RUNTIME_SKILL_PROFILE_SCHEMA = ${sourceLiteral(summary.profile_schema)} as const;
export const RUNTIME_SKILL_SUMMARY_SHA256 = ${sourceLiteral(summary.summary_sha256)} as const;
export const RUNTIME_SKILL_SUMMARY_EVIDENCE_NOTICE = ${sourceLiteral(summary.evidence_notice)} as const;
export const RUNTIME_SKILL_ENGINE_CATALOG = deepFreeze(${sourceLiteral(summary.engine_catalog, 2)} as const);
export const RUNTIME_SKILL_SUMMARIES = deepFreeze(${sourceLiteral(summary.profiles, 2)} as const);

export type RuntimeSkillSummary = (typeof RUNTIME_SKILL_SUMMARIES)[number];
export type RuntimeSkillKey = RuntimeSkillSummary["key"];
export type RuntimeSkillEngine = (typeof RUNTIME_SKILL_ENGINE_CATALOG.engines)[number];
export type RuntimeSkillExecutionInterface = RuntimeSkillSummary["execution_interface"];

const RUNTIME_SKILL_KEY_SET: ReadonlySet<string> = new Set(
  RUNTIME_SKILL_SUMMARIES.map((profile) => profile.key),
);

export function isRuntimeSkillKey(value: string): value is RuntimeSkillKey {
  return RUNTIME_SKILL_KEY_SET.has(value);
}

export function findRuntimeSkillSummary(key: string): RuntimeSkillSummary | undefined {
  return RUNTIME_SKILL_SUMMARIES.find((profile) => profile.key === key);
}

export function getRuntimeSkillSummary<const Key extends RuntimeSkillKey>(
  key: Key,
): Extract<RuntimeSkillSummary, { readonly key: Key }> {
  return RUNTIME_SKILL_SUMMARIES.find(
    (profile): profile is Extract<RuntimeSkillSummary, { readonly key: Key }> =>
      profile.key === key,
  )!;
}

export function listRuntimeSkillSummariesByEngine(
  engine: RuntimeSkillEngine,
): readonly RuntimeSkillSummary[] {
  return Object.freeze(
    RUNTIME_SKILL_SUMMARIES.filter(
      (profile) =>
        profile.engine === engine ||
        (profile.engines as readonly RuntimeSkillEngine[] | null)?.includes(engine),
    ),
  );
}
`;
}

function usage() {
  return (
    "usage: node scripts/generate-runtime-skill-summary.js " +
    "(--write | --check | --yaml)"
  );
}

function main() {
  const args = process.argv.slice(2);
  if (args.length !== 1 || !["--write", "--check", "--yaml"].includes(args[0])) {
    console.error(usage());
    return 2;
  }
  const summary = buildSummary();
  if (args[0] === "--yaml") {
    process.stdout.write(dumps(summary));
    return 0;
  }
  const rendered = renderBinding(summary);
  if (args[0] === "--write") {
    fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });
    fs.writeFileSync(OUTPUT_PATH, rendered, "utf8");
    process.stdout.write(dumps({ status: "written", path: repositoryPath(OUTPUT_PATH), profiles: summary.profile_count }));
    return 0;
  }
  if (!fs.existsSync(OUTPUT_PATH)) {
    console.error(
      "runtime skill summary is missing; run npm run generate:runtime-skill-summary",
    );
    return 1;
  }
  const current = fs.readFileSync(OUTPUT_PATH, "utf8");
  if (current !== rendered) {
    console.error(
      "runtime skill summary is stale; run npm run generate:runtime-skill-summary",
    );
    return 1;
  }
  process.stdout.write(dumps({ status: "current", path: repositoryPath(OUTPUT_PATH), profiles: summary.profile_count }));
  return 0;
}

try {
  process.exitCode = main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
