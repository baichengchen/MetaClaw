#!/usr/bin/env node

/**
 * Generate the TypeScript view of the repository component registry.
 *
 * The YAML registry remains authoritative. This generator validates its
 * closed shape before emitting a literal, deeply frozen TypeScript binding.
 * It never imports product code or probes external state.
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
const REGISTRY_PATH = path.join(
  REPOSITORY_ROOT,
  "docs",
  "capabilities",
  "registry.yaml",
);
const OUTPUT_PATH = path.join(
  REPOSITORY_ROOT,
  "src",
  "generated",
  "repository-capabilities.ts",
);
const MAX_REGISTRY_BYTES = 4 * 1024 * 1024;

const ROOT_KEYS = Object.freeze([
  "schema",
  "updated",
  "status_definitions",
  "component_contract",
  "managed_roots",
  "components",
]);
const COMPONENT_KEYS = Object.freeze([
  "id",
  "path",
  "kind",
  "status",
  "summary",
  "read_first",
  "entrypoints",
  "capability_docs",
  "current_capabilities",
  "future",
  "needs_work",
]);
const PATH_FIELDS = Object.freeze([
  "read_first",
  "entrypoints",
  "capability_docs",
]);

function fail(message) {
  throw new Error(`capability registry: ${message}`);
}

function isPlainObject(value) {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    return false;
  }
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function requireClosedObject(value, expectedKeys, label) {
  if (!isPlainObject(value)) fail(`${label} must be an object`);
  const actualKeys = Object.keys(value).sort();
  const wantedKeys = [...expectedKeys].sort();
  if (!isDeepStrictEqual(actualKeys, wantedKeys)) {
    const missing = wantedKeys.filter((key) => !actualKeys.includes(key));
    const unknown = actualKeys.filter((key) => !wantedKeys.includes(key));
    fail(
      `${label} has an invalid shape (missing: ${missing.join(", ") || "none"}; ` +
        `unknown: ${unknown.join(", ") || "none"})`,
    );
  }
}

function requireString(value, label, { allowEmpty = false } = {}) {
  if (typeof value !== "string" || (!allowEmpty && value.length === 0)) {
    fail(`${label} must be a non-empty string`);
  }
  if (value.includes("\u0000")) fail(`${label} contains a NUL byte`);
  return value;
}

function requireStringArray(value, label, { allowEmpty = false } = {}) {
  if (!Array.isArray(value) || (!allowEmpty && value.length === 0)) {
    fail(`${label} must be a non-empty array`);
  }
  return value.map((item, index) =>
    requireString(item, `${label}[${index}]`),
  );
}

function requireRepositoryPath(value, label, { allowDot = false } = {}) {
  const candidate = requireString(value, label);
  if (candidate === "." && allowDot) return candidate;
  if (
    candidate === "." ||
    candidate.startsWith("/") ||
    candidate.includes("\\") ||
    /^[A-Za-z]:/.test(candidate)
  ) {
    fail(`${label} must be a POSIX repository-relative path`);
  }
  const segments = candidate.split("/");
  if (segments.some((segment) => segment === "" || segment === "." || segment === "..")) {
    fail(`${label} contains an unsafe path segment`);
  }
  return candidate;
}

function loadRegistry() {
  const metadata = fs.lstatSync(REGISTRY_PATH);
  if (!metadata.isFile() || metadata.isSymbolicLink()) {
    fail("source must be a regular non-symbolic-link file");
  }
  if (metadata.size > MAX_REGISTRY_BYTES) {
    fail(`source exceeds ${MAX_REGISTRY_BYTES} bytes`);
  }

  const raw = fs.readFileSync(REGISTRY_PATH);
  if (raw.byteLength !== metadata.size) fail("source changed while being read");

  let registry;
  let source;
  try {
    // Git stores this text registry with LF line endings.
    source = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true })
      .decode(raw).replaceAll("\r\n", "\n");
    registry = loads(source, { maxBytes: MAX_REGISTRY_BYTES });
  } catch (error) {
    fail(`source is not valid YAML: ${error instanceof Error ? error.message : String(error)}`);
  }
  requireClosedObject(registry, ROOT_KEYS, "root");
  if (registry.schema !== "metaclaw.repository-components/1.0") {
    fail(`unsupported schema ${sourceLiteral(registry.schema)}`);
  }
  requireString(registry.updated, "updated");
  if (!/^\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}:\d{2}\.\d{3}(?:Z|[+-]\d{2}:\d{2}))?$/.test(registry.updated)
      || !Number.isFinite(Date.parse(registry.updated))) {
    fail("updated must use YYYY-MM-DD or an ISO timestamp with milliseconds and timezone");
  }
  requireRepositoryPath(registry.status_definitions, "status_definitions");
  requireRepositoryPath(registry.component_contract, "component_contract");
  const managedRoots = requireStringArray(registry.managed_roots, "managed_roots");
  for (const [index, root] of managedRoots.entries()) {
    requireRepositoryPath(root, `managed_roots[${index}]`);
  }
  if (new Set(managedRoots).size !== managedRoots.length) {
    fail("managed_roots contains duplicates");
  }
  if (!Array.isArray(registry.components) || registry.components.length === 0) {
    fail("components must be a non-empty array");
  }

  const ids = new Set();
  const paths = new Set();
  for (const [index, component] of registry.components.entries()) {
    const label = `components[${index}]`;
    requireClosedObject(component, COMPONENT_KEYS, label);
    const id = requireString(component.id, `${label}.id`);
    if (!/^[a-z][a-z0-9_]*$/.test(id)) {
      fail(`${label}.id must match ^[a-z][a-z0-9_]*$`);
    }
    if (ids.has(id)) fail(`duplicate component id ${sourceLiteral(id)}`);
    ids.add(id);

    const componentPath = requireRepositoryPath(component.path, `${label}.path`, {
      allowDot: true,
    });
    if (paths.has(componentPath)) {
      fail(`duplicate component path ${sourceLiteral(componentPath)}`);
    }
    paths.add(componentPath);

    for (const field of ["kind", "status", "summary"]) {
      requireString(component[field], `${label}.${field}`);
    }
    for (const field of PATH_FIELDS) {
      const values = requireStringArray(component[field], `${label}.${field}`);
      for (const [valueIndex, value] of values.entries()) {
        requireRepositoryPath(value, `${label}.${field}[${valueIndex}]`);
      }
    }
    for (const field of ["current_capabilities", "future", "needs_work"]) {
      requireStringArray(component[field], `${label}.${field}`);
    }
  }

  return { registry, source };
}

function typedLiteral(value) {
  return sourceLiteral(value);
}

function renderUnion(values) {
  return [...new Set(values)].map((v) => sourceLiteral(v)).join(" | ");
}

function renderBinding(registry, source) {
  const digest = crypto.createHash("sha256").update(source).digest("hex");
  const idUnion = renderUnion(registry.components.map((c) => c.id));
  const kindUnion = renderUnion(registry.components.map((c) => c.kind));
  const statusUnion = renderUnion(registry.components.map((c) => c.status));
  return `/* eslint-disable */
/**
 * GENERATED FILE. Edit docs/capabilities/registry.yaml and run
 * \`npm run generate:capability-bindings\` instead of editing this file.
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

export const REPOSITORY_CAPABILITY_REGISTRY_SHA256 = ${sourceLiteral(digest)} as const;
export const REPOSITORY_CAPABILITY_REGISTRY_SCHEMA = ${sourceLiteral(registry.schema)} as const;
export const REPOSITORY_CAPABILITY_REGISTRY_UPDATED = ${sourceLiteral(registry.updated)} as const;
export const REPOSITORY_STATUS_DEFINITIONS_PATH = ${sourceLiteral(registry.status_definitions)} as const;
export const REPOSITORY_COMPONENT_CONTRACT_PATH = ${sourceLiteral(registry.component_contract)} as const;

export const MANAGED_COMPONENT_ROOTS = deepFreeze(${typedLiteral(registry.managed_roots)} as const);

export type RepositoryComponentId = ${idUnion};
export type RepositoryComponentKind = ${kindUnion};
export type RepositoryComponentStatus = ${statusUnion};

export interface RepositoryComponent {
  readonly id: RepositoryComponentId;
  readonly path: string;
  readonly kind: RepositoryComponentKind;
  readonly status: RepositoryComponentStatus;
  readonly summary: string;
  readonly read_first: readonly string[];
  readonly entrypoints: readonly string[];
  readonly capability_docs: readonly string[];
  readonly current_capabilities: readonly string[];
  readonly future: readonly string[];
  readonly needs_work: readonly string[];
}

export const REPOSITORY_COMPONENTS: readonly RepositoryComponent[] = deepFreeze(${typedLiteral(registry.components)});

const REPOSITORY_COMPONENT_ID_SET: ReadonlySet<string> = new Set(
  REPOSITORY_COMPONENTS.map((component) => component.id),
);

export function isRepositoryComponentId(value: string): value is RepositoryComponentId {
  return REPOSITORY_COMPONENT_ID_SET.has(value);
}

export function findRepositoryComponent(id: string): RepositoryComponent | undefined {
  return REPOSITORY_COMPONENTS.find((component) => component.id === id);
}

export function getRepositoryComponent<const Id extends RepositoryComponentId>(
  id: Id,
): RepositoryComponent & { readonly id: Id } {
  return REPOSITORY_COMPONENTS.find(
    (component): component is RepositoryComponent & { readonly id: Id } =>
      component.id === id,
  )!;
}

export function listRepositoryComponentsByStatus(
  status: RepositoryComponentStatus,
): readonly RepositoryComponent[] {
  return Object.freeze(
    REPOSITORY_COMPONENTS.filter((component) => component.status === status),
  );
}
`;
}

function usage() {
  return "usage: node scripts/generate-capability-bindings.js (--write | --check)";
}

function main() {
  const args = process.argv.slice(2);
  if (args.length !== 1 || !["--write", "--check"].includes(args[0])) {
    console.error(usage());
    return 2;
  }

  const { registry, source } = loadRegistry();
  const rendered = renderBinding(registry, source);
  if (args[0] === "--write") {
    fs.mkdirSync(path.dirname(OUTPUT_PATH), { recursive: true });
    fs.writeFileSync(OUTPUT_PATH, rendered, "utf8");
    console.log(
      dumps({
        status: "written",
        path: path.relative(REPOSITORY_ROOT, OUTPUT_PATH).replaceAll("\\", "/"),
        components: registry.components.length,
      }),
    );
    return 0;
  }

  if (!fs.existsSync(OUTPUT_PATH)) {
    console.error("capability binding is missing; run npm run generate:capability-bindings");
    return 1;
  }
  const current = fs.readFileSync(OUTPUT_PATH, "utf8");
  if (current !== rendered) {
    console.error("capability binding is stale; run npm run generate:capability-bindings");
    return 1;
  }
  console.log(
    dumps({
      status: "current",
      path: path.relative(REPOSITORY_ROOT, OUTPUT_PATH).replaceAll("\\", "/"),
      components: registry.components.length,
    }),
  );
  return 0;
}

try {
  process.exitCode = main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
