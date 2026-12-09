/** Original workflow/control-plane v1 JCS identity. Read-only workflow import
 * and the separately versioned, not-yet-migrated control-plane/1.0 boundary.
 * New workflow artifacts must use canonical-workflow.ts YAML/2 identities. */
import type { CanonicalWorkflowData } from "./canonical-workflow.js";
const MAX_JSON_DEPTH = 64;
const lexicalCompare = (left: string, right: string): number => left < right ? -1 : left > right ? 1 : 0;

export function parseLegacyWorkflowJson(text: string): unknown { return normalizeJson(JSON.parse(text)); }

function normalizeJson(value: unknown, location = "$", depth = 0): CanonicalWorkflowData {
  if (depth > MAX_JSON_DEPTH) throw new Error(`${location} exceeds the JSON depth limit`);
  if (value === null || typeof value === "boolean" || typeof value === "string") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new Error(`${location} must contain only finite numbers`);
    return Object.is(value, -0) ? 0 : value;
  }
  if (Array.isArray(value)) {
    return value.map((entry, index) => normalizeJson(entry, `${location}[${index}]`, depth + 1));
  }
  if (typeof value !== "object") {
    throw new Error(`${location} is not JSON serializable`);
  }
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    throw new Error(`${location} must be a plain JSON object`);
  }
  const result: Record<string, CanonicalWorkflowData> = Object.create(null);
  for (const key of Object.keys(value as Record<string, unknown>).sort(lexicalCompare)) {
    if (key === "__proto__" || key === "constructor" || key === "prototype") {
      throw new Error(`${location} contains a forbidden object key`);
    }
    result[key] = normalizeJson(
      (value as Record<string, unknown>)[key],
      `${location}.${key}`,
      depth + 1,
    );
  }
  return result;
}

/** RFC 8785/JCS-compatible bytes for JSON-only workflow artifacts. */
export function legacyCanonicalWorkflowJson(value: unknown): string {
  const normalized = normalizeJson(value);
  const serialize = (entry: CanonicalWorkflowData): string => {
    if (Array.isArray(entry)) return `[${entry.map(serialize).join(",")}]`;
    if (entry !== null && typeof entry === "object") {
      return `{${Object.keys(entry)
        .sort(lexicalCompare)
        .map((key) => `${JSON.stringify(key)}:${serialize(entry[key]!)}`)
        .join(",")}}`;
    }
    return JSON.stringify(entry);
  };
  return serialize(normalized);
}

