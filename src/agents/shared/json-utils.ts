/** Strict helpers for consuming data-shaped LLM replies. */
import { loads } from "../../utils/yaml-codec.mjs";

export const MAX_AGENT_LLM_REPLY_CHARS = 65_536;
const MAX_JSON_DEPTH = 16;
const MAX_JSON_NODES = 4_096;
const MAX_OBJECT_KEYS = 256;
const MAX_ARRAY_ITEMS = 2_048;
const MAX_STRING_CHARS = 8_192;
const SAFE_PARAMETER_KEY = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
const FORBIDDEN_KEYS = new Set(["__proto__", "prototype", "constructor"]);

/** Parse one bounded YAML mapping, optionally enclosed by one Markdown fence.
 * Model prose is never searched for a convenient answer or silently repaired. */
export function extractYamlFromLlmReply(text: string): Record<string, unknown> | null {
  if (typeof text !== "string" || text.length === 0 || text.length > MAX_AGENT_LLM_REPLY_CHARS) {
    return null;
  }
  const trimmed = text.trim();
  const fence = /^```(?:yaml|yml)?\r?\n([\s\S]*?)\r?\n```$/i.exec(trimmed);
  return safeMapping(fence ? fence[1]! : trimmed);
}

/** Historical flow-reply compatibility facade. Active owned prompts use YAML. */
export function extractJsonFromLlmReply(text: string): Record<string, unknown> | null {
  if (typeof text !== "string" || text.length === 0 || text.length > MAX_AGENT_LLM_REPLY_CHARS) return null;
  const candidate = firstJsonObject(text);
  return candidate ? safeMapping(candidate) : null;
}

function safeMapping(candidate: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = loads(candidate, { maxBytes: 4 * MAX_AGENT_LLM_REPLY_CHARS, maxDepth: MAX_JSON_DEPTH, maxNodes: MAX_JSON_NODES });
    const budget = { nodes: 0 };
    if (!isSafeJson(parsed, 0, budget) || !isPlainRecord(parsed)) return null;
    return parsed;
  } catch {
    return null;
  }
}

/** Keep only explicitly numeric, finite values under safe parameter names. */
export function toNumericRecord(raw: Record<string, unknown>): Record<string, number> {
  const out: Record<string, number> = Object.create(null);
  let count = 0;
  for (const [key, value] of Object.entries(raw)) {
    if (count >= MAX_OBJECT_KEYS) break;
    if (!SAFE_PARAMETER_KEY.test(key) || FORBIDDEN_KEYS.has(key)) continue;
    if (typeof value !== "number" || !Number.isFinite(value)) continue;
    out[key] = Object.is(value, -0) ? 0 : value;
    count += 1;
  }
  return out;
}

function firstJsonObject(text: string): string | null {
  for (let start = 0; start < text.length; start += 1) {
    if (text[start] !== "{") continue;
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let index = start; index < text.length; index += 1) {
      const character = text[index];
      if (inString) {
        if (escaped) escaped = false;
        else if (character === "\\") escaped = true;
        else if (character === '"') inString = false;
        continue;
      }
      if (character === '"') {
        inString = true;
        continue;
      }
      if (character === "{") {
        depth += 1;
        if (depth > MAX_JSON_DEPTH) break;
      } else if (character === "}") {
        depth -= 1;
        if (depth === 0) return text.slice(start, index + 1);
        if (depth < 0) break;
      }
    }
  }
  return null;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function isSafeJson(value: unknown, depth: number, budget: { nodes: number }): boolean {
  budget.nodes += 1;
  if (depth > MAX_JSON_DEPTH || budget.nodes > MAX_JSON_NODES) return false;
  if (value === null || typeof value === "boolean") return true;
  if (typeof value === "number") return Number.isFinite(value);
  if (typeof value === "string") return value.length <= MAX_STRING_CHARS;
  if (Array.isArray(value)) {
    return value.length <= MAX_ARRAY_ITEMS &&
      value.every((entry) => isSafeJson(entry, depth + 1, budget));
  }
  if (!isPlainRecord(value)) return false;
  const entries = Object.entries(value);
  if (entries.length > MAX_OBJECT_KEYS) return false;
  return entries.every(
    ([key, entry]) =>
      key.length <= 128 &&
      !FORBIDDEN_KEYS.has(key) &&
      isSafeJson(entry, depth + 1, budget),
  );
}
