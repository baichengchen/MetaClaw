/** Original model-binding v1 verifier only. New records declare YAML/2. */
const lexicalCompare = (a: string, b: string): number => a < b ? -1 : a > b ? 1 : 0;
export function legacyJcsSerialize(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(legacyJcsSerialize).join(",")}]`;
  if (value !== null && typeof value === "object") {
    return `{${Object.entries(value as Record<string, unknown>)
      .filter(([, entry]) => entry !== undefined)
      .sort(([a], [b]) => lexicalCompare(a, b))
      .map(([key, entry]) => `${JSON.stringify(key)}:${legacyJcsSerialize(entry)}`)
      .join(",")}}`;
  }
  return JSON.stringify(value);
}

