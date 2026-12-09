import { loads } from "../utils/yaml-codec.mjs";
import { ACTIVE_META_CLAW_PROVIDERS, getProviderDefinition } from "./provider-config.js";

export const RUNTIME_PROVIDER_ENV_KEYS = "METACLAW_RUNTIME_PROVIDER_ENV_KEYS";

const allowed = new Set([
  "BEDROCK_REGION",
  ...ACTIVE_META_CLAW_PROVIDERS.flatMap((provider) => {
    const definition = getProviderDefinition(provider);
    return [definition.apiKeyEnv, definition.baseUrlEnv, definition.modelEnv].filter(
      (key): key is string => Boolean(key),
    );
  }),
]);

/** Preserve only runtime-supplied provider fields across legacy dotenv loading.
 * Values stay in the child's environment and never enter argv or logging.
 */
export function captureRuntimeProviderEnvironment(env: NodeJS.ProcessEnv): Record<string, string> {
  const marker = env[RUNTIME_PROVIDER_ENV_KEYS];
  delete env[RUNTIME_PROVIDER_ENV_KEYS];
  if (marker === undefined) return {};
  try {
    if (marker.length > 4096) throw new Error();
    const keys: unknown = loads(marker, { maxBytes: 4096 });
    if (!Array.isArray(keys) || keys.length > allowed.size
      || keys.some((key) => typeof key !== "string" || !allowed.has(key))
      || new Set(keys).size !== keys.length) throw new Error();
    const captured: Record<string, string> = {};
    for (const key of keys as string[]) {
      const value = env[key];
      if (typeof value !== "string" || value.length > 16384 || /[\r\n\0]/u.test(value)) throw new Error();
      captured[key] = value;
    }
    return captured;
  } catch {
    throw new Error("The runtime supplied invalid provider environment settings.");
  }
}
