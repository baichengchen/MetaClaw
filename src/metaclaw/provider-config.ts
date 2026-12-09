import fs from "node:fs";

export const ACTIVE_META_CLAW_PROVIDERS = [
  "local_hf",
  "openai",
  "claude",
  "ollama",
  "groq",
  "deepseek",
  "gemini",
  "mistral",
  "bedrock",
] as const;

export const META_CLAW_PROVIDERS = [...ACTIVE_META_CLAW_PROVIDERS, "none"] as const;

export type ActiveMetaClawProvider = (typeof ACTIVE_META_CLAW_PROVIDERS)[number];
export type MetaClawProvider = (typeof META_CLAW_PROVIDERS)[number];

export type ProviderTransport = "local-huggingface" | "openai-compatible" | "anthropic" | "bedrock";
export type ProviderUnsupportedParam = "temperature" | "max_tokens";

export type ProviderDefinition = {
  provider: ActiveMetaClawProvider;
  displayName: string;
  transport: ProviderTransport;
  apiKeyEnv?: string;
  baseUrlEnv?: string;
  modelEnv?: string;
  defaultBaseUrl?: string;
  defaultModel?: string;
  unsupportedParams?: ProviderUnsupportedParam[];
};

const PROVIDER_DEFINITIONS: Record<ActiveMetaClawProvider, ProviderDefinition> = {
  local_hf: {
    provider: "local_hf",
    displayName: "Local Hugging Face",
    transport: "local-huggingface",
    modelEnv: "METACLAW_LOCAL_HF_MODEL_PATH",
  },
  openai: {
    provider: "openai",
    displayName: "OpenAI",
    transport: "openai-compatible",
    apiKeyEnv: "OPENAI_API_KEY",
    baseUrlEnv: "OPENAI_BASE_URL",
    modelEnv: "OPENAI_MODEL",
    defaultBaseUrl: "https://api.openai.com/v1",
    defaultModel: "gpt-5-mini",
    unsupportedParams: ["temperature"],
  },
  claude: {
    provider: "claude",
    displayName: "Anthropic Claude",
    transport: "anthropic",
    apiKeyEnv: "ANTHROPIC_API_KEY",
    modelEnv: "ANTHROPIC_MODEL",
    defaultModel: "claude-sonnet-4-6",
  },
  ollama: {
    provider: "ollama",
    displayName: "Ollama",
    transport: "openai-compatible",
    apiKeyEnv: "OLLAMA_API_KEY",
    baseUrlEnv: "OLLAMA_BASE_URL",
    modelEnv: "OLLAMA_MODEL",
    defaultBaseUrl: "http://localhost:11434",
    defaultModel: "gemma3:1b",
  },
  groq: {
    provider: "groq",
    displayName: "Groq",
    transport: "openai-compatible",
    apiKeyEnv: "GROQ_API_KEY",
    baseUrlEnv: "GROQ_BASE_URL",
    modelEnv: "GROQ_MODEL",
    defaultBaseUrl: "https://api.groq.com/openai/v1",
    defaultModel: "openai/gpt-oss-120b",
  },
  deepseek: {
    provider: "deepseek",
    displayName: "DeepSeek",
    transport: "openai-compatible",
    apiKeyEnv: "DEEPSEEK_API_KEY",
    baseUrlEnv: "DEEPSEEK_BASE_URL",
    modelEnv: "DEEPSEEK_MODEL",
    defaultBaseUrl: "https://api.deepseek.com/v1",
    defaultModel: "deepseek-v4-flash",
  },
  gemini: {
    provider: "gemini",
    displayName: "Google Gemini",
    transport: "openai-compatible",
    apiKeyEnv: "GEMINI_API_KEY",
    baseUrlEnv: "GEMINI_BASE_URL",
    modelEnv: "GEMINI_MODEL",
    defaultBaseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    defaultModel: "gemini-2.5-flash",
  },
  mistral: {
    provider: "mistral",
    displayName: "Mistral AI",
    transport: "openai-compatible",
    apiKeyEnv: "MISTRAL_API_KEY",
    baseUrlEnv: "MISTRAL_BASE_URL",
    modelEnv: "MISTRAL_MODEL",
    defaultBaseUrl: "https://api.mistral.ai/v1",
    defaultModel: "mistral-large-latest",
  },
  bedrock: {
    provider: "bedrock",
    displayName: "AWS Bedrock",
    transport: "bedrock",
    apiKeyEnv: "BEDROCK_API_KEY",
    baseUrlEnv: "BEDROCK_BASE_URL",
    modelEnv: "BEDROCK_MODEL",
  },
};

const PROVIDER_MATCHERS: Array<{ provider: MetaClawProvider; pattern: RegExp }> = [
  { provider: "local_hf", pattern: /\b(local[_\s-]?hf|local\s+hugging\s+face|hugging\s+face)\b/i },
  { provider: "openai", pattern: /\b(openai|gpt)\b/i },
  { provider: "claude", pattern: /\b(claude|anthropic)\b/i },
  { provider: "ollama", pattern: /\bollama\b/i },
  { provider: "groq", pattern: /\bgroq\b/i },
  { provider: "deepseek", pattern: /\bdeepseek\b/i },
  { provider: "gemini", pattern: /\b(google\s+gemini|gemini)\b/i },
  { provider: "mistral", pattern: /\b(mistral\s+ai|mistral)\b/i },
  { provider: "bedrock", pattern: /\b(amazon\s+bedrock|aws\s+bedrock|bedrock)\b/i },
  { provider: "none", pattern: /\b(none|off|disable)\b/i },
];

export const PROVIDER_OPTION_TEXT = META_CLAW_PROVIDERS.join(" | ");
export const ACTIVE_PROVIDER_COMMAND_HINT = ACTIVE_META_CLAW_PROVIDERS.join(", ");

export function isMetaClawProvider(value: string | undefined): value is MetaClawProvider {
  if (!value) return false;
  return (META_CLAW_PROVIDERS as readonly string[]).includes(value);
}

export function parseProviderValue(raw: string | undefined): MetaClawProvider | null {
  const normalized = raw?.trim().toLowerCase();
  if (!normalized) return null;
  if (isMetaClawProvider(normalized)) return normalized;
  return findProviderInText(normalized);
}

export function findProviderInText(input: string): MetaClawProvider | null {
  for (const matcher of PROVIDER_MATCHERS) {
    if (matcher.pattern.test(input)) return matcher.provider;
  }
  return null;
}

export function getProviderDefinition(provider: ActiveMetaClawProvider): ProviderDefinition {
  return PROVIDER_DEFINITIONS[provider];
}

export function resolveOpenAiCompatibleBaseUrl(provider: ActiveMetaClawProvider): string {
  const definition = getProviderDefinition(provider);
  const baseUrl =
    (definition.baseUrlEnv ? process.env[definition.baseUrlEnv]?.trim() : "") ||
    definition.defaultBaseUrl ||
    "";
  if (!baseUrl) return "";

  const trimmedBaseUrl = baseUrl.replace(/\/+$/, "");
  if (provider === "ollama" && !/\/v1$/i.test(trimmedBaseUrl)) {
    return `${trimmedBaseUrl}/v1`;
  }

  return trimmedBaseUrl;
}

export function resolveBedrockRegion(): string {
  return (
    process.env.BEDROCK_REGION?.trim() ||
    process.env.BEDROCK_AWS_REGION?.trim() ||
    process.env.AWS_REGION?.trim() ||
    process.env.AWS_DEFAULT_REGION?.trim() ||
    "us-east-1"
  );
}

export function resolveBedrockModelId(model: string): string {
  const crossRegion = process.env.BEDROCK_CROSS_REGION?.trim()?.replace(/\.+$/, "") || "";
  if (!crossRegion) return model;

  const prefix = `${crossRegion}.`;
  return model.startsWith(prefix) ? model : `${prefix}${model}`;
}

export function resolveBedrockBaseUrl(): string {
  const explicit = process.env.BEDROCK_BASE_URL?.trim();
  if (explicit) return explicit;
  return `https://bedrock-mantle.${resolveBedrockRegion()}.api.aws/v1`;
}

function hasProviderEnvironment(provider: ActiveMetaClawProvider): boolean {
  const definition = getProviderDefinition(provider);
  switch (provider) {
    case "local_hf": {
      const modelPath = process.env.METACLAW_LOCAL_HF_MODEL_PATH?.trim() || "";
      return Boolean(modelPath && fs.existsSync(modelPath));
    }
    case "ollama":
      return Boolean(process.env.OLLAMA_MODEL?.trim() || process.env.OLLAMA_BASE_URL?.trim());
    case "bedrock":
      return Boolean(
        process.env.BEDROCK_API_KEY?.trim() ||
          process.env.BEDROCK_MODEL?.trim() ||
          process.env.BEDROCK_PROFILE?.trim() ||
          process.env.AWS_PROFILE?.trim() ||
          process.env.AWS_DEFAULT_PROFILE?.trim() ||
          (process.env.AWS_ACCESS_KEY_ID?.trim() && process.env.AWS_SECRET_ACCESS_KEY?.trim()),
      );
    default:
      return Boolean(definition.apiKeyEnv && process.env[definition.apiKeyEnv]?.trim());
  }
}

export function resolveDefaultProviderFromEnv(): ActiveMetaClawProvider | null {
  const explicit = parseProviderValue(process.env.METACLAW_LLM_PROVIDER);
  if (explicit && explicit !== "none") return explicit;

  for (const provider of ACTIVE_META_CLAW_PROVIDERS) {
    if (hasProviderEnvironment(provider)) return provider;
  }
  return null;
}

export function formatProviderActivationHint(): string {
  return `Use \`provider <name>\` where <name> is ${ACTIVE_PROVIDER_COMMAND_HINT}.`;
}
