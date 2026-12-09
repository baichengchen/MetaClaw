import { afterEach, describe, expect, it } from "vitest";
import {
  getProviderDefinition,
  resolveBedrockModelId,
  resolveBedrockRegion,
  resolveDefaultProviderFromEnv,
  resolveOpenAiCompatibleBaseUrl,
} from "../metaclaw/provider-config.js";

const ORIGINAL_ENV = { ...process.env };

afterEach(() => {
  for (const key of Object.keys(process.env)) {
    if (!(key in ORIGINAL_ENV)) {
      delete process.env[key];
    }
  }
  for (const [key, value] of Object.entries(ORIGINAL_ENV)) {
    if (value === undefined) {
      delete process.env[key];
    } else {
      process.env[key] = value;
    }
  }
});

describe("provider-config", () => {
  it("uses supported defaults for active providers", () => {
    expect(getProviderDefinition("local_hf").defaultModel).toBeUndefined();
    expect(getProviderDefinition("openai").defaultModel).toBe("gpt-5-mini");
    expect(getProviderDefinition("claude").defaultModel).toBe("claude-sonnet-4-6");
    expect(getProviderDefinition("ollama").defaultModel).toBe("gemma3:1b");
    expect(getProviderDefinition("groq").defaultModel).toBe("openai/gpt-oss-120b");
    expect(getProviderDefinition("deepseek").defaultModel).toBe("deepseek-v4-flash");
    expect(getProviderDefinition("deepseek").defaultBaseUrl).toBe("https://api.deepseek.com/v1");
    expect(getProviderDefinition("mistral").defaultModel).toBe("mistral-large-latest");
  });

  it("does not activate local_hf from a machine-specific fallback path", () => {
    for (const key of [
      "METACLAW_LLM_PROVIDER",
      "METACLAW_LOCAL_HF_MODEL_PATH",
      "OPENAI_API_KEY",
      "ANTHROPIC_API_KEY",
      "OLLAMA_MODEL",
      "OLLAMA_BASE_URL",
      "GROQ_API_KEY",
      "DEEPSEEK_API_KEY",
      "GEMINI_API_KEY",
      "MISTRAL_API_KEY",
      "BEDROCK_API_KEY",
      "BEDROCK_MODEL",
      "BEDROCK_PROFILE",
      "AWS_PROFILE",
      "AWS_DEFAULT_PROFILE",
      "AWS_ACCESS_KEY_ID",
      "AWS_SECRET_ACCESS_KEY",
    ]) {
      delete process.env[key];
    }
    expect(resolveDefaultProviderFromEnv()).toBeNull();
  });

  it("normalizes Ollama URLs to the OpenAI-compatible /v1 endpoint", () => {
    process.env.OLLAMA_BASE_URL = "http://localhost:11434";
    expect(resolveOpenAiCompatibleBaseUrl("ollama")).toBe("http://localhost:11434/v1");

    process.env.OLLAMA_BASE_URL = "http://localhost:11434/v1";
    expect(resolveOpenAiCompatibleBaseUrl("ollama")).toBe("http://localhost:11434/v1");
  });

  it("supports Bedrock region aliases and cross-region model prefixes", () => {
    process.env.BEDROCK_REGION = "us-west-2";
    process.env.BEDROCK_CROSS_REGION = "global";

    expect(resolveBedrockRegion()).toBe("us-west-2");
    expect(resolveBedrockModelId("anthropic.claude-3-7-sonnet-20250219-v1:0")).toBe(
      "global.anthropic.claude-3-7-sonnet-20250219-v1:0",
    );
  });
});
