import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { queryLlm } from "../metaclaw/llm-provider.js";
import { fetchWithTimeout } from "../utils/fetch-timeout.js";

vi.mock("../utils/fetch-timeout.js", () => ({ fetchWithTimeout: vi.fn() }));

const mockedFetch = vi.mocked(fetchWithTimeout);

beforeEach(() => {
  mockedFetch.mockResolvedValue(new Response(JSON.stringify({
    choices: [{ message: { content: "mock answer" } }],
    content: [{ type: "text", text: "mock answer" }],
  }), { status: 200 }));
  for (const provider of ["OPENAI", "ANTHROPIC", "GROQ", "DEEPSEEK", "GEMINI", "MISTRAL"]) {
    vi.stubEnv(`${provider}_API_KEY`, "synthetic-request-test-key");
    vi.stubEnv(`${provider}_MODEL`, "");
    vi.stubEnv(`${provider}_BASE_URL`, "");
  }
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetAllMocks();
});

function requestBody(): Record<string, unknown> {
  expect(mockedFetch).toHaveBeenCalledOnce();
  return JSON.parse(mockedFetch.mock.calls[0][1].body as string) as Record<string, unknown>;
}

describe("LLM provider request compatibility", () => {
  it.each(["gpt-6-astra", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5-mini", "o3"])(
    "uses the reasoning token limit for OpenAI %s",
    async (model) => {
      const reply = await queryLlm({ provider: "openai", model, prompt: "Test prompt" });
      expect(mockedFetch.mock.calls[0][0]).toBe("https://api.openai.com/v1/chat/completions");
      expect(requestBody()).toEqual({
        model,
        max_completion_tokens: 4096,
        messages: [{ role: "user", content: "Test prompt" }],
      });
      expect(reply.text).toBe("mock answer");
    },
  );

  it("preserves an explicitly requested reasoning token budget", async () => {
    await queryLlm({ provider: "openai", model: "gpt-6-astra", prompt: "Test", maxTokens: 2048 });
    expect(requestBody().max_completion_tokens).toBe(2048);
  });

  it("preserves the existing token budget for an established nonreasoning OpenAI model", async () => {
    await queryLlm({ provider: "openai", model: "gpt-4.1", prompt: "Test" });
    expect(requestBody()).toEqual({
      model: "gpt-4.1",
      max_tokens: 800,
      messages: [{ role: "user", content: "Test" }],
    });
  });

  it.each([
    ["groq", "openai/gpt-oss-120b"],
    ["deepseek", "deepseek-v4-flash"],
  ] as const)("keeps the compatible-provider token field for %s", async (provider, model) => {
    await queryLlm({ provider, prompt: "Test", maxTokens: 1200 });
    expect(requestBody()).toEqual({
      model,
      max_tokens: 1200,
      temperature: 0.1,
      messages: [{ role: "user", content: "Test" }],
    });
  });

  it.each(["claude-sonnet-5", "claude-opus-5", "claude-fable-5-1"])(
    "omits unsupported sampling and reserves reasoning tokens for %s",
    async (model) => {
      const reply = await queryLlm({ provider: "claude", model, prompt: "Test" });
      expect(mockedFetch.mock.calls[0][0]).toBe("https://api.anthropic.com/v1/messages");
      expect(requestBody()).toEqual({
        model,
        max_tokens: 4096,
        messages: [{ role: "user", content: "Test" }],
      });
      expect(reply.text).toBe("mock answer");
    },
  );

  it("uses the supported Claude default and preserves an explicit budget", async () => {
    await queryLlm({ provider: "claude", prompt: "Test", maxTokens: 1800 });
    expect(requestBody()).toEqual({
      model: "claude-sonnet-4-6",
      max_tokens: 1800,
      messages: [{ role: "user", content: "Test" }],
    });
  });
});
