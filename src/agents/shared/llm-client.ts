/**
 * shared/llm-client.ts
 * --------------------
 * Thin wrapper around `queryLlm` that worker agents inject in their
 * constructors. Having a single seam makes it trivial to mock the LLM
 * in tests and to swap providers without touching worker code.
 */

import { queryLlm, type LlmQueryOptions } from "../../metaclaw/llm-provider.js";
import type { MetaClawProvider } from "../../metaclaw/parser.js";

export type LlmConfig = {
  provider: MetaClawProvider;
  model?: string;
  openAiApiKey?: string;
  anthropicApiKey?: string;
};

/**
 * Worker-facing LLM seam.
 *
 * Workers never reach into `queryLlm` directly — they call this client so
 * tests can substitute a fake (see `FakeLlmClient` in the test suite).
 */
export interface LlmClient {
  query(prompt: string): Promise<string>;
}

/** Default implementation backed by MetaClaw's provider router. */
export class DefaultLlmClient implements LlmClient {
  constructor(private readonly config: LlmConfig) {}

  async query(prompt: string): Promise<string> {
    if (this.config.provider === "none") {
      // Empty YAML mapping: no provider means no proposed fields or actions.
      return "{}\n";
    }
    const opts: LlmQueryOptions = {
      provider: this.config.provider,
      prompt,
      model: this.config.model,
      openAiApiKey: this.config.openAiApiKey,
      anthropicApiKey: this.config.anthropicApiKey,
    };
    const reply = await queryLlm(opts);
    return reply.text;
  }
}
