import { describe, expect, it } from "vitest";

import config from "../../vitest.config";

describe("root Vitest configuration", () => {
  it("keeps mobile Firebase emulator tests out of root Vitest discovery", () => {
    const testConfig = (config as { test?: { include?: string[]; exclude?: string[] } }).test ?? {};

    expect(testConfig.include).toEqual(["src/__tests__/**/*.test.ts"]);
    expect(testConfig.exclude).toContain("mobileapp/**");
    expect(testConfig.exclude).toContain("python/**");
  });
});
