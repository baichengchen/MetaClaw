import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";


describe("Windows source setup script", () => {
  it("uses runtime error checks inside blocks and matches the package Node floor", () => {
    const script = fs.readFileSync(path.resolve("setup.bat"), "utf8");

    expect(script).not.toContain("%errorlevel%");
    expect(script).toContain("if errorlevel 1 (");
    expect(script).toContain("node-v22.12.0-x64.msi");
    expect(script).toContain("a>22||(a===22&&b>=12)");
  });
});
