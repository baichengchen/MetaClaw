import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const REPOSITORY_ROOT = path.resolve(import.meta.dirname, "..", "..");

describe("generated Windows uninstaller scope", () => {
  it("embeds exact-target isolation in the generated Windows uninstaller", () => {
    const setupSource = fs.readFileSync(
      path.join(REPOSITORY_ROOT, "src", "installer", "setup.ts"),
      "utf8",
    );

    expect(setupSource).toContain('"    if (exactTargetOnly) return installs;"');
    expect(setupSource).toContain('"    if (!exactTargetOnly) RemoveDesktopShortcuts();"');
    expect(setupSource).toContain('"    if (!exactTargetOnly) CleanupBinDir(binDir);"');
    expect(setupSource).toContain("not_a_recognized_metaclaw_install");
  });
});
