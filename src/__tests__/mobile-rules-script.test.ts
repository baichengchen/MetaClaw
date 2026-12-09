import { readFileSync } from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

const repoRoot = path.resolve(__dirname, "..", "..");

describe("mobile Firestore rules test command", () => {
  it("exposes a root command that delegates to the mobile Firebase emulator suite", () => {
    const packageJson = JSON.parse(readFileSync(path.join(repoRoot, "package.json"), "utf8"));
    const mobilePackageJson = JSON.parse(readFileSync(path.join(repoRoot, "mobileapp", "package.json"), "utf8"));
    const runner = readFileSync(
      path.join(repoRoot, "mobileapp", "scripts", "run-firestore-rules-test.mjs"),
      "utf8",
    );

    expect(packageJson.scripts["test:mobile-rules"]).toBe("npm --prefix mobileapp run test:rules");
    expect(mobilePackageJson.scripts["test:rules"]).toBe("node scripts/run-firestore-rules-test.mjs");
    expect(mobilePackageJson.devDependencies["firebase-tools"]).toBeTruthy();
    expect(runner).toContain("firebase-tools");
    expect(runner).toContain("process.execPath");
    expect(runner).toContain("firebase");
    expect(runner).toContain("emulators:exec");
    expect(runner).toContain("node --test test/firestore_rules.test.mjs");
    expect(runner).toContain("tmp");
    expect(runner).toContain("firestore-debug.log");
  });
});
