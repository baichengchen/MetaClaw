import { execFileSync } from "node:child_process";
import path from "node:path";
import { describe, expect, it } from "vitest";

import { computeWebUiRuntimeFingerprint } from "../metaclaw/flask-bridge.js";


describe("cross-runtime WebUI identity", () => {
  it("matches the standard-library Python implementation", () => {
    const runtimeRoot = path.resolve("python", "simulation");
    const interpreter = process.env.METACLAW_PYTHON ||
      (process.platform === "win32" ? "python" : "python3");
    const fromPython = execFileSync(
      interpreter,
      [path.join(runtimeRoot, "runtime_identity.py"), runtimeRoot],
      { encoding: "utf8", timeout: 15_000 },
    ).trim();

    expect(fromPython).toBe(
      computeWebUiRuntimeFingerprint(path.join(runtimeRoot, "app.py")),
    );
  });
});
