import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { config as loadDotEnv } from "dotenv";
import { buildProgram } from "../cli/build-program.js";
import { runCli } from "../cli/run-main.js";

vi.mock("dotenv", () => ({ config: vi.fn() }));
vi.mock("../cli/build-program.js", () => ({ buildProgram: vi.fn() }));
vi.mock("../metaclaw/provider-environment.js", () => ({ captureRuntimeProviderEnvironment: vi.fn(() => ({})) }));

const selected = path.resolve("tmp/synthetic-fresh-install");
const appData = path.resolve("tmp/synthetic-local-app-data");
const oldInstall = path.join(appData, "MetaClaw");
const key = (value: string) => process.platform === "win32" ? path.resolve(value).toLowerCase() : path.resolve(value);
let files: Map<string, Record<string, string>>;
let loaded: string[];
let parsedPython: string | undefined;

beforeEach(() => {
  files = new Map(); loaded = []; parsedPython = undefined;
  vi.stubEnv("METACLAW_INSTALL_DIR", selected);
  vi.stubEnv("LOCALAPPDATA", appData);
  vi.stubEnv("METACLAW_CONFIG_FILE", undefined);
  vi.stubEnv("METACLAW_ENV_FILE", undefined);
  vi.stubEnv("METACLAW_PYTHON", undefined);
  for (const name of ["METACLAW_ANTENNA_CONFIG", "METACLAW_HARP_DISCOVERY_CONFIG", "WITWIN_SOLVER_URL", "ANTENNA_SOLVER_URL"]) {
    vi.stubEnv(name, undefined);
  }
  // No real file content, provider settings, credentials or subprocess is used.
  vi.spyOn(fs, "existsSync").mockImplementation(file => files.has(key(String(file))));
  vi.mocked(loadDotEnv).mockImplementation(options => {
    const file = String(options?.path);
    expect(options?.override).toBe(true);
    loaded.push(path.resolve(file));
    const values = files.get(key(file)) ?? {};
    for (const [name, value] of Object.entries(values)) vi.stubEnv(name, value);
    return { parsed: values };
  });
  vi.mocked(buildProgram).mockReturnValue({ parseAsync: vi.fn(async () => {
    parsedPython = process.env.METACLAW_PYTHON;
  }) } as unknown as ReturnType<typeof buildProgram>);
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllEnvs(); vi.clearAllMocks(); });

function fixture(directory: string, name: string, values: string | Record<string, string>) {
  const file = path.join(directory, name);
  files.set(key(file), typeof values === "string" ? { METACLAW_PYTHON: values } : values);
  return file;
}

describe("explicit CLI configuration precedence", () => {
  it("keeps an explicit installation .env last despite its earlier automatic match", async () => {
    const own = fixture(selected, ".env", "synthetic-new-private-python");
    fixture(selected, ".env.local", "synthetic-new-local-override");
    fixture(oldInstall, ".env", "synthetic-old-private-python");
    fixture(oldInstall, ".env.local", "synthetic-old-local-override");
    vi.stubEnv("METACLAW_CONFIG_FILE", own);
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded.at(-1)).toBe(own);
    expect(loaded.filter(file => key(file) === key(own))).toHaveLength(1);
    expect(parsedPython).toBe("synthetic-new-private-python");
  });

  it("preserves automatic .env.local overrides without an explicit selection", async () => {
    const base = fixture(selected, ".env", "synthetic-base-python");
    const local = fixture(selected, ".env.local", "synthetic-local-python");
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded).toEqual([base, local]);
    expect(parsedPython).toBe("synthetic-local-python");
  });

  it("supports the legacy explicit environment-file alias", async () => {
    const own = fixture(selected, ".env", "synthetic-explicit-alias-python");
    fixture(oldInstall, ".env.local", "synthetic-old-python");
    vi.stubEnv("METACLAW_ENV_FILE", own);
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded.at(-1)).toBe(own);
    expect(parsedPython).toBe("synthetic-explicit-alias-python");
  });

  it("does not inherit omitted solver settings from another installation", async () => {
    const own = fixture(selected, ".env", "synthetic-selected-python");
    const stale = fixture(oldInstall, ".env", {
      METACLAW_ANTENNA_CONFIG: "synthetic-old-antenna.yaml",
      METACLAW_HARP_DISCOVERY_CONFIG: "synthetic-old-discovery.yaml",
      WITWIN_SOLVER_URL: "http://synthetic-old-worker.invalid",
      ANTENNA_SOLVER_URL: "http://synthetic-old-antenna.invalid",
    });
    vi.stubEnv("METACLAW_CONFIG_FILE", own);
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded).not.toContain(stale);
    for (const name of ["METACLAW_ANTENNA_CONFIG", "METACLAW_HARP_DISCOVERY_CONFIG", "WITWIN_SOLVER_URL", "ANTENNA_SOLVER_URL"]) {
      expect(process.env[name]).toBeUndefined();
    }
    expect(parsedPython).toBe("synthetic-selected-python");
  });

  it("retains only same-directory optional settings before explicit values", async () => {
    fixture(selected, ".env", "synthetic-base-python");
    fixture(selected, ".env.local", {
      METACLAW_PYTHON: "synthetic-local-python", METACLAW_ANTENNA_CONFIG: "synthetic-own-antenna.yaml",
    });
    const own = fixture(selected, "chosen.env", "synthetic-explicit-python");
    fixture(oldInstall, ".env.local", { METACLAW_ANTENNA_CONFIG: "synthetic-other-antenna.yaml" });
    vi.stubEnv("METACLAW_CONFIG_FILE", own);
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded).toEqual([path.join(selected, ".env"), path.join(selected, ".env.local"), own]);
    expect(process.env.METACLAW_ANTENNA_CONFIG).toBe("synthetic-own-antenna.yaml");
    expect(parsedPython).toBe("synthetic-explicit-python");
  });

  it("prioritizes METACLAW_CONFIG_FILE when both explicit variables exist", async () => {
    const own = fixture(selected, ".env.local", "synthetic-config-python");
    const alias = fixture(path.resolve("tmp/synthetic-alias"), ".env", "synthetic-alias-python");
    fixture(oldInstall, ".env", "synthetic-old-python");
    vi.stubEnv("METACLAW_CONFIG_FILE", own);
    vi.stubEnv("METACLAW_ENV_FILE", alias);
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded).not.toContain(alias);
    expect(loaded.at(-1)).toBe(own);
    expect(parsedPython).toBe("synthetic-config-python");
  });

  it.skipIf(process.platform !== "win32")("de-duplicates Windows path aliases at the explicit final position", async () => {
    const own = fixture(selected, ".env", "synthetic-selected-python");
    fixture(oldInstall, ".env", "synthetic-old-python");
    vi.stubEnv("METACLAW_CONFIG_FILE", own.toUpperCase());
    await runCli(["node", "app.cjs", "--help"]);
    expect(loaded.filter(file => key(file) === key(own))).toHaveLength(1);
    expect(key(loaded.at(-1)!)).toBe(key(own));
    expect(parsedPython).toBe("synthetic-selected-python");
  });
});
