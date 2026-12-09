import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const { dispatch, runChannels } = vi.hoisted(() => ({
  dispatch: vi.fn().mockResolvedValue(undefined),
  runChannels: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("../commands/metaclaw.js", () => ({ metaClawCommand: dispatch }));
vi.mock("../channels/channel-runner.js", () => ({ runChannels }));

import { buildProgram } from "../cli/build-program.js";

const runtimeFlags = [
  "--project", "tmp/cli-options-fixture", "--provider", "openai",
  "--model", "test-model", "--openai-api-key", "test-only-openai-value",
  "--anthropic-api-key", "test-only-anthropic-value",
  "--flask-app", "tmp/cli-options-fixture/app.py", "--flask-port", "8517",
  "--flask-conda-env", "", "--flask-python", "test-python",
  "--overlay", "--tray", "--notify-interval", "9",
];
const runtimeOptions = {
  project: "tmp/cli-options-fixture", provider: "openai", model: "test-model",
  openaiApiKey: "test-only-openai-value", anthropicApiKey: "test-only-anthropic-value",
  flaskApp: "tmp/cli-options-fixture/app.py", flaskPort: "8517",
  flaskCondaEnv: "", flaskPython: "test-python", overlay: true, tray: true, notifyInterval: "9",
};

describe("subcommand runtime options", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    // Bot parsing must not consume the developer's channel/provider settings.
    for (const name of [
      "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "METACLAW_TELEGRAM_TOKEN",
      "METACLAW_TELEGRAM_ALLOWED_USERS", "METACLAW_WHATSAPP",
      "METACLAW_WHATSAPP_ALLOWED_NUMBERS", "METACLAW_WHATSAPP_REPORT_NUMBER",
      "METACLAW_WHATSAPP_REPORT_INTERVAL_MIN", "METACLAW_WECHAT",
      "METACLAW_WECHAT_CONTACT",
    ]) vi.stubEnv(name, "");
  });
  afterEach(() => vi.unstubAllEnvs());

  it.each([
    { name: "simulate", args: ["simulate", "demo", "--freq", "2.4"], prompt: "simulate demo frequency_ghz=2.4" },
    { name: "paper-reproduce", args: ["paper-reproduce", "paper.pdf", "--run-simulation"], prompt: "paper reproduce paper.pdf run_simulation=true" },
    { name: "fabricate", args: ["fabricate", "demo"], prompt: "fabricate demo" },
    { name: "list", args: ["list", "skills"], prompt: "list skills" },
    { name: "status", args: ["status"], prompt: "status" },
  ])("forwards explicit root runtime configuration to $name", async ({ args, prompt }) => {
    await buildProgram().parseAsync([...runtimeFlags, ...args], { from: "user" });
    expect(dispatch).toHaveBeenCalledExactlyOnceWith({ ...runtimeOptions, prompt });
    expect(runChannels).not.toHaveBeenCalled();
  });

  it("keeps explicit subcommand overrides ahead of root values, including provider none", async () => {
    await buildProgram().parseAsync([
      ...runtimeFlags, "simulate", "demo", "--provider", "none",
      "--project", "tmp/other-project", "--flask-port", "8521",
    ], { from: "user" });
    expect(dispatch).toHaveBeenCalledExactlyOnceWith({
      ...runtimeOptions, provider: "none", project: "tmp/other-project", flaskPort: "8521", prompt: "simulate demo",
    });
  });

  it("does not forward root prompt or machine/desktop launch modes into a subcommand", async () => {
    await buildProgram().parseAsync([
      "--prompt", "different action", "--queue-audit-yaml", "input: fixture",
      "--execute-queue-plan-yaml", "tasks: []", "--desktop-mode", "--non-interactive", "status",
    ], { from: "user" });
    expect(dispatch).toHaveBeenCalledOnce();
    const options = dispatch.mock.calls[0][0];
    expect(options.prompt).toBe("status");
    for (const key of ["queueAuditYaml", "executeQueuePlanYaml", "queueAuditJson", "executeQueuePlanJson", "desktopMode", "nonInteractive"])
      expect(options).not.toHaveProperty(key);
  });

  it("forwards model, provider and runtime endpoint overrides to the bot engine without starting channels", async () => {
    await buildProgram().parseAsync([...runtimeFlags, "bot"], { from: "user" });
    expect(runChannels).toHaveBeenCalledExactlyOnceWith({
      engine: {
        projectPath: runtimeOptions.project, provider: "openai", model: "test-model",
        openAiApiKey: runtimeOptions.openaiApiKey, anthropicApiKey: runtimeOptions.anthropicApiKey,
        flaskScriptPath: runtimeOptions.flaskApp, flaskPort: 8517, flaskCondaEnv: "", flaskPythonCommand: "test-python",
      },
      telegram: undefined, whatsapp: undefined, wechat: undefined,
    });
    expect(dispatch).not.toHaveBeenCalled();
  });
});
