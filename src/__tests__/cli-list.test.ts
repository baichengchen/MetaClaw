import { beforeEach, describe, expect, it, vi } from "vitest";

const { dispatch, runChannels } = vi.hoisted(() => ({
  dispatch: vi.fn().mockResolvedValue(undefined),
  runChannels: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("../commands/metaclaw.js", () => ({ metaClawCommand: dispatch }));
vi.mock("../channels/channel-runner.js", () => ({ runChannels }));

import { buildProgram } from "../cli/build-program.js";

describe("list command", () => {
  beforeEach(() => vi.clearAllMocks());

  it.each([{ args: [] }, { args: ["skills"] }])("dispatches list $args to the skills catalog", async ({ args }) => {
    const program = buildProgram().exitOverride();
    await program.parseAsync(["list", ...args], { from: "user" });
    expect(dispatch).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ prompt: "list skills" }));
    expect(runChannels).not.toHaveBeenCalled();
  });

  it("rejects unsupported jobs before any dispatcher runs and names the allowed choice", async () => {
    let errors = "";
    const program = buildProgram();
    const listCommand = program.commands.find(command => command.name() === "list")!;
    listCommand.exitOverride().configureOutput({
      writeErr: (text) => { errors += text; },
    });
    await expect(program.parseAsync(["list", "jobs"], { from: "user" }))
      .rejects.toMatchObject({ code: "commander.invalidArgument", exitCode: 1 });
    expect(errors).toContain("jobs");
    expect(errors).toContain("skills");
    expect(dispatch).not.toHaveBeenCalled();
    expect(runChannels).not.toHaveBeenCalled();
    const help = listCommand.helpInformation();
    expect(help).toContain("List registered skills");
    expect(help).toContain('choices: "skills"');
    expect(help).not.toContain("or other information");
  });
});
