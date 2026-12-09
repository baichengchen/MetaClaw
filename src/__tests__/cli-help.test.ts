import { describe, expect, it } from "vitest";
import { buildProgram } from "../cli/build-program.js";

describe("CLI help", () => {
  it("directs users to registered workflows without advertising the rejected design loop", () => {
    const help = buildProgram().helpInformation();
    expect(help).toContain("simulate <skill> or paper-reproduce <path>");
    expect(help).toContain("Legacy unbound design commands are disabled.");
    expect(help).not.toContain("Start autonomous design loop");
    expect(help).not.toContain("metaclaw> design <spec>");
  });
});
