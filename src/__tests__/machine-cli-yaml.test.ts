import { afterEach, expect, it, vi } from "vitest";
import { loads } from "../utils/yaml-codec.mjs";

const { create, audit, shutdown } = vi.hoisted(() => ({
  create: vi.fn(), audit: vi.fn(), shutdown: vi.fn().mockResolvedValue(undefined),
}));
vi.mock("../metaclaw/engine.js", () => ({ MetaClawEngine: { create } }));
import { metaClawCommand } from "../commands/metaclaw.js";

afterEach(() => vi.restoreAllMocks());

it("reads YAML machine input, writes one reply after cleanup and sends progress to stderr", async () => {
  create.mockResolvedValue({
    getOverlayHelperEnvironment: () => null,
    onOverlayWindowCommand: vi.fn(), onOverlayShutdownCommand: vi.fn(),
    auditQueuedInstruction: audit, shutdown,
  });
  const result = { action: "enqueue", tasks: [{ action: "model", label: "μ antenna" }] };
  audit.mockImplementation(async (_input, _context, progress) => { progress("checking"); return result; });
  const output: string[] = [];
  vi.spyOn(process.stdout, "write").mockImplementation((chunk) => {
    expect(shutdown).toHaveBeenCalledOnce(); output.push(String(chunk)); return true;
  });
  const runtime = { log: vi.fn(), error: vi.fn(), exit: vi.fn() };
  await metaClawCommand({ project: "tmp/machine-cli-yaml", queueAuditYaml: "input: fixture\ncontext:\n  queued_requests: []\n  running_request: null\n" }, runtime);
  expect(audit.mock.calls[0].slice(0, 2)).toEqual(["fixture", { queued_requests: [], running_request: null }]);
  expect(loads(output.join(""))).toEqual(result);
  expect(runtime.error).toHaveBeenCalledWith("checking");
  expect(runtime.log).not.toHaveBeenCalled();
  expect(create.mock.calls[0][0]).toMatchObject({ overlayEnabled: false, autoOpenWebUi: false });
});

it("rejects overlapping legacy and current machine operations before creating a runtime", async () => {
  create.mockClear();
  await expect(metaClawCommand({ queueAuditYaml: "input: one", queueAuditJson: "{}" })).rejects.toThrow("ambiguous");
  await expect(metaClawCommand({ queueAuditYaml: "input: one", executeQueuePlanYaml: "tasks: []" })).rejects.toThrow("one machine operation");
  expect(create).not.toHaveBeenCalled();
});
