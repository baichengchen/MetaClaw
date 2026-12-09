import fs from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  queryPersistentLocalHfWorker,
  queryPersistentLocalHfWorkerWithPolicy,
  shutdownPersistentLocalHfWorkers,
} from "../metaclaw/local-hf-worker.js";
import {
  LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
  LOCAL_HF_PLANNER_CERTIFICATION_TIER,
} from "../metaclaw/local-hf-planner-policy.js";

const FAKE_WORKER = String.raw`
from metaclaw_core.yaml_io import dumps, loads
import os
import sys
from pathlib import Path

Path(os.environ["METACLAW_LOCAL_HF_MODEL_PATH"] + ".started").write_text(str(os.getpid()))
count = 0
while True:
    header = sys.stdin.buffer.readline(65)
    if not header:
        break
    if not header.startswith(b"METACLAW-YAML/1 "):
        raise RuntimeError("wrong test framing")
    request = loads(sys.stdin.buffer.read(int(header.split()[1])))
    prompt = request.get("prompt", "")
    if prompt == "hang":
        continue
    if prompt == "oversize":
        sys.stdout.buffer.write(b"METACLAW-YAML/1 1048600\n")
        sys.stdout.buffer.flush()
        continue
    count += 1
    response = {
        "id": request.get("id"),
        "ok": True,
        "text": f"{os.getpid()}:{count}:{len(prompt)}",
    }
    if prompt in {"certified", "lying"}:
        context = request.get("planner_context", {})
        response["planner_policy"] = {
            "mode": "canonical_solve",
            "canonical_solve_eligible": True,
            "reason": "test certification",
            "certification_tier": "canonical_solver_solve",
            "certification_report_sha256": "a" * 64,
            "tool_registry_sha256": (
                "b" * 64 if prompt == "lying" else context.get("tool_registry_sha256")
            ),
            "fixture_corpus_sha256": context.get("fixture_corpus_sha256"),
        }
    if prompt == "multiline":
        response["text"] = "铜 \nsecond line \U0001f600"
    raw = dumps(response).encode("utf-8")
    frame = b"METACLAW-YAML/1 " + str(len(raw)).encode("ascii") + b"\n" + raw
    # Split UTF-8 and header bytes deliberately to exercise incremental framing.
    if prompt == "multiline":
        for byte in frame:
            sys.stdout.buffer.write(bytes([byte]))
            sys.stdout.buffer.flush()
    elif prompt == "malformed":
        sys.stdout.buffer.write(b'{"id":"old-json-protocol"}\n')
    elif prompt == "duplicate":
        raw = b"id: one\nid: two\n"
        sys.stdout.buffer.write(b"METACLAW-YAML/1 " + str(len(raw)).encode("ascii") + b"\n" + raw)
    else:
        sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()
`;

describe("persistent local-HF worker", () => {
  let simulationDir: string;
  const pythonCommand = process.env.METACLAW_PYTHON?.trim() || process.env.PYTHON?.trim() || "python";

  beforeEach(async () => {
    vi.stubEnv("PYTHONPATH", path.join(process.cwd(), "python"));
    const tmpRoot = path.join(process.cwd(), "tmp");
    await fs.mkdir(tmpRoot, { recursive: true });
    simulationDir = await fs.mkdtemp(path.join(tmpRoot, "local-hf-worker-test-"));
    await fs.writeFile(path.join(simulationDir, "local_hf_worker.py"), FAKE_WORKER, "utf8");
  });

  afterEach(async () => {
    await shutdownPersistentLocalHfWorkers();
    vi.unstubAllEnvs();
    await fs.rm(simulationDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  });

  function query(prompt: string, suffix = "a", timeoutMs = 5_000): Promise<string> {
    return queryPersistentLocalHfWorker({
      pythonCommand,
      simulationDir,
      modelPath: path.join(simulationDir, `model-${suffix}`),
      prompt,
      maxTokens: 100,
      timeoutMs,
    });
  }

  function startMarker(suffix: string): string {
    return path.join(simulationDir, `model-${suffix}.started`);
  }

  it("reuses one worker process so model state can remain cached", async () => {
    const first = await query("first");
    const second = await query("second");
    const [firstPid] = first.split(":");
    const [secondPid] = second.split(":");

    expect(firstPid).toBe(secondPid);
    expect(first.split(":")[1]).toBe("1");
    expect(second.split(":")[1]).toBe("2");
  });

  it("preserves multiline Unicode across byte-split YAML frames", async () => {
    expect(await query("multiline")).toBe("铜 \nsecond line 😀");
    expect((await query("铜\n😀")).endsWith(":3")).toBe(true);
  });

  it.each(["malformed", "duplicate"])("rejects %s framing/data without fallback or replay", async (prompt) => {
    await expect(query(prompt, prompt)).rejects.toThrow(/invalid YAML/);
    expect((await query("recovered", prompt)).split(":")[1]).toBe("1");
  });

  it("honors pipe backpressure while retaining bounded concurrent requests", async () => {
    const prompt = "x".repeat(100_000);
    const replies = await Promise.all(
      Array.from({ length: 12 }, (_, index) => query(`${index}${prompt}`)),
    );

    expect(replies).toHaveLength(12);
    expect(new Set(replies.map((reply) => reply.split(":")[0])).size).toBe(1);
    expect(
      replies.every((reply, index) => reply.endsWith(`:${100_000 + String(index).length}`)),
    ).toBe(true);
  });

  it("kills a timed-out worker and starts a clean process for the next request", async () => {
    await expect(query("hang", "timeout", 500)).rejects.toThrow("timed out");
    const recovered = await query("recovered", "timeout");
    expect(recovered.split(":")[1]).toBe("1");
  });

  it("rejects oversized response frames and tears workers down explicitly", async () => {
    await expect(query("oversize", "oversize")).rejects.toThrow("oversized response");

    const before = await query("before", "teardown");
    await shutdownPersistentLocalHfWorkers();
    const after = await query("after", "teardown");
    expect(before.split(":")[0]).not.toBe(after.split(":")[0]);
  });

  it("caps the pending queue instead of accepting unbounded work", async () => {
    const pending = Array.from({ length: 32 }, () => query("hang", "queue", 10_000).catch(() => ""));
    await expect(query("hang", "queue", 10_000)).rejects.toThrow("32-request queue limit");
    await shutdownPersistentLocalHfWorkers();
    await Promise.all(pending);
  });

  it("validates oversized requests before spawning or disturbing a worker", async () => {
    await expect(query("x".repeat(1_048_576), "never-start")).rejects.toThrow(
      "request exceeds 1 MiB",
    );
    await expect(fs.stat(startMarker("never-start"))).rejects.toMatchObject({ code: "ENOENT" });

    const active = await query("active", "active");
    await expect(query("x".repeat(1_048_576), "active")).rejects.toThrow(
      "request exceeds 1 MiB",
    );
    const reused = await query("reused", "active");
    expect(active.split(":")[0]).toBe(reused.split(":")[0]);
    expect(reused.split(":")[1]).toBe("2");
  });

  it("accepts solve eligibility only when worker certification matches the trusted request context", async () => {
    const plannerContext = {
      plannerSchemaVersion: "metaclaw.simulation-tool-plan/1.0",
      toolRegistrySha256: "c".repeat(64),
      fixtureCorpusSha256: LOCAL_HF_PLANNER_CONFORMANCE_CORPUS_SHA256,
    } as const;
    const certified = await queryPersistentLocalHfWorkerWithPolicy({
      pythonCommand,
      simulationDir,
      modelPath: path.join(simulationDir, "model-policy"),
      prompt: "certified",
      maxTokens: 100,
      timeoutMs: 5_000,
      plannerContext,
    });
    const lying = await queryPersistentLocalHfWorkerWithPolicy({
      pythonCommand,
      simulationDir,
      modelPath: path.join(simulationDir, "model-policy"),
      prompt: "lying",
      maxTokens: 100,
      timeoutMs: 5_000,
      plannerContext,
    });

    expect(certified.plannerPolicy).toMatchObject({
      mode: "canonical_solve",
      canonicalSolveEligible: true,
      certificationTier: LOCAL_HF_PLANNER_CERTIFICATION_TIER,
      toolRegistrySha256: plannerContext.toolRegistrySha256,
    });
    expect(lying.plannerPolicy).toMatchObject({
      mode: "plan_only",
      canonicalSolveEligible: false,
    });
  });
});
