import { describe, expect, it } from "vitest";
import { applyTorchBuildToLock, classifyNvidiaGpu, parseNvidiaGpuCsv, renderTorchPipRequirements, selectTorchBuild } from "../installer/online/torch.js";
import { torchBuilds as catalog } from "../installer/online/installer-data.js";

const inventory = (csv: string) => ({ devices: parseNvidiaGpuCsv(csv) });
const blackwell = inventory("0, NVIDIA GeForce RTX 5090, 591.44, 12.0");

describe("Windows installer PyTorch selection", () => {
  it("selects WiTwin-compatible CUDA 12.8 for the user's RTX 5090", () => {
    expect(selectTorchBuild("auto", blackwell)).toMatchObject({ id: "cu128", version: "2.10.0+cu128", cuda: "12.8" });
  });
  it("selects the common Torch 2.10 / Vision 0.25 pair and retains unavailable indices as references", () => {
    expect(selectTorchBuild("cu128", blackwell)).toMatchObject({ id: "cu128", version: "2.10.0+cu128", torchvision: { version: "0.25.0+cu128" } });
    expect(selectTorchBuild("cu130", blackwell).reason).toContain("experimental");
    expect(() => selectTorchBuild("cu132", blackwell)).toThrow("--torch");
    expect(catalog.selectionPriority).toEqual(["cu128", "cu126", "cu130"]);
  });
  it("preserves older GPU support and compares full driver versions", () => {
    expect(selectTorchBuild("auto", inventory("0, GTX 1080, 580.88, 6.1")).id).toBe("cu126");
    expect(selectTorchBuild("auto", inventory("0, RTX 4090, 580.87, 8.9")).id).toBe("cu128");
    expect(selectTorchBuild("auto", inventory("0, RTX 4090, 580.88, 8.9")).id).toBe("cu128");
    expect(selectTorchBuild("auto", inventory("0, RTX 3090, 561.16, 8.6")).id).toBe("cpu");
  });
  it("does not give Blackwell a CUDA 12.6 wheel when its driver is too old", () => {
    const old = inventory("0, RTX 5090, 572.61, 12.0");
    expect(selectTorchBuild("auto", old)).toMatchObject({ id: "cu128", version: "2.10.0+cu128" });
    expect(selectTorchBuild("auto", inventory("0, RTX 5090, 572.60, 12.0")).id).toBe("cpu");
    expect(() => selectTorchBuild("cu126", old)).toThrow("architecture");
    expect(() => selectTorchBuild("cu130", old)).toThrow("580.88");
  });
  it("reports CPU fallbacks for failed discovery, missing GPUs, and unknown architectures", () => {
    expect(selectTorchBuild("auto", { devices: [], reason: "Driver probe failed" })).toMatchObject({ id: "cpu", reason: expect.stringContaining("Driver probe failed") });
    expect(selectTorchBuild("auto", inventory("")).id).toBe("cpu");
    expect(selectTorchBuild("auto", inventory("0, Future GPU, 999.99, 13.0")).id).toBe("cpu");
    expect(selectTorchBuild("cpu", blackwell).id).toBe("cpu");
    expect(() => selectTorchBuild("cu129", blackwell)).toThrow("--torch");
  });
  it("requires a common compatible build across visible GPUs", () => {
    const mixed = inventory("0, GTX 1080, 591.44, 6.1\n1, RTX 5090, 591.44, 12.0");
    expect(selectTorchBuild("auto", mixed).id).toBe("cpu");
    expect(selectTorchBuild("auto", inventory("0, RTX 3090, 591.44, 8.6\n1, RTX 5090, 591.44, 12.0")).id).toBe("cu128");
  });
  it("rejects malformed or ambiguous GPU query output", () => {
    for (const csv of ["0, GPU, 591.44, broken", "0, GPU, 591.44, 12.0\n0, GPU, 591.44, 12.0", "0, GPU, broken, 12.0"]) {
      expect(() => parseNvidiaGpuCsv(csv)).toThrow("metadata");
    }
    expect(parseNvidiaGpuCsv('0, "NVIDIA GPU, test", 591.44, 12.0')[0].name).toBe("NVIDIA GPU, test");
  });
  it("uses the local complete NVIDIA model reference when a driver omits compute capability", () => {
    expect(selectTorchBuild("auto", inventory("0, NVIDIA GeForce RTX 5090, 591.44, [N/A]")).id).toBe("cu128");
    expect(classifyNvidiaGpu(inventory("0, Quadro K2200, 591.44, [N/A]").devices[0])?.id).toBe("maxwell");
    expect(selectTorchBuild("auto", inventory("0, NVIDIA GeForce RTX 5090, 591.44, 13.0")).id).toBe("cpu");
    expect(catalog.architectures.flatMap((architecture) => architecture.models).length).toBeGreaterThan(400);
    expect(catalog.cudaLibraries.map((entry) => entry.id)).toEqual(["cu117", "cu118", "cu121", "cu124", "cu126", "cu128", "cu129", "cu130", "cu132"]);
    expect(catalog.architectures.every((architecture) => architecture.models.length > 0)).toBe(true);
  });
  it("changes only torch and its official index while preserving required wheel hashes", () => {
    const base = "--require-hashes\n--only-binary=:all:\nnumpy==1.2 --hash=sha256:abc\ntorch==2.10.0 --hash=sha256:29b7009dba4b7a1c960260fc8ac85022c784250af43af9fb0ebafc9883782ebd\ntorchvision==0.25.0 --hash=sha256:ea580ffd6094cc01914ad32f8c8118174f18974629af905cea08cb6d5d48c7b7\n";
    const selected = selectTorchBuild("cu130", blackwell);
    const result = applyTorchBuildToLock(base, selected);
    expect(result).toContain("--extra-index-url https://download.pytorch.org/whl/cu130\n");
    expect(result).toContain("torch==2.10.0+cu130 --hash=sha256:218ae0f323d5ebe8f2770e46cbfb7bbff9af2c8d192d5187878d0964d43c8b71");
    expect(result).toContain("torchvision==0.25.0+cu130 --hash=sha256:ce5c80ade0b6cdf398e86978ab72d41737da64599d22d36f67eebe536c039552");
    const pip = renderTorchPipRequirements(result, selected);
    expect(pip).toContain(`torch @ ${selected.wheel.url} --hash=sha256:${selected.wheel.sha256}`);
    expect(pip).toContain(`torchvision @ ${selected.torchvision.wheel.url} --hash=sha256:${selected.torchvision.wheel.sha256}`);
    expect(pip).not.toContain("--extra-index-url");
    expect(pip).toContain("numpy==1.2 --hash=sha256:abc\n");
    expect(result).toContain("torch==2.10.0+cu130");
    expect(renderTorchPipRequirements(base, selectTorchBuild("cpu"))).toBe(base);
    expect(result).toContain("numpy==1.2 --hash=sha256:abc\n");
    expect(applyTorchBuildToLock(base, selectTorchBuild("cpu"))).toBe(base);
    expect(() => applyTorchBuildToLock(base.replace("torch==2.10.0", "torch==2.14.0"), selected)).toThrow("matrix");
    expect(() => applyTorchBuildToLock(base + "--extra-index-url https://example.org\n", selected)).toThrow("index override");
  });
});
