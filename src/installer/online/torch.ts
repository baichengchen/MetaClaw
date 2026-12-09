import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { torchBuilds as builds } from "./installer-data.js";

export type TorchBuildId = keyof typeof builds.builds;
export type TorchOption = "auto" | TorchBuildId;
export type NvidiaDevice = {
  index: number;
  name: string;
  driverVersion: string;
  computeCapability: string | null;
};
export type NvidiaProbe = { devices: NvidiaDevice[]; reason?: string };
export type TorchSelection = {
  id: TorchBuildId;
  version: string;
  runtimeVersion: string;
  cuda: string | null;
  indexUrl: string;
  torchvision: { version: string; runtimeVersion: string; wheel: { url: string; sha256: string; maxBytes: number } };
  wheel: { url: string; sha256: string; maxBytes: number };
  reason: string;
  devices: NvidiaDevice[];
};

/** One bounded metadata query: no CUDA initialization, package install, or GPU job. */
export function probeNvidiaGpu(): NvidiaProbe {
  if (process.platform !== "win32") return { devices: [], reason: "Automatic GPU selection supports Windows x64 only." };
  // Resolve to an absolute executable before spawning. Empty/relative PATH
  // entries are excluded so setup never searches its working directory.
  const roots = [
    process.env.SystemRoot && path.join(process.env.SystemRoot, "System32"),
    process.env.ProgramFiles && path.join(process.env.ProgramFiles, "NVIDIA Corporation", "NVSMI"),
    ...(process.env.PATH ?? "").split(path.delimiter).map((entry) => entry.replace(/^"|"$/g, "")),
  ];
  const candidates = [...new Set(roots.filter((entry): entry is string => !!entry && path.isAbsolute(entry)))]
    .map((root) => path.join(root, "nvidia-smi.exe"));
  const executable = candidates.find((candidate) => {
    try { const stat = fs.lstatSync(candidate); return stat.isFile() && !stat.isSymbolicLink(); }
    catch { return false; }
  });
  if (!executable) return { devices: [], reason: "NVIDIA driver utility was not found; CPU PyTorch selected." };
  const query = (fields: string) => spawnSync(executable, [`--query-gpu=${fields}`, "--format=csv,noheader,nounits"], {
    shell: false, windowsHide: true, encoding: "utf8", timeout: 10_000, maxBuffer: 64 * 1024,
  });
  let result = query("index,name,driver_version,compute_cap");
  // Older drivers may reject compute_cap; their exact model can still be
  // classified using the local NVIDIA model catalog. Never retry a timeout.
  if (!result.error && result.status !== 0) {
    result = query("index,name,driver_version");
    if (result.status === 0) result.stdout = result.stdout.split(/\r?\n/).filter((line) => line.trim()).map((line) => `${line}, [N/A]`).join("\n");
  }
  if (result.error || result.status !== 0) {
    return { devices: [], reason: "NVIDIA driver/GPU discovery failed or timed out; CPU PyTorch selected." };
  }
  try { return { devices: parseNvidiaGpuCsv(result.stdout) }; }
  catch { return { devices: [], reason: "NVIDIA GPU metadata could not be read safely; CPU PyTorch selected." }; }
}

export function parseNvidiaGpuCsv(output: string): NvidiaDevice[] {
  if (output.length > 64 * 1024) throw new Error("NVIDIA GPU response exceeds its bound");
  const lines = output.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  if (lines.length > 128) throw new Error("Too many NVIDIA GPU entries");
  const indices = new Set<number>();
  return lines.map((line) => {
    const fields = line.split(",").map((field) => field.trim());
    const [driverVersion, reportedCapability] = fields.slice(-2);
    const computeCapability = /^(?:\[N\/A\]|N\/A|Not Supported)$/i.test(reportedCapability) ? null : reportedCapability;
    const index = Number(fields[0]);
    const name = fields.slice(1, -2).join(", ").replace(/^"|"$/g, "");
    if (fields.length < 4 || !/^\d+$/.test(fields[0]) || !Number.isSafeInteger(index) || indices.has(index)
        || !name || name.length > 256 || /[\x00-\x1f\x7f]/.test(name)
        || !/^\d{3,4}\.\d{1,3}(?:\.\d{1,3})?$/.test(driverVersion)
        || (computeCapability !== null && !/^\d{1,2}\.\d$/.test(computeCapability))) throw new Error("Invalid NVIDIA GPU metadata");
    indices.add(index);
    return { index, name, driverVersion, computeCapability };
  }).sort((left, right) => left.index - right.index);
}

function versionAtLeast(actual: string, minimum: string): boolean {
  const a = actual.split(".").map(Number), b = minimum.split(".").map(Number);
  for (let i = 0; i < Math.max(a.length, b.length); i++) {
    if ((a[i] ?? 0) !== (b[i] ?? 0)) return (a[i] ?? 0) > (b[i] ?? 0);
  }
  return true;
}

export function classifyNvidiaGpu(device: NvidiaDevice): typeof builds.architectures[number] | undefined {
  // A reported capability wins over name matching, including unknown future
  // capabilities. Model fallback is only for drivers without that field.
  if (device.computeCapability !== null) return builds.architectures.find((architecture) => architecture.computeCapabilities.includes(device.computeCapability!));
  const normalize = (name: string) => name.toLowerCase().replace(/^nvidia\s+/, "").replace(/\*+$/, "").replace(/\s+/g, " ").trim();
  const name = normalize(device.name);
  const exact = builds.architectures.filter((architecture) => architecture.models.some((model) => normalize(model.name) === name));
  if (exact.length) return exact.length === 1 ? exact[0] : undefined;
  const families = builds.architectures.filter((architecture) => architecture.modelPatterns.some((pattern) => new RegExp(pattern, "i").test(device.name)));
  return families.length === 1 ? families[0] : undefined;
}

function incompatibility(id: Exclude<TorchBuildId, "cpu">, device: NvidiaDevice): string | undefined {
  const build = builds.builds[id];
  const architecture = classifyNvidiaGpu(device);
  const supportedBuilds: readonly string[] = architecture?.cudaBuilds ?? [];
  if (!architecture || !supportedBuilds.includes(id)) return `${device.name} (${architecture?.name ?? "unknown architecture"}, compute ${device.computeCapability ?? "unreported"}) is outside the ${id} architecture list`;
  if (!versionAtLeast(device.driverVersion, build.minimumWindowsDriver)) {
    return `${device.name} driver ${device.driverVersion} is below the supported ${id} driver ${build.minimumWindowsDriver}`;
  }
  return undefined;
}

/** Select a compatible pinned build in the locally configured preference order. */
export function selectTorchBuild(option: string = "auto", probe?: NvidiaProbe): TorchSelection {
  const options = ["auto", ...Object.keys(builds.builds)];
  if (!options.includes(option)) throw new Error(`--torch must be one of: ${options.join(", ")}`);
  const priority = builds.selectionPriority;
  const gpuBuilds = Object.keys(builds.builds).filter((id) => id !== "cpu");
  if (priority.length !== gpuBuilds.length || new Set(priority).size !== priority.length || priority.some((id) => !gpuBuilds.includes(id))) {
    throw new Error("Invalid PyTorch build preference list in the local GPU catalog");
  }
  const inventory = probe ?? (option === "cpu" ? { devices: [] } : probeNvidiaGpu());
  const finish = (id: TorchBuildId, reason: string): TorchSelection => {
    const build = builds.builds[id];
    if ("upstreamCudaMaturity" in build && build.upstreamCudaMaturity.includes("experimental")) {
      reason += ` CUDA ${build.cuda} is experimental in this PyTorch release.`;
    }
    return { id, version: build.version, runtimeVersion: build.runtimeVersion, cuda: build.cuda,
      indexUrl: build.indexUrl, torchvision: { ...build.torchvision, wheel: { ...build.torchvision.wheel } },
      wheel: { ...build.wheel }, reason, devices: inventory.devices.map((device) => ({ ...device })) };
  };
  if (option === "cpu") return finish("cpu", "CPU PyTorch explicitly selected with --torch cpu.");
  const failures: string[] = [];
  const candidates = (option === "auto" ? priority : [option]) as Exclude<TorchBuildId, "cpu">[];
  for (const id of candidates) {
    const problems = inventory.devices.map((device) => incompatibility(id, device)).filter(Boolean);
    if (inventory.devices.length && !inventory.reason && !problems.length) {
      return finish(id, `PyTorch ${builds.builds[id].version} and torchvision ${builds.builds[id].torchvision.version} selected for ${inventory.devices.map((device) => `${device.name} (${classifyNvidiaGpu(device)?.name}, driver ${device.driverVersion}, compute ${device.computeCapability ?? "model lookup"})`).join("; ")}.`);
    }
    failures.push(...problems as string[]);
  }
  const reason = inventory.reason ?? (inventory.devices.length ? failures.join("; ") : "No NVIDIA GPU was detected.");
  if (option !== "auto") throw new Error(`Requested --torch ${option} is incompatible: ${reason}`);
  return finish("cpu", `${reason} Using CPU PyTorch; no NVIDIA driver or system CUDA toolkit is changed.`);
}

/** Keep common package hashes untouched; replace the matched torch/vision pair. */
export function applyTorchBuildToLock(base: string, selection: TorchSelection): string {
  const cpu = builds.builds.cpu;
  const lines = base.split(/\r?\n/);
  for (const [name, pin] of [["torch", cpu], ["torchvision", cpu.torchvision]] as const) {
    const packageLines = lines.filter((line) => new RegExp(`^${name}(?:\\s|[=<>!~@\\[])`, "i").test(line));
    if (packageLines.length !== 1 || packageLines[0] !== `${name}==${pin.version} --hash=sha256:${pin.wheel.sha256}`) {
      throw new Error("Torch build matrix does not match the unified dependency lock");
    }
  }
  if (selection.id === "cpu") return base;
  if (lines.some((line) => /^--(?:extra-)?index-url(?:\s|=)/.test(line))) throw new Error("Unexpected index override in the unified dependency lock");
  const build = builds.builds[selection.id];
  return [`# PyTorch variant: ${selection.id}; official Windows CPython 3.11 wheel.`, `--extra-index-url ${build.indexUrl}`,
    ...lines.map((line) => line.startsWith("torch==") ? `torch==${build.version} --hash=sha256:${build.wheel.sha256}`
      : line.startsWith("torchvision==") ? `torchvision==${build.torchvision.version} --hash=sha256:${build.torchvision.wheel.sha256}` : line)].join("\n");
}

/** Temporary pip input avoids the index's inaccessible R2 mirror links.
 * The installed, hash-bound source lock remains the canonical ==version lock.
 */
export function renderTorchPipRequirements(selectedLock: string, selection: TorchSelection): string {
  if (selection.id === "cpu") return selectedLock;
  const build = builds.builds[selection.id];
  let lines = selectedLock.split(/\r?\n/);
  for (const [name, pin] of [["torch", build], ["torchvision", build.torchvision]] as const) {
    const expected = `${name}==${pin.version} --hash=sha256:${pin.wheel.sha256}`;
    if (lines.filter((line) => line === expected).length !== 1) throw new Error("Selected PyTorch lock differs from its pinned package pair");
    lines = lines.map((line) => line === expected ? `${name} @ ${pin.wheel.url} --hash=sha256:${pin.wheel.sha256}` : line);
  }
  const indexes = lines.filter((line) => /^--(?:extra-)?index-url(?:\s|=)/.test(line));
  if (indexes.length !== 1 || indexes[0] !== `--extra-index-url ${build.indexUrl}`) throw new Error("Selected PyTorch lock differs from its pinned index");
  return lines.filter((line) => line !== indexes[0]).join("\n");
}

/** Human-readable equivalent; setup itself installs its complete hashed lock. */
export function torchInstallCommand(pythonExecutable: string, selection: TorchSelection): string {
  if (!pythonExecutable || /["\r\n\0]/.test(pythonExecutable)) throw new Error("Invalid Python executable for installation summary");
  return `"${pythonExecutable}" -m pip install torch==${selection.version} torchvision==${selection.torchvision.version} --index-url ${selection.indexUrl}`;
}
