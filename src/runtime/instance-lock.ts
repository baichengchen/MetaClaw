import fsSync from "node:fs";
import fs from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";
import { dumps, loads } from "../utils/yaml-codec.mjs";

const LOCK_SCHEMA = "metaclaw.instance-lock/2" as const;
const MAX_LOCK_BYTES = 65_536;

export type ProcessSnapshot = {
  running: boolean;
  pid?: number;
  processName?: string;
  commandLine?: string;
  startedAt?: string;
};

export type InstanceLockRecord = {
  schema?: typeof LOCK_SCHEMA;
  pid: number;
  token: string;
  acquiredAt: string;
  startedAt?: string;
  execPath: string;
  cwd: string;
  argv: string[];
};

export class MetaClawInstanceAlreadyRunningError extends Error {
  readonly pid: number;
  readonly lockPath: string;

  constructor(pid: number, lockPath: string) {
    super(`MetaClaw is already running (pid ${pid}).`);
    this.name = "MetaClawInstanceAlreadyRunningError";
    this.pid = pid;
    this.lockPath = lockPath;
  }
}

export type MetaClawAppInstanceLock = {
  lockPath: string;
  record: InstanceLockRecord;
  release: () => Promise<void>;
  releaseSync: () => void;
};

type AcquireOptions = {
  runtimeDir: string;
  pid?: number;
  argv?: string[];
  cwd?: string;
  execPath?: string;
  now?: () => Date;
  inspectProcess?: (pid: number) => ProcessSnapshot | Promise<ProcessSnapshot>;
};

function defaultInspectProcess(pid: number): ProcessSnapshot {
  if (!Number.isInteger(pid) || pid <= 0) {
    return { running: false };
  }

  if (process.platform === "win32") {
    // Strings are UTF-8/base64 YAML scalars at the OS bridge only. This avoids
    // shell interpolation or an OS-dependent JSON/DateTime serializer.
    const script = [
      "$ErrorActionPreference = 'Stop'",
      `$proc = Get-CimInstance Win32_Process -Filter "ProcessId = ${pid}"`,
      "if (-not $proc) { exit 3 }",
      "function B64($value) { [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([string]$value)) }",
      "'schema: metaclaw.process-snapshot/1'",
      "'pid: ' + $proc.ProcessId",
      "'name_base64: ' + [char]39 + (B64 $proc.Name) + [char]39",
      "'command_line_base64: ' + [char]39 + (B64 $proc.CommandLine) + [char]39",
      // Preserve the legacy Windows PowerShell creation-date identity spelling.
      "'creation_date: ' + [char]39 + '/Date(' + ([DateTimeOffset]$proc.CreationDate).ToUnixTimeMilliseconds() + ')/' + [char]39",
    ].join("; ");

    const result = spawnSync("powershell.exe", ["-NoProfile", "-Command", script], {
      encoding: "utf-8",
      timeout: 5000,
      stdio: ["ignore", "pipe", "ignore"],
      windowsHide: true,
    });
    if (result.status === 3) return { running: false };
    if ((result.status ?? 1) !== 0 || !result.stdout.trim()) return { running: true, pid };

    try {
      const value = loads(result.stdout, { maxBytes: MAX_LOCK_BYTES });
      if (!value || typeof value !== "object" || Array.isArray(value) || value.schema !== "metaclaw.process-snapshot/1" || value.pid !== pid) throw new Error("Invalid process snapshot.");
      const decoded = (item: unknown): string => {
        if (typeof item !== "string" || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(item)) throw new Error("Invalid process text.");
        return new TextDecoder("utf-8", { fatal: true }).decode(Buffer.from(item, "base64"));
      };
      return {
        running: true,
        pid,
        processName: decoded(value.name_base64),
        commandLine: decoded(value.command_line_base64),
        startedAt: typeof value.creation_date === "string" ? value.creation_date : undefined,
      };
    } catch {
      return { running: true, pid };
    }
  }

  const result = spawnSync("ps", ["-p", String(pid), "-o", "pid=,comm=,lstart=,args="], {
    encoding: "utf-8",
    timeout: 5000,
    stdio: ["ignore", "pipe", "ignore"],
  });
  if ((result.status ?? 1) !== 0 || !result.stdout.trim()) {
    return { running: false };
  }

  const line = result.stdout.trim();
  const match = line.match(/^(\d+)\s+(\S+)\s+([A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d+\s+\d+:\d+:\d+\s+\d{4})\s+(.+)$/);
  if (!match) {
    return { running: true, pid };
  }
  return {
    running: true,
    pid: Number.parseInt(match[1] ?? "0", 10),
    processName: match[2],
    startedAt: match[3],
    commandLine: match[4],
  };
}

function looksLikeMetaClawProcess(snapshot: ProcessSnapshot): boolean {
  const haystack = `${snapshot.processName ?? ""} ${snapshot.commandLine ?? ""}`.toLowerCase();
  return (
    haystack.includes("metaclaw") ||
    haystack.includes("metaclaw-runtime.exe") ||
    haystack.includes("metaclaw-core.exe")
  );
}

function parseLockRecord(raw: string | Uint8Array): InstanceLockRecord {
  const value = loads(raw, { maxBytes: MAX_LOCK_BYTES });
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid instance lock mapping.");
  const parsed = value as Partial<InstanceLockRecord>;
  if (parsed.schema !== undefined && parsed.schema !== LOCK_SCHEMA) throw new Error("Unsupported instance lock schema; existing lock preserved.");
  if (!Number.isInteger(parsed.pid) || Number(parsed.pid) <= 0 || typeof parsed.token !== "string" || !parsed.token) throw new Error("Invalid instance lock owner; existing lock preserved.");
  return {
    schema: LOCK_SCHEMA,
    pid: parsed.pid as number,
    token: parsed.token,
    acquiredAt: typeof parsed.acquiredAt === "string" ? parsed.acquiredAt : new Date(0).toISOString(),
    startedAt: typeof parsed.startedAt === "string" ? parsed.startedAt : undefined,
    execPath: typeof parsed.execPath === "string" ? parsed.execPath : "",
    cwd: typeof parsed.cwd === "string" ? parsed.cwd : "",
    argv: Array.isArray(parsed.argv) ? parsed.argv.map(String) : [],
  };
}

async function readLockRecord(lockPath: string): Promise<InstanceLockRecord | null> {
  try {
    if ((await fs.stat(lockPath)).size > MAX_LOCK_BYTES) throw new Error("Instance lock exceeds its data limit; existing lock preserved.");
    return parseLockRecord(await fs.readFile(lockPath));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}

async function removeLockIfOwned(lockPath: string, token: string): Promise<void> {
  const current = await readLockRecord(lockPath);
  if (current && current.token !== token) {
    return;
  }
  await fs.rm(lockPath, { force: true });
}

export async function acquireMetaClawAppInstanceLock(
  options: AcquireOptions,
): Promise<MetaClawAppInstanceLock> {
  const runtimeDir = path.resolve(options.runtimeDir);
  const lockPath = path.join(runtimeDir, "metaclaw-app.lock");
  const pid = options.pid ?? process.pid;
  const argv = options.argv ?? process.argv;
  const cwd = options.cwd ?? process.cwd();
  const execPath = options.execPath ?? process.execPath;
  const now = options.now ?? (() => new Date());
  const inspectProcess = options.inspectProcess ?? defaultInspectProcess;
  const currentSnapshot = await inspectProcess(pid);
  const record: InstanceLockRecord = {
    schema: LOCK_SCHEMA,
    pid,
    token: randomUUID(),
    acquiredAt: now().toISOString(),
    startedAt: currentSnapshot.startedAt,
    execPath,
    cwd,
    argv,
  };

  await fs.mkdir(runtimeDir, { recursive: true });

  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      await fs.writeFile(lockPath, dumps({ ...record, startedAt: record.startedAt ?? null }, { maxBytes: MAX_LOCK_BYTES }), {
        encoding: "utf-8",
        flag: "wx",
      });
      return {
        lockPath,
        record,
        release: async () => removeLockIfOwned(lockPath, record.token),
        releaseSync: () => {
          try {
            const current = readLockRecordSync(lockPath);
            if (current && current.token !== record.token) {
              return;
            }
            fsSync.rmSync(lockPath, { force: true });
          } catch {
            // ignore lock cleanup failures during process exit
          }
        },
      };
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (code !== "EEXIST") {
        throw error;
      }

      const existing = await readLockRecord(lockPath);
      if (!existing) {
        await fs.rm(lockPath, { force: true });
        continue;
      }

      const snapshot = await inspectProcess(existing.pid);
      const sameStart =
        !existing.startedAt ||
        !snapshot.startedAt ||
        existing.startedAt === snapshot.startedAt;
      const lockIsLive =
        snapshot.running &&
        sameStart &&
        (looksLikeMetaClawProcess(snapshot) || looksLikeMetaClawProcess({
          running: true,
          commandLine: `${existing.execPath} ${existing.argv.join(" ")}`,
        }));

      if (lockIsLive) {
        throw new MetaClawInstanceAlreadyRunningError(existing.pid, lockPath);
      }

      await fs.rm(lockPath, { force: true });
    }
  }

  throw new Error(`Could not acquire MetaClaw instance lock at ${lockPath}.`);
}

function readLockRecordSync(lockPath: string): InstanceLockRecord | null {
  try {
    if (fsSync.statSync(lockPath).size > MAX_LOCK_BYTES) throw new Error("Instance lock exceeds its data limit; existing lock preserved.");
    return parseLockRecord(fsSync.readFileSync(lockPath));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return null;
    throw error;
  }
}
