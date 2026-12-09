/**
 * MetaClaw system detection — detects the supported HFSS / Ansys AEDT runtime.
 */

import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";

/* ------------------------------------------------------------------ */
/*  Helpers                                                           */
/* ------------------------------------------------------------------ */

function fileExistsSync(p: string): boolean {
  try {
    return fs.statSync(p).isFile();
  } catch {
    return false;
  }
}

function runPowershell(cmd: string): string {
  try {
    return execSync(`powershell -NoProfile -Command "${cmd}"`, {
      encoding: "utf-8",
      timeout: 10_000,
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
  } catch {
    return "";
  }
}

/* ------------------------------------------------------------------ */
/*  HFSS / Ansys AEDT                                                 */
/* ------------------------------------------------------------------ */

export type HfssDetection = {
  found: boolean;
  path?: string;
  version?: string;
  executable?: string;
  fileVersion?: string;
  sha256?: string;
  exactRuntime: boolean;
  buildCertified: boolean;
  liveReady: false;
  status:
    | "not_installed"
    | "unsupported_runtime"
    | "installed_uncertified"
    | "certified_build_license_gate_required";
  reason: string;
};

export const HFSS_SUPPORTED_RUNTIME = Object.freeze({
  python: "3.11.7",
  pyaedt: "1.0.1",
  pythonnet: "3.1.0",
  aedt: "2024.2",
  installation: "v242",
  transport: "gRPC",
  canonicalExecutable: "C:\\Program Files\\AnsysEM\\v242\\Win64\\ansysedt.exe",
});

export type HfssCertifiedExecutable = {
  readonly fileVersion: string;
};

/**
 * Exact builds accepted by the live loopback-transport policy.
 *
 * The installed base AEDT 2024 R2 executable has been verified with the pinned
 * PyAEDT/gRPC runtime. Installation discovery still cannot replace the fresh
 * per-run license gate.
 */
export const HFSS_CERTIFIED_EXECUTABLES: Readonly<
  Record<string, HfssCertifiedExecutable>
> = Object.freeze({
  f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199: {
    fileVersion: "2024.2.0.1",
  },
});

export type HfssRuntimeIdentity = {
  readonly executable: string;
  readonly fileVersion: string;
  readonly sha256: string;
};

function normalizeWindowsPath(candidate: string): string {
  return path.win32.normalize(candidate.trim()).replace(/[\\/]+$/, "").toLowerCase();
}

function isSupportedAedtFileVersion(fileVersion: string): boolean {
  const match = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(fileVersion.trim());
  if (!match) return false;
  return (
    Number(match[1]) === 2024 &&
    Number(match[2]) === 2
  );
}

/** Pure identity assessment used by installer detection and no-launch tests. */
export function assessHfssRuntimeIdentity(
  identity: HfssRuntimeIdentity,
  certifiedExecutables: Readonly<Record<string, HfssCertifiedExecutable>> =
    HFSS_CERTIFIED_EXECUTABLES,
): HfssDetection {
  const executable = identity.executable.trim();
  const fileVersion = identity.fileVersion.trim();
  const sha256 = identity.sha256.trim().toLowerCase();
  const base = {
    found: true,
    path: path.win32.dirname(executable),
    executable,
    version: fileVersion || "unknown",
    fileVersion,
    sha256,
    liveReady: false as const,
  };

  if (
    normalizeWindowsPath(executable) !==
    normalizeWindowsPath(HFSS_SUPPORTED_RUNTIME.canonicalExecutable)
  ) {
    return {
      ...base,
      exactRuntime: false,
      buildCertified: false,
      status: "unsupported_runtime",
      reason: "aedt_executable_outside_canonical_v242_path",
    };
  }
  if (!isSupportedAedtFileVersion(fileVersion)) {
    return {
      ...base,
      exactRuntime: false,
      buildCertified: false,
      status: "unsupported_runtime",
      reason: "aedt_file_version_is_not_2024_r2",
    };
  }
  if (!/^[0-9a-f]{64}$/.test(sha256)) {
    return {
      ...base,
      exactRuntime: true,
      buildCertified: false,
      status: "installed_uncertified",
      reason: "aedt_executable_sha256_unavailable",
    };
  }

  const certification = certifiedExecutables[sha256];
  if (!certification || certification.fileVersion !== fileVersion) {
    return {
      ...base,
      exactRuntime: true,
      buildCertified: false,
      status: "installed_uncertified",
      reason: certification
        ? "aedt_allowlisted_build_metadata_mismatch"
        : "aedt_executable_build_not_certified",
    };
  }

  return {
    ...base,
    exactRuntime: true,
    buildCertified: true,
    status: "certified_build_license_gate_required",
    reason: "aedt_build_certified_fresh_license_gate_required",
  };
}

function missingHfss(reason: string): HfssDetection {
  return {
    found: false,
    exactRuntime: false,
    buildCertified: false,
    liveReady: false,
    status: "not_installed",
    reason,
  };
}

function readWindowsFileVersion(executable: string): string {
  const escaped = executable.replace(/'/g, "''");
  return runPowershell(
    `(Get-Item -LiteralPath '${escaped}' -ErrorAction Stop).VersionInfo.FileVersion`,
  );
}

/**
 * Inventory only the production v242 executable. This never launches AEDT or
 * contacts licensing, and it never treats a different release/registry entry
 * as a fallback.
 */
export function detectHfss(): HfssDetection {
  if (process.platform !== "win32") {
    return missingHfss("windows_runtime_required");
  }

  const canonicalExecutable = HFSS_SUPPORTED_RUNTIME.canonicalExecutable;
  if (!fileExistsSync(canonicalExecutable)) {
    return missingHfss("canonical_v242_executable_not_found");
  }

  try {
    const metadata = fs.lstatSync(canonicalExecutable);
    if (!metadata.isFile() || metadata.isSymbolicLink()) {
      return missingHfss("canonical_v242_executable_is_not_a_regular_file");
    }
    const resolvedExecutable = fs.realpathSync.native(canonicalExecutable);
    const fileVersion = readWindowsFileVersion(resolvedExecutable);
    const sha256 = createHash("sha256")
      .update(fs.readFileSync(resolvedExecutable))
      .digest("hex");
    return assessHfssRuntimeIdentity({
      executable: resolvedExecutable,
      fileVersion,
      sha256,
    });
  } catch {
    return missingHfss("canonical_v242_executable_identity_probe_failed");
  }
}

