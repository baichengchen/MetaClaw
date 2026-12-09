import { describe, expect, it } from "vitest";

import {
  HFSS_CERTIFIED_EXECUTABLES,
  HFSS_SUPPORTED_RUNTIME,
  assessHfssRuntimeIdentity,
} from "../installer/detect.js";

const SHA256 = "a".repeat(64);
const VERIFIED_BASE_SHA256 =
  "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199";

describe("installer HFSS runtime identity policy", () => {
  it("pins the exact no-launch production tuple", () => {
    expect(HFSS_SUPPORTED_RUNTIME).toEqual({
      python: "3.11.7",
      pyaedt: "1.0.1",
      pythonnet: "3.1.0",
      aedt: "2024.2",
      installation: "v242",
      transport: "gRPC",
      canonicalExecutable: "C:\\Program Files\\AnsysEM\\v242\\Win64\\ansysedt.exe",
    });
  });

  it("keeps an otherwise supported but unknown executable build blocked", () => {
    const detection = assessHfssRuntimeIdentity({
      executable: HFSS_SUPPORTED_RUNTIME.canonicalExecutable,
      fileVersion: "2024.2.5.0",
      sha256: SHA256,
    });

    expect(HFSS_CERTIFIED_EXECUTABLES).toEqual({
      [VERIFIED_BASE_SHA256]: { fileVersion: "2024.2.0.1" },
    });
    expect(detection).toMatchObject({
      found: true,
      exactRuntime: true,
      buildCertified: false,
      liveReady: false,
      status: "installed_uncertified",
      reason: "aedt_executable_build_not_certified",
    });
  });

  it.each([
    ["C:\\Program Files\\AnsysEM\\v251\\Win64\\ansysedt.exe", "2025.1.0.0"],
    [HFSS_SUPPORTED_RUNTIME.canonicalExecutable, "2024.1.5.0"],
    [HFSS_SUPPORTED_RUNTIME.canonicalExecutable, "2024.3.0.0"],
  ])("rejects an unsupported path/build tuple: %s %s", (executable, fileVersion) => {
    const detection = assessHfssRuntimeIdentity(
      { executable, fileVersion, sha256: SHA256 },
      { [SHA256]: { fileVersion } },
    );

    expect(detection.exactRuntime).toBe(false);
    expect(detection.buildCertified).toBe(false);
    expect(detection.liveReady).toBe(false);
    expect(detection.status).toBe("unsupported_runtime");
  });

  it("recognizes the verified base AEDT 2024 R2 build", () => {
    const detection = assessHfssRuntimeIdentity({
      executable: HFSS_SUPPORTED_RUNTIME.canonicalExecutable,
      fileVersion: "2024.2.0.1",
      sha256: VERIFIED_BASE_SHA256,
    });

    expect(detection).toMatchObject({
      found: true,
      exactRuntime: true,
      buildCertified: true,
      liveReady: false,
      status: "certified_build_license_gate_required",
      reason: "aedt_build_certified_fresh_license_gate_required",
    });
  });

  it("still requires the live license gate after exact build certification", () => {
    const fileVersion = "2024.2.5.0";
    const detection = assessHfssRuntimeIdentity(
      {
        executable: HFSS_SUPPORTED_RUNTIME.canonicalExecutable,
        fileVersion,
        sha256: SHA256,
      },
      { [SHA256]: { fileVersion } },
    );

    expect(detection).toMatchObject({
      exactRuntime: true,
      buildCertified: true,
      liveReady: false,
      status: "certified_build_license_gate_required",
      reason: "aedt_build_certified_fresh_license_gate_required",
    });
  });
});
