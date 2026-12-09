import { describe, it, expect, beforeEach, afterEach } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { dumps, type YamlValue } from "../utils/yaml-codec.mjs";
import { loadSkillsFromDisk, getSkillDefaults } from "../metaclaw/skill-loader.js";

function encode(value: unknown): string {
  const record = Object.fromEntries(Object.entries(value as object).filter(([, item]) => item !== undefined));
  return dumps(record as YamlValue);
}

async function makeTempDir(): Promise<string> {
  return await fs.mkdtemp(path.join(os.tmpdir(), "metaclaw-test-"));
}

function catalogProfile(overrides: Record<string, unknown>): Record<string, unknown> {
  return {
    catalog_schema_version: "metaclaw.runtime-skill-profile/1.0",
    key: "test",
    engine: "hfss",
    defaults: {},
    maturity: "production",
    implemented: true,
    ui_enabled: true,
    ...overrides,
  };
}

describe("loadSkillsFromDisk", () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await makeTempDir();
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it("returns empty array for missing directory", async () => {
    const result = await loadSkillsFromDisk(path.join(tmpDir, "nonexistent"));
    expect(result).toEqual([]);
  });

  it("loads a valid skill YAML", async () => {
    const skillJson = catalogProfile({
      key: "millimirror",
      label: "MilliMirror",
      engine: "hfss",
      description: "60 GHz reflective unit cell",
      hfss_pattern: "passive_cuboid",
      hfss: {
        geometry: { cuboid_origin_mode: "top_at_zero" },
        ports: {
          mode: "floquet_two_port",
          port1_deembed: {
            reference: "cuboid_top",
            offset_mm: 0,
          },
        },
        mock_response: {
          q_factor: 48,
          loss: 0.018,
        },
      },
      defaults: {
        cell_width: 2.5,
        cell_height: 2.5,
        substrate_er: 2.57,
        substrate_thickness: 1.0,
        frequency_ghz: 60.0,
        substrate_material: "PLA",
        metal_material: "copper",
      },
      simulation: { force_two_port: true, report_terms: ["S11", "S12"] },
    });
    await fs.writeFile(path.join(tmpDir, "millimirror.yaml"), encode(skillJson));

    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills).toHaveLength(1);
    expect(skills[0].key).toBe("millimirror");
    expect(skills[0].label).toBe("MilliMirror");
    expect(skills[0].engine).toBe("hfss");
    expect(skills[0].hfss_pattern).toBe("passive_cuboid");
    expect(skills[0].hfss?.geometry?.cuboid_origin_mode).toBe("top_at_zero");
    expect(skills[0].hfss?.ports?.port1_deembed?.reference).toBe("cuboid_top");
    expect(skills[0].defaults.frequency_ghz).toBe(60.0);
    expect(skills[0].implemented).toBe(true);
  });

  it("loads a TMM skill with config metadata", async () => {
    await fs.writeFile(
      path.join(tmpDir, "metabioliq_60ghz.yaml"),
      encode(catalogProfile({
        key: "metabioliq_60ghz",
        label: "MetaBioliQ 60 GHz",
        engine: "tmm",
        defaults: { target_freq_ghz: 60 },
        tmm: { config_path: "python/tmm/configs/tmm_config_60ghz_sweat_v3.json" },
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills).toHaveLength(1);
    expect(skills[0].engine).toBe("tmm");
    expect(skills[0].tmm?.config_path).toBe("python/tmm/configs/tmm_config_60ghz_sweat_v3.json");
    expect(getSkillDefaults(skills[0])).toEqual({});
  });

  it("loads multiple skill files alphabetically", async () => {
    for (const key of ["zzz", "aaa", "mmm"]) {
      await fs.writeFile(
        path.join(tmpDir, `${key}.yaml`),
        encode(catalogProfile({ key, label: key.toUpperCase() })),
      );
    }
    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills.map((s) => s.key)).toEqual(["aaa", "mmm", "zzz"]);
  });

  it("skips malformed JSON files without crashing", async () => {
    await fs.writeFile(path.join(tmpDir, "good.yaml"), encode(catalogProfile({ key: "good", label: "Good" })));
    await fs.writeFile(path.join(tmpDir, "bad.yaml"), "[invalid YAML");

    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills).toHaveLength(1);
    expect(skills[0].key).toBe("good");
  });

  it("rejects failed paper extractions before legacy defaults can advertise them", async () => {
    await fs.writeFile(
      path.join(tmpDir, "failed_source.yaml"),
      encode(catalogProfile({
        key: "failed_source",
        skill_source: "batch_extracted",
        canonical_ir: { error: "extraction failed" },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "failed_errors.yaml"),
      encode(catalogProfile({
        key: "failed_errors",
        extraction_errors: ["missing source-grounded geometry"],
        canonical_ir: { error: "extraction failed" },
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills).toEqual([]);
  });

  it("fails closed instead of coercing an unknown engine to HFSS", async () => {
    await fs.writeFile(
      path.join(tmpDir, "unknown.yaml"),
      encode(catalogProfile({ key: "unknown", label: "Unknown", engine: "vendor_typo" })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills).toEqual([]);
  });

  it("rejects profiles that rely on implicit catalog fields", async () => {
    await fs.writeFile(
      path.join(tmpDir, "implicit.yaml"),
      encode({ key: "implicit", defaults: {} }),
    );

    expect(await loadSkillsFromDisk(tmpDir)).toEqual([]);
  });

  it("rejects missing or unknown shared catalog schema versions", async () => {
    await fs.writeFile(
      path.join(tmpDir, "missing_schema.yaml"),
      encode(catalogProfile({ key: "missing_schema", catalog_schema_version: undefined })),
    );
    await fs.writeFile(
      path.join(tmpDir, "future_schema.yaml"),
      encode(catalogProfile({
        key: "future_schema",
        catalog_schema_version: "metaclaw.runtime-skill-profile/999.0",
      })),
    );

    expect(await loadSkillsFromDisk(tmpDir)).toEqual([]);
  });

  it("rejects noncanonical or filename-mismatched profile keys", async () => {
    await fs.writeFile(
      path.join(tmpDir, "foo.yaml"),
      encode(catalogProfile({ key: "bar" })),
    );
    await fs.writeFile(
      path.join(tmpDir, "traversal.yaml"),
      encode(catalogProfile({ key: "../traversal" })),
    );

    expect(await loadSkillsFromDisk(tmpDir)).toEqual([]);
  });

  it("loads only explicit unique alternate engines containing the primary", async () => {
    await fs.writeFile(
      path.join(tmpDir, "valid.yaml"),
      encode(catalogProfile({
        key: "valid",
        label: "Valid",
        engine: "hfss",
        engines: ["hfss", "witwin"],
        defaults: {},
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "missing_primary.yaml"),
      encode(catalogProfile({
        key: "missing_primary",
        engine: "hfss",
        engines: ["openems"],
        defaults: {},
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "duplicate.yaml"),
      encode(catalogProfile({
        key: "duplicate",
        engine: "hfss",
        engines: ["hfss", "hfss"],
        defaults: {},
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills).toHaveLength(1);
    expect(skills[0].engines).toEqual(["hfss", "witwin"]);
  });

  it("preserves only closed canonical repository artifact bindings", async () => {
    const binding = {
      role: "static_project",
      path: "python/results/project.aedt",
      sha256: "a".repeat(64),
      byte_count: 123,
      evidence_scope: "static bytes only; no solve",
    };
    await fs.writeFile(
      path.join(tmpDir, "valid_binding.yaml"),
      encode(catalogProfile({
        key: "valid_binding",
        artifact_bindings: [binding],
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "escaped_binding.yaml"),
      encode(catalogProfile({
        key: "escaped_binding",
        artifact_bindings: [{ ...binding, path: "../project.aedt" }],
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "uppercase_hash.yaml"),
      encode(catalogProfile({
        key: "uppercase_hash",
        artifact_bindings: [{ ...binding, sha256: "A".repeat(64) }],
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills).toHaveLength(1);
    expect(skills[0].artifact_bindings).toEqual([binding]);
  });

  it("recognizes Sionna as a registered engine without inventing a profile", async () => {
    await fs.writeFile(
      path.join(tmpDir, "sionna.yaml"),
      encode(catalogProfile({ key: "sionna", engine: "sionna" })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills).toHaveLength(1);
    expect(skills[0].engine).toBe("sionna");
  });

  it("recognizes structured HFSS, COMSOL, and Remcom engine identifiers", async () => {
    await fs.writeFile(
      path.join(tmpDir, "comsol.yaml"),
      encode(catalogProfile({ key: "comsol", label: "COMSOL", engine: "comsol" })),
    );
    await fs.writeFile(
      path.join(tmpDir, "hfss-simir.yaml"),
      encode(catalogProfile({
        key: "hfss-simir",
        label: "HFSS SimIR",
        engine: "hfss_simir",
        defaults: {},
        maturity: "experimental",
        status: "experimental",
        verification_scope: "runtime_and_artifact_evidence_not_solver_certification",
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "remcom.yaml"),
      encode(catalogProfile({
        key: "remcom",
        label: "Wireless InSite",
        engine: "remcom_wireless_insite",
        defaults: {},
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "xfdtd.yaml"),
      encode(catalogProfile({
        key: "xfdtd",
        label: "XFdtd",
        engine: "remcom_xfdtd",
        defaults: { allow_launch: false },
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);

    expect(skills.map((skill) => skill.engine)).toEqual([
      "comsol",
      "hfss_simir",
      "remcom_wireless_insite",
      "remcom_xfdtd",
    ]);
    expect(skills[1].maturity).toBe("experimental");
    expect(skills[1].verification_scope).toBe(
      "runtime_and_artifact_evidence_not_solver_certification",
    );
  });

  it("loads only complete canonical compiler bindings", async () => {
    const binding = {
      schema_version: "metaclaw.canonical-skill-compiler/1.0",
      compiler_id: "hfss_canonical_nearfield_v1",
      solver: "hfss",
      projection_profile: "hfss_v242_canonical_source_v1",
      output_domain: "near_field",
      compiler_manifest_sha256: "a".repeat(64),
      parameters: {
        frequency_ghz: {
          type: "number",
          default: 5.8,
          minimum: 0.001,
          maximum: 1_000_000,
          canonical_unit: "GHz",
        },
      },
    };
    await fs.writeFile(
      path.join(tmpDir, "hfss_canonical_nearfield.yaml"),
      encode(catalogProfile({
        key: "hfss_canonical_nearfield",
        label: "Canonical near field",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: binding,
        defaults: { frequency_ghz: 5.8 },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "forged.yaml"),
      encode(catalogProfile({
        key: "forged",
        label: "Forged",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: { ...binding, solver: "comsol" },
        defaults: {},
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "default_drift.yaml"),
      encode(catalogProfile({
        key: "default_drift",
        label: "Default drift",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: binding,
        defaults: { frequency_ghz: 6.0 },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "parameter_shape_drift.yaml"),
      encode(catalogProfile({
        key: "parameter_shape_drift",
        label: "Parameter shape drift",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: {
          ...binding,
          parameters: {
            frequency_ghz: {
              ...binding.parameters.frequency_ghz,
              description: "model-authored schema widening",
            },
          },
        },
        defaults: { frequency_ghz: 5.8 },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "invalid_range.yaml"),
      encode(catalogProfile({
        key: "invalid_range",
        label: "Invalid range",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: {
          ...binding,
          parameters: {
            frequency_ghz: {
              ...binding.parameters.frequency_ghz,
              minimum: 10,
              maximum: 1,
            },
          },
        },
        defaults: { frequency_ghz: 5.8 },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "compiler_shape_drift.yaml"),
      encode(catalogProfile({
        key: "compiler_shape_drift",
        label: "Compiler shape drift",
        engine: "hfss",
        execution_interface: "canonical_control_plane",
        canonical_compiler: { ...binding, undocumented: true },
        defaults: { frequency_ghz: 5.8 },
      })),
    );
    await fs.writeFile(
      path.join(tmpDir, "canonical_alternate.yaml"),
      encode(catalogProfile({
        key: "canonical_alternate",
        label: "Canonical alternate",
        engine: "hfss",
        engines: ["hfss", "witwin"],
        execution_interface: "canonical_control_plane",
        canonical_compiler: binding,
        defaults: { frequency_ghz: 5.8 },
      })),
    );

    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills).toHaveLength(1);
    expect(skills[0].execution_interface).toBe("canonical_control_plane");
    expect(skills[0].canonical_compiler).toEqual(binding);
    expect(getSkillDefaults(skills[0])).toEqual({});
  });

  it("respects implemented flag", async () => {
    await fs.writeFile(
      path.join(tmpDir, "catalogued.yaml"),
      encode(catalogProfile({ key: "catalogued", label: "Catalogued", implemented: false })),
    );
    const skills = await loadSkillsFromDisk(tmpDir);
    expect(skills[0].implemented).toBe(false);
  });
});

describe("getSkillDefaults", () => {
  it("returns pattern_type and all numeric defaults as strings", () => {
    const skill = {
      key: "millimirror",
      label: "MilliMirror",
      defaults: {
        cell_width: 2.5,
        cell_height: 2.5,
        substrate_er: 2.57,
        substrate_thickness: 1.0,
        frequency_ghz: 60.0,
        substrate_material: "PLA",
        metal_material: "copper",
      },
    };
    const params = getSkillDefaults(skill as never);
    expect(params.pattern_type).toBe("millimirror");
    expect(params.cell_width).toBe("2.5");
    expect(params.frequency_ghz).toBe("60");
    expect(params.substrate_material).toBe("PLA");
    expect(params.metal_material).toBe("copper");
  });
});

describe("code-owned canonical compiler catalog", () => {
  it("loads every shipped profile through the shared baseline schema", async () => {
    const skills = await loadSkillsFromDisk(
      path.join(process.cwd(), "python", "simulation", "skills"),
    );

    expect(skills).toHaveLength(41);
    expect(new Set(skills.map((skill) => skill.key)).size).toBe(41);
    expect(skills.every(
      (skill) => skill.catalog_schema_version === "metaclaw.runtime-skill-profile/1.0",
    )).toBe(true);
  });

  it("loads all six profiles with the exact reviewed parameter schema", async () => {
    const skills = await loadSkillsFromDisk(
      path.join(process.cwd(), "python", "simulation", "skills"),
    );
    const canonical = skills
      .filter((skill) => skill.canonical_compiler)
      .sort((left, right) => left.key.localeCompare(right.key));
    expect(canonical.map((skill) => skill.key)).toEqual([
      "comsol_canonical_farfield",
      "comsol_canonical_nearfield",
      "hfss_canonical_farfield",
      "hfss_canonical_nearfield",
      "remcom_xfdtd_canonical_farfield",
      "remcom_xfdtd_canonical_nearfield",
    ]);

    const hfssParameters = {
      frequency_ghz: {
        type: "number",
        default: 5.8,
        minimum: 0.001,
        maximum: 1_000_000,
        canonical_unit: "GHz",
      },
      substrate_er: {
        type: "number",
        default: 2.2,
        minimum: 1,
        maximum: 100_000,
        canonical_unit: "1",
      },
      substrate_loss_tangent: {
        type: "number",
        default: 0.001,
        minimum: 0,
        maximum: 1,
        canonical_unit: "1",
      },
    };
    const commonParameters = {
      cell_height: {
        type: "number", default: 8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
      },
      cell_width: {
        type: "number", default: 10, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
      },
      frequency_ghz: {
        type: "number", default: 5.8, minimum: 0.001, maximum: 1_000_000, canonical_unit: "GHz",
      },
      substrate_er: {
        type: "number", default: 2.2, minimum: 1, maximum: 100_000, canonical_unit: "1",
      },
      substrate_thickness: {
        type: "number", default: 4, minimum: 0.001, maximum: 1_000_000, canonical_unit: "mm",
      },
    };
    for (const skill of canonical) {
      expect(skill.canonical_compiler?.parameters).toEqual(
        skill.engine === "hfss" ? hfssParameters : commonParameters,
      );
      expect(skill.defaults).toEqual(
        Object.fromEntries(
          Object.entries(skill.canonical_compiler!.parameters).map(([name, definition]) => [
            name,
            definition.default,
          ]),
        ),
      );
    }
  });
});
