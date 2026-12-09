import { parseCanonicalSourceEvidence } from "../src/metaclaw/canonical-source-evidence.js";
import { loads, dumps } from "../src/utils/yaml-codec.mjs";
import { writeYaml } from "../src/utils/yaml-file.mjs";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import fs from "node:fs/promises";
import path from "node:path";
import process from "node:process";
import { promisify } from "node:util";
import {
  evaluateLocalHfPlannerConformance,
  parseLocalHfPlannerConformanceJsonl,
  type LocalHfCanonicalCompilerEvidence,
} from "../src/metaclaw/local-hf-planner-conformance.js";
import {
  createLocalHfPlannerContext,
  localHfPlannerYamlSha256,
} from "../src/metaclaw/local-hf-planner-policy.js";
import { queryLlm } from "../src/metaclaw/llm-provider.js";
import { shutdownPersistentLocalHfWorkers } from "../src/metaclaw/local-hf-worker.js";
import { loadSkillsFromDisk } from "../src/metaclaw/skill-loader.js";
import { buildSimulationPlannerToolRegistry } from "../src/metaclaw/simulation-planner-contract.js";

const MAX_DATA_BYTES = 1_048_576;
const execFileAsync = promisify(execFile);

type Arguments = {
  model: string;
  output: string;
  skillsDir: string;
  corpus: string;
  compilerEvidence?: string;
};

function parseArguments(argv: string[]): Arguments {
  const values = new Map<string, string>();
  for (let index = 0; index < argv.length; index += 2) {
    const key = argv[index];
    const value = argv[index + 1];
    if (!key?.startsWith("--") || !value || value.startsWith("--")) {
      throw new Error("Arguments must be --name value pairs.");
    }
    if (values.has(key)) throw new Error(`Duplicate argument ${key}.`);
    values.set(key, value);
  }
  const allowed = new Set(["--model", "--output", "--skills-dir", "--corpus", "--compiler-evidence"]);
  const unknown = [...values.keys()].filter((key) => !allowed.has(key));
  if (unknown.length > 0) throw new Error(`Unknown argument(s): ${unknown.join(", ")}.`);
  const model = values.get("--model");
  const output = values.get("--output");
  if (!model || !output) {
    throw new Error(
      "Usage: npm run evaluate:local-hf-planner -- --model <checkpoint> --output <new-report.yaml> [--compiler-evidence <retained-evidence-directory>]",
    );
  }
  if (!/\.ya?ml$/i.test(output)) throw new Error("New evaluation reports require a .yaml or .yml destination.");
  const root = process.cwd();
  return {
    model: path.resolve(model),
    output: path.resolve(output),
    skillsDir: path.resolve(values.get("--skills-dir") ?? path.join(root, "python", "simulation", "skills")),
    corpus: path.resolve(
      values.get("--corpus") ??
        path.join(root, "python", "simulation", "fixtures", "local_hf_planner_conformance.jsonl"),
    ),
    ...(values.get("--compiler-evidence")
      ? { compilerEvidence: path.resolve(values.get("--compiler-evidence")!) }
      : {}),
  };
}

async function readBounded(pathname: string): Promise<Buffer> {
  const stat = await fs.stat(pathname);
  if (!stat.isFile() || stat.size > MAX_DATA_BYTES) {
    throw new Error(`${pathname} must be a regular file no larger than 1 MiB.`);
  }
  return fs.readFile(pathname);
}

function asObject(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be a mapping.`);
  }
  return value as Record<string, unknown>;
}

async function checkpointContentSha256(modelPath: string): Promise<string> {
  let manifestPath = path.join(modelPath, "metaclaw-checkpoint-manifest.yaml");
  try { await fs.lstat(manifestPath); }
  catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
    manifestPath = path.join(modelPath, "metaclaw-checkpoint-manifest.json");
  }
  const manifest = asObject(loads(await readBounded(manifestPath)), "checkpoint manifest");
  const files = asObject(manifest.files, "checkpoint manifest files");
  const certification =
    manifest.planner_certification && typeof manifest.planner_certification === "object"
      ? asObject(manifest.planner_certification, "planner_certification")
      : undefined;
  const reportName =
    typeof certification?.evaluation_report === "string"
      ? certification.evaluation_report.replace(/\\/gu, "/")
      : undefined;
  const modelFiles = Object.fromEntries(
    Object.entries(files)
      .map(([name, digest]) => {
        if (typeof digest !== "string" || !/^[0-9a-f]{64}$/i.test(digest)) {
          throw new Error(`Checkpoint manifest has an invalid file digest for ${name}.`);
        }
        return [name.replace(/\\/gu, "/"), digest.toLowerCase()] as const;
      })
      .filter(([name]) => name !== reportName)
      .sort(([left], [right]) => left.localeCompare(right)),
  );
  return localHfPlannerYamlSha256({
    model_kind: manifest.model_kind,
    files: modelFiles,
    ...(manifest.base_model !== undefined ? { base_model: manifest.base_model } : {}),
  }, "checkpoint_content");
}

async function compilerEvidence(
  evidenceRoot: string | undefined,
  simulationDir: string,
): Promise<Record<string, LocalHfCanonicalCompilerEvidence>> {
  if (!evidenceRoot) return {};
  const evidenceStat = await fs.lstat(evidenceRoot);
  if (!evidenceStat.isDirectory() || evidenceStat.isSymbolicLink()) {
    throw new Error("Construction compiler evidence must be a plain retained-evidence directory.");
  }
  const pythonCommand = process.env.METACLAW_PYTHON?.trim() || process.env.PYTHON?.trim() || "python";
  const verifier = path.join(simulationDir, "canonical_skill_source_certification.py");
  let stdout: string;
  try {
    const completed = await execFileAsync(
      pythonCommand,
      [verifier, "bindings", "--output-directory", evidenceRoot],
      {
        cwd: simulationDir,
        windowsHide: true,
        timeout: 5 * 60_000,
        maxBuffer: MAX_DATA_BYTES,
        encoding: "utf8",
      },
    );
    stdout = String(completed.stdout);
  } catch (error) {
    const detail =
      error && typeof error === "object" && "stderr" in error
        ? String((error as { stderr?: unknown }).stderr ?? "").trim().slice(0, 1_024)
        : "";
    throw new Error(
      `Canonical compiler/source evidence verification failed${detail ? `: ${detail}` : "."}`,
    );
  }
  if (Buffer.byteLength(stdout, "utf8") > MAX_DATA_BYTES) {
    throw new Error("Canonical compiler/source evidence verifier emitted oversized output.");
  }
  return parseCanonicalSourceEvidence(stdout);
}

async function main(): Promise<number> {
  const args = parseArguments(process.argv.slice(2));
  const simulationDir = path.resolve(process.cwd(), "python", "simulation");
  const [corpusBytes, skills, contentSha256, constructionEvidence] = await Promise.all([
    readBounded(args.corpus),
    loadSkillsFromDisk(args.skillsDir),
    checkpointContentSha256(args.model),
    compilerEvidence(args.compilerEvidence, simulationDir),
  ]);
  const fixtures = parseLocalHfPlannerConformanceJsonl(corpusBytes.toString("utf8"));
  const plannerContext = createLocalHfPlannerContext(
    buildSimulationPlannerToolRegistry(skills, { canonicalDispatcherConnected: true }),
  );
  const report = await evaluateLocalHfPlannerConformance({
    fixtures,
    skills,
    checkpointContentSha256: contentSha256,
    canonicalSkillCompilerEvidence: constructionEvidence,
    infer: async ({ prompt, maxNewTokens }) => {
      const reply = await queryLlm({
        provider: "local_hf",
        model: args.model,
        prompt,
        maxTokens: maxNewTokens,
        plannerContext,
      });
      return reply.text;
    },
  });
  await writeYaml(args.output, report);
  const reportSha256 = createHash("sha256").update(await fs.readFile(args.output)).digest("hex");
  process.stdout.write(
    dumps({ output: args.output, report_sha256: reportSha256, summary: report.summary }),
  );
  return report.summary.passed_all ? 0 : 2;
}

let exitCode = 1;
try {
  exitCode = await main();
} catch (error) {
  process.stderr.write(`${error instanceof Error ? error.message : String(error)}\n`);
} finally {
  await shutdownPersistentLocalHfWorkers();
}
process.exitCode = exitCode;
