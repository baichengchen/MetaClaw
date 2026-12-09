import fs from "node:fs/promises";
import path from "node:path";
import type { DocumentationArtifactRecord, WorkflowArtifacts } from "./protocol.js";
import { parseProtocolArtifacts, protocolData } from "./protocol.js";
import { readYaml, writeYaml } from "../utils/yaml-file.mjs";

export type PersistedWorkflowRun = {
  runDirectory: string;
  files: Record<string, string>;
};

function slugify(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
}

function renderDocumentationMarkdown(record: DocumentationArtifactRecord): string {
  const artifact = record.doc_artifact;
  return [
    `# ${artifact.title}`,
    "",
    `Kind: ${artifact.kind}`,
    `Objective: ${artifact.objective}`,
    "",
    artifact.body,
    "",
    "## Assumptions",
    ...(artifact.assumptions.length > 0 ? artifact.assumptions.map((item) => `- ${item}`) : ["- None recorded."]),
    "",
    "## Outcomes",
    ...(artifact.outcomes.length > 0 ? artifact.outcomes.map((item) => `- ${item}`) : ["- None recorded."]),
    "",
    "## Fabrication Notes",
    ...(artifact.fabrication_notes.length > 0
      ? artifact.fabrication_notes.map((item) => `- ${item}`)
      : ["- None recorded."]),
    "",
    "## Provenance Notes",
    ...(artifact.provenance_notes.length > 0
      ? artifact.provenance_notes.map((item) => `- ${item}`)
      : ["- None recorded."]),
    "",
    "## Execution Trace",
    ...(artifact.execution_trace.length > 0
      ? artifact.execution_trace.map((item) => `- ${item}`)
      : ["- No staged documentation updates were recorded."]),
    "",
  ].join("\n");
}

export class MetaClawRepository {
  private readonly baseDir: string;

  constructor(projectRoot: string) {
    this.baseDir = path.join(projectRoot, ".metaclaw", "metaclaw-workflow", "runs");
  }

  async saveWorkflowRun(artifacts: WorkflowArtifacts): Promise<PersistedWorkflowRun> {
    parseProtocolArtifacts(artifacts);
    if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(artifacts.task_packet.task_id)) {
      throw new Error("Task ID is not a safe workflow directory identifier.");
    }
    const runName = `${artifacts.task_packet.created_at.slice(0, 10)}-${slugify(
      artifacts.design_family ?? artifacts.paper_summary.title,
    )}-${artifacts.task_packet.task_id}`;
    const runDirectory = path.join(this.baseDir, runName);
    await fs.mkdir(this.baseDir, { recursive: true });
    try {
      await fs.lstat(runDirectory);
      throw new Error("Workflow run already exists; retained results are read-only.");
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }

    const files: Record<string, string> = {
      taskPacket: path.join(runDirectory, "task-packet.yaml"),
      paperSummary: path.join(runDirectory, "paper-summary.yaml"),
      protocolMessages: path.join(runDirectory, "protocol-messages.yaml"),
      workflow: path.join(runDirectory, "workflow.yaml"),
      review: path.join(runDirectory, "review-record.yaml"),
      promotion: path.join(runDirectory, "promotion-record.yaml"),
      documentationYaml: path.join(runDirectory, "documentation-artifact.yaml"),
      documentationMarkdown: path.join(runDirectory, "documentation-artifact.md"),
    };

    const pending = await fs.mkdtemp(path.join(this.baseDir, ".pending-"));
    const write = async (destination: string, value: unknown) =>
      writeYaml(path.join(pending, path.basename(destination)), protocolData(value));
    try {
      await write(files.taskPacket, artifacts.task_packet);
      await write(files.paperSummary, artifacts.paper_summary);
      await write(files.protocolMessages, artifacts.protocol_messages);
      if (artifacts.review_verdict) await write(files.review, artifacts.review_verdict);
      if (artifacts.promotion) await write(files.promotion, artifacts.promotion);
      if (artifacts.doc_artifact) {
        await write(files.documentationYaml, artifacts.doc_artifact);
        await fs.writeFile(path.join(pending, path.basename(files.documentationMarkdown)), renderDocumentationMarkdown(artifacts.doc_artifact), "utf8");
      }
      await write(files.workflow, artifacts);
      await fs.rename(pending, runDirectory);
    } finally {
      // Only this invocation's mkdtemp child is eligible for cleanup.
      if (path.dirname(pending) === this.baseDir && path.basename(pending).startsWith(".pending-")) {
        await fs.rm(pending, { recursive: true, force: true });
      }
    }

    return { runDirectory, files };
  }

  async loadWorkflowRun(runDirectory: string): Promise<WorkflowArtifacts> {
    const resolved = path.resolve(runDirectory);
    if (path.dirname(resolved) !== path.resolve(this.baseDir) || path.basename(resolved).startsWith(".pending-")) {
      throw new Error("Workflow directory must be a completed run in this repository.");
    }
    const stat = await fs.lstat(resolved);
    if (!stat.isDirectory() || stat.isSymbolicLink()) throw new Error("Workflow directory must be a regular directory.");
    let source = path.join(resolved, "workflow.yaml");
    try { await fs.lstat(source); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      source = path.join(resolved, "workflow.json");
    }
    return parseProtocolArtifacts(await readYaml(source));
  }
}
