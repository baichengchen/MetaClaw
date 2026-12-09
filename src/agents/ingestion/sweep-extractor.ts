/**
 * ingestion/sweep-extractor.ts
 * ----------------------------
 * IngestionAgent — converts a paper PDF (or already-parsed paper text)
 * into a structured parameter sweep.
 *
 * Pipeline:
 *   PDF → parsePdf()   (existing utility, py + pdf-parse fallback)
 *       → trimContextForLlm()   (token-budget guard)
 *       → LlmClient.query()      (router prompt → YAML)
 *       → coerceToDescriptor()   (validate + normalise)
 *       → expandSweep()          (Cartesian + 50-cap)
 *
 * Test ergonomics:
 *   - The LLM seam is `LlmClient` (already used by every other worker)
 *     so unit tests inject a `FakeLlmClient` returning canned YAML.
 *     No live API calls in the test suite.
 *   - `extractFromText()` is exposed alongside `extractFromPdf()` so
 *     tests skip the file-IO path entirely.
 */

import { parsePdf, type ParsedPaper } from "../../utils/pdf-parser.js";
import type { LlmClient } from "../shared/llm-client.js";
import { extractYamlFromLlmReply } from "../shared/json-utils.js";
import { NOOP_LOG, type LogFn } from "../shared/reporter.js";
import { expandSweep } from "./sweep-expander.js";
import type {
  ExpandedSweep,
  ParameterAxis,
  SweepDescriptor,
} from "./types.js";
import { MAX_SWEEP_COMBINATIONS } from "./types.js";

/** How much paper text we feed the LLM. Keeps prompts under typical context windows. */
const MAX_LLM_CONTEXT_CHARS = 24_000;

const ROUTER_PROMPT_TEMPLATE = (paper: { title: string; abstract: string; body: string }) =>
  [
    "You are a metasurface paper analyst.",
    "Read the paper excerpt and identify EVERY parameter that the authors swept.",
    "Return ONLY one YAML mapping with the schema below — no prose, no markdown fences.",
    "",
    "Schema:",
    `summary: "<one-sentence summary of the design>"
axes:
  - kind: frequency
    name: "<short snake_case key, e.g. frequency_ghz>"
    unit: "<unit string, e.g. GHz, deg, mm, linear>"
    values: [60, 62, 64]
    citation: "<short verbatim quote from the paper, optional>"`,
    "",
    "Rules:",
    " - Each kind must be frequency, phase, polarization, amplitude, or geometry. Values may be numbers or categorical strings.",
    " - If a value range is given (e.g. 60–70 GHz in 11 steps), expand to the explicit numeric list.",
    " - Use snake_case names matching MetaClaw skill defaults when possible: frequency_ghz, cell_width, cell_height, substrate_er, substrate_thickness, phase_deg, polarization, amplitude.",
    " - polarization values must be one of \"TE\", \"TM\", \"LCP\", \"RCP\", \"linear\", or \"dual\".",
    " - Omit any axis you cannot find evidence for. An empty axes array is acceptable.",
    " - Do not invent values — only what the paper actually swept or enumerated.",
    "",
    `TITLE: ${paper.title}`,
    "",
    `ABSTRACT: ${paper.abstract}`,
    "",
    "BODY EXCERPT:",
    paper.body,
  ].join("\n");

const ALLOWED_AXIS_KINDS = new Set<ParameterAxis["kind"]>([
  "frequency",
  "phase",
  "polarization",
  "amplitude",
  "geometry",
]);

const ALLOWED_POLARIZATIONS = new Set([
  "TE",
  "TM",
  "LCP",
  "RCP",
  "linear",
  "dual",
]);

export class IngestionAgent {
  constructor(private readonly llm: LlmClient) {}

  /** Convenience: read a PDF, extract a sweep. */
  async extractFromPdf(pdfPath: string, log: LogFn = NOOP_LOG): Promise<ExpandedSweep> {
    log(`[Ingestion] Reading PDF: ${pdfPath}`);
    const parsed = await parsePdf(pdfPath);
    return this.extractFromParsed(parsed, log);
  }

  /** Pure path — fed text directly. Used by tests with mock papers. */
  async extractFromText(
    paper: { title: string; abstract: string; body: string },
    log: LogFn = NOOP_LOG,
  ): Promise<ExpandedSweep> {
    const prompt = ROUTER_PROMPT_TEMPLATE({
      title: paper.title || "Untitled",
      abstract: paper.abstract || "",
      body: trimContextForLlm(paper.body || ""),
    });

    let descriptor: SweepDescriptor;
    try {
      const reply = await this.llm.query(prompt);
      descriptor = this._coerceToDescriptor(reply, paper.title || "Untitled");
    } catch (err) {
      log(
        `[Ingestion] LLM extraction failed ` +
        `(${err instanceof Error ? err.message : String(err)}) — emitting empty sweep.`,
      );
      descriptor = { paperTitle: paper.title || "Untitled", axes: [] };
    }

    const expanded = expandSweep(descriptor);
    log(
      `[Ingestion] Extracted ${descriptor.axes.length} axis/axes; ` +
      `${expanded.combinations.length} combinations` +
      (expanded.truncated
        ? ` (truncated from ${expanded.totalCombinationCount} via ` +
          `${expanded.truncationStrategy} cap=${MAX_SWEEP_COMBINATIONS})`
        : ""),
    );
    return expanded;
  }

  /** Wrapper that goes parsed-paper → ExpandedSweep. */
  async extractFromParsed(parsed: ParsedPaper, log: LogFn = NOOP_LOG): Promise<ExpandedSweep> {
    const body = parsed.sections.map((s) => `# ${s.heading}\n${s.content}`).join("\n\n");
    return this.extractFromText(
      { title: parsed.title, abstract: parsed.abstract, body },
      log,
    );
  }

  // ── Internals (exposed for tests via instance access) ─────────────────────

  /** Validate & normalise an LLM reply into a SweepDescriptor. */
  _coerceToDescriptor(reply: string, fallbackTitle: string): SweepDescriptor {
    const obj = extractYamlFromLlmReply(reply);
    if (!obj) return { paperTitle: fallbackTitle, axes: [] };

    const summary =
      typeof obj["summary"] === "string" ? (obj["summary"] as string) : undefined;
    const rawAxes = Array.isArray(obj["axes"]) ? (obj["axes"] as unknown[]) : [];

    const axes: ParameterAxis[] = [];
    for (const a of rawAxes) {
      if (!a || typeof a !== "object" || Array.isArray(a)) continue;
      const r = a as Record<string, unknown>;
      const kind = r["kind"];
      const name = r["name"];
      const valuesRaw = r["values"];
      if (
        typeof kind !== "string" ||
        !ALLOWED_AXIS_KINDS.has(kind as ParameterAxis["kind"]) ||
        typeof name !== "string" ||
        !name ||
        !Array.isArray(valuesRaw)
      ) {
        continue;
      }
      const values = this._coerceAxisValues(kind as ParameterAxis["kind"], valuesRaw);
      if (values.length === 0) continue;
      axes.push({
        kind: kind as ParameterAxis["kind"],
        name,
        unit: typeof r["unit"] === "string" ? (r["unit"] as string) : undefined,
        values,
        citation:
          typeof r["citation"] === "string" ? (r["citation"] as string) : undefined,
      });
    }

    return { paperTitle: fallbackTitle, summary, axes };
  }

  private _coerceAxisValues(
    kind: ParameterAxis["kind"],
    raw: unknown[],
  ): Array<number | string> {
    const out: Array<number | string> = [];
    for (const v of raw) {
      if (kind === "polarization") {
        if (typeof v === "string" && ALLOWED_POLARIZATIONS.has(v)) out.push(v);
      } else {
        // Numeric kinds: accept numbers and numeric strings.
        if (typeof v === "number" && Number.isFinite(v)) out.push(v);
        else if (typeof v === "string" && Number.isFinite(Number(v))) out.push(Number(v));
      }
    }
    // De-duplicate while preserving order.
    const seen = new Set<string>();
    return out.filter((x) => {
      const k = `${typeof x}:${x}`;
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
  }
}

/** Trim the body so the LLM prompt stays under context-window limits. */
function trimContextForLlm(body: string): string {
  if (body.length <= MAX_LLM_CONTEXT_CHARS) return body;
  // Take head + tail to keep both intro framing and conclusion / tables.
  const headChars = Math.floor(MAX_LLM_CONTEXT_CHARS * 0.6);
  const tailChars = MAX_LLM_CONTEXT_CHARS - headChars;
  return (
    body.slice(0, headChars) +
    "\n\n[…trimmed for prompt…]\n\n" +
    body.slice(body.length - tailChars)
  );
}
